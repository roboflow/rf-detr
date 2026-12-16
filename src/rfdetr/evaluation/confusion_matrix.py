# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Confusion matrix computation, formatting, plotting, and persistence utilities."""

from __future__ import annotations

import csv
import json
import math
import numbers
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
from numpy.typing import NDArray
from supervision import ConfusionMatrix, Detections
from supervision.metrics.core import MetricTarget
from torch import Tensor

from rfdetr.evaluation.matching import resize_masks_nearest
from rfdetr.utilities.box_ops import box_cxcywh_to_xyxy
from rfdetr.utilities.console import _IS_RICH_AVAILABLE, _get_rich_console
from rfdetr.utilities.logger import get_logger
from rfdetr.visualize.training import _ensure_headless_backend

logger = get_logger()

_MAX_FULL_TERMINAL_CLASSES = 20


def validate_confusion_matrix_thresholds(conf_threshold: float, iou_threshold: float) -> tuple[float, float]:
    """Validate confidence and IoU thresholds for confusion matrix computation.

    Args:
        conf_threshold: Minimum prediction confidence score in ``[0.0, 1.0]``.
        iou_threshold: Minimum IoU overlap threshold in ``[0.0, 1.0]``.

    Returns:
        Validated ``(conf_threshold, iou_threshold)`` floats.

    Raises:
        ValueError: If either threshold is a ``bool``, non-numeric, non-finite, or outside ``[0.0, 1.0]``.

    Examples:
        >>> validate_confusion_matrix_thresholds(0.5, 0.5)
        (0.5, 0.5)
        >>> validate_confusion_matrix_thresholds(1.5, 0.5)  # doctest: +IGNORE_EXCEPTION_DETAIL
        Traceback (most recent call last):
        ...
        ValueError: conf_threshold must be between 0.0 and 1.0, got 1.5.
    """
    validated: list[float] = []
    for name, raw_value in (("conf_threshold", conf_threshold), ("iou_threshold", iou_threshold)):
        if isinstance(raw_value, bool) or not isinstance(raw_value, numbers.Real):
            raise ValueError(f"{name} must be a real number in [0.0, 1.0], got {raw_value!r}.")
        float_value = float(raw_value)
        if not math.isfinite(float_value) or not 0.0 <= float_value <= 1.0:
            raise ValueError(f"{name} must be between 0.0 and 1.0, got {raw_value!r}.")
        validated.append(float_value)
    return validated[0], validated[1]


def resolve_confusion_matrix_classes(
    cat_id_to_name: Mapping[int, str],
    num_classes: int | None = None,
) -> tuple[list[str], dict[int, int]]:
    """Build ordered class names and a dense ``category_id -> matrix_index`` map.

    Args:
        cat_id_to_name: Mapping from dataset/model label IDs to human-readable class names.
        num_classes: Fallback class count used when ``cat_id_to_name`` is empty.

    Returns:
        ``(classes, id_to_index)`` where ``classes`` has length ``N`` and ``id_to_index`` maps each known
        category ID to an integer index in ``[0, N - 1]``.

    Examples:
        >>> resolve_confusion_matrix_classes({1: "cat", 3: "dog"})
        (['cat', 'dog'], {1: 0, 3: 1})
        >>> resolve_confusion_matrix_classes({}, num_classes=2)
        (['0', '1'], {0: 0, 1: 1})
    """
    if cat_id_to_name:
        sorted_ids = sorted(int(category_id) for category_id in cat_id_to_name)
        classes = [str(cat_id_to_name[category_id]) for category_id in sorted_ids]
        id_to_index = {category_id: index for index, category_id in enumerate(sorted_ids)}
        return classes, id_to_index

    if num_classes is not None and num_classes > 0:
        classes = [str(index) for index in range(num_classes)]
        id_to_index = {index: index for index in range(num_classes)}
        return classes, id_to_index

    return [], {}


def normalize_confusion_matrix(
    matrix: NDArray[np.int32] | NDArray[np.int64] | NDArray[np.floating],
) -> NDArray[np.float64]:
    """Row-normalize a confusion matrix so each populated row sums to ``1.0``.

    Matches :meth:`supervision.ConfusionMatrix.plot` when ``normalize=True``: rows whose sum is ``0`` stay all zero.

    Args:
        matrix: Confusion matrix array of shape ``(N + 1, N + 1)``.

    Returns:
        Float64 array of the same shape with each non-empty row divided by its row sum.

    Examples:
        >>> normalize_confusion_matrix(np.array([[3, 1, 0], [0, 2, 2], [0, 0, 0]], dtype=np.int32)).tolist()
        [[0.75, 0.25, 0.0], [0.0, 0.5, 0.5], [0.0, 0.0, 0.0]]
    """
    array = np.asarray(matrix, dtype=np.float64)
    row_sums = array.sum(axis=1, keepdims=True)
    return np.divide(array, row_sums, out=np.zeros_like(array), where=row_sums > 0)


def _map_label_indices(
    labels_tensor: Tensor,
    id_to_index: Mapping[int, int],
) -> tuple[NDArray[np.int64], NDArray[np.bool_]]:
    """Map raw label tensors to dense matrix indices and return a keep mask for known IDs."""
    raw_labels = labels_tensor.detach().cpu().to(torch.int64).tolist()
    mapped: list[int] = []
    keep: list[bool] = []
    for raw_label in raw_labels:
        mapped_index = id_to_index.get(int(raw_label))
        if mapped_index is None:
            keep.append(False)
        else:
            mapped.append(mapped_index)
            keep.append(True)
    return np.asarray(mapped, dtype=np.int64), np.asarray(keep, dtype=np.bool_)


def _prepare_target_xyxy_and_labels(
    target: Mapping[str, Tensor],
    id_to_index: Mapping[int, int],
) -> tuple[NDArray[np.float32], NDArray[np.int64], Tensor | None]:
    """Extract non-crowd target boxes in absolute ``xyxy`` pixels, mapped class IDs, and optional masks."""
    boxes_tensor = target["boxes"].detach().cpu().to(torch.float32)
    labels_tensor = target["labels"].detach().cpu().to(torch.int64)
    masks_tensor = target.get("masks")

    if "iscrowd" in target:
        non_crowd = target["iscrowd"].detach().cpu() == 0
        boxes_tensor = boxes_tensor[non_crowd]
        labels_tensor = labels_tensor[non_crowd]
        if masks_tensor is not None:
            masks_tensor = masks_tensor[non_crowd.to(masks_tensor.device)]

    mapped_labels, keep_mask = _map_label_indices(labels_tensor, id_to_index)
    if not keep_mask.all():
        keep_tensor = torch.as_tensor(keep_mask, dtype=torch.bool)
        boxes_tensor = boxes_tensor[keep_tensor]
        if masks_tensor is not None:
            masks_tensor = masks_tensor[keep_tensor.to(masks_tensor.device)]

    if boxes_tensor.numel() == 0:
        return np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.int64), masks_tensor

    orig_size = target["orig_size"].detach().cpu().to(torch.float32).reshape(-1)
    height, width = float(orig_size[0].item()), float(orig_size[1].item())
    scale = torch.tensor([width, height, width, height], dtype=torch.float32)
    xyxy = (box_cxcywh_to_xyxy(boxes_tensor) * scale).numpy().astype(np.float32, copy=False)
    return xyxy, mapped_labels, masks_tensor


def _prepare_pred_xyxy_labels_scores(
    pred: Mapping[str, Tensor],
    id_to_index: Mapping[int, int],
    conf_threshold: float,
) -> tuple[NDArray[np.float32], NDArray[np.int64], NDArray[np.float32], Tensor | None]:
    """Filter predictions by confidence and known class IDs, returning arrays and optional masks."""
    scores_tensor = pred["scores"].detach().cpu().to(torch.float32)
    boxes_tensor = pred["boxes"].detach().cpu().to(torch.float32)
    labels_tensor = pred["labels"].detach().cpu().to(torch.int64)
    masks_tensor = pred.get("masks")

    conf_keep = scores_tensor >= conf_threshold
    if not conf_keep.all():
        scores_tensor = scores_tensor[conf_keep]
        boxes_tensor = boxes_tensor[conf_keep]
        labels_tensor = labels_tensor[conf_keep]
        if masks_tensor is not None:
            masks_tensor = masks_tensor[conf_keep.to(masks_tensor.device)]

    mapped_labels, label_keep = _map_label_indices(labels_tensor, id_to_index)
    if not label_keep.all():
        keep_tensor = torch.as_tensor(label_keep, dtype=torch.bool)
        scores_tensor = scores_tensor[keep_tensor]
        boxes_tensor = boxes_tensor[keep_tensor]
        if masks_tensor is not None:
            masks_tensor = masks_tensor[keep_tensor.to(masks_tensor.device)]

    if boxes_tensor.numel() == 0:
        return (
            np.zeros((0, 4), dtype=np.float32),
            np.zeros((0,), dtype=np.int64),
            np.zeros((0,), dtype=np.float32),
            masks_tensor,
        )

    xyxy = boxes_tensor.numpy().astype(np.float32, copy=False)
    scores_np = scores_tensor.numpy().astype(np.float32, copy=False)
    return xyxy, mapped_labels, scores_np, masks_tensor


def compute_batch_confusion_matrix(
    preds: Sequence[Mapping[str, Tensor]],
    targets: Sequence[Mapping[str, Tensor]],
    *,
    classes: list[str],
    id_to_index: Mapping[int, int],
    conf_threshold: float = 0.5,
    iou_threshold: float = 0.5,
    use_masks: bool = False,
) -> NDArray[np.int32]:
    """Accumulate a confusion matrix over one batch of predictions and targets.

    Uses :class:`supervision.ConfusionMatrix` for greedy IoU matching (boxes or masks) and filters predictions by
    ``conf_threshold`` and mapped ``id_to_index`` before matching.

    Args:
        preds: Per-image postprocessed prediction dicts containing ``boxes`` (absolute ``xyxy``), ``scores``,
            ``labels``, and optionally ``masks``.
        targets: Per-image target dicts containing ``boxes`` (normalised ``cxcywh``), ``labels``, ``orig_size``
            (``[H, W]``), and optionally ``masks`` and ``iscrowd``.
        classes: Ordered class names defining the ``len(classes) + 1`` matrix dimensions.
        id_to_index: Mapping from raw label IDs to dense ``[0, len(classes) - 1]`` matrix indices.
        conf_threshold: Minimum prediction confidence threshold in ``[0.0, 1.0]``.
        iou_threshold: Minimum IoU overlap threshold in ``[0.0, 1.0]``.
        use_masks: When ``True`` and both prediction and target contain masks, match by mask IoU instead of box IoU.

    Returns:
        Integer ``np.int32`` confusion matrix of shape ``(len(classes) + 1, len(classes) + 1)``.

    Raises:
        ValueError: If ``preds`` and ``targets`` differ in length.

    Examples:
        >>> pred = {"boxes": torch.tensor([[0.0, 0.0, 10.0, 10.0]]), "scores": torch.tensor([0.9]),
        ...         "labels": torch.tensor([0])}
        >>> target = {"boxes": torch.tensor([[0.5, 0.5, 1.0, 1.0]]), "labels": torch.tensor([0]),
        ...           "orig_size": torch.tensor([10, 10])}
        >>> compute_batch_confusion_matrix(
        ...     [pred], [target], classes=["obj"], id_to_index={0: 0}
        ... ).tolist()
        [[1, 0], [0, 0]]
    """
    if len(preds) != len(targets):
        raise ValueError(f"preds and targets must have the same length, got {len(preds)} vs {len(targets)}.")

    matrix_size = len(classes) + 1
    total_matrix = np.zeros((matrix_size, matrix_size), dtype=np.int32)
    box_pred_tensors: list[NDArray[np.float32]] = []
    box_target_tensors: list[NDArray[np.float32]] = []

    for pred, target in zip(preds, targets):
        pred_xyxy, pred_labels, pred_scores, pred_masks = _prepare_pred_xyxy_labels_scores(
            pred, id_to_index, conf_threshold
        )
        gt_xyxy, gt_labels, gt_masks = _prepare_target_xyxy_and_labels(target, id_to_index)

        if (
            use_masks
            and pred_masks is not None
            and gt_masks is not None
            and len(pred_labels) > 0
            and len(gt_labels) > 0
        ):
            pred_masks_cpu = pred_masks.detach().cpu()
            if pred_masks_cpu.ndim == 4 and pred_masks_cpu.shape[1] == 1:
                pred_masks_cpu = pred_masks_cpu.squeeze(1)
            pred_mask_size = (int(pred_masks_cpu.shape[-2]), int(pred_masks_cpu.shape[-1]))
            gt_masks_resized = resize_masks_nearest(gt_masks.detach().cpu().bool(), pred_mask_size)
            pred_det = Detections(
                xyxy=pred_xyxy,
                class_id=pred_labels,
                confidence=pred_scores,
                mask=pred_masks_cpu.bool().numpy(),
            )
            gt_det = Detections(
                xyxy=gt_xyxy,
                class_id=gt_labels,
                mask=gt_masks_resized.numpy(),
            )
            mask_cm = ConfusionMatrix.from_detections(
                predictions=[pred_det],
                targets=[gt_det],
                classes=classes,
                conf_threshold=conf_threshold,
                iou_threshold=iou_threshold,
                metric_target=MetricTarget.MASKS,
            )
            total_matrix += mask_cm.matrix
            continue

        pred_rows = (
            np.column_stack([pred_xyxy, pred_labels.astype(np.float32), pred_scores]).astype(np.float32, copy=False)
            if len(pred_labels) > 0
            else np.zeros((0, 6), dtype=np.float32)
        )
        gt_rows = (
            np.column_stack([gt_xyxy, gt_labels.astype(np.float32)]).astype(np.float32, copy=False)
            if len(gt_labels) > 0
            else np.zeros((0, 5), dtype=np.float32)
        )
        box_pred_tensors.append(pred_rows)
        box_target_tensors.append(gt_rows)

    if box_pred_tensors:
        box_cm = ConfusionMatrix.from_tensors(
            predictions=box_pred_tensors,
            targets=box_target_tensors,
            classes=classes,
            conf_threshold=conf_threshold,
            iou_threshold=iou_threshold,
            metric_target=MetricTarget.BOXES,
        )
        total_matrix += box_cm.matrix

    return total_matrix


def save_confusion_matrix_csv(confusion_matrix: ConfusionMatrix, output_path: str | Path) -> Path:
    """Save raw integer confusion matrix counts to a labeled CSV file.

    Args:
        confusion_matrix: Computed :class:`supervision.ConfusionMatrix`.
        output_path: Destination CSV path.

    Returns:
        Resolved output path.
    """
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    x_labels = [*confusion_matrix.classes, "FN"]
    y_labels = [*confusion_matrix.classes, "FP"]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["true\\pred", *x_labels])
        for row_label, row_values in zip(y_labels, confusion_matrix.matrix.tolist()):
            writer.writerow([row_label, *[int(value) for value in row_values]])
    return path


def save_confusion_matrix_json(
    confusion_matrix: ConfusionMatrix,
    output_path: str | Path,
    *,
    normalize: bool = False,
) -> Path:
    """Save confusion matrix counts, normalized matrix, and metadata to a JSON file.

    Args:
        confusion_matrix: Computed :class:`supervision.ConfusionMatrix`.
        output_path: Destination JSON path.
        normalize: Whether normalization was requested for display/plotting.

    Returns:
        Resolved output path.
    """
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    normalized = normalize_confusion_matrix(confusion_matrix.matrix)
    payload = {
        "classes": list(confusion_matrix.classes),
        "x_labels": [*confusion_matrix.classes, "FN"],
        "y_labels": [*confusion_matrix.classes, "FP"],
        "conf_threshold": float(confusion_matrix.conf_threshold),
        "iou_threshold": float(confusion_matrix.iou_threshold),
        "normalize": bool(normalize),
        "metric_target": str(confusion_matrix.metric_target.value),
        "matrix": [[int(cell) for cell in row] for row in confusion_matrix.matrix.tolist()],
        "normalized_matrix": [[round(float(cell), 6) for cell in row] for row in normalized.tolist()],
    }
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def _plot_empty_confusion_matrix(
    confusion_matrix: ConfusionMatrix,
    *,
    output_path: Path,
    title: str | None,
    fig_size: tuple[int, int],
) -> None:
    """Render an all-zero confusion matrix without triggering ``np.nanmax`` warnings in ``sv``."""
    import matplotlib.pyplot as plt

    num_ticks = len(confusion_matrix.classes) + 1
    fig, axis = plt.subplots(figsize=fig_size, tight_layout=True, facecolor="white")
    try:
        image = axis.imshow(np.zeros((num_ticks, num_ticks), dtype=np.float64), cmap="Blues", vmin=0.0, vmax=1.0)
        axis.figure.colorbar(image, ax=axis)
        if 0 < len(confusion_matrix.classes) < 99:
            x_labels = [*confusion_matrix.classes, "FN"]
            y_labels = [*confusion_matrix.classes, "FP"]
            axis.set_xticks(np.arange(num_ticks), labels=x_labels)
            axis.set_yticks(np.arange(num_ticks), labels=y_labels)
        else:
            axis.set_xticks(np.arange(0, num_ticks, 2))
            axis.set_yticks(np.arange(0, num_ticks, 2))
        plt.setp(axis.get_xticklabels(), rotation=90, ha="right", rotation_mode="default")
        if title:
            axis.set_title(title, fontsize=20)
        axis.set_xlabel("Predicted")
        axis.set_ylabel("True")
        axis.set_facecolor("white")
        fig.savefig(output_path, dpi=250, facecolor=fig.get_facecolor(), transparent=True)
    finally:
        plt.close(fig)


def save_confusion_matrix_plot(
    confusion_matrix: ConfusionMatrix,
    output_path: str | Path,
    *,
    normalize: bool = False,
    title: str | None = None,
) -> Path | None:
    """Render and save a confusion matrix heatmap image using Matplotlib.

    Gracefully warns and returns ``None`` if ``matplotlib`` (part of ``rfdetr[visual]``) is not installed.

    Args:
        confusion_matrix: Computed :class:`supervision.ConfusionMatrix`.
        output_path: Destination image path (e.g. ``confusion_matrix.png``).
        normalize: If ``True``, divide each row by its sum before plotting.
        title: Optional plot title.

    Returns:
        Destination path when written, or ``None`` if ``matplotlib`` is unavailable.
    """
    try:
        import matplotlib

        _ensure_headless_backend(matplotlib)
        import matplotlib.pyplot as plt
    except ImportError:
        logger.warning(
            'matplotlib is not installed; skipping confusion matrix plot. Install with `pip install "rfdetr[visual]"`.'
        )
        return None

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    num_ticks = len(confusion_matrix.classes) + 1
    if num_ticks > 20:
        fig_size = (
            max(12, min(32, int(round(num_ticks * 0.5)))),
            max(10, min(28, int(round(num_ticks * 0.45)))),
        )
    else:
        fig_size = (12, 10)

    if not np.any(confusion_matrix.matrix > 0):
        _plot_empty_confusion_matrix(confusion_matrix, output_path=path, title=title, fig_size=fig_size)
        return path

    figure = confusion_matrix.plot(
        save_path=str(path),
        title=title,
        normalize=normalize,
        fig_size=fig_size,
    )
    plt.close(figure)
    return path


def _build_per_class_summary_rows(confusion_matrix: ConfusionMatrix) -> list[dict[str, Any]]:
    """Summarize per-class TP, FP, FN, Precision, Recall, and most frequent confusion target."""
    matrix = confusion_matrix.matrix
    num_classes = len(confusion_matrix.classes)
    rows: list[dict[str, Any]] = []
    for class_idx, class_name in enumerate(confusion_matrix.classes):
        tp = int(matrix[class_idx, class_idx])
        fn = int(matrix[class_idx, :num_classes].sum() - tp + matrix[class_idx, num_classes])
        fp = int(matrix[:num_classes, class_idx].sum() - tp + matrix[num_classes, class_idx])
        gt_total = int(matrix[class_idx, :].sum())
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / gt_total if gt_total > 0 else 0.0

        off_diag_counts = [
            (int(matrix[class_idx, pred_idx]), confusion_matrix.classes[pred_idx])
            for pred_idx in range(num_classes)
            if pred_idx != class_idx and matrix[class_idx, pred_idx] > 0
        ]
        if matrix[class_idx, num_classes] > 0:
            off_diag_counts.append((int(matrix[class_idx, num_classes]), "FN"))
        if off_diag_counts:
            top_count, top_label = max(off_diag_counts, key=lambda item: item[0])
            top_confused = f"{top_label} ({top_count})"
        else:
            top_confused = "—"

        rows.append(
            {
                "name": class_name,
                "gt": gt_total,
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "precision": precision,
                "recall": recall,
                "top_confused": top_confused,
            }
        )
    return rows


def render_confusion_matrix_text(
    confusion_matrix: ConfusionMatrix,
    *,
    normalize: bool = False,
    split: str = "test",
    max_full_classes: int = _MAX_FULL_TERMINAL_CLASSES,
) -> str:
    """Format a plain-text confusion matrix or summary table.

    Args:
        confusion_matrix: Computed :class:`supervision.ConfusionMatrix`.
        normalize: Whether to display row-normalized proportions instead of raw counts.
        split: Split name used in the header.
        max_full_classes: Maximum class count to render as a full matrix before switching to a per-class summary.

    Returns:
        Formatted multi-line plain-text table.
    """
    title = (
        f"{split.capitalize()} Confusion Matrix "
        f"(conf>={confusion_matrix.conf_threshold:.2f}, iou>{confusion_matrix.iou_threshold:.2f}, "
        f"{'normalized' if normalize else 'counts'})"
    )
    if len(confusion_matrix.classes) > max_full_classes:
        summary_rows = _build_per_class_summary_rows(confusion_matrix)
        header = (
            f"{'Class':<24} {'GT':>6} {'TP':>6} {'FP':>6} {'FN':>6} {'Prec':>8} {'Recall':>8}  Top Confused"
        )
        lines = [title, header]
        for row in summary_rows:
            lines.append(
                f"{row['name']:<24} {row['gt']:>6d} {row['tp']:>6d} {row['fp']:>6d} {row['fn']:>6d} "
                f"{row['precision']:>8.3f} {row['recall']:>8.3f}  {row['top_confused']}"
            )
        return "\n".join(lines)

    x_labels = [*confusion_matrix.classes, "FN"]
    y_labels = [*confusion_matrix.classes, "FP"]
    values = normalize_confusion_matrix(confusion_matrix.matrix) if normalize else confusion_matrix.matrix
    formatted_rows = [
        [f"{float(val):.2f}" if normalize else str(int(val)) for val in row] for row in values.tolist()
    ]
    col_widths = [max(len("True\\Pred"), *(len(label) for label in y_labels))]
    for col_idx, x_label in enumerate(x_labels):
        col_widths.append(max(len(x_label), *(len(row[col_idx]) for row in formatted_rows)))

    header = " | ".join(
        [
            "True\\Pred".ljust(col_widths[0]),
            *(label.rjust(col_widths[index + 1]) for index, label in enumerate(x_labels)),
        ]
    )
    lines = [title, header, "-" * len(header)]
    for y_label, row in zip(y_labels, formatted_rows):
        lines.append(
            " | ".join(
                [
                    y_label.ljust(col_widths[0]),
                    *(cell.rjust(col_widths[index + 1]) for index, cell in enumerate(row)),
                ]
            )
        )
    return "\n".join(lines)


def print_confusion_matrix_table(
    confusion_matrix: ConfusionMatrix,
    *,
    trainer: Any = None,
    normalize: bool = False,
    split: str = "test",
    max_full_classes: int = _MAX_FULL_TERMINAL_CLASSES,
) -> None:
    """Print the confusion matrix to the terminal on global rank zero.

    Uses Rich tables when ``rich`` is installed and escapes class names via :class:`rich.text.Text`, falling back to
    plain-text logging otherwise.

    Args:
        confusion_matrix: Computed :class:`supervision.ConfusionMatrix`.
        trainer: Optional PTL Trainer used to check ``is_global_zero`` and reuse ``RichProgressBar`` console.
        normalize: Whether to display row-normalized proportions instead of raw counts.
        split: Split name used in the table title.
        max_full_classes: Maximum class count to print as a full matrix; larger datasets print a per-class summary.
    """
    if trainer is not None and not getattr(trainer, "is_global_zero", True):
        return

    if not _IS_RICH_AVAILABLE:
        logger.info("\n%s", render_confusion_matrix_text(confusion_matrix, normalize=normalize, split=split))
        return

    from rich.console import Console
    from rich.table import Table
    from rich.text import Text

    console = _get_rich_console(trainer) if trainer is not None else Console(force_terminal=True)
    title = (
        f"{split.capitalize()} — Confusion Matrix "
        f"(conf≥{confusion_matrix.conf_threshold:.2f}, iou>{confusion_matrix.iou_threshold:.2f}, "
        f"{'normalized' if normalize else 'counts'})"
    )
    table = Table(title=title, title_style="bold cyan", show_header=True, header_style="bold cyan")

    if len(confusion_matrix.classes) > max_full_classes:
        table.add_column("Class", style="dim", no_wrap=True)
        table.add_column("GT", justify="right")
        table.add_column("TP", justify="right")
        table.add_column("FP", justify="right")
        table.add_column("FN", justify="right")
        table.add_column("Prec", justify="right")
        table.add_column("Recall", justify="right")
        table.add_column("Top Confused", no_wrap=True)
        for row in _build_per_class_summary_rows(confusion_matrix):
            table.add_row(
                Text(str(row["name"])),
                str(row["gt"]),
                str(row["tp"]),
                str(row["fp"]),
                str(row["fn"]),
                f"{row['precision']:.3f}",
                f"{row['recall']:.3f}",
                Text(str(row["top_confused"])),
            )
        console.print(table)
        return

    x_labels = [*confusion_matrix.classes, "FN"]
    y_labels = [*confusion_matrix.classes, "FP"]
    values = normalize_confusion_matrix(confusion_matrix.matrix) if normalize else confusion_matrix.matrix

    table.add_column("True \\ Pred", style="bold", no_wrap=True)
    for x_label in x_labels:
        table.add_column(Text(str(x_label)), justify="right", no_wrap=True)

    num_classes = len(confusion_matrix.classes)
    for row_idx, (y_label, row_values) in enumerate(zip(y_labels, values.tolist())):
        cells: list[Any] = [Text(str(y_label), style="bold")]
        for col_idx, raw_val in enumerate(row_values):
            formatted = f"{float(raw_val):.2f}" if normalize else str(int(raw_val))
            if row_idx == col_idx and row_idx < num_classes:
                cells.append(Text(formatted, style="bold green"))
            elif float(raw_val) > 0 and (row_idx == num_classes or col_idx == num_classes):
                cells.append(Text(formatted, style="yellow"))
            elif float(raw_val) > 0:
                cells.append(Text(formatted, style="red"))
            else:
                cells.append(Text(formatted, style="dim"))
        table.add_row(*cells)

    console.print(table)
