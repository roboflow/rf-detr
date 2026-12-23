# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Side-by-side Ground Truth vs Prediction visualization for FP and FN analysis."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageDraw, ImageFont
from supervision import BoxAnnotator, Color, ColorLookup, Detections, LabelAnnotator, Position

from rfdetr.evaluation.fp_fn import ImageFPFNResult

_NORMAL_COLOR = Color(0, 200, 83)
_FP_COLOR = Color(235, 50, 50)
_FN_COLOR = Color(255, 145, 0)

_HEADER_BG = (28, 28, 28)
_HEADER_TEXT = (242, 242, 242)
_DIVIDER_COLOR = (40, 40, 40)
_DIVIDER_WIDTH = 6
_HEADER_MIN_HEIGHT = 30

_BOX_OPACITY = 0.55
_LABEL_OPACITY = 0.75


def _load_header_font(font_size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Load a clean sans-serif TrueType font at ``font_size`` with Pillow fallback."""
    for font_name in ("DejaVuSans.ttf", "arial.ttf", "LiberationSans-Regular.ttf"):
        try:
            return ImageFont.truetype(font_name, size=font_size)
        except OSError:
            continue
    try:
        return ImageFont.load_default(size=font_size)
    except TypeError:
        return ImageFont.load_default()


def _format_class_name(label_id: int, class_id_to_name: Mapping[int, str] | None) -> str:
    """Resolve a human-readable class label for ``label_id``."""
    if class_id_to_name is not None and label_id in class_id_to_name:
        return str(class_id_to_name[label_id])
    return str(label_id)


def _build_labels(
    labels: NDArray[np.int64],
    class_id_to_name: Mapping[int, str] | None,
    *,
    scores: NDArray[np.float32] | None = None,
    prefix: str = "",
) -> list[str]:
    """Build text annotations for boxes with optional prefix and confidence scores."""
    formatted: list[str] = []
    for index, label_id in enumerate(labels.tolist()):
        class_name = _format_class_name(int(label_id), class_id_to_name)
        tag = f"{prefix}{class_name}" if prefix else class_name
        if scores is not None:
            tag = f"{tag} {float(scores[index]):.2f}"
        formatted.append(tag)
    return formatted


def _draw_box_groups(
    panel: Image.Image,
    groups: list[tuple[NDArray[np.float32], list[str], Color, Color, int]],
    *,
    text_scale: float,
    text_padding: int,
) -> Image.Image:
    """Render thin semi-transparent bounding boxes and semi-transparent labels onto ``panel``."""
    active_groups = [
        (boxes, labels, color, text_color, thickness)
        for boxes, labels, color, text_color, thickness in groups
        if len(boxes) > 0
    ]
    if not active_groups:
        return panel

    box_overlay = panel.copy()
    for boxes, _labels, color, _text_color, thickness in active_groups:
        detections = Detections(xyxy=boxes)
        box_annotator = BoxAnnotator(color=color, thickness=thickness, color_lookup=ColorLookup.INDEX)
        box_overlay = box_annotator.annotate(scene=box_overlay, detections=detections)
    blended = Image.blend(panel, box_overlay, _BOX_OPACITY)

    label_overlay = blended.copy()
    for boxes, labels, color, text_color, _thickness in active_groups:
        detections = Detections(xyxy=boxes)
        label_annotator = LabelAnnotator(
            color=color,
            text_color=text_color,
            text_scale=text_scale,
            text_padding=text_padding,
            text_position=Position.TOP_LEFT,
            color_lookup=ColorLookup.INDEX,
        )
        label_overlay = label_annotator.annotate(scene=label_overlay, detections=detections, labels=labels)
    return Image.blend(blended, label_overlay, _LABEL_OPACITY)


def _draw_panel_header(
    drawer: ImageDraw.ImageDraw,
    *,
    panel_left: int,
    panel_width: int,
    header_height: int,
    title: str,
    legend_items: list[tuple[Color, str]],
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    scale_factor: float,
) -> None:
    """Draw a left-aligned panel title and right-aligned color legend inside the dark header bar."""
    margin_x = max(8, round(10 * scale_factor))
    swatch_size = max(9, round(11 * scale_factor))
    swatch_gap = max(3, round(4 * scale_factor))
    item_gap = max(8, round(10 * scale_factor))

    title_bbox = drawer.textbbox((0, 0), title, font=font)
    title_width = round(title_bbox[2] - title_bbox[0])
    title_height = round(title_bbox[3] - title_bbox[1])
    title_x = panel_left + margin_x
    title_y = max(2, (header_height - title_height) // 2 - round(title_bbox[1]))
    drawer.text((title_x, title_y), title, fill=_HEADER_TEXT, font=font)

    if not legend_items:
        return

    measured_items: list[tuple[Color, str, int, int, int]] = []
    total_legend_width = 0
    for idx, (color, label) in enumerate(legend_items):
        label_bbox = drawer.textbbox((0, 0), label, font=font)
        label_width = round(label_bbox[2] - label_bbox[0])
        label_height = round(label_bbox[3] - label_bbox[1])
        measured_items.append((color, label, label_width, label_height, round(label_bbox[1])))
        total_legend_width += swatch_size + swatch_gap + label_width
        if idx > 0:
            total_legend_width += item_gap

    legend_start_x = panel_left + panel_width - margin_x - total_legend_width
    if legend_start_x <= title_x + title_width + item_gap:
        return

    cursor_x = legend_start_x
    swatch_top = max(2, (header_height - swatch_size) // 2)
    for color, label, label_width, label_height, label_top_offset in measured_items:
        drawer.rectangle(
            [(cursor_x, swatch_top), (cursor_x + swatch_size - 1, swatch_top + swatch_size - 1)],
            fill=color.as_rgb(),
        )
        text_x = cursor_x + swatch_size + swatch_gap
        text_y = max(2, (header_height - label_height) // 2 - label_top_offset)
        drawer.text((text_x, text_y), label, fill=_HEADER_TEXT, font=font)
        cursor_x = text_x + label_width + item_gap


def render_fp_fn_comparison(
    image: Image.Image,
    result: ImageFPFNResult,
    *,
    mode: Literal["fp", "fn"],
    class_id_to_name: Mapping[int, str] | None = None,
    conf_threshold: float | None = None,
    iou_threshold: float | None = None,
    image_name: str | None = None,
) -> Image.Image:
    """Render a side-by-side Ground Truth (left) vs Prediction (right) comparison image.

    - ``mode="fp"``: Left panel renders all Ground Truth boxes in normal color; right panel renders
      model predictions with true positives in normal color and false positives highlighted in red.
    - ``mode="fn"``: Left panel renders matched Ground Truth boxes in normal color and false
      negatives highlighted in orange; right panel renders model predictions in normal color.

    Bounding boxes are drawn thin and semi-transparent so underlying image details remain visible.
    The top header shows panel titles and color legends without rendering the image filename.

    Args:
        image: Source RGB image.
        result: Matching result from :func:`~rfdetr.evaluation.fp_fn.match_image_fp_fn`.
        mode: Comparison layout mode, either ``"fp"`` or ``"fn"``.
        class_id_to_name: Optional mapping from class ID to readable class name.
        conf_threshold: Accepted for API compatibility; not rendered in the image header.
        iou_threshold: Accepted for API compatibility; not rendered in the image header.
        image_name: Accepted for API compatibility; not rendered in the image header.

    Returns:
        Side-by-side RGB :class:`PIL.Image.Image`.

    Raises:
        ValueError: If ``mode`` is not ``"fp"`` or ``"fn"``.
    """
    del conf_threshold, iou_threshold, image_name
    if mode not in ("fp", "fn"):
        raise ValueError(f"mode must be 'fp' or 'fn', got {mode!r}.")

    rgb_image = image.convert("RGB")
    width, height = rgb_image.size
    scale_factor = max(min(width, height) / 640.0, 0.75)
    normal_thickness = max(1, round(scale_factor))
    highlight_thickness = max(1, round(1.5 * scale_factor))
    text_scale = max(0.35, min(0.55, 0.42 * scale_factor))
    text_padding = max(2, round(3 * scale_factor))

    all_gt_boxes = (
        np.concatenate([result.matched_gt_boxes, result.fn_boxes], axis=0)
        if len(result.matched_gt_boxes) > 0 and len(result.fn_boxes) > 0
        else (result.matched_gt_boxes if len(result.matched_gt_boxes) > 0 else result.fn_boxes)
    )
    all_gt_labels = (
        np.concatenate([result.matched_gt_labels, result.fn_labels], axis=0)
        if len(result.matched_gt_labels) > 0 and len(result.fn_labels) > 0
        else (result.matched_gt_labels if len(result.matched_gt_labels) > 0 else result.fn_labels)
    )
    all_pred_boxes = (
        np.concatenate([result.tp_boxes, result.fp_boxes], axis=0)
        if len(result.tp_boxes) > 0 and len(result.fp_boxes) > 0
        else (result.tp_boxes if len(result.tp_boxes) > 0 else result.fp_boxes)
    )
    all_pred_labels = (
        np.concatenate([result.tp_labels, result.fp_labels], axis=0)
        if len(result.tp_labels) > 0 and len(result.fp_labels) > 0
        else (result.tp_labels if len(result.tp_labels) > 0 else result.fp_labels)
    )
    all_pred_scores = (
        np.concatenate([result.tp_scores, result.fp_scores], axis=0)
        if len(result.tp_scores) > 0 and len(result.fp_scores) > 0
        else (result.tp_scores if len(result.tp_scores) > 0 else result.fp_scores)
    )

    if mode == "fp":
        left_groups = [
            (
                all_gt_boxes,
                _build_labels(all_gt_labels, class_id_to_name),
                _NORMAL_COLOR,
                Color.BLACK,
                normal_thickness,
            )
        ]
        right_groups = [
            (
                result.tp_boxes,
                _build_labels(result.tp_labels, class_id_to_name, scores=result.tp_scores),
                _NORMAL_COLOR,
                Color.BLACK,
                normal_thickness,
            ),
            (
                result.fp_boxes,
                _build_labels(result.fp_labels, class_id_to_name, scores=result.fp_scores, prefix="FP: "),
                _FP_COLOR,
                Color.WHITE,
                highlight_thickness,
            ),
        ]
        left_title = f"Ground Truth (GT: {len(all_gt_boxes)})"
        right_title = f"Prediction (TP: {len(result.tp_boxes)}, FP: {len(result.fp_boxes)})"
        left_legend = [(_NORMAL_COLOR, "GT")]
        right_legend = [(_NORMAL_COLOR, "TP"), (_FP_COLOR, "FP")]
    else:
        left_groups = [
            (
                result.matched_gt_boxes,
                _build_labels(result.matched_gt_labels, class_id_to_name),
                _NORMAL_COLOR,
                Color.BLACK,
                normal_thickness,
            ),
            (
                result.fn_boxes,
                _build_labels(result.fn_labels, class_id_to_name, prefix="FN: "),
                _FN_COLOR,
                Color.BLACK,
                highlight_thickness,
            ),
        ]
        right_groups = [
            (
                all_pred_boxes,
                _build_labels(all_pred_labels, class_id_to_name, scores=all_pred_scores),
                _NORMAL_COLOR,
                Color.BLACK,
                normal_thickness,
            )
        ]
        left_title = f"Ground Truth (Matched: {len(result.matched_gt_boxes)}, FN: {len(result.fn_boxes)})"
        right_title = f"Prediction ({len(all_pred_boxes)} pred)"
        left_legend = [(_NORMAL_COLOR, "Matched"), (_FN_COLOR, "FN")]
        right_legend = [(_NORMAL_COLOR, "Pred")]

    left_panel = _draw_box_groups(rgb_image.copy(), left_groups, text_scale=text_scale, text_padding=text_padding)
    right_panel = _draw_box_groups(rgb_image.copy(), right_groups, text_scale=text_scale, text_padding=text_padding)

    header_height = max(_HEADER_MIN_HEIGHT, round(30 * scale_factor))
    total_width = width * 2 + _DIVIDER_WIDTH
    total_height = header_height + height
    canvas = Image.new("RGB", (total_width, total_height), _HEADER_BG)
    canvas.paste(left_panel, (0, header_height))
    canvas.paste(right_panel, (width + _DIVIDER_WIDTH, header_height))

    drawer = ImageDraw.Draw(canvas)
    drawer.rectangle(
        [(width, header_height), (width + _DIVIDER_WIDTH - 1, total_height - 1)],
        fill=_DIVIDER_COLOR,
    )

    font_size = max(13, round(15 * scale_factor))
    font = _load_header_font(font_size)
    _draw_panel_header(
        drawer,
        panel_left=0,
        panel_width=width,
        header_height=header_height,
        title=left_title,
        legend_items=left_legend,
        font=font,
        scale_factor=scale_factor,
    )
    _draw_panel_header(
        drawer,
        panel_left=width + _DIVIDER_WIDTH,
        panel_width=width,
        header_height=header_height,
        title=right_title,
        legend_items=right_legend,
        font=font,
        scale_factor=scale_factor,
    )
    return canvas


def save_fp_fn_comparison(
    image: Image.Image,
    result: ImageFPFNResult,
    output_path: str | Path,
    *,
    mode: Literal["fp", "fn"],
    class_id_to_name: Mapping[int, str] | None = None,
    conf_threshold: float | None = None,
    iou_threshold: float | None = None,
    image_name: str | None = None,
) -> Path:
    """Render and save a side-by-side FP or FN comparison PNG to ``output_path``.

    Args:
        image: Source RGB image.
        result: Matching result from :func:`~rfdetr.evaluation.fp_fn.match_image_fp_fn`.
        output_path: Destination image path; missing parent directories are created automatically.
        mode: Comparison layout mode, either ``"fp"`` or ``"fn"``.
        class_id_to_name: Optional mapping from class ID to readable class name.
        conf_threshold: Accepted for API compatibility; not rendered in the image header.
        iou_threshold: Accepted for API compatibility; not rendered in the image header.
        image_name: Accepted for API compatibility; not rendered in the image header.

    Returns:
        The resolved destination :class:`pathlib.Path`.
    """
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    rendered = render_fp_fn_comparison(
        image,
        result,
        mode=mode,
        class_id_to_name=class_id_to_name,
        conf_threshold=conf_threshold,
        iou_threshold=iou_threshold,
        image_name=image_name,
    )
    rendered.save(destination)
    return destination


__all__: list[str] = [
    "render_fp_fn_comparison",
    "save_fp_fn_comparison",
]
