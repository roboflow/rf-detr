# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Multi-label detection training: several category labels on one box.

RF-DETR scores every class with its own sigmoid, so one detection can already read, say, ``car`` 0.99 and ``red``
0.85. Training could not teach that: each ground-truth box carries one class, and every other class of the detection
matched to it is pushed down. Annotating the same box once per label gives two ground-truth objects that compete for
the same detection, and now and then one of them fades.

With ``TrainConfig(multi_label=True)`` the annotations of an image whose boxes are exactly equal are joined into one
object that has all their labels. The object is matched to one detection, by the mean classification cost of its
labels, and all its labels are positives of the IoU-aware BCE loss. An object with one label trains exactly as it does
without the option.

The dataset stays standard COCO (or YOLO): one annotation per label, with the same box. Loading, augmentation,
validation (every class is scored by itself) and the model and its export are unchanged.

Two objects of the same class with exactly the same box cannot be told apart from a repeated annotation, and become
one.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F  # noqa: N812
from torch import Tensor

from rfdetr.models.criterion import SetCriterion, _MatchedTargets
from rfdetr.models.matcher import HungarianMatcher
from rfdetr.utilities.box_ops import box_cxcywh_to_xyxy, elementwise_box_iou, generalized_box_iou

#: Target keys of tasks that multi-label training does not support.
_UNSUPPORTED_TARGET_KEYS = ("masks", "keypoints", "valid")


def join_box_labels(targets: list[dict[str, Tensor]], num_classes: int) -> list[dict[str, Tensor]]:
    """Join the annotations of each image whose boxes are exactly equal into one object with all their labels.

    Args:
        targets: Per-image target dictionaries with ``boxes`` ``[annotations, 4]`` and ``labels`` ``[annotations]``.
        num_classes: Width of the label sets, the number of classification logits.

    Returns:
        Per image, ``boxes`` ``[objects, 4]`` in order of first appearance, ``label_sets`` ``[objects, num_classes]``
        (bool), and ``labels`` ``[objects]``, the first label of each object, for code that needs one label per object.
        The other keys of the target are kept.

    Raises:
        NotImplementedError: If a target carries masks, keypoints or fixed-size padding.

    Examples:
        >>> box = [0.5, 0.5, 0.2, 0.2]
        >>> target = {"boxes": torch.tensor([box, box]), "labels": torch.tensor([0, 2])}
        >>> joined = join_box_labels([target], num_classes=3)[0]
        >>> joined["boxes"].tolist(), joined["labels"].tolist(), joined["label_sets"].tolist()
        ([[0.5, 0.5, 0.20000000298023224, 0.20000000298023224]], [0], [[True, False, True]])
    """
    joined = []
    for target in targets:
        unsupported = [key for key in _UNSUPPORTED_TARGET_KEYS if key in target]
        if unsupported:
            raise NotImplementedError(f"Multi-label training does not support targets with {', '.join(unsupported)}.")
        boxes, labels = target["boxes"], target["labels"]
        object_of_box: dict[tuple[float, ...], int] = {}
        object_indices = [object_of_box.setdefault(tuple(box), len(object_of_box)) for box in boxes.tolist()]
        first_annotations = [object_indices.index(index) for index in range(len(object_of_box))]
        label_sets = torch.zeros((len(object_of_box), num_classes), dtype=torch.bool, device=labels.device)
        label_sets[torch.as_tensor(object_indices, dtype=torch.long, device=labels.device), labels] = True
        rows = torch.as_tensor(first_annotations, dtype=torch.long, device=labels.device)
        joined.append({**target, "boxes": boxes[rows], "labels": labels[rows], "label_sets": label_sets})
    return joined


class MultiLabelHungarianMatcher(HungarianMatcher):
    """Hungarian matcher whose classification cost for an object is the mean cost of the object's labels.

    The box costs are unchanged. A batch in which every object has one label is matched by
    :class:`~rfdetr.models.matcher.HungarianMatcher` itself, and so is a batch without ``label_sets``.
    """

    @torch.no_grad()
    def forward(
        self,
        outputs: dict[str, Any],
        targets: list[dict[str, Any]],
        group_detr: int = 1,
        target_side_safety: Any = None,
    ) -> list[tuple[Tensor, Tensor]]:
        """Match the objects of each image to detections.

        Args:
            outputs: Model outputs with ``pred_logits`` and ``pred_boxes``.
            targets: Per-image targets as returned by :func:`join_box_labels`.
            group_detr: Number of query groups matched separately.
            target_side_safety: Forwarded to :class:`~rfdetr.models.matcher.HungarianMatcher` when it matches.

        Returns:
            One ``(query_indices, object_indices)`` pair per image, as :class:`~rfdetr.models.matcher.HungarianMatcher`
            returns them.
        """
        if any("label_sets" not in target for target in targets) or all(
            int(target["label_sets"].sum()) == len(target["boxes"]) for target in targets
        ):
            return super().forward(outputs, targets, group_detr, target_side_safety)
        costs = []
        for logits, boxes, target in zip(outputs["pred_logits"], outputs["pred_boxes"], targets, strict=True):
            label_sets = target["label_sets"].to(logits.dtype)
            class_cost = self._focal_classification_cost(logits) @ label_sets.T / label_sets.sum(1).clamp(min=1)
            target_boxes = target["boxes"].to(boxes.dtype)
            bbox_cost = torch.cdist(boxes, target_boxes, p=1)
            giou_cost = -generalized_box_iou(box_cxcywh_to_xyxy(boxes), box_cxcywh_to_xyxy(target_boxes))
            costs.append(self.cost_bbox * bbox_cost + self.cost_class * class_cost + self.cost_giou * giou_cost)
        cost_matrix = torch.cat(costs, dim=-1).float().cpu()
        if not torch.isfinite(cost_matrix).all():
            cost_matrix = self._sanitize_cost_matrix(cost_matrix)
        return self._assign_compact_cost_matrix(cost_matrix, [len(target["boxes"]) for target in targets], group_detr)


class MultiLabelSetCriterion(SetCriterion):
    """RF-DETR's detection loss with every label of a matched object a positive.

    Annotations with exactly equal boxes are joined by :func:`join_box_labels` before matching, and the box count that
    normalizes the losses counts objects, not annotations. Requires the IoU-aware BCE classification loss
    (``ia_bce_loss=True``, the default) and supports detection only.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        """Create the criterion, with the arguments of :class:`~rfdetr.models.criterion.SetCriterion`.

        Raises:
            NotImplementedError: If ``ia_bce_loss`` is off.
        """
        super().__init__(*args, **kwargs)
        if not self.ia_bce_loss:
            raise NotImplementedError("Multi-label training needs ia_bce_loss=True, the default.")

    def _joined(self, outputs: dict[str, Any], targets: list[dict[str, Tensor]]) -> list[dict[str, Tensor]]:
        """Return the targets joined by box, unless they already are."""
        if all("label_sets" in target for target in targets):
            return targets
        return join_box_labels(targets, outputs["pred_logits"].shape[-1])

    def num_boxes_for_targets(self, outputs: dict[str, Any], targets: list[dict[str, Tensor]]) -> Tensor:
        """Compute the loss denominator of :class:`~rfdetr.models.criterion.SetCriterion` over objects, not
        annotations."""
        return super().num_boxes_for_targets(outputs, self._joined(outputs, targets))

    def forward(
        self,
        outputs: dict[str, Any],
        targets: list[dict[str, Tensor]],
        num_boxes: Tensor | float | None = None,
    ) -> dict[str, Tensor]:
        """Compute every configured loss, as :class:`~rfdetr.models.criterion.SetCriterion` does, for the joined
        targets."""
        return super().forward(outputs, self._joined(outputs, targets), num_boxes)

    def loss_labels(
        self,
        outputs: dict[str, Any],
        targets: list[dict[str, Tensor]],
        indices: list[tuple[Tensor, Tensor]],
        num_boxes: Tensor,
        log: bool = True,
        matched_targets: _MatchedTargets | None = None,
    ) -> dict[str, Tensor]:
        """IoU-aware BCE classification loss with a set of labels per matched object.

        Args:
            outputs: Model outputs with ``pred_logits`` and ``pred_boxes``.
            targets: Per-image targets as returned by :func:`join_box_labels`.
            indices: Per-image ``(query_indices, object_indices)`` from the matcher.
            num_boxes: Loss denominator.
            log: Also return ``class_error``, the percentage of matched detections whose top class is not one of the
                object's labels.
            matched_targets: The matched boxes, gathered once for this layer.

        Returns:
            ``loss_ce``, and ``class_error`` when ``log`` is set.
        """
        logits = outputs["pred_logits"]
        source_indices = (
            self._get_src_permutation_idx(indices) if matched_targets is None else matched_targets.source_indices
        )
        label_sets = torch.cat(
            [target["label_sets"][object_indices] for target, (_, object_indices) in zip(targets, indices)]
        )
        if matched_targets is None:
            target_boxes = torch.cat(
                [target["boxes"][object_indices] for target, (_, object_indices) in zip(targets, indices)]
            )
        else:
            target_boxes = matched_targets.boxes
        ious, _ = elementwise_box_iou(
            box_cxcywh_to_xyxy(outputs["pred_boxes"][source_indices].detach()), box_cxcywh_to_xyxy(target_boxes)
        )
        probabilities = logits.sigmoid()
        # The same target score per label as SetCriterion's IoU-aware BCE, here for every label of the object.
        aim = probabilities[source_indices].pow(self.focal_alpha) * ious.detach().pow(1 - self.focal_alpha).unsqueeze(
            -1
        )
        aim = aim.clamp(min=0.01).detach().to(logits.dtype)
        positive_weights = torch.zeros_like(logits)
        negative_weights = probabilities**2
        positive_weights[source_indices] = torch.where(label_sets, aim, torch.zeros_like(aim))
        negative_weights[source_indices] = torch.where(label_sets, 1 - aim, negative_weights[source_indices])
        loss_ce = negative_weights * logits - F.logsigmoid(logits) * (positive_weights + negative_weights)
        losses = {"loss_ce": loss_ce.sum() / num_boxes}
        if log:
            top_classes = logits[source_indices].argmax(-1, keepdim=True)
            correct = label_sets.gather(1, top_classes).float()
            losses["class_error"] = 100 - 100 * (correct.mean() if len(correct) else correct.sum())
        return losses
