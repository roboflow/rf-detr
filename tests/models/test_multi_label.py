# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Tests for multi-label detection training: several labels on one box."""

from typing import Any

import pytest
import torch
from pytest_mock import MockerFixture
from torch import Tensor

from rfdetr.config import RFDETRKeypointPreviewConfig, RFDETRNanoConfig, RFDETRSegNanoConfig, TrainConfig
from rfdetr.models.criterion import SetCriterion
from rfdetr.models.lwdetr import build_criterion_from_config
from rfdetr.models.matcher import HungarianMatcher
from rfdetr.models.multi_label import MultiLabelHungarianMatcher, MultiLabelSetCriterion, join_box_labels
from rfdetr.utilities.box_ops import box_cxcywh_to_xyxy, generalized_box_iou

NUM_CLASSES = 6
BOX_A = [0.3, 0.3, 0.1, 0.1]
BOX_B = [0.6, 0.6, 0.1, 0.1]
BOX_C = [0.5, 0.2, 0.2, 0.1]


def _criterion(criterion_class: type[SetCriterion], group_detr: int = 3, ia_bce_loss: bool = True) -> SetCriterion:
    """Build a detection criterion as the model builder does, with its matcher class to match.

    Examples:
        >>> type(_criterion(MultiLabelSetCriterion).matcher).__name__
        'MultiLabelHungarianMatcher'
    """
    matcher_class = MultiLabelHungarianMatcher if criterion_class is MultiLabelSetCriterion else HungarianMatcher
    return criterion_class(
        num_classes=NUM_CLASSES,
        matcher=matcher_class(cost_class=2, cost_bbox=5, cost_giou=2, focal_alpha=0.25),
        weight_dict={},
        focal_alpha=0.25,
        losses=["labels", "boxes", "cardinality"],
        group_detr=group_detr,
        ia_bce_loss=ia_bce_loss,
    )


def _outputs(seed: int = 0, images: int = 2, queries: int = 30) -> dict[str, Any]:
    """Random final, auxiliary and encoder outputs whose logits and boxes require gradients.

    Examples:
        >>> outputs = _outputs(images=1, queries=4)
        >>> outputs["pred_logits"].shape, outputs["pred_boxes"].shape, len(outputs["aux_outputs"])
        (torch.Size([1, 4, 6]), torch.Size([1, 4, 4]), 2)
    """
    generator = torch.Generator().manual_seed(seed)

    def layer() -> dict[str, Tensor]:
        """One layer's logits and boxes, drawn from the shared generator."""
        return {
            "pred_logits": (torch.randn(images, queries, NUM_CLASSES, generator=generator) - 2).requires_grad_(),
            "pred_boxes": (torch.rand(images, queries, 4, generator=generator) * 0.4 + 0.2).requires_grad_(),
        }

    return {**layer(), "aux_outputs": [layer(), layer()], "enc_outputs": layer()}


def _target(*annotations: tuple[list[float], int]) -> dict[str, Tensor]:
    """One image's target from ``(box, label)`` annotations.

    Examples:
        >>> target = _target((BOX_A, 0), (BOX_A, 4))
        >>> target["boxes"].shape, target["labels"].tolist()
        (torch.Size([2, 4]), [0, 4])
    """
    return {
        "boxes": torch.tensor([box for box, _ in annotations], dtype=torch.float32).reshape(-1, 4),
        "labels": torch.tensor([label for _, label in annotations], dtype=torch.long),
    }


class TestJoinBoxLabels:
    """Annotations with exactly equal boxes become one object."""

    def test_equal_boxes_become_one_object_with_all_labels(self) -> None:
        """Two labels on each of two boxes and one on a third give three objects, in order of first appearance."""
        targets = [_target((BOX_A, 0), (BOX_B, 1), (BOX_A, 4), (BOX_B, 5), (BOX_C, 0))]
        joined = join_box_labels(targets, NUM_CLASSES)[0]
        assert joined["boxes"].tolist() == torch.tensor([BOX_A, BOX_B, BOX_C]).tolist()
        assert joined["labels"].tolist() == [0, 1, 0]
        assert [row.nonzero().flatten().tolist() for row in joined["label_sets"]] == [[0, 4], [1, 5], [0]]

    def test_equal_boxes_of_different_images_stay_apart(self) -> None:
        """The same box in two images is one object in each image, not one object for both."""
        joined = join_box_labels([_target((BOX_A, 0)), _target((BOX_A, 4), (BOX_A, 1))], NUM_CLASSES)
        assert [row.nonzero().flatten().tolist() for row in joined[0]["label_sets"]] == [[0]]
        assert [row.nonzero().flatten().tolist() for row in joined[1]["label_sets"]] == [[1, 4]]

    def test_image_without_annotations_has_no_objects(self) -> None:
        """An empty target gives empty boxes and an empty label-set matrix of the right width."""
        joined = join_box_labels([_target()], NUM_CLASSES)[0]
        assert joined["boxes"].shape == (0, 4)
        assert joined["label_sets"].shape == (0, NUM_CLASSES)

    @pytest.mark.parametrize("key", ["masks", "keypoints", "valid"])
    def test_unsupported_target_raises(self, key: str) -> None:
        """A target with masks, keypoints or fixed-size padding is rejected by name."""
        with pytest.raises(NotImplementedError, match=key):
            join_box_labels([_target((BOX_A, 0)) | {key: torch.zeros(1)}], NUM_CLASSES)


class TestSingleLabelParity:
    """With one label per box, multi-label training is RF-DETR's own loss."""

    @pytest.mark.parametrize("training", [True, False])
    @pytest.mark.parametrize(
        "targets",
        [
            pytest.param([_target((BOX_A, 0), (BOX_B, 3)), _target((BOX_C, 5))], id="several-boxes"),
            pytest.param([_target((BOX_A, 2)), _target()], id="one-image-empty"),
            pytest.param([_target(), _target()], id="all-empty"),
        ],
    )
    def test_losses_and_gradients_match(self, training: bool, targets: list[dict[str, Tensor]]) -> None:
        """Every loss of every layer, and the gradients of logits and boxes, are the same numbers."""
        plain = _criterion(SetCriterion).train(training)
        multi_label = _criterion(MultiLabelSetCriterion).train(training)
        plain_outputs, multi_label_outputs = _outputs(), _outputs()
        expected = plain(plain_outputs, targets)
        actual = multi_label(multi_label_outputs, targets)
        assert expected.keys() == actual.keys()
        for name in expected:
            torch.testing.assert_close(actual[name], expected[name], msg=name)
        for outputs, losses in ((plain_outputs, expected), (multi_label_outputs, actual)):
            sum(value for key, value in losses.items() if key.startswith("loss")).backward()
        torch.testing.assert_close(multi_label_outputs["pred_logits"].grad, plain_outputs["pred_logits"].grad)
        torch.testing.assert_close(multi_label_outputs["pred_boxes"].grad, plain_outputs["pred_boxes"].grad)


class TestBatchesWithoutSharedBoxes:
    """A batch in which no two annotations of an image share a box takes RF-DETR's own path."""

    def test_matcher_and_loss_see_the_targets_unchanged(self, mocker: MockerFixture) -> None:
        """The targets reach the matcher without label sets, so HungarianMatcher matches them itself."""
        criterion = _criterion(MultiLabelSetCriterion, group_detr=1)
        matched = mocker.spy(HungarianMatcher, "forward")
        criterion(_outputs(), [_target((BOX_A, 0), (BOX_B, 3)), _target((BOX_A, 5))])
        assert matched.call_count == 4, "the final, two auxiliary and the encoder layers"
        assert all("label_sets" not in target for call in matched.call_args_list for target in call.args[2])


class TestMultiLabelMatcher:
    """The batched multi-label matcher."""

    def test_batched_costs_match_a_per_image_reference(self) -> None:
        """For a batch with shared boxes, each image's match is the optimal assignment of its own cost matrix."""
        from scipy.optimize import linear_sum_assignment

        matcher = MultiLabelHungarianMatcher(cost_class=2, cost_bbox=5, cost_giou=2, focal_alpha=0.25)
        outputs = {key: value.detach() for key, value in _outputs(seed=3, queries=12).items() if key.startswith("pred")}
        targets = join_box_labels(
            [_target((BOX_A, 0), (BOX_A, 4), (BOX_B, 1)), _target((BOX_C, 2), (BOX_C, 3))], NUM_CLASSES
        )
        for (queries, objects), logits, boxes, target in zip(
            matcher(outputs, targets), outputs["pred_logits"], outputs["pred_boxes"], targets, strict=True
        ):
            label_sets = target["label_sets"].float()
            class_cost = matcher._focal_classification_cost(logits) @ label_sets.T / label_sets.sum(1)
            giou = generalized_box_iou(box_cxcywh_to_xyxy(boxes), box_cxcywh_to_xyxy(target["boxes"]))
            cost = 5 * torch.cdist(boxes, target["boxes"], p=1) + 2 * class_cost - 2 * giou
            expected_queries, expected_objects = linear_sum_assignment(cost.numpy())
            assert (queries.tolist(), objects.tolist()) == (expected_queries.tolist(), expected_objects.tolist())


class TestMultiLabelLoss:
    """Several labels on one box train one detection."""

    def test_all_labels_of_an_object_rise_on_its_detection(self) -> None:
        """Gradient descent raises each object's labels on its matched detection and lowers every other score."""
        criterion = _criterion(MultiLabelSetCriterion, group_detr=1).eval()
        outputs = {key: value for key, value in _outputs(images=1).items() if key.startswith("pred")}
        with torch.no_grad():  # two detections that fit, since the loss aims for a score by how well the box fits
            outputs["pred_boxes"][0, :2] = torch.tensor([BOX_A, BOX_B])
        targets = [_target((BOX_A, 0), (BOX_A, 4), (BOX_B, 1))]
        [(queries, objects)] = criterion.matcher(outputs, join_box_labels(targets, NUM_CLASSES))
        criterion(outputs, targets)["loss_ce"].backward()
        gradient = outputs["pred_logits"].grad[0]
        query_of_object = {int(obj): int(query) for query, obj in zip(queries, objects)}
        for obj, labels in ((0, {0, 4}), (1, {1})):
            for label in range(NUM_CLASSES):
                assert (gradient[query_of_object[obj], label] < 0) == (label in labels)
        unmatched = [query for query in range(gradient.shape[0]) if query not in query_of_object.values()]
        assert (gradient[unmatched] > 0).all()

    def test_loss_is_normalized_by_objects(self) -> None:
        """Two labels on one box and one on another count as two boxes, not three."""
        criterion = _criterion(MultiLabelSetCriterion, group_detr=1).eval()
        targets = [_target((BOX_A, 0), (BOX_A, 4), (BOX_B, 1))]
        assert criterion.num_boxes_for_targets(_outputs(images=1), targets).item() == 2

    def test_matcher_prefers_the_detection_that_fits_all_labels(self) -> None:
        """Of three detections on one box, sure of one label each or fairly sure of both, the last is matched."""
        criterion = _criterion(MultiLabelSetCriterion, group_detr=1)
        logits = torch.full((1, 3, NUM_CLASSES), -4.0)
        logits[0, 0, 0] = logits[0, 1, 4] = 3.0
        logits[0, 2, 0] = logits[0, 2, 4] = 2.0
        outputs = {"pred_logits": logits, "pred_boxes": torch.tensor([[BOX_A, BOX_A, BOX_A]])}
        [(queries, _)] = criterion.matcher(outputs, join_box_labels([_target((BOX_A, 0), (BOX_A, 4))], NUM_CLASSES))
        assert queries.tolist() == [2]

    def test_training_learns_both_labels_on_one_detection(self) -> None:
        """Free logits and boxes trained on two doubly labelled boxes end with one detection per box, with both
        labels."""
        torch.manual_seed(0)
        criterion = _criterion(MultiLabelSetCriterion, group_detr=1).train()
        logits = torch.nn.Parameter(torch.randn(1, 8, NUM_CLASSES) - 3)
        boxes = torch.nn.Parameter(torch.rand(1, 8, 4) * 0.4 + 0.2)
        optimizer = torch.optim.Adam([logits, boxes], lr=0.05)
        targets = [_target((BOX_A, 0), (BOX_A, 4), (BOX_B, 1), (BOX_B, 4))]
        for _ in range(600):
            losses = criterion({"pred_logits": logits, "pred_boxes": boxes.clamp(0.01, 0.99)}, targets)
            optimizer.zero_grad()
            (losses["loss_ce"] + 5 * losses["loss_bbox"] + 2 * losses["loss_giou"]).backward()
            optimizer.step()
        detected = [set(row.nonzero().flatten().tolist()) for row in logits[0].sigmoid() > 0.5]
        assert sorted(sorted(labels) for labels in detected if labels) == [[0, 4], [1, 4]]

    def test_class_error_counts_any_label_of_the_object(self) -> None:
        """A detection whose top class is the object's second label is not a classification error."""
        criterion = _criterion(MultiLabelSetCriterion, group_detr=1).eval()
        logits = torch.full((1, 1, NUM_CLASSES), -4.0)
        logits[0, 0, 4] = 3.0
        outputs = {"pred_logits": logits, "pred_boxes": torch.tensor([[BOX_A]])}
        assert criterion(outputs, [_target((BOX_A, 0), (BOX_A, 4))])["class_error"].item() == 0

    def test_without_ia_bce_loss_raises(self) -> None:
        """The criterion needs the IoU-aware BCE classification loss."""
        with pytest.raises(NotImplementedError, match="ia_bce_loss"):
            _criterion(MultiLabelSetCriterion, ia_bce_loss=False)


class TestBuildCriterion:
    """``TrainConfig.multi_label`` selects the multi-label criterion and matcher."""

    def test_multi_label_builds_multi_label_criterion_and_matcher(self) -> None:
        """With the option on, the builder returns the multi-label criterion and matcher."""
        criterion, _ = build_criterion_from_config(
            RFDETRNanoConfig(num_classes=5, device="cpu"), TrainConfig(dataset_dir="data", multi_label=True)
        )
        assert type(criterion) is MultiLabelSetCriterion
        assert type(criterion.matcher) is MultiLabelHungarianMatcher

    def test_default_builds_rfdetr_criterion_and_matcher(self) -> None:
        """Without the option, the builder returns RF-DETR's own criterion and matcher, so the fast paths apply."""
        criterion, _ = build_criterion_from_config(
            RFDETRNanoConfig(num_classes=5, device="cpu"), TrainConfig(dataset_dir="data")
        )
        assert type(criterion) is SetCriterion
        assert type(criterion.matcher) is HungarianMatcher

    @pytest.mark.parametrize(
        ("model_config", "train_options", "unsupported"),
        [
            pytest.param(RFDETRSegNanoConfig(num_classes=5, device="cpu"), {}, "segmentation_head", id="segmentation"),
            pytest.param(
                RFDETRKeypointPreviewConfig(num_classes=1, device="cpu"), {}, "use_grouppose_keypoints", id="keypoints"
            ),
            pytest.param(
                RFDETRNanoConfig(num_classes=5, device="cpu", ia_bce_loss=False), {}, "ia_bce_loss", id="no-ia-bce"
            ),
            pytest.param(
                RFDETRNanoConfig(num_classes=5, device="cpu"), {"pad_targets_to": 8}, "pad_targets_to", id="padding"
            ),
        ],
    )
    def test_unsupported_options_raise(
        self, model_config: RFDETRNanoConfig, train_options: dict[str, Any], unsupported: str
    ) -> None:
        """Multi-label training with a segmentation or keypoint head, plain focal loss or padded targets names the
        option."""
        with pytest.raises(ValueError, match=unsupported):
            build_criterion_from_config(
                model_config, TrainConfig(dataset_dir="data", multi_label=True, **train_options)
            )
