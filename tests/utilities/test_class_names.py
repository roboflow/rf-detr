# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Tests for the class layout shared by native prediction and export metadata."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from rfdetr.assets.coco_classes import COCO_CLASS_NAMES
from rfdetr.utilities.class_names import PredictionLabels, class_id_to_name, prediction_labels


class TestPredictionLabels:
    """Verify the one derivation of names, logit slots, keypoint schema, and the class-ID map."""

    def test_training_args_define_the_layout(self) -> None:
        """Logit slots and the keypoint schema come from ``model.args`` when the context carries them.

        A background-first keypoint schema leaves slot 0 unnamed, so the class-ID map must follow the args rather than
        the number of class names or the config.
        """
        args = SimpleNamespace(num_classes=3, num_keypoints_per_class=[0, 17, 4])
        model = SimpleNamespace(
            class_names=["person", "car"],
            model=SimpleNamespace(args=args),
            model_config=SimpleNamespace(num_keypoints_per_class=[]),
        )

        labels = prediction_labels(model)

        assert labels == PredictionLabels(["person", "car"], 3, [0, 17, 4], {1: "person", 2: "car"})

    def test_missing_args_keep_coco_names_zero_indexed(self) -> None:
        """Without ``model.args``, preserve zero-indexed names separately from the configured head size."""
        model = SimpleNamespace(
            class_names=list(COCO_CLASS_NAMES),
            model=SimpleNamespace(),
            model_config=SimpleNamespace(num_classes=90, num_keypoints_per_class=[]),
        )

        labels = prediction_labels(model)

        assert labels == PredictionLabels(list(COCO_CLASS_NAMES), 90, [], dict(enumerate(COCO_CLASS_NAMES)))

    def test_missing_args_take_the_keypoint_schema_from_the_config(self) -> None:
        """Without ``model.args`` a keypoint model keeps the keypoint schema its config built the head with.

        Export metadata refuses a keypoint task with no keypoint schema, so an empty fallback would break the export of
        such a model; the config also keeps slot 0 unnamed for a background-first schema.
        """
        model = SimpleNamespace(
            class_names=["person"],
            model=SimpleNamespace(),
            model_config=SimpleNamespace(num_keypoints_per_class=[0, 17]),
        )

        labels = prediction_labels(model)

        assert labels == PredictionLabels(["person"], 1, [0, 17], {1: "person"})


class TestClassIdToNameBackgroundFirst:
    """Verify both name lists a background-first keypoint model can carry."""

    @pytest.mark.parametrize(
        ("names", "expected"),
        [
            pytest.param(["", "person"], {0: "", 1: "person"}, id="one-per-slot-with-unused-slot"),
            pytest.param(["box", "person"], {0: "box", 1: "person"}, id="one-per-slot-with-box-class"),
            pytest.param(["person"], {1: "person"}, id="one-per-keypoint-class"),
        ],
    )
    def test_names_land_on_their_class_ids(self, names: list[str], expected: dict[int, str]) -> None:
        """A list as long as the schema is read per slot, as training writes it; a shorter one skips slot 0."""
        assert class_id_to_name(names, 2, [0, 17]) == expected

    def test_names_per_row_past_short_schema_land_on_rows(self) -> None:
        """A head with more class rows than the schema lists, and a name for each row, labels every row by position."""
        names = ["box", "person", "dog"]

        assert class_id_to_name(names, 3, [0, 17]) == {0: "box", 1: "person", 2: "dog"}

    @pytest.mark.parametrize(
        "args",
        [
            pytest.param(SimpleNamespace(num_classes=2, num_keypoints_per_class=[0, 17]), id="two-class-head"),
            pytest.param(SimpleNamespace(num_classes=80, num_keypoints_per_class=[0, 17]), id="head-as-wide-as-names"),
            pytest.param(None, id="no-args"),
        ],
    )
    def test_default_coco_names_still_label_keypoint_slot_as_person(self, args: SimpleNamespace | None) -> None:
        """A model that stores no names falls back to the COCO list, whose first entry belongs to the keypoint slot."""
        model = SimpleNamespace(
            class_names=list(COCO_CLASS_NAMES),
            model=SimpleNamespace(args=args),
            model_config=SimpleNamespace(num_keypoints_per_class=[0, 17]),
        )

        assert prediction_labels(model).class_id_to_name == {1: "person"}


class TestClassIdToNameOrder:
    """Verify the order that a per-class ``predict`` threshold relies on to find a class from its raw ID."""

    @pytest.mark.parametrize(
        ("names", "num_classes", "num_keypoints_per_class"),
        [
            pytest.param(["cat", "dog", "cat"], 3, [], id="plain-with-a-repeated-name"),
            pytest.param(list(COCO_CLASS_NAMES), 90, [], id="sparse-coco"),
            pytest.param(["person", "car"], 3, [0, 17, 4], id="background-first-keypoints"),
        ],
    )
    def test_ascending_class_ids_follow_the_order_of_class_names(
        self, names: list[str], num_classes: int, num_keypoints_per_class: list[int]
    ) -> None:
        """The *i*-th smallest class ID belongs to ``class_names[i]``, even when two classes share a name."""
        mapping = class_id_to_name(names, num_classes, num_keypoints_per_class)

        assert [mapping[class_id] for class_id in sorted(mapping)] == names
