# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Regression tests for required dataset-builder pipeline options and forwarding."""

import types
from collections.abc import Callable
from pathlib import Path
from typing import Any, get_args
from unittest.mock import MagicMock, patch

import pytest

from rfdetr._namespace import _namespace_from_configs
from rfdetr.config import DatasetFile, ModelConfig, RFDETRSegSmallConfig, RFDETRSmallConfig, TrainConfig
from rfdetr.datasets import _DATASET_BUILDERS, build_dataset
from rfdetr.datasets.coco import build_coco, build_roboflow_from_coco
from rfdetr.datasets.o365 import O365_MAX_IMAGE_PIXELS, build_o365_raw
from rfdetr.datasets.yolo import build_roboflow_from_yolo

ALL_REQUIRED_PIPELINE_OPTIONS = (
    "square_resize_div_64",
    "segmentation_head",
    "multi_scale",
    "expanded_scales",
    "patch_size",
    "num_windows",
)
O365_REQUIRED_PIPELINE_OPTIONS = tuple(
    option for option in ALL_REQUIRED_PIPELINE_OPTIONS if option != "segmentation_head"
)


def _training_namespace(model_config: ModelConfig, dataset_dir: str = "/fake/dataset") -> types.SimpleNamespace:
    """Build the merged model/train namespace passed to dataset builders.

    Args:
        model_config: Architecture config supplying model-dependent options.
        dataset_dir: Dataset root recorded on the namespace.

    Returns:
        Namespace carrying the fields consumed by dataset builders.

    Examples:
        >>> namespace = _training_namespace(RFDETRSmallConfig())
        >>> (namespace.multi_scale, namespace.num_windows, namespace.square_resize_div_64)
        ('per-batch', 2, True)
    """
    return _namespace_from_configs(model_config, TrainConfig(dataset_dir=dataset_dir))


@patch("rfdetr.datasets.coco.CocoDetection", return_value=MagicMock())
@patch("rfdetr.datasets.coco.make_coco_transforms")
@patch("rfdetr.datasets.coco.make_coco_transforms_square_div_64")
@patch("rfdetr.datasets.coco.logger")
@patch("rfdetr.datasets.coco.Path")
def _call_coco_builder(
    args: Any,
    mock_path: MagicMock,
    _mock_logger: MagicMock,
    mock_square: MagicMock,
    mock_plain: MagicMock,
    mock_dataset: MagicMock,
    *,
    resolution: int | tuple[int, int] = 512,
) -> dict[str, Any]:
    """Run the standard COCO builder with external dataset operations mocked.

    Args:
        args: Namespace forwarded to the builder.
        resolution: Base resolution: a side length, or ``(height, width)``.

    Returns:
        Captured transform and dataset arguments.

    Examples:
        >>> captured = _call_coco_builder(_training_namespace(RFDETRSmallConfig()))
        >>> captured["transform_kwargs"]["num_windows"]
        2
    """
    mock_path.return_value.exists.return_value = True
    mock_square.return_value = mock_plain.return_value = MagicMock()
    build_coco("train", args, resolution=resolution)

    used = mock_square if mock_square.called else mock_plain
    return {
        "square_resize_used": mock_square.called,
        "transform_resolution": used.call_args.args[1],
        "transform_kwargs": used.call_args.kwargs,
        "dataset_kwargs": mock_dataset.call_args.kwargs,
    }


@patch("rfdetr.datasets.coco.CocoDetection", return_value=MagicMock())
@patch("rfdetr.datasets.coco.make_coco_transforms")
@patch("rfdetr.datasets.coco.make_coco_transforms_square_div_64")
@patch("rfdetr.datasets.coco.logger")
@patch("rfdetr.datasets.coco.Path")
def _call_roboflow_coco_builder(
    args: Any,
    mock_path: MagicMock,
    _mock_logger: MagicMock,
    mock_square: MagicMock,
    mock_plain: MagicMock,
    mock_dataset: MagicMock,
    *,
    resolution: int | tuple[int, int] = 512,
) -> dict[str, Any]:
    """Run the Roboflow COCO builder with external dataset operations mocked.

    Args:
        args: Namespace forwarded to the builder.
        resolution: Base resolution: a side length, or ``(height, width)``.

    Returns:
        Captured transform and dataset arguments.

    Examples:
        >>> captured = _call_roboflow_coco_builder(_training_namespace(RFDETRSmallConfig()))
        >>> captured["transform_kwargs"]["multi_scale"]
        True
    """
    mock_path.return_value.exists.return_value = True
    mock_square.return_value = mock_plain.return_value = MagicMock()
    build_roboflow_from_coco("train", args, resolution=resolution)

    used = mock_square if mock_square.called else mock_plain
    return {
        "square_resize_used": mock_square.called,
        "transform_resolution": used.call_args.args[1],
        "transform_kwargs": used.call_args.kwargs,
        "dataset_kwargs": mock_dataset.call_args.kwargs,
    }


@patch("rfdetr.datasets.yolo.YoloDetection", return_value=MagicMock())
@patch("rfdetr.datasets.yolo.make_coco_transforms")
@patch("rfdetr.datasets.yolo.make_coco_transforms_square_div_64")
@patch("rfdetr.datasets.yolo._resolve_yolo_split_dirs_with_notes")
@patch("rfdetr.datasets.yolo.Path")
def _call_yolo_builder(
    args: Any,
    mock_path: MagicMock,
    mock_resolve_split_dirs: MagicMock,
    mock_square: MagicMock,
    mock_plain: MagicMock,
    mock_dataset: MagicMock,
    *,
    resolution: int | tuple[int, int] = 512,
) -> dict[str, Any]:
    """Run the YOLO builder with filesystem and dataset operations mocked.

    Args:
        args: Namespace forwarded to the builder.
        resolution: Base resolution: a side length, or ``(height, width)``.

    Returns:
        Captured transform and dataset arguments.

    Examples:
        >>> captured = _call_yolo_builder(_training_namespace(RFDETRSmallConfig()))
        >>> captured["transform_kwargs"]["expanded_scales"]
        True
    """
    mock_path.return_value.exists.return_value = True
    mock_resolve_split_dirs.return_value = ((MagicMock(), MagicMock()), ())
    mock_square.return_value = mock_plain.return_value = MagicMock()
    build_roboflow_from_yolo("train", args, resolution=resolution)

    used = mock_square if mock_square.called else mock_plain
    return {
        "square_resize_used": mock_square.called,
        "transform_resolution": used.call_args.args[1],
        "transform_kwargs": used.call_args.kwargs,
        "dataset_kwargs": mock_dataset.call_args.kwargs,
    }


@patch("rfdetr.datasets.o365.CocoDetection", return_value=MagicMock())
@patch("rfdetr.datasets.o365.make_coco_transforms")
@patch("rfdetr.datasets.o365.make_coco_transforms_square_div_64")
def _call_o365_builder(
    args: Any,
    mock_square: MagicMock,
    mock_plain: MagicMock,
    mock_dataset: MagicMock,
    *,
    resolution: int | tuple[int, int] = 512,
) -> dict[str, Any]:
    """Run the Object365 builder with dataset and transform operations mocked.

    Args:
        args: Namespace forwarded to the builder.
        resolution: Base resolution: a side length, or ``(height, width)``.

    Returns:
        Captured transform and dataset arguments.

    Examples:
        >>> captured = _call_o365_builder(_training_namespace(RFDETRSmallConfig()))
        >>> captured["transform_kwargs"]["multi_scale"]
        True
    """
    mock_square.return_value = mock_plain.return_value = MagicMock()
    build_o365_raw("train", args, resolution=resolution)

    used = mock_square if mock_square.called else mock_plain
    return {
        "square_resize_used": mock_square.called,
        "transform_resolution": used.call_args.args[1],
        "transform_kwargs": used.call_args.kwargs,
        "dataset_kwargs": mock_dataset.call_args.kwargs,
    }


BuilderCall = Callable[..., dict[str, Any]]
BUILDER_CONTRACTS: tuple[tuple[str, BuilderCall, tuple[str, ...]], ...] = (
    ("coco", _call_coco_builder, ALL_REQUIRED_PIPELINE_OPTIONS),
    ("roboflow-coco", _call_roboflow_coco_builder, ALL_REQUIRED_PIPELINE_OPTIONS),
    ("yolo", _call_yolo_builder, ALL_REQUIRED_PIPELINE_OPTIONS),
    ("o365", _call_o365_builder, O365_REQUIRED_PIPELINE_OPTIONS),
)
MISSING_OPTION_CASES = tuple(
    pytest.param(builder, option, id=f"{name}-{option}")
    for name, builder, required_options in BUILDER_CONTRACTS
    for option in required_options
)


class TestPipelineOptionsHaveNoSilentFallback:
    """Every builder-consumed pipeline option must be present on its namespace."""

    @pytest.fixture
    def complete_namespace(self, tmp_path: Path) -> types.SimpleNamespace:
        """Provide a complete training namespace rooted in a temporary directory.

        Examples:
            Pytest fixture functions cannot be called directly outside fixture injection.
            >>> TestPipelineOptionsHaveNoSilentFallback().complete_namespace(Path("."))  # doctest: +SKIP
        """
        return _training_namespace(RFDETRSmallConfig(), dataset_dir=str(tmp_path))

    @pytest.mark.parametrize("builder,missing_option", MISSING_OPTION_CASES)
    def test_builder_raises_for_each_missing_required_option(
        self,
        complete_namespace: types.SimpleNamespace,
        builder: BuilderCall,
        missing_option: str,
    ) -> None:
        """Removing any consumed option must raise for that exact field."""
        delattr(complete_namespace, missing_option)

        with pytest.raises(AttributeError, match=missing_option):
            builder(complete_namespace, resolution=512)


def test_o365_builder_raises_pixel_limit_for_its_dataset_only() -> None:
    """Object365 passes its raised pixel limit to its own dataset instead of setting it process-wide (#1716)."""
    captured = _call_o365_builder(_training_namespace(RFDETRSmallConfig()))

    assert captured["dataset_kwargs"]["max_image_pixels"] == O365_MAX_IMAGE_PIXELS


@pytest.mark.parametrize(
    "builder",
    [
        pytest.param(_call_coco_builder, id="coco"),
        pytest.param(_call_roboflow_coco_builder, id="roboflow-coco"),
        pytest.param(_call_yolo_builder, id="yolo"),
        pytest.param(_call_o365_builder, id="o365"),
    ],
)
def test_builder_passes_num_channels_to_its_dataset(builder: BuilderCall) -> None:
    """Every builder tells its dataset how many channels the model takes (#1727)."""
    captured = builder(_training_namespace(RFDETRSmallConfig(num_channels=4)))

    assert captured["dataset_kwargs"]["num_channels"] == 4


class TestConfigValuesReachTheTransformPipeline:
    """Builders must forward configured values instead of transform defaults."""

    @pytest.mark.parametrize(
        "builder",
        [
            pytest.param(_call_coco_builder, id="coco"),
            pytest.param(_call_roboflow_coco_builder, id="roboflow-coco"),
            pytest.param(_call_yolo_builder, id="yolo"),
            pytest.param(_call_o365_builder, id="o365"),
        ],
    )
    @pytest.mark.parametrize("square_resize_div_64", [True, False])
    @pytest.mark.parametrize("resolution", [512, (320, 448), (448, 320)])
    def test_builder_selects_configured_resize_branch(
        self,
        builder: BuilderCall,
        square_resize_div_64: bool,
        resolution: int | tuple[int, int],
    ) -> None:
        """The configured square-resize flag selects the matching branch, which receives the resolution unchanged."""
        namespace = _training_namespace(RFDETRSmallConfig())
        namespace.square_resize_div_64 = square_resize_div_64

        captured = builder(namespace, resolution=resolution)

        assert captured["square_resize_used"] is square_resize_div_64
        assert captured["transform_resolution"] == resolution

    @pytest.mark.parametrize(
        "builder",
        [
            pytest.param(_call_coco_builder, id="coco"),
            pytest.param(_call_roboflow_coco_builder, id="roboflow-coco"),
            pytest.param(_call_yolo_builder, id="yolo"),
            pytest.param(_call_o365_builder, id="o365"),
        ],
    )
    @pytest.mark.parametrize(
        "namespace_option,configured_value,transform_option,expected_value",
        [
            ("multi_scale", "per-batch", "multi_scale", True),
            ("multi_scale", "per-sample", "multi_scale", True),
            ("multi_scale", "off", "multi_scale", False),
            ("multi_scale", True, "multi_scale", True),
            ("multi_scale", False, "multi_scale", False),
            ("expanded_scales", True, "expanded_scales", True),
            ("expanded_scales", False, "expanded_scales", False),
            ("multi_scale", "per-batch", "skip_random_resize", True),
            ("multi_scale", "per-sample", "skip_random_resize", False),
            ("multi_scale", True, "skip_random_resize", True),
            ("patch_size", 12, "patch_size", 12),
            ("num_windows", 3, "num_windows", 3),
        ],
    )
    @pytest.mark.parametrize("square_resize_div_64", [True, False])
    def test_builder_forwards_each_geometry_option(
        self,
        builder: BuilderCall,
        namespace_option: str,
        configured_value: bool | int | str,
        transform_option: str,
        expected_value: bool | int,
        square_resize_div_64: bool,
    ) -> None:
        """Each configured geometry value must reach the transform unchanged or intentionally inverted."""
        namespace = _training_namespace(RFDETRSmallConfig())
        namespace.square_resize_div_64 = square_resize_div_64
        setattr(namespace, namespace_option, configured_value)

        captured = builder(namespace, resolution=512)

        assert captured["transform_kwargs"][transform_option] == expected_value

    @pytest.mark.parametrize(
        "builder",
        [
            pytest.param(_call_coco_builder, id="coco"),
            pytest.param(_call_roboflow_coco_builder, id="roboflow-coco"),
            pytest.param(_call_yolo_builder, id="yolo"),
            pytest.param(_call_o365_builder, id="o365"),
        ],
    )
    @pytest.mark.parametrize("square_resize_div_64", [True, False])
    def test_builder_forwards_uint8_transfer(self, builder: BuilderCall, square_resize_div_64: bool) -> None:
        """``uint8_transfer`` reaches the transform on both resize branches of every map-style training builder."""
        namespace = _training_namespace(RFDETRSmallConfig())
        namespace.square_resize_div_64 = square_resize_div_64
        namespace.uint8_transfer = True

        captured = builder(namespace, resolution=512)

        assert captured["transform_kwargs"]["uint8_transfer"] is True

    def test_o365_does_not_consume_segmentation_option(self) -> None:
        """Object365's documented detection-only builder must not require or forward mask configuration."""
        namespace = _training_namespace(RFDETRSegSmallConfig())
        del namespace.segmentation_head

        captured = _call_o365_builder(namespace)

        assert "include_masks" not in captured["dataset_kwargs"]

    @pytest.mark.parametrize(
        "builder",
        [
            pytest.param(_call_coco_builder, id="coco"),
            pytest.param(_call_roboflow_coco_builder, id="roboflow-coco"),
            pytest.param(_call_yolo_builder, id="yolo"),
        ],
    )
    def test_segmentation_builders_forward_masks(self, builder: BuilderCall) -> None:
        """Every segmentation-capable builder must enable masks for a segmentation model."""
        captured = builder(_training_namespace(RFDETRSegSmallConfig()), resolution=512)
        assert captured["dataset_kwargs"]["include_masks"] is True


class TestDatasetBuilderRegistry:
    """``build_dataset`` dispatches through the registry keyed by ``TrainConfig.dataset_file``."""

    def test_registry_matches_the_typed_dataset_file_names(self) -> None:
        """Every ``DatasetFile`` literal has a builder and every builder has a literal."""
        assert set(_DATASET_BUILDERS) == set(get_args(DatasetFile))

    @pytest.mark.parametrize("dataset_file", list(get_args(DatasetFile)))
    def test_build_dataset_calls_the_registered_builder(self, dataset_file: str) -> None:
        """Each name routes to its registry entry with the call arguments forwarded unchanged."""
        namespace = types.SimpleNamespace(dataset_file=dataset_file)
        sentinel = MagicMock(name="dataset")
        builder = MagicMock(return_value=sentinel)

        with patch.dict(_DATASET_BUILDERS, {dataset_file: builder}):
            assert build_dataset("train", namespace, 512) is sentinel

        builder.assert_called_once_with("train", namespace, 512)

    def test_build_dataset_rejects_unknown_dataset_file(self) -> None:
        """An unregistered name raises and lists the accepted names."""
        namespace = types.SimpleNamespace(dataset_file="parquet")

        with pytest.raises(ValueError, match="parquet.*coco"):
            build_dataset("train", namespace, 512)
