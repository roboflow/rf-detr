# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Tests for the format-independent export preparation shared by every exporter.

``prepare_export_graph`` is the single producer of the graph all seven formats consume, so a mistake here reaches every
format at once — which is exactly why the work was pulled out of ``RFDETR.export()`` in the first place.
"""

from __future__ import annotations

import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from PIL import Image
from pytest_mock import MockerFixture

from rfdetr.detr import RFDETR
from rfdetr.export.prepare import (
    ExportGraph,
    make_infer_image,
    prepare_export_graph,
    resolve_output_names,
    validate_export_shape,
)
from tests._markers import _requires_onnx
from tests._oriented_photo import upright_reference, write_oriented_photo
from tests.export.helpers import _DummyCoreModel, _make_export_model, _make_tensorrt_export_model


class _DetectorStub(torch.nn.Module):
    """Minimal detector returning the output mapping the export preparation expects.

    Examples:
        >>> sorted(_DetectorStub()(torch.zeros(1, 3, 8, 8)))
        ['pred_boxes', 'pred_logits']
    """

    def forward(self, images: torch.Tensor) -> dict[str, torch.Tensor]:
        """Return one box and one logit row per image, ignoring pixel content."""
        batch = images.shape[0]
        return {"pred_boxes": torch.zeros(batch, 1, 4), "pred_logits": torch.zeros(batch, 1, 2)}


def _make_model_config(
    *, segmentation_head: bool = False, use_grouppose_keypoints: bool = False, projector_scale: list[str] | None = None
) -> types.SimpleNamespace:
    """Build the subset of a model config the export preparation reads.

    Args:
        segmentation_head: Whether the model predicts masks.
        use_grouppose_keypoints: Whether the model predicts keypoints.
        projector_scale: Feature levels the backbone projects.

    Returns:
        A namespace satisfying the preparation's structural config protocol.

    Examples:
        >>> _make_model_config(segmentation_head=True).segmentation_head
        True
    """
    return types.SimpleNamespace(
        num_channels=3,
        projector_scale=projector_scale or ["P4"],
        segmentation_head=segmentation_head,
        use_grouppose_keypoints=use_grouppose_keypoints,
    )


class TestResolveOutputNames:
    """Naming the graph's outputs for the model's task."""

    @pytest.mark.parametrize(
        "config_kwargs, expected",
        [
            pytest.param({}, ["dets", "labels"], id="detection"),
            pytest.param({"segmentation_head": True}, ["dets", "labels", "masks"], id="segmentation"),
            pytest.param({"use_grouppose_keypoints": True}, ["dets", "labels", "keypoints"], id="keypoints"),
        ],
    )
    def test_full_detector_names_its_task_specific_output(self, config_kwargs: dict, expected: list[str]) -> None:
        """A full-detector export names ``dets``/``labels`` plus the output its task adds.

        Consumers of an exported model match outputs by name (ONNX/TFLite) or by position (CoreML/OpenVINO), so losing
        the third name silently mislabels masks or keypoints as something else — for every format at once.
        """
        assert resolve_output_names(_make_model_config(**config_kwargs), backbone_only=False, backbone=None) == expected

    def test_backbone_export_names_one_output_per_projector_scale(self) -> None:
        """A backbone-only export emits one feature name per configured projector scale."""
        config = _make_model_config(projector_scale=["P3", "P4", "P5"])
        backbone = types.SimpleNamespace(cross_attn_projector=None)

        names = resolve_output_names(config, backbone_only=True, backbone=backbone)

        assert names == ["features", "features_1", "features_2"]

    def test_cross_attention_levels_follow_the_primary_levels(self) -> None:
        """A backbone with a separate cross-attention projector appends those levels after the primary ones."""
        config = _make_model_config(projector_scale=["P4"])
        backbone = types.SimpleNamespace(cross_attn_projector=object())

        names = resolve_output_names(config, backbone_only=True, backbone=backbone)

        assert names == ["features", "cross_attn_features"]

    def test_backbone_export_without_a_backbone_is_rejected(self) -> None:
        """Asking for backbone-only names without the backbone is a programming error, not a silent empty list."""
        with pytest.raises(ValueError, match="backbone must be provided"):
            resolve_output_names(_make_model_config(), backbone_only=True, backbone=None)


#: Skip a test node that checks the fallback taken when CUDA is requested but absent.
_requires_no_cuda = pytest.mark.skipif(
    torch.cuda.is_available(), reason="exercises the CUDA-requested-but-unavailable fallback"
)


class TestPrepareExportGraph:
    """Building the traceable graph every format is handed."""

    def test_returns_a_graph_matching_the_requested_shape(self) -> None:
        """The prepared graph carries the example input, names and shape the caller asked for."""
        graph = prepare_export_graph(_DetectorStub(), _make_model_config(), shape=(16, 16), device="cpu")

        assert isinstance(graph, ExportGraph)
        assert (graph.input_tensors.shape, graph.input_names, graph.output_names, graph.shape) == (
            torch.Size([1, 3, 16, 16]),
            ("input",),
            ("dets", "labels"),
            (16, 16),
        )

    def test_static_export_carries_no_dynamic_axes(self) -> None:
        """Without ``dynamic_batch`` the graph is fully static, which is what the fixed-shape formats require."""
        graph = prepare_export_graph(_DetectorStub(), _make_model_config(), shape=(16, 16), device="cpu")

        assert graph.dynamic_axes is None

    def test_dynamic_batch_marks_every_input_and_output(self) -> None:
        """``dynamic_batch`` marks axis 0 of every graph input and output, not just the input."""
        graph = prepare_export_graph(
            _DetectorStub(), _make_model_config(), shape=(16, 16), device="cpu", dynamic_batch=True
        )

        assert graph.dynamic_axes == {"input": {0: "batch"}, "dets": {0: "batch"}, "labels": {0: "batch"}}

    def test_graph_is_left_on_cpu(self) -> None:
        """Every backend traces on CPU, so the prepared example input must be there regardless of the run device."""
        graph = prepare_export_graph(_DetectorStub(), _make_model_config(), shape=(16, 16), device="cpu")

        assert graph.input_tensors.device.type == "cpu"

    @_requires_no_cuda
    def test_falls_back_to_cpu_when_cuda_is_requested_but_absent(self) -> None:
        """Requesting CUDA on a machine without it falls back to CPU (with a warning) instead of raising.

        The fallback has to happen before the example input is allocated, not just before the sanity pass: allocating on
        an unavailable device surfaces as a bare ``Torch not compiled with CUDA enabled`` from deep inside torch, which
        tells the user nothing about the export they asked for.
        """
        graph = prepare_export_graph(_DetectorStub(), _make_model_config(), shape=(16, 16), device="cuda")

        assert graph.input_tensors.device.type == "cpu"


class _WeightedDetectorStub(_DetectorStub):
    """``_DetectorStub`` with a weight, so that moving it to an absent device fails as a real model does.

    Examples:
        >>> [parameter.device.type for parameter in _WeightedDetectorStub().parameters()]
        ['cpu']
    """

    def __init__(self) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(1))


class _ModelOnFullAccelerator(_DummyCoreModel):
    """Core model on an accelerator with room for one model, whose copy runs out of memory part-way through its move.

    Like ``nn.Module.to()``, a failed move is not undone: the model keeps the memory it took until it is moved away.

    Args:
        occupants: Who holds accelerator memory, for a copy; ``None`` for the live model, which holds it alone.

    Examples:
        >>> live = _ModelOnFullAccelerator()
        >>> live.occupants == [live], live.to("cpu").occupants
        (True, [])
    """

    def __init__(self, occupants: list[object] | None = None) -> None:
        super().__init__()
        self.is_copy = occupants is not None
        self.occupants = [self] if occupants is None else occupants

    def __deepcopy__(self, memo: dict[int, object]) -> _ModelOnFullAccelerator:
        return _ModelOnFullAccelerator(self.occupants)

    def to(self, device: str, *_args: object, **_kwargs: object) -> _ModelOnFullAccelerator:
        if self in self.occupants:
            self.occupants.remove(self)
        if device == "cpu":
            return self
        self.occupants.append(self)
        if self.is_copy:
            raise torch.OutOfMemoryError("no memory left for the copy")
        if len(self.occupants) > 1:
            raise torch.OutOfMemoryError("no memory left to restore the live model")
        return self


class TestExportDeviceHandling:
    """Where ``RFDETR.export()`` runs, and where it leaves the live model."""

    @_requires_onnx
    @_requires_no_cuda
    def test_cuda_configured_model_exports_on_a_host_without_cuda(self, mocker: MockerFixture, tmp_path: Path) -> None:
        """A CUDA-configured model exports on the CPU, and its weights stay there."""
        model = _make_export_model(core_model=_WeightedDetectorStub(), device="cuda")
        convert = mocker.patch(
            "rfdetr.export._onnx.exporter.OnnxExporter._convert", return_value=str(tmp_path / "model.onnx")
        )

        RFDETR.export(model, output_dir=str(tmp_path), shape=(14, 14))

        convert.assert_called_once()
        assert model.model.model.weight.device.type == "cpu"

    @_requires_onnx
    def test_failed_copy_returns_the_live_model_to_its_device(self, mocker: MockerFixture, tmp_path: Path) -> None:
        """A copy that raises after the staging move to CPU still leaves the live model on its own device."""
        # Not "cpu", the staging target, or the move sequence would look the same without the restore.
        model = _make_tensorrt_export_model(device="meta")
        mocker.patch("rfdetr.detr._export.deepcopy", side_effect=RuntimeError("copy failed"))

        with pytest.raises(RuntimeError, match="copy failed"):
            RFDETR.export(model, output_dir=str(tmp_path), shape=(14, 14))

        assert model.model.model.to_calls == ["cpu", "meta"]

    @_requires_onnx
    def test_copy_out_of_memory_leaves_room_to_restore_live_model(self, tmp_path: Path) -> None:
        """A copy that fills the accelerator is taken off it first, so the live model returns and its error is kept."""
        live = _ModelOnFullAccelerator()
        model = _make_export_model(core_model=live, device="meta")

        with pytest.raises(torch.OutOfMemoryError, match="no memory left for the copy"):
            RFDETR.export(model, output_dir=str(tmp_path), shape=(14, 14))

        assert live.occupants == [live]

    @_requires_onnx
    def test_failed_restore_keeps_export_error_and_live_model_whole(self, tmp_path: Path) -> None:
        """With no room for the live model either, the export's own error is raised and the model stays on the CPU.

        A new model is on the CPU until its first prediction, so an export that finds the accelerator full fails to
        place the copy and then the live model, for the same reason. The second failure must not hide the first, nor
        leave the live weights split across devices.
        """
        live = _ModelOnFullAccelerator()
        live.occupants[:] = ["another process"]
        model = _make_export_model(core_model=live, device="meta")

        with pytest.raises(torch.OutOfMemoryError, match="no memory left for the copy"):
            RFDETR.export(model, output_dir=str(tmp_path), shape=(14, 14))

        assert live.occupants == ["another process"]

    @_requires_onnx
    def test_failed_restore_after_finished_export_returns_artifact(self, mocker: MockerFixture, tmp_path: Path) -> None:
        """A finished export still returns its artifact when the live model has no room to go back to its device."""
        live = _ModelOnFullAccelerator()
        live.occupants[:] = ["another process"]
        copy = _DummyCoreModel()
        mocker.patch("rfdetr.detr._export.deepcopy", return_value=copy)
        graph = types.SimpleNamespace(model=copy, metadata=None)
        mocker.patch("rfdetr.export.prepare.prepare_export_graph", return_value=graph)
        mocker.patch("rfdetr.export._onnx.exporter.OnnxExporter._convert", return_value=str(tmp_path / "model.onnx"))
        model = _make_export_model(core_model=live, device="meta")

        artifact = RFDETR.export(model, output_dir=str(tmp_path), shape=(14, 14))

        assert artifact == tmp_path / "model.onnx"
        assert live.occupants == ["another process"]


class _ShapeAwareEncoderStub(torch.nn.Module):
    """Stand-in for a registered non-DINOv2 encoder that bakes its position embeddings per export shape.

    Examples:
        >>> encoder = _ShapeAwareEncoderStub()
        >>> encoder.set_export_shape((32, 48))
        >>> encoder.export_shapes
        [(32, 48)]
    """

    def __init__(self) -> None:
        super().__init__()
        self.export_shapes: list[tuple[int, int]] = []

    def set_export_shape(self, shape: tuple[int, int]) -> None:
        """Record the shape export preparation froze this encoder to."""
        self.export_shapes.append(shape)


class _DetectorWithEncoderStub(_DetectorStub):
    """Detector stub holding a shape-aware encoder somewhere in its module tree.

    Examples:
        >>> type(_DetectorWithEncoderStub().backbone[0].encoder).__name__
        '_ShapeAwareEncoderStub'
    """

    def __init__(self) -> None:
        super().__init__()
        self.backbone = torch.nn.ModuleList([torch.nn.Module()])
        self.backbone[0].encoder = _ShapeAwareEncoderStub()


class TestExportShapeFreeze:
    """Non-DINOv2 encoders opt in to the export-shape freeze through ``set_export_shape``."""

    def test_set_export_shape_is_called_with_the_export_shape(self) -> None:
        """set_export_shape is called with the export shape."""
        model = _DetectorWithEncoderStub()

        prepare_export_graph(model, _make_model_config(), shape=(32, 48), device="cpu")

        assert model.backbone[0].encoder.export_shapes == [(32, 48)]


class _ForwardingWrapperStub(torch.nn.Module):
    """Wrapper that forwards unknown attributes to the module it wraps, as PEFT's ``PeftModel`` does.

    Examples:
        >>> _ForwardingWrapperStub(_ShapeAwareEncoderStub()).export_shapes
        []
    """

    def __init__(self, inner: torch.nn.Module) -> None:
        super().__init__()
        self.inner = inner

    def __getattr__(self, name: str) -> Any:
        """Return this module's attribute, or else the wrapped module's."""
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self.inner, name)


class TestExportShapeFreezeThroughWrappers:
    """A wrapper that forwards attributes must not freeze the wrapped encoder a second time."""

    def test_forwarding_wrapper_does_not_repeat_the_freeze(self) -> None:
        """A forwarding wrapper around the encoder does not repeat the shape freeze."""
        model = _DetectorWithEncoderStub()
        encoder = model.backbone[0].encoder
        model.backbone[0].encoder = _ForwardingWrapperStub(encoder)

        prepare_export_graph(model, _make_model_config(), shape=(32, 48), device="cpu")

        assert encoder.export_shapes == [(32, 48)]


class TestValidateExportShapeDefault:
    """With no ``shape``, ``validate_export_shape`` exports at the model's resolution."""

    @staticmethod
    def _default_shape(resolution: int | tuple[int, int]) -> tuple[int, int]:
        """Return the shape an export without ``shape`` gets for a patch-16, two-window model.

        Examples:
            >>> TestValidateExportShapeDefault._default_shape(64)
            (64, 64)
        """
        return validate_export_shape(
            None,
            None,
            types.SimpleNamespace(patch_size=16, num_windows=2),
            resolution,
            resolve_patch_size=lambda patch_size, model_config, caller: model_config.patch_size,
            validate_shape_dims=lambda shape, block_size, patch_size, num_windows: shape,
        )

    @pytest.mark.parametrize(
        ("resolution", "expected"),
        [pytest.param(64, (64, 64), id="int"), pytest.param((64, 96), (64, 96), id="pair")],
    )
    def test_default_shape_is_the_model_resolution(
        self, resolution: int | tuple[int, int], expected: tuple[int, int]
    ) -> None:
        """A side length exports as a square; a ``(height, width)`` resolution exports at that shape."""
        assert self._default_shape(resolution) == expected

    @pytest.mark.parametrize("resolution", [(64, 80), (80, 64)])
    def test_non_square_default_must_be_divisible_on_both_sides(self, resolution: tuple[int, int]) -> None:
        """Either side of a ``(height, width)`` resolution can make the default shape invalid."""
        with pytest.raises(ValueError, match="default resolution"):
            self._default_shape(resolution)


class TestMakeInferImageExifOrientation:
    """``make_infer_image`` reads a tagged sample image upright, as ``predict()`` reads a file."""

    def test_tagged_photo_traces_as_its_upright_copy(self, tmp_path: Path) -> None:
        """A photo with EXIF orientation 6 gives the example input of its upright copy."""
        tagged, upright = tmp_path / "tagged.png", tmp_path / "upright.png"
        write_oriented_photo(tagged, 6, width=64, height=32)
        Image.fromarray(upright_reference(tagged)).save(upright)
        expected = make_infer_image(str(upright), (48, 24), 1, device="cpu")

        inputs = make_infer_image(str(tagged), (48, 24), 1, device="cpu")

        torch.testing.assert_close(inputs, expected, rtol=0, atol=0)


class TestMakeInferImageGrayscale:
    """``make_infer_image`` reads deep grayscale sample images as ``predict()`` reads them."""

    def test_16_bit_grayscale_matches_its_8_bit_copy(self, tmp_path: Path) -> None:
        """A 16-bit grayscale PNG at half range gives the example input of an 8-bit PNG at 127, not of white."""
        deep, shallow = tmp_path / "gray16.png", tmp_path / "gray8.png"
        Image.fromarray(np.full((32, 64), 32768, dtype=np.uint16)).save(deep)
        Image.fromarray(np.full((32, 64), 127, dtype=np.uint8)).save(shallow)
        expected = make_infer_image(str(shallow), (48, 24), 1, device="cpu")

        inputs = make_infer_image(str(deep), (48, 24), 1, device="cpu")

        torch.testing.assert_close(inputs, expected, rtol=0, atol=0)
