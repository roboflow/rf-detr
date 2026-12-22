# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------

"""Native sources for the public inference facade.

Unit tests for ``rfdetr.inference`` model building.

Public API tests for the keypoint preview variant.
"""

from __future__ import annotations

import importlib
import logging
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from PIL import Image
from pytest_mock import MockerFixture
from supervision import Detections, KeyPoints

from rfdetr import RFDETRKeypointPreview as RFDETRKeypointPreviewFromTopLevel
from rfdetr.config import KeypointTrainConfig, RFDETRKeypointPreviewConfig, RFDETRNanoConfig
from rfdetr.detr import RFDETR
from rfdetr.detr import RFDETRKeypointPreview as RFDETRKeypointPreviewFromDetr
from rfdetr.detr._runtime import _CUDAGraphInferenceModel, _default_compile_backend
from rfdetr.export._runtime.metadata import ExportMetadata
from rfdetr.inference import RFDETRInference, _build_model_context
from rfdetr.models.backbone.dinov2_with_windowed_attn import (
    Dinov2WithRegistersLayerScale,
    WindowedDinov2WithRegistersLayer,
)
from rfdetr.models.ops.modules.ms_deform_attn import MSDeformAttn
from rfdetr.utilities.tensors import _native_grid_sample
from rfdetr.variants import RFDETRKeypointPreview, RFDETRNano, RFDETRSegNano
from rfdetr.variants import RFDETRKeypointPreview as RFDETRKeypointPreviewFromVariants
from tests._markers import _cuda_marks, _requires_cuda, _requires_mps, _requires_peft
from tests.inference.helpers import _DummyModel, _DummyRFDETR

_requires_mps_inductor = pytest.mark.skipif(
    not torch.backends.mps.is_available() or _default_compile_backend(torch.device("mps")) != "inductor",
    reason="needs an MPS device whose default predictor compiles with inductor",
)


@pytest.fixture
def nano_model() -> RFDETRNano:
    """Build a small CPU model with random weights.

    Examples:
        The pytest runner must create this fixture before a test can use it.

        >>> nano_model()  # doctest: +SKIP
    """
    return RFDETRNano(
        pretrain_weights=None,
        device="cpu",
        resolution=64,
        num_queries=4,
        num_select=4,
        num_classes=2,
    )


@pytest.fixture
def mps_nano_model() -> RFDETRNano:
    """Build the same small model with random weights on MPS.

    Examples:
        The pytest runner must create this fixture before a test can use it.

        >>> mps_nano_model()  # doctest: +SKIP
    """
    return RFDETRNano(
        pretrain_weights=None,
        device="mps",
        resolution=64,
        num_queries=4,
        num_select=4,
        num_classes=2,
    )


@pytest.fixture
def mps_scaled_nano_model(mps_nano_model: RFDETRNano) -> RFDETRNano:
    """Give every DINOv2 LayerScale of the MPS model distinct non-unit values.

    Random weights leave every LayerScale at 1.0, where folding into the wrong Linear changes nothing.

    Examples:
        The pytest runner must create this fixture before a test can use it.

        >>> mps_scaled_nano_model(mps_nano_model)  # doctest: +SKIP
    """
    with torch.no_grad():
        for module in mps_nano_model.model.model.modules():
            if isinstance(module, Dinov2WithRegistersLayerScale):
                module.lambda1.copy_(torch.linspace(0.5, 1.5, module.lambda1.numel()))
    return mps_nano_model


class TestInferenceSnapshot:
    """The factory owns an independent predictor and leaves its trainable source unchanged."""

    def test_factory_preserves_source_weights_modes_and_optimization(self, nano_model: RFDETRNano) -> None:
        """Casting the snapshot must not change source tensors, module modes, or optimization state."""
        source = nano_model.model.model
        source.train()
        source.backbone.eval()
        modes = [module.training for module in source.modules()]
        weights = {name: value.clone() for name, value in source.state_dict().items()}
        source_flags = {name: value for name, value in vars(nano_model).items() if "optimized" in name}

        predictor = nano_model.inference(compile=False, dtype="float64")

        assert isinstance(predictor, RFDETRInference)
        assert nano_model.model.model is source
        assert nano_model.model.inference_model is None
        assert [module.training for module in source.modules()] == modes
        assert {name: value for name, value in vars(nano_model).items() if "optimized" in name} == source_flags
        for name, value in source.state_dict().items():
            torch.testing.assert_close(value, weights[name], rtol=0, atol=0)
        assert next(source.parameters()).dtype == torch.float32
        assert next(source.parameters()).device == torch.device("cpu")

    def test_snapshot_predictions_and_metadata_survive_source_changes(self, nano_model: RFDETRNano) -> None:
        """Later weight, label, normalization and config changes must not affect the predictor."""
        nano_model.model.class_names = ["cat", "dog"]
        image = np.random.default_rng(42).integers(0, 256, (64, 64, 3), dtype=np.uint8)
        expected = nano_model.predict(image, threshold=0.0)
        predictor = nano_model.inference(compile=False)
        assert isinstance(predictor, RFDETRInference)
        initial = predictor.predict(image, threshold=0.0)
        np.testing.assert_allclose(initial.xyxy, expected.xyxy, rtol=1e-4, atol=1e-6)
        np.testing.assert_allclose(initial.confidence, expected.confidence, rtol=1e-4, atol=1e-6)
        np.testing.assert_array_equal(initial.class_id, expected.class_id)

        with torch.no_grad():
            nano_model.model.model.class_embed.bias.fill_(-100)
            nano_model.model.model.class_embed.bias[1] = 100
        nano_model.model.class_names[0] = "changed"
        nano_model.model.args.num_classes = 20
        nano_model.model.resolution = 128
        nano_model.model_config.num_channels = 1
        nano_model.means[0] = 10.0
        nano_model.stds[0] = 10.0
        nano_model.model.model.train()

        actual = predictor.predict(image, threshold=0.0)
        np.testing.assert_array_equal(actual.xyxy, initial.xyxy)
        np.testing.assert_array_equal(actual.confidence, initial.confidence)
        np.testing.assert_array_equal(actual.class_id, initial.class_id)
        assert predictor.class_names == ["cat", "dog"]
        assert predictor.runtime_info["input_shape"] == (None, 3, 64, 64)
        assert nano_model.model.model.training is True

    def test_invalid_request_does_not_place_a_cold_source(self, nano_model: RFDETRNano) -> None:
        """Validation must happen before attempting the configured accelerator move."""
        nano_model.model.device = torch.device("cuda")

        with pytest.raises(ValueError, match="compile_backend"):
            nano_model.inference(compile_backend="unknown")  # type: ignore[arg-type]

        assert next(nano_model.model.model.parameters()).device == torch.device("cpu")
        assert nano_model.model.device == torch.device("cuda")

    @pytest.mark.parametrize(
        "model_type",
        [pytest.param(RFDETRSegNano, id="segmentation"), pytest.param(RFDETRKeypointPreview, id="keypoints")],
    )
    def test_snapshot_preserves_task_outputs(self, model_type: type[RFDETR]) -> None:
        """Segmentation masks and keypoint coordinates survive snapshot export and decoding."""
        native = model_type(pretrain_weights=None, device="cpu", resolution=96, num_queries=4, num_select=4)
        image = np.random.default_rng(43).integers(0, 256, (96, 96, 3), dtype=np.uint8)
        expected = native.predict(image, threshold=0.0)

        predictor = native.inference(compile=False)
        assert isinstance(predictor, RFDETRInference)
        actual = predictor.predict(image, threshold=0.0)

        assert type(actual) is type(expected)
        if isinstance(actual, KeyPoints):
            np.testing.assert_allclose(actual.xy, expected.xy, rtol=1e-4, atol=1e-6)
            np.testing.assert_allclose(actual.keypoint_confidence, expected.keypoint_confidence, rtol=1e-4, atol=1e-6)
        else:
            np.testing.assert_allclose(actual.xyxy, expected.xyxy, rtol=1e-4, atol=1e-6)
            np.testing.assert_array_equal(actual.mask, expected.mask)


class TestLiveModelDevicePolicy:
    """Borrowed models always keep their own device policy."""

    @pytest.mark.parametrize("device", ["cpu", "not_a_device", pytest.param(torch.device("cpu"), id="torch-device")])
    def test_explicit_device_is_rejected(self, nano_model: RFDETRNano, device: str | torch.device) -> None:
        """Even a matching device must be configured on the native source itself."""
        with pytest.raises(ValueError, match="A live model owns its device policy"):
            RFDETRInference(nano_model, device=device)

    @pytest.mark.parametrize("source_device", ["cuda", "cuda:0"])
    def test_explicit_device_is_rejected_before_and_after_device_resolution(
        self, nano_model: RFDETRNano, source_device: str
    ) -> None:
        """An explicit borrowed-model request has the same outcome before the deferred move."""
        nano_model.model.device = torch.device(source_device)
        with pytest.raises(ValueError, match="A live model owns its device policy"):
            RFDETRInference(nano_model, device="cuda:0")


class TestLiveModelSource:
    """Exercise live model behavior through the inference API."""

    @pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=_cuda_marks)])
    def test_stream_reads_current_native_state_between_batches(self, device: str) -> None:
        """A borrowed stream refreshes live model state per batch without leaking inference mode to the caller.

        On CUDA an owned predictor builds the next batch while the current one runs, reading the model's state before
        the caller sees the current results; a borrowed model must not, so a change between batches reaches the next.
        """
        native = _DummyRFDETR()
        native.model = _DummyModel(class_names=["cat"], labels=[0], device=device)
        predictor = RFDETRInference(native)
        images = np.zeros((24, 32, 3), dtype=np.uint8)
        results = predictor.predict([images, images], stream=True)
        native.model.class_names = ["dog"]
        try:
            first = next(results)
            assert list(first.data["class_name"]) == ["dog"]
            assert not torch.is_inference_mode_enabled()
            native.model = _DummyModel(class_names=["owl"], labels=[0], device=device)
            second = next(results)
            assert list(second.data["class_name"]) == ["owl"]
            assert not torch.is_inference_mode_enabled()
            with pytest.raises(StopIteration):
                next(results)
        finally:
            results.close()

    def test_live_model_prediction_uses_current_model_and_labels(
        self,
        nano_model: RFDETRNano,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Facade prediction and labels follow changes to the borrowed native model."""
        native_model = nano_model
        native_model.model.class_names = ["cat", "dog"]
        model = native_model.model.model
        assert model is not None
        facade = RFDETRInference(native_model)
        image = np.random.default_rng(42).integers(0, 256, (64, 64, 3), dtype=np.uint8)

        fail_on_placement = Mock(side_effect=AssertionError("Reading facade properties must not place the model."))

        with monkeypatch.context() as property_patch:
            property_patch.setattr("rfdetr.detr._runtime._move_model_context_to_device", fail_on_placement)
            property_patch.setattr("rfdetr.detr._core._move_model_context_to_device", fail_on_placement)
            assert facade.class_names == ["cat", "dog"]
            assert facade.runtime_info == {
                "backend": "pytorch",
                "device": "cpu",
                "task": "detect",
                "input_shape": (None, 3, None, None),
                "default_shape": (64, 64),
                "batch_size": None,
                "max_batch_size": None,
            }

        expected = native_model.predict(image, threshold=0.0)
        actual = facade.predict(image, threshold=0.0)
        assert isinstance(expected, Detections)
        assert isinstance(actual, Detections)
        assert expected.confidence is not None
        assert actual.confidence is not None
        np.testing.assert_allclose(actual.xyxy, expected.xyxy, atol=0, rtol=0)
        np.testing.assert_allclose(actual.confidence, expected.confidence, atol=0, rtol=0)
        np.testing.assert_array_equal(actual.class_id, expected.class_id)
        np.testing.assert_array_equal(actual.metadata["source_image"], image)

        native_model.model.class_names = ["owl", "fox"]
        assert facade.class_names == ["owl", "fox"]
        with torch.no_grad():
            model.class_embed.bias[0] = -100
            model.class_embed.bias[1] = 100

        updated_expected = native_model.predict(image, threshold=0.0)
        updated_actual = facade.predict(image, threshold=0.0)
        assert isinstance(updated_expected, Detections)
        assert isinstance(updated_actual, Detections)
        np.testing.assert_allclose(updated_actual.xyxy, updated_expected.xyxy, atol=0, rtol=0)
        np.testing.assert_array_equal(updated_actual.class_id, updated_expected.class_id)
        assert np.all(updated_actual.class_id == 1)

    def test_live_model_properties_do_not_change_device(self, nano_model: RFDETRNano) -> None:
        """An explicit device mismatch does not mutate the borrowed native model."""
        facade = RFDETRInference(nano_model)

        with pytest.raises(ValueError, match="device"):
            RFDETRInference(nano_model, device="cuda")

        assert facade.runtime_info["device"] == "cpu"
        assert nano_model.model.device == torch.device("cpu")


class TestPrepareAheadOwnership:
    """Only a predictor that owns its model or runtime lets a CUDA prediction build the next batch ahead.

    Building ahead reads the next batch's model state before the caller sees the current results, so a borrowed live
    model, which the caller may change between batches, keeps its batches serial.
    """

    def test_borrowed_live_model_does_not_prepare_ahead(self, nano_model: RFDETRNano, mocker: MockerFixture) -> None:
        """A live model passed to the constructor stays the caller's, who may change it between batches."""
        pipeline = mocker.patch("rfdetr.inference.predict", return_value=[])

        RFDETRInference(nano_model).predict("image.jpg")

        assert pipeline.call_args.kwargs["prepare_ahead"] is False

    def test_inference_snapshot_prepares_ahead(self, nano_model: RFDETRNano, mocker: MockerFixture) -> None:
        """The snapshot ``inference()`` copies from the source model belongs to its predictor alone."""
        predictor = nano_model.inference(compile=False)
        pipeline = mocker.patch("rfdetr.inference.predict", return_value=[])

        predictor.predict("image.jpg")

        assert pipeline.call_args.kwargs["prepare_ahead"] is True

    def test_checkpoint_prepares_ahead(self, mocker: MockerFixture, tmp_path: Path) -> None:
        """A model loaded from a checkpoint path belongs to its predictor alone."""
        mocker.patch.object(RFDETR, "from_checkpoint", classmethod(lambda cls, path, **kwargs: _DummyRFDETR()))
        pipeline = mocker.patch("rfdetr.inference.predict", return_value=[])

        RFDETRInference(tmp_path / "model.ckpt").predict("image.jpg")

        assert pipeline.call_args.kwargs["prepare_ahead"] is True

    def test_exported_artifact_prepares_ahead(self, mocker: MockerFixture, tmp_path: Path) -> None:
        """A runtime loaded from an exported artifact belongs to its predictor alone."""
        mocker.patch("rfdetr.export._runtime.context.load_exported_context", return_value=mocker.Mock())
        pipeline = mocker.patch("rfdetr.inference.predict", return_value=[])

        RFDETRInference(tmp_path / "model.onnx").predict("image.jpg")

        assert pipeline.call_args.kwargs["prepare_ahead"] is True


class TestCheckpointSource:
    """Exercise checkpoint behavior through the inference API."""

    @pytest.mark.parametrize("suffix", [".pt", ".pth"])
    def test_native_checkpoint_path_loads_and_predicts(
        self,
        nano_model: RFDETRNano,
        tmp_path: Path,
        suffix: str,
    ) -> None:
        """The facade reloads native checkpoint weights through the standard checkpoint loader."""
        native_model = nano_model
        native_model.model.class_names = ["cat", "dog"]
        model = native_model.model.model
        assert model is not None
        checkpoint = tmp_path / f"model{suffix}"
        torch.save(
            {
                "model": model.state_dict(),
                "model_config": native_model.model_config.model_dump(),
                "model_name": "RFDETRNano",
                "args": {"class_names": ["cat", "dog"], "num_classes": 2},
            },
            checkpoint,
        )

        facade = RFDETRInference(checkpoint, device="cpu")
        image = np.random.default_rng(44).integers(0, 256, (64, 64, 3), dtype=np.uint8)
        expected = native_model.predict(image, threshold=0.0)
        actual = facade.predict(image, threshold=0.0)

        assert facade.class_names == ["cat", "dog"]
        assert isinstance(expected, Detections)
        assert isinstance(actual, Detections)
        assert expected.confidence is not None
        assert actual.confidence is not None
        np.testing.assert_allclose(actual.xyxy, expected.xyxy, atol=0, rtol=0)
        np.testing.assert_allclose(actual.confidence, expected.confidence, atol=0, rtol=0)
        np.testing.assert_array_equal(actual.class_id, expected.class_id)

    def test_checkpoint_loader_omits_auto_device_and_forwards_trust(self, mocker, tmp_path: Path) -> None:
        """Automatic checkpoint loading leaves device selection to the native loader."""
        loaded_model = SimpleNamespace(model=SimpleNamespace(device=torch.device("cpu")))
        loader = mocker.Mock(return_value=loaded_model)
        mocker.patch.object(RFDETR, "from_checkpoint", classmethod(lambda cls, path, **kwargs: loader(path, **kwargs)))
        checkpoint = tmp_path / "model.ckpt"

        RFDETRInference(checkpoint, trust_checkpoint=True)

        loader.assert_called_once_with(checkpoint, trust_checkpoint=True)

    def test_checkpoint_path_rejects_explicit_metadata(self, tmp_path: Path) -> None:
        """Native checkpoint paths do not accept exported inference metadata."""
        with pytest.raises(ValueError, match="metadata"):
            RFDETRInference(tmp_path / "model.pt", metadata={"task": "detect"})

    def test_checkpoint_optimization_recipe_predicts(
        self,
        nano_model: RFDETRNano,
        tmp_path: Path,
        caplog: pytest.LogCaptureFixture,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """The documented owned-checkpoint warning and native optimization recipe run with real weights."""
        checkpoint = tmp_path / "model.pth"
        torch.save(
            {
                "model": nano_model.model.model.state_dict(),
                "model_config": nano_model.model_config.model_dump(),
                "model_name": "RFDETRNano",
                "args": {"class_names": ["cat", "dog"], "num_classes": 2},
            },
            checkpoint,
        )
        image = np.zeros((64, 64, 3), dtype=np.uint8)
        monkeypatch.setattr(logging.getLogger("rf-detr"), "propagate", True)
        with caplog.at_level(logging.WARNING, logger="rf-detr"):
            unoptimized = RFDETRInference(checkpoint, device="cpu").predict(image, threshold=0.0)
        assert "RFDETR.from_checkpoint(" in caplog.text

        native_model = RFDETR.from_checkpoint(checkpoint, device="cpu")
        facade = native_model.inference(compile=False)
        actual = facade.predict(image, threshold=0.0)

        assert isinstance(actual, Detections)
        assert isinstance(unoptimized, Detections)
        np.testing.assert_allclose(actual.xyxy, unoptimized.xyxy, rtol=1e-4, atol=1e-6)
        np.testing.assert_allclose(actual.confidence, unoptimized.confidence, rtol=1e-4, atol=1e-6)
        assert facade.runtime_info["input_shape"] == (None, 3, 64, 64)
        assert facade.runtime_info["batch_size"] is None

    def test_bare_checkpoint_name_loads_from_working_directory(
        self,
        nano_model: RFDETRNano,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A bare checkpoint name means the working directory's file, even with a same-named file in the model cache."""
        local = {
            "model": nano_model.model.model.state_dict(),
            "model_config": nano_model.model_config.model_dump(),
            "model_name": "RFDETRNano",
            "args": {"class_names": ["cat", "dog"]},
        }
        cached = {
            **local,
            "model": {**local["model"], "class_embed.weight": local["model"]["class_embed.weight"] + 1.0},
            "args": {"class_names": ["x", "y"]},
        }
        working_dir = tmp_path / "cwd"
        cache_dir = tmp_path / "cache"
        working_dir.mkdir()
        cache_dir.mkdir()
        torch.save(local, working_dir / "model.pth")
        torch.save(cached, cache_dir / "model.pth")
        monkeypatch.chdir(working_dir)
        monkeypatch.setenv("RF_HOME", str(cache_dir))

        predictor = RFDETRInference("model.pth", device="cpu")

        assert predictor.class_names == ["cat", "dog"]
        assert predictor._native_model is not None
        weight = predictor._native_model.model.model.state_dict()["class_embed.weight"]
        assert torch.equal(weight, local["model"]["class_embed.weight"]), "weights must come from the working directory"


@pytest.fixture
def stopped_runtime_load(mocker) -> tuple[ExportMetadata, Mock]:
    """Stop an exported-artifact load at the runtime loader, returning the metadata it reads and the loader mock.

    Examples:
        The pytest runner must create this fixture before a test can use it.

        >>> stopped_runtime_load()  # doctest: +SKIP
    """
    contract = ExportMetadata(
        format="tensorrt",
        task="detect",
        input_shape=(1, 3, 8, 8),
        outputs={"pred_boxes": "dets", "pred_logits": "labels"},
        means=[0.485, 0.456, 0.406],
        stds=[0.229, 0.224, 0.225],
        class_names=["object"],
        num_classes=1,
        num_select=1,
        trace_alpha=0.2,
        patch_size=1,
        num_windows=1,
    )
    # Patch the module the facade's call-time import resolves (sys.modules), not a parent-package attribute: a
    # sys.modules restore in another test can leave the two pointing at different module objects.
    context_module = importlib.import_module("rfdetr.export._runtime.context")
    mocker.patch.object(context_module, "read_metadata", return_value=contract)
    load_runtime = mocker.patch.object(
        context_module, "load_runtime", side_effect=RuntimeError("stop after runtime load")
    )
    return contract, load_runtime


class TestExportedDeviceArgument:
    """The device argument reaches an exported artifact's loader as a string."""

    def test_torch_device_is_passed_as_string(
        self, stopped_runtime_load: tuple[ExportMetadata, Mock], tmp_path: Path
    ) -> None:
        """A torch.device, which RFDETR accepts, reaches the format loader as the string every loader compares.

        Loaders call string methods such as startswith on the device, so passing the torch.device through would fail
        with AttributeError instead of selecting the device.
        """
        contract, load_runtime = stopped_runtime_load
        artifact = tmp_path / "model.engine"

        with pytest.raises(RuntimeError, match="stop after runtime load"):
            RFDETRInference(artifact, device=torch.device("cuda", 1))

        load_runtime.assert_called_once_with(artifact, contract, device="cuda:1", options=None)


class TestRuntimeOptionsRouting:
    """Runtime options reach an exported artifact's loader and are refused for native sources."""

    def test_live_model_rejects_runtime_options(self, nano_model: RFDETRNano) -> None:
        """A live model has no exported runtime to configure, so even an empty mapping is refused."""
        with pytest.raises(ValueError, match="runtime_options is only valid for exported artifacts"):
            RFDETRInference(nano_model, runtime_options={})

    def test_checkpoint_path_rejects_runtime_options_before_loading(self, tmp_path: Path) -> None:
        """The refusal comes before the checkpoint is read: the path does not exist, yet no FileNotFoundError."""
        with pytest.raises(ValueError, match="runtime_options is only valid for exported artifacts"):
            RFDETRInference(tmp_path / "model.pt", runtime_options={"verbose": True})

    def test_exported_artifact_forwards_runtime_options(
        self, stopped_runtime_load: tuple[ExportMetadata, Mock], tmp_path: Path
    ) -> None:
        """The facade passes its runtime options, unchanged, through the context builder to the runtime loader."""
        contract, load_runtime = stopped_runtime_load
        artifact = tmp_path / "model.engine"

        with pytest.raises(RuntimeError, match="stop after runtime load"):
            RFDETRInference(artifact, runtime_options={"verbose": True})

        load_runtime.assert_called_once_with(artifact, contract, device="auto", options={"verbose": True})


class TestOptimizedNativeSource:
    """Exercise optimization behavior through the inference API."""

    def test_snapshot_matches_prediction_through_a_borrowed_facade(self, nano_model: RFDETRNano) -> None:
        """Snapshot creation leaves a borrowed facade on the source model's flexible eager path."""
        borrowed = RFDETRInference(nano_model)
        image = np.random.default_rng(43).integers(0, 256, (64, 64, 3), dtype=np.uint8)

        facade = nano_model.inference(compile=False)

        expected = borrowed.predict(image, threshold=0.0)
        actual = facade.predict(image, threshold=0.0)
        assert isinstance(expected, Detections)
        assert isinstance(actual, Detections)
        assert expected.confidence is not None
        assert actual.confidence is not None
        np.testing.assert_allclose(actual.xyxy, expected.xyxy, atol=1e-6, rtol=1e-4)
        np.testing.assert_allclose(actual.confidence, expected.confidence, atol=1e-6, rtol=1e-4)
        np.testing.assert_array_equal(actual.class_id, expected.class_id)

        assert facade.runtime_info["input_shape"] == (None, 3, 64, 64)
        assert facade.runtime_info["batch_size"] is None

        assert borrowed.runtime_info["input_shape"] == (None, 3, None, None)


class TestFacadeContracts:
    """Public facade arguments and inspection work before inference starts."""

    @pytest.mark.parametrize("keyword", ["threhsold", "confidence"])
    def test_unknown_prediction_keyword_fails_before_placement(
        self, nano_model: RFDETRNano, mocker, keyword: str
    ) -> None:
        """A typo must fail before a borrowed model changes device or executes."""
        facade = RFDETRInference(nano_model)
        placement = mocker.patch(
            "rfdetr.detr._runtime._move_model_context_to_device",
            side_effect=AssertionError("Unknown options must fail before placement."),
        )
        mocker.patch("rfdetr.detr._core._move_model_context_to_device", new=placement)

        with pytest.raises(TypeError, match="unexpected keyword argument"):
            facade.predict(np.zeros((64, 64, 3), dtype=np.uint8), **{keyword: 0.9})

        placement.assert_not_called()

    def test_native_warning_gives_a_callable_optimization_recipe(
        self, nano_model: RFDETRNano, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The warning names the native instance and checkpoint loading path, not a missing facade method."""
        monkeypatch.setattr(logging.getLogger("rf-detr"), "propagate", True)
        facade = RFDETRInference(nano_model)
        with caplog.at_level(logging.WARNING, logger="rf-detr"):
            facade.predict(np.zeros((64, 64, 3), dtype=np.uint8))

        assert "native_model.inference(" in caplog.text
        assert "RFDETR.from_checkpoint(" in caplog.text
        assert "predictor = native_model.inference(" in caplog.text
        assert "predictor.predict(" in caplog.text
        assert not hasattr(facade, "inference")

    def test_compiled_constraints_match_the_executable_native_batch(self, nano_model: RFDETRNano) -> None:
        """A real compiled model reports its fixed batch and spatial dimensions."""
        facade = nano_model.inference(batch_size=2)

        assert facade.runtime_info["input_shape"] == (2, 3, 64, 64)
        assert facade.runtime_info["batch_size"] == 2
        images = [np.zeros((64, 64, 3), dtype=np.uint8)] * 2
        predictions = facade.predict(images)
        assert isinstance(predictions, list)
        assert len(predictions) == 2

    def test_compiled_facade_batch_hint_creates_a_replacement_predictor(self, nano_model: RFDETRNano) -> None:
        """The batch error directs users to a new predictor while the previous snapshot stays fixed."""
        facade = nano_model.inference(batch_size=2)
        image = np.zeros((64, 64, 3), dtype=np.uint8)

        with pytest.raises(ValueError) as exc_info:
            facade.predict(image)

        assert "native_model.inference(batch_size=" in str(exc_info.value)

        replacement = nano_model.inference(batch_size=1)
        result = replacement.predict(image)
        assert isinstance(result, Detections)
        assert replacement.runtime_info["batch_size"] == 1
        assert facade.runtime_info["batch_size"] == 2

    def test_snapshot_shape_hint_targets_the_flexible_source_model(self, nano_model: RFDETRNano) -> None:
        """The source keeps flexible shapes even when an owned snapshot fixes its resolution."""
        facade = nano_model.inference(compile=False)
        image = np.zeros((64, 64, 3), dtype=np.uint8)

        with pytest.raises(ValueError) as exc_info:
            facade.predict(image, shape=(128, 128))

        assert "native_model.predict(" in str(exc_info.value)

        result = nano_model.predict(image, shape=(128, 128))
        assert isinstance(result, Detections)
        assert facade.runtime_info["input_shape"] == (None, 3, 64, 64)

    def test_runtime_information_is_an_independent_copy(self, nano_model: RFDETRNano) -> None:
        """Mutating inspection values cannot alter subsequent inspection or prediction configuration."""
        facade = RFDETRInference(nano_model)
        info = facade.runtime_info
        info["input_shape"] = (1, 1, 1, 1)
        info["task"] = "segment"

        assert facade.runtime_info["input_shape"] == (None, 3, None, None)
        assert facade.runtime_info["task"] == "detect"

    @pytest.mark.parametrize(
        ("model_type", "task"),
        [
            pytest.param(RFDETRSegNano, "segment", id="segmentation"),
            pytest.param(RFDETRKeypointPreview, "keypoints", id="keypoints"),
        ],
    )
    def test_runtime_information_reports_native_task(self, model_type: type[RFDETR], task: str) -> None:
        """Inspection identifies actual segmentation and keypoint variants without inference."""
        native = model_type(pretrain_weights=None, device="cpu", resolution=64, num_queries=4, num_select=4)
        facade = RFDETRInference(native)

        assert facade.runtime_info["task"] == task
        assert facade.runtime_info["input_shape"] == (None, 3, None, None)

    def test_native_pathlike_batch_uses_the_shared_image_boundary(self, nano_model: RFDETRNano, tmp_path: Path) -> None:
        """Both public native entry points accept the Path objects produced by directory traversal."""
        path = tmp_path / "image.png"
        image = np.full((64, 64, 3), 127, dtype=np.uint8)
        Image.fromarray(image).save(path)
        native_results = nano_model.predict([path])
        facade_results = RFDETRInference(nano_model).predict((path,))

        assert isinstance(native_results, list)
        assert isinstance(facade_results, list)
        np.testing.assert_array_equal(facade_results[0].xyxy, native_results[0].xyxy)
        np.testing.assert_array_equal(facade_results[0].metadata["source_image"], image)


def _snapshot_module(predictor: RFDETRInference) -> torch.nn.Module:
    """Return the eager module a ``compile=False`` (or uncompiled) predictor runs.

    Examples:
        Needs a predictor built from a model, which a standalone doctest cannot create.

        >>> _snapshot_module(predictor)  # doctest: +SKIP
    """
    native = predictor._native_model
    assert native is not None
    return native.model.inference_model


def _snapshot_rewrites(module: torch.nn.Module) -> tuple[bool, bool]:
    """Report whether a snapshot module samples with ``F.grid_sample`` and whether its LayerScales were folded.

    Examples:
        >>> _snapshot_rewrites(torch.nn.Identity())
        (False, True)
    """
    samplers = [module.grid_sample for module in module.modules() if isinstance(module, MSDeformAttn)]
    native = bool(samplers) and all(sampler is _native_grid_sample for sampler in samplers)
    folded = not any(isinstance(child, Dinov2WithRegistersLayerScale) for child in module.modules())
    return native, folded


def _cpu_twin(model: RFDETRNano) -> RFDETRNano:
    """Build a CPU copy of a ``mps_nano_model``-shaped model carrying the same weights.

    Examples:
        Needs a built model, which a standalone doctest cannot create cheaply.

        >>> _cpu_twin(mps_nano_model).predict(image)  # doctest: +SKIP
    """
    twin = RFDETRNano(pretrain_weights=None, device="cpu", resolution=64, num_queries=4, num_select=4, num_classes=2)
    twin.model.model.load_state_dict(model.model.model.state_dict())
    return twin


class TestMpsSnapshotRewrites:
    """On MPS the snapshot samples with ``F.grid_sample`` and folds LayerScale; elsewhere it is left as built."""

    def test_cpu_snapshot_is_not_rewritten(self, nano_model: RFDETRNano) -> None:
        """CPU predictors keep the training sampler and the LayerScale modules."""
        predictor = nano_model.inference(compile=False)

        assert _snapshot_rewrites(_snapshot_module(predictor)) == (False, False)

    @_requires_mps
    def test_source_model_is_not_rewritten(self, mps_nano_model: RFDETRNano) -> None:
        """Only the snapshot copy changes, never the trainable source.

        Runs on MPS, the only device where ``inference()`` rewrites anything, so a rewrite leaking into the source fails
        here.
        """
        mps_nano_model.inference(compile=False)

        assert _snapshot_rewrites(mps_nano_model.model.model) == (False, False)

    @_requires_mps
    def test_mps_eager_snapshot_is_rewritten(self, mps_nano_model: RFDETRNano) -> None:
        """An MPS ``compile=False`` snapshot samples with ``F.grid_sample`` and has its LayerScales folded."""
        predictor = mps_nano_model.inference(compile=False)

        assert _snapshot_rewrites(_snapshot_module(predictor)) == (True, True)

    @_requires_mps
    @pytest.mark.parametrize("compile", [False, True])
    def test_mps_snapshot_matches_the_source(self, mps_scaled_nano_model: RFDETRNano, compile: bool) -> None:
        """An MPS snapshot, eager or a TorchScript trace, predicts what the source predicts.

        The LayerScales hold distinct non-unit values, so folding into the wrong Linear changes the outputs; the
        ``compile=True`` case builds the traced copy of the rewritten snapshot.
        """
        image = np.random.default_rng(0).integers(0, 256, (64, 64, 3), dtype=np.uint8)
        expected = mps_scaled_nano_model.predict(image, threshold=0.0)

        predictor = mps_scaled_nano_model.inference(compile=compile, compile_backend="torchscript")
        actual = predictor.predict(image, threshold=0.0)

        np.testing.assert_allclose(actual.confidence, expected.confidence, atol=1e-5)
        np.testing.assert_allclose(actual.xyxy, expected.xyxy, atol=1e-3)

    @_requires_mps_inductor
    def test_mps_default_snapshot_matches_the_source(self, mps_scaled_nano_model: RFDETRNano) -> None:
        """The default MPS predictor, compiled by inductor, predicts what the source predicts.

        The other parity cases pin TorchScript or replace ``torch.compile``; this one runs the shipped default, so a
        wrong inductor kernel or a sampler rewrite that breaks under inductor fails here. The LayerScales hold distinct
        non-unit values, as in the TorchScript case.

        The reference runs on the CPU: on the virtualized GPU of GitHub's macOS runners, eager MPS predicted confidences
        near 0.7 for this model while the CPU and the inductor snapshot agreed on about 0.02.
        """
        image = np.random.default_rng(0).integers(0, 256, (64, 64, 3), dtype=np.uint8)
        expected = _cpu_twin(mps_scaled_nano_model).predict(image, threshold=0.0)

        actual = mps_scaled_nano_model.inference().predict(image, threshold=0.0)

        np.testing.assert_allclose(actual.confidence, expected.confidence, atol=1e-5)
        np.testing.assert_allclose(actual.xyxy, expected.xyxy, atol=1e-3)

    @_requires_mps
    def test_mps_inductor_snapshot_keeps_layer_scales(self, mps_nano_model: RFDETRNano, mocker: MockerFixture) -> None:
        """Inductor fuses the LayerScale multiply itself and folding measured no gain, so only the sampler changes."""
        compile_mock = mocker.patch.object(torch, "compile", side_effect=lambda module, **_: module)

        mps_nano_model.inference(compile_backend="inductor")

        assert _snapshot_rewrites(compile_mock.call_args.args[0]) == (True, False)

    @_requires_mps
    def test_mps_fold_runs_in_the_snapshot_dtype(self, mps_nano_model: RFDETRNano) -> None:
        """A float16 source widened to a float32 snapshot folds LayerScale in float32.

        A weight and a LayerScale of ``2**-14`` multiply to ``2**-28``, which underflows to zero in float16 but is exact
        in float32. Folding before the dtype cast would zero the row the snapshot later widens.
        """
        source = mps_nano_model.model.model.half()
        layer = next(module for module in source.modules() if isinstance(module, WindowedDinov2WithRegistersLayer))
        with torch.no_grad():
            layer.attention.output.dense.weight[0].fill_(2**-14)
            layer.layer_scale1.lambda1[0] = 2**-14

        predictor = mps_nano_model.inference(compile=False, dtype=torch.float32)

        snapshot_layer = next(
            module
            for module in _snapshot_module(predictor).modules()
            if isinstance(module, WindowedDinov2WithRegistersLayer)
        )
        assert torch.all(snapshot_layer.attention.output.dense.weight[0] == 2**-28)


@pytest.fixture
def scaled_checkpoint(nano_model: RFDETRNano, tmp_path: Path) -> Path:
    """Save the small model, with distinct non-unit LayerScales, as a native checkpoint.

    Random weights leave every LayerScale at 1.0, where folding into the wrong Linear changes nothing.

    Examples:
        The pytest runner must create this fixture before a test can use it.

        >>> scaled_checkpoint(nano_model, tmp_path)  # doctest: +SKIP
    """
    with torch.no_grad():
        for module in nano_model.model.model.modules():
            if isinstance(module, Dinov2WithRegistersLayerScale):
                module.lambda1.copy_(torch.linspace(0.5, 1.5, module.lambda1.numel()))
    checkpoint = tmp_path / "model.pth"
    torch.save(
        {
            "model": nano_model.model.model.state_dict(),
            "model_config": nano_model.model_config.model_dump(),
            "model_name": "RFDETRNano",
            "args": {"class_names": ["cat", "dog"], "num_classes": 2},
        },
        checkpoint,
    )
    return checkpoint


class TestMpsCheckpointRewrites:
    """A checkpoint the facade loads on MPS belongs to it and takes the snapshot rewrites; a live model never does."""

    @_requires_mps
    def test_mps_checkpoint_model_is_rewritten(self, scaled_checkpoint: Path) -> None:
        """The loaded model samples with ``F.grid_sample`` and has its LayerScales folded."""
        facade = RFDETRInference(scaled_checkpoint, device="mps")

        assert facade._native_model is not None
        assert _snapshot_rewrites(facade._native_model.model.model) == (True, True)

    @_requires_mps
    def test_auto_device_checkpoint_on_mps_is_rewritten(self, scaled_checkpoint: Path) -> None:
        """The default ``device="auto"`` resolves to MPS on Apple Silicon and takes the rewrites there.

        The facade passes no device to ``from_checkpoint`` for ``"auto"``, a separate branch from an explicit
        ``device="mps"``; this is the call most Mac users make.
        """
        facade = RFDETRInference(scaled_checkpoint)

        assert facade._native_model is not None
        assert torch.device(facade._native_model.model.device).type == "mps"
        assert _snapshot_rewrites(facade._native_model.model.model) == (True, True)

    @_requires_mps
    def test_mps_checkpoint_matches_the_unrewritten_model(self, scaled_checkpoint: Path) -> None:
        """The rewritten checkpoint model predicts what the same weights predict without the rewrites."""
        image = np.random.default_rng(0).integers(0, 256, (64, 64, 3), dtype=np.uint8)
        expected = RFDETR.from_checkpoint(scaled_checkpoint, device="mps").predict(image, threshold=0.0)

        actual = RFDETRInference(scaled_checkpoint, device="mps").predict(image, threshold=0.0)

        np.testing.assert_allclose(actual.confidence, expected.confidence, atol=1e-5)
        np.testing.assert_allclose(actual.xyxy, expected.xyxy, atol=1e-3)

    @_requires_mps
    def test_borrowed_mps_model_is_not_rewritten(self, mps_nano_model: RFDETRNano) -> None:
        """A live model passed to the facade stays trainable: no sampler swap, no folded LayerScale."""
        RFDETRInference(mps_nano_model).predict(np.zeros((64, 64, 3), dtype=np.uint8))

        assert _snapshot_rewrites(mps_nano_model.model.model) == (False, False)

    def test_cpu_checkpoint_model_is_not_rewritten(self, scaled_checkpoint: Path) -> None:
        """Off MPS the loaded model keeps the training sampler and the LayerScale modules."""
        facade = RFDETRInference(scaled_checkpoint, device="cpu")

        assert facade._native_model is not None
        assert _snapshot_rewrites(facade._native_model.model.model) == (False, False)


class TestDefaultCompileBackend:
    """``inference()`` without ``compile_backend`` captures a CUDA graph on CUDA, uses inductor on MPS, else
    TorchScript."""

    @pytest.mark.parametrize(
        ("device", "codegen_installed", "expected"),
        [
            ("mps", True, "inductor"),
            ("mps", False, "torchscript"),
            ("cpu", True, "torchscript"),
            ("cuda", True, "cudagraph"),
            ("cuda", False, "cudagraph"),
        ],
    )
    def test_backend_per_device(
        self, mocker: MockerFixture, device: str, codegen_installed: bool, expected: str
    ) -> None:
        """CUDA graphs on CUDA; inductor only on MPS with its code generator installed; TorchScript otherwise."""
        mocker.patch("rfdetr.detr._runtime.is_installed", return_value=codegen_installed)

        assert _default_compile_backend(torch.device(device)) == expected

    def test_cpu_default_traces(self, nano_model: RFDETRNano) -> None:
        """The CPU default stays a TorchScript trace."""
        predictor = nano_model.inference()

        assert predictor._native_model is not None
        assert isinstance(predictor._native_model.model.inference_model, torch.jit.ScriptModule)

    @_requires_mps
    def test_mps_default_compiles_with_inductor(self, mps_nano_model: RFDETRNano, mocker: MockerFixture) -> None:
        """The MPS default goes through ``torch.compile``; a TorchScript trace would bypass it."""
        compile_mock = mocker.patch.object(torch, "compile", side_effect=lambda module, **_: module)
        mocker.patch("rfdetr.detr._runtime.is_installed", return_value=True)

        mps_nano_model.inference()

        compile_mock.assert_called_once()

    @pytest.mark.gpu
    @_requires_cuda
    @pytest.mark.parametrize(
        "model_type,result_type",
        [
            pytest.param(RFDETRNano, Detections, id="detection"),
            pytest.param(RFDETRSegNano, Detections, id="segmentation"),
            pytest.param(RFDETRKeypointPreview, KeyPoints, id="keypoints"),
        ],
    )
    def test_cuda_default_captures_a_graph_that_predicts(
        self, model_type: type[RFDETR], result_type: type[Detections | KeyPoints]
    ) -> None:
        """The CUDA default replays a captured graph, and a prediction through it returns the task's result type.

        The capture runs a real model on the device, so a module that cannot be captured fails here rather than in a
        user's first ``inference()`` call. A failed capture is fatal for the process, so every task head that can reach
        this default is captured.
        """
        model = model_type(pretrain_weights=None, device="cuda", resolution=96, num_queries=4, num_select=4)

        predictor = model.inference()

        assert predictor._native_model is not None
        assert isinstance(predictor._native_model.model.inference_model, _CUDAGraphInferenceModel)
        assert isinstance(predictor.predict(np.zeros((96, 96, 3), dtype=np.uint8), threshold=0.0), result_type)

    def test_inductor_off_cuda_compiles_without_cuda_graphs(
        self, nano_model: RFDETRNano, mocker: MockerFixture
    ) -> None:
        """Off CUDA, inductor compiles in the default mode, not ``reduce-overhead``.

        ``reduce-overhead`` only adds CUDA graph trees. On MPS, the default inductor device, it records nothing and logs
        a warning on every compile, so the mode is kept for CUDA alone.
        """
        compile_mock = mocker.patch.object(torch, "compile", side_effect=lambda module, **_: module)

        nano_model.inference(compile_backend="inductor")

        assert [call.kwargs["mode"] for call in compile_mock.call_args_list] == ["default"]

    @_requires_mps_inductor
    def test_mps_default_predicts_without_recompiling(self, mps_nano_model: RFDETRNano) -> None:
        """The first ``predict()`` reuses the graph compiled during warm-up.

        Prediction runs under ``torch.inference_mode()``. A warm-up input built outside it fails dynamo's dispatch-key
        guard, so the first real prediction compiled again, taking about a second instead of milliseconds.

        Uses dynamo's own ``config.patch``: from pytest 9.2, ``monkeypatch`` undoes a setting missing from the config
        module's ``__dict__`` with ``delattr``, which hides it from dynamo for the rest of the session.
        """
        predictor = mps_nano_model.inference()

        with torch._dynamo.config.patch(error_on_recompile=True):
            predictor.predict(np.zeros((64, 64, 3), dtype=np.uint8))


@_requires_peft
class TestBuildModelContextLoraChannels:
    """``_build_model_context`` adapts DINOv2's patch embedding even when LoRA has wrapped the encoder."""

    def test_lora_wrapped_encoder_accepts_extra_channels(self) -> None:
        """A LoRA-wrapped DINOv2 encoder gets a 4-channel patch embedding instead of a ValueError.

        ``backbone_lora=True`` swaps the DinoV2 encoder for a PEFT wrapper before channel adaptation runs, so a type
        check on the encoder object rejected a supported configuration; the encoder name decides instead.
        """
        from peft import PeftModel  # optional dependency, guarded by the class skipif

        config = RFDETRNanoConfig(num_channels=4, backbone_lora=True, pretrain_weights=None, device="cpu")

        encoder = _build_model_context(config).model.backbone[0].encoder

        assert isinstance(encoder, PeftModel)
        assert encoder.encoder.embeddings.patch_embeddings.projection.in_channels == 4


def test_keypoint_preview_top_level_import() -> None:
    """RFDETRKeypointPreview must be importable from top-level package and keep shared identity."""
    assert RFDETRKeypointPreviewFromTopLevel is RFDETRKeypointPreviewFromVariants
    assert RFDETRKeypointPreviewFromTopLevel is RFDETRKeypointPreviewFromDetr


def test_keypoint_preview_variant_metadata() -> None:
    """RFDETRKeypointPreview exposes the expected variant metadata and config class."""
    assert RFDETRKeypointPreview.size == "rfdetr-keypoint-preview"
    assert RFDETRKeypointPreview._model_config_class is RFDETRKeypointPreviewConfig
    assert RFDETRKeypointPreview._train_config_class is KeypointTrainConfig
    assert RFDETRKeypointPreviewConfig.model_fields["pretrain_weights"].default == "rf-detr-keypoint-preview-xlarge.pth"


def test_predict_docstring_mentions_one_class_keypoint_mapping() -> None:
    """The public predict() contract must document active-first keypoint class-id mapping."""
    doc = RFDETRKeypointPreview.predict.__doc__ or ""
    assert "one-class preview keypoint setup" in doc
    assert "class_id=0" in doc
    assert "class_id=1" in doc
    assert "__background__" in doc
