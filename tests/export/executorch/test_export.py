# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Tests for the PyTorch → ExecuTorch (``.pte``) export pipeline.

Tests cover:
* ``_resolve_export_backend``: the ``format`` / ``backend`` / ``soc`` validation, its warnings and errors.
* ``ExecuTorchExporter`` configuration validation and the missing-dependency error path (no ``executorch`` needed).
* ``format="executorch"`` + ``backend`` / ``soc`` wiring through ``RFDETR.export()`` (heavy deps mocked, fast).
* A real end-to-end export + numerical-parity check, gated behind the ``executorch`` marker so it only runs where the
  ``executorch`` package is installed.
"""

from __future__ import annotations

import builtins
import contextlib
import dataclasses
import functools
import importlib.metadata
import os
import sys
import types
from pathlib import Path
from typing import Any
from unittest import mock
from unittest.mock import MagicMock

import pytest
import torch
from pytest_mock import MockerFixture

from rfdetr.export._backend import _BackboneExport, _resolve_export_backend
from rfdetr.export._executorch import _IS_EXECUTORCH_AVAILABLE
from rfdetr.export._executorch.exporter import (
    ExecutorchConfig,
    ExecuTorchExporter,
    _build_partitioner,
    _check_executorch_available,
    _lower_qnn,
    _lower_tensorrt,
)
from rfdetr.export._executorch.inference import load_executorch_method
from rfdetr.export.prepare import ExportGraph
from rfdetr.utilities.reproducibility import seed_all
from tests._online import is_online
from tests.export.conftest import (
    _make_rfdetr,
    _prediction_model_for_task,
    _structured_parity_input,
    eager_reference_tensors,
    max_abs_output_diffs,
)
from tests.export.coreml.test_export import _MULTICLASS_KEYPOINT_SCHEMA, _assert_well_conditioned

_requires_executorch = pytest.mark.skipif(not _IS_EXECUTORCH_AVAILABLE, reason="executorch not installed")

_EXPORTER_MODULE = "rfdetr.export._executorch.exporter"


def _export_graph(*, backbone_only: bool = False) -> ExportGraph:
    """Build a throwaway :class:`ExportGraph` for exporter calls that never trace a real model.

    The model is a ``MagicMock``: every test using this graph either fails before lowering or mocks
    ``torch.export.export``, so nothing ever runs a forward pass.

    Args:
        backbone_only: Whether the graph is a backbone-only export, which the artifact filename marks.

    Returns:
        A graph carrying a tiny example input and the metadata the ExecuTorch exporter reads.

    Examples:
        >>> graph = _export_graph()
        >>> tuple(graph.input_tensors.shape), graph.backbone_only
        ((1, 3, 8, 8), False)
    """
    return ExportGraph(
        model=mock.MagicMock(),
        input_tensors=torch.zeros(1, 3, 8, 8),
        input_names=("input",),
        output_names=("output",),
        dynamic_axes=None,
        shape=(8, 8),
        backbone_only=backbone_only,
    )


def _executorch_runtime_tensors(pte_path: Path, example: torch.Tensor) -> list[torch.Tensor]:
    """Load the ``.pte`` and run *example* through the ExecuTorch ``forward`` method; return output tensors.

    The export-mode forward mutates its input in place, so a fresh clone is fed to the runtime.

    Examples:
        Requires a real ``.pte`` artifact and the ``executorch`` package — not runnable standalone.
        See ``TestExecutorchEndToEnd`` for real invocations.

        >>> callable(_executorch_runtime_tensors)
        True
    """
    _check_executorch_available(require_runtime=True)
    from executorch.runtime import Runtime

    method = Runtime.get().load_program(str(pte_path)).load_method("forward")
    return [t for t in method.execute([example.clone()]) if isinstance(t, torch.Tensor)]


def _runtime_parity(model: Any, example: torch.Tensor, pte_path: Path, *, check_shape: bool = True) -> list[float]:
    """Run *example* through the eager model and the ExecuTorch runtime; return per-output max-abs-diff.

    The export-mode forward mutates its input in place, so a fresh clone is fed to each run.

    Examples:
        Requires a real ``.pte`` artifact and the ``executorch`` package — not runnable standalone.
        See ``TestExecutorchEndToEnd`` for real invocations.

        >>> callable(_runtime_parity)
        True
    """
    eager_tensors = eager_reference_tensors(model, example)
    runtime_tensors = _executorch_runtime_tensors(pte_path, example)
    return max_abs_output_diffs(eager_tensors, runtime_tensors, check_shape=check_shape)


# ---------------------------------------------------------------------------
# format / backend / soc validation (no executorch required)
# ---------------------------------------------------------------------------


class TestResolveExportBackend:
    """Validation of the ``format`` / ``backend`` / ``soc`` combination by ``_resolve_export_backend``."""

    @pytest.mark.parametrize(
        ("export_format", "backend", "soc", "expected"),
        [
            pytest.param("onnx", None, None, (None, None), id="onnx"),
            pytest.param("tflite", None, None, (None, None), id="tflite"),
            pytest.param("executorch", "xnnpack", None, ("xnnpack", None), id="executorch-xnnpack"),
            pytest.param("executorch", "coreml", None, ("coreml", None), id="executorch-coreml"),
            pytest.param("executorch", "qnn", "SM8650", ("qnn", "SM8650"), id="executorch-qnn"),
            pytest.param("executorch", "tensorrt", None, ("tensorrt", None), id="executorch-tensorrt"),
            pytest.param(
                "executorch",
                "XNNPACK",
                None,
                ("xnnpack", None),
                id="executorch-backend-uppercase-normalised-to-lowercase",
            ),
        ],
    )
    def test_valid_combination_resolves(
        self, export_format: str, backend: str | None, soc: str | None, expected: tuple[str | None, str | None]
    ) -> None:
        """A valid format/backend/soc combination resolves to the normalised ``(backend, soc)`` pair."""
        assert _resolve_export_backend(export_format, backend, soc) == expected

    @pytest.mark.parametrize(
        ("export_format", "backend", "soc", "message"),
        [
            pytest.param("bogus", None, None, "Unsupported export format", id="unknown-format"),
            pytest.param("executorch", None, None, "requires a valid backend", id="missing-backend"),
            pytest.param("executorch", "vulkan", None, "Unsupported backend", id="unknown-backend"),
            pytest.param("executorch", "qnn", None, "requires a valid soc", id="qnn-without-soc"),
        ],
    )
    def test_invalid_combination_raises_value_error(
        self, export_format: str, backend: str | None, soc: str | None, message: str
    ) -> None:
        """An unknown format or backend, a missing backend, or a chip-specific backend (qnn) without a soc is
        refused."""
        with pytest.raises(ValueError) as exc_info:
            _resolve_export_backend(export_format, backend, soc)

        assert message in str(exc_info.value)

    @pytest.mark.parametrize(
        ("export_format", "backend", "soc", "match"),
        [
            pytest.param("onnx", "xnnpack", None, r"backend=.*ignored", id="onnx-ignores-backend"),
            pytest.param("onnx", None, "SM8650", r"soc=.*ignored", id="onnx-ignores-soc"),
            pytest.param("executorch", "xnnpack", "SM8650", r"soc=.*ignored", id="xnnpack-ignores-soc"),
        ],
    )
    def test_unused_argument_warns(self, export_format: str, backend: str | None, soc: str | None, match: str) -> None:
        """A backend or soc the chosen format ignores raises a warning instead of passing silently."""
        with pytest.warns(UserWarning, match=match):
            _resolve_export_backend(export_format, backend, soc)


# ---------------------------------------------------------------------------
# Converter argument validation / dependency handling (no executorch required)
# ---------------------------------------------------------------------------


class TestExecuTorchExporterValidation:
    """Configuration validation and dependency-error behaviour of ``ExecuTorchExporter``."""

    def test_unsupported_backend_raises_value_error(self, tmp_path: Path) -> None:
        """An unknown delegation backend is rejected when the exporter is built, before its dependency check."""
        with pytest.raises(ValueError, match="Unsupported ExecuTorch backend"):
            ExecuTorchExporter(ExecutorchConfig(output_dir=tmp_path, backend="vulkan"))

    @pytest.mark.parametrize("backend", ["xnnpack", "coreml", "qnn", "tensorrt"])
    def test_dynamic_batch_not_supported_raises(self, tmp_path: Path, backend: str) -> None:
        """``dynamic_batch`` is refused for every backend: the format declares no dynamic-batch support.

        The refusal now fires while the exporter is constructed, before a graph is ever prepared -- the base
        ``Exporter`` checks the format's declared capabilities in ``__init__``.
        """
        with pytest.raises(NotImplementedError, match="dynamic_batch"):
            ExecuTorchExporter(ExecutorchConfig(output_dir=tmp_path, backend=backend, dynamic_batch=True))

    @pytest.mark.parametrize(
        ("backend", "delegate_module", "match"),
        [
            pytest.param(
                "coreml", "executorch.backends.apple.coreml.partition.coreml_partitioner", r"coremltools|executorch"
            ),
            pytest.param("qnn", "executorch.backends.qualcomm.utils.utils", r"QNN|executorch"),
        ],
    )
    def test_backend_missing_delegate_raises_import_error(
        self, tmp_path: Path, backend: str, delegate_module: str, match: str
    ) -> None:
        """Without its delegate package (coremltools, or an ExecuTorch build against the QNN SDK), a backend names the
        fix."""
        try:
            importlib.import_module(delegate_module)
        except Exception:
            pass
        else:
            pytest.skip(f"ExecuTorch {backend} backend is available; missing-delegate path not exercised here")
        exporter = ExecuTorchExporter(ExecutorchConfig(output_dir=tmp_path, backend=backend))
        with pytest.raises(ImportError, match=match):
            exporter(_export_graph())

    @mock.patch(f"{_EXPORTER_MODULE}.is_installed", return_value=False)
    def test_tensorrt_without_torch_tensorrt_names_the_extra(
        self, _mock_is_installed: MagicMock, tmp_path: Path
    ) -> None:
        """Without Torch-TensorRT, the tensorrt backend is refused before the forward pass, naming its extra."""
        exporter = ExecuTorchExporter(ExecutorchConfig(output_dir=tmp_path, backend="tensorrt"))

        with pytest.raises(ImportError, match=r"Torch-TensorRT .*rfdetr\[executorch-tensorrt\]"):
            exporter.check_environment()

    @mock.patch("torch.cuda.is_available", return_value=False)
    @mock.patch(f"{_EXPORTER_MODULE}._check_tensorrt_executorch_integration")
    @mock.patch(f"{_EXPORTER_MODULE}.is_installed", return_value=True)
    def test_tensorrt_without_cuda_is_refused(
        self,
        _mock_is_installed: MagicMock,
        _mock_check_integration: MagicMock,
        _mock_is_available: MagicMock,
        tmp_path: Path,
    ) -> None:
        """The tensorrt backend is refused before the forward pass on a host with no CUDA device."""
        exporter = ExecuTorchExporter(ExecutorchConfig(output_dir=tmp_path, backend="tensorrt"))

        with pytest.raises(RuntimeError, match="requires an available CUDA device"):
            exporter.check_environment()

    @mock.patch("rfdetr.export._coreml.passes.rfdetr_pass_pipeline", side_effect=RuntimeError("missing pass anchor"))
    def test_incompatible_coreml_pipeline_fails_before_preparing_graph(
        self, _mock_pipeline: MagicMock, tmp_path: Path, mocker: MockerFixture
    ) -> None:
        """A missing Core ML pass anchor stops public export before the model runs."""
        model = _prediction_model_for_task("detect")
        mocker.patch(f"{_EXPORTER_MODULE}.ExecuTorchExporter.check_dependencies")
        mocker.patch.dict(
            sys.modules,
            _fake_executorch_tree(
                {
                    "executorch.backends.apple.coreml.compiler": {"CoreMLBackend": mock.MagicMock()},
                    "executorch.backends.apple.coreml.partition.coreml_partitioner": {
                        "CoreMLPartitioner": mock.MagicMock()
                    },
                }
            ),
        )
        prepare = mocker.patch("rfdetr.export.prepare.prepare_export_graph", side_effect=AssertionError("traced model"))

        with pytest.raises(RuntimeError, match="missing pass anchor"):
            model.export(output_dir=str(tmp_path), format="executorch", backend="coreml", verbose=False)

        prepare.assert_not_called()

    @pytest.mark.parametrize("backend", ["xnnpack", "coreml", "qnn"])
    @mock.patch("torch.cuda.is_available", return_value=False)
    @mock.patch(f"{_EXPORTER_MODULE}._build_partitioner")
    def test_cpu_lowered_backends_do_not_need_cuda(
        self, _mock_partitioner: MagicMock, _mock_is_available: MagicMock, tmp_path: Path, backend: str
    ) -> None:
        """The backends that lower on the CPU pass the environment check on a host with no CUDA device."""
        exporter = ExecuTorchExporter(ExecutorchConfig(output_dir=tmp_path, backend=backend))

        exporter.check_environment()

    def test_check_executorch_available_raises_when_missing(self, mocker: MockerFixture) -> None:
        """``_check_executorch_available`` raises an actionable ImportError when executorch is absent."""
        mocker.patch.dict(sys.modules, {"executorch": None})
        with pytest.raises(ImportError) as exc_info:
            _check_executorch_available()

        assert "pip install rfdetr[executorch]" in str(exc_info.value)

    @pytest.mark.parametrize(
        ("version_return", "version_side_effect", "expectation"),
        [
            pytest.param("1.3.0", None, contextlib.nullcontext(), id="min-supported-version-ok"),
            pytest.param("1.4.1", None, contextlib.nullcontext(), id="newer-version-ok"),
            pytest.param(
                "1.2.9",
                None,
                pytest.raises(ImportError, match="requires >=1.3"),
                id="older-version-raises-import-error",
            ),
            pytest.param(
                None,
                importlib.metadata.PackageNotFoundError(),
                contextlib.nullcontext(),
                id="source-build-package-not-found-ok",
            ),
        ],
    )
    def test_check_executorch_available_version_gate(
        self,
        version_return: str | None,
        version_side_effect: Exception | None,
        expectation: Any,
        monkeypatch: pytest.MonkeyPatch,
        mocker: MockerFixture,
    ) -> None:
        """``_check_executorch_available`` accepts >=1.3, rejects <1.3, and tolerates a source build.

        A source build has no distribution metadata, so its ``PackageNotFoundError`` is swallowed rather than raised.
        """
        monkeypatch.setitem(sys.modules, "executorch", types.ModuleType("executorch"))
        mocker.patch("importlib.metadata.version", return_value=version_return, side_effect=version_side_effect)

        with expectation:
            _check_executorch_available()

    @pytest.mark.parametrize(
        ("require_runtime", "expectation"),
        [
            pytest.param(False, contextlib.nullcontext(), id="default-ignores-broken-runtime"),
            pytest.param(True, pytest.raises(ImportError, match="ABI-compatibility gap"), id="required-raises-hint"),
        ],
    )
    def test_check_executorch_available_require_runtime_with_broken_runtime(
        self, require_runtime: bool, expectation: Any, monkeypatch: pytest.MonkeyPatch, mocker: MockerFixture
    ) -> None:
        """A broken ``executorch.runtime`` is ignored by default and reported as an ABI-compatibility hint when
        required.

        Export never imports the runtime, so the default ``require_runtime=False`` must not probe it. With
        ``require_runtime=True`` the hint distinguishes the failure from a plain "not installed" error.
        """
        monkeypatch.setitem(sys.modules, "executorch", types.ModuleType("executorch"))
        monkeypatch.setitem(sys.modules, "executorch.runtime", None)
        mocker.patch("importlib.metadata.version", return_value="1.3.1")

        with expectation:
            _check_executorch_available(require_runtime=require_runtime)

    def test_check_executorch_available_require_runtime_true_passes_when_runtime_ok(
        self, monkeypatch: pytest.MonkeyPatch, mocker: MockerFixture
    ) -> None:
        """``require_runtime=True`` does not raise when ``executorch.runtime`` imports cleanly."""
        fake_executorch = types.ModuleType("executorch")
        fake_runtime_module = types.ModuleType("executorch.runtime")
        fake_runtime_module.Runtime = mock.MagicMock()
        fake_executorch.runtime = fake_runtime_module
        monkeypatch.setitem(sys.modules, "executorch", fake_executorch)
        monkeypatch.setitem(sys.modules, "executorch.runtime", fake_runtime_module)
        mocker.patch("importlib.metadata.version", return_value="1.3.1")

        _check_executorch_available(require_runtime=True)  # must not raise

    @pytest.mark.parametrize(
        ("torch_version", "expectation"),
        [
            pytest.param("2.12.1", pytest.raises(ImportError, match="tensor does not have a device"), id="2.12"),
            pytest.param("2.13.0", contextlib.nullcontext(), id="2.13"),
            pytest.param("2.14.1+cpu", contextlib.nullcontext(), id="2.14-local-version"),
        ],
    )
    def test_check_executorch_available_require_runtime_refuses_executorch_1_5_on_old_torch(
        self, torch_version: str, expectation: Any, monkeypatch: pytest.MonkeyPatch, mocker: MockerFixture
    ) -> None:
        """A torch older than 2.13 next to executorch 1.5 imports cleanly but fails every execute, so it is refused."""
        fake_runtime_module = types.ModuleType("executorch.runtime")
        fake_runtime_module.Runtime = mock.MagicMock()
        monkeypatch.setitem(sys.modules, "executorch", types.ModuleType("executorch"))
        monkeypatch.setitem(sys.modules, "executorch.runtime", fake_runtime_module)
        versions = {"executorch": "1.5.1", "torch": torch_version}
        mocker.patch("importlib.metadata.version", side_effect=versions.__getitem__)

        with expectation:
            _check_executorch_available(require_runtime=True)

    def test_load_executorch_method_runs_guard_before_touching_runtime(
        self, monkeypatch: pytest.MonkeyPatch, mocker: MockerFixture
    ) -> None:
        """``load_executorch_method`` runs the ABI guard first; a guard failure never reaches ``Runtime``.

        Regression guard for the loader's defining behavior: the guard and ``Runtime.load_program`` were previously only
        exercised separately (reimplemented inline), never through this function itself, so a change that reordered or
        dropped the guard call would have gone undetected.
        """
        fake_runtime_module = types.ModuleType("executorch.runtime")
        fake_runtime_module.Runtime = mock.MagicMock()
        monkeypatch.setitem(sys.modules, "executorch.runtime", fake_runtime_module)
        mocker.patch(
            f"{_EXPORTER_MODULE}._check_executorch_available", side_effect=ImportError("ABI-compatibility gap")
        )

        with pytest.raises(ImportError, match="ABI-compatibility gap"):
            load_executorch_method("unused.pte")

        fake_runtime_module.Runtime.get.assert_not_called()

    def test_load_executorch_method_forwards_path_and_method_name(
        self, monkeypatch: pytest.MonkeyPatch, mocker: MockerFixture
    ) -> None:
        """``load_executorch_method`` forwards the ``.pte`` path and method name to the runtime unchanged."""
        fake_runtime_module = types.ModuleType("executorch.runtime")
        fake_runtime_module.Runtime = mock.MagicMock()
        runtime_instance = fake_runtime_module.Runtime.get.return_value
        monkeypatch.setitem(sys.modules, "executorch.runtime", fake_runtime_module)
        mocker.patch(f"{_EXPORTER_MODULE}._check_executorch_available")

        result = load_executorch_method(Path("model.pte"), method_name="encode")

        runtime_instance.load_program.assert_called_once_with("model.pte")
        runtime_instance.load_program.return_value.load_method.assert_called_once_with("encode")
        assert result is runtime_instance.load_program.return_value.load_method.return_value

    def test_executorch_without_its_lowering_entry_point_is_refused(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mocker: MockerFixture
    ) -> None:
        """An ``executorch`` that imports without ``executorch.exir`` fails the dependency check, before lowering."""
        exporter = ExecuTorchExporter(ExecutorchConfig(output_dir=tmp_path, backend="xnnpack"))
        monkeypatch.setitem(sys.modules, "executorch", types.ModuleType("executorch"))
        monkeypatch.setitem(sys.modules, "executorch.exir", None)
        mocker.patch("importlib.metadata.version", return_value="1.3.1")

        with pytest.raises(ImportError, match="executorch.exir"):
            exporter.check_dependencies()

    def test_output_dir_is_used_as_provided(self, tmp_path: Path, mocker: MockerFixture) -> None:
        """Without executorch the export raises ImportError with an install hint and creates nothing.

        ``output_dir`` is caller-owned: the exporter passes it through unsanitized (unlike ``variant_name``). The
        ImportError fires before any mkdir on the missing-dependency path, so nothing is created.
        """
        mocker.patch.dict(sys.modules, {"executorch": None})
        exporter = ExecuTorchExporter(
            ExecutorchConfig(output_dir=tmp_path / "some" / "nested" / "dir", backend="xnnpack")
        )

        with pytest.raises(ImportError) as exc_info:
            exporter(_export_graph())

        assert "pip install rfdetr[executorch]" in str(exc_info.value)
        assert not (tmp_path / "some").exists()


# ---------------------------------------------------------------------------
# format="executorch" wiring through RFDETR.export() (heavy deps mocked)
# ---------------------------------------------------------------------------


class TestExportFormatParameter:
    """Tests for ``format="executorch"`` wiring through ``RFDETR.export()``."""

    @pytest.fixture(autouse=True)
    def _patch_export_deps(self, tmp_path: Path) -> Any:
        """Mock the heavy export dependencies so ``RFDETR.export()`` is fast and dependency-free."""
        self._tmp_path = tmp_path
        pte_out = tmp_path / "inference_model.pte"
        pte_out.write_bytes(b"pte")

        self._mock_stack = contextlib.ExitStack()
        self._mock_stack.enter_context(mock.patch("rfdetr.export.base.write_metadata"))
        # make_infer_image returns a small tensor instead of building a real image.
        self._mock_stack.enter_context(
            mock.patch(
                "rfdetr.export.prepare.make_infer_image",
                return_value=torch.zeros(1, 3, 560, 560),
            )
        )
        # The CPU job has no executorch, which RFDETR.export() checks for before the forward pass.
        self._mock_stack.enter_context(
            mock.patch("rfdetr.export._executorch.exporter.ExecuTorchExporter.check_dependencies")
        )
        self._mock_stack.enter_context(mock.patch(f"{_EXPORTER_MODULE}.ExecuTorchExporter.check_environment"))
        # Mock the conversion so no torch.export / executorch work happens. autospec keeps the exporter instance
        # as the first positional argument, which is how the tests below read back the resolved configuration.
        self._mock_executorch_convert = self._mock_stack.enter_context(
            mock.patch(
                "rfdetr.export._executorch.exporter.ExecuTorchExporter._convert",
                autospec=True,
                return_value=pte_out,
            )
        )
        # Mock export_onnx so the ONNX-format branch is also dependency-free.
        self._mock_export_onnx = self._mock_stack.enter_context(
            mock.patch(
                "rfdetr.export._onnx.exporter.OnnxExporter._convert",
                return_value=str(tmp_path / "inference_model.onnx"),
            )
        )
        yield
        self._mock_stack.close()

    @pytest.mark.parametrize("export_format", ["executorch", "pte"])
    def test_executorch_format_calls_exporter(self, export_format: str) -> None:
        """``format="executorch"`` — and its ``"pte"`` alias — run the ExecuTorch exporter and warn (experimental)."""
        obj = _make_rfdetr()
        with pytest.warns(UserWarning, match="experimental"):
            obj.export(format=export_format, backend="xnnpack", output_dir=str(self._tmp_path / "out"))
        self._mock_executorch_convert.assert_called_once()

    def test_notes_ignored_with_warning_for_executorch_format(self) -> None:
        """``notes`` has no metadata slot in ``.pte``; passing it with ``format="executorch"`` warns and is dropped."""
        obj = _make_rfdetr()
        with pytest.warns(UserWarning, match=r"`notes` is not forwarded to format='executorch'"):
            obj.export(
                format="executorch",
                backend="xnnpack",
                notes="some provenance notes",
                output_dir=str(self._tmp_path / "out"),
            )

    def test_executorch_format_does_not_call_export_onnx(self) -> None:
        """``format="executorch"`` never runs the ONNX conversion."""
        obj = _make_rfdetr()
        obj.export(format="executorch", backend="xnnpack", output_dir=str(self._tmp_path / "out"))
        self._mock_export_onnx.assert_not_called()

    @pytest.mark.parametrize(
        ("backend", "soc"),
        [
            pytest.param("xnnpack", None, id="xnnpack"),
            pytest.param("coreml", None, id="coreml"),
            pytest.param("qnn", "SM8650", id="qnn"),
        ],
    )
    def test_backend_forwarded_to_converter(self, backend: str, soc: str | None) -> None:
        """The requested backend reaches the exporter configuration."""
        obj = _make_rfdetr()
        obj.export(format="executorch", backend=backend, soc=soc, output_dir=str(self._tmp_path / "out"))
        assert self._mock_executorch_convert.call_args.args[0].config.backend == backend

    @pytest.mark.parametrize(
        ("backend", "soc", "expected_soc"),
        [
            pytest.param("qnn", "SM8750", "SM8750", id="qnn-forwards-soc"),
            pytest.param("xnnpack", None, None, id="non-qnn-has-no-soc"),
        ],
    )
    def test_soc_in_converter_config(self, backend: str, soc: str | None, expected_soc: str | None) -> None:
        """The requested QNN soc reaches the exporter configuration; xnnpack/coreml bake in none, so its default
        wins."""
        obj = _make_rfdetr()
        obj.export(format="executorch", backend=backend, soc=soc, output_dir=str(self._tmp_path / "out"))
        assert self._mock_executorch_convert.call_args.args[0].config.soc == expected_soc

    def test_dynamic_batch_raises_before_converter(self) -> None:
        """dynamic_batch=True is refused by RFDETR.export() before the conversion is invoked."""
        obj = _make_rfdetr()
        with pytest.raises(NotImplementedError, match="dynamic_batch"):
            obj.export(
                format="executorch", backend="xnnpack", dynamic_batch=True, output_dir=str(self._tmp_path / "out")
            )
        self._mock_executorch_convert.assert_not_called()

    def test_onnx_format_does_not_call_executorch_exporter(self) -> None:
        """``format="onnx"`` never runs the ExecuTorch conversion."""
        obj = _make_rfdetr()
        obj.export(format="onnx", output_dir=str(self._tmp_path / "out"))
        self._mock_executorch_convert.assert_not_called()

    # Invalid-format rejection is format-agnostic and covered once in tests/export/coreml/test_export.py
    # and tests/export/core/test_registry.py.

    def test_converter_import_error_propagates(self, monkeypatch: pytest.MonkeyPatch, mocker: MockerFixture) -> None:
        """If the executorch converter cannot be imported, ``export()`` surfaces an actionable ImportError."""
        obj = _make_rfdetr()
        # Bypass _resolve_export_backend's own converter import, then make the dispatch-site import fail.
        mocker.patch("rfdetr.export._backend._resolve_export_backend", return_value=("xnnpack", None))
        monkeypatch.setitem(sys.modules, "rfdetr.export._executorch.exporter", None)

        with pytest.raises(ImportError):
            obj.export(format="executorch", backend="xnnpack", output_dir=str(self._tmp_path / "out"))


# ---------------------------------------------------------------------------
# Converter body coverage with executorch fully mocked (no optional package, no native libraries)
# ---------------------------------------------------------------------------


def _fake_executorch_tree(leaves: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Build a ``sys.modules`` patch dict for the converter's lazy imports.

    Each leaf dotted module is created with the given attributes, plus empty parent packages, so a ``from
    executorch.<...> import <name>`` succeeds even when the real ``executorch`` is not installed.

    Examples:
        >>> tree = _fake_executorch_tree({"executorch.foo": {"Bar": 42}})
        >>> "executorch" in tree
        True
        >>> "executorch.foo" in tree
        True
        >>> tree["executorch.foo"].Bar
        42
    """
    out: dict[str, Any] = {}
    for dotted, attrs in leaves.items():
        parts = dotted.split(".")
        for i in range(1, len(parts) + 1):
            name = ".".join(parts[:i])
            if name not in out:
                module = types.ModuleType(name)
                module.__path__ = []  # mark as a package so nested submodule imports resolve
                out[name] = module
        for key, value in attrs.items():
            setattr(out[dotted], key, value)
    return out


class TestBuildPartitioner:
    """``_build_partitioner`` backend selection and missing-extension handling (executorch mocked)."""

    def test_xnnpack_partitioner_has_no_arguments(self, mocker: MockerFixture) -> None:
        """The XNNPACK partitioner is built with its own defaults."""
        partitioner_cls = mock.MagicMock()
        leaf = "executorch.backends.xnnpack.partition.xnnpack_partitioner"
        mocker.patch.dict(sys.modules, _fake_executorch_tree({leaf: {"XnnpackPartitioner": partitioner_cls}}))

        assert _build_partitioner("xnnpack") == [partitioner_cls.return_value]

        partitioner_cls.assert_called_once_with()

    @mock.patch("rfdetr.export._coreml.passes.rfdetr_pass_pipeline")
    def test_coreml_partitioner_only_sets_the_pass_pipeline(
        self, pass_pipeline: MagicMock, mocker: MockerFixture
    ) -> None:
        """RF-DETR's pass pipeline is the only compile spec, so the delegate keeps its iOS15 / fp16 defaults."""
        partitioner_cls, backend_cls = mock.MagicMock(), mock.MagicMock()
        mocker.patch.dict(
            sys.modules,
            _fake_executorch_tree(
                {
                    "executorch.backends.apple.coreml.compiler": {"CoreMLBackend": backend_cls},
                    "executorch.backends.apple.coreml.partition.coreml_partitioner": {
                        "CoreMLPartitioner": partitioner_cls
                    },
                }
            ),
        )

        assert _build_partitioner("coreml") == [partitioner_cls.return_value]

        generate_spec = backend_cls.generate_pass_pipeline_compile_spec
        generate_spec.assert_called_once_with(pass_pipeline.return_value.passes)
        partitioner_cls.assert_called_once_with(compile_specs=[generate_spec.return_value])

    @pytest.mark.parametrize(
        ("backend", "leaf"),
        [
            pytest.param("xnnpack", "executorch.backends.xnnpack.partition.xnnpack_partitioner", id="xnnpack"),
            pytest.param("coreml", "executorch.backends.apple.coreml.partition.coreml_partitioner", id="coreml"),
        ],
    )
    def test_missing_extension_raises_import_error(self, backend: str, leaf: str, mocker: MockerFixture) -> None:
        """A backend whose partitioner module cannot be imported names the missing module as its cause."""
        modules = _fake_executorch_tree(
            {"executorch.backends.apple.coreml.compiler": {"CoreMLBackend": mock.MagicMock()}, leaf: {}}
        )
        mocker.patch.dict(sys.modules, modules | {leaf: None})

        with pytest.raises(ImportError) as error:
            _build_partitioner(backend)

        cause = error.value.__cause__
        assert isinstance(cause, ModuleNotFoundError)
        assert cause.name == leaf

    def test_unknown_backend_raises_value_error(self) -> None:
        """A backend with no partitioner is refused."""
        with pytest.raises(ValueError, match="Unsupported ExecuTorch backend"):
            _build_partitioner("bogus")


class TestLowerQnn:
    """``_lower_qnn`` lowering, SoC validation, and missing-delegate handling (qualcomm backend mocked)."""

    @staticmethod
    def _qnn_modules() -> tuple[dict[str, Any], Any, Any]:
        program = mock.MagicMock()
        program.buffer = b"QNNPTE"
        edge = mock.MagicMock()
        edge.to_executorch.return_value = program

        class _QcomChipset:
            SM8650 = 30
            SM8750 = 69

        class _QnnOperatorSupport:
            def is_node_supported(self, *args: Any, **kwargs: Any) -> bool:
                return True

        mods = _fake_executorch_tree(
            {
                "executorch.backends.qualcomm.serialization.qc_schema": {"QcomChipset": _QcomChipset},
                "executorch.backends.qualcomm.partition.qnn_partitioner": {"QnnOperatorSupport": _QnnOperatorSupport},
                "executorch.backends.qualcomm.utils.utils": {
                    "generate_htp_compiler_spec": mock.MagicMock(return_value="htp"),
                    "generate_qnn_executorch_compiler_spec": mock.MagicMock(return_value="specs"),
                    "to_edge_transform_and_lower_to_qnn": mock.MagicMock(return_value=edge),
                },
            }
        )
        return mods, program, edge

    def test_success_returns_executorch_program(self, mocker: MockerFixture) -> None:
        """A successful QNN lowering returns the ExecuTorch program, exporting with ``strict=False``."""
        mods, program, edge = self._qnn_modules()

        # Make the (mocked) QNN lowering call torch.export.export so the strict=False shim that _lower_qnn
        # installs around it is exercised; _original_export (the patched base export) should receive strict=False.
        def _lower(model: Any, args: Any, compiler_specs: Any, skip_node_op_set: Any = None) -> Any:
            torch.export.export(model, args, strict=True)
            return edge

        mods["executorch.backends.qualcomm.utils.utils"].to_edge_transform_and_lower_to_qnn.side_effect = _lower
        mocker.patch.dict(sys.modules, mods)
        base_export = mocker.patch("torch.export.export")

        result = _lower_qnn(mock.MagicMock(), torch.zeros(1, 3, 8, 8), soc_model="sm8650")

        assert result is program
        assert base_export.call_args.kwargs.get("strict") is False

    def test_op_support_exception_is_treated_as_unsupported(self, mocker: MockerFixture) -> None:
        """A raising ``QnnOperatorSupport.is_node_supported`` leaves the node on CPU and is restored afterwards.

        The raise (no HTP visitor, weightless LayerNorm) is caught instead of aborting the lowering.
        """
        mods, program, edge = self._qnn_modules()
        qnn_support_cls = mods["executorch.backends.qualcomm.partition.qnn_partitioner"].QnnOperatorSupport

        def _raise(self: Any, *args: Any, **kwargs: Any) -> bool:
            raise AttributeError("'NoneType' object has no attribute 'name'")  # weightless-LayerNorm signature

        qnn_support_cls.is_node_supported = _raise
        original = qnn_support_cls.is_node_supported
        seen: dict[str, Any] = {}

        def _lower(model: Any, args: Any, compiler_specs: Any, skip_node_op_set: Any = None) -> Any:
            # while lowering, the wrapper is installed -> a throwing support check returns False, not raises
            seen["supported"] = qnn_support_cls().is_node_supported(object())
            return edge

        mods["executorch.backends.qualcomm.utils.utils"].to_edge_transform_and_lower_to_qnn.side_effect = _lower
        mocker.patch.dict(sys.modules, mods)

        result = _lower_qnn(mock.MagicMock(), torch.zeros(1, 3, 8, 8), soc_model="sm8650")

        assert result is program
        assert seen["supported"] is False  # exception swallowed -> CPU fallback
        assert qnn_support_cls.is_node_supported is original  # restored after lowering

    def test_unknown_soc_raises_value_error(self, mocker: MockerFixture) -> None:
        """A SoC name the QNN schema does not define is refused."""
        mods, _, _ = self._qnn_modules()
        mocker.patch.dict(sys.modules, mods)
        with pytest.raises(ValueError, match="Unknown QNN SoC"):
            _lower_qnn(mock.MagicMock(), torch.zeros(1, 3, 8, 8), soc_model="SM9999")

    def test_missing_delegate_raises_import_error(self, mocker: MockerFixture) -> None:
        """Without the QNN delegate modules, lowering raises an ``ImportError`` naming QNN or executorch."""
        mocker.patch.dict(sys.modules, {"executorch.backends.qualcomm.serialization.qc_schema": None})
        with pytest.raises(ImportError, match="QNN|executorch"):
            _lower_qnn(mock.MagicMock(), torch.zeros(1, 3, 8, 8), soc_model="SM8650")


class TestLowerTensorRT:
    """``_lower_tensorrt`` compile and packing steps, and missing-package handling (Torch-TensorRT mocked)."""

    def test_compiles_the_exported_graph_and_packs_it(self, mocker: MockerFixture) -> None:
        """The non-strict export of the model on CUDA is compiled by TensorRT and packed by its ExecuTorch exporter."""
        executorch_api = mock.MagicMock()
        torch_tensorrt = mock.MagicMock(executorch=executorch_api)
        mocker.patch.dict(sys.modules, {"torch_tensorrt": torch_tensorrt, "torch_tensorrt.executorch": executorch_api})
        export = mocker.patch("torch.export.export")
        model = mock.MagicMock()
        example = mock.MagicMock()

        result = _lower_tensorrt(model, example)

        assert export.call_args_list == [
            mock.call(model.cuda.return_value, (example.cuda.return_value,), strict=False),
            mock.call(torch_tensorrt.dynamo.compile.return_value, (example.cuda.return_value,), strict=False),
        ]
        torch_tensorrt.dynamo.compile.assert_called_once_with(
            export.return_value, arg_inputs=[example.cuda.return_value], require_full_compilation=True
        )
        executorch_api.export.assert_called_once_with(export.return_value)
        assert result is executorch_api.export.return_value.to_executorch.return_value

    def test_missing_torch_tensorrt_names_the_extra(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Without Torch-TensorRT, lowering raises an ``ImportError`` that names the extra to install."""
        monkeypatch.setitem(sys.modules, "torch_tensorrt", None)

        with pytest.raises(ImportError, match=r"Torch-TensorRT .*rfdetr\[executorch-tensorrt\]"):
            _lower_tensorrt(mock.MagicMock(), torch.zeros(1, 3, 8, 8))

    def test_broken_torch_tensorrt_keeps_its_own_error(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """An installed Torch-TensorRT that fails to load raises its own error, not the install hint."""
        real_import = builtins.__import__

        def import_without_tensorrt(name: str, *args: Any, **kwargs: Any) -> Any:
            if name.startswith("torch_tensorrt"):
                raise ModuleNotFoundError("No module named 'tensorrt'", name="tensorrt")
            return real_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", import_without_tensorrt)

        with pytest.raises(ModuleNotFoundError, match="No module named 'tensorrt'"):
            _lower_tensorrt(mock.MagicMock(), torch.zeros(1, 3, 8, 8))


class TestExecuTorchExporterBody:
    """``ExecuTorchExporter`` lowering dispatch + ``.pte`` writing, with executorch and its backends mocked."""

    @staticmethod
    def _generic_modules(buffer: bytes = b"PTEBYTES") -> dict[str, Any]:
        program = mock.MagicMock()
        program.buffer = buffer
        edge = mock.MagicMock()
        edge.to_executorch.return_value = program
        # Building the real pass pipeline needs coremltools.
        passes = types.SimpleNamespace(rfdetr_pass_pipeline=mock.MagicMock())
        return {"rfdetr.export._coreml.passes": passes} | _fake_executorch_tree(
            {
                "executorch.exir": {"to_edge_transform_and_lower": mock.MagicMock(return_value=edge)},
                "executorch.exir.passes.constant_prop_pass": {"constant_prop_pass": mock.MagicMock()},
                "executorch.backends.transforms.addmm_mm_to_linear": {"AddmmToLinearTransform": mock.MagicMock()},
                "executorch.backends.xnnpack.partition.xnnpack_partitioner": {"XnnpackPartitioner": mock.MagicMock()},
                "executorch.backends.apple.coreml.compiler": {"CoreMLBackend": mock.MagicMock()},
                "executorch.backends.apple.coreml.partition.coreml_partitioner": {
                    "CoreMLPartitioner": mock.MagicMock()
                },
            }
        )

    @pytest.mark.parametrize("backend", [pytest.param("xnnpack", id="xnnpack"), pytest.param("coreml", id="coreml")])
    def test_generic_backend_writes_pte(self, tmp_path: Path, backend: str, mocker: MockerFixture) -> None:
        """The generic backends write the lowered program's buffer to ``inference_model_<backend>.pte``."""
        exporter = ExecuTorchExporter(ExecutorchConfig(output_dir=tmp_path, backend=backend))
        mocker.patch.dict(sys.modules, self._generic_modules(b"PTE"))
        mocker.patch("torch.export.export")

        out = exporter(_export_graph())

        assert out.name == f"inference_model_{backend}.pte"
        assert out.read_bytes() == b"PTE"

    @pytest.mark.parametrize("backend", [pytest.param("xnnpack", id="xnnpack"), pytest.param("coreml", id="coreml")])
    def test_generic_backend_lowers_with_addmm_to_linear_transform(
        self, tmp_path: Path, backend: str, mocker: MockerFixture
    ) -> None:
        """Lowering must recombine addmm/mm into ``aten.linear`` via ``AddmmToLinearTransform``.

        ``torch.export`` decomposes every ``nn.Linear`` into ``addmm``; the ops the XNNPACK partitioner does not
        delegate then fall back to ExecuTorch's slow portable ``addmm.out`` kernel. Passing ``AddmmToLinearTransform``
        recombines them into ``aten.linear`` (2.5x faster end-to-end on RFDETRNano, numerically identical -- see PR
        benchmark).
        """
        mods = self._generic_modules()
        transform_cls = mods["executorch.backends.transforms.addmm_mm_to_linear"].AddmmToLinearTransform
        exporter = ExecuTorchExporter(ExecutorchConfig(output_dir=tmp_path, backend=backend))
        mocker.patch.dict(sys.modules, mods)
        mocker.patch("torch.export.export")

        exporter(_export_graph())

        lower_kwargs = mods["executorch.exir"].to_edge_transform_and_lower.call_args.kwargs
        assert lower_kwargs.get("transform_passes") == [transform_cls.return_value]

    def test_xnnpack_prepares_the_captured_program_before_lowering(self, tmp_path: Path, mocker: MockerFixture) -> None:
        """XNNPACK decomposes attention, then folds constants, then lowers the folded program.

        ``torch.export.export`` and both passes are mocked, so the program each call receives is the only evidence that
        the passes run once, in this order, and that the lowering gets their result.
        """
        mods = self._generic_modules()
        exporter = ExecuTorchExporter(ExecutorchConfig(output_dir=tmp_path, backend="xnnpack"))
        mocker.patch.dict(sys.modules, mods)
        export = mocker.patch("torch.export.export")
        decompose = mocker.patch(f"{_EXPORTER_MODULE}.decompose_attention")
        fold = mocker.patch(f"{_EXPORTER_MODULE}.fold_constants")

        exporter(_export_graph())

        decompose.assert_called_once_with(export.return_value)
        fold.assert_called_once_with(decompose.return_value)
        assert mods["executorch.exir"].to_edge_transform_and_lower.call_args.args[0] is fold.return_value

    def test_coreml_lowers_the_captured_program_unchanged(self, tmp_path: Path, mocker: MockerFixture) -> None:
        """CoreML gets neither XNNPACK pass: the lowering receives the program ``torch.export.export`` captured."""
        mods = self._generic_modules()
        exporter = ExecuTorchExporter(ExecutorchConfig(output_dir=tmp_path, backend="coreml"))
        mocker.patch.dict(sys.modules, mods)
        export = mocker.patch("torch.export.export")
        decompose = mocker.patch(f"{_EXPORTER_MODULE}.decompose_attention")
        fold = mocker.patch(f"{_EXPORTER_MODULE}.fold_constants")

        exporter(_export_graph())

        decompose.assert_not_called()
        fold.assert_not_called()
        assert mods["executorch.exir"].to_edge_transform_and_lower.call_args.args[0] is export.return_value

    def test_variant_name_sanitized_to_basename(self, tmp_path: Path, mocker: MockerFixture) -> None:
        """A path-like ``variant_name`` is reduced to its basename stem (mirrors the ONNX exporter)."""
        exporter = ExecuTorchExporter(
            ExecutorchConfig(output_dir=tmp_path, backend="xnnpack", variant_name="sub/dir/rfdetr-nano.pte")
        )
        mocker.patch.dict(sys.modules, self._generic_modules())
        mocker.patch("torch.export.export")

        out = exporter(_export_graph())

        assert out.name == "rfdetr-nano_xnnpack.pte"

    def test_output_name_overrides_and_suppresses_backend_suffix(self, tmp_path: Path, mocker: MockerFixture) -> None:
        """``output_name`` names the ``.pte`` verbatim, suppressing the ``_{backend}`` suffix."""
        exporter = ExecuTorchExporter(
            ExecutorchConfig(output_dir=tmp_path, backend="xnnpack", variant_name="rfdetr-nano", output_name="my-model")
        )
        mocker.patch.dict(sys.modules, self._generic_modules())
        mocker.patch("torch.export.export")

        out = exporter(_export_graph())

        assert out.name == "my-model.pte"

    @pytest.mark.parametrize("output_name", [None, "custom"])
    def test_backbone_only_does_not_collide_with_full_detector_export(
        self, tmp_path: Path, output_name: str | None
    ) -> None:
        """Backbone export leaves the full detector artifact intact for variant and custom names."""
        exporter = ExecuTorchExporter(
            ExecutorchConfig(
                output_dir=tmp_path, backend="xnnpack", variant_name="rfdetr-nano", output_name=output_name
            )
        )
        with mock.patch.dict(sys.modules, self._generic_modules(b"FULL")), mock.patch("torch.export.export"):
            full_out = exporter(_export_graph())
        with mock.patch.dict(sys.modules, self._generic_modules(b"BACKBONE")), mock.patch("torch.export.export"):
            backbone_out = exporter(_export_graph(backbone_only=True))

        assert full_out != backbone_out
        assert backbone_out.name == ("custom-backbone.pte" if output_name else "rfdetr-nano_xnnpack-backbone.pte")
        assert full_out.read_bytes() == b"FULL"
        assert backbone_out.read_bytes() == b"BACKBONE"

    def test_backbone_only_bare_default_uses_backbone_model_stem(self, tmp_path: Path, mocker: MockerFixture) -> None:
        """Without a variant/output_name, ``backbone_only=True`` falls back to the ``backbone_model`` stem.

        This mirrors the ONNX exporter and avoids a redundant ``-backbone`` marker on the generic default.
        """
        exporter = ExecuTorchExporter(ExecutorchConfig(output_dir=tmp_path, backend="xnnpack"))
        mocker.patch.dict(sys.modules, self._generic_modules())
        mocker.patch("torch.export.export")

        out = exporter(_export_graph(backbone_only=True))

        assert out.name == "backbone_model_xnnpack.pte"

    def test_lowering_failure_wrapped_as_runtime_error(self, tmp_path: Path, mocker: MockerFixture) -> None:
        """A failure inside ExecuTorch lowering surfaces as a ``RuntimeError`` naming the export."""
        mods = self._generic_modules()
        mods["executorch.exir"].to_edge_transform_and_lower.side_effect = RuntimeError("boom")
        exporter = ExecuTorchExporter(ExecutorchConfig(output_dir=tmp_path, backend="xnnpack"))
        mocker.patch.dict(sys.modules, mods)
        mocker.patch("torch.export.export")

        with pytest.raises(RuntimeError, match="ExecuTorch export failed"):
            exporter(_export_graph())

    def test_qnn_backend_dispatches_to_lower_qnn(self, tmp_path: Path, mocker: MockerFixture) -> None:
        """The qnn backend lowers through ``_lower_qnn`` and names the artifact after the SoC."""
        program = mock.MagicMock()
        program.buffer = b"QNN"
        exporter = ExecuTorchExporter(ExecutorchConfig(output_dir=tmp_path, backend="qnn", soc="SM8650"))
        mocker.patch.dict(sys.modules, self._generic_modules())
        mock_lower = mocker.patch("rfdetr.export._executorch.exporter._lower_qnn", return_value=program)

        out = exporter(_export_graph())

        mock_lower.assert_called_once()
        assert out.read_bytes() == b"QNN"
        assert out.name == "inference_model_qnn_SM8650.pte"

    def test_tensorrt_backend_dispatches_to_lower_tensorrt(self, tmp_path: Path, mocker: MockerFixture) -> None:
        """The tensorrt backend lowers through ``_lower_tensorrt`` and names the artifact after the backend."""
        program = mock.MagicMock()
        program.buffer = b"TRT"
        exporter = ExecuTorchExporter(ExecutorchConfig(output_dir=tmp_path, backend="tensorrt"))
        mocker.patch.dict(sys.modules, self._generic_modules())
        mocker.patch(f"{_EXPORTER_MODULE}.is_installed", return_value=True)
        mocker.patch(f"{_EXPORTER_MODULE}._check_tensorrt_executorch_integration")
        mocker.patch("torch.cuda.is_available", return_value=True)
        mocker.patch("torch.cuda.current_device", return_value=0)
        mocker.patch("torch.cuda.get_device_capability", return_value=(8, 0))
        mock_lower = mocker.patch(f"{_EXPORTER_MODULE}._lower_tensorrt", return_value=program)

        graph = _export_graph()
        out = exporter(graph)

        mock_lower.assert_called_once()
        assert mock_lower.call_args.args[1] is graph.input_tensors
        assert out.read_bytes() == b"TRT"
        assert out.name == "inference_model_tensorrt.pte"


class TestPackageAvailabilityFlag:
    """The ``_IS_EXECUTORCH_AVAILABLE`` flag set at package import."""

    @pytest.fixture(autouse=True)
    def _restore_package_state(self) -> Any:
        """Reload the real package after every test in this class, even when the test body raises.

        Each test reloads ``rfdetr.export._executorch`` under a mock to force one branch of the availability check;
        ``importlib.reload`` mutates the module object in place, so a restore that only runs on the success path (a bare
        statement after the ``with`` block) is skipped whenever an assertion inside the mocked reload fails -- leaking
        the mocked ``_IS_EXECUTORCH_AVAILABLE`` state into every later test that imports the package. Restoring in
        fixture teardown guarantees it always runs.
        """
        yield
        import importlib

        import rfdetr.export._executorch as pkg

        importlib.reload(pkg)

    def test_true_when_executorch_importable(self, mocker: MockerFixture) -> None:
        """Reloading the package with executorch importable sets the flag True (the success branch)."""
        import rfdetr.export._executorch as pkg

        mocker.patch.dict(sys.modules, _fake_executorch_tree({"executorch": {}}))

        reloaded = importlib.reload(pkg)

        assert reloaded._IS_EXECUTORCH_AVAILABLE is True

    def test_false_when_executorch_missing(self, mocker: MockerFixture) -> None:
        """Reloading the package with executorch unavailable sets the flag False (the except branch).

        Covered explicitly (not just by the import-time state) so the result is deterministic whether or not the
        executorch extra happens to be installed in the test environment.
        """
        import rfdetr.export._executorch as pkg

        mocker.patch(f"{_EXPORTER_MODULE}._check_executorch_available", side_effect=ImportError("no executorch"))

        reloaded = importlib.reload(pkg)

        assert reloaded._IS_EXECUTORCH_AVAILABLE is False


# ---------------------------------------------------------------------------
# Real end-to-end export + numerical parity (requires the executorch package)
# ---------------------------------------------------------------------------


_ASSET_HOST = "media.roboflow.com"
_ASSET_PORT = 443


@pytest.fixture(scope="module")
def photo_asset(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Download a real photograph from supervision's image assets.

    A photograph, not noise: the ExecuTorch runtime reads its input buffer as contiguous NCHW, so
    a non-contiguous input is only detectably wrong when pixel values vary across the layout it
    misreads. Constant and all-zero images are layout-invariant and a ``torch.randn`` tensor is
    already contiguous, which is why neither exposes issue #1233.

    Returns:
        Path to the downloaded JPEG.
    """
    if not is_online(_ASSET_HOST, _ASSET_PORT):
        pytest.skip(f"Offline environment, cannot reach {_ASSET_HOST} for supervision image assets.")

    from supervision.assets import ImageAssets, download_assets

    # download_assets writes to the process working directory and has no destination argument.
    destination = tmp_path_factory.mktemp("assets")
    previous = os.getcwd()
    os.chdir(destination)
    try:
        filename = download_assets(ImageAssets.SOCCER)
    finally:
        os.chdir(previous)
    return destination / filename


# XNNPACK fp32 matches eager to ~1e-5 on boxes/logits (observed with random weights: boxes 0.0, logits ~1.0e-5); the
# bound leaves headroom for BLAS/XNNPACK build differences, well under the >=1e-3 structural-failure scale.
_EXECUTORCH_DETECTION_MAX_ABS_DIFF = 5e-5
# Segmentation masks are upsampled/decoded, so they are noisier: ~1.04e-4 observed on the CI runner with pinned seeds;
# the bound is ~2x that, still well under the >=1e-3 structural-failure scale.
_EXECUTORCH_SEGMENTATION_MAX_ABS_DIFF = 2e-4


def validate_executorch_vs_pytorch(
    pte_path: Path, model: Any, example: torch.Tensor, *, output_names: tuple[str, ...], bound: float
) -> None:
    """Compare ExecuTorch outputs to eager export-mode PyTorch, one bound for every output.

    Args:
        pte_path: Path to the exported ``.pte``.
        model: Export-mode PyTorch module on CPU.
        example: ``(N, C, H, W)`` tensor used for both forwards.
        output_names: The outputs the head yields, in order, for the failure message.
        bound: Largest accepted max-abs-diff over any output.

    Raises:
        AssertionError: When the output count or shape disagrees or a max-abs-diff reaches *bound*.

    Examples:
        Skipped: needs a real ``.pte`` artifact and the ``executorch`` package; ``TestExecutorchEndToEnd`` calls it.

        >>> names = ("boxes", "logits")
        >>> validate_executorch_vs_pytorch(pte_path, model, example, output_names=names, bound=5e-5)  # doctest: +SKIP
    """
    diffs = _runtime_parity(model, example, pte_path)
    assert len(diffs) == len(output_names), f"export must yield {output_names}, got {len(diffs)} outputs"
    # all(), not max(): NaN compares False, while max([0.0, nan]) returns 0.0 and would hide a NaN output.
    assert all(diff < bound for diff in diffs), (
        f"ExecuTorch outputs diverge from PyTorch: max abs diffs {dict(zip(output_names, diffs))} (bound={bound})"
    )


#: Remedy the shared ``_assert_well_conditioned`` suggests when an ExecuTorch parity input is ill-conditioned.
_EXECUTORCH_CONDITIONING_HINT = (
    "lower _EXECUTORCH_E2E_NUM_QUERIES or change the parity input rather than loosening the bound"
)


#: Variants the e2e exports cover, each as ``(model class, output names, parity bound)``.
_EXECUTORCH_E2E_VARIANTS = [
    pytest.param(("RFDETRNano", ("boxes", "logits"), _EXECUTORCH_DETECTION_MAX_ABS_DIFF), id="detection"),
    pytest.param(
        ("RFDETRSegNano", ("boxes", "logits", "masks"), _EXECUTORCH_SEGMENTATION_MAX_ABS_DIFF), id="segmentation"
    ),
    # Keypoint coordinates are decoded like boxes: observed boxes 0.0, logits 6.7e-6, keypoints 0.0 (M3 Pro).
    pytest.param(
        ("RFDETRKeypointPreview", ("boxes", "logits", "keypoints"), _EXECUTORCH_DETECTION_MAX_ABS_DIFF), id="keypoint"
    ),
]

#: Queries the parity exports keep. The shipped 300 leave neighbouring two-stage scores of an untrained model about
#: 1e-6 apart, below the ~1e-5 fp32 drift of the XNNPACK delegate, so one rank swap can flip and move the outputs.
#: With 5 the margins are far above ``_MIN_TWO_STAGE_RANK_MARGIN``, as in the CoreML and Core AI suites; the shipped
#: count still runs in ``test_default_query_count_runs_with_eager_shapes``.
_EXECUTORCH_E2E_NUM_QUERIES = 5

#: Seed the module-scoped export fixtures set themselves: they run before the autouse per-test seed reset. 0 as in the
#: CoreML suite (``_COREML_EXPORT_SEED``).
_EXECUTORCH_EXPORT_SEED = 0

#: The ``exported`` fixture value: the eager model, its example input, the ``.pte`` path and the validate function.
_Exported = tuple[Any, torch.Tensor, Path, Any]


def _export_variant(
    request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory, **model_kwargs: Any
) -> _Exported:
    """Export the RF-DETR variant of *request* to a ``.pte`` and build its eager reference and example input.

    Reseeds itself because the module-scoped fixtures that call it run before the autouse per-test seed reset.

    Args:
        request: Fixture request whose ``param`` is a ``(model class name, output names, parity bound)`` triple.
        tmp_path_factory: Factory for the output directory.
        **model_kwargs: Keyword arguments for the model constructor, such as ``pretrain_weights=None``.

    Returns:
        The eager model in export mode, an example input, the ``.pte`` path and the validate function bound to the
        variant's output names and parity bound.

    Examples:
        Skipped: needs a parametrized fixture request, a real model and the ``executorch`` package.

        >>> model, example, pte_path, validate_fn = _export_variant(  # doctest: +SKIP
        ...     request, tmp_path_factory, pretrain_weights=None
        ... )
        >>> pte_path.suffix  # doctest: +SKIP
        '.pte'
    """
    import rfdetr

    model_cls_name, output_names, bound = request.param
    model_cls = getattr(rfdetr, model_cls_name)
    seed_all(_EXECUTORCH_EXPORT_SEED)
    out_dir = tmp_path_factory.mktemp(f"executorch_{model_cls_name.lower()}")
    detector = model_cls(**model_kwargs)
    pte_path = detector.export(output_dir=str(out_dir), format="executorch", backend="xnnpack", verbose=False)

    model = detector.model.model.to("cpu").eval()
    model.export()
    # .contiguous() is a no-op for a fresh randn but states the runtime's requirement explicitly:
    # ExecuTorch ignores input strides and reads the buffer as contiguous NCHW (see issue #1233).
    example = torch.randn(1, 3, detector.model.resolution, detector.model.resolution).contiguous()
    validate_fn = functools.partial(validate_executorch_vs_pytorch, output_names=output_names, bound=bound)
    return model, example, Path(pte_path), validate_fn


@pytest.fixture(scope="module", params=_EXECUTORCH_E2E_VARIANTS)
def exported(request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory) -> _Exported:
    """Export RFDETRNano/RFDETRSegNano/RFDETRKeypointPreview to a ``.pte`` once per variant for the parity checks.

    Exports ``_EXECUTORCH_E2E_NUM_QUERIES`` queries of an untrained model, so the two-stage ranking is well separated.

    Examples:
        Skipped: a pytest fixture, and a real ``.pte`` lowering, so it cannot run standalone.

        >>> model, example, pte_path, validate_fn = exported  # doctest: +SKIP
        >>> example.shape[0], pte_path.suffix  # doctest: +SKIP
        (1, '.pte')
    """
    return _export_variant(request, tmp_path_factory, pretrain_weights=None, num_queries=_EXECUTORCH_E2E_NUM_QUERIES)


@pytest.fixture(scope="module", params=_EXECUTORCH_E2E_VARIANTS)
def exported_pretrained(request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory) -> _Exported:
    """Export the pretrained RFDETRNano/RFDETRSegNano/RFDETRKeypointPreview checkpoints to a ``.pte`` once per variant.

    Random weights give the two-stage query selection proposal scores that differ by less than float32 noise, so the
    order of the selected queries, and with it their scores, can differ between eager PyTorch and the runtime. Even
    pretrained, the shipped query counts leave neighbouring scores on the photo about 1e-5 apart, the size of the fp32
    drift, so the checkpoints are exported with ``_EXECUTORCH_E2E_NUM_QUERIES`` queries, whose margins on the photo
    are 3.5e-3 or more (macOS arm64).

    Examples:
        Skipped: a pytest fixture, and a real ``.pte`` lowering, so it cannot run standalone.

        >>> model, example, pte_path, validate_fn = exported_pretrained  # doctest: +SKIP
        >>> example.shape[0], pte_path.suffix  # doctest: +SKIP
        (1, '.pte')
    """
    return _export_variant(request, tmp_path_factory, num_queries=_EXECUTORCH_E2E_NUM_QUERIES)


@pytest.fixture(scope="module")
def executorch_backbone_export(tmp_path_factory: pytest.TempPathFactory) -> tuple[torch.nn.Module, torch.Tensor, Path]:
    """Export RFDETRNano's backbone and return its eager feature-map reference module.

    Uses the public ``backbone_only=True`` route so the ExecuTorch runtime executes the same list-valued
    ``_BackboneExport`` graph that users receive, rather than a mocked converter dispatch.

    Examples:
        Skipped: a pytest fixture, and a real ``.pte`` lowering, so it cannot run standalone.

        >>> reference_model, example, pte_path = executorch_backbone_export  # doctest: +SKIP
        >>> "-backbone" in pte_path.stem  # doctest: +SKIP
        True
    """
    import rfdetr

    out_dir = tmp_path_factory.mktemp("executorch_backbone")
    seed_all(_EXECUTORCH_EXPORT_SEED)
    detector = rfdetr.RFDETRNano(pretrain_weights=None)
    pte_path = detector.export(
        output_dir=str(out_dir), format="executorch", backend="xnnpack", backbone_only=True, verbose=False
    )
    backbone = detector.model.model.backbone[0].to("cpu").eval()
    reference_model = _BackboneExport(backbone)
    resolution = int(detector.model.resolution)
    example = _structured_parity_input(1, 3, resolution, resolution)
    return reference_model, example, Path(pte_path)


@pytest.fixture(scope="module", params=_EXECUTORCH_E2E_VARIANTS)
def executorch_default_queries_export(
    request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory
) -> _Exported:
    """Export each e2e variant with its shipped query count, which ``exported`` trades for a separated ranking.

    The shipped graphs are what users receive, and they no longer get value parity, so each one is converted and run
    here. The counts differ per variant (300 for detection, 100 for segmentation and keypoints), and the mask and
    keypoint output shapes follow them.

    Examples:
        Skipped: a pytest fixture, and a real ``.pte`` lowering, so it cannot run standalone.

        >>> model, example, pte_path, validate_fn = executorch_default_queries_export  # doctest: +SKIP
        >>> pte_path.suffix  # doctest: +SKIP
        '.pte'
    """
    return _export_variant(request, tmp_path_factory, pretrain_weights=None)


@pytest.fixture(scope="module")
def executorch_multiclass_keypoint_export(tmp_path_factory: pytest.TempPathFactory) -> tuple[Any, torch.Tensor, Path]:
    """Export a KeypointPreview with two keypoint classes and a seeded, non-zero keypoint head to a ``.pte``.

    The keypoint output heads start at zero, which makes the keypoints of an untrained model independent of the
    decoder, so the ``keypoint`` variant compares zeros with zeros. Small seeded weights, as in the CoreML suite, make a
    mis-lowered keypoint head or keypoint self-attention show up in the outputs, and two classes make that attention's
    mask block the cross-class pairs (one class blocks nothing).

    Examples:
        Skipped: a pytest fixture, and a real ``.pte`` lowering, so it cannot run standalone.

        >>> model, example, pte_path = executorch_multiclass_keypoint_export  # doctest: +SKIP
        >>> bool(model.transformer.decoder.keypoint_class_mask.any())  # doctest: +SKIP
        True
    """
    import rfdetr

    out_dir = tmp_path_factory.mktemp("executorch_multiclass_keypoint")
    seed_all(_EXECUTORCH_EXPORT_SEED)
    detector = rfdetr.RFDETRKeypointPreview(
        pretrain_weights=None,
        num_queries=_EXECUTORCH_E2E_NUM_QUERIES,
        num_classes=len(_MULTICLASS_KEYPOINT_SCHEMA),
    )
    module = detector.model.model
    module.reinitialize_keypoint_head(_MULTICLASS_KEYPOINT_SCHEMA)
    generator = torch.Generator().manual_seed(_EXECUTORCH_EXPORT_SEED)
    with torch.no_grad():
        for name, param in module.named_parameters():
            if "keypoint_embed" in name and not param.any():
                param.copy_(0.02 * torch.randn(param.shape, generator=generator))
    pte_path = detector.export(output_dir=str(out_dir), format="executorch", backend="xnnpack", verbose=False)
    model = module.to("cpu").eval()
    model.export()
    example = torch.randn(1, 3, detector.model.resolution, detector.model.resolution).contiguous()
    return model, example, Path(pte_path)


def _portable_kernel_call_names(pte_path: Path) -> list[str]:
    """Return the op name of every non-delegated (portable) kernel call in a ``.pte``, one entry per call.

    Args:
        pte_path: Path to a serialized ExecuTorch program.

    Returns:
        Qualified op names (e.g. ``"aten::linear.out"``), repeated per kernel-call instruction; delegate
        calls (XNNPACK/CoreML subgraphs) are excluded.

    Examples:
        Requires a real ``.pte`` artifact and the ``executorch`` package — not runnable standalone.
        See ``TestExecutorchEndToEnd.test_no_portable_addmm_kernel_calls`` for real usage.

        >>> callable(_portable_kernel_call_names)
        True
    """
    from executorch.exir._serialize import _deserialize_pte_binary

    plan = _deserialize_pte_binary(pte_path.read_bytes()).program.execution_plan[0]
    op_names = [f"{op.name}.{op.overload}" if op.overload else op.name for op in plan.operators]
    return [
        op_names[instruction.instr_args.op_index]
        for chain in plan.chains
        for instruction in chain.instructions
        if type(instruction.instr_args).__name__ == "KernelCall"
    ]


#: Portable op classes the masked keypoint self-attention leaves outside XNNPACK, and an upper bound on their calls
#: (12 with ExecuTorch 1.3.1). More calls or another op class is a regression the keypoint xfail must not absorb.
_KEYPOINT_ATTENTION_RESIDUE_OPS = frozenset({"aten::eq", "aten::mul"})
_KEYPOINT_ATTENTION_RESIDUE_MAX_CALLS = 12


def _fail_on_unexpected_keypoint_attention_residue(attention_calls: list[str]) -> None:
    """Fail the test outright when the keypoint attention's portable residue grows or gains an op class.

    ``pytest.fail`` raises ``Failed``, not ``AssertionError``, so it fails a test marked
    ``xfail(raises=AssertionError)`` instead of counting as its expected failure.

    Args:
        attention_calls: Portable attention kernel calls, as qualified op names from ``_portable_kernel_call_names``.

    Examples:
        >>> _fail_on_unexpected_keypoint_attention_residue(["aten::eq.Scalar_out", "aten::mul.out"])
        >>> with pytest.raises(pytest.fail.Exception):
        ...     _fail_on_unexpected_keypoint_attention_residue(["aten::bmm.out"])
    """
    unexpected = sorted({op for op in attention_calls if op.split(".")[0] not in _KEYPOINT_ATTENTION_RESIDUE_OPS})
    if unexpected or len(attention_calls) > _KEYPOINT_ATTENTION_RESIDUE_MAX_CALLS:
        pytest.fail(
            f"masked keypoint attention left {len(attention_calls)} portable call(s), expected at most "
            f"{_KEYPOINT_ATTENTION_RESIDUE_MAX_CALLS} of {sorted(_KEYPOINT_ATTENTION_RESIDUE_OPS)}; "
            f"unexpected op classes: {unexpected}"
        )


class _TinyConvNet(torch.nn.Module):
    """Conv + linear network small enough to lower through XNNPACK and run in well under a second.

    Examples:
        >>> outputs = _TinyConvNet()(torch.zeros(1, 3, 8, 8))
        >>> [tuple(t.shape) for t in outputs]
        [(1, 2)]
    """

    def __init__(self) -> None:
        super().__init__()
        self.conv = torch.nn.Conv2d(3, 4, kernel_size=3, padding=1)
        self.head = torch.nn.Linear(4, 2)

    def forward(self, pixel_values: torch.Tensor) -> tuple[torch.Tensor]:
        """Pool the conv features and project them to two logits."""
        return (self.head(self.conv(pixel_values).mean(dim=(2, 3))),)


@_requires_executorch
@pytest.mark.integration
@pytest.mark.e2e_executorch
class TestExecutorchXnnpackRuntimeSmoke:
    """A tiny XNNPACK ``.pte`` must run through ``Method.execute`` on the installed executorch runtime.

    Regression guard for executorch 1.5.x, whose runtime fails every ``Method.execute`` call with ``RuntimeError: tensor
    does not have a device`` (mobile cookbook, Section 9). The real-model ``TestExecutorchEndToEnd`` covers the same
    call, but is opt-in; this one runs wherever executorch is installed.
    """

    def test_execute_matches_eager(self, tmp_path: Path) -> None:
        """A lowered tiny conv net executes on the ExecuTorch runtime and matches eager."""
        model = _TinyConvNet().eval()
        example = torch.randn(1, 3, 8, 8)
        graph = ExportGraph(
            model=model,
            input_tensors=example,
            input_names=("input",),
            output_names=("output",),
            dynamic_axes=None,
            shape=(8, 8),
            backbone_only=False,
        )
        pte_path = ExecuTorchExporter(ExecutorchConfig(output_dir=tmp_path, backend="xnnpack"))(graph)
        with torch.no_grad():
            (eager,) = model(example)
        (runtime,) = _executorch_runtime_tensors(pte_path, example)
        torch.testing.assert_close(runtime, eager, atol=1e-5, rtol=1e-5)


@_requires_executorch
@pytest.mark.integration
@pytest.mark.e2e_executorch
class TestExecutorchEndToEnd:
    """End-to-end export of real RF-DETR detection, segmentation and keypoint models, gated on executorch."""

    def test_no_portable_addmm_kernel_calls(self, exported: _Exported) -> None:
        """No ``aten::addmm`` may survive lowering as a portable kernel call.

        ``torch.export`` decomposes ``nn.Linear`` into ``addmm``; any instance the XNNPACK partitioner
        leaves un-delegated runs on the portable ``addmm.out`` kernel, which is ~2 orders of magnitude
        slower than ``linear.out`` for RF-DETR's encoder-output projections (111 ms -> 44 ms end-to-end
        on RFDETRNano). ``AddmmToLinearTransform`` in the lowering call recombines them into
        ``aten.linear``; this guards that the transform stays wired in.
        """
        _, _, pte_path, _ = exported
        portable_ops = _portable_kernel_call_names(pte_path)
        addmm_calls = [op for op in portable_ops if "addmm" in op]
        assert not addmm_calls, (
            f"{len(addmm_calls)} portable addmm kernel call(s) in {pte_path.name}; "
            "expected AddmmToLinearTransform to recombine them into aten.linear"
        )

    def test_attention_runs_in_xnnpack(self, request: pytest.FixtureRequest, exported: _Exported) -> None:
        """The attention kernels, and the portable calls that attention used to leave, must not run outside XNNPACK.

        ``F.scaled_dot_product_attention`` lowers to a softmax with ``eq``/``any``/``where`` guards and scalar
        multiplications, and ``nn.MultiheadAttention`` to linear layers that slice their weight at run time. XNNPACK
        runs none of these. ``decompose_attention`` and ``fold_constants`` in the lowering keep both in the delegate;
        this guards that they stay wired in. The two-stage query selection also uses portable
        ``any``/``where``/``logical_not``, so the test checks the calls that only attention makes: the guard ``eq``, the
        scalar ``mul``, the sliced-weight ``linear``, the ``bmm`` and ``_softmax`` kernels, and the copies that the
        decomposition adds around its matrix multiplications (``clone``, ``_clone_dim_order``, ``permute_copy``), which
        XNNPACK runs.

        The keypoint model is expected to fail: its keypoint-instance self-attention passes ``keypoint_class_mask`` as
        its mask, and ``decompose_attention`` leaves masked calls to the default decomposition, which leaves 12 portable
        ``eq``/``mul`` calls (ExecuTorch 1.3.1). The xfail absorbs only that ``AssertionError``, and ``strict=True``
        makes the test report when it is fixed; more calls or another op class fail the test outright.
        """
        _, _, pte_path, _ = exported
        portable_ops = _portable_kernel_call_names(pte_path)
        attention_ops = {
            "aten::eq",
            "aten::mul",
            "aten::linear",
            "aten::bmm",
            "aten::_softmax",
            "aten::clone",
            "dim_order_ops::_clone_dim_order",
            "aten::permute_copy",
        }
        attention_calls = [op for op in portable_ops if op.split(".")[0] in attention_ops]
        if request.node.callspec.params["exported"][0] == "RFDETRKeypointPreview":
            request.applymarker(
                pytest.mark.xfail(
                    raises=AssertionError,
                    reason="masked keypoint self-attention is not decomposed for XNNPACK",
                    strict=True,
                )
            )
            _fail_on_unexpected_keypoint_attention_residue(attention_calls)
        assert not attention_calls, (
            f"{len(attention_calls)} portable attention kernel call(s) in {pte_path.name}: "
            f"{sorted(set(attention_calls))}"
        )

    def test_pte_file_written(self, exported: _Exported) -> None:
        """The exported artifact must be a non-empty ``.pte`` file."""
        _, _, pte_path, _ = exported
        assert pte_path.is_file()
        assert pte_path.suffix == ".pte"
        assert pte_path.stat().st_size > 0

    def test_forward_method_loads(self, exported: _Exported) -> None:
        """The exported ``.pte`` must expose a loadable ``forward`` method (runtime metadata smoke check)."""
        _, _, pte_path, _ = exported
        method = load_executorch_method(pte_path)
        assert method is not None

    def test_output_shapes_and_dtypes_match(self, exported: _Exported) -> None:
        """Each ExecuTorch runtime output must match the eager forward's shape and be float32."""
        model, example, pte_path, _ = exported
        eager = eager_reference_tensors(model, example)
        runtime = _executorch_runtime_tensors(pte_path, example)
        assert [tuple(r.shape) for r in runtime] == [tuple(e.shape) for e in eager]
        assert {r.dtype for r in runtime} == {torch.float32}

    def test_runtime_output_matches_pytorch(self, exported: _Exported) -> None:
        """ExecuTorch runtime output must match the eager PyTorch forward within XNNPACK fp32 tolerance."""
        model, example, pte_path, validate_fn = exported
        _assert_well_conditioned(model, example, hint=_EXECUTORCH_CONDITIONING_HINT)
        validate_fn(pte_path, model, example)

    def test_multiclass_keypoint_outputs_match_pytorch(
        self, executorch_multiclass_keypoint_export: tuple[Any, torch.Tensor, Path]
    ) -> None:
        """Keypoints from a non-zero keypoint head behind a cross-class attention mask must match the eager forward.

        The ``keypoint`` variant's zero-initialised keypoint head yields zeros in both runs, so this is the export whose
        keypoint values depend on the lowered decoder and mask. The first two checks keep it from going vacuous too.
        """
        model, example, pte_path = executorch_multiclass_keypoint_export
        assert bool(model.transformer.decoder.keypoint_class_mask.any())
        assert bool(eager_reference_tensors(model, example)[2].any()), "reseeded keypoint head still outputs zeros"
        _assert_well_conditioned(model, example, hint=_EXECUTORCH_CONDITIONING_HINT)
        validate_executorch_vs_pytorch(
            pte_path,
            model,
            example,
            output_names=("boxes", "logits", "keypoints"),
            bound=_EXECUTORCH_DETECTION_MAX_ABS_DIFF,
        )

    def test_default_query_count_runs_with_eager_shapes(self, executorch_default_queries_export: _Exported) -> None:
        """The shipped query count lowers and runs, with the eager shapes, float32 outputs and finite values.

        Values are not compared: at this count the two-stage selection scores of an untrained model sit about 1e-6
        apart (see ``_EXECUTORCH_E2E_NUM_QUERIES``), so a rank swap would fail a value comparison for a reason that
        has nothing to do with the lowering.
        """
        model, example, pte_path, _ = executorch_default_queries_export
        eager = eager_reference_tensors(model, example)
        runtime = _executorch_runtime_tensors(pte_path, example)
        assert [tuple(r.shape) for r in runtime] == [tuple(e.shape) for e in eager]
        assert {r.dtype for r in runtime} == {torch.float32}
        assert all(bool(torch.isfinite(r).all()) for r in runtime)

    def test_backbone_outputs_match_pytorch_structured(
        self, executorch_backbone_export: tuple[torch.nn.Module, torch.Tensor, Path]
    ) -> None:
        """ExecuTorch must run every backbone feature-map output from the public backbone-only export."""
        model, example, pte_path = executorch_backbone_export
        assert "-backbone" in pte_path.stem
        diffs = _runtime_parity(model, example, pte_path)
        assert all(diff < _EXECUTORCH_DETECTION_MAX_ABS_DIFF for diff in diffs), (
            "ExecuTorch backbone outputs diverge from PyTorch: "
            f"max abs diffs {diffs} (bound={_EXECUTORCH_DETECTION_MAX_ABS_DIFF})"
        )

    def test_preprocessed_image_detections_match_pytorch(
        self, photo_asset: Path, exported_pretrained: _Exported
    ) -> None:
        """Detections from an image fed through ``infer_transforms`` must match the eager forward.

        Regression for issue #1233. ``infer_transforms`` emitted a channels_last (non-contiguous)
        tensor, and the ExecuTorch runtime ignores strides and reads the input buffer as contiguous
        NCHW. The image reaching the model was therefore scrambled and every detection collapsed
        below threshold, while the existing ``torch.randn`` parity check stayed green because a
        freshly allocated random tensor is already contiguous.

        Scores are compared instead of raw logits. ``post_process`` ranks the flattened query x class grid, which
        absorbs a permutation of whole output rows but not a two-stage near-tie swap: each selected proposal is paired
        with a positional learned ``query_feat``/``refpoint_embed``, so a swap changes the decoder output, not only its
        order. One forced swap moved an untrained Nano's scores by 4.3e-4 to 1.14e-3 (macOS arm64), the order of this
        test's bound, so the test runs on the pretrained checkpoints. At their shipped query counts the margins on
        this photo are below ``_MIN_TWO_STAGE_RANK_MARGIN`` (1.6e-5 for Nano, 1.0e-5 for the keypoint model, Linux
        x86-64), so ``exported_pretrained`` keeps ``_EXECUTORCH_E2E_NUM_QUERIES`` queries and
        ``_assert_well_conditioned`` checks the margin on every run. The stride fault still moves those 5-query scores
        by 6.4e-3 or more (keypoint model; 0.33 and 0.47 for the others, eager simulation on macOS arm64).
        """
        from PIL import Image

        from rfdetr.export.benchmark import infer_transforms, post_process

        model, example, pte_path, _ = exported_pretrained
        resolution = int(example.shape[-1])
        image = Image.open(photo_asset).convert("RGB")
        tensor, _ = infer_transforms((resolution, resolution))(image, None)
        pixel_values = tensor[None].float()
        _assert_well_conditioned(model, pixel_values, hint=_EXECUTORCH_CONDITIONING_HINT)

        _check_executorch_available(require_runtime=True)
        from executorch.runtime import Runtime

        with torch.no_grad():
            eager_boxes, eager_logits = model(pixel_values.clone())[:2]
        method = Runtime.get().load_program(str(pte_path)).load_method("forward")
        runtime_boxes, runtime_logits = method.execute([pixel_values.clone()])[:2]

        target_sizes = torch.tensor([[image.height, image.width]])
        eager_scores = post_process({"dets": eager_boxes, "labels": eager_logits}, target_sizes)[0]["scores"]
        runtime_scores = post_process({"dets": runtime_boxes, "labels": runtime_logits}, target_sizes)[0]["scores"]

        max_diff = (eager_scores - runtime_scores).abs().max().item()
        # Scores agree to ~1e-5 (fp32 delegate noise) on pretrained checkpoints once the input is contiguous. The
        # non-contiguous input of issue #1233 gave 1.4e-2 on a random-weight model and dropped every real detection
        # below threshold on the pretrained one.
        assert max_diff < 1e-3, f"ExecuTorch detections diverge from PyTorch: max abs score diff {max_diff}"


# ---------------------------------------------------------------------------
# Export preprocessing contiguity (no executorch required)
# ---------------------------------------------------------------------------


class TestInferTransformsContiguity:
    """``infer_transforms`` must hand exported runtimes a buffer they can read (issue #1233)."""

    def test_output_is_contiguous(self) -> None:
        """The preprocessing pipeline must emit a contiguous tensor, not a channels_last view.

        Contiguity is a property of the transform chain (``ToImage`` permutes a decoded HWC buffer to CHW as a view),
        not of the pixels, so this runs on a synthetic image and stays offline — the end-to-end parity check above is
        the one that needs a real photograph.
        """
        from PIL import Image

        from rfdetr.export.benchmark import infer_transforms

        image = Image.new("RGB", (64, 64))
        tensor, _ = infer_transforms((32, 32))(image, None)
        assert tensor.is_contiguous(), f"infer_transforms returned a non-contiguous tensor: stride {tensor.stride()}"


# ---------------------------------------------------------------------------
# MSDeformAttn export-mode vs eager-mode numerical parity (no executorch required)
# ---------------------------------------------------------------------------


class TestMSDeformAttnExportParity:
    """Numerical parity between MSDeformAttn export-mode and eager-mode forwards.

    Validates that switching ``_export=True`` (rank-5 path used for TFLite / ExecuTorch) produces bit-identical outputs
    to the standard eager forward.  No executorch installation needed.
    """

    # Fixed geometry used across all parity tests.
    _n_levels = 3
    _n_points = 4
    _n_heads = 4
    _d_model = 32
    _batch = 2
    _len_q = 5
    _hw_pairs: list[tuple[int, int]] = [(4, 6), (3, 5), (2, 4)]

    def _build_inputs(
        self, ref_last_dim: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Build shared forward inputs for parity tests.

        Args:
            ref_last_dim: Last dimension of reference_points — 2 for point form, 4 for box form.

        Returns:
            Tuple of (query, reference_points, input_flatten,
                      input_spatial_shapes, input_level_start_index).
        """
        total_len = sum(height * width for height, width in self._hw_pairs)
        query = torch.randn(self._batch, self._len_q, self._d_model)
        # Values in [0.2, 0.8] to stay well inside the valid coordinate range.
        reference_points = torch.empty(self._batch, self._len_q, self._n_levels, ref_last_dim).uniform_(0.2, 0.8)
        input_flatten = torch.randn(self._batch, total_len, self._d_model)
        input_spatial_shapes = torch.tensor(self._hw_pairs, dtype=torch.long)
        input_level_start_index = torch.tensor([0, 24, 39], dtype=torch.long)
        return query, reference_points, input_flatten, input_spatial_shapes, input_level_start_index

    def _make_eager_module(self) -> "MSDeformAttn":  # noqa: F821
        """Instantiate MSDeformAttn in default (eager) mode with shared weights."""
        from rfdetr.models.ops.modules.ms_deform_attn import MSDeformAttn

        return MSDeformAttn(
            d_model=self._d_model,
            n_levels=self._n_levels,
            n_heads=self._n_heads,
            n_points=self._n_points,
        )

    @pytest.mark.parametrize("ref_last_dim", [2, 4])
    def test_export_mode_and_eager_mode_output_parity(self, ref_last_dim: int) -> None:
        """Export-mode forward (rank-5 path) must match eager forward for point (2) and box (4) reference_points.

        Both modes share identical weights; the only difference is the ``_export`` flag which selects the rank-5
        sampling offset layout. The export path requires ``input_spatial_shapes_hw`` to build the offset normalizer from
        concrete Python ints. The box form passes (cx, cy, w, h) normalised coordinates, which the rank-5 path handles
        in a separate branch of ``MSDeformAttn.forward``.
        """
        query, reference_points, input_flatten, input_spatial_shapes, input_level_start_index = self._build_inputs(
            ref_last_dim=ref_last_dim
        )
        eager_module = self._make_eager_module()
        export_module = self._make_eager_module()
        # Copy weights so the only difference is the export flag.
        export_module.load_state_dict(eager_module.state_dict())
        export_module.export()

        with torch.no_grad():
            eager_out = eager_module(
                query, reference_points, input_flatten, input_spatial_shapes, input_level_start_index
            )
            export_out = export_module(
                query,
                reference_points,
                input_flatten,
                input_spatial_shapes,
                input_level_start_index,
                input_spatial_shapes_hw=self._hw_pairs,
            )

        torch.testing.assert_close(eager_out, export_out, atol=1e-5, rtol=0)


# ---------------------------------------------------------------------------
# TFLite rank-5 regression guard (no executorch required)
# ---------------------------------------------------------------------------


class TestTFLiteRank5Regression:
    """Regression guard: ``MSDeformAttn.export()`` sets ``_export=True`` (TFLite fix dependency).

    The TFLite export fix relies on ``_export=True`` activating the rank-5 sampling-offset layout that avoids CoreML
    MIL's rank-6 tensor rejection.  This focused test links the executorch test file to that fix so regressions are
    caught here as well as in ``tests/models/transformer/test_ms_deform_attn.py``.
    """

    def test_tflite_export_uses_rank5_path(self) -> None:
        """Calling ``module.export()`` must set ``_export=True`` on MSDeformAttn."""
        from rfdetr.models.ops.modules.ms_deform_attn import MSDeformAttn

        module = MSDeformAttn(d_model=32, n_levels=2, n_heads=2, n_points=4)
        assert not module._export
        module.export()
        assert module._export


# ---------------------------------------------------------------------------
# TensorRT backend: refusal at the public entry point and lowering failures (Torch-TensorRT mocked)
# ---------------------------------------------------------------------------


class TestExecuTorchTensorRTPublicRefusal:
    """``RFDETR.export(format="executorch", backend="tensorrt")`` refuses an unfit host before any forward pass."""

    @pytest.mark.parametrize(
        ("torch_tensorrt_installed", "cuda_available", "error", "message"),
        [
            pytest.param(
                False, True, ImportError, r"Torch-TensorRT .*rfdetr\[executorch-tensorrt\]", id="no-torch-tensorrt"
            ),
            pytest.param(True, False, RuntimeError, "requires an available CUDA device", id="no-cuda"),
        ],
    )
    def test_refuses_before_the_forward_pass(
        self,
        tmp_path: Path,
        mocker: MockerFixture,
        torch_tensorrt_installed: bool,
        cuda_available: bool,
        error: type[Exception],
        message: str,
    ) -> None:
        """Without Torch-TensorRT or a CUDA device the export fails early and never builds the export graph."""
        model = _prediction_model_for_task("detect")
        # The CPU job has no executorch; its own check runs before the one under test, so keep it out of the way.
        mocker.patch(f"{_EXPORTER_MODULE}.ExecuTorchExporter.check_dependencies")
        mocker.patch(f"{_EXPORTER_MODULE}.is_installed", return_value=torch_tensorrt_installed)
        # It reads the installed executorch version, and an old one would be refused before the CUDA check.
        mocker.patch(f"{_EXPORTER_MODULE}._check_tensorrt_executorch_integration")
        mocker.patch("torch.cuda.is_available", return_value=cuda_available)
        prepare = mocker.patch("rfdetr.export.prepare.prepare_export_graph")

        with pytest.warns(UserWarning, match="experimental"), pytest.raises(error, match=message):
            model.export(output_dir=str(tmp_path), format="executorch", backend="tensorrt", verbose=False)

        prepare.assert_not_called()

    def test_refuses_pre_ampere_gpu_before_the_forward_pass(self, tmp_path: Path, mocker: MockerFixture) -> None:
        """A Turing GPU (7.5) is refused before the export graph is built, and the message names the Ampere floor.

        TensorRT would reject the attention layer only while building the engine, after the forward pass, the capture
        and the compilation.
        """
        model = _prediction_model_for_task("detect")
        # The CPU job has no executorch or Torch-TensorRT; only the GPU check is under test.
        mocker.patch(f"{_EXPORTER_MODULE}.ExecuTorchExporter.check_dependencies")
        mocker.patch(f"{_EXPORTER_MODULE}.is_installed", return_value=True)
        mocker.patch(f"{_EXPORTER_MODULE}._check_tensorrt_executorch_integration")
        mocker.patch("torch.cuda.is_available", return_value=True)
        mocker.patch("torch.cuda.current_device", return_value=0)
        mocker.patch("torch.cuda.get_device_capability", return_value=(7, 5))
        prepare = mocker.patch("rfdetr.export.prepare.prepare_export_graph")

        with pytest.warns(UserWarning, match="experimental"), pytest.raises(RuntimeError, match="Ampere or newer GPU"):
            model.export(output_dir=str(tmp_path), format="executorch", backend="tensorrt", verbose=False)

        prepare.assert_not_called()


class TestLowerTensorRTFailures:
    """Failures of the Torch-TensorRT steps reach the user as documented errors (Torch-TensorRT mocked)."""

    @pytest.mark.parametrize("missing_module", ["torch_tensorrt.executorch", "executorch"])
    def test_missing_dependency_of_the_exporter_names_the_extra(
        self, monkeypatch: pytest.MonkeyPatch, missing_module: str
    ) -> None:
        """A missing ExecuTorch exporter module of Torch-TensorRT, or ExecuTorch itself, names the extra to install."""
        real_import = builtins.__import__

        def import_without_module(name: str, *args: Any, **kwargs: Any) -> Any:
            if name == "torch_tensorrt.executorch":
                raise ModuleNotFoundError(f"No module named {missing_module!r}", name=missing_module)
            return real_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", import_without_module)

        with pytest.raises(ImportError, match=r"Torch-TensorRT .*rfdetr\[executorch-tensorrt\]"):
            _lower_tensorrt(mock.MagicMock(), torch.zeros(1, 3, 8, 8))

    def test_compile_failure_is_wrapped_in_a_runtime_error(self, tmp_path: Path, mocker: MockerFixture) -> None:
        """A ``torch_tensorrt.dynamo.compile`` failure surfaces as ``RuntimeError("ExecuTorch export failed: ...")``."""
        executorch_api = mock.MagicMock()
        torch_tensorrt = mock.MagicMock(executorch=executorch_api)
        # ValueError and ImportError pass through ``_lower`` unchanged, so the simulated failure must be neither.
        torch_tensorrt.dynamo.compile.side_effect = RuntimeError("engine build failed")
        mocker.patch.dict(sys.modules, {"torch_tensorrt": torch_tensorrt, "torch_tensorrt.executorch": executorch_api})
        mocker.patch("torch.export.export")
        graph = dataclasses.replace(_export_graph(), input_tensors=mock.MagicMock())
        exporter = ExecuTorchExporter(ExecutorchConfig(output_dir=tmp_path, backend="tensorrt"))

        with pytest.raises(RuntimeError, match="ExecuTorch export failed: engine build failed"):
            exporter._convert(graph)
        executorch_api.export.assert_not_called()
