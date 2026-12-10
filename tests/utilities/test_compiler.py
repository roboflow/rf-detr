# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------

"""Tests for rfdetr.utilities.compiler — version-compatible compile, trace and CUDA autocast predicates.

Tests for rfdetr.utilities.decorators — the deprecation re-export surface and module-move warning helper.

Guards for the ``_IS_<PACKAGE>_INSTALLED`` probe flags that gate optional-dependency tests.
"""

from __future__ import annotations

import ast
import inspect
import re
import sys
from pathlib import Path
from types import ModuleType
from unittest.mock import MagicMock

import deprecate as _deprecate_module
import pytest
import torch

from rfdetr.export import imports as export_imports
from rfdetr.utilities import decorators
from rfdetr.utilities import imports as utilities_imports
from rfdetr.utilities.box_ops import batch_dice_loss
from rfdetr.utilities.compiler import cuda_autocast_dtype, is_compiling, is_tracing, script_or_eager
from rfdetr.utilities.decorators import _warn_deprecated_module


def _is_autocast_enabled_without_device(*args: object) -> bool:
    """Stand in for PyTorch 2.2's ``torch.is_autocast_enabled``, which takes no device argument.

    Examples:
        >>> _is_autocast_enabled_without_device()
        True
        >>> _is_autocast_enabled_without_device("cuda")
        Traceback (most recent call last):
        ...
        TypeError: is_autocast_enabled() takes 0 positional arguments but 1 was given
    """
    if args:
        raise TypeError(f"is_autocast_enabled() takes 0 positional arguments but {len(args)} was given")
    return True


class TestIsCompiling:
    """is_compiling reflects torch's current compile-state predicate on every call."""

    def test_returns_false_outside_compiled_graph(self) -> None:
        """Returns False on plain eager execution with no monkeypatching involved."""
        assert is_compiling() is False

    def test_uses_public_predicate_when_available(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Reflects torch.compiler.is_compiling when that public predicate is present.

        PyTorch >=2.3 exposes the public predicate directly on torch.compiler; when it is present, is_compiling must
        defer to it rather than touching the legacy Dynamo API.
        """
        monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True, raising=False)

        assert is_compiling() is True

    def test_falls_back_to_dynamo_predicate_when_public_absent(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Reflects torch._dynamo.is_compiling when the public predicate is absent.

        Simulates PyTorch 2.2, which lacks torch.compiler.is_compiling: the legacy Dynamo predicate must be consulted
        instead so the module keeps working on that minimum supported version.
        """
        monkeypatch.delattr(torch.compiler, "is_compiling", raising=False)
        monkeypatch.setattr(torch._dynamo, "is_compiling", lambda: True)

        assert is_compiling() is True


def test_is_tracing_returns_true_inside_a_jit_trace() -> None:
    """Returns True for code that runs while ``torch.jit.trace`` records it.

    The decoder rewrites step aside under tracing because the ONNX/TorchScript exporters expect the plain ops; a
    predicate that stayed False inside a trace would bake a custom autograd function into the exported graph.
    """
    seen: list[bool] = []

    def record(x: torch.Tensor) -> torch.Tensor:
        seen.append(is_tracing())
        return x * 2

    torch.jit.trace(record, torch.ones(2), check_trace=False)

    assert seen == [True]


class TestCudaAutocastDtype:
    """cuda_autocast_dtype reports CUDA autocast's compute dtype, or None when it is off."""

    def test_returns_the_compute_dtype_when_enabled(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Returns the dtype from ``torch.get_autocast_dtype("cuda")`` while CUDA autocast is on.

        This is the path every current torch takes; the CUDA graph runner keys captures on it and the decoder emits its
        folded casts in it.
        """
        monkeypatch.setattr(torch, "is_autocast_enabled", lambda *args: True)
        monkeypatch.setattr(torch, "get_autocast_dtype", lambda device: torch.bfloat16, raising=False)

        assert cuda_autocast_dtype() == torch.bfloat16

    def test_falls_back_to_the_torch_2_2_api(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Uses the device-less ``is_autocast_enabled`` and ``get_autocast_gpu_dtype`` when torch lacks the new API.

        Simulates PyTorch 2.2, the minimum supported version: ``is_autocast_enabled`` rejects a device argument and
        ``get_autocast_dtype`` does not exist yet.
        """
        monkeypatch.setattr(torch, "is_autocast_enabled", _is_autocast_enabled_without_device)
        monkeypatch.delattr(torch, "get_autocast_dtype", raising=False)
        monkeypatch.setattr(torch, "get_autocast_gpu_dtype", lambda: torch.float16, raising=False)

        assert cuda_autocast_dtype() == torch.float16


def _sum_variadic(*tensors: torch.Tensor) -> torch.Tensor:
    """Sum tensors through a variadic signature, which the TorchScript frontend rejects.

    Examples:
        >>> _sum_variadic(torch.tensor(1.0), torch.tensor(2.0))
        tensor(3.)
    """
    return torch.stack(tensors).sum(0)


#: Skip a test node that compiles with TorchScript, which predict() stops using on Python 3.14.
_requires_torchscript = pytest.mark.skipif(
    sys.version_info >= (3, 14), reason="TorchScript is not used on Python 3.14+"
)


class TestScriptOrEager:
    """script_or_eager compiles where TorchScript works and returns the eager function where it cannot."""

    @_requires_torchscript
    def test_returns_script_function_when_scripting_succeeds(self) -> None:
        """A scriptable function comes back as a TorchScript function before Python 3.14.

        This is the historical contract of the ``*_jit`` loss aliases on every interpreter where TorchScript works.
        """
        assert isinstance(script_or_eager(batch_dice_loss), torch.jit.ScriptFunction)

    @pytest.mark.parametrize(
        "error",
        [
            pytest.param(RuntimeError("not supported in Torchscript"), id="runtime-error"),
            pytest.param(OSError("Can't get source for <function _wrapped>"), id="source-less-wrapper"),
            pytest.param(
                TypeError("module, class, method, function, traceback, frame, or code object was expected"),
                id="functools-wraps-wrapper",
            ),
            pytest.param(SyntaxError("unexpected EOF while parsing"), id="lambda-wrapper"),
        ],
    )
    def test_returns_eager_function_when_scripting_raises(
        self, monkeypatch: pytest.MonkeyPatch, error: Exception
    ) -> None:
        """Any exception raised while scripting falls back to the eager function instead of propagating.

        Hosts that wrap ``warnings.warn`` (Databricks notebooks) make TorchScript fail while compiling torch's own loss
        helpers, previously failing ``import rfdetr``. The failure class depends on the wrapper: ``RuntimeError`` when
        torch saw the wrapper, ``OSError`` when it has no retrievable source, ``TypeError`` for a ``functools.wraps``
        wrapper and ``SyntaxError`` for a lambda whose source line does not parse alone.
        """
        monkeypatch.setattr(sys, "version_info", (3, 13, 0))
        monkeypatch.setattr(torch.jit, "script", MagicMock(side_effect=error))

        assert script_or_eager(batch_dice_loss) is batch_dice_loss

    @_requires_torchscript
    def test_returns_eager_function_when_frontend_rejects_source(self) -> None:
        """A TorchScript frontend error falls back to the eager function instead of propagating.

        A ``warnings.warn`` wrapper installed after torch was imported is compiled as Python source when its source is
        retrievable, and its variadic signature makes the TorchScript frontend raise; a variadic function reproduces
        that without patching torch.
        """
        assert script_or_eager(_sum_variadic) is _sum_variadic

    def test_skips_scripting_on_python_314(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Python 3.14+ returns the eager function without calling TorchScript at all.

        TorchScript is unsupported there, and compiling it during import emits a deprecation warning.
        """
        monkeypatch.setattr(sys, "version_info", (3, 14, 0))
        script = MagicMock()
        monkeypatch.setattr(torch.jit, "script", script)

        assert script_or_eager(batch_dice_loss) is batch_dice_loss
        script.assert_not_called()


class TestPublicSurface:
    """The module re-exports pyDeprecate's deprecation primitives unchanged."""

    def test_all_lists_the_reexported_names(self) -> None:
        """__all__ names exactly the three symbols re-exported from `deprecate`."""
        assert decorators.__all__ == ["TargetMode", "deprecated", "void"]

    @pytest.mark.parametrize("name", ["TargetMode", "deprecated", "void"])
    def test_reexport_is_the_deprecate_original(self, name: str) -> None:
        """Each re-exported name is the identical object from the `deprecate` package, not a wrapper."""
        assert getattr(decorators, name) is getattr(_deprecate_module, name)


class TestWarnDeprecatedModule:
    """_warn_deprecated_module emits the DeprecationWarning shown to callers of a moved module."""

    def test_emits_deprecation_warning_with_old_new_and_versions(self) -> None:
        """The warning message names the old and new module paths and both version numbers.

        A caller importing a module that has been relocated (e.g. `rfdetr.util.logger` moved to
        `rfdetr.utilities.logger`) needs the message to point at the replacement and state when the old path stops
        working, so it must be a DeprecationWarning carrying all four inputs verbatim.
        """
        with pytest.warns(DeprecationWarning) as record:
            _warn_deprecated_module("rfdetr.util.logger", "rfdetr.utilities.logger", "1.2.0", "2.0.0")

        assert len(record) == 1
        message = str(record[0].message)
        assert "rfdetr.util.logger is deprecated since v1.2.0" in message
        assert "removed in v2.0.0" in message
        assert "use rfdetr.utilities.logger instead" in message


_PYPROJECT_TEXT = Path(__file__).resolve().parents[2].joinpath("pyproject.toml").read_text(encoding="utf-8")


#: Probed packages that no pyproject extra declares: users or CI install them by hand, or they arrive through another
#: dependency. ``huggingface_hub`` and ``safetensors`` come with ``peft`` in the ``train`` and ``lora`` extras and
#: gate the DINOv2 hub weight tests; ``triton`` comes with ``torch`` on Linux and gates the Triton kernel tests.
_UNDECLARED_PACKAGES = frozenset({"pytorch_optimizer", "huggingface_hub", "safetensors", "triton"})


#: Probed import names whose distribution is spelled differently, so pyproject.toml declares the distribution.
_DISTRIBUTION_NAMES = {"cv2": "opencv-python"}


def _probed_packages(module: ModuleType) -> dict[str, str]:
    """Map each flag a module assigns from ``is_installed("<package>")`` to its literal package name.

    The names come from the module source rather than from the imported flag values, so a typo in a package string
    shows up here even on a host where the real package is absent.

    Args:
        module: Import module whose top-level assignments are read.

    Returns:
        Flag name to the import name passed to ``is_installed``.

    Examples:
        >>> from rfdetr.utilities import imports
        >>> _probed_packages(imports)["_IS_PEFT_INSTALLED"]
        'peft'
    """
    probes: dict[str, str] = {}
    for node in ast.parse(inspect.getsource(module)).body:
        is_probe = (
            isinstance(node, ast.Assign)
            and isinstance(node.value, ast.Call)
            and getattr(node.value.func, "id", None) == "is_installed"
        )
        if is_probe:
            probes[node.targets[0].id] = ast.literal_eval(node.value.args[0])
    return probes


def _is_declared_in_pyproject(package: str) -> bool:
    """Report whether ``pyproject.toml`` names a package as a quoted requirement, ignoring ``-``/``_``/``.`` spelling.

    Args:
        package: Import name of the package, e.g. ``"torch_xla"``.

    Returns:
        ``True`` when a quoted requirement starts with the package name.

    Examples:
        >>> _is_declared_in_pyproject("pytorch_lightning")
        True
        >>> _is_declared_in_pyproject("no_such_package_anywhere")
        False
    """
    spelling = re.escape(package).replace("_", "[-_.]")
    return re.search(rf"""(?i)["']{spelling}\b""", _PYPROJECT_TEXT) is not None


_PROBES = [
    (flag, package)
    for module in (export_imports, utilities_imports)
    for flag, package in _probed_packages(module).items()
]


class TestInstallFlags:
    """Install-probe flags are plain probes with a package name that matches the project's declared dependencies."""

    @pytest.mark.parametrize(
        "module", [pytest.param(export_imports, id="export"), pytest.param(utilities_imports, id="utilities")]
    )
    def test_every_install_flag_is_a_literal_is_installed_probe(self, module: ModuleType) -> None:
        """Each ``_IS_*_INSTALLED`` name in a module comes from ``is_installed("<literal>")``.

        A flag built another way (a different helper, a computed name) would escape the package-name check below, so the
        set of flags and the set of literal probes must be the same.
        """
        flags = {name for name in vars(module) if name.startswith("_IS_") and name.endswith("_INSTALLED")}

        assert flags == set(_probed_packages(module))

    @pytest.mark.parametrize(
        ("flag", "package"),
        [pytest.param(flag, package, id=flag) for flag, package in _PROBES if package not in _UNDECLARED_PACKAGES],
    )
    def test_probed_package_is_declared_in_pyproject(self, flag: str, package: str) -> None:
        """The package a flag probes is a dependency that ``pyproject.toml`` declares in some extra or group.

        A mistyped import name makes the flag permanently false, so every test it gates is skipped on every host and the
        typo never fails anything. Reading the name from pyproject.toml checks it independently of the flag.
        """
        distribution = _DISTRIBUTION_NAMES.get(package, package)

        assert _is_declared_in_pyproject(distribution), (
            f"{flag} probes {package!r}, which pyproject.toml does not declare"
        )
