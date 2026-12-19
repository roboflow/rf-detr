# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Tests for ``_safe_torch_load`` across the PyTorch versions the core requirement admits."""

from __future__ import annotations

import argparse
from pathlib import Path

import pytest
import torch

from rfdetr.utilities.io import _safe_torch_load

_requires_scoped_safe_globals = pytest.mark.skipif(
    not hasattr(torch.serialization, "safe_globals"),
    reason="torch.serialization.safe_globals was added in PyTorch 2.5",
)


def _save_plain_checkpoint(tmp_path: Path) -> Path:
    """Write a checkpoint holding only tensors, which ``weights_only=True`` accepts on every PyTorch version."""
    path = tmp_path / "plain.pth"
    torch.save({"model": {"weight": torch.tensor([1.0])}}, path)
    return path


def _save_namespace_checkpoint(tmp_path: Path) -> Path:
    """Write a checkpoint with an ``args`` namespace, as the pretrained weights carry."""
    path = tmp_path / "namespace.pth"
    torch.save({"model": {"weight": torch.tensor([1.0])}, "args": argparse.Namespace(num_classes=3)}, path)
    return path


@pytest.fixture
def without_scoped_safe_globals(monkeypatch: pytest.MonkeyPatch) -> None:
    """Simulate PyTorch 2.2 to 2.4, which lack the ``torch.serialization.safe_globals`` context manager."""
    monkeypatch.delattr(torch.serialization, "safe_globals", raising=False)


class TestSafeTorchLoadBeforeScopedSafeGlobals:
    """On PyTorch older than 2.5, ``_safe_torch_load`` must not reach for the missing context manager."""

    def test_plain_checkpoint_loads(self, tmp_path: Path, without_scoped_safe_globals: None) -> None:
        """A tensor-only checkpoint loads through the strict first attempt."""
        checkpoint = _safe_torch_load(_save_plain_checkpoint(tmp_path))

        assert torch.equal(checkpoint["model"]["weight"], torch.tensor([1.0]))

    def test_namespace_checkpoint_raises_runtime_error_with_upgrade_hint(
        self, tmp_path: Path, without_scoped_safe_globals: None
    ) -> None:
        """An untrusted namespace checkpoint is refused with guidance, not an ``AttributeError`` from PyTorch."""
        with pytest.raises(RuntimeError, match=r"PyTorch 2\.5 or newer loads those safely"):
            _safe_torch_load(_save_namespace_checkpoint(tmp_path))

    def test_namespace_checkpoint_loads_with_trust(self, tmp_path: Path, without_scoped_safe_globals: None) -> None:
        """``trust=True`` still reaches the full-pickle fallback, with its warning."""
        with pytest.warns(UserWarning, match="weights_only=False"):
            checkpoint = _safe_torch_load(_save_namespace_checkpoint(tmp_path), trust=True)

        assert checkpoint["args"].num_classes == 3


class TestSafeTorchLoadWithScopedSafeGlobals:
    """On PyTorch 2.5 and newer, namespace checkpoints load safely without ``trust``."""

    @_requires_scoped_safe_globals
    def test_namespace_checkpoint_loads_without_trust(self, tmp_path: Path) -> None:
        """The scoped allow-list admits ``argparse.Namespace`` without falling back to pickle."""
        checkpoint = _safe_torch_load(_save_namespace_checkpoint(tmp_path))

        assert checkpoint["args"].num_classes == 3

    @_requires_scoped_safe_globals
    def test_refusal_omits_upgrade_hint(self, tmp_path: Path) -> None:
        """The upgrade hint is only for PyTorch versions that cannot allow namespaces at all."""
        path = tmp_path / "custom.pth"
        torch.save({"obj": _Unlisted()}, path)

        with pytest.raises(RuntimeError) as excinfo:
            _safe_torch_load(path)

        assert "PyTorch 2.5" not in str(excinfo.value)


class _Unlisted:
    """A module-level class that no allow-list admits, so ``weights_only=True`` refuses it."""
