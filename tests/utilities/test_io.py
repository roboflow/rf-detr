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


def _save_plain_checkpoint(tmp_path: Path) -> Path:
    """Write a checkpoint holding only tensors.

    Examples:
        >>> from tempfile import TemporaryDirectory
        >>> with TemporaryDirectory() as directory:
        ...     checkpoint = _safe_torch_load(_save_plain_checkpoint(Path(directory)))
        >>> checkpoint["model"]["weight"].tolist()
        [1.0]
    """
    path = tmp_path / "plain.pth"
    torch.save({"model": {"weight": torch.tensor([1.0])}}, path)
    return path


def _save_namespace_checkpoint(tmp_path: Path) -> Path:
    """Write a checkpoint with namespace metadata like some pretrained weights.

    Examples:
        >>> from tempfile import TemporaryDirectory
        >>> with TemporaryDirectory() as directory:
        ...     path = _save_namespace_checkpoint(Path(directory))
        ...     metadata = torch.load(path, weights_only=False)["args"]
        >>> metadata.num_classes
        3
    """
    path = tmp_path / "namespace.pth"
    torch.save({"model": {"weight": torch.tensor([1.0])}, "args": argparse.Namespace(num_classes=3)}, path)
    return path


@pytest.fixture
def without_scoped_safe_globals(monkeypatch: pytest.MonkeyPatch) -> None:
    """Simulate a PyTorch installation without its scoped allow-list.

    Examples:
        Pytest supplies the monkeypatch fixture, so this cannot be called directly.

        >>> without_scoped_safe_globals(None)  # doctest: +SKIP
    """
    monkeypatch.delattr(torch.serialization, "safe_globals", raising=False)


class TestSafeTorchLoadBeforeScopedSafeGlobals:
    """``_safe_torch_load`` refuses unsupported metadata when the scoped allow-list is unavailable."""

    def test_plain_checkpoint_loads(self, tmp_path: Path, without_scoped_safe_globals: None) -> None:
        """A tensor-only checkpoint loads through the strict first attempt."""
        checkpoint = _safe_torch_load(_save_plain_checkpoint(tmp_path))

        assert torch.equal(checkpoint["model"]["weight"], torch.tensor([1.0]))

    def test_namespace_checkpoint_raises_runtime_error_with_upgrade_hint(
        self, tmp_path: Path, without_scoped_safe_globals: None
    ) -> None:
        """An untrusted namespace checkpoint is refused with guidance, not an ``AttributeError`` from PyTorch."""
        with pytest.raises(RuntimeError, match=r"Upgrade to PyTorch 2\.6\.0 or newer"):
            _safe_torch_load(_save_namespace_checkpoint(tmp_path))

    def test_refusal_names_model_constructor(self, tmp_path: Path, without_scoped_safe_globals: None) -> None:
        """A constructor user sees the existing explicit trust option in the refusal."""
        with pytest.raises(RuntimeError, match=r"RFDETRNano\(trust_checkpoint=True\)"):
            _safe_torch_load(_save_namespace_checkpoint(tmp_path))

    def test_namespace_checkpoint_loads_with_trust(self, tmp_path: Path, without_scoped_safe_globals: None) -> None:
        """``trust=True`` still reaches the full-pickle fallback, with its warning."""
        with pytest.warns(UserWarning, match="weights_only=False"):
            checkpoint = _safe_torch_load(_save_namespace_checkpoint(tmp_path), trust=True)

        assert checkpoint["args"].num_classes == 3
