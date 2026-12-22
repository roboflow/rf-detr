# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Tests for promoting a best checkpoint written on another positional-embedding grid, as after a resume."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
import torch.nn.functional as F  # noqa: N812

from rfdetr.config import RFDETRNanoConfig
from rfdetr.training.callbacks.best_model import BestModelCallback
from tests.training.callbacks.helpers import _make_best_model_pl_module, _make_best_model_trainer

_PE_KEY = "backbone.0.encoder.encoder.embeddings.position_embeddings"


def _write_earlier_best(path: Path, grid: tuple[int, int]) -> torch.Tensor:
    """Write a best checkpoint whose embeddings lie on *grid* and record it, and return the embeddings.

    Examples:
        >>> import tempfile
        >>> with tempfile.TemporaryDirectory() as folder:
        ...     tuple(_write_earlier_best(Path(folder) / "best.pth", (4, 6)).shape)
        (1, 25, 8)
    """
    embeddings = torch.randn(1, grid[0] * grid[1] + 1, 8, generator=torch.Generator().manual_seed(0))
    torch.save(
        {
            "model": {_PE_KEY: embeddings, "w": torch.ones(1)},
            "args": {"class_names": ["a"]},
            "model_config": {"positional_encoding_size": grid},
        },
        path,
    )
    return embeddings


def _promote(tmp_path: Path, saved_grid: tuple[int, int], resolution: tuple[int, int]) -> dict[str, torch.Tensor]:
    """Promote an earlier run's best checkpoint into a module at *resolution* and return the weights it loads.

    Examples:
        >>> import tempfile
        >>> with tempfile.TemporaryDirectory() as folder:  # doctest: +ELLIPSIS
        ...     tuple(_promote(Path(folder), (4, 6), (64, 96))[_PE_KEY].shape)
        [...
        (1, 25, 8)
    """
    best_path = tmp_path / "checkpoint_best_regular.pth"
    _write_earlier_best(best_path, saved_grid)
    # The score and path a resumed callback restores; this run never beat them, so the earlier file is promoted.
    callback = BestModelCallback(output_dir=str(tmp_path), run_test=False)
    callback.best_model_path = str(best_path)
    callback.best_model_score = torch.tensor(0.5)
    module = _make_best_model_pl_module()
    module.model_config = RFDETRNanoConfig(resolution=resolution, pretrain_weights=None)

    callback.on_fit_end(_make_best_model_trainer({}), module)

    return module.model.load_state_dict.call_args.args[0]


def _resized(embeddings: torch.Tensor, source: tuple[int, int], target: tuple[int, int]) -> torch.Tensor:
    """Return *embeddings* with the patch tokens bicubic-resized from *source* to *target*, class token first.

    Examples:
        >>> tuple(_resized(torch.zeros(1, 4 * 6 + 1, 8), (4, 6), (6, 4)).shape)
        (1, 25, 8)
    """
    patches = embeddings[:, 1:].reshape(1, *source, -1).permute(0, 3, 1, 2)
    resized = F.interpolate(patches, size=target, mode="bicubic", align_corners=False, antialias=True)
    return torch.cat([embeddings[:, :1], resized.permute(0, 2, 3, 1).reshape(1, target[0] * target[1], -1)], dim=1)


class TestPromotionAfterResolutionChange:
    """The weights promoted at fit end are resized to the grid of the module they load into."""

    def test_malformed_embeddings_stop_all_ranks_before_payload(self, tmp_path: Path) -> None:
        """A missing token dimension stops every rank before the payload size broadcast."""
        best_path = tmp_path / "checkpoint_best_regular.pth"
        torch.save({"model": {_PE_KEY: torch.zeros(561)}, "args": {}}, best_path)
        callback = BestModelCallback(output_dir=str(tmp_path), run_test=False)
        callback.best_model_path = str(best_path)
        module = _make_best_model_pl_module()
        module.model_config = RFDETRNanoConfig(pretrain_weights=None)
        main = _make_best_model_trainer({})
        peer = _make_best_model_trainer({}, is_global_zero=False)
        main.world_size = peer.world_size = 2

        with pytest.raises(IndexError):
            callback.on_fit_end(main, module)

        main.strategy.broadcast.assert_called_once()
        peer.strategy.broadcast.side_effect = [main.strategy.broadcast.call_args.args[0]]
        with pytest.raises(RuntimeError, match="rank zero"):
            callback.on_fit_end(peer, module)
        peer.strategy.broadcast.assert_called_once()
        module.model.load_state_dict.assert_not_called()

    def test_transposed_grid_is_resized_not_copied(self, tmp_path: Path) -> None:
        """A 4x6 best file loads into a 6x4 module through interpolation, although the token counts match."""
        source = _write_earlier_best(tmp_path / "source.pth", (4, 6))

        loaded = _promote(tmp_path, (4, 6), (96, 64))

        torch.testing.assert_close(loaded[_PE_KEY], _resized(source, (4, 6), (6, 4)))
        assert not torch.equal(loaded[_PE_KEY], source)

    def test_other_token_count_takes_module_shape(self, tmp_path: Path) -> None:
        """A 4x4 best file is resized to the 6x4 grid instead of reaching ``load_state_dict`` at the wrong size."""
        source = _write_earlier_best(tmp_path / "source.pth", (4, 4))

        loaded = _promote(tmp_path, (4, 4), (96, 64))

        torch.testing.assert_close(loaded[_PE_KEY], _resized(source, (4, 4), (6, 4)))

    @pytest.mark.parametrize("grid", [(4, 6), (4, 4)])
    def test_same_grid_loads_unchanged(self, tmp_path: Path, grid: tuple[int, int]) -> None:
        """A best file on the module's own grid loads its embeddings as they are."""
        source = _write_earlier_best(tmp_path / "source.pth", grid)

        loaded = _promote(tmp_path, grid, (grid[0] * 16, grid[1] * 16))

        assert torch.equal(loaded[_PE_KEY], source)
        assert torch.equal(loaded["w"], torch.ones(1))
