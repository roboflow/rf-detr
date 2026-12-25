# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------

"""A float16 Core ML export of a windowed PE-Core-T encoder traces interleaved RoPE.

``rfdetr_plus`` 1.3.1 re-orders the RoPE channels of its export graph. With windowed attention (Femto, Pico) the float16
package then fails to load under the default compute units, so the exporter keeps the previous order for that case. The
modules here stand in for the ``rfdetr_plus`` encoder and carry the same three attributes.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from pytest_mock import MockerFixture
from torch import nn

from rfdetr.export._coreml.exporter import CoreMLConfig, CoreMLExporter
from rfdetr.export._coreml.rope import interleaved_rope


class _Block(nn.Module):
    """Attention block holding the q/k channel order of the half RoPE layout."""

    def __init__(self) -> None:
        super().__init__()
        self.half_rope_rows = torch.arange(4)


class _Encoder(nn.Module):
    """Encoder with the half RoPE layout switched on, as ``rfdetr_plus`` leaves it after ``export()``."""

    def __init__(self, num_windows: int) -> None:
        super().__init__()
        self.num_windows = num_windows
        self._half_rope = True
        self.blocks = nn.ModuleList([_Block(), _Block()])


def _layout(encoder: _Encoder) -> tuple[bool, list[bool]]:
    """Return the encoder flag and, per block, whether it still re-orders its channels.

    Examples:
        >>> _layout(_Encoder(num_windows=2))
        (True, [True, True])
    """
    return encoder._half_rope, [block.half_rope_rows is not None for block in encoder.blocks]


class TestInterleavedRope:
    """``interleaved_rope`` switches the table and every block together, and only where Core ML needs it."""

    @pytest.mark.parametrize(
        ("num_windows", "expected"),
        [
            pytest.param(2, (False, [False, False]), id="windowed"),
            pytest.param(1, (True, [True, True]), id="no-windows"),
        ],
    )
    def test_windows_decide_layout_inside_block(self, num_windows: int, expected: tuple[bool, list[bool]]) -> None:
        """Inside the block only a windowed encoder drops the re-ordered table and re-ordered channels.

        Atto has no windowed attention, loads in float16 and keeps the faster layout.
        """
        encoder = _Encoder(num_windows=num_windows)

        with interleaved_rope(encoder):
            assert _layout(encoder) == expected

    def test_layout_returns_after_block_raises(self) -> None:
        """A failed conversion still leaves the model with the layout it came with."""
        encoder = _Encoder(num_windows=2)
        rows = [block.half_rope_rows for block in encoder.blocks]

        with pytest.raises(RuntimeError, match="conversion"), interleaved_rope(encoder):
            raise RuntimeError("conversion")

        assert encoder._half_rope
        assert all(block.half_rope_rows is row for block, row in zip(encoder.blocks, rows))

    def test_model_without_layout_is_untouched(self) -> None:
        """A backbone that never had the half layout, such as DINOv2, gets no new attributes."""
        model = nn.Sequential(nn.Linear(2, 2))

        with interleaved_rope(model):
            assert not hasattr(model[0], "half_rope_rows")


class TestExportProgramLayout:
    """The CoreML exporter traces interleaved RoPE for float16 only."""

    @pytest.mark.parametrize(
        ("float16", "expected"),
        [
            pytest.param(True, (False, [False, False]), id="float16"),
            pytest.param(False, (True, [True, True]), id="float32"),
        ],
    )
    def test_layout_during_trace(
        self, tmp_path: Path, mocker: MockerFixture, float16: bool, expected: tuple[bool, list[bool]]
    ) -> None:
        """``torch.export`` sees the interleaved layout for float16 and the half layout for float32."""
        encoder = _Encoder(num_windows=2)
        seen = []

        def _record(*args: object, **kwargs: object) -> object:
            """Note the layout ``torch.export`` was called under."""
            seen.append(_layout(encoder))
            return mocker.MagicMock()

        mocker.patch("torch.export.export", side_effect=_record)
        graph = mocker.Mock(model=encoder)

        CoreMLExporter(CoreMLConfig(output_dir=tmp_path))._export_program(graph, float16=float16)

        assert seen == [expected]
