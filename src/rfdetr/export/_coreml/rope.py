# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""RoPE channel order of the PE-Core-T encoder in a float16 Core ML export.

From 1.3.1, ``rfdetr_plus`` re-orders the q and k channels of its export graph so that RoPE rotates two contiguous
halves. With windowed attention (``RFDETRFemto``, ``RFDETRPico``) the float16 package built from that graph fails to
load under ``ComputeUnit.ALL`` with ``Failed to build the model execution plan ... error code: -5`` (Apple M4 Max, macOS
27.2.1, coremltools 9.0). The float32 package loads, and so does float16 without windows (``RFDETRAtto``).

:func:`interleaved_rope` puts the encoder back into the interleaved order, which computes the same values, while the
exporter traces it. The encoder is recognised by its attributes, so ``rfdetr_plus`` stays an optional dependency and
releases without the layout are untouched.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from torch import nn


@contextmanager
def interleaved_rope(model: nn.Module) -> Iterator[None]:
    """Trace the windowed PE-Core-T encoders of *model* with interleaved RoPE inside the ``with`` block.

    The encoder's ``_half_rope`` flag selects the order of the RoPE table, and each block's ``half_rope_rows`` selects
    the order of its q and k channels. Both switch together: one without the other gives wrong boxes with no error. On
    exit every module gets back what it had before.

    Args:
        model: The prepared model the CoreML exporter traces.

    Yields:
        Nothing; the switched model is used inside the block.

    Examples:
        >>> encoder = nn.Module()
        >>> encoder._half_rope, encoder.num_windows = True, 2
        >>> with interleaved_rope(encoder):
        ...     encoder._half_rope
        False
        >>> encoder._half_rope
        True
    """
    # Typed ``Any``: the attributes belong to ``rfdetr_plus`` modules, which ``nn.Module`` does not declare.
    encoders: list[Any] = [
        module
        for module in model.modules()
        if getattr(module, "_half_rope", False) and getattr(module, "num_windows", 1) > 1
    ]
    blocks: list[tuple[Any, Any]] = [
        (module, module.half_rope_rows)
        for encoder in encoders
        for module in encoder.modules()
        if getattr(module, "half_rope_rows", None) is not None
    ]
    try:
        for encoder in encoders:
            encoder._half_rope = False
        for block, _ in blocks:
            block.half_rope_rows = None
        yield
    finally:
        for encoder in encoders:
            encoder._half_rope = True
        for block, rows in blocks:
            block.half_rope_rows = rows
