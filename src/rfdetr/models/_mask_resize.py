# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Optional CUDA mask resize for large selections."""

# Triton's JIT DSL is intentionally untyped.
# mypy: disable-error-code="import-not-found, import-untyped, untyped-decorator, no-untyped-def"

import torch
import triton
import triton.language as tl
from triton.compiler import CompilationError
from triton.runtime.errors import PTXASError


@triton.jit
def _axis(idx, source, scale):
    """Map output pixel centers to clamped source neighbors with align_corners=False."""
    pos = tl.maximum(tl.fma(idx + 0.5, scale, -0.5), 0.0)
    low = pos.to(tl.int32)
    return low, tl.minimum(low + 1, source - 1), pos - low


@triton.jit
def _resize(masks, output, h, w, mh, mw, sh, sw, block_h: tl.constexpr, block_w: tl.constexpr):
    """Interpolate a tile and write only the final binary mask."""
    tile = tl.program_id(0)
    n = tl.program_id(1)
    nx = tl.cdiv(w, block_w)
    rows = tile // nx * block_h + tl.arange(0, block_h)
    cols = tile % nx * block_w + tl.arange(0, block_w)
    y0, y1, ty = _axis(tl.minimum(rows, h - 1), mh, sh)
    x0, x1, tx = _axis(tl.minimum(cols, w - 1), mw, sw)
    src = masks + n * mh * mw
    a = tl.load(src + y0[:, None] * mw + x0[None, :]).to(tl.float32)
    b = tl.load(src + y0[:, None] * mw + x1[None, :]).to(tl.float32)
    c = tl.load(src + y1[:, None] * mw + x0[None, :]).to(tl.float32)
    d = tl.load(src + y1[:, None] * mw + x1[None, :]).to(tl.float32)

    # Match CUDA bilinear interpolation's contraction order. Round back to
    # the logits dtype before testing the sign: tiny positives can become zero.
    top = tl.fma(a, 1.0 - tx[None, :], b * tx[None, :])
    bottom = tl.fma(c, 1.0 - tx[None, :], d * tx[None, :])
    value = tl.fma(top, 1.0 - ty[:, None], bottom * ty[:, None]).to(masks.dtype.element_ty)
    # The entire boolean stack can exceed 2^31 entries even when one image fits.
    dest = output + n.to(tl.int64) * h * w + rows[:, None] * w + cols[None, :]
    tl.store(dest, value.to(tl.float32) > 0.0, (rows[:, None] < h) & (cols[None, :] < w))


def resize_masks(masks: torch.Tensor, height: int, width: int) -> torch.Tensor | None:
    """Write bilinearly resized logits directly to the binary output.

    Args:
        masks: Contiguous CUDA logits shaped (K, Hm, Wm).
        height: Target height in pixels.
        width: Target width in pixels.

    Returns:
        Boolean masks shaped (K, 1, height, width), or None if compilation fails.
    """
    count, mh, mw = masks.shape
    out = masks.new_empty((count, 1, height, width), dtype=torch.bool)
    bh, bw = (8, 128) if masks.dtype == torch.float16 else (32, 32)
    grid = (triton.cdiv(height, bh) * triton.cdiv(width, bw), count)
    with torch.cuda.device(masks.device):
        try:
            _resize[grid](
                masks, out, height, width, mh, mw, mh / height, mw / width, bh, bw, num_warps=4, enable_fp_fusion=False
            )
        except (CompilationError, PTXASError):
            # Do not retry execution failures or allocation errors on a different path.
            return None
    return out
