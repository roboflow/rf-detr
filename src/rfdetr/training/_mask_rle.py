# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Run-length encoding of instance masks for COCO mAP evaluation."""

from __future__ import annotations

from typing import Any

import torch
from torch import Tensor


def _rle_dicts(masks: list[Any]) -> list[dict[str, Any]]:
    """Return stored per-image ``(size, counts)`` masks as one flat list of COCO RLE dictionaries, in state order.

    Args:
        masks: Per-image tuples of ``(size, counts)`` pairs, as TorchMetrics stores ``detection_mask`` and
            ``groundtruth_mask``.

    Returns:
        One RLE dictionary for each stored mask.

    Examples:
        >>> _rle_dicts([(((2, 3), b"06"),), ()])
        [{'size': (2, 3), 'counts': b'06'}]
    """
    return [{"size": size, "counts": counts} for image in masks for size, counts in image]


#: Mask pixels encoded at once; a mask larger than this is encoded on its own. Each chunk of masks is encoded and copied
#: to the host before the next starts, so this bounds the encoder's device memory: two bool temporaries of this size
#: plus about 80 bytes per run. Predicted masks are upsampled from the mask head, so even random logits change on only
#: about one pixel in nine (about 350 MiB per chunk at 640x480); masks of real objects need about 35 MiB.
_RLE_CHUNK_PIXELS = 1 << 25


def _mask_run_lengths(masks: Tensor) -> tuple[Tensor, Tensor]:
    """Return the COCO run lengths of every mask in a stack, computed on the stack's device.

    COCO RLE reads a mask column by column and alternates background and foreground runs, starting with background: a
    mask whose first pixel is foreground starts with a run of length zero, and a mask with no pixels is one empty run.

    Args:
        masks: ``(K, H, W)`` masks with ``K >= 1``; any non-zero value is foreground.

    Returns:
        The ``int64`` run lengths of all masks concatenated in mask order, and the number of runs of each mask.

    Examples:
        >>> masks = torch.tensor([[[0, 1], [0, 1]], [[1, 1], [1, 1]]], dtype=torch.bool)
        >>> counts, runs = _mask_run_lengths(masks)
        >>> counts.tolist(), runs.tolist()
        ([2, 2, 0, 4], [2, 2])
    """
    num_masks, height, width = masks.shape
    pixels = height * width
    device = masks.device
    if pixels == 0:
        empty = torch.zeros(num_masks, dtype=torch.int64, device=device)
        return empty, empty + 1
    masks = masks if masks.dtype == torch.bool else masks != 0
    # COCO RLE reads a mask column by column, so a run starts at every pixel that differs from the one above it or, at
    # the top of a column, from the bottom of the column before. Pixel -1 counts as background, so a mask whose first
    # pixel is set starts a run at 0 and its leading background run is empty. The change map keeps the masks' own
    # row-major layout: a column-major copy of the masks would be a strided copy slower than the whole scan.
    change = torch.empty((num_masks, height, width), dtype=torch.bool, device=device)
    torch.ne(masks[:, 1:], masks[:, :-1], out=change[:, 1:])
    torch.ne(masks[:, 0, 1:], masks[:, -1, :-1], out=change[:, 0, 1:])
    change[:, 0, 0] = masks[:, 0, 0]
    found = change.view(-1).nonzero().squeeze(1)
    # Reorder the run starts from row-major to column-major positions. The starts stay grouped by mask, so `rows` holds.
    rows = found // pixels
    base = rows * pixels
    within = found - base
    starts = (base + within % width * height + within // width).sort().values - base
    starts_per_mask = torch.bincount(rows, minlength=num_masks)
    # The run before each start reaches back to the previous start of the same mask, or to the mask's first pixel.
    previous = torch.zeros_like(starts)
    previous[1:] = starts[:-1]
    first_of_mask = torch.ones_like(rows, dtype=torch.bool)
    first_of_mask[1:] = rows[1:] != rows[:-1]
    previous.masked_fill_(first_of_mask, 0)
    # Index one past each mask's last start, which is that start's index in `starts` shifted by the leading zero.
    last = torch.cumsum(starts_per_mask, 0)
    last_start = torch.where(starts_per_mask > 0, torch.cat([starts.new_zeros(1), starts])[last], 0)
    counts = torch.empty(starts.numel() + num_masks, dtype=torch.int64, device=device)
    # Mask r's runs follow every earlier mask's: its i-th start (counted over all masks) lands at i + r, and its final
    # run at last[r] + r.
    counts[torch.arange(starts.numel(), device=device) + rows] = starts - previous
    counts[last + torch.arange(num_masks, device=device)] = pixels - last_start
    return counts, starts_per_mask + 1


def _compress_run_lengths(counts: Tensor, runs: Tensor, max_count: int) -> tuple[Tensor, Tensor]:
    """Write run lengths as COCO compressed RLE strings, as pycocotools' ``rleToString`` does.

    Every count after a mask's third is replaced by its difference from the count two before it. Each value is written
    least significant 5-bit group first, one character ``48 + group`` per group, with 32 added to every character but
    the last; the top bit of the last group is the sign.

    Args:
        counts: Run lengths of every mask concatenated in mask order, as :func:`_mask_run_lengths` returns them.
        runs: Number of runs of each mask.
        max_count: An upper bound on every count, such as the masks' pixel count. It sets how many 5-bit groups each
            value is split into.

    Returns:
        The ``uint8`` characters of all masks concatenated in mask order, and the index one past each mask's last
        character.

    Examples:
        >>> chars, ends = _compress_run_lengths(torch.tensor([2, 2, 0, 4]), torch.tensor([2, 2]), max_count=4)
        >>> bytes(chars.tolist()), ends.tolist()
        (b'2204', [2, 4])
    """
    device = counts.device
    total = counts.numel()
    mask_ends = torch.cumsum(runs, 0)
    mask_index = torch.repeat_interleave(torch.arange(runs.numel(), device=device), runs, output_size=total)
    position = torch.arange(total, device=device) - (mask_ends - runs)[mask_index]
    two_back = torch.zeros_like(counts)
    two_back[2:] = counts[:-2]
    value = torch.where(position > 2, counts - two_back, counts)
    # |value| <= max_count, so this many groups always reach the sign bit.
    groups = (max_count.bit_length() + 5) // 5
    chars = torch.empty((total, groups), dtype=torch.uint8, device=device)
    written = torch.empty((total, groups), dtype=torch.bool, device=device)
    pending = torch.ones(total, dtype=torch.bool, device=device)
    for group in range(groups):
        low = value & 0x1F
        value = value >> 5
        # Another group follows unless what is left is the sign extension of this group's top bit.
        more = torch.where((low & 0x10) != 0, value != -1, value != 0)
        chars[:, group] = low + 48 + more * 32
        written[:, group] = pending
        pending = pending & more
    return chars[written], torch.cumsum(written.sum(1), 0)[mask_ends - 1]


def _encode_masks(masks: Tensor) -> tuple[tuple[tuple[int, int], bytes], ...]:
    """Run-length encode one image's masks into the ``(size, counts)`` pairs TorchMetrics stores for it.

    TorchMetrics copies each mask to host memory and has the backend's ``mask.encode`` scan it there. This computes the
    same compressed COCO RLE on CUDA when the masks are there, so only the RLE characters reach the host; masks on any
    other device are encoded on the CPU. At most ``_RLE_CHUNK_PIXELS`` pixels of masks, or one larger mask, are encoded
    at once.

    Args:
        masks: ``(K, H, W)`` masks of one image; any non-zero value is foreground.

    Returns:
        One ``((H, W), counts)`` pair per mask, ``counts`` being the bytes every supported backend's ``mask.encode``
        returns for that mask; ``()`` when there are no masks.

    Raises:
        ValueError: If ``masks`` holds masks but is not three-dimensional.

    Examples:
        >>> _encode_masks(torch.tensor([[[0, 1], [0, 1]]], dtype=torch.bool))
        (((2, 2), b'22'),)
    """
    if masks.shape[0] == 0:
        return ()
    if masks.ndim != 3:
        raise ValueError(f"masks must have shape (K, H, W), got {tuple(masks.shape)}")
    masks = masks.detach()
    if masks.device.type != "cuda":
        masks = masks.cpu()
    size = (int(masks.shape[1]), int(masks.shape[2]))
    pixels = size[0] * size[1]
    per_chunk = max(1, _RLE_CHUNK_PIXELS // max(pixels, 1))
    # Completed chunks become host bytes immediately, so device outputs do not accumulate across chunks.
    encoded: list[tuple[tuple[int, int], bytes]] = []
    for first in range(0, masks.shape[0], per_chunk):
        chars, ends = _compress_run_lengths(*_mask_run_lengths(masks[first : first + per_chunk]), max_count=pixels)
        data = chars.cpu().numpy().tobytes()
        bounds = [0, *ends.tolist()]
        encoded.extend((size, data[start:end]) for start, end in zip(bounds, bounds[1:]))
        # Release this chunk's device outputs before allocating the next chunk's run-length scratch.
        del chars, ends
    return tuple(encoded)
