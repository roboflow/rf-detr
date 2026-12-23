# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
# Copied and modified from LW-DETR (https://github.com/Atten4Vis/LW-DETR)
# Copyright (c) 2024 Baidu. All Rights Reserved.
# ------------------------------------------------------------------------
# Modified from Conditional DETR (https://github.com/Atten4Vis/ConditionalDETR)
# Copyright (c) 2021 Microsoft. All Rights Reserved.
# ------------------------------------------------------------------------
# Modified from DETR (https://github.com/facebookresearch/detr)
# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved.
# ------------------------------------------------------------------------
"""Tensor operations and small modules the transformer is built from."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import cast

import torch
import torch.nn.functional as F  # noqa: N812
from torch import Tensor, nn

from rfdetr.utilities.compiler import is_compiling
from rfdetr.utilities.compiler import is_tracing as _is_tracing


def _tracer_absent() -> bool:
    """Fallback for ``torch.compiler.is_exporting`` on torch versions that lack it.

    ``is_exporting`` was added in torch 2.7. Hoisting this fallback avoids allocating a fresh
    ``lambda`` in the hot decoder ``forward`` path.

    Returns:
        Always ``False``.
    """
    return False


#: ROCm builds report AMD devices as ``cuda``. The decoder rewrites were measured (speed and bitwise parity) on NVIDIA
#: CUDA only, so a HIP build keeps the previous ops.
_IS_HIP = torch.version.hip is not None


def _eager_cuda(tensor: Tensor) -> bool:
    """Return whether ``tensor`` is on CUDA in eager execution, the only case the decoder rewrites are taken.

    Every eager CUDA rewrite in this module gates on this one predicate, so a device or execution-mode policy is a
    single edit; each call site adds its own module and dtype checks after it. ROCm (HIP) builds keep the plain ops
    because the rewrites are unmeasured there. ``torch.compile`` and tracing keep them too: Inductor fuses them itself
    and the exporters expect no custom autograd function. So does any ``torch.func`` transform (``vmap``, ``grad``,
    ``jvp``, ...): the rewrites' autograd functions define no ``setup_context`` and would raise under one.

    Args:
        tensor: The input whose device decides eligibility.

    Returns:
        ``True`` for a CUDA tensor on a non-HIP build outside ``torch.compile``, tracing and ``torch.func`` transforms,
        ``False`` otherwise.

    Examples:
        >>> _eager_cuda(torch.zeros(1))
        False
    """
    return (
        tensor.is_cuda
        and not _IS_HIP
        and not is_compiling()
        and not _is_tracing()
        and not torch._C._are_functorch_transforms_active()
    )


def _safe_multinormalize(dim: int) -> int:
    """Clamp a MultiheadAttention head count to at least one."""
    return max(1, dim)


#: Hook registries ``Module.__call__`` consults around ``forward``; each also has a ``_global`` twin in
#: ``torch.nn.modules.module`` that applies to every module. These, the ``_global`` twins and the
#: ``_compiled_call_impl`` that ``Module.compile()`` sets are the private torch state :func:`_module_call_is_plain`
#: reads; a torch release that renames or drops any of them makes it return ``False``, never a silent ``True``.
_MODULE_HOOK_ATTRS = ("_forward_hooks", "_forward_pre_hooks", "_backward_hooks", "_backward_pre_hooks")


_GLOBAL_MODULE_HOOK_ATTRS = tuple(f"_global{name}" for name in _MODULE_HOOK_ATTRS)


_MODULE_CALL_ATTRS = (*_MODULE_HOOK_ATTRS, "_compiled_call_impl")


def _module_call_is_plain(*modules: nn.Module) -> bool:
    """Return whether calling each of ``modules`` runs its ``forward`` and nothing else.

    Code that reads a module's parameters instead of calling the module stands in for the call only when
    ``Module.__call__`` adds nothing: no instance-level ``forward``, no ``compile()`` wrapper
    (``_compiled_call_impl``), and no forward, forward-pre, backward or backward-pre hook, whether registered on the
    module or for every module through ``torch.nn.modules.module``. The check fails closed: if any of those torch
    attributes is missing, the call is not plain, so the caller keeps the module call.

    Args:
        *modules: The modules the caller would otherwise call.

    Returns:
        ``True`` when none of them is overridden or observed, ``False`` otherwise or when an attribute the check reads
        is missing.

    Examples:
        >>> linear = nn.Linear(2, 2)
        >>> _module_call_is_plain(linear)
        True
        >>> handle = linear.register_full_backward_hook(lambda *_: None)
        >>> _module_call_is_plain(linear)
        False
        >>> handle.remove()
    """
    module_registry = nn.modules.module
    if not all(hasattr(module_registry, name) for name in _GLOBAL_MODULE_HOOK_ATTRS):
        return False
    if any(getattr(module_registry, name) for name in _GLOBAL_MODULE_HOOK_ATTRS):
        return False
    return all(
        all(hasattr(module, name) for name in _MODULE_CALL_ATTRS)
        and "forward" not in module.__dict__
        and module._compiled_call_impl is None
        and not any(getattr(module, name) for name in _MODULE_HOOK_ATTRS)
        for module in modules
    )


class _AddInDtype(torch.autograd.Function):
    """``(a + b).to(dtype)`` as one kernel that never writes the full-precision sum.

    ``torch.add`` with a lower-precision ``out=`` computes in the promoted operand dtype and rounds once on the store,
    so the result is bitwise the two-step one. The backward mirrors the two-step graph as well: the cast's backward
    upcasts the incoming gradient, and the add hands it to both operands, casting it back for a lower-precision one —
    that round trip returns the incoming bits, so ``grad.to(b.dtype)`` is it. That holds for a single consumer of the
    result. When it fans out (the self-attention query and key projections, or the two deformable-attention heads),
    autograd sums the consumers' gradients in ``dtype`` before this backward upcasts them, where the two-step graph
    upcasts each one and sums in full precision: the operand gradients carry one extra rounding to ``dtype`` (at most
    half an ulp), while forward values and losses stay bitwise.
    """

    @staticmethod
    def forward(ctx: torch.autograd.function.FunctionCtx, a: Tensor, b: Tensor, dtype: torch.dtype) -> Tensor:
        ctx.operand_dtypes = (a.dtype, b.dtype)  # type: ignore[attr-defined]
        out = torch.empty(a.shape, dtype=dtype, device=a.device)
        return torch.add(a, b, out=out)

    @staticmethod
    def backward(ctx: torch.autograd.function.FunctionCtx, grad: Tensor) -> tuple[Tensor, Tensor, None]:
        a_dtype, b_dtype = ctx.operand_dtypes  # type: ignore[attr-defined]
        return grad.to(a_dtype), grad.to(b_dtype), None


class _LinearReLU(torch.autograd.Function):
    """``relu(x @ weight.T + bias)`` with the bias and the ReLU applied in the GEMM epilogue.

    ``torch._addmm_activation`` rounds ``acc + bias`` once and clamps, and ``round(max(0, y)) == max(0, round(y))`` for
    finite values under a rounding that keeps sign and zero, so for finite inputs the forward is bitwise
    ``F.relu(F.linear(x, weight, bias))`` while the separate ReLU pass over the ``[tokens, dim_feedforward]`` activation
    disappears. Parity for NaN and for the sign of a zero result (``-0.0``) is unverified on CUDA: the cuBLASLt epilogue
    may differ from ``torch.relu`` there. torch defines no derivative for the fused op, so the backward runs the ops
    autograd runs for the two-op graph: ``threshold_backward`` on the saved output, the two GEMMs ``AddmmBackward0``
    issues for a row-major input and an ``nn.Linear`` weight (``grad.mm(weight)``, and ``grad.t().mm(rows)``, which
    leaves the weight gradient contiguous like the parameter) and the bias reduce, each skipped when its input needs no
    gradient. Only the input and the returned output are saved (the flattened views are rebuilt in the backward), so the
    backward is itself differentiable and a double backward (``create_graph=True``) gets every term the two-op graph
    gives. ``torch.utils.flop_counter.FlopCounterMode`` has no formula for ``_addmm_activation``, so it undercounts
    ``linear1`` on a CUDA model in eager execution.
    """

    @staticmethod
    def forward(ctx: torch.autograd.function.FunctionCtx, x: Tensor, weight: Tensor, bias: Tensor) -> Tensor:
        rows = x.reshape(-1, x.shape[-1])
        result = torch._addmm_activation(bias, rows, weight.t()).view(*x.shape[:-1], weight.shape[0])
        # A saved tensor that is neither an input nor an output (such as ``rows``) is cut off from the graph, which
        # silently drops its terms from a double backward; save ``x`` and ``result`` and rebuild the views instead.
        ctx.save_for_backward(x, weight, result)
        return result

    @staticmethod
    def backward(
        ctx: torch.autograd.function.FunctionCtx, grad: Tensor
    ) -> tuple[Tensor | None, Tensor | None, Tensor | None]:
        x, weight, result = ctx.saved_tensors  # type: ignore[attr-defined]
        needs_x, needs_weight, needs_bias = ctx.needs_input_grad  # type: ignore[attr-defined]
        out = result.reshape(-1, result.shape[-1])
        grad_rows = grad.reshape(-1, grad.shape[-1])
        grad_pre = torch.ops.aten.threshold_backward(grad_rows, out, 0)
        grad_x = grad_pre.mm(weight).view(x.shape) if needs_x else None
        grad_weight = grad_pre.t().mm(x.reshape(-1, x.shape[-1])) if needs_weight else None
        grad_bias = grad_pre.sum(0) if needs_bias else None
        return grad_x, grad_weight, grad_bias


def _additive_attn_mask(mask: Tensor | None, dtype: torch.dtype) -> Tensor | None:
    """Return the float form of a boolean attention mask: ``-inf`` where blocked, ``0`` elsewhere.

    ``nn.MultiheadAttention`` builds this itself from a boolean mask with ``zeros_like(mask, dtype=...)``.
    coremltools (9.0, 9.1) drops that ``dtype`` keyword when it converts a ``torch.export`` program, so the mask
    stays boolean and ``scaled_dot_product_attention`` reads it with the opposite meaning. Passing the float mask
    keeps eager results identical and gives the converters nothing to reinterpret.

    Args:
        mask: Boolean mask, ``True`` where attention is blocked, or ``None``.
        dtype: Floating dtype of the attention inputs.

    Returns:
        The additive mask in *dtype*, or *mask* unchanged when it is ``None`` or already floating.

    Examples:
        >>> _additive_attn_mask(torch.tensor([[False, True]]), torch.float32)
        tensor([[0., -inf]])
        >>> _additive_attn_mask(None, torch.float32) is None
        True
    """
    if mask is None or mask.dtype != torch.bool:
        return mask
    return mask.to(dtype).masked_fill(mask, float("-inf"))


class _CastThenExpand(torch.autograd.Function):
    """``x.to(dtype).expand(groups, ...)`` whose backward sums the group gradients straight into ``x``'s dtype.

    The plain graph casts the expanded tensor (a materialised ``groups``-fold copy in ``dtype``) and, in the backward,
    upcasts the ``groups``-fold gradient before ``expand``'s sum. Casting once before the expand gives the same forward
    values; the backward reduces the lower-precision gradient with accumulation and output in ``x``'s dtype, the same
    fp32 sum of the same values (summation order may differ), without the intermediate full-width upcast.
    """

    @staticmethod
    def forward(ctx: torch.autograd.function.FunctionCtx, x: Tensor, groups: int, dtype: torch.dtype) -> Tensor:
        ctx.x_dtype = x.dtype  # type: ignore[attr-defined]
        return x.to(dtype).unsqueeze(0).expand(groups, *x.shape)

    @staticmethod
    def backward(ctx: torch.autograd.function.FunctionCtx, grad: Tensor) -> tuple[Tensor, None, None]:
        return grad.sum(0, dtype=ctx.x_dtype), None, None  # type: ignore[attr-defined]


class _InterleavedSinCos(torch.autograd.Function):
    """``stack((sin(angle), cos(angle)), -1)`` written straight into an interleaved output in ``dtype``.

    Each of ``sin`` and ``cos`` computes in the angle's precision and stores into its own strided half of the output,
    rounding once — bitwise ``sin(angle).to(dtype)`` — so neither the full-precision values nor the stacked copy is ever
    written. The backward is the two-op graph's: ``sin`` contributes ``grad * cos(angle)``, ``cos`` contributes ``-(grad
    * sin(angle))``, each from the incoming gradient upcast to the angle's precision.
    """

    @staticmethod
    def forward(ctx: torch.autograd.function.FunctionCtx, angle: Tensor, dtype: torch.dtype) -> Tensor:
        ctx.save_for_backward(angle)
        out = torch.empty(*angle.shape, 2, dtype=dtype, device=angle.device)
        torch.sin(angle, out=out[..., 0])
        torch.cos(angle, out=out[..., 1])
        return out

    @staticmethod
    def backward(ctx: torch.autograd.function.FunctionCtx, grad: Tensor) -> tuple[Tensor, None]:
        (angle,) = ctx.saved_tensors  # type: ignore[attr-defined]
        grad_sin = grad[..., 0].to(angle.dtype)
        grad_cos = grad[..., 1].to(angle.dtype)
        return grad_sin * angle.cos() - grad_cos * angle.sin(), None


def _sineembed_interleaved(pos_tensor: Tensor, dim: int, out_dtype: torch.dtype | None) -> Tensor:
    """:func:`gen_sineembed_for_position` for CUDA eager execution, without its strided slices.

    ``dim_t`` repeats every frequency twice (``dim_t // 2`` maps 2i and 2i+1 to the same exponent), and the even
    entries feed ``sin`` while the odd entries feed ``cos``. Dividing by the ``dim // 2`` distinct frequencies once
    gives, bitwise, the angles the interleaved ``[0::2]`` / ``[1::2]`` slices read, so ``sin`` and ``cos`` run on one
    contiguous tensor instead of two strided views (whose backward zero-fills and scatters a full-width buffer each),
    the division does half the work, and :class:`_InterleavedSinCos` writes both straight into the output.

    Args:
        pos_tensor: Coordinates of shape ``(bs, n_query, 2)`` or ``(bs, n_query, 4)``, on CUDA.
        dim: Embedding width per coordinate; must be even (the caller routes odd widths to the plain ops).
        out_dtype: Dtype of the returned embedding, or ``None`` for ``pos_tensor.dtype``.

    Returns:
        The embedding, ``(bs, n_query, dim * pos_tensor.shape[-1])``, in y, x[, w, h] order.

    Raises:
        ValueError: If the last dimension of ``pos_tensor`` is neither 2 nor 4.
    """
    scale = 2 * math.pi
    dim_t = torch.arange(dim, dtype=pos_tensor.dtype, device=pos_tensor.device)
    dim_t = 10000 ** (2 * (dim_t // 2) / dim)
    frequencies = dim_t[0::2]
    # Coordinates in output order (y, x[, w, h]) through slices: an index list would build a host index
    # tensor, and its device copy is not allowed while a CUDA graph is being captured.
    if pos_tensor.size(-1) == 2:
        coords = torch.cat((pos_tensor[:, :, 1:2], pos_tensor[:, :, 0:1]), dim=-1)
    elif pos_tensor.size(-1) == 4:
        coords = torch.cat((pos_tensor[:, :, 1:2], pos_tensor[:, :, 0:1], pos_tensor[:, :, 2:]), dim=-1)
    else:
        raise ValueError(f"Unknown pos_tensor shape(-1):{pos_tensor.size(-1)}")
    # (bs, n_query, coords, dim // 2): one angle tensor for every coordinate, in output order.
    angle = (coords * scale)[..., None] / frequencies
    pos = cast(Tensor, _InterleavedSinCos.apply(angle, pos_tensor.dtype if out_dtype is None else out_dtype))
    return pos.flatten(2)


def gen_sineembed_for_position(pos_tensor: Tensor, dim: int = 128, out_dtype: torch.dtype | None = None) -> Tensor:
    """Sine/cosine positional embedding of box coordinates, ``dim`` values per coordinate.

    CUDA eager execution takes :func:`_sineembed_interleaved`. Every other case (CPU, MPS, XLA, ``torch.compile`` and
    tracing) runs the plain ops: compiled and traced graphs keep them (Inductor fuses them itself and the exporters
    expect no custom autograd function), and the interleaved write is a CUDA rewrite, not one to run unmeasured
    elsewhere. The plain ops build the frequency table in at least float32 and round it once to the positions' dtype.
    float16, float32 and float64 keep the values and gradients they always had. In bfloat16, 10 of the 128 frequencies
    at the default ``dim`` are float32 values rounded once rather than values computed in bfloat16, which moves the
    outputs and coordinate gradients that use them slightly.

    Args:
        pos_tensor: Coordinates of shape ``(bs, n_query, 2)`` or ``(bs, n_query, 4)`` in ``[0, 1]``.
        dim: Embedding width per coordinate; consecutive (sin, cos) pairs share one of ``dim // 2``
            frequencies.
        out_dtype: Dtype of the returned embedding. ``None`` keeps ``pos_tensor.dtype``. A lower-precision
            dtype rounds each sin/cos once, exactly what a later cast of the full-precision result would
            give; on CUDA in eager execution that rounding happens on store, so the full-precision result
            is never written.

    Returns:
        The embedding, ``(bs, n_query, dim * pos_tensor.shape[-1])``, in y, x[, w, h] order.
    """
    # An odd ``dim`` has no (sin, cos) pairing: the plain ops raise for it, the interleaved write would not.
    if dim % 2 == 0 and _eager_cuda(pos_tensor):
        return _sineembed_interleaved(pos_tensor, dim, out_dtype)
    # n_query, bs, _ = pos_tensor.size()
    # sineembed_tensor = torch.zeros(n_query, bs, 256)
    scale = 2 * math.pi
    # Computed in at least float32, as PositionEmbeddingSine does, then cast once to the positions' dtype. torch
    # 2.14 lowers a half-precision ``dim_t // 2`` to ``libdevice.isinf`` on a float16 or bfloat16 operand, which
    # Triton cannot compile (pytorch/pytorch#197002), so ``inference(dtype="float16",
    # compile_backend="inductor")`` failed. float32 and float64 positions compute in their own dtype as before.
    dim_t = torch.arange(dim, dtype=torch.promote_types(pos_tensor.dtype, torch.float32), device=pos_tensor.device)
    dim_t = (10000 ** (2 * (dim_t // 2) / dim)).to(pos_tensor.dtype)
    x_embed = pos_tensor[:, :, 0] * scale
    y_embed = pos_tensor[:, :, 1] * scale
    pos_x = x_embed[:, :, None] / dim_t
    pos_y = y_embed[:, :, None] / dim_t
    pos_x = torch.stack((pos_x[:, :, 0::2].sin(), pos_x[:, :, 1::2].cos()), dim=3).flatten(2)
    pos_y = torch.stack((pos_y[:, :, 0::2].sin(), pos_y[:, :, 1::2].cos()), dim=3).flatten(2)
    if pos_tensor.size(-1) == 2:
        pos = torch.cat((pos_y, pos_x), dim=2)
    elif pos_tensor.size(-1) == 4:
        w_embed = pos_tensor[:, :, 2] * scale
        pos_w = w_embed[:, :, None] / dim_t
        pos_w = torch.stack((pos_w[:, :, 0::2].sin(), pos_w[:, :, 1::2].cos()), dim=3).flatten(2)

        h_embed = pos_tensor[:, :, 3] * scale
        pos_h = h_embed[:, :, None] / dim_t
        pos_h = torch.stack((pos_h[:, :, 0::2].sin(), pos_h[:, :, 1::2].cos()), dim=3).flatten(2)
        pos = torch.cat((pos_y, pos_x, pos_w, pos_h), dim=2)
    else:
        raise ValueError(f"Unknown pos_tensor shape(-1):{pos_tensor.size(-1)}")
    return pos if out_dtype is None else pos.to(out_dtype)


def select_top_rows(scores: Tensor, k: int) -> Callable[[Tensor], Tensor]:
    """Rank ``(batch, tokens)`` scores and return a function that picks the ``k`` best rows of a token tensor.

    The per-group two-stage query selection loop calls this through ``Transformer.select_top_rows``, so an exporter can
    replace the ranking with one its target runs natively (see :mod:`rfdetr.export._neural_engine`). That loop runs in
    eval and export, and in training whenever the batched ``Transformer._two_stage_group_selection`` path is not taken;
    the batched path calls ``torch.topk`` itself and never reaches this hook.

    Args:
        scores: One score per token.
        k: Number of rows to keep, best first.

    Returns:
        A function from a ``(batch, tokens, C)`` tensor to its ``(batch, k, C)`` selected rows.

    Examples:
        >>> rows = torch.arange(4.0).reshape(1, 4, 1)
        >>> select_top_rows(torch.tensor([[0.1, 0.9, 0.5, 0.3]]), 2)(rows).flatten().tolist()
        [1.0, 2.0]
    """
    indices = torch.topk(scores, k, dim=1)[1]
    # Tensor.expand keeps the index a broadcast view (stride 0) instead of materialising it per channel.
    return lambda rows: torch.gather(rows, 1, indices.unsqueeze(-1).expand(-1, -1, rows.shape[-1]))


def gen_encoder_output_proposals(
    memory: Tensor,
    memory_padding_mask: Tensor | None = None,
    spatial_shapes: Sequence[tuple[int, int]] | Tensor | None = None,
    unsigmoid: bool = True,
) -> tuple[Tensor, Tensor]:
    r"""
    Input:
        - memory: bs, \sum{hw}, d_model
        - memory_padding_mask: bs, \sum{hw}
        - spatial_shapes: nlevel, 2
    Output:
        - output_memory: bs, \sum{hw}, d_model
        - output_proposals: bs, \sum{hw}, 4
    """
    proposals = []
    _cur = 0
    batch_size, _, _ = memory.shape
    assert spatial_shapes is not None
    for lvl, (height, width) in enumerate(spatial_shapes):
        if memory_padding_mask is not None:
            # reshape(-1, ...) infers batch dynamically in ONNX instead of baking it in as constants.
            mask_flatten_ = memory_padding_mask[:, _cur : (_cur + height * width)].reshape(batch_size, height, width, 1)

            valid_height = torch.sum(~mask_flatten_[:, :, 0, 0], 1)
            valid_width = torch.sum(~mask_flatten_[:, 0, :, 0], 1)
        else:
            # Avoid baking constants in ONNX.
            valid_height = torch.zeros_like(memory[:, 0, 0], dtype=torch.long) + height
            valid_width = torch.zeros_like(memory[:, 0, 0], dtype=torch.long) + width

        # arange(n) equals linspace(0, n - 1, n) bit for bit, but linspace's integer step count
        # specialises symbolic sizes under torch.compile(dynamic=True) and recompiles per resolution.
        grid_y, grid_x = torch.meshgrid(
            torch.arange(height, dtype=torch.float32, device=memory.device),
            torch.arange(width, dtype=torch.float32, device=memory.device),
            indexing="ij",
        )
        grid = torch.cat([grid_x.unsqueeze(-1), grid_y.unsqueeze(-1)], -1)  # height, width, 2

        # Keep symbolic batch in ONNX.
        scale = torch.cat([valid_width.unsqueeze(-1), valid_height.unsqueeze(-1)], 1).reshape(-1, 1, 1, 2)
        proposals_grid = (grid.unsqueeze(0) + 0.5) / scale.float()

        wh = torch.ones_like(proposals_grid) * 0.05 * (2.0**lvl)
        proposal = torch.cat((proposals_grid, wh), -1).reshape(batch_size, -1, 4)
        proposals.append(proposal)
        _cur += height * width

    output_proposals = proposals[0] if len(proposals) == 1 else torch.cat(proposals, 1)
    output_proposals_valid = ((output_proposals > 0.01) & (output_proposals < 0.99)).all(-1, keepdim=True)

    if unsigmoid:
        output_proposals = torch.log(output_proposals / (1 - output_proposals))
        if memory_padding_mask is not None:
            output_proposals = output_proposals.masked_fill(memory_padding_mask.unsqueeze(-1), float("inf"))
        output_proposals = output_proposals.masked_fill(~output_proposals_valid, float("inf"))
    else:
        if memory_padding_mask is not None:
            output_proposals = output_proposals.masked_fill(memory_padding_mask.unsqueeze(-1), float(0))
        output_proposals = output_proposals.masked_fill(~output_proposals_valid, float(0))

    output_memory = memory
    if memory_padding_mask is not None:
        output_memory = output_memory.masked_fill(memory_padding_mask.unsqueeze(-1), float(0))
    output_memory = output_memory.masked_fill(~output_proposals_valid, float(0))

    return output_memory.to(memory.dtype), output_proposals.to(memory.dtype)


def _stack_linear_params(modules: Sequence[nn.Linear]) -> tuple[Tensor, Tensor]:
    """Stack same-shaped ``nn.Linear`` modules' live parameters for a batched matmul.

    Reads ``.weight``/``.bias`` fresh on every call (never cached) so the stacked tensors always
    reflect the current, possibly just-updated, parameter values.

    Args:
        modules: Per-group ``nn.Linear`` layers sharing identical ``in_features``/``out_features``.

    Returns:
        Stacked ``(weight, bias)``, shaped ``(group, out_features, in_features)`` and
        ``(group, out_features)``.
    """
    return torch.stack([m.weight for m in modules]), torch.stack([m.bias for m in modules])


def _batched_group_linear(x: Tensor, weight: Tensor, bias: Tensor) -> Tensor:
    """Apply ``group`` independent affine transforms via one batched matmul.

    Mathematically equivalent to calling a separate ``nn.Linear`` per group. The batched GEMM may
    use a different floating-point accumulation order, so callers compare within dtype-appropriate
    tolerance rather than requiring bit equality.

    Args:
        x: Input of shape ``(group, ..., in_features)``.
        weight: Stacked per-group weights of shape ``(group, out_features, in_features)``.
        bias: Stacked per-group biases of shape ``(group, out_features)``.

    Returns:
        Output of shape ``(group, ..., out_features)``.
    """
    leading_shape = x.shape[1:-1]
    x_flat = x.reshape(x.shape[0], -1, x.shape[-1])
    out = torch.baddbmm(bias.unsqueeze(1), x_flat, weight.transpose(1, 2))
    return out.reshape(*x.shape[:1], *leading_shape, weight.shape[-2])


def _batched_group_layer_norm(x: Tensor, weight: Tensor, bias: Tensor, eps: float) -> Tensor:
    """Apply ``group`` independent ``nn.LayerNorm`` affines after one shared normalization pass.

    ``LayerNorm``'s mean/variance reduction is computed per position regardless of which group's
    affine follows it, so normalizing once (without affine) and then applying each group's own
    ``weight``/``bias`` is exactly what ``group`` separate ``nn.LayerNorm`` calls compute, just
    without ``group`` separate reduction kernels.

    Args:
        x: Input of shape ``(group, ..., channels)``.
        weight: Stacked per-group scale of shape ``(group, channels)``.
        bias: Stacked per-group shift of shape ``(group, channels)``.
        eps: Shared normalization epsilon; the eligibility guard requires equality across groups.

    Returns:
        Output of shape ``(group, ..., channels)``.
    """
    normalized = F.layer_norm(x, (x.shape[-1],), eps=eps)
    view_shape = (weight.shape[0], *([1] * (x.dim() - 2)), weight.shape[-1])
    return normalized * weight.view(view_shape) + bias.view(view_shape)
