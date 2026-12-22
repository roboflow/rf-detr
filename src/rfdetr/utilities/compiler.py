# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Version-compatible access to torch's compile, TorchScript and CUDA autocast APIs."""

from __future__ import annotations

import sys
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any, cast

import torch

from rfdetr.utilities.logger import get_logger

__all__ = [
    "cuda_autocast_dtype",
    "is_compiling",
    "is_tracing",
    "restored_torchscript_api",
    "script_or_eager",
    "torchscript_freeze",
    "torchscript_trace",
]

logger = get_logger()

#: Serializes :func:`restored_torchscript_api`, so one thread cannot remove the names another is still using.
_TORCHSCRIPT_API_LOCK = threading.RLock()


def script_or_eager(fn: Callable[..., Any]) -> Callable[..., Any]:
    """Compile a function with TorchScript where the interpreter allows it, else return it unchanged.

    Python 3.14 makes TorchScript unsupported, and PyTorch 2.16 removed the public ``torch.jit.script``, so on
    either one the eager function is returned without trying. Elsewhere the historical scripted function is kept,
    falling back to the eager one when compilation raises: hosts that replace ``warnings.warn`` (Databricks
    notebooks do) break TorchScript's identity-keyed builtin lookup, so scripting anything that reaches a torch
    warning fails, and doing that at import time would otherwise make ``import rfdetr`` fail. Both forms compute
    the same result.

    Args:
        fn: Function to compile; it must also be valid TorchScript source.

    Returns:
        The TorchScript function, or ``fn`` itself when scripting is unsupported or failed.

    Examples:
        >>> from rfdetr.utilities.box_ops import batch_dice_loss
        >>> script_or_eager(batch_dice_loss)(torch.zeros(1, 4), torch.zeros(1, 4)).shape
        torch.Size([1, 1])
    """
    script = getattr(torch.jit, "script", None)
    if sys.version_info >= (3, 14) or script is None:
        return fn
    # Import-time boundary: scripting a loss that reaches a replaced ``warnings.warn`` raises ``RuntimeError``,
    # ``OSError`` (no retrievable source), ``TypeError`` (``functools.wraps`` wrapper) or ``SyntaxError`` (lambda
    # wrapper). Eager is the documented equivalent, so any failure falls back instead of failing ``import rfdetr``.
    try:
        scripted: Callable[..., Any] = script(fn)
    except Exception as error:
        logger.debug("TorchScript compilation of %s failed, using the eager function: %s", fn.__qualname__, error)
        return fn
    return scripted


def torchscript_trace(
    func: Callable[..., Any], example_inputs: torch.Tensor | tuple[torch.Tensor, ...], **kwargs: Any
) -> torch.jit.ScriptModule | torch.jit.ScriptFunction[Any, Any]:
    """Record a module or function with the TorchScript tracer.

    PyTorch 2.16 removed the public ``torch.jit.trace`` and keeps the tracer in ``torch.jit._trace``. The public
    name is used where it exists and looked up on every call. There is no eager fallback: a caller that asks for
    a trace gets one or an error.

    Args:
        func: Module or function to trace.
        example_inputs: Input the trace runs on.
        **kwargs: Further ``torch.jit.trace`` arguments, such as ``check_trace``.

    Returns:
        A ``torch.jit.ScriptModule`` for a traced module, a ``torch.jit.ScriptFunction`` for a traced plain function.

    Examples:
        >>> torchscript_trace(torch.nn.ReLU(), torch.zeros(2))(torch.tensor([-1.0, 1.0]))
        tensor([0., 1.])
        >>> isinstance(torchscript_trace(torch.nn.functional.relu, torch.zeros(2)), torch.jit.ScriptFunction)
        True
    """
    trace = getattr(torch.jit, "trace", None) or torch.jit._trace.trace
    return cast("torch.jit.ScriptModule | torch.jit.ScriptFunction[Any, Any]", trace(func, example_inputs, **kwargs))


def torchscript_freeze(module: torch.jit.ScriptModule) -> torch.jit.ScriptModule:
    """Inline a traced module's weights and attributes into its graph.

    PyTorch 2.16 removed the public ``torch.jit.freeze`` and keeps it in ``torch.jit._freeze``; the public name is
    used where it exists.

    Args:
        module: Traced or scripted module in eval mode.

    Returns:
        The frozen module.

    Examples:
        >>> traced = torchscript_trace(torch.nn.ReLU().eval(), torch.zeros(2))
        >>> torchscript_freeze(traced)(torch.tensor([-1.0, 1.0]))
        tensor([0., 1.])
    """
    freeze = getattr(torch.jit, "freeze", None) or torch.jit._freeze.freeze
    return cast("torch.jit.ScriptModule", freeze(module))


@contextmanager
def restored_torchscript_api() -> Iterator[None]:
    """Put back the ``torch.jit`` names PyTorch 2.16 removed, for third-party code that still calls them.

    OpenVINO's PyTorch frontend calls ``torch.jit.script``, ``trace`` and ``freeze`` itself. Only missing names
    are added, and they are removed on exit, so torch before 2.16 is left untouched.

    Yields:
        Nothing; the three names exist on ``torch.jit`` inside the block.

    Examples:
        >>> with restored_torchscript_api():
        ...     all(hasattr(torch.jit, name) for name in ("script", "trace", "freeze"))
        True
    """
    with _TORCHSCRIPT_API_LOCK:
        added = [name for name in ("script", "trace", "freeze") if not hasattr(torch.jit, name)]
        try:
            for name in added:
                setattr(torch.jit, name, getattr(getattr(torch.jit, f"_{name}"), name))
            yield
        finally:
            for name in added:
                if hasattr(torch.jit, name):
                    delattr(torch.jit, name)


def is_compiling() -> bool:
    """Return whether the current execution is inside a ``torch.compile`` graph.

    PyTorch 2.3 added the public ``torch.compiler.is_compiling`` predicate, so every supported PyTorch (2.5 or
    newer) has it; the Dynamo predicate is a fallback kept from older releases. The
    public name is looked up on every call rather than bound once at import: that keeps
    ``torch._dynamo`` untouched wherever the public predicate exists, and lets a test patch
    either torch predicate to drive the compile-only branches on CPU without a real compile.

    Returns:
        Whether Dynamo is compiling the current code path.

    Examples:
        >>> is_compiling()
        False
    """
    predicate = getattr(torch.compiler, "is_compiling", None)
    return predicate() if predicate is not None else torch._dynamo.is_compiling()


def is_tracing() -> bool:
    """Return whether a ``torch.jit.trace`` (ONNX/TorchScript export) is recording the current call.

    Returns:
        Whether a JIT trace is recording the current code path.

    Examples:
        >>> is_tracing()
        False
    """
    return bool(torch.jit.is_tracing())  # type: ignore[attr-defined,no-untyped-call]


def cuda_autocast_dtype() -> torch.dtype | None:
    """Return the CUDA autocast compute dtype, or ``None`` when CUDA autocast is off.

    Every supported PyTorch (2.5 or newer) takes a device argument in ``is_autocast_enabled`` and has
    ``get_autocast_dtype``; the fallbacks to the device-less call and ``get_autocast_gpu_dtype`` are kept from older
    releases.

    Returns:
        The dtype CUDA autocast casts eligible inputs to, or ``None`` when it is disabled.

    Examples:
        >>> cuda_autocast_dtype() is None
        True
    """
    try:
        enabled = torch.is_autocast_enabled("cuda")
    except TypeError:  # PyTorch 2.2 took no device argument; 2.5 and newer do.
        enabled = torch.is_autocast_enabled()
    if not enabled:
        return None
    get_dtype = getattr(torch, "get_autocast_dtype", None)
    return get_dtype("cuda") if get_dtype is not None else torch.get_autocast_gpu_dtype()
