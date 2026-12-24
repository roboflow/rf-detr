# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Resolution of configuration values: devices, precision support and native optimizer and scheduler callables."""

import functools
import json
from collections.abc import Callable, Sequence
from typing import Any, TypeAlias

import torch
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler, ReduceLROnPlateau


def _detect_device() -> str:
    """Detect the best available device **without** initialising the CUDA runtime.

    ``torch.cuda.is_available()`` creates a CUDA driver context that makes ``_is_in_bad_fork()`` return ``True`` in
    child processes.  This breaks fork-based DDP strategies (e.g. ``ddp_notebook``) in notebook environments.

    We defer to :func:`torch.accelerator.current_accelerator` (PyTorch ≥ 2.6) when available — it queries the driver
    through NVML without creating a primary context.  On older builds we fall back to ``torch.cuda.is_available()``.

    ``check_available=True`` is required: without it ``current_accelerator()`` only reports the *compile-time*
    accelerator, so the default CUDA wheel on a machine without an NVIDIA driver yields ``"cuda"`` and every model build
    crashes with "Found no NVIDIA driver".  The runtime check is NVML-backed and still avoids creating a CUDA context.
    Builds whose ``current_accelerator`` predates the ``check_available`` kwarg get the same runtime verification via
    ``torch.accelerator.is_available``.
    """
    accelerator = getattr(torch, "accelerator", None)
    current_accelerator = getattr(accelerator, "current_accelerator", None)
    if current_accelerator is not None:
        try:
            try:
                accel = current_accelerator(check_available=True)
            except TypeError:
                accel = current_accelerator()
                if accel is not None and accelerator is not None and not accelerator.is_available():
                    accel = None
            if accel is not None:
                return str(accel)
            return "cpu"
        except RuntimeError:
            return "cpu"
    # Fallback for PyTorch 2.5, which has no ``torch.accelerator`` — this DOES create a CUDA driver context.
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


DEVICE: str = _detect_device()


def _cuda_supports_native_bf16(device: torch.device | int | None = None) -> bool:
    """Return whether a CUDA device runs bfloat16 natively rather than through emulation.

    This is the test ``torch.cuda.is_bf16_supported(including_emulation=False)`` applies in PyTorch 2.4+ (compute
    capability 8.0 or newer, and every ROCm device), but for any device instead of only the current one, and on every
    supported PyTorch version. ``torch.cuda.is_bf16_supported()`` itself also counts emulated bfloat16, so it returns
    ``True`` on pre-Ampere GPUs such as the T4 and V100, which have no bfloat16 tensor cores; emulated bfloat16 there
    runs slower than float16 and even float32.

    Args:
        device: CUDA device to check. ``None`` checks the current device.

    Returns:
        ``True`` when CUDA is available and the device supports bfloat16 natively.

    Examples:
        >>> from unittest.mock import patch
        >>> with patch("torch.cuda.is_available", return_value=False):
        ...     _cuda_supports_native_bf16()
        False
    """
    if not torch.cuda.is_available():
        return False
    if torch.version.hip:
        return True
    return torch.cuda.get_device_capability(device)[0] >= 8


def _cuda_training_device_indices(devices: int | str | Sequence[int]) -> list[int]:
    """Return the CUDA device indices a Lightning ``devices`` value trains on.

    Lightning reads ``devices`` as a count (``2``, ``"2"``), explicit indices (``[1]``, ``"0,2"``), or every visible
    device (``"auto"``, ``-1``). ``RFDETR.train(device="cuda:1")`` forwards ``devices=[1]``.

    ``"auto"`` and ``-1`` therefore mean *every* visible device, never some idle subset of them, and the callers read
    that set conservatively — every selected GPU has to qualify. That is deliberate: Lightning gives the whole set to
    the run and precision must be identical across DDP ranks, which one rank cannot decide for another. The cost is
    that a single pre-Ampere GPU anywhere in a mixed host keeps an ``amp_dtype="auto"`` run (and the bf16-only paths
    that follow from it) in fp16; naming the fast GPUs explicitly (``devices=[1]``) is how a caller opts out.

    Indices this host cannot see are dropped, so every returned index is safe to hand to a per-device probe such as
    ``torch.cuda.get_device_capability``: an over-count (``devices=4`` on a two-GPU host) or an out-of-range explicit
    index otherwise reaches that probe and trips a bare internal ``assert`` there, replacing Lightning's own named
    misconfiguration error with an opaque ``AssertionError``.

    The two ways of selecting nothing are left as they fall out — ``devices=0`` reads as the every-visible-device case
    and ``devices=[]`` returns an empty list — because neither reaches here in practice: Lightning rejects both while
    validating its own ``devices`` value, before any precision is resolved. Nothing downstream depends on which way
    they lean, so neither is special-cased.

    Args:
        devices: The ``devices`` value passed to the Lightning ``Trainer``.

    Returns:
        The visible device indices, in the order given. Empty when no requested index is visible, which on a host
        without CUDA is every form.

    Examples:
        >>> from unittest.mock import patch
        >>> with patch("torch.cuda.device_count", return_value=4):
        ...     _cuda_training_device_indices([1]), _cuda_training_device_indices("0,2")
        ([1], [0, 2])
        >>> with patch("torch.cuda.device_count", return_value=2):
        ...     _cuda_training_device_indices(2), _cuda_training_device_indices(4)
        ([0, 1], [0, 1])
    """
    visible = range(torch.cuda.device_count())
    if not isinstance(devices, (int, str)):
        return [int(index) for index in devices if int(index) in visible]
    if isinstance(devices, str):
        devices_name = devices.strip().lower()
        if "," in devices_name:
            return [int(entry) for entry in devices_name.split(",") if entry.strip() and int(entry) in visible]
        devices = int(devices_name) if devices_name.isdigit() else -1
    if devices > 0:
        return [index for index in range(devices) if index in visible]
    return list(visible)


def _cuda_native_bf16_on_devices(devices: int | str | Sequence[int]) -> bool:
    """Return whether every CUDA device a Lightning ``devices`` value trains on runs bfloat16 natively.

    ``amp_dtype="auto"`` trains in bf16 only when this is ``True``. The trainer's precision and the
    ``batch_size="auto"`` probe both take their answer from here, so the probe measures the dtype the run uses.

    Args:
        devices: The ``devices`` value passed to the Lightning ``Trainer``.

    Returns:
        ``True`` when every selected device supports bfloat16 natively. When ``devices`` selects no visible device,
        the current device is checked.

    Examples:
        >>> from unittest.mock import patch
        >>> capability = {0: (8, 0), 1: (7, 5)}
        >>> with (
        ...     patch("torch.cuda.is_available", return_value=True),
        ...     patch("torch.version.hip", None),
        ...     patch("torch.cuda.device_count", return_value=2),
        ...     patch("torch.cuda.get_device_capability", side_effect=lambda index=None: capability[index or 0]),
        ... ):
        ...     _cuda_native_bf16_on_devices([0]), _cuda_native_bf16_on_devices(2)
        (True, False)
    """
    indices: list[int | None] = list(_cuda_training_device_indices(devices)) or [None]
    return all(_cuda_supports_native_bf16(index) for index in indices)


def _cuda_bf16_supported_on_devices(devices: int | str | Sequence[int]) -> bool:
    """Return whether the CUDA devices a Lightning ``devices`` value trains on can run bfloat16 at all.

    This is the wider question ``torch.cuda.is_bf16_supported()`` answers — native bfloat16 *or* emulation — asked for
    the devices a run trains on instead of only the current one. An explicit ``amp_dtype="bf16"`` is honoured on
    emulated bfloat16 (with a warning), so its gate needs this test rather than the stricter
    :func:`_cuda_native_bf16_on_devices`; reading the same device set is what keeps the gate and that warning from
    disagreeing on a mixed-GPU host.

    Only the native half of the question is answered per device. Whether *emulated* bfloat16 is available is left to
    PyTorch's own probe of the current device, because answering it per index means materialising a bfloat16 tensor on
    every selected GPU, creating a CUDA context on each of them in the parent process.

    Args:
        devices: The ``devices`` value passed to the Lightning ``Trainer``.

    Returns:
        ``True`` when bfloat16 is usable on the selected devices, natively or through emulation.

    Examples:
        >>> from unittest.mock import patch
        >>> with (
        ...     patch("torch.cuda.is_available", return_value=True),
        ...     patch("torch.version.hip", None),
        ...     patch("torch.cuda.device_count", return_value=2),
        ...     patch("torch.cuda.get_device_capability", return_value=(7, 5)),
        ...     patch("torch.cuda.is_bf16_supported", return_value=True),
        ... ):
        ...     _cuda_bf16_supported_on_devices([1])
        True
    """
    if not torch.cuda.is_available():
        # Checked here rather than left to the probe below: torch.cuda.is_bf16_supported() reads torch.version.hip
        # before torch.cuda.is_available(), so on a ROCm build with no visible GPU the bare call answers True.
        return False
    return _cuda_native_bf16_on_devices(devices) or torch.cuda.is_bf16_supported()


_OPTIMIZER_MANAGED_KWARGS = {"params", "lr", "weight_decay", "fused"}


def _resolve_native_optimizer(name: str) -> type[Optimizer]:
    """Resolve a bare optimizer short name to a ``torch.optim`` optimizer class.

    Only native ``torch.optim`` optimizers may be selected by short name; the match
    is case-insensitive (``"adamw"`` → ``torch.optim.AdamW``, ``"sgd"`` → ``torch.optim.SGD``).
    Any other optimizer must be given as a full dotted import path or a callable.

    Args:
        name: A bare optimizer name (no dotted import path).

    Returns:
        The matching ``torch.optim`` optimizer class.

    Raises:
        ValueError: If ``name`` is not a native ``torch.optim`` optimizer.

    Examples:
        >>> _resolve_native_optimizer("adamw") is torch.optim.AdamW
        True
    """
    target = name.strip().lower()
    for attribute in dir(torch.optim):
        candidate = getattr(torch.optim, attribute)
        if isinstance(candidate, type) and issubclass(candidate, Optimizer) and attribute.lower() == target:
            return candidate
    raise ValueError(
        f"Unknown native optimizer {name!r}. Short names must name a torch.optim optimizer "
        "(e.g. 'adamw', 'sgd', 'adam'); use a full dotted import path or a callable for anything else."
    )


def _is_managed_optimizer_name(optimizer: object) -> bool:
    """Return whether an optimizer config selects RF-DETR's managed construction.

    Managed mode covers bare ``torch.optim`` short names (e.g. ``"adamw"``, ``"sgd"``);
    RF-DETR injects ``lr`` and a signature-aware ``weight_decay`` there. A dotted import
    path or a callable selects explicit mode, where the optimizer is built only from
    ``optimizer_kwargs`` (or the callable's own bound arguments).

    Args:
        optimizer: The ``TrainConfig.optimizer`` value.

    Returns:
        ``True`` for managed short-name strings, ``False`` for dotted paths and callables.

    Examples:
        >>> _is_managed_optimizer_name("sgd")
        True
        >>> _is_managed_optimizer_name("torch.optim.AdamW")
        False
    """
    return isinstance(optimizer, str) and "." not in optimizer


def _desugar_optimizer_callable(
    optimizer: Callable[..., Optimizer],
) -> tuple[str | None, dict[str, Any] | None, str | None]:
    """Decompose a callable optimizer into a serializable ``(dotted_path, kwargs)`` form.

    Reconstructable callables — an importable top-level class or function, optionally
    wrapped in ``functools.partial`` with JSON-serializable keyword arguments and no
    positional arguments — desugar to a dotted import path plus keyword arguments that
    round-trip through ``training_config.json``.

    Args:
        optimizer: A callable or ``functools.partial`` given as ``TrainConfig.optimizer``.

    Returns:
        ``(dotted_path, kwargs, None)`` when reconstructable, otherwise
        ``(None, None, reason)`` where ``reason`` explains how to make it compatible.
    """
    func: Any = optimizer
    extracted_kwargs: dict[str, Any] = {}
    if isinstance(optimizer, functools.partial):
        if optimizer.args:
            return None, None, "pass every functools.partial argument as a keyword, not positionally"
        func = optimizer.func
        extracted_kwargs = dict(optimizer.keywords or {})

    module = getattr(func, "__module__", None)
    qualname = getattr(func, "__qualname__", None)
    if module is None or qualname is None or "<" in qualname:
        return (
            None,
            None,
            "define the optimizer as an importable top-level class or function (no lambda or nested definition)",
        )

    try:
        json.dumps(extracted_kwargs)
    except (TypeError, ValueError):
        return (
            None,
            None,
            "use only JSON-serializable functools.partial keyword arguments (no tensors, modules, or callables)",
        )

    return f"{module}.{qualname}", extracted_kwargs, None


_MANAGED_SCHEDULER_PRESETS = {"step", "cosine"}


#: Default values used when managed step/cosine scheduler kwargs are omitted.
_MANAGED_SCHEDULER_DEFAULTS: dict[str, int | float] = {"lr_drop": 100, "min_factor": 0.0}


#: Keyword arguments consumed by the managed step/cosine scheduler presets.
_MANAGED_SCHEDULER_KWARGS = frozenset(_MANAGED_SCHEDULER_DEFAULTS)


# ReduceLROnPlateau does not subclass LRScheduler but is a supported explicit scheduler.
SchedulerType: TypeAlias = LRScheduler | ReduceLROnPlateau


def _is_managed_scheduler_name(lr_scheduler: object) -> bool:
    """Return whether an lr_scheduler config selects an RF-DETR managed preset.

    Managed presets are the built-in ``"step"`` and ``"cosine"`` schedules, which own warmup
    and total-step sizing. A dotted import path or a callable instead selects an explicit
    scheduler built from ``lr_scheduler_kwargs`` (or the callable's own bound arguments).

    Args:
        lr_scheduler: The ``TrainConfig.lr_scheduler`` value.

    Returns:
        ``True`` for managed preset short names, ``False`` for dotted paths and callables.

    Examples:
        >>> _is_managed_scheduler_name("cosine")
        True
        >>> _is_managed_scheduler_name("torch.optim.lr_scheduler.StepLR")
        False
    """
    return isinstance(lr_scheduler, str) and lr_scheduler.strip().lower() in _MANAGED_SCHEDULER_PRESETS


def _desugar_scheduler_callable(
    lr_scheduler: Callable[..., SchedulerType],
) -> tuple[str | None, dict[str, Any] | None, str | None]:
    """Decompose a callable lr_scheduler into a serializable ``(dotted_path, kwargs)`` form.

    Reconstructable callables — an importable top-level class or function, optionally wrapped in
    ``functools.partial`` with JSON-serializable keyword arguments and no positional arguments —
    desugar to a dotted import path plus keyword arguments that round-trip through
    ``training_config.json``. The optimizer is supplied at build time, never baked into the callable.

    Args:
        lr_scheduler: A callable or ``functools.partial`` given as ``TrainConfig.lr_scheduler``.

    Returns:
        ``(dotted_path, kwargs, None)`` when reconstructable, otherwise
        ``(None, None, reason)`` where ``reason`` explains how to make it compatible.
    """
    func: Any = lr_scheduler
    extracted_kwargs: dict[str, Any] = {}
    if isinstance(lr_scheduler, functools.partial):
        if lr_scheduler.args:
            return None, None, "pass every functools.partial argument as a keyword, not positionally"
        func = lr_scheduler.func
        extracted_kwargs = dict(lr_scheduler.keywords or {})

    module = getattr(func, "__module__", None)
    qualname = getattr(func, "__qualname__", None)
    if module is None or qualname is None or "<" in qualname:
        return (
            None,
            None,
            "define the lr_scheduler as an importable top-level class or function (no lambda or nested definition)",
        )

    try:
        json.dumps(extracted_kwargs)
    except (TypeError, ValueError):
        return (
            None,
            None,
            "use only JSON-serializable functools.partial keyword arguments (no tensors, modules, or callables)",
        )

    return f"{module}.{qualname}", extracted_kwargs, None
