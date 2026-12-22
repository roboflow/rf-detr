# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------


import functools
import importlib
import json
import os
import warnings
from collections.abc import Callable, Mapping, Sequence
from enum import Enum
from pathlib import Path
from typing import Any, ClassVar, Dict, Literal, Optional, TypeAlias

import torch
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    TypeAdapter,
    ValidationError,
    ValidationInfo,
    field_serializer,
    field_validator,
    model_validator,
)
from pydantic_core import PydanticUndefined
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler, ReduceLROnPlateau

from rfdetr.utilities.shapes import as_pair

EncoderName: TypeAlias = Literal["dinov2_windowed_small", "dinov2_windowed_base", "dinov2_registers_windowed_small"]
#: Dataset layout selectable via ``TrainConfig.dataset_file``. The builder registry that resolves each name lives
#: in ``rfdetr.datasets``; this alias is the single typed source of the accepted names.
DatasetFile: TypeAlias = Literal["coco", "o365", "roboflow", "yolo", "webdataset"]
PathLikeStr: TypeAlias = str | Path
#: Mixed-precision autocast dtype; ``None`` disables autocast (full fp32).
AmpDtype: TypeAlias = Literal["auto", "bf16", "fp16", "fp8"] | None
#: COCO evaluation backend selectable via ``TrainConfig.eval_backend``. The runtime registry that resolves each
#: name lives in ``rfdetr.training.coco_map``; this alias is the single typed source of the accepted names.
CocoEvalBackend: TypeAlias = Literal["hotcoco", "hotcoco_streaming", "faster_coco_eval", "ufcoco", "vernier"]
#: Default ``TrainConfig.amp_dtype``. Any other value counts as an explicit opt-in that outranks the
#: deprecated ``ModelConfig.amp`` toggle (see ``_resolve_amp_dtype``).
_AMP_DTYPE_DEFAULT: AmpDtype = "auto"

__all__ = [
    "AmpDtype",
    "AugmentationBackend",
    "CocoEvalBackend",
    "DatasetFile",
    "ModelConfig",
    "MultiScale",
    "RFDETRBaseConfig",
    "RFDETRLargeDeprecatedConfig",
    "RFDETRNanoConfig",
    "RFDETRSmallConfig",
    "RFDETRMediumConfig",
    "RFDETRLargeConfig",
    "RFDETRSegPreviewConfig",
    "RFDETRSegNanoConfig",
    "RFDETRSegSmallConfig",
    "RFDETRSegMediumConfig",
    "RFDETRSegLargeConfig",
    "RFDETRSegXLargeConfig",
    "RFDETRSeg2XLargeConfig",
    "RFDETRKeypointPreviewConfig",
    "TrainConfig",
    "SegmentationTrainConfig",
    "KeypointTrainConfig",
]

#: Legacy augmentation-backend string aliases, mapped to their current form.
_LEGACY_AUGMENTATION_BACKEND_ALIASES: Dict[str, str] = {
    "gpu": "kornia",
    "tv": "torchvision",
    "albu": "albumentations",
}


#: Import probe per augmentation backend value — the module whose importability decides that backend's availability.
_AUGMENTATION_BACKEND_PROBE_MODULES: Dict[str, str] = {
    "albumentations": "albumentations",
    "kornia": "kornia.augmentation",
    "torchvision": "torchvision.transforms.v2",
}


@functools.lru_cache(maxsize=None)
def _package_importable(module_name: str) -> bool:
    """Return ``True`` when *module_name* can be imported.

    Cached for the process lifetime — package installation state does not change at runtime.

    Args:
        module_name: Dotted module path to probe (e.g. ``"kornia.augmentation"``).

    Returns:
        ``True`` if the import succeeds, ``False`` on ``ImportError``.
    """
    try:
        importlib.import_module(module_name)
        return True
    except ImportError:
        return False


class MultiScale(str, Enum):
    """Multi-scale training mode for ``TrainConfig.multi_scale``.

    ``PER_BATCH`` draws one random scale per batch and applies it in ``RFDETRLightningModule.on_train_batch_start`` by
    interpolating the already collated batch (the dataset resizes every sample to the largest scale). ``PER_SAMPLE``
    draws a scale per sample inside the dataset transforms and collate pads to the batch maximum. ``OFF`` trains at the
    fixed ``ModelConfig.resolution``. Booleans are accepted as input (``True`` is ``PER_BATCH``, the behaviour the old
    ``multi_scale=True`` default had; ``False`` is ``OFF``) but are never stored as such.
    """

    OFF = "off"
    PER_BATCH = "per-batch"
    PER_SAMPLE = "per-sample"

    @classmethod
    def from_value(cls, value: "MultiScale | str | bool") -> "MultiScale":
        """Normalize a member, its string value, or a legacy boolean to a member.

        Examples:
            >>> MultiScale.from_value(True)
            <MultiScale.PER_BATCH: 'per-batch'>
            >>> MultiScale.from_value(False)
            <MultiScale.OFF: 'off'>
            >>> MultiScale.from_value("per-sample")
            <MultiScale.PER_SAMPLE: 'per-sample'>
        """
        if value is True:
            return cls.PER_BATCH
        if value is False:
            return cls.OFF
        return cls(value)


class AugmentationBackend(str, Enum):
    """Concrete augmentation backend selector for ``TrainConfig.augmentation_backend``.

    Only holds directly-usable, concrete backends — ``TV`` (torchvision), ``ALBU`` (Albumentations), and ``KORNIA``.
    ``GPU`` is a Python enum alias for ``KORNIA`` (same value ``"kornia"``): Kornia augmentation always runs on-device
    (GPU), so the two names refer to the same backend; ``GPU`` exists only so legacy ``augmentation_backend="gpu"``
    strings keep resolving correctly.

    ``"cpu"`` and ``"auto"`` are accepted as *input* strings (on ``TrainConfig.augmentation_backend`` and by
    :meth:`from_str`) but are never stored or returned as a member of this enum — they are auto-pick sentinels resolved
    to a concrete member at :meth:`from_str` call time. Resolution stays late (re-checked at dataset-build time against
    whatever is installed in the current environment) rather than baked into ``TrainConfig`` at construction time, so a
    saved config using ``"cpu"``/``"auto"`` remains portable across environments with different optional packages
    installed. Pass a concrete value (``"torchvision"``, ``"albumentations"``, or ``"kornia"``) explicitly to pin the
    backend regardless of environment.
    """

    TV = "torchvision"
    ALBU = "albumentations"
    KORNIA = "kornia"
    GPU = "kornia"  # alias for KORNIA — backward compat name; kornia is always the GPU-side path

    @classmethod
    def from_str(cls, value: str, *, has_cuda: bool = False) -> "AugmentationBackend":
        """Resolve a string to a concrete backend, auto-picking the best installed one.

        Legacy string aliases (``"gpu"``, ``"tv"``, ``"albu"``) are mapped to their current form
        first. ``"cpu"`` auto-picks the best *installed* backend: Albumentations > Kornia >
        torchvision, where Kornia is eligible only when ``has_cuda=True``. ``"auto"`` additionally
        prefers Kornia first when ``has_cuda=True`` and Kornia is installed, then falls back to the
        same priority. Neither ever resolves to Kornia without CUDA, because the Kornia training path
        refuses to run without a CUDA device. The concrete backend ``"cpu"``/``"auto"`` resolve to
        can therefore vary across environments — pass ``"torchvision"`` explicitly to force
        torchvision regardless of what's installed.

        Args:
            value: Backend name string.
            has_cuda: Whether a CUDA device is available. Consulted for ``"cpu"`` and ``"auto"``,
                which only pick Kornia when it is ``True`` — callers that care about CUDA-gated GPU
                selection (e.g. dataset builders) compute this via their own fork-safe CUDA check and
                pass it in; this function does not probe CUDA itself to avoid importing
                device-detection code from other modules.

        Returns:
            Concrete ``AugmentationBackend`` member.

        Raises:
            ValueError: When *value* is not a recognised backend name.

        Examples:
            >>> AugmentationBackend.from_str("torchvision")
            <AugmentationBackend.TV: 'torchvision'>
            >>> AugmentationBackend.from_str("gpu")
            <AugmentationBackend.KORNIA: 'kornia'>
        """
        value = _LEGACY_AUGMENTATION_BACKEND_ALIASES.get(value, value)
        if value in ("cpu", "auto"):
            if value == "auto" and has_cuda and cls.KORNIA._is_available():
                return cls.KORNIA
            if cls.ALBU._is_available():
                return cls.ALBU
            if has_cuda and cls.KORNIA._is_available():
                return cls.KORNIA
            return cls.TV
        try:
            return cls(value)
        except ValueError:
            raise ValueError(
                f"Unknown augmentation_backend {value!r}; expected one of 'cpu', 'auto', 'torchvision', "
                "'albumentations', 'kornia'."
            ) from None

    def _is_available(self) -> bool:
        """Return ``True`` when this backend's package is importable.

        Every backend is probed lazily, on first call rather than at ``import rfdetr`` time. ``ALBU`` and ``KORNIA``
        are optional extras (``pip install 'rfdetr[augment]'``); ``TV`` is a required RF-DETR dependency. Probing all
        three keeps the availability contract consistent and verifies the ``torchvision.transforms.v2`` API RF-DETR
        uses is importable.

        The underlying probe is cached for the process lifetime (see :func:`_package_importable`). Tests that
        need to simulate "not installed" must patch **this method**, never ``_package_importable`` or the import
        machinery beneath it — a real probe result is cached process-wide and would leak into later tests. Patch
        with a plain function so it still binds and receives the member, which is what makes per-backend
        simulation possible::

            patch.object(AugmentationBackend, "_is_available", lambda self: self is not AugmentationBackend.KORNIA)

        Returns:
            ``True`` if this backend can be used in the current environment.
        """
        return _package_importable(_AUGMENTATION_BACKEND_PROBE_MODULES[self.value])


class PretrainWeightsCompatibilityWarning(UserWarning):
    """Warning emitted when ``ModelConfig`` overrides are likely to prevent the variant's published pretrained weights
    from loading into the model — leaving large portions of the model randomly initialized and typically producing much
    lower accuracy."""


def _detect_device() -> str:
    """Detect the best available device **without** initialising the CUDA runtime.

    ``torch.cuda.is_available()`` creates a CUDA driver context that makes ``_is_in_bad_fork()`` return ``True`` in
    child processes.  This breaks fork-based DDP strategies (e.g. ``ddp_notebook``) in notebook environments.

    We defer to :func:`torch.accelerator.current_accelerator` (PyTorch ≥ 2.4) when available — it queries the driver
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
    # Fallback for PyTorch < 2.4 — this DOES create a CUDA driver context.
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


class BaseConfig(BaseModel):
    """Base configuration class that validates input parameters against the defined model schema.

    If any unknown fields are provided, a ValueError is raised listing the unknown and available parameters.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid", validate_assignment=True)

    @model_validator(mode="before")
    @classmethod
    def catch_typo_kwargs(cls, values: Any) -> Any:
        if not isinstance(values, Mapping):
            return values
        if cls.model_config.get("extra") != "forbid":
            return values
        allowed_params = set(cls.model_fields.keys())
        provided_params = set(values)
        unknown_params = provided_params - allowed_params
        if unknown_params:
            unknown_params_list = ", ".join(f"'{param}'" for param in sorted(unknown_params))
            allowed_params_list = ", ".join(sorted(allowed_params))
            raise ValueError(
                f"Unknown parameter(s): {unknown_params_list}. Available parameter(s): {allowed_params_list}."
            )
        return values

    def __setattr__(self, name: str, value: Any) -> None:
        if name.startswith("_") or name in type(self).model_fields:
            super().__setattr__(name, value)
            return
        raise ValueError(f"Unknown attribute: '{name}'.")


#: Pydantic's lax ``int`` parsing, the conversion a ``resolution`` declared as ``int`` received up to v1.13.
_LEGACY_RESOLUTION_ADAPTER: TypeAdapter[int] = TypeAdapter(int)


def _coerce_legacy_resolution(value: Any) -> Any:
    """Convert an integral ``float`` or a numeric string resolution to an ``int``, warning that this is deprecated.

    Up to v1.13 ``resolution`` was declared as ``int``, so Pydantic turned ``384.0`` and ``"384"`` into ``384``. That
    conversion is kept until v1.17.0 with a ``FutureWarning``. Any other value, including a ``bool``, a non-integral
    ``float`` and a string that is not an integer, is returned unchanged for the strict parsing that follows.

    Args:
        value: The raw resolution supplied to the config.

    Returns:
        The side length as an ``int`` for a convertible ``float`` or string, else *value* unchanged.

    Examples:
        >>> import warnings
        >>> with warnings.catch_warnings():
        ...     warnings.simplefilter("ignore", FutureWarning)
        ...     _coerce_legacy_resolution(384.0), _coerce_legacy_resolution("384")
        (384, 384)
        >>> _coerce_legacy_resolution(384.5), _coerce_legacy_resolution(True), _coerce_legacy_resolution((320, 448))
        (384.5, True, (320, 448))
    """
    if not isinstance(value, (float, str)):
        return value
    try:
        side = _LEGACY_RESOLUTION_ADAPTER.validate_python(value)
    except ValidationError:
        return value
    # stacklevel=2 points into Pydantic internals; unavoidable with @field_validator in Pydantic v2.
    warnings.warn(
        f"resolution={value!r} is a {type(value).__name__}. Passing a float or a string resolution is deprecated since "
        f"v1.14.0 and will raise an error in v1.17.0. Pass an int ({side}) or a (height, width) pair of ints instead.",
        FutureWarning,
        stacklevel=2,
    )
    return side


class ModelConfig(BaseConfig):
    """Core architecture configuration for RF-DETR models.

    Concrete subclasses (e.g. ``RFDETRBaseConfig``, ``RFDETRLargeConfig``) must supply every field
    that has no default; direct instantiation of ``ModelConfig`` is unsupported.

    Attributes:
        encoder: Vision-transformer backbone identifier. Must be provided by concrete subclass.
        out_feature_indexes: Encoder layer indices whose feature maps are forwarded to the decoder.
            Must be provided by concrete subclass.
        dec_layers: Number of transformer decoder layers. Must be provided by concrete subclass.
        projector_scale: Feature-pyramid levels fed to the decoder cross-attention (subset of
            ``["P3", "P4", "P5"]``). Must be provided by concrete subclass.
        hidden_dim: Width of the decoder hidden state. Must be provided by concrete subclass.
        patch_size: ViT patch size used by the backbone. Must be provided by concrete subclass.
        num_windows: Number of windowed-attention windows in the backbone. Must be provided by
            concrete subclass.
        sa_nheads: Number of heads in decoder self-attention. Must be provided by concrete
            subclass.
        ca_nheads: Number of heads in decoder cross-attention. Must be provided by concrete
            subclass.
        dec_n_points: Deformable attention points per head per level in the decoder. Must be
            provided by concrete subclass.
        dim_feedforward: Hidden width of the decoder feed-forward layers. Defaults to ``2048``.
        resolution: Input resolution in pixels: a side length for a square input, or ``(height, width)``. Each
            side of a ``(height, width)`` pair must be divisible by ``patch_size * num_windows``. A pair with equal
            sides is stored as a single side length. A ``float`` with an integral value (``384.0``) or a numeric
            string (``"384"``) is converted to an ``int`` with a ``FutureWarning``: this is deprecated since v1.14.0
            and raises from v1.17.0. A ``bool`` is never a size and raises. Must be provided by concrete subclass.
        positional_encoding_size: Size (in patches) of the backbone's positional-embedding grid: a side length for
            a square grid, or ``(height, width)``. Must be provided by concrete subclass.
        num_queries: Number of object queries used during inference (and per group during
            training). Defaults to ``300``.
        num_classes: Number of output classes (background-free). Defaults to ``90`` (COCO).
        group_detr: Number of duplicate query groups used during training for GroupPose-style
            convergence acceleration. ``num_queries * group_detr`` predictions are produced in
            training mode; ``num_queries`` in eval mode. ``num_queries`` must be divisible by
            ``group_detr``. Defaults to ``13``.
        amp: Deprecated, removal in v1.14: use ``TrainConfig.amp_dtype=None`` instead. Enable
            automatic mixed precision (bfloat16/float16). Defaults to ``True``. An explicit
            ``TrainConfig.amp_dtype`` always overrides this field; it is only consulted when
            ``amp_dtype`` is left at its default and this field is set to ``False``.
        compile: Compile the model and matcher L1 box cost with ``torch.compile`` on CUDA.
            Under BF16/FP16 AMP the compiled cost serves the decoder (and auxiliary) layers;
            encoder-stage matching stays on the eager ``torch.cdist`` path because its predicted
            boxes are emitted in the reduced precision while targets stay float32. For detection
            models with ``TrainConfig.multi_scale=False`` (and the defaults
            ``TrainConfig.square_resize_div_64=True`` and ``cuda_graphs=False``) the model is compiled
            for the fixed training batch shape (a validation batch of another shape, such as a partial
            final batch or a different ``TrainConfig.eval_batch_size``, recompiles once) and the default
            IA-BCE detection losses run layer-batched in one compiled function. Target packing and
            assignment stay eager, and every other configuration, including segmentation and keypoint
            models, keeps its dynamic model compile and eager per-layer losses. Detection training on one BF16
            CUDA device with ``TrainConfig.use_ema=True`` also runs gradient clipping, AdamW and the EMA update
            as one Triton pass; the advanced training guide lists the exact conditions. Defaults to ``False``.
        full_step_cuda_graph: Compile and capture a full single-GPU detection training update, including per-exit
            assignment, losses, backward, AdamW and optional EMA. Requires fixed shapes, one image batch per optimizer
            step and an ordinary CUDA precision plugin. The first batch of each shape warms up as a real update.
            Defaults to ``False``.
        cuda_graphs: Capture and replay the single-GPU detection training forward with CUDA
            graphs. Removes kernel-launch gaps, so it pays at small batch sizes; at large batch
            sizes it matches eager and ``compile`` is the better lever. Combined with
            ``compile=True`` the replay is delegated to Inductor's CUDA graph trees, which
            stacks both gains at small batch sizes and matches plain compilation at large
            ones. With ``amp_dtype="fp8"`` and ``compile=False``, uses Transformer Engine's
            FP8-aware capture instead, requiring fixed resolution and no gradient accumulation.
            Combining FP8 with both flags stays compile-only. Defaults to ``False``.
        pretrain_weights: Path or URL to pretrained checkpoint. ``None`` trains from scratch.
        device: Target device string (e.g. ``"cuda"``, ``"cpu"``). Auto-detected if not set.
        gradient_checkpointing: Trade compute for memory by checkpointing activations. Defaults
            to ``False``.
    """

    encoder: EncoderName
    out_feature_indexes: list[int]
    dec_layers: int
    two_stage: bool = True
    projector_scale: list[Literal["P3", "P4", "P5"]]
    hidden_dim: int
    patch_size: int
    num_windows: int
    sa_nheads: int
    ca_nheads: int
    dec_n_points: int
    dim_feedforward: int = Field(default=2048, ge=1)
    num_queries: int = 300
    # ModelConfig is the sole owner of `num_select` for PTL/inference; it is read via `_namespace_from_configs`.
    num_select: int = 300
    postprocess_trace_alpha: float = Field(default=0.2, ge=0.0)
    bbox_reparam: bool = True
    lite_refpoint_refine: bool = True
    layer_norm: bool = True
    # Deprecated: use TrainConfig.amp_dtype=None instead (see _resolve_amp_dtype). Removal in v1.14.
    amp: bool = True
    num_channels: int = Field(default=3, ge=1)
    num_classes: int = 90
    pretrain_weights: PathLikeStr | None = None
    # torch.device values are accepted at validation time and normalized to string.
    device: str = DEVICE
    resolution: int | tuple[int, int]
    group_detr: int = 13
    gradient_checkpointing: bool = False
    compile: bool = False
    cuda_graphs: bool = False
    full_step_cuda_graph: bool = False
    fused_optimizer: bool = True
    positional_encoding_size: int | tuple[int, int]
    ia_bce_loss: bool = True
    segmentation_head: bool = False
    use_grouppose_keypoints: bool = False
    keypoint_cross_attn: bool = True
    inter_instance_kp_attn: bool = False
    grouppose_keypoint_dim_downscale: int = 1
    dual_projector: bool = False
    dual_projector_kp_only: bool = False
    num_keypoints_per_class: list[int] = Field(default_factory=list)
    num_decoder_registers: int = 0
    mask_downsample_ratio: int = 4
    backbone_lora: bool = False
    freeze_encoder: bool = False
    license: str = "Apache-2.0"
    model_name: str | None = Field(
        default=None,
        description=(
            'Name of the model class stored in training checkpoints (e.g. ``"RFDETRLarge"``). '
            "Set automatically by ``RFDETR.train()`` before saving. "
            "Used by ``RFDETR.from_checkpoint()`` to resolve the correct subclass directly "
            "without inspecting ``pretrain_weights``."
        ),
    )

    @field_validator("patch_size", "num_windows")
    @classmethod
    def _require_positive_block_dimension(cls, value: int, info: ValidationInfo) -> int:
        """Reject a patch size or window count below one, which the resolution checks divide by.

        Args:
            value: The supplied patch size or windows per side.
            info: Pydantic's validation context, naming the field.

        Returns:
            The unchanged value.

        Raises:
            ValueError: If the value is below one.

        Examples:
            >>> RFDETRNanoConfig(num_windows=1, pretrain_weights=None).num_windows
            1
        """
        if value < 1:
            raise ValueError(f"{info.field_name} must be a positive integer, got {value}.")
        return value

    @field_validator("resolution", mode="before")
    @classmethod
    def _parse_resolution(cls, value: Any) -> int | tuple[int, int]:
        """Parse a resolution before Pydantic can coerce its sides.

        Args:
            value: The raw resolution supplied to the config.

        Returns:
            A side length or a pair of side lengths for window divisibility validation.

        Raises:
            ValueError: If the resolution does not contain positive integer side lengths in a supported form.

        Examples:
            >>> RFDETRNanoConfig._parse_resolution([320, 448])
            (320, 448)
        """
        value = _coerce_legacy_resolution(value)
        height, width = as_pair(value)
        return height if isinstance(value, int) else (height, width)

    @model_validator(mode="after")
    def _validate_pair_resolution(self) -> "ModelConfig":
        """Validate window divisibility for pairs and store square pairs as a side length.

        The backbone splits the input into ``num_windows`` x ``num_windows`` windows of whole patches, so each side must
        be divisible by ``patch_size * num_windows``. An ``int`` resolution is not checked here: it keeps being checked
        where the model is built and run.
        """
        if isinstance(self.resolution, int):
            return self

        block_size = self.patch_size * self.num_windows
        height, width = self.resolution
        if height % block_size != 0 or width % block_size != 0:
            raise ValueError(
                f"resolution={self.resolution} must have a positive height and width that are both divisible by "
                f"patch_size ({self.patch_size}) * num_windows ({self.num_windows}) = {block_size}."
            )
        if height == width:
            # The pair has already been validated. Assigning through Pydantic here would rerun model validators.
            object.__setattr__(self, "resolution", height)
        return self

    @model_validator(mode="after")
    def _sync_pe_with_resolution(self) -> "ModelConfig":
        """Keep a derived positional grid in sync when resolution is set or reassigned.

        When a user provides a custom ``resolution`` at construction time (e.g., ``RFDETRLarge(resolution=640)``),
        ``positional_encoding_size`` is updated proportionally, provided the class-default PE is formula-derived
        (``default_pe == default_resolution // patch_size``). For those classes, a non-positive ``int`` resolution
        raises ``ValueError`` at config construction when ``positional_encoding_size`` is derived automatically.

        Configs with a pretrained-specific PE (e.g., ``RFDETRBaseConfig`` with ``positional_encoding_size=37`` for
        DINOv2's native 518 px grid, while ``resolution=560``) are left unchanged.

        A ``(height, width)`` resolution gives a ``(height, width)`` grid; a square one keeps the ``int`` form.
        """
        if "resolution" not in self.model_fields_set or "positional_encoding_size" in self.model_fields_set:
            return self

        cls = type(self)
        default_resolution = cls.model_fields["resolution"].default
        default_pe = cls.model_fields["positional_encoding_size"].default
        default_patch_size = cls.model_fields["patch_size"].default

        # Skip when any relevant default is not a concrete integer (abstract base
        # class fields have no defaults; required fields use PydanticUndefined,
        # not int).
        if (
            not isinstance(default_resolution, int)
            or not isinstance(default_pe, int)
            or not isinstance(default_patch_size, int)
        ):
            return self

        # Only update PE when the class default is formula-derived from the class
        # default resolution and patch size.
        if default_pe == default_resolution // default_patch_size:
            height, width = as_pair(self.resolution)
            pe_height, pe_width = height // self.patch_size, width // self.patch_size
            # A normal assignment would mark the derived grid as explicit and freeze it on later resolution changes.
            grid = pe_height if pe_height == pe_width else (pe_height, pe_width)
            object.__setattr__(self, "positional_encoding_size", grid)

        return self

    @model_validator(mode="after")
    def _warn_pretrain_compatibility(self) -> "ModelConfig":
        """Warn when overrides are likely to prevent published pretrained weights from loading.

        Three cases:

        1. ``pretrain_weights`` was explicitly set to ``None`` and the variant
           has a non-``None`` default → warn that the model is being initialised from scratch.
        2. ``pretrain_weights`` was explicitly set to a non-``None`` custom path
           → suppress the architecture-override check (we cannot know the architecture stored in a user-supplied
           checkpoint at config time). The load-time partial-load detector in
           :func:`rfdetr.models.weights.load_pretrain_weights` covers this case by inspecting the checkpoint contents
           directly.
        3. ``pretrain_weights`` is the variant's published default → check
           architecture-affecting fields against the variant defaults and emit a single consolidated warning listing
           every load-breaking override.

        The warning class is :class:`PretrainWeightsCompatibilityWarning` (a :class:`UserWarning` subclass), silenceable
        via the standard ``warnings.filterwarnings`` machinery.
        """
        cls = type(self)
        fields_set = self.model_fields_set
        pretrain_user_set = "pretrain_weights" in fields_set

        if pretrain_user_set and self.pretrain_weights is None:
            default_pretrain = cls.model_fields["pretrain_weights"].default
            if default_pretrain is not PydanticUndefined and default_pretrain is not None:
                warnings.warn(
                    f"{cls.__name__} was instantiated with pretrain_weights=None. "
                    f"The model will be initialised from scratch, which typically "
                    f"produces lower accuracy than fine-tuning from the published "
                    f"checkpoint ({default_pretrain!r}).",
                    PretrainWeightsCompatibilityWarning,
                    stacklevel=2,
                )
            return self

        if pretrain_user_set and self.pretrain_weights is not None:
            # Custom checkpoint: architecture overrides may match what the
            # checkpoint was trained with.  Defer to the load-time partial-load
            # detector which can read the file.
            # Exception: when the user explicitly passes the variant's own
            # published-default path string (e.g. ``"rf-detr-nano.pth"``), it
            # IS the published checkpoint — treat it as case 3 so architecture-
            # override checks still apply.  Compare after expand_path so bare
            # filenames resolve to the same cache-dir path as self.pretrain_weights.
            _default_pretrain = cls.model_fields["pretrain_weights"].default
            if _default_pretrain is not None and _default_pretrain is not PydanticUndefined:
                _expanded_default = cls.expand_path(_default_pretrain)
                if self.pretrain_weights != _expanded_default:
                    return self
                # Falls through to case-3 when the user passed the exact variant default.
            else:
                return self

        # `pretrain_weights` is the variant's published default — check
        # architecture overrides against the class defaults.
        # Skip entirely when this variant has no published checkpoint (default
        # is None/PydanticUndefined); warning would reference "(None)" which is
        # misleading and confusing for users of the abstract base config.
        _class_default_pretrain = cls.model_fields["pretrain_weights"].default
        if _class_default_pretrain is None or _class_default_pretrain is PydanticUndefined:
            return self

        overrides: list[tuple[str, Any, Any]] = []

        # Fields that, when explicitly overridden to any value other than the
        # variant default, prevent the published checkpoint from loading cleanly.
        # Includes major architecture knobs, "less obvious" knobs (bbox_reparam,
        # lite_refpoint_refine, layer_norm, two_stage), defense-in-depth for
        # fields that currently raise hard errors (patch_size, segmentation_head).
        breaking_fields: tuple[str, ...] = (
            "encoder",
            "hidden_dim",
            "dec_layers",
            "num_windows",
            "sa_nheads",
            "ca_nheads",
            "dec_n_points",
            "dim_feedforward",
            "out_feature_indexes",
            "projector_scale",
            "bbox_reparam",
            "lite_refpoint_refine",
            "layer_norm",
            "two_stage",
            "patch_size",
            "segmentation_head",
        )
        # Fields where only an *increase* above the variant default is load-breaking:
        # group_detr adds groups whose shape differs — decrease is fine. num_queries is not listed: the loader pads
        # a larger value with freshly initialised slots and warns itself (see load_pretrain_weights).
        breaking_on_increase: tuple[str, ...] = ("group_detr",)

        for name in breaking_fields:
            if name not in fields_set:
                continue
            field_info = cls.model_fields.get(name)
            if field_info is None or field_info.is_required():
                continue
            default = field_info.default
            if default is PydanticUndefined:
                continue
            current = getattr(self, name)
            if current != default:
                overrides.append((name, current, default))

        for name in breaking_on_increase:
            if name not in fields_set:
                continue
            field_info = cls.model_fields.get(name)
            if field_info is None or field_info.is_required():
                continue
            default = field_info.default
            if default is PydanticUndefined or not isinstance(default, int):
                continue
            current = getattr(self, name)
            if isinstance(current, int) and current > default:
                overrides.append((name, current, default))

        # ``mask_downsample_ratio`` only affects segmentation models — skip on
        # detector-only variants to avoid a misleading "weights won't load" warning.
        if "mask_downsample_ratio" in fields_set and self.segmentation_head:
            _mdr_info = cls.model_fields.get("mask_downsample_ratio")
            if _mdr_info is not None and not _mdr_info.is_required():
                _mdr_default = _mdr_info.default
                if _mdr_default is not PydanticUndefined:
                    _mdr_current = self.mask_downsample_ratio
                    if _mdr_current != _mdr_default:
                        overrides.append(("mask_downsample_ratio", _mdr_current, _mdr_default))

        if overrides:
            default_pretrain = cls.model_fields["pretrain_weights"].default
            lines = "\n".join(
                f"  {name}: {current!r} (variant default: {default!r})" for name, current, default in overrides
            )
            warnings.warn(
                f"{cls.__name__} was instantiated with overrides that differ from the variant "
                f"defaults in ways that prevent the published pretrained weights "
                f"({default_pretrain!r}) from loading correctly:\n"
                f"{lines}\n"
                "Loading the checkpoint with this configuration either fails or leaves significant "
                "portions of the model randomly initialised, which typically produces lower accuracy. "
                "To suppress this warning: revert the override(s), pick a variant whose defaults "
                "match, or pass pretrain_weights=None to acknowledge that you intend to train "
                "from scratch.",
                PretrainWeightsCompatibilityWarning,
                stacklevel=2,
            )

        return self

    @field_validator("pretrain_weights", mode="before")
    @classmethod
    def expand_path(cls, v: PathLikeStr | None) -> str | None:
        """Expand and resolve the pretrain_weights path.

        Bare filenames (no directory component, e.g. ``rf-detr-base.pth``) are resolved to the model cache directory so
        weights land in a stable, user-configurable location instead of CWD. The location follows the resolution order
        documented on :func:`rfdetr.assets.model_weights.get_model_cache_dir` (``RF_HOME`` and ``ROBOFLOW_HOME`` first,
        then the XDG cache directory, with an existing ``~/.roboflow/models`` kept only while the XDG one is absent).

        Paths that already contain a directory separator (e.g. ``~/models/x.pth``, ``/abs/path/x.pth``,
        ``models/x.pth``) are normalised with ``os.path.realpath`` as before.
        """
        if v is None:
            return v
        expanded = os.path.expanduser(os.fspath(v))
        if not os.path.dirname(expanded):
            # Bare filename → use model cache dir so weights don't land in CWD.
            from rfdetr.assets.model_weights import get_model_cache_dir

            return os.path.join(get_model_cache_dir(), expanded)
        return os.path.realpath(expanded)

    @field_validator("device", mode="before")
    @classmethod
    def _normalize_device(cls, v: Any) -> str:
        """Normalize supported device inputs to a canonical torch-style string.

        Args:
            v: Device specifier provided by callers. Supported values are
                ``str`` (for example ``"cpu"``, ``"cuda"``, ``"cuda:1"``) and ``torch.device``.

        Returns:
            Canonical string form of the parsed device (for example ``"cuda:1"``).

        Raises:
            ValueError: If a string value cannot be parsed as a valid torch device.
            ValueError: If ``v`` is not a string or ``torch.device``.
        """
        if isinstance(v, torch.device):
            return str(v)
        if isinstance(v, str):
            try:
                return str(torch.device(v))
            except (TypeError, ValueError, RuntimeError) as exc:
                raise ValueError(f"Invalid device specifier: {v!r}.") from exc
        raise ValueError("device must be a string or torch.device.")


class RFDETRBaseConfig(ModelConfig):
    """The configuration for an RF-DETR Base model."""

    encoder: EncoderName = "dinov2_windowed_small"
    hidden_dim: int = 256
    patch_size: int = 14
    num_windows: int = 4
    dec_layers: int = 3
    sa_nheads: int = 8
    ca_nheads: int = 16
    dec_n_points: int = 2
    num_queries: int = 300
    num_select: int = 300
    projector_scale: list[Literal["P3", "P4", "P5"]] = ["P4"]
    out_feature_indexes: list[int] = [2, 5, 8, 11]
    pretrain_weights: PathLikeStr | None = "rf-detr-base.pth"
    resolution: int | tuple[int, int] = 560
    positional_encoding_size: int | tuple[int, int] = 37


class RFDETRLargeDeprecatedConfig(RFDETRBaseConfig):
    """The configuration for an RF-DETR Large model."""

    encoder: EncoderName = "dinov2_windowed_base"
    hidden_dim: int = 384
    sa_nheads: int = 12
    ca_nheads: int = 24
    dec_n_points: int = 4
    projector_scale: list[Literal["P3", "P4", "P5"]] = ["P3", "P5"]
    pretrain_weights: PathLikeStr | None = "rf-detr-large.pth"


class RFDETRNanoConfig(RFDETRBaseConfig):
    """The configuration for an RF-DETR Nano model."""

    out_feature_indexes: list[int] = [3, 6, 9, 12]
    num_windows: int = 2
    dec_layers: int = 2
    patch_size: int = 16
    resolution: int | tuple[int, int] = 384
    positional_encoding_size: int | tuple[int, int] = 24
    pretrain_weights: PathLikeStr | None = "rf-detr-nano.pth"


class RFDETRSmallConfig(RFDETRBaseConfig):
    """The configuration for an RF-DETR Small model."""

    out_feature_indexes: list[int] = [3, 6, 9, 12]
    num_windows: int = 2
    dec_layers: int = 3
    patch_size: int = 16
    resolution: int | tuple[int, int] = 512
    positional_encoding_size: int | tuple[int, int] = 32
    pretrain_weights: PathLikeStr | None = "rf-detr-small.pth"


class RFDETRMediumConfig(RFDETRBaseConfig):
    """The configuration for an RF-DETR Medium model."""

    out_feature_indexes: list[int] = [3, 6, 9, 12]
    num_windows: int = 2
    dec_layers: int = 4
    patch_size: int = 16
    resolution: int | tuple[int, int] = 576
    positional_encoding_size: int | tuple[int, int] = 36
    pretrain_weights: PathLikeStr | None = "rf-detr-medium.pth"


# res 704, ps 16, 2 windows, 4 dec layers, 300 queries, ViT-S basis
class RFDETRLargeConfig(ModelConfig):
    """Configuration for the RF-DETR Large model variant."""

    encoder: Literal["dinov2_windowed_small"] = "dinov2_windowed_small"
    hidden_dim: int = 256
    dec_layers: int = 4
    sa_nheads: int = 8
    ca_nheads: int = 16
    dec_n_points: int = 2
    num_windows: int = 2
    patch_size: int = 16
    projector_scale: list[Literal["P3", "P4", "P5"]] = ["P4"]
    out_feature_indexes: list[int] = [3, 6, 9, 12]
    num_classes: int = 90
    positional_encoding_size: int | tuple[int, int] = 704 // 16
    pretrain_weights: PathLikeStr | None = "rf-detr-large-2026.pth"
    resolution: int | tuple[int, int] = 704
    # Explicit so populate_args and _build_args_from_configs agree.
    # ModelConfig does not define these fields; without them the legacy path
    # picks up populate_args defaults (num_select=100) while the PTL path falls
    # back to TrainConfig.num_select (300), causing a postprocess mismatch.
    num_queries: int = 300
    num_select: int = 300


class RFDETRSegPreviewConfig(RFDETRBaseConfig):
    """Configuration for the RF-DETR Segmentation Preview model."""

    segmentation_head: bool = True
    out_feature_indexes: list[int] = [3, 6, 9, 12]
    num_windows: int = 2
    dec_layers: int = 4
    patch_size: int = 12
    resolution: int | tuple[int, int] = 432
    positional_encoding_size: int | tuple[int, int] = 36
    num_queries: int = 200
    num_select: int = 200
    pretrain_weights: PathLikeStr | None = "rf-detr-seg-preview.pt"
    num_classes: int = 90


class RFDETRSegNanoConfig(RFDETRBaseConfig):
    """Configuration for the RF-DETR Segmentation Nano model variant."""

    segmentation_head: bool = True
    out_feature_indexes: list[int] = [3, 6, 9, 12]
    num_windows: int = 1
    dec_layers: int = 4
    patch_size: int = 12
    resolution: int | tuple[int, int] = 312
    positional_encoding_size: int | tuple[int, int] = 312 // 12
    num_queries: int = 100
    num_select: int = 100
    pretrain_weights: PathLikeStr | None = "rf-detr-seg-nano.pt"
    num_classes: int = 90


class RFDETRSegSmallConfig(RFDETRBaseConfig):
    """Configuration for the RF-DETR Segmentation Small model variant."""

    segmentation_head: bool = True
    out_feature_indexes: list[int] = [3, 6, 9, 12]
    num_windows: int = 2
    dec_layers: int = 4
    patch_size: int = 12
    resolution: int | tuple[int, int] = 384
    positional_encoding_size: int | tuple[int, int] = 384 // 12
    num_queries: int = 100
    num_select: int = 100
    pretrain_weights: PathLikeStr | None = "rf-detr-seg-small.pt"
    num_classes: int = 90


class RFDETRSegMediumConfig(RFDETRBaseConfig):
    """Configuration for the RF-DETR Segmentation Medium model variant."""

    segmentation_head: bool = True
    out_feature_indexes: list[int] = [3, 6, 9, 12]
    num_windows: int = 2
    dec_layers: int = 5
    patch_size: int = 12
    resolution: int | tuple[int, int] = 432
    positional_encoding_size: int | tuple[int, int] = 432 // 12
    num_queries: int = 200
    num_select: int = 200
    pretrain_weights: PathLikeStr | None = "rf-detr-seg-medium.pt"
    num_classes: int = 90


class RFDETRSegLargeConfig(RFDETRBaseConfig):
    """Configuration for the RF-DETR Segmentation Large model variant."""

    segmentation_head: bool = True
    out_feature_indexes: list[int] = [3, 6, 9, 12]
    num_windows: int = 2
    dec_layers: int = 5
    patch_size: int = 12
    resolution: int | tuple[int, int] = 504
    positional_encoding_size: int | tuple[int, int] = 504 // 12
    num_queries: int = 200
    num_select: int = 200
    pretrain_weights: PathLikeStr | None = "rf-detr-seg-large.pt"
    num_classes: int = 90


class RFDETRSegXLargeConfig(RFDETRBaseConfig):
    """Configuration for the RF-DETR Segmentation XLarge model variant."""

    segmentation_head: bool = True
    out_feature_indexes: list[int] = [3, 6, 9, 12]
    num_windows: int = 2
    dec_layers: int = 6
    patch_size: int = 12
    resolution: int | tuple[int, int] = 624
    positional_encoding_size: int | tuple[int, int] = 624 // 12
    num_queries: int = 300
    num_select: int = 300
    pretrain_weights: PathLikeStr | None = "rf-detr-seg-xlarge.pt"
    num_classes: int = 90


class RFDETRSeg2XLargeConfig(RFDETRBaseConfig):
    """Configuration for the RF-DETR Segmentation 2XLarge model variant."""

    segmentation_head: bool = True
    out_feature_indexes: list[int] = [3, 6, 9, 12]
    num_windows: int = 2
    dec_layers: int = 6
    patch_size: int = 12
    resolution: int | tuple[int, int] = 768
    positional_encoding_size: int | tuple[int, int] = 768 // 12
    num_queries: int = 300
    num_select: int = 300
    pretrain_weights: PathLikeStr | None = "rf-detr-seg-xxlarge.pt"
    num_classes: int = 90


class RFDETRKeypointPreviewConfig(RFDETRBaseConfig):
    """Configuration for the preview keypoint model."""

    use_grouppose_keypoints: bool = True
    dual_projector: bool = True
    dual_projector_kp_only: bool = True
    num_keypoints_per_class: list[int] = [17]
    keypoint_cross_attn: bool = True
    inter_instance_kp_attn: bool = False
    grouppose_keypoint_dim_downscale: int = 1
    out_feature_indexes: list[int] = [3, 6, 9, 12]
    num_windows: int = 2
    dec_layers: int = 4
    patch_size: int = 12
    resolution: int | tuple[int, int] = 576
    positional_encoding_size: int | tuple[int, int] = 576 // 12
    num_queries: int = 100
    num_select: int = 100
    pretrain_weights: PathLikeStr | None = "rf-detr-keypoint-preview-xlarge.pth"
    num_classes: int = 90


class TrainConfig(BaseConfig):
    """Training hyperparameters and auto-batching configuration.

    Notes:
        * ``auto_batch_target_effective`` is interpreted as the **global**
          effective batch size target. In multi-GPU / multi-node runs the auto-batch resolver derives a per-device
          target by dividing this value across ``devices * num_nodes`` before selecting ``grad_accum_steps``.
    """

    # extra="forbid" arms BaseConfig.catch_typo_kwargs so typo'd train() kwargs (e.g. ``epoch`` instead of
    # ``epochs``) raise with a helpful message instead of being silently ignored.  Legacy kwargs handled by
    # RFDETR.train() (resolution/device/callbacks/start_epoch/do_benchmark) are popped before construction.
    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid", validate_assignment=True)

    lr: float = 1e-4
    lr_encoder: float = 1.5e-4
    batch_size: int | Literal["auto"] = 4
    # Gradient accumulation is an explicit opt-in, not a silent default: max out batch_size for the GPU first
    # and raise this only when memory forces a smaller physical batch. Defaulting to 1 (was 4) drops the
    # default effective batch from 16 to 4 — a training-semantics change, see CHANGELOG. Runs with
    # batch_size="auto" are unaffected: the auto-batch probe overwrites this field (see RFDETR.train).
    grad_accum_steps: int = 1
    # Batch size for the validation, test and predict dataloaders. None (the default) inherits the resolved
    # train batch size, i.e. exactly the pre-existing behavior. Evaluation runs under no_grad, so it avoids
    # autograd activation storage, but in-fit validation still shares device memory with the model and optimizer
    # state and needs memory for its own forward outputs. A train batch_size lowered to fit an optimizer step can
    # therefore still unnecessarily shrink eval batches. The `eval_` prefix (not `val_`) matches the other
    # evaluation-side knobs here (eval_base_model, eval_max_dets, eval_interval, eval_masks_head_resolution)
    # and reflects that this governs all three eval loaders, not validation alone. Unlike batch_size it
    # accepts no "auto": it is never probed, and an explicit value stays usable even when batch_size="auto"
    # has not been resolved.
    eval_batch_size: int | None = None
    # Pad every training image's targets to this many rows so the loss keeps one shape across batches. XLA keys
    # its compiled graph on shapes, and the detection loss is shaped by the ground-truth box count, so on TPU an
    # unpadded run recompiles whenever a batch presents a new per-image box-count tuple. ``None`` keeps the
    # variable-length path, which is what CUDA wants. Composes with ``pack_targets``: padding runs first in the
    # collate seam, so the packer always sees one shape.
    pad_targets_to: int | None = None
    # Global effective batch size target, divided across devices and nodes. This is a floor, not a cap: the probe
    # only raises grad_accum_steps to *reach* it (see recommend_grad_accum_steps), and never shrinks the micro-batch
    # to hold it. Once the probed micro-batch already meets or exceeds this value, grad_accum_steps stays at 1 and
    # the effective batch is simply whatever fit in memory — so it grows with VRAM while lr stays put. Pin
    # batch_size to a concrete integer when training semantics must match across GPUs of different sizes.
    auto_batch_target_effective: int = 16
    # Auto-batch probe: worst-case assumptions when batch_size="auto".
    auto_batch_max_targets_per_image: int = 100
    auto_batch_ema_headroom: float = 0.7  # scale safe batch by this when use_ema=True (EMA uses extra memory)
    # ge=1: ``epochs=0`` otherwise surfaces as a ZeroDivisionError inside ``configure_optimizers``.
    epochs: int = Field(default=100, ge=1)
    resume: PathLikeStr | None = None
    # ``decay * ema + (1 - decay) * weight`` only averages for decay in [0, 1]; outside it the EMA weights diverge.
    ema_decay: float = Field(default=0.993, ge=0.0, le=1.0)
    ema_tau: int = 100
    checkpoint_interval: int = Field(default=10, ge=1)
    skip_best_epochs: int = Field(default=0, ge=0)
    smooth_alpha: float = 0.0
    # ge=0: a negative value shifts the managed LR schedule so it starts part-way through its decay.
    warmup_epochs: float = Field(default=0.0, ge=0.0)
    # A negative ViT decay alternates the learning-rate sign across layers; zero partially freezes the encoder.
    lr_vit_layer_decay: float = Field(default=0.8, gt=0.0)
    # Zero intentionally freezes the encoder and decoder learning rates; a negative value reverses the decoder update.
    lr_component_decay: float = Field(default=0.7, ge=0.0)
    # [0, 1): ``drop_path=1.0`` divides by a zero keep probability and turns every drop-path layer output into NaN.
    drop_path: float = Field(default=0.0, ge=0.0, lt=1.0)
    cls_loss_coef: float = 1.0
    # Detection-vs-keypoint distinction is derived by callers via `include_keypoints`, not
    # stored on this field. See rfdetr.datasets.transforms.AlbumentationsWrapper.from_config
    # for the None/[]/[...] tri-state contract applied at the augmentation-pipeline boundary.
    keypoint_flip_pairs: list[int] = Field(default_factory=list)
    keypoint_l1_loss_coef: float = 0
    keypoint_findable_loss_coef: float = 0
    keypoint_visible_loss_coef: float = 0
    keypoint_nll_loss_coef: float = 0
    keypoint_oks_sigmas: list[float] | None = None
    # "webdataset" streams pre-packed tar shards instead of loose image files; see
    # rfdetr.datasets.webdataset for the packer and the sizing contract it imposes on the loaders.
    dataset_file: DatasetFile = "roboflow"
    square_resize_div_64: bool = True
    dataset_dir: PathLikeStr | None
    output_dir: PathLikeStr = "output"
    # See MultiScale: "per-batch" (default) / "per-sample" / "off"; True and False alias "per-batch" and "off".
    # XLA/TPU: every distinct (H, W) triggers a separate graph compilation. Set multi_scale=False
    # for a static shape (zero recompilations after the first batch) when training on TPU.
    multi_scale: MultiScale = MultiScale.PER_BATCH
    expanded_scales: bool = True
    use_ema: bool = True
    ema_update_interval: int = 1
    # Validation-only: also evaluate the base model, on top of the model validation already forwards
    # through. Validation evaluates exactly ONE model by default — the EMA-averaged weights when
    # use_ema=True, the base weights otherwise — because the EMA model is the one best-checkpoint
    # selection ships and the base-model pass is diagnostic. Dropping it removes one full forward pass
    # over the validation set per epoch (measured ~3-3.5% of epoch time). Set eval_base_model=True to
    # restore the base+EMA comparison: validation_step then forwards the base model and COCOEvalCallback
    # runs the EMA model in a second no_grad pass, exactly as it did before this default existed.
    # Inert when use_ema=False — the base model is the selected model, so it is evaluated either way.
    # Metric-key routing: val/mAP_50_95 (and val/mAP_50, val/mAR, val/segm_mAP_*) always report the
    # model that was evaluated first-class — the base model when eval_base_model=True, otherwise the
    # selected (EMA) model, mirrored from the EMA track by COCOEvalCallback so every scheduler,
    # early-stopping hook, checkpoint monitor and dashboard watching the primary key keeps receiving a
    # real number. val/ema_* is always the EMA track and is what the EMA checkpoint monitor reads.
    # The EMA-only path mirrors aggregate mAP/mAR and per-class AP onto the primary namespace; val/ema_* remains
    # available for explicit EMA monitors. The printed summary table is titled "val (ema)" when the base model was
    # not evaluated. val/F1 has no parallel EMA-tracked
    # accumulator and always follows validation_step's own forward — under the default that is the EMA
    # model, which now agrees with the mAP under the same key.
    eval_base_model: bool = False
    num_workers: int = 2
    weight_decay: float = 1e-4
    amp_dtype: AmpDtype = Field(
        default=_AMP_DTYPE_DEFAULT,
        description=(
            "Mixed-precision training precision. Sole live authority for AMP enable+dtype; see "
            "_resolve_amp_dtype for the deprecated ModelConfig.amp fold-in. "
            "None disables autocast (full fp32). "
            "On TPU, 'auto' and 'bf16' select XLA's bf16-true precision. "
            "Elsewhere, 'auto' selects bf16-mixed on CUDA GPUs with native bf16 (Ampere and newer) and fp16 otherwise, "
            "including pre-Ampere GPUs such as the T4 and V100, where bf16 is only emulated. "
            "'bf16' selects bfloat16 (with a warning where it is only emulated; falls back to fp16 with a warning if "
            "unsupported). "
            "'fp16' selects fp16 on supported CUDA/MPS backends. "
            "Explicit XLA uses full fp32 until CPU/GPU PJRT BF16 execution is verified. "
            "'fp8' uses Lightning's Transformer Engine precision plugin and requires a supported NVIDIA GPU; "
            "an explicit 'fp8' is honored even if the deprecated ModelConfig.amp=False. "
            "Any non-default value here always wins over the deprecated ModelConfig.amp. "
            "The direct CPU accelerator always uses full fp32."
        ),
    )
    best_model_metric: Literal["map", "mar"] = Field(
        default="map",
        description=(
            "Validation metric that selects the best checkpoint, and (when early_stopping=True) "
            "that early stopping monitors. 'map' (default) uses the task's mAP@50:95 (keypoint OKS "
            "AP, segmentation mask AP, or box AP). 'mar' uses box mAR at the configured eval_max_dets "
            "for detection and segmentation, and keypoint mAR (OKS-based) at fixed COCO maxDets=20. "
            "Segmentation mAR is box-level because torchmetrics does not expose a separate mask mAR."
        ),
    )
    early_stopping: bool = False
    early_stopping_patience: int = 10
    early_stopping_min_delta: float = 0.001
    early_stopping_use_ema: bool = False
    progress_bar: Literal["tqdm", "rich"] | None = None  # Progress bar style: "rich", "tqdm", or None to disable.
    tensorboard: bool = True
    wandb: bool = False
    mlflow: bool = False
    clearml: bool = False  # Not yet implemented — reserved for future use.
    project: str | None = None
    run: str | None = None
    class_names: list[str] | None = None
    run_test: bool = False
    eval_max_dets: int = 500
    eval_interval: int = 1
    log_per_class_metrics: bool = False
    min_class_support: int = Field(
        default=0,
        ge=0,
        description=(
            "Minimum ground-truth instances a class needs in the evaluated split to count toward the gated "
            "'<split>/mAP_50_95_gated' (and its 'ema_' / 'segm_' variants) and toward the macro-F1 that the "
            "confidence-threshold sweep maximises. With log_per_class_metrics=True, classes below the floor are still "
            "reported per class (table rows with a Support column, and AP keys). When above "
            "0 and best_model_metric='map', best-checkpoint selection and early stopping monitor the gated metric, "
            "so a class with a handful of instances cannot swing model selection; keypoint models keep their ungated "
            "OKS monitor. 0 disables gating."
        ),
    )
    class_agnostic_eval: bool = Field(
        default=False,
        description=(
            "Also evaluate validation and test boxes with every label collapsed to one class, logged as "
            "'<split>/mAP_50_95_agnostic' and '<split>/mAP_50_agnostic'. Separates localisation quality from "
            "classification quality. Adds a second box-metric accumulation to every evaluation: one more host copy "
            "of the boxes, scores and ground truth, and one more all_gather per list state under DDP. It is never "
            "streamed, even with eval_backend='hotcoco_streaming'. The agnostic rows come from the class-aware "
            "top-num_select query x class selection, de-duplicated per query afterwards; queries displaced by a "
            "neighbour's extra labels are not recovered, so agnostic recall can read lower than a selection made "
            "directly over queries."
        ),
    )
    eval_backend: CocoEvalBackend = Field(
        default="vernier",
        description=(
            "COCO evaluation backend used for validation and test mAP. All of them ship with 'rfdetr[train]' and "
            "produce identical metrics; 'vernier' is the default and computes fastest, both several times "
            "faster than 'faster_coco_eval', the previous evaluator. 'ufcoco' selects ultrafast-pycocotools. "
            "'hotcoco_streaming' is the same evaluator as 'hotcoco' in a different execution mode, best-effort with a "
            "fallback to 'hotcoco': it matches each validation batch as it arrives, which shortens the end-of-epoch "
            "evaluation but costs more CPU time in total. It keeps the stored evaluation state for the fallback "
            "and adds the stream's matching state during the epoch, but skips the full COCO dataset build at the "
            "end; peak memory has not been measured. It applies to single-process runs and otherwise evaluates in "
            "one batch like 'hotcoco'."
        ),
    )
    # Segmentation only. Skip upsampling predicted masks to full image resolution during
    # validation/test, returning them at the mask head's native (lower) resolution instead —
    # cheaper, but ground-truth masks must then be compared at that same lower resolution
    # (handled in COCOEvalCallback). No effect on non-segmentation models or on inference output
    # (RFDETR.predict always upsamples regardless of this flag).
    # Metric comparability: GT masks are nearest-downsized to the mask head's native resolution
    # (e.g. 512x512 -> ~16x16) before comparison, so val/segm_mAP under this flag is NOT
    # comparable to a full-resolution run — small objects can collapse to empty masks at the
    # lower resolution, and IoU is computed on a coarser pixel grid either way.
    eval_masks_head_resolution: bool = False
    aug_config: Optional[Dict[str, Any]] = None
    scale_jitter: bool = True
    # Opt-in, training split only. A failed image read (missing, truncated or I/O-failed file) is retried, and an
    # image that stays unreadable is replaced by the next readable sample and logged as an error, so one bad file
    # does not end the run. False (the default) raises on the first failed read. Validation and test splits always
    # raise. Applies to COCO-format and YOLO datasets only, not WebDataset shards. A YOLO dataset scans image headers
    # once while it is built; a file that goes bad later is handled by the read-time substitution. See
    # docs/learn/train/training-parameters.md for the retry behaviour.
    skip_unreadable_images: bool = False
    augmentation_backend: AugmentationBackend | Literal["cpu", "auto"] = "cpu"
    save_dataset_grids: bool = False

    @field_validator("multi_scale", mode="before")
    @classmethod
    def _coerce_multi_scale(cls, v: Any) -> Any:
        """Map the boolean spellings to members: ``True`` is ``"per-batch"`` (the old default), ``False`` is
        ``"off"``."""
        return MultiScale.from_value(v) if isinstance(v, bool) else v

    @field_serializer("multi_scale")
    def _serialize_multi_scale(self, value: MultiScale) -> str:
        """Serialize the mode to its plain string value so ``model_dump`` stays JSON-safe."""
        return value.value

    @field_validator("augmentation_backend", mode="before")
    @classmethod
    def _coerce_augmentation_backend(cls, v: Any) -> Any:
        """Map legacy backend name strings (``"gpu"``, ``"tv"``, ``"albu"``) to their current form.

        ``"cpu"``/``"auto"`` pass through unchanged — they are auto-pick sentinels resolved lazily by
        :meth:`AugmentationBackend.from_str` at dataset-build time, not at config construction time, so a saved config
        stays portable across environments. See :class:`AugmentationBackend` for the full rationale.
        """
        if isinstance(v, str):
            return _LEGACY_AUGMENTATION_BACKEND_ALIASES.get(v, v)
        return v

    @field_serializer("augmentation_backend")
    def _serialize_augmentation_backend(self, value: AugmentationBackend | str) -> str:
        """Serialize the backend selector to its plain string form.

        Returns the enum's ``.value`` for :class:`AugmentationBackend` members and passes the
        ``"cpu"``/``"auto"`` sentinel strings through unchanged. This lets checkpoint writers call
        plain :meth:`model_dump` and still get a JSON-safe ``str`` for this one field, instead of a
        blanket ``model_dump(mode="json")`` that would also coerce every *other* field's serialized
        shape (e.g. the ``int`` keypoint loss coefficients to ``float``). Applies in both python and
        json ``model_dump`` modes, so the two checkpoint writers stay consistent.

        Args:
            value: Stored backend selector — an :class:`AugmentationBackend` member or a
                ``"cpu"``/``"auto"`` sentinel string.

        Returns:
            The plain string form of the backend selector.

        Examples:
            >>> cfg = TrainConfig(dataset_dir="ds", augmentation_backend="torchvision")
            >>> cfg.model_dump()["augmentation_backend"]
            'torchvision'
        """
        if isinstance(value, AugmentationBackend):
            return str(value.value)
        return value

    notes: Optional[Any] = Field(
        default=None,
        description=(
            "User-defined provenance metadata embedded in best-model .pth and Lightning .ckpt "
            "checkpoints under checkpoint['args']['notes'], and in the metadata of an exported artifact "
            "for a format that carries it (see 'Read Embedded Notes' in the export docs). "
            "Accepts any JSON-serialisable value (string, dict, list, int, float, bool). "
            "Checkpoints store the value as-is; a "
            "Lightning .ckpt additionally replaces a value a weights-only torch.load cannot "
            "read with its repr() (and warns) so Trainer.fit(ckpt_path=...) can still resume. "
            "Exports store string values verbatim and JSON-encode all other types."
        ),
    )

    @field_validator("progress_bar", mode="before")
    @classmethod
    def _coerce_legacy_progress_bar(cls, value: Any) -> Any:
        """Normalize legacy boolean progress_bar values to the new string/None representation.

        This preserves compatibility with older configs where ``progress_bar`` was a bool.
        """
        if isinstance(value, bool):
            return "tqdm" if value else None
        return value

    @field_validator("amp_dtype", mode="before")
    @classmethod
    def _coerce_amp_dtype(cls, value: Any) -> Any:
        """Fall back to ``'auto'`` (with a warning) for an unrecognised or wrong-typed ``amp_dtype``.

        Mixed precision is a best-effort speed/memory optimisation, so an invalid request degrades to the auto-selected
        dtype rather than failing the whole training run.
        """
        if value not in (None, "auto", "bf16", "fp16", "fp8"):
            # stacklevel=2 points into Pydantic internals; unavoidable with @field_validator in Pydantic v2.
            warnings.warn(
                f"Unknown amp_dtype={value!r}; expected None or one of 'auto', 'bf16', 'fp16', 'fp8'. "
                "Falling back to 'auto'.",
                UserWarning,
                stacklevel=2,
            )
            return "auto"
        return value

    # Promoted from populate_args() — PTL migration (T4-2).
    # device is intentionally absent: PTL auto-detects accelerator via Trainer(accelerator="auto").
    accelerator: str = "auto"
    # ge=0.0 keeps 0.0 as the documented "clipping off" value while rejecting negatives at
    # construction time. Both consumers gate clipping behind ``> 0`` —
    # RFDETRModelModule._clip_manual_optimization_gradients and FusedAdamWEMA (which maps any non-positive norm to
    # math.inf) — so a negative value would otherwise train unclipped for the whole run without raising or warning.
    clip_max_norm: float = Field(default=0.1, ge=0.0)
    seed: int | None = None
    sync_bn: bool = False
    # strategy maps to PTL Trainer(strategy=...). Common values: "auto", "ddp",
    # "ddp_spawn", "fsdp", "deepspeed". Invalid values surface as PTL errors.
    strategy: str = "auto"
    devices: int | str = 1
    # num_nodes maps to PTL Trainer(num_nodes=...) for multi-machine training.
    # Single-machine DDP users should leave this at 1 (the default).
    num_nodes: int = 1
    # Deprecated: no runtime consumer since the PTL migration — eval precision follows amp_dtype
    # (see _warn_deprecated_fp16_eval). Removal in v1.14.
    fp16_eval: bool = False
    lr_scheduler: str | Callable[..., SchedulerType] = "step"
    lr_scheduler_kwargs: dict[str, Any] = Field(default_factory=dict)
    lr_scheduler_interval: Literal["step", "epoch"] = "step"
    lr_scheduler_monitor: str = "val/loss"
    optimizer: str | Callable[..., Optimizer] = "adamw"
    optimizer_kwargs: dict[str, Any] = Field(default_factory=dict)
    dont_save_weights: bool = False
    # PTL runtime/perf tuning knobs.
    train_log_sync_dist: bool = False
    # Component-level train/ metrics honor train_log_on_step for on_step visibility only when
    # compact_train_metrics=False; when True, components are aggregated and logged on_epoch-only regardless.
    train_log_on_step: bool = False
    # When True (default), per-decoder/encoder auxiliary loss keys (e.g. loss_ce_0, loss_bbox_enc) are
    # aggregated into train/<term>_aux and always logged on_epoch-only. When False, every per-layer key is
    # logged individually, honoring train_log_on_step for those component logs too.
    compact_train_metrics: bool = True
    compute_train_metrics: bool = False
    # Restores PTL's pre-training sanity-validation pass (0 = disabled, current default;
    # increase to re-enable and catch val-path errors before a full epoch runs).
    num_sanity_val_steps: int = 0
    compute_val_loss: bool | Literal["auto"] = "auto"
    # No "auto" here: unlike val/loss, nothing (schedulers, callbacks) monitors test/loss, and
    # trainer.test() runs once rather than every epoch, so consumer-based auto-detection doesn't apply.
    compute_test_loss: bool = True
    uint8_transfer: bool = False
    pin_memory: bool | None = None
    persistent_workers: bool | None = None
    prefetch_factor: int | None = None
    pack_targets: bool = True

    @field_validator("batch_size", mode="after")
    @classmethod
    def validate_batch_size(cls, v: int | Literal["auto"]) -> int | Literal["auto"]:
        """Validate batch_size is a positive integer or the literal 'auto'."""
        if v == "auto":
            return v
        if v < 1:
            raise ValueError("batch_size must be >= 1, or 'auto'.")
        return v

    @field_validator("eval_batch_size", mode="after")
    @classmethod
    def validate_eval_batch_size(cls, v: int | None) -> int | None:
        """Validate eval_batch_size is None (inherit the train batch size) or >= 1."""
        if v is not None and v < 1:
            raise ValueError("eval_batch_size must be >= 1 when provided.")
        return v

    @field_validator("pad_targets_to", mode="after")
    @classmethod
    def validate_pad_targets_to(cls, v: int | None) -> int | None:
        """Validate pad_targets_to is None (keep the variable-length path) or >= 1.

        Catches a non-positive value at construction instead of at the first DataLoader collate, which can run inside a
        worker process.
        """
        if v is not None and v < 1:
            raise ValueError("pad_targets_to must be a positive integer when provided.")
        return v

    @field_validator(
        "grad_accum_steps", "auto_batch_target_effective", "auto_batch_max_targets_per_image", mode="after"
    )
    @classmethod
    def validate_positive_train_steps(cls, v: int) -> int:
        """Validate accumulation, target-effective batch, and max targets are >= 1."""
        if v < 1:
            raise ValueError(
                "grad_accum_steps, auto_batch_target_effective, and auto_batch_max_targets_per_image must be >= 1."
            )
        return v

    @field_validator("auto_batch_ema_headroom", mode="after")
    @classmethod
    def validate_ema_headroom(cls, v: float) -> float:
        """Validate auto_batch_ema_headroom is in (0, 1]."""
        if not (0 < v <= 1.0):
            raise ValueError("auto_batch_ema_headroom must be in (0, 1].")
        return v

    @field_validator("smooth_alpha", mode="after")
    @classmethod
    def validate_smooth_alpha(cls, v: float) -> float:
        """Validate smooth_alpha is in [0.0, 1.0)."""
        if not (0.0 <= v < 1.0):
            raise ValueError("smooth_alpha must be in [0.0, 1.0).")
        return v

    @field_validator("ema_update_interval", "eval_interval", mode="after")
    @classmethod
    def validate_positive_intervals(cls, v: int) -> int:
        """Validate interval fields are >= 1."""
        if v < 1:
            raise ValueError("Interval fields must be >= 1.")
        return v

    @model_validator(mode="before")
    @classmethod
    def _desugar_callable_optimizer(cls, data: Any) -> Any:
        """Desugar a reconstructable callable optimizer into its serializable string form.

        A callable ``optimizer`` (a class or ``functools.partial``) that can be imported is rewritten to a dotted import
        path plus ``optimizer_kwargs`` so the config round-trips through ``training_config.json``. User-supplied
        ``optimizer_kwargs`` are ignored for callable optimizers (bake arguments into the callable instead). Non-
        reconstructable callables are kept as-is and only warned about.
        """
        if not isinstance(data, dict):
            return data
        optimizer = data.get("optimizer")
        if optimizer is None or isinstance(optimizer, str) or not callable(optimizer):
            return data

        if data.get("optimizer_kwargs"):
            warnings.warn(
                "optimizer_kwargs is ignored when optimizer is a callable; bake arguments into the "
                "callable (for example with functools.partial) instead.",
                stacklevel=2,
            )

        path, kwargs, reason = _desugar_optimizer_callable(optimizer)
        if reason is None:
            data["optimizer"] = path
            data["optimizer_kwargs"] = kwargs
        else:
            data["optimizer_kwargs"] = {}
            label = getattr(optimizer, "__qualname__", None) or repr(optimizer)
            warnings.warn(
                f"optimizer callable {label!r} cannot be saved to training_config.json and restored: "
                f"{reason}. Training proceeds with the in-memory callable; only saved-config "
                "reproducibility is affected.",
                stacklevel=2,
            )
        return data

    @field_validator("optimizer", mode="after")
    @classmethod
    def validate_optimizer_name(cls, v: str | Callable[..., Optimizer]) -> str | Callable[..., Optimizer]:
        """Validate a string optimizer: a bare name must be a native torch.optim optimizer."""
        if not isinstance(v, str):
            return v
        optimizer = v.strip()
        if not optimizer:
            raise ValueError("optimizer must be a non-empty string.")
        # Bare short names must resolve to a torch.optim optimizer (checked eagerly).
        # Dotted import paths are validated lazily at train start (the module may be optional).
        if "." not in optimizer:
            _resolve_native_optimizer(optimizer)
        return optimizer

    @model_validator(mode="after")
    def validate_fp8_batch_size(self) -> "TrainConfig":
        """Require an explicit FP8 micro-batch until auto-sizing probes converted layers."""
        if self.amp_dtype == "fp8" and self.batch_size == "auto":
            raise ValueError(
                "FP8 training requires an explicit integer batch_size: automatic batch sizing does not "
                "probe Transformer Engine layers. Choose batch_size manually or use amp_dtype='bf16'/'fp16'."
            )
        return self

    @model_validator(mode="before")
    @classmethod
    def _warn_deprecated_fp16_eval(cls, data: Any) -> Any:
        """Warn that ``fp16_eval`` is inert and superseded by ``amp_dtype``.

        The flag has had no runtime consumer since the PTL migration, so it is warned about rather than migrated: a
        config carrying it already trains and evaluates at the precision ``amp_dtype`` resolves to. A default ``False``
        is skipped silently so reloading a dumped config (which always carries the field) never warns.
        """
        if not isinstance(data, dict):
            return data
        if data.get("fp16_eval"):
            warnings.warn(
                "fp16_eval is deprecated and has no effect; evaluation precision follows amp_dtype. "
                "Set amp_dtype='fp16' to evaluate in fp16.",
                FutureWarning,
                stacklevel=2,
            )
        return data

    @model_validator(mode="after")
    def validate_explicit_val_loss_disable(self) -> "TrainConfig":
        """Reject disabling validation loss for a configured plateau loss monitor.

        Reconstructable scheduler callables are normalized to their dotted path before this validator runs. Non-
        reconstructable callables are checked after their concrete scheduler is created by ``RFDETRModelModule``.
        """
        if (
            self.compute_val_loss is False
            and self.lr_scheduler == "torch.optim.lr_scheduler.ReduceLROnPlateau"
            and self.lr_scheduler_monitor == "val/loss"
        ):
            raise ValueError(
                "compute_val_loss=False requires a non-val/loss monitor when "
                "lr_scheduler is ReduceLROnPlateau. Set compute_val_loss=True or 'auto'."
            )
        return self

    @model_validator(mode="after")
    def validate_optimizer_kwargs(self) -> "TrainConfig":
        """Reserved optimizer kwargs are only rejected for managed (short-name) optimizers."""
        if _is_managed_optimizer_name(self.optimizer):
            reserved_present = _OPTIMIZER_MANAGED_KWARGS.intersection(self.optimizer_kwargs)
            if reserved_present:
                reserved = ", ".join(sorted(reserved_present))
                raise ValueError(f"optimizer_kwargs cannot include RF-DETR-managed key(s): {reserved}.")
        return self

    @model_validator(mode="after")
    def validate_lr_scheduler_kwargs(self) -> "TrainConfig":
        """Reject unknown ``lr_scheduler_kwargs`` keys for the managed ``"step"`` / ``"cosine"`` presets.

        Managed presets consume only ``min_factor`` and ``lr_drop``; any other key would be silently ignored, so surface
        it as an error (mirroring ``validate_optimizer_kwargs``). Explicit schedulers forward their kwargs verbatim to
        the constructor and are left unchecked here.
        """
        if _is_managed_scheduler_name(self.lr_scheduler):
            unknown = set(self.lr_scheduler_kwargs) - _MANAGED_SCHEDULER_KWARGS
            if unknown:
                allowed = ", ".join(sorted(_MANAGED_SCHEDULER_KWARGS))
                unknown_keys = ", ".join(sorted(unknown))
                raise ValueError(
                    f"lr_scheduler_kwargs for a managed preset ({self.lr_scheduler!r}) accepts only "
                    f"{{{allowed}}}; unknown key(s): {unknown_keys}."
                )
        return self

    @model_validator(mode="before")
    @classmethod
    def _desugar_callable_lr_scheduler(cls, data: Any) -> Any:
        """Desugar a reconstructable callable lr_scheduler into its serializable string form.

        A callable ``lr_scheduler`` (a class or ``functools.partial``) that can be imported is rewritten to a dotted
        import path plus ``lr_scheduler_kwargs`` so the config round-trips through ``training_config.json``. User-
        supplied ``lr_scheduler_kwargs`` are ignored for callable schedulers (bake arguments into the callable instead).
        Non-reconstructable callables are kept as-is and only warned about.
        """
        if not isinstance(data, dict):
            return data
        lr_scheduler = data.get("lr_scheduler")
        if lr_scheduler is None or isinstance(lr_scheduler, str) or not callable(lr_scheduler):
            return data

        if data.get("lr_scheduler_kwargs"):
            warnings.warn(
                "lr_scheduler_kwargs is ignored when lr_scheduler is a callable; bake arguments into the "
                "callable (for example with functools.partial) instead.",
                stacklevel=2,
            )

        path, kwargs, reason = _desugar_scheduler_callable(lr_scheduler)
        if reason is None:
            data["lr_scheduler"] = path
            data["lr_scheduler_kwargs"] = kwargs
        else:
            data["lr_scheduler_kwargs"] = {}
            label = getattr(lr_scheduler, "__qualname__", None) or repr(lr_scheduler)
            warnings.warn(
                f"lr_scheduler callable {label!r} cannot be saved to training_config.json and restored: "
                f"{reason}. Training proceeds with the in-memory callable; only saved-config "
                "reproducibility is affected.",
                stacklevel=2,
            )
        return data

    @field_validator("lr_scheduler", mode="after")
    @classmethod
    def validate_lr_scheduler_name(cls, v: str | Callable[..., SchedulerType]) -> str | Callable[..., SchedulerType]:
        """Validate a string lr_scheduler: a bare name must be a managed preset, else use a dotted path."""
        if not isinstance(v, str):
            return v
        lr_scheduler = v.strip()
        if not lr_scheduler:
            raise ValueError("lr_scheduler must be a non-empty string.")
        # Bare names must be a managed preset; dotted import paths are validated lazily at train start.
        if "." not in lr_scheduler and not _is_managed_scheduler_name(lr_scheduler):
            presets = ", ".join(sorted(_MANAGED_SCHEDULER_PRESETS))
            raise ValueError(
                f"Unknown lr_scheduler {v!r}. Bare names must be a managed preset ({presets}); "
                "use a full dotted import path (e.g. 'torch.optim.lr_scheduler.StepLR') or a callable "
                "for anything else."
            )
        return lr_scheduler

    @field_validator("prefetch_factor", mode="after")
    @classmethod
    def validate_prefetch_factor(cls, v: int | None) -> int | None:
        """Validate prefetch_factor is None or >= 1."""
        if v is not None and v < 1:
            raise ValueError("prefetch_factor must be >= 1 when provided.")
        return v

    @field_validator("dataset_dir", "output_dir", mode="before")
    @classmethod
    def expand_paths(cls, v: PathLikeStr | None) -> str | None:
        """Expand and normalize dataset/output directory paths via ``os.fspath`` → ``expanduser`` → ``realpath``."""
        if v is None:
            return v
        return os.path.realpath(os.path.expanduser(os.fspath(v)))

    @field_validator("resume", mode="before")
    @classmethod
    def _coerce_resume_path(cls, v: PathLikeStr | None) -> str | None:
        """Normalise the resume checkpoint value to ``str`` without resolving it.

        Unlike ``dataset_dir``/``output_dir``, ``resume`` is forwarded verbatim to PyTorch Lightning's
        ``trainer.fit(ckpt_path=...)``, which also accepts sentinel values such as ``"last"``. Running
        ``os.path.realpath`` would rewrite those sentinels into spurious absolute paths, so this validator only coerces
        the type (``Path`` -> ``str``) and leaves the value untouched.
        """
        if v is None:
            return v
        return os.fspath(v)


class SegmentationTrainConfig(TrainConfig):
    """Training configuration for instance segmentation models.

    Extends :class:`TrainConfig` with segmentation-specific loss coefficients.

    Attributes:
        mask_point_sample_ratio: Number of points sampled per mask for point-based
            mask loss computation.
        mask_ce_loss_coef: Cross-entropy loss weight for mask prediction.
        mask_dice_loss_coef: Dice loss weight for mask prediction.
        cls_loss_coef: Classification loss weight. Defaults to ``1.0`` to match the
            effective pre-v1.7 value (the v1.7 TrainConfig ownership migration
            silently activated a dormant ``5.0``; this field restores the correct
            weight). To reproduce pre-fix segmentation behaviour pass
            ``cls_loss_coef=5.0`` explicitly.
    """

    mask_point_sample_ratio: int = 16
    mask_ce_loss_coef: float = 5.0
    mask_dice_loss_coef: float = 5.0
    cls_loss_coef: float = 1.0


class KeypointTrainConfig(TrainConfig):
    """Training configuration for keypoint detection models.

    Extends :class:`TrainConfig` with keypoint-specific loss coefficients and
    metric-smoothing defaults tuned for the NLL-Cholesky keypoint head, which
    produces noisy per-epoch OKS metrics during early fine-tuning.

    Attributes:
        cls_loss_coef: Classification loss weight.
        keypoint_l1_loss_coef: L1 regression loss weight for keypoint coordinates.
        keypoint_findable_loss_coef: Loss weight for the keypoint visibility head.
        keypoint_visible_loss_coef: Loss weight for the keypoint visibility score.
        keypoint_nll_loss_coef: NLL-Cholesky loss weight. Restored to ``1.0`` to
            align with the other keypoint loss terms (``keypoint_l1_loss_coef``,
            ``keypoint_findable_loss_coef``, ``keypoint_visible_loss_coef``).
            Previously set to ``0.5`` to dampen OKS@75 oscillation; reverted as
            the under-weighting was not beneficial in practice.
        smooth_alpha: EMA smoothing factor for :class:`BestModelCallback` metric
            comparison. Overrides the :class:`TrainConfig` default of ``0.0``
            (disabled) to ``0.5``, which balances responsiveness and noise
            suppression for noisy keypoint mAP curves.
        skip_best_epochs: Number of epochs to skip before checkpoint selection begins.
            Overrides the :class:`TrainConfig` default of ``0`` to ``10`` because
            ``val/keypoint_map_50_95`` under the NLL-Cholesky loss is noisy in early
            fine-tuning and can lock checkpoint selection to a transient peak.
    """

    cls_loss_coef: float = 2.0  # TODO: verify empirically before final release; ported as-is from internal recipe.
    keypoint_l1_loss_coef: float = 1
    keypoint_findable_loss_coef: float = 1
    keypoint_visible_loss_coef: float = 1
    keypoint_nll_loss_coef: float = 1.0
    smooth_alpha: float = 0.5
    skip_best_epochs: int = Field(default=10, ge=0)


def _resolve_amp_dtype(
    model_config: ModelConfig,
    train_config: TrainConfig,
    *,
    warn_legacy: bool = True,
) -> AmpDtype:
    """Resolve the effective mixed-precision mode from the training and (deprecated) model settings.

    ``TrainConfig.amp_dtype`` is the live authority. The deprecated ``ModelConfig.amp`` toggle is consulted only as a
    fallback, so a caller that sets ``amp_dtype`` never has it silently overridden by a stale ``amp=False`` carried in
    a model config.

    "Set" means holding a non-default value, not ``model_fields_set`` membership: a config reloaded from
    ``training_config.json`` carries every field explicitly, which would otherwise make the legacy toggle inert after a
    single save/load round-trip.

    Args:
        model_config: Architecture configuration, read only for the deprecated ``amp`` toggle.
        train_config: Training configuration holding the authoritative ``amp_dtype``.
        warn_legacy: Emit the deprecation warning when the legacy toggle supplies the result.

    Returns:
        The effective ``amp_dtype``; ``None`` means run in full fp32.

    Examples:
        >>> from rfdetr.config import RFDETRNanoConfig, TrainConfig, _resolve_amp_dtype
        >>> _resolve_amp_dtype(RFDETRNanoConfig(), TrainConfig(dataset_dir="data"))
        'auto'
        >>> _resolve_amp_dtype(RFDETRNanoConfig(), TrainConfig(dataset_dir="data", amp_dtype="bf16"))
        'bf16'
        >>> import warnings
        >>> with warnings.catch_warnings():
        ...     warnings.simplefilter("ignore", FutureWarning)
        ...     _resolve_amp_dtype(RFDETRNanoConfig(amp=False), TrainConfig(dataset_dir="data")) is None
        True
    """
    if train_config.amp_dtype != _AMP_DTYPE_DEFAULT:
        return train_config.amp_dtype
    if not model_config.amp:
        if warn_legacy:
            warnings.warn(
                "ModelConfig.amp is deprecated; pass amp_dtype=None to the training config instead.",
                FutureWarning,
                stacklevel=2,
            )
        return None
    return train_config.amp_dtype
