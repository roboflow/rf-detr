# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Device placement, compilation and run preparation behind :class:`rfdetr.detr.RFDETR`."""

from __future__ import annotations

import contextlib
import json
import os
import pickle
import threading
from collections.abc import Callable, Iterator
from functools import wraps
from pathlib import Path
from typing import TYPE_CHECKING, Any, Concatenate, Literal, ParamSpec, TypeVar, cast
from weakref import WeakKeyDictionary

import torch

from rfdetr.config import ModelConfig, TrainConfig
from rfdetr.models.backbone.dinov2_with_windowed_attn import _fold_layer_scales
from rfdetr.models.ops.modules.ms_deform_attn import MSDeformAttn
from rfdetr.utilities.files import _mkstemp_default_mode, _replace_keeping_mode
from rfdetr.utilities.logger import get_logger
from rfdetr.utilities.package import is_installed
from rfdetr.utilities.shapes import as_pair
from rfdetr.utilities.tensors import _native_grid_sample

if TYPE_CHECKING:
    from rfdetr.detr import RFDETR

logger = get_logger()


_P = ParamSpec("_P")


_R = TypeVar("_R")


_TrainMethod = TypeVar("_TrainMethod", bound=Callable[..., None])


_ModuleT = TypeVar("_ModuleT", bound="torch.nn.Module")


class _CUDAGraphInferenceModel:
    """Replay a fixed-shape TorchScript module through one direct CUDA Graph.

    The graph owns its input and output buffers. Each call copies the caller's tensor into the static input, replays the
    captured kernels, then clones the outputs before returning them so a later replay cannot mutate a previous call's
    result. A CUDA event serializes calls made from different streams without forcing the host to synchronize.
    """

    def __init__(self, model: Any, sample_input: torch.Tensor, device: torch.device) -> None:
        """Warm up ``model``, capture one forward pass, and record the completion event.

        Args:
            model: TorchScript module to capture.
            sample_input: Fixed-shape input on ``device``; it becomes the graph's static input buffer.
            device: CUDA device the graph is captured on.

        Raises:
            torch.cuda.OutOfMemoryError: If CUDA Graph capture runs out of device memory. The message advises a smaller
                ``batch_size`` and notes that a process restart may be required.
            RuntimeError: If CUDA Graph capture fails for any other reason. A failed capture can leave CUDA
                random-number state unusable for the rest of the process, so the message asks for a restart.
        """
        self._model = model
        self._static_input = sample_input
        self._lock = threading.Lock()

        current_stream = torch.cuda.current_stream(device)
        warmup_stream = torch.cuda.Stream(device=device)  # type: ignore[no-untyped-call]
        warmup_stream.wait_stream(current_stream)
        with torch.cuda.stream(warmup_stream), torch.inference_mode():
            for _ in range(3):
                model(self._static_input)
        current_stream.wait_stream(warmup_stream)
        torch.cuda.synchronize(device)

        self._graph = torch.cuda.CUDAGraph()
        try:
            # Capture on the warm-up stream, which lives on ``device``. Without ``stream=``, torch reuses one
            # process-wide capture stream created on whichever device was current at the first capture.
            # "thread_local" checks only this thread's CUDA calls for capture safety; the default "global" mode also
            # errors on unsafe calls from other threads, e.g. a cudaMalloc by another model's concurrent predict().
            with (
                torch.inference_mode(),
                torch.cuda.graph(self._graph, stream=warmup_stream, capture_error_mode="thread_local"),
            ):
                self._static_output = model(self._static_input)
            # An error that CUDA only reports at the completion fence gets the same restart instruction.
            torch.cuda.synchronize(device)
        except torch.cuda.OutOfMemoryError as exc:
            # Keep the OOM type so callers' OOM handlers still match; the fix is less memory, not another backend.
            raise torch.cuda.OutOfMemoryError(
                "CUDA ran out of memory while capturing compile_backend='cudagraph'. Call inference() with a smaller "
                "batch_size or free device memory first. A failed capture can leave CUDA random-number state "
                "unusable, so a process restart may be required."
            ) from exc
        except Exception as exc:
            # On torch 2.9.1 a rejected capture leaves CUDA random ops raising "Offset increment outside graph capture"
            # for the rest of the process, so no other backend can be set up again after it either.
            raise RuntimeError(
                "CUDA Graph capture failed for compile_backend='cudagraph', the default on CUDA. A failed capture can "
                "leave CUDA random-number state unusable for the rest of the process. Restart the process and call "
                "inference(compile_backend='torchscript') to avoid CUDA graph capture."
            ) from exc

        self._completed = torch.cuda.Event()  # type: ignore[no-untyped-call]
        self._completed.record(torch.cuda.current_stream(device))

    @staticmethod
    def _clone_output(value: Any) -> Any:
        """Clone tensors recursively so graph-owned storage never escapes the wrapper."""
        if isinstance(value, torch.Tensor):
            return value.clone(memory_format=torch.preserve_format)
        if isinstance(value, tuple):
            return tuple(_CUDAGraphInferenceModel._clone_output(item) for item in value)
        if isinstance(value, list):
            return [_CUDAGraphInferenceModel._clone_output(item) for item in value]
        if isinstance(value, dict):
            return {key: _CUDAGraphInferenceModel._clone_output(item) for key, item in value.items()}
        return value

    def __call__(self, value: torch.Tensor) -> Any:
        """Copy one fixed-shape batch into the graph, replay it, and return owned outputs.

        Raises:
            ValueError: If ``value``'s shape, dtype or device differs from the captured input, which ``copy_`` would
                otherwise silently broadcast or cast.
        """
        static_input = self._static_input
        if (value.shape, value.dtype, value.device) != (static_input.shape, static_input.dtype, static_input.device):
            raise ValueError(
                f"compile_backend='cudagraph' was captured for input shape {tuple(static_input.shape)}, dtype "
                f"{static_input.dtype}, device {static_input.device}; got shape {tuple(value.shape)}, dtype "
                f"{value.dtype}, device {value.device}. Pass a matching input or call inference() again with the "
                "batch_size and dtype you need."
            )
        with self._lock, torch.inference_mode():
            stream = torch.cuda.current_stream(value.device)
            stream.wait_event(self._completed)
            self._static_input.copy_(value)
            try:
                self._graph.replay()
                output = self._clone_output(self._static_output)
            finally:
                # Record after the clone attempt, even a failed one, so the next caller waits for this replay.
                # Recording before the clone would let another stream's replay overwrite outputs still being read.
                self._completed.record(stream)
        return output


#: Guards :data:`_MODULE_MOVE_LOCKS` itself, never a move. Held only long enough to hand out one module's lock, so
#: that two threads reaching a never-moved module together cannot create two different locks over its storage.
_LOCK_REGISTRY_LOCK = threading.Lock()


#: One move lock per module, keyed by the module object. Overlapping in-place ``nn.Module.to()`` calls on one module
#: race on its parameter storage and can leave corrupted weights behind without raising — and that storage is what
#: the lock protects, so the lock belongs to the module rather than to the :class:`~rfdetr.inference.ModelContext`
#: around it: ``ModelContext.model`` is a plain reassignable attribute, so two contexts can wrap one module, and a
#: per-context lock would let each take a different lock over the same tensors. Keying on the module also keeps
#: unrelated models independent, where a single process-wide lock made a cold move of one stall another model's
#: already-warm guard for the whole transfer. Weak keys: a module's lock goes when the module does.
#: Notebook DDP avoids inheriting a held lock because ``build_trainer()`` in ``training/trainer.py`` replaces
#: ``ddp_notebook`` with ``start_method="spawn"``. Forking while a module's lock is held leaves it locked in the
#: child; before supporting fork-based model use, reset it with ``os.register_at_fork(after_in_child=...)``.
_MODULE_MOVE_LOCKS: WeakKeyDictionary[Any, threading.Lock] = WeakKeyDictionary()


#: Strategies whose ranks can agree on one ``batch_size="auto"`` value inside Lightning setup. A multi-GPU run with any
#: other strategy is sized by the launching process before its workers start, without coordinating the ranks.
_COORDINATED_AUTO_BATCH_STRATEGIES = frozenset(
    {"auto", "ddp", "ddp_find_unused_parameters_true", "ddp_find_unused_parameters_false"}
)


def _rewrite_for_mps_prediction(model: torch.nn.Module, *, fold_layer_scales: bool) -> None:
    """Prepare a prediction-only model for MPS: fused deformable sampling and, optionally, folded LayerScale.

    Only for a model this code owns and never trains again. The training sampler gathers bilinear samples by hand
    because MPS has no ``F.grid_sample`` backward; a model that only predicts can take the fused kernel instead.
    Folding LayerScale into the Linear before it drops two multiplies per backbone block. Inductor fuses those
    already and measured no gain from folding, so its callers pass ``fold_layer_scales=False``.

    Args:
        model: The prediction model to rewrite in place.
        fold_layer_scales: Fold each DINOv2 LayerScale into the Linear layer before it.

    Examples:
        Skipped when run as a doctest: requires model weights.

        >>> from rfdetr import RFDETRNano  # doctest: +SKIP
        >>> _rewrite_for_mps_prediction(RFDETRNano().model.model, fold_layer_scales=True)  # doctest: +SKIP
    """
    for module in model.modules():
        if isinstance(module, MSDeformAttn):
            module.grid_sample = _native_grid_sample
    if fold_layer_scales:
        _fold_layer_scales(model)


def _default_compile_backend(device: torch.device) -> Literal["torchscript", "cudagraph", "inductor"]:
    """Pick the compile backend :meth:`RFDETR.inference` uses when the caller names none.

    A captured CUDA graph on CUDA: the snapshot already has a fixed batch size and resolution, and replaying the graph
    removes the per-kernel launch cost that bounds a batch-1 TorchScript forward, without inductor's compile time.
    Inductor on MPS, when the installed PyTorch has an MPS code generator for it. TorchScript everywhere else: on the
    CPU, inductor compiled for about 18 s and ran slower than TorchScript.

    Args:
        device: The device the snapshot runs on.

    Returns:
        The backend name.

    Examples:
        >>> _default_compile_backend(torch.device("cpu"))
        'torchscript'
    """
    if device.type == "cuda":
        return "cudagraph"
    if device.type == "mps" and is_installed("torch._inductor.codegen.mps"):
        return "inductor"
    return "torchscript"


#: Compiled variants per function that an inductor predictor build allows Dynamo to keep. Dynamo's default of 8 is
#: shared by every predictor in the process, because all sizes run the same ``forward``: after eight compiled
#: variants (for example four sizes in two dtypes) it logs ``hit config.recompile_limit`` and later predictors run
#: several times slower, with no exception.
_MIN_DYNAMO_RECOMPILE_LIMIT = 64


#: Older PyTorch config patches mutate shared process state.
_DYNAMO_CONFIG_LOCK = threading.RLock()


@contextlib.contextmanager
def _raised_dynamo_recompile_limit() -> Iterator[None]:
    """Raise Dynamo's per-function recompile limit while one inductor predictor compiles.

    The limit is only raised, never lowered, and is restored on exit, so a process-wide setting the caller made
    stays in force outside the compile.

    Returns:
        A context manager that holds the limit at ``_MIN_DYNAMO_RECOMPILE_LIMIT`` or the caller's higher value.

    Examples:
        >>> import torch._dynamo
        >>> setting = "recompile_limit" if hasattr(torch._dynamo.config, "recompile_limit") else "cache_size_limit"
        >>> before = getattr(torch._dynamo.config, setting)
        >>> with _raised_dynamo_recompile_limit():
        ...     raised = getattr(torch._dynamo.config, setting) >= _MIN_DYNAMO_RECOMPILE_LIMIT
        >>> raised, getattr(torch._dynamo.config, setting) == before
        (True, True)
    """
    # Local import: ``torch._dynamo`` is heavy and only the inductor path needs it.
    import torch._dynamo

    with _DYNAMO_CONFIG_LOCK:
        setting = "recompile_limit" if hasattr(torch._dynamo.config, "recompile_limit") else "cache_size_limit"
        limit = max(getattr(torch._dynamo.config, setting), _MIN_DYNAMO_RECOMPILE_LIMIT)
        with torch._dynamo.config.patch(**{setting: limit}):
            yield


def _device_move_lock(module: Any) -> threading.Lock:
    """Return the device-move lock for *module*, creating it on first use.

    Args:
        module: The module whose parameter storage the lock protects. Keyed by identity, so every holder of that
            module — however many wrappers it has — gets the one lock.

    Returns:
        The lock for *module*.

    Examples:
        >>> module = torch.nn.Linear(2, 2)
        >>> _device_move_lock(module) is _device_move_lock(module)
        True
        >>> _device_move_lock(module) is _device_move_lock(torch.nn.Linear(2, 2))
        False
    """
    with _LOCK_REGISTRY_LOCK:
        lock = _MODULE_MOVE_LOCKS.get(module)
        if lock is None:
            lock = threading.Lock()
            _MODULE_MOVE_LOCKS[module] = lock
        return lock


def _locked_move(module: _ModuleT, device: torch.device | str) -> _ModuleT:
    """Move a live, shared module to *device* while holding that module's device-move lock.

    :meth:`RFDETR.export` and :meth:`RFDETR.evaluate` move the *live* module — the very one ``predict()`` runs on —
    to CPU and back around their own work.  ``nn.Module.to()`` rewrites parameter storage in place, so such a move
    overlapping the deferred first-use move in :func:`_move_model_context_to_device` races on the same tensors.
    Both take that module's own lock (see :func:`_device_move_lock`), so the two wait for each other while a move of
    any other model runs undisturbed.

    Only the move itself is serialised.  A caller that moves the module away and restores it later (export's CPU
    staging and its ``finally`` restore, for instance) holds no lock in between, so a concurrent ``predict()`` can
    re-place the module inside that window — that costs the staging its freed accelerator memory, it does not
    corrupt weights.

    Args:
        module: The live module to move.
        device: Target device, as a :class:`torch.device` or any string ``torch.device()`` accepts.

    Returns:
        Whatever ``module.to(device)`` returns — for ``nn.Module`` that is *module* itself, moved in place.

    Examples:
        >>> module = torch.nn.Linear(2, 2)
        >>> _locked_move(module, "cpu") is module
        True
    """
    # ``torch.inference_mode(False)`` for the same reason as in ``_move_model_context_to_device`` below: parameters
    # materialised by ``.to()`` under an active inference mode are inference tensors and can never require gradients.
    with _device_move_lock(module), torch.inference_mode(False):
        return module.to(device)


def _export_device_scope(device: torch.device | str) -> contextlib.AbstractContextManager[Any]:
    """Make the model's CUDA device the current one for an export step that reads or builds on the current device.

    A CPU-configured model, or a CUDA one on a host where CUDA is not available, keeps the caller's current device:
    entering ``torch.cuda.device`` needs a CUDA runtime. An index-less ``cuda`` device names the current one already.

    Args:
        device: The device the model is configured for, as a :class:`torch.device` or any string ``torch.device()``
            accepts.

    Returns:
        ``torch.cuda.device(device)`` for a CUDA device on a host with CUDA, otherwise a no-op context.

    Examples:
        >>> with _export_device_scope("cpu"):
        ...     pass
    """
    export_device = torch.device(device)
    if export_device.type == "cuda" and torch.cuda.is_available():
        return torch.cuda.device(export_device)
    return contextlib.nullcontext()


def _move_model_context_to_device(model_ctx: Any) -> None:
    """Move model weights to the target device recorded in *model_ctx*.

    ``_build_model_context`` intentionally keeps the ``nn.Module`` on CPU so that ``RFDETR.__init__`` does not
    initialise CUDA (which would prevent DDP strategies from forking in notebook environments).  This helper performs
    the deferred ``.to(device)`` on first use.

    An index-less CUDA target is resolved to a concrete device (``cuda`` -> ``cuda:0``) on the first call that needs it,
    and that device is recorded back on *model_ctx* so every later caller agrees on one GPU.

    It is safe to call on duck-typed stand-ins (e.g. ``SimpleNamespace``); the function silently returns when the
    expected attributes are missing.
    """
    if getattr(model_ctx, "device", None) is None:
        return
    inner = getattr(model_ctx, "model", None)
    if inner is None or not hasattr(inner, "parameters"):
        return
    # Several threads sharing one model (e.g. one channel per thread) can reach their first ``predict()`` together.
    # The device check runs under this module's lock: ``nn.Module.to()`` rewrites parameters one by one, so a lock-free
    # check can see the first parameter already on ``target`` while later ones are still moving and let inference start
    # on a half-moved model. Callers that arrive mid-move wait here until it has finished, then find nothing left to do.
    # The lock is keyed on ``inner`` rather than on ``model_ctx``, because ``inner`` owns the raced storage.
    with _device_move_lock(inner):
        # Read the target under the lock: the first caller to resolve a CUDA index records it below, and a thread
        # that waited here must adopt that agreed device rather than the one it read on the way in.
        target = model_ctx.device
        if isinstance(target, str):
            target = torch.device(target)
        if target.type == "cuda" and target.index is None:
            # An index-less ``torch.device("cuda")`` never compares equal to the indexed device (e.g. ``cuda:0``) a
            # real parameter reports once placed, even when they name the same physical GPU — resolve it to the index
            # ``.to("cuda")`` would actually place on, so the check below can detect "already on the right device" and
            # skip re-moving every parameter on every call. The resolved device is recorded on the context because
            # ``torch.cuda.current_device()`` is per-thread: two threads with different ``torch.cuda.set_device()``
            # selections would otherwise each compute their own target, each find the weights on the other's GPU, and
            # move the whole model back and forth on every call. Resolving here rather than in
            # ``_build_model_context`` keeps CUDA uninitialised during ``RFDETR.__init__`` (see above).
            target = torch.device(target.type, torch.cuda.current_device())
            model_ctx.device = target
        # Every parameter is checked, not just the first: ``nn.Module.to()`` has no rollback, so a move that raises
        # part-way (a CUDA OOM on a large variant, say) leaves the parameters it already rewrote on ``target`` and the
        # rest behind. Reading only the first one would report that module as moved and run inference across two
        # devices. Re-running the move instead is safe — a per-parameter ``.to()`` onto the device it already sits on
        # is a no-op — and the reads are cheap next to the millisecond-scale call they guard. Also how a module moved
        # back to CPU by ``export()`` / ``evaluate()`` is detected: the real devices are re-read on every call.
        if all(param.device == target for param in inner.parameters()):
            return
        # Prediction batches run under ``@torch.inference_mode()`` and call ``_prediction_context()``, which carries
        # ``@_ensure_model_on_device``, so the deferred move can run while inference mode is active.  Tensors
        # materialised by ``.to()`` under inference mode become *inference tensors*: they can never require
        # gradients, so a later ``train()`` or auto-batch probe would silently produce no gradients.  Disable
        # inference mode for the move so deferred device placement is safe regardless of decorator order.
        with torch.inference_mode(False):
            model_ctx.model = inner.to(target)


def _ensure_model_on_device(method: Callable[Concatenate[Any, _P], _R]) -> Callable[Concatenate[Any, _P], _R]:
    """Decorate RF-DETR instance methods that require lazy model device placement.

    The wrapped method receives the same arguments and return value as the original method. Before calling it, the
    decorator moves ``self.model.model`` to ``self.model.device`` if the model context is available and the weights are
    still on a different device. This keeps public inference methods clean while preserving deferred CUDA initialization
    during ``RFDETR.__init__``.
    """

    @wraps(method)
    def wrapper(self: Any, *args: _P.args, **kwargs: _P.kwargs) -> _R:
        _move_model_context_to_device(getattr(self, "model", None))
        return method(self, *args, **kwargs)

    typed_wrapper = cast("Callable[Concatenate[Any, _P], _R]", wrapper)
    return typed_wrapper


def _restore_resolution_on_failure(method: _TrainMethod) -> _TrainMethod:
    """Restore the detector's resolution metadata if training raises before the trained weights are adopted.

    Once the trained weights replace ``self.model.model`` they lie on the new positional grid, so a later error keeps
    the new resolution metadata that matches them.

    Args:
        method: Training method whose resolution changes are guarded.
    """

    @wraps(method)
    def wrapper(self: RFDETR, **kwargs: Any) -> None:
        """Snapshot resolution metadata and restore it if the method raises."""
        missing: Any = object()
        model_config = getattr(self, "model_config", None)
        resolution = getattr(model_config, "resolution", missing)
        positional_encoding_size = getattr(model_config, "positional_encoding_size", missing)
        model = getattr(self, "model", None)
        model_args = getattr(model, "args", None) if model is not None else None
        model_resolution = getattr(model, "resolution", missing)
        args_resolution = getattr(model_args, "resolution", missing)
        args_pe = getattr(model_args, "positional_encoding_size", missing)
        weights = getattr(model, "model", missing)

        try:
            method(self, **kwargs)
        except BaseException:
            if model is not None and getattr(model, "model", missing) is not weights:
                # The trained weights already replaced the live model: they lie on the new grid, so keep its metadata.
                raise
            if model_config is not None and resolution is not missing:
                model_config.resolution = resolution
            if model_config is not None and positional_encoding_size is not missing:
                model_config.positional_encoding_size = positional_encoding_size
            if model is not None:
                if model_resolution is not missing and hasattr(model, "resolution"):
                    model.resolution = model_resolution
                # Training replaces model.args after fit, before the final config write.
                model_args = getattr(model, "args", None)
                if model_args is not None:
                    if args_resolution is not missing and hasattr(model_args, "resolution"):
                        model_args.resolution = args_resolution
                    if args_pe is not missing and hasattr(model_args, "positional_encoding_size"):
                        model_args.positional_encoding_size = args_pe
            raise

    return cast("_TrainMethod", wrapper)


def _prepare_run_config(
    detector: RFDETR, *, for_eval: bool = False, **kwargs: Any
) -> tuple[TrainConfig, str | None, list[int] | None]:
    """Absorb the special run kwargs and build a :class:`~rfdetr.config.TrainConfig`.

    Shared by :meth:`RFDETR.train` and :meth:`RFDETR.evaluate` so both accept exactly the same keyword arguments.
    Handles the kwargs that are not plain ``TrainConfig`` fields: ``device`` (mapped to PyTorch Lightning
    accelerator/devices), and
    ``resolution`` (a ``ModelConfig`` field applied to ``detector.model_config`` in place, with the positional-encoding
    size and cached inference context kept in sync). Square resolutions are stored as a single side length.
    Remaining kwargs are forwarded to :meth:`RFDETR.get_train_config`. Auto-batch probing resolves
    ``batch_size="auto"`` for training.
    ``model_config.model_name`` is set to the concrete subclass name.

    Defined at module scope (rather than as a method) so that :meth:`RFDETR.train` / :meth:`RFDETR.evaluate`, which are
    unit-tested by calling the unbound method with a ``MagicMock`` ``self``, still run the real preprocessing: a
    module-level function is not intercepted by the mock, so no per-test monkeypatching of this helper is needed.

    Args:
        detector: The :class:`RFDETR` instance whose ``model_config`` and model context the run targets.
        for_eval: When ``True`` (set by :meth:`RFDETR.evaluate`), ``batch_size="auto"`` is not resolved by probing —
            the probe forces train mode and runs a forward+backward pass to size for the *training* memory envelope
            (retained activations and gradients), which both wastes compute on a call that never backprops and
            under-sizes the eval batch relative to what a no-grad forward pass can actually fit. Falls back to
            :attr:`TrainConfig.batch_size`'s default instead.
        **kwargs: Keyword arguments accepted by :meth:`RFDETR.train` / :meth:`RFDETR.evaluate`.

    Returns:
        ``(train_config, accelerator, devices)`` where ``accelerator`` / ``devices`` are PTL trainer kwargs derived
        from the ``device`` kwarg (``None`` when ``device`` was not provided).

    Raises:
        ValueError: If ``resolution`` is not a positive integer or ``(height, width)`` pair of positive integers, or
            is not divisible by ``patch_size * num_windows`` for the model variant.
    """
    # Imported eagerly (not only under batch_size="auto") so a broken/absent training
    # submodule surfaces its original ModuleNotFoundError here rather than being masked.
    from rfdetr.training.auto_batch import (
        _auto_batch_probe_device,
        _require_cuda_auto_batch,
        resolve_auto_batch_config,
    )
    from rfdetr.training.trainer import _requests_multiple_devices

    # Parse `device` kwarg and map it to PTL accelerator/devices.
    # Supports torch-style strings and torch.device (e.g. "cuda:1").
    _device = kwargs.pop("device", None)
    # Local import: detr imports this module.
    from rfdetr.detr import RFDETR

    _accelerator, _devices = RFDETR._resolve_trainer_device_kwargs(_device)

    # Apply resolution override to model_config before building the train config.
    # resolution is a ModelConfig field, not a TrainConfig field, so we pop it
    # here to avoid it being silently ignored by TrainConfig.
    _resolution = kwargs.pop("resolution", None)
    if _resolution is not None:
        try:
            _height, _width = as_pair(_resolution)
        except ValueError as error:
            raise ValueError(
                "resolution must be a positive integer or a (height, width) pair of positive integers"
            ) from error
        _resolution = _height if _height == _width else (_height, _width)
        block_size = detector.model_config.patch_size * detector.model_config.num_windows
        if _height % block_size != 0 or _width % block_size != 0:
            raise ValueError(
                f"resolution={_resolution} is not divisible by "
                f"patch_size ({detector.model_config.patch_size}) * num_windows "
                f"({detector.model_config.num_windows}) = {block_size}. "
                f"Choose a resolution that is a multiple of {block_size}."
            )
        # Smart PE update: only recompute positional_encoding_size when the
        # current config derives it formulaically (PE == resolution // patch_size).
        # Configs with a pretrained-specific PE (e.g. RFDETRBase uses DINOv2's
        # PE=37 at 518 px, training at 560 px) must not have PE silently changed
        # — doing so causes shape mismatches when loading pretrained checkpoints.
        _patch_size = detector.model_config.patch_size
        _current_pe = detector.model_config.positional_encoding_size
        _current_height, _current_width = as_pair(detector.model_config.resolution)
        new_pe: int | tuple[int, int]
        if as_pair(_current_pe) == (_current_height // _patch_size, _current_width // _patch_size):
            # Formula-derived: update PE proportionally to the new resolution (an int while the grid is square).
            new_pe = (_height // _patch_size, _width // _patch_size)
            if new_pe[0] == new_pe[1]:
                new_pe = new_pe[0]
            detector.model_config.positional_encoding_size = new_pe
        else:
            # Pretrained-specific PE; leave it unchanged.
            new_pe = _current_pe
        detector.model_config.resolution = _resolution

        # Keep the cached inference/export context in sync with model_config so
        # predict()/export()/deployment all see the same resolution metadata.
        if hasattr(detector, "model") and detector.model is not None:
            if hasattr(detector.model, "resolution"):
                detector.model.resolution = _resolution
            model_args = getattr(detector.model, "args", None)
            if model_args is not None:
                if hasattr(model_args, "resolution"):
                    model_args.resolution = _resolution
                if hasattr(model_args, "positional_encoding_size"):
                    model_args.positional_encoding_size = new_pe
    if for_eval and kwargs.get("amp_dtype") == "fp8" and kwargs.get("batch_size") == "auto":
        # TrainConfig.validate_fp8_batch_size rejects amp_dtype="fp8" with batch_size="auto"
        # unconditionally, because auto-sizing probes the unconverted model — a real risk only
        # on the training path. evaluate() never runs that probe (see the for_eval branch below),
        # so substitute the eval default before construction; otherwise the validator raises
        # before for_eval is ever consulted.
        kwargs["batch_size"] = TrainConfig.model_fields["batch_size"].default
    config = detector.get_train_config(**kwargs)
    if config.batch_size == "auto" and for_eval:
        # The probe sizes for the *training* memory envelope (forward + retained activations +
        # backward), which evaluate() never needs and cannot benefit from — falls back to the
        # TrainConfig default micro-batch instead of running a wasted train-mode probe.
        default_batch_size = TrainConfig.model_fields["batch_size"].default
        logger.info(
            "[auto-batch] batch_size='auto' is a train-only feature; evaluate() uses the default "
            "micro-batch (%s) instead of probing.",
            default_batch_size,
        )
        config.batch_size = default_batch_size
    elif config.batch_size == "auto":
        # Lightning accepts signed integer strings as device counts. Canonicalize them before the
        # distributed check so every spelling of a multi-GPU count takes the same setup path.
        if _devices is None and isinstance(config.devices, str):
            try:
                config.devices = int(config.devices)
            except ValueError:
                pass
        selected_devices = config.devices if _devices is None else _devices
        selected_accelerator = config.accelerator if _accelerator is None else _accelerator
        if config.num_nodes > 1 or _requests_multiple_devices(selected_devices, selected_accelerator):
            if config.strategy.strip().lower() in _COORDINATED_AUTO_BATCH_STRATEGIES:
                _require_cuda_auto_batch(selected_accelerator)
                # Lightning must initialize DDP before ranks can agree on the probe result.
                detector.model_config.model_name = type(detector).__name__
                return config, _accelerator, _devices
            logger.warning(
                "[auto-batch] strategy=%r: sizing the batch without coordinating the ranks. Spawned workers all use "
                "the size measured on the first selected GPU; ranks started by a launcher each measure their own and "
                "can differ. Use strategy='auto' or 'ddp' to agree on one size, or set an integer batch_size.",
                config.strategy,
            )
        # The probe builds its criterion from model_config, so the dataset's keypoint schema must be in it already:
        # train() aligns it only after this function returns, and a probe on the pre-alignment schema sizes the batch
        # for the wrong number of keypoints. The alignment is idempotent, so train() repeating it changes nothing.
        if config.dataset_dir:
            detector._align_keypoint_schema_from_dataset(config)
        # The probe sizes the batch from one GPU's memory, so it runs on the GPU this process trains on: the run's
        # devices entry at this process's local rank. The current CUDA device is no guide, because Lightning switches
        # to the training GPU only inside trainer.fit(); here it is still cuda:0 in every process, so
        # train(device="cuda:1") and the second process of a devices=2 run used to size their batch on cuda:0.
        probe_device = _auto_batch_probe_device(
            config.accelerator if _accelerator is None else _accelerator,
            config.devices if _devices is None else _devices,
        )
        probe_model = detector.model.model
        home_device = None
        if probe_model is not None:
            home_device = next((param.device for param in probe_model.parameters()), None)
        try:
            if probe_model is not None:
                # A partial transfer can fail, so restoration must cover placement as well as probing.
                _locked_move(probe_model, probe_device)
            # As current device, as Lightning makes the training GPU inside trainer.fit(): the matcher's Triton kernel
            # launches on the current device and rejects tensors that live on another GPU.
            with torch.cuda.device(probe_device):
                auto_batch = resolve_auto_batch_config(
                    model_context=detector.model,
                    model_config=detector.model_config,
                    train_config=config,
                    devices=_devices,
                    probe_device=probe_device,
                )
        finally:
            # Training builds its own model and replaces this one when it ends. Left on the GPU, this copy would hold
            # a second set of weights there for the whole run, in memory the probe did not measure.
            if probe_model is not None and home_device is not None:
                _locked_move(probe_model, home_device)
        config.batch_size = auto_batch.safe_micro_batch
        config.grad_accum_steps = auto_batch.recommended_grad_accum_steps
        logger.info(
            "[auto-batch] resolved train config: batch_size=%s grad_accum_steps=%s effective_batch_size=%s",
            config.batch_size,
            config.grad_accum_steps,
            auto_batch.effective_batch_size,
        )
    detector.model_config.model_name = type(detector).__name__
    return config, _accelerator, _devices


def _save_dataset_grids(datamodule: Any, output_dir: str | Path) -> None:
    """Save sample grids from datasets that are ready for training."""
    try:
        from rfdetr.datasets.save_grids import DatasetGridSaver

        grids_output_dir = Path(output_dir) / "dataset_grids"
        DatasetGridSaver(datamodule.train_dataloader(), grids_output_dir, dataset_type="train").save_grid()
        DatasetGridSaver(datamodule.val_dataloader(), grids_output_dir, dataset_type="val").save_grid()
    except Exception:
        logger.warning("Failed to save dataset grids; training will continue without them.", exc_info=True)


def _save_training_config(config: TrainConfig, model_config: ModelConfig, class_names: list[str] | None) -> None:
    """Write the run's complete configuration to ``training_config.json`` in the output directory.

    Called twice per run: once before training starts, so a run stopped with Ctrl-C or killed by a crash still
    leaves a record of how it was configured, and once after it finishes, which overwrites the first copy with the
    dataset-resolved class names. Both copies carry the same keys; the start-of-run one may hold ``class_names:
    null`` where the label space could not be read ahead of training.

    The serialized payload goes to a temporary file in the same directory and is moved over the final path with
    :func:`os.replace`, so a kill or a full disk mid-write leaves the previous complete copy in place instead of a
    truncated one — the start-of-run write overwrites the finished copy of an earlier run in the same output
    directory. A rewritten file keeps its permission bits; a new one gets the mode :func:`open` would give it. Nothing
    here can end a training run: every failure, serialization included, is logged and swallowed, since this file is
    provenance rather than part of training.

    Args:
        config: The resolved training configuration.
        model_config: The detector's model configuration, after dataset-derived alignment.
        class_names: Label space to record, or ``None`` when it could not be resolved.

    Examples:
        Writes to ``config.output_dir``, so this is documentation rather than a doctest:

        ```python
        _save_training_config(train_config, model_config, ["cat", "dog"])
        # -> writes output/training_config.json
        ```
    """
    try:
        complete_config = {
            "train_config": config.model_dump(),
            "model_config": model_config.model_dump(),
            "model_config_type": model_config.__class__.__name__,
            "class_names": class_names,
            "num_classes": len(class_names) if class_names else 0,
        }
        payload = json.dumps(complete_config, indent=2, default=str)
        os.makedirs(config.output_dir, exist_ok=True)
        # The temp file lives in the destination directory so os.replace stays on one filesystem (atomic); the
        # same shape as utilities.state_dict's checkpoint rewrite.
        tmp_path: str | None = None
        try:
            tmp_fd, tmp_path = _mkstemp_default_mode(config.output_dir, suffix=".tmp")
            with os.fdopen(tmp_fd, "w", encoding="utf-8") as tmp_file:
                tmp_file.write(payload)
                tmp_file.flush()
            _replace_keeping_mode(tmp_path, os.path.join(config.output_dir, "training_config.json"))
        finally:
            # Best-effort: after a successful replace the temp path is gone; after a failure it is stray.
            if tmp_path is not None and os.path.exists(tmp_path):
                with contextlib.suppress(OSError):
                    os.remove(tmp_path)
    except Exception:
        logger.warning("Could not save training_config.json to %s.", config.output_dir, exc_info=True)


def _resolve_resumed_optimizer_settings(config: TrainConfig) -> TrainConfig:
    """Order a resumed run's parameter-group settings before anything records its config (#1613).

    Defaults, then the checkpoint, then the caller: a learning-rate or weight-decay setting passed to ``train()`` wins,
    and one left out takes the value recorded in the checkpoint, so ``training_config.json``, written before
    ``trainer.fit``, already holds what the run trains with. ``RFDETRModelModule.on_load_checkpoint`` resolves the same
    order again from the checkpoint Lightning loads, logs it, and covers what this cannot read: a ``resume`` that names
    no file (a Lightning sentinel such as ``"last"``) or a file a weights-only ``torch.load`` refuses. A checkpoint
    without optimizer state (the lightweight ``.pth`` files) restarts the optimizer from the config, so it changes
    nothing here.

    Args:
        config: Config of the resumed run, with ``resume`` set. ``model_fields_set`` holds what the caller passed.

    Returns:
        The config to train with.
    """
    # rfdetr.training needs the train extra, which RFDETR.train() has already imported by now.
    from rfdetr.training.param_groups import _resolve_resumed_param_group_settings

    resume = str(config.resume)
    if not os.path.isfile(resume):
        return config
    try:
        # mmap: only the pickled metadata is read here; Lightning loads the tensors again inside trainer.fit().
        checkpoint = torch.load(resume, map_location="cpu", weights_only=True, mmap=True)
    except (RuntimeError, pickle.UnpicklingError) as exc:
        logger.debug("Could not read the training settings recorded in %s ahead of training: %s", resume, exc)
        return config
    if not isinstance(checkpoint, dict) or not checkpoint.get("optimizer_states"):
        return config
    return _resolve_resumed_param_group_settings(config, checkpoint)[0]
