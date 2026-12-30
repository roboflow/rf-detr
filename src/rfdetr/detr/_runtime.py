# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Device placement and compilation behind :class:`rfdetr.detr.RFDETR`."""

from __future__ import annotations

import contextlib
import threading
from collections.abc import Callable, Iterable, Iterator
from functools import wraps
from itertools import chain
from typing import Any, Concatenate, Literal, ParamSpec, TypeVar, cast
from weakref import WeakKeyDictionary

import torch

from rfdetr.models.backbone.dinov2_with_windowed_attn import _fold_layer_scales
from rfdetr.models.ops.modules.ms_deform_attn import MSDeformAttn
from rfdetr.utilities.package import is_installed
from rfdetr.utilities.tensors import _native_grid_sample

_P = ParamSpec("_P")


_R = TypeVar("_R")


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
        changes: dict[str, Any] = {setting: limit}
        with torch._dynamo.config.patch(**changes):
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
        # Every parameter and buffer is checked, not just the first: ``nn.Module.to()`` has no rollback, so a move that
        # raises part-way (a CUDA OOM on a large variant, say) leaves the tensors it already rewrote on ``target`` and
        # the rest behind — buffers possibly alone, as each module moves its parameters first. Reading less would report
        # that module as moved and run inference across two devices. Re-running the move instead is safe — a per-tensor
        # ``.to()`` onto the device it already sits on is a no-op — and the reads are cheap next to the
        # millisecond-scale call they guard. Also how a module moved back to CPU by ``export()`` / ``evaluate()`` is
        # detected: the real devices are re-read on every call. A stand-in without ``buffers()`` has none to check.
        buffers: Iterable[torch.Tensor] = getattr(inner, "buffers", tuple)()
        if all(tensor.device == target for tensor in chain(inner.parameters(), buffers)):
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
