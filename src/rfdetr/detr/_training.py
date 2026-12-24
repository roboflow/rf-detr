# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Prepare training and evaluation runs for the RF-DETR facade.

Purpose: Resolve run settings before Lightning starts and retain the configuration used for training.

Scope: Handle resolution overrides, auto-batch probes, optimizer settings on resume and run artifacts.

Usage: Import these helpers from the facade. Keep training-only imports local so inference needs no Lightning install.

Outputs: Return the resolved config and device settings, and write training_config.json and optional dataset grids.

Failure: Invalid settings propagate. Artifact failures are logged. A failed training call restores resolution metadata
unless the model has already adopted the new weights.

Used by: RFDETR.train, RFDETR.evaluate and distributed auto-batch setup.
"""

from __future__ import annotations

import contextlib
import json
import os
import pickle
from collections.abc import Callable
from functools import wraps
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypeVar, cast

import torch

from rfdetr.config import ModelConfig, TrainConfig
from rfdetr.utilities.files import _mkstemp_default_mode, _replace_keeping_mode
from rfdetr.utilities.logger import get_logger
from rfdetr.utilities.shapes import as_pair

if TYPE_CHECKING:
    from rfdetr.detr import RFDETR

logger = get_logger()

_TrainMethod = TypeVar("_TrainMethod", bound=Callable[..., None])

#: Strategies whose ranks can agree on one ``batch_size="auto"`` value inside Lightning setup. A multi-GPU run with any
#: other strategy is sized by the launching process before its workers start, without coordinating the ranks.
_COORDINATED_AUTO_BATCH_STRATEGIES = frozenset(
    {"auto", "ddp", "ddp_find_unused_parameters_true", "ddp_find_unused_parameters_false"}
)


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
        resolution_fields = {"resolution", "positional_encoding_size"}
        originally_unset = (
            resolution_fields - model_config.model_fields_set if isinstance(model_config, ModelConfig) else set()
        )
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
            if isinstance(model_config, ModelConfig):
                # Restore whether the resolution and grid were supplied, as well as their values.
                model_config.model_fields_set.difference_update(originally_unset)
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
    # The facade imports this module before RFDETR is defined. Load training dependencies only at run setup.
    from rfdetr.detr import RFDETR
    from rfdetr.detr._runtime import _locked_move
    from rfdetr.training.auto_batch import (
        _auto_batch_probe_device,
        _require_cuda_auto_batch,
        resolve_auto_batch_config,
    )
    from rfdetr.training.trainer import _requests_multiple_devices

    # Parse `device` kwarg and map it to PTL accelerator/devices.
    # Supports torch-style strings and torch.device (e.g. "cuda:1").
    _device = kwargs.pop("device", None)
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
        # A PE marked as set was passed explicitly or restored as custom to the checkpoint: it stays even when it
        # happens to equal the derived value, as it does when model_config.resolution is assigned.
        _patch_size = detector.model_config.patch_size
        _current_pe = detector.model_config.positional_encoding_size
        _current_height, _current_width = as_pair(detector.model_config.resolution)
        new_pe: int | tuple[int, int]
        if "positional_encoding_size" not in detector.model_config.model_fields_set and as_pair(_current_pe) == (
            _current_height // _patch_size,
            _current_width // _patch_size,
        ):
            # Formula-derived: update PE proportionally to the new resolution (an int while the grid is square).
            new_pe = (_height // _patch_size, _width // _patch_size)
            if new_pe[0] == new_pe[1]:
                new_pe = new_pe[0]
            # The validated resolution and patch size determine this grid. Preserve the existing field provenance.
            object.__setattr__(detector.model_config, "positional_encoding_size", new_pe)
        else:
            # Explicit or pretrained-specific PE; leave it unchanged.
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
        DatasetGridSaver(datamodule._train_dataloader_for_grid(), grids_output_dir, dataset_type="train").save_grid()
        DatasetGridSaver(datamodule.val_dataloader(), grids_output_dir, dataset_type="val").save_grid()
    except Exception:
        logger.warning("Failed to save dataset grids; training will continue without them.", exc_info=True)


def _save_training_config(config: TrainConfig, model_config: ModelConfig, class_names: list[str] | None) -> None:
    """Write the run's complete configuration to ``training_config.json`` in the output directory.

    Called once before training starts, so a run stopped with Ctrl-C or killed by a crash still leaves a record of how
    it was configured, and once after it finishes, which overwrites the first copy with the dataset-resolved class
    names. Both copies carry the same keys; the start-of-run one may hold ``class_names: null`` where the label space
    could not be read ahead of training. A distributed ``batch_size="auto"`` run whose strategy coordinates the ranks
    calls it a third time, on rank 0 during ``trainer.fit`` setup: its start-of-run copy holds ``batch_size: "auto"``
    and the unresolved ``grad_accum_steps``, and this write records the values the ranks agreed on.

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
