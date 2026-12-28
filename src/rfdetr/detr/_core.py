# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""The :class:`RFDETR` class behind :mod:`rfdetr.detr`."""

from __future__ import annotations

import contextlib
import os
import tempfile
import warnings
from collections import defaultdict
from collections.abc import Callable, Iterable
from copy import copy, deepcopy
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, cast

import torch
from deprecate.messaging import deprecation_warning

from rfdetr._namespace import _namespace_from_configs
from rfdetr._prediction.core import (
    PredictionContext,
    _predict_batch,
)
from rfdetr._prediction.types import _ImageInput, _ThresholdInput
from rfdetr.assets.coco_classes import COCO_CLASS_NAMES
from rfdetr.assets.model_weights import download_pretrain_weights, get_model_cache_dir
from rfdetr.config import ModelConfig, TrainConfig
from rfdetr.datasets._aug_utils import cycle_channel_stats
from rfdetr.datasets.webdataset.index import index_name, read_shard_index
from rfdetr.detr._checkpoint import load_from_checkpoint
from rfdetr.detr._export import _ExportMixin
from rfdetr.detr._labels import _DatasetLabelsMixin, _resume_file
from rfdetr.detr._runtime import (
    _CUDAGraphInferenceModel,
    _default_compile_backend,
    _device_move_lock,
    _ensure_model_on_device,
    _locked_move,
    _move_model_context_to_device,
    _raised_dynamo_recompile_limit,
    _rewrite_for_mps_prediction,
)
from rfdetr.detr._training import (
    _prepare_run_config,
    _resolve_resumed_optimizer_settings,
    _restore_resolution_on_failure,
    _save_dataset_grids,
    _save_training_config,
)
from rfdetr.inference import ModelContext, RFDETRInference, _build_model_context
from rfdetr.models.postprocess import PostProcess

# The lightweight package holds the symbol set; rfdetr.platform.models would import rfdetr_plus, which imports rfdetr.
from rfdetr.utilities.class_names import _task_of, prediction_labels
from rfdetr.utilities.compiler import torchscript_freeze, torchscript_trace
from rfdetr.utilities.distributed import _is_launcher_main_process, is_main_process
from rfdetr.utilities.keypoints import _is_bg_first_schema
from rfdetr.utilities.logger import get_logger
from rfdetr.utilities.shapes import as_pair

if TYPE_CHECKING:
    from supervision import ConfusionMatrix

    from rfdetr._prediction.types import _PredictionOutput

try:
    torch.set_float32_matmul_precision("high")
except Exception:
    pass

logger = get_logger()


#: Source and streaming options that only :meth:`RFDETRInference.predict` takes; ``RFDETR.predict`` refuses them
#: instead of silently ignoring them as other unknown keyword arguments.
_SOURCE_PREDICT_OPTIONS = frozenset({"stream", "batch", "vid_stride", "stream_buffer"})


def _trace_for_prediction(module: torch.nn.Module, example_input: torch.Tensor) -> torch.jit.ScriptModule:
    """Trace a prediction model without changing the caller's deterministic settings.

    Args:
        module: The model to trace.
        example_input: An input of the shape the predictor runs.

    Returns:
        The traced module.

    Examples:
        >>> traced = _trace_for_prediction(torch.nn.Identity(), torch.zeros(1, 3, 2, 2))
        >>> traced(torch.ones(1, 3, 2, 2)).shape
        torch.Size([1, 3, 2, 2])
    """
    # Tracing a module, not a plain function, gives a ScriptModule.
    return cast("torch.jit.ScriptModule", torchscript_trace(module, example_input))


class RFDETR(_ExportMixin, _DatasetLabelsMixin):
    """The base RF-DETR class implements the core methods for training RF-DETR models, running inference on the models,
    optimising models, and uploading trained models for deployment."""

    means = [0.485, 0.456, 0.406]
    stds = [0.229, 0.224, 0.225]
    size: str | None = None
    _model_config_class: type[ModelConfig] = ModelConfig
    _train_config_class: type[TrainConfig] = TrainConfig
    #: Memo for :meth:`_memoized_coco_categories`, emptied by every :meth:`train` like ``_keypoint_schema_cache``.
    _coco_categories_cache: dict[str, list[dict[str, Any]]]
    #: Confusion matrix computed by the most recent :meth:`evaluate` call.
    confusion_matrix: ConfusionMatrix | None = None

    def __init__(self, *, trust_checkpoint: bool = False, **kwargs: Any) -> None:
        """Initialize with ModelConfig fields as keyword arguments.

        Passes all remaining kwargs to the variant's ModelConfig. Unknown kwargs raise
        ``pydantic.ValidationError``. See the variant's config class for available
        parameters (e.g. ``RFDETRSmallConfig``).

        Args:
            trust_checkpoint: When ``True``, allow ``pretrain_weights`` to fall back to full
                pickle deserialization (``weights_only=False``) if safe loading fails. Set this
                only when ``pretrain_weights`` points to a checkpoint you explicitly trust (e.g.
                when called internally by :meth:`from_checkpoint`); left ``False`` by default for
                the ordinary construction path, which only ever downloads official Roboflow-hosted
                weights.
            **kwargs: ModelConfig field values (e.g. ``resolution``, ``num_classes``,
                ``pretrain_weights``, ``gradient_checkpointing``).

        Raises:
            ImportError: If ``backbone_lora=True`` is set, or ``pretrain_weights`` was saved by a
                ``backbone_lora=True`` run, and ``peft`` is not installed (``pip install "rfdetr[lora]"``).
        """
        self.model_config = self.get_model_config(**kwargs)
        self.maybe_download_pretrain_weights()
        self.model = self.get_model(self.model_config, trust_checkpoint=trust_checkpoint)
        self.callbacks: dict[str, list[Callable[..., Any]]] = defaultdict(list)

        self.means = list(self.means)
        self.stds = list(self.stds)

        # repeat means and stds for non-rgb images, the rule training normalization applies too
        if self.model_config.num_channels != 3:
            self.means = list(cycle_channel_stats(self.means, self.model_config.num_channels))
            self.stds = list(cycle_channel_stats(self.stds, self.model_config.num_channels))

        self.model.inference_model = None
        self._is_optimized_for_inference = False
        self._has_warned_about_not_being_optimized_for_inference = False
        self._optimized_has_been_compiled = False
        self._optimized_batch_size: int | None = None
        self._optimized_resolution: int | tuple[int, int] | None = None
        self._optimized_dtype: torch.dtype | None = None
        self._optimized_inplace = False
        self._has_been_trained = False
        self.confusion_matrix = None

    def maybe_download_pretrain_weights(self) -> None:
        """Download pre-trained weights if they are not already downloaded.

        Bare filenames (no directory component, e.g. ``rf-detr-base.pth``) are resolved to the model cache directory —
        set the ``RF_HOME`` environment variable to override the location; the full resolution order is documented
        on :func:`rfdetr.assets.model_weights.get_model_cache_dir`. Resolution happens in ``ModelConfig.expand_path``
        for explicitly-provided values, and here as a fallback for field defaults (which Pydantic does not validate by
        default).

        Paths that already contain a directory component are used as-is; the parent directory is created if it does not
        yet exist.
        """
        if self.model_config.pretrain_weights is None:
            return
        pretrain_weights = str(self.model_config.pretrain_weights)
        if not os.path.dirname(pretrain_weights):
            # Field default was not processed by expand_path — resolve to cache dir.
            cache_dir = get_model_cache_dir()
            os.makedirs(cache_dir, exist_ok=True)
            pretrain_weights = os.path.join(cache_dir, pretrain_weights)
        else:
            os.makedirs(os.path.dirname(pretrain_weights), exist_ok=True)
        self.model_config.pretrain_weights = pretrain_weights
        download_pretrain_weights(pretrain_weights)

    def get_model_config(self, **kwargs: Any) -> ModelConfig:
        """Retrieve the configuration parameters used by the model."""
        return self._model_config_class(**kwargs)

    @classmethod
    def from_checkpoint(cls, path: str | os.PathLike[str], *, trust_checkpoint: bool = False, **kwargs: Any) -> RFDETR:
        """Load an RF-DETR model from a training checkpoint, automatically inferring the model class.

        The correct subclass is resolved in order of preference:

        1. ``model_name`` key in the checkpoint (written by the PTL training
           stack since v1.7.0).
        2. ``pretrain_weights`` field in the checkpoint's ``args`` entry
           (legacy fallback for older checkpoints).
        3. The **filename** of *path* itself, used as a last resort when
           ``pretrain_weights`` is absent or an unset-like sentinel value
           (empty string, ``"none"``, or ``"null"``).  Starter weights
           published by Roboflow store ``pretrain_weights="none"`` in their
           ``args``; passing the canonical filename (e.g.
           ``rf-detr-small.pth``) lets ``from_checkpoint`` infer the class
           automatically.

        Both legacy ``argparse.Namespace`` checkpoints (produced by ``engine.py``) and dict-style checkpoints (produced
        by the PTL training stack) are supported.

        Args:
            path: Path to a checkpoint file (e.g. ``checkpoint_best_total.pth``, or ``last.ckpt`` for the latest
                non-EMA weights of a run).
            trust_checkpoint: When ``True``, fall back to ``weights_only=False``
                (full pickle) if safe deserialization fails.  Only set this for
                checkpoints from fully trusted sources; the default ``False``
                keeps the safe loading path and raises if it cannot succeed.
                Applies to both the initial checkpoint read here and the
                constructor's own reload of the same file via
                :func:`~rfdetr.models.weights.load_pretrain_weights`.
            **kwargs: Additional keyword arguments forwarded to the model
                constructor (e.g. ``accept_platform_model_license=True`` for XLarge / 2XLarge models).

                ``num_classes`` is resolved in this priority order:

                1. Explicit caller kwarg — always wins.
                2. Weight inference from ``class_embed.weight`` shape in the checkpoint
                   (``shape[0] - 1``, since the head includes a background class). This
                   overrides a stale ``model_config`` value written before fine-tuning
                   changed the class count.
                3. ``saved_model_config["num_classes"]`` from the checkpoint's
                   ``model_config`` entry — may be stale for older checkpoints.
                4. Legacy ``args["num_classes"]`` dict entry.
                5. Constructor default.

                In cases 2–5 the field is not recorded as a user-set override, so
                :meth:`train` can still adapt the detection head to the training
                dataset's class count.  Pass an explicit ``num_classes=N`` to pin
                the head and prevent adaptation.

                The checkpoint's other ``model_config`` fields (``resolution``,
                ``num_select``, ``dec_layers`` and the rest of the trained
                architecture) are restored the same way: an explicit caller kwarg
                always wins over the saved value.  A ``resolution`` passed without
                ``positional_encoding_size`` also replaces a saved grid that was
                derived from the saved resolution (``resolution // patch_size``)
                with the grid of the new resolution, and the saved positional
                embeddings are resized to it at load; a pretrained-specific grid is
                kept.  ``device`` and
                ``pretrain_weights`` are the two exceptions — *path* itself supplies
                the weights, and ``device`` is never restored, so the loading host's
                own default applies unless ``device=`` is passed, letting a
                GPU-trained checkpoint load on a CPU-only machine.  When the checkpoint carries no
                ``model_config`` at all (best-total files written before it was
                strip-preserved), the lost fields fall back to class defaults and a
                warning names them, together with the unstripped sibling checkpoint
                or ``training_config.json`` to recover them from.

        Returns:
            An instance of the appropriate :class:`RFDETR` subclass loaded from the checkpoint.

        Warning:
            By default this method attempts safe deserialization
            (``weights_only=True``).  Pass ``trust_checkpoint=True`` only for
            checkpoints from fully trusted sources, as it enables full pickle
            deserialization which can execute arbitrary code.

        Raises:
            FileNotFoundError: If *path* does not exist.
            OSError: If *path* exists but cannot be read.
            ValueError: If the model class cannot be inferred from ``model_name``,
                ``pretrain_weights``, or the checkpoint filename, or if *path* records no ``"args"`` at all — as
                ``last.ckpt`` and ``checkpoint_<epoch>.ckpt`` from rfdetr 1.11.0 and earlier are, and as
                :func:`~rfdetr.training.checkpoint.convert_legacy_checkpoint` output is.
            ImportError: If the checkpoint was saved by a ``backbone_lora=True`` run and ``peft``
                is not installed (``pip install "rfdetr[lora]"``).

        Examples:
            model = RFDETR.from_checkpoint("checkpoint_best_total.pth")
            model = RFDETRSmall.from_checkpoint("checkpoint_best_total.pth")
        """
        return load_from_checkpoint(cls, path, trust_checkpoint=trust_checkpoint, **kwargs)

    @staticmethod
    def _resolve_trainer_device_kwargs(device: Any) -> tuple[str | None, list[int] | None]:
        """Map a torch-style device specifier to PTL ``accelerator``/``devices`` kwargs.

        Args:
            device: A device specifier accepted by ``torch.device``.

        Returns:
            ``(accelerator, devices)`` where ``devices`` is ``None`` unless an explicit device index is provided (for
            example ``cuda:1``). ``device.type == "xla"`` maps to ``accelerator="tpu"`` -- PTL's accelerator
            registry has no ``"xla"`` string; ``"tpu"`` is its canonical name for the XLA backend.

        Raises:
            ValueError: If ``device`` is not a valid torch device specifier.
        """
        if device is None:
            return None, None
        try:
            resolved_device = torch.device(device)
        except (TypeError, ValueError, RuntimeError) as exc:
            raise ValueError(
                f"Invalid device specifier for train(): {device!r}. "
                "Expected values like 'cpu', 'cuda', 'cuda:0', or torch.device(...).",
            ) from exc

        if resolved_device.type == "cpu":
            return "cpu", None
        if resolved_device.type == "cuda":
            return "gpu", [resolved_device.index] if resolved_device.index is not None else None
        if resolved_device.type == "mps":
            return "mps", [resolved_device.index] if resolved_device.index is not None else None
        if resolved_device.type == "xla":
            # PTL's accelerator registry has no "xla" string -- "tpu" is its canonical name for
            # the XLA backend (torch.device("xla") is valid and .type is always "xla", even on
            # TPU; torch.device("tpu") itself raises RuntimeError). Bridge explicitly instead of
            # falling through to the auto-detection warning below.
            return "tpu", [resolved_device.index] if resolved_device.index is not None else None

        warnings.warn(
            f"Device type {resolved_device.type!r} is not explicitly mapped to a PyTorch Lightning "
            "accelerator; falling back to PTL auto-detection. Training may use an unexpected device.",
            UserWarning,
            stacklevel=2,
        )
        return None, None

    @_restore_resolution_on_failure
    def train(self, **kwargs: Any) -> None:
        """Train an RF-DETR model via the PyTorch Lightning stack.

        All keyword arguments are forwarded to :meth:`get_train_config` to build a :class:`~rfdetr.config.TrainConfig`.
        Several kwargs are absorbed and handled specially so that existing call-sites do not break:

        * ``resolution`` — updates the model's input resolution by mutating
          :attr:`model_config.resolution` in place before the train config is built. This change persists on
          :attr:`model_config` after :meth:`train` returns. The value must be a positive integer, or a ``(height,
          width)`` pair of them for a non-square input, divisible by ``patch_size * num_windows`` for the model
          variant; a :class:`ValueError` is raised otherwise.
          :attr:`model_config.positional_encoding_size` is also updated when the config derives it formulaically (``PE
          == resolution // patch_size``); configs with a pretrained-specific PE value (e.g. ``RFDETRBase`` uses DINOv2's
          PE=37 at 560 px) are left unchanged to preserve checkpoint compatibility, and so is a PE passed explicitly.
        * ``device`` — normalized via :class:`torch.device` and mapped to PyTorch
          Lightning trainer arguments. ``"cpu"`` becomes ``accelerator="cpu"``; ``"cuda"`` and ``"cuda:N"`` become
          ``accelerator="gpu"`` and optionally ``devices=[N]``; ``"mps"`` becomes ``accelerator="mps"``; ``"xla"``
          becomes ``accelerator="tpu"`` (PTL's canonical name for the XLA backend). Other valid torch device types
          fall back to PTL auto-detection and emit a :class:`UserWarning`.
        * ``notes`` — optional user-defined metadata (string, dict, list, or
          any JSON-serialisable value) stored under the ``"notes"`` key in every ``.pth`` checkpoint produced during
          training.  The value is also available inside ``args["notes"]`` for full provenance.  Pass the same value to
          :meth:`export` to embed it in the exported artifact's metadata as well.

        With ``resume`` pointing at a checkpoint that carries optimizer state, the optimizer's moments and the
        schedule's progress carry over, and the learning-rate and weight-decay settings (``lr``, ``lr_encoder``,
        ``lr_vit_layer_decay``, ``lr_component_decay``, ``weight_decay``) follow the order defaults, then the
        checkpoint, then the keyword arguments: one passed here wins, and one left out takes the value recorded in the
        checkpoint (#1613). Positional embeddings resized because the model's grid differs from the checkpoint's are
        the exception for the moments: they restart with fresh optimizer state.

        After training completes the underlying ``nn.Module`` is synced back onto ``self.model.model`` so that
        :meth:`predict` and :meth:`export` continue to work without reloading the checkpoint. When a best checkpoint was
        written, the module holds the weights of ``checkpoint_best_total.pth``, the model selected on validation, rather
        than the final epoch's.

        Raises:
            ImportError: If training dependencies are not installed. Install with
                ``pip install "rfdetr[train,loggers]"``.
            ValueError: If ``resolution`` is not a positive integer or ``(height, width)`` pair of positive integers,
                or is not divisible by ``patch_size * num_windows`` for the model variant.
            RuntimeError: If ``batch_size="auto"`` and the run does not train on a CUDA GPU, as with ``device="cpu"``
                or on a host without CUDA.
        """
        # The training stack lives in the `rfdetr[train]` extras group — a missing
        # `pytorch_lightning` (or any other training-extras package) causes the import to fail,
        # and the remediation is `pip install "rfdetr[train,loggers]"`.
        try:
            from rfdetr.training import RFDETRDataModule, RFDETRModelModule, build_trainer
        except ModuleNotFoundError as exc:
            # Preserve internal import errors so packaging/regression issues in
            # rfdetr.* are not misreported as missing optional extras.
            if exc.name and exc.name.startswith("rfdetr."):
                raise
            raise ImportError(
                "RF-DETR training dependencies are missing. "
                'Install them with `pip install "rfdetr[train,loggers]"` and try again.',
            ) from exc

        if getattr(self, "_has_been_trained", False):
            warnings.warn(
                "Calling train() on a model that has already been trained or loaded from a checkpoint. "
                "The new training run will start from the original pretrained weights (pretrain_weights), "
                "NOT from the in-memory trained state. To continue training, pass resume=<checkpoint_path>.",
                UserWarning,
                stacklevel=3,
            )

        # The dataset at a path may have been replaced since the last run, so what was read from it is shared within
        # one run only.
        self._coco_categories_cache = {}
        self._keypoint_schema_cache = {}

        # Absorb the special train/evaluate kwargs (device, resolution, deprecated knobs),
        # build the TrainConfig, and resolve any auto batch size.  Shared with evaluate()
        # so both accept exactly the same keyword arguments.
        config, _accelerator, _devices = _prepare_run_config(self, **kwargs)
        # Before anything records the config: training_config.json and every checkpoint describe the resolved one.
        if config.resume:
            config = _resolve_resumed_optimizer_settings(config)

        # Inspect lightweight resume metadata before writing a new training_config.json.
        if config.resume:
            # BestModelCallback's four lightweight checkpoint files (unlike the trainer's own
            # `last.ckpt` / `checkpoint_<epoch>.ckpt`, which retain full PTL state) intentionally
            # omit optimizer/LR-scheduler state to stay small — see
            # BestModelCallback._build_checkpoint_payload. They retain model weights, epoch
            # metadata, and per-callback state only when the resumed callback configuration
            # matches the saved keys. Checkpoints written before callback-state persistence have
            # no such state. Best-score tracking additionally requires exactly the original
            # output_dir because of PTL's ModelCheckpoint.load_state_dict() dirpath gate.
            # Flag the optimizer/scheduler gap explicitly instead of letting it pass silently.
            _light_checkpoint_names = frozenset(
                {"checkpoint_best_regular.pth", "checkpoint_best_ema.pth", "checkpoint_best_total.pth", "last_ema.pth"}
            )
            if Path(config.resume).name in _light_checkpoint_names:
                from rfdetr.utilities.io import _safe_torch_load

                # checkpoint.get("callbacks") is None-checked by PTL's own
                # _call_callbacks_load_state_dict(), which no-ops (skipping every callback's
                # restoration) when the key is absent or empty. Checkpoints written before
                # BestModelCallback._build_checkpoint_payload started persisting per-callback state
                # — or from a run where every registered callback happened to have empty state —
                # are exactly this case, so peek at the file rather than let the warning below
                # overclaim a restoration that silently does not happen.
                _resume_ckpt = _safe_torch_load(config.resume)
                _has_callback_state = bool(_resume_ckpt.get("callbacks"))
                del _resume_ckpt
                _resume_dir = Path(config.resume).resolve().parent
                _configured_output_dir = Path(config.output_dir).resolve()
                _best_score_restores = _resume_dir == _configured_output_dir

                if _has_callback_state:
                    logger.warning(
                        "resume=%r points at one of BestModelCallback's lightweight checkpoints, "
                        "which intentionally omit optimizer/LR-scheduler state to stay small. "
                        "Model weights and epoch count will resume. Callback state can restore only "
                        "for matching configured callbacks; the optimizer and LR scheduler restart cold. "
                        "To resume with optimizer/scheduler state too, pass the trainer's full "
                        "checkpoint instead (e.g. %s/last.ckpt or %s/checkpoint_<epoch>.ckpt).",
                        config.resume,
                        config.output_dir,
                        config.output_dir,
                    )
                else:
                    logger.warning(
                        "resume=%r points at one of BestModelCallback's lightweight checkpoints, "
                        "which intentionally omit optimizer/LR-scheduler state to stay small. "
                        "Model weights and epoch count will resume, but this particular file has no "
                        "saved callback state (it predates callback-state persistence, or every "
                        "registered callback had nothing to save), so best-score tracking, EMA, and "
                        "early-stopping state all restart cold this run too — not just the "
                        "optimizer and LR scheduler. To resume with full state, pass the trainer's "
                        "full checkpoint instead (e.g. %s/last.ckpt or %s/checkpoint_<epoch>.ckpt).",
                        config.resume,
                        config.output_dir,
                        config.output_dir,
                    )

                # BestModelCallback always writes these four files directly under its own
                # `dirpath` (== output_dir at save time; see BestModelCallback.__init__ and
                # _build_checkpoint_payload). PTL's ModelCheckpoint.load_state_dict() only
                # restores best_model_score/best_k_models/kth_value/last_model_path when the
                # resumed dirpath matches the checkpoint's saved dirpath exactly (model_checkpoint.py,
                # installed pytorch-lightning) — with a different output_dir this run only recovers
                # best_model_path, so the first metric logged after resume looks like an automatic
                # improvement over an empty best_model_score. Only worth flagging when there was
                # callback state to lose in the first place.
                if _has_callback_state and not _best_score_restores:
                    logger.warning(
                        "resume=%r was written under %s but output_dir=%r points elsewhere. "
                        "PyTorch Lightning only restores best_model_score/best_k_models when "
                        "output_dir matches the checkpoint's original directory exactly — with "
                        "this output_dir, best-score tracking (BestModelCallback's high-water "
                        "mark) restarts fresh in the new directory instead of resuming. Set "
                        "output_dir=%r to keep it.",
                        config.resume,
                        _resume_dir,
                        config.output_dir,
                        str(_resume_dir),
                    )

        # Auto-detect num_classes from the training dataset and align model_config.
        # This must run before RFDETRModelModule is constructed so that weight loading
        # inside the module uses the correct (dataset-derived) class count.
        checkpoint_path = config.resume or None
        dataset_dir = getattr(config, "dataset_dir", None)
        if dataset_dir:
            self._align_keypoint_schema_from_dataset(config)
            if config.dataset_file in ("coco", "o365"):
                resume_file = _resume_file(config.resume, config.output_dir)
                if resume_file:
                    checkpoint_path = str(resume_file)
                self._align_num_classes_from_dataset(dataset_dir, config.dataset_file, resume_file)
            else:
                self._align_num_classes_from_dataset(dataset_dir, config.dataset_file)

        # Record the run's configuration before anything expensive starts, so a run interrupted while the model is
        # built, while dataset grids render, or during training itself still leaves one behind (#1493). Rewritten
        # after trainer.fit() with the dataset's class names. Both configs are final here: the alignment above is
        # the last thing that mutates them, and neither module construction nor build_trainer touches them.
        #
        # The dataset's class names are not known until the datamodule builds a dataset inside fit(), so read the
        # label space straight off disk instead: from the train shard index when dataset_file="webdataset" trains from
        # packed shards, else from the COCO/YOLO readers. Best-effort on the same exception tuple as the num_classes
        # alignment above: a layout none of these understand records class_names: null until the post-fit write fills
        # it in, rather than blocking training.
        #
        # Guarded on the launcher's environment rather than is_main_process(), which reports rank 0 in every
        # process until trainer.fit() initializes torch.distributed; several ranks would otherwise write this one
        # path at once, where a torn write can truncate a previous run's good copy. Same guard as the dataset-grid
        # block below.
        # Reject a class_names that setup("fit") would reject inside trainer.fit(), before anything records or acts on
        # it: the write below would save the rejected list, and PTL's _call_setup_hook starts every configured
        # logger's experiment (wandb.init(), an MLflow run) before it calls datamodule setup, leaving an orphan
        # crashed run behind. Runs on every rank, so none is left hanging in fit()'s first collective; keypoint mode
        # is skipped for the reason the read below is -- the slot layout needs a built dataset.
        if (
            getattr(config, "class_names", None) is not None
            and dataset_dir
            and not self.model_config.use_grouppose_keypoints
        ):
            from rfdetr.training.module_data import _check_class_names_match_dataset

            try:
                dataset_class_names, labels_remapped = RFDETR._dataset_label_space_on_disk(
                    dataset_dir,
                    config.dataset_file,
                    coco_categories=RFDETR._memoized_coco_categories(
                        self._coco_categories_cache, dataset_dir, config.dataset_file
                    ),
                )
            except (FileNotFoundError, ValueError, KeyError, OSError) as exc:
                # Best-effort, like the read below: an unreadable layout fails with a better message inside fit().
                logger.debug("Could not read class names from dataset '%s': %s", dataset_dir, exc)
                dataset_class_names, labels_remapped = None, False
            # Outside the except above: the ValueError this raises is the verdict, not a failed read.
            _check_class_names_match_dataset(config.class_names, dataset_class_names, labels_remapped=labels_remapped)

        pre_fit_class_names = None
        if _is_launcher_main_process():
            pre_fit_class_names = getattr(config, "class_names", None)
            # Keypoint mode stays null: the readers below return the detection basis (e.g. ['person']), but the
            # slot layout — a background-first schema such as [0, 17] pads a leading '' — is only known post-fit.
            if pre_fit_class_names is None and dataset_dir and not self.model_config.use_grouppose_keypoints:
                if config.dataset_file != "webdataset":
                    try:
                        # Reuses the parse the num_classes alignment above just did, when the layout is COCO.
                        pre_fit_class_names = RFDETR._load_classes(
                            dataset_dir,
                            dataset_file=config.dataset_file,
                            coco_categories=RFDETR._memoized_coco_categories(
                                self._coco_categories_cache, dataset_dir, config.dataset_file
                            ),
                        )
                    except (FileNotFoundError, ValueError, KeyError, OSError) as exc:
                        logger.debug("Could not read class names from dataset '%s': %s", dataset_dir, exc)
                        pre_fit_class_names = None
                elif (Path(dataset_dir) / index_name("train")).exists():
                    # A packed directory has no raw annotation file for _load_classes; its train shard index
                    # carries the categories under the same "remap"/"raw" convention the num_classes alignment
                    # above read. The tuple is wider than _detect_num_classes_for_training's own
                    # WebDatasetSplitUnavailableError guard on purpose: a corrupt index raises ValueError/KeyError
                    # from ShardIndex.from_json, and that must not block training either.
                    try:
                        pre_fit_class_names = read_shard_index(dataset_dir, "train").class_names()
                    except (FileNotFoundError, ValueError, KeyError, OSError) as exc:
                        logger.debug("Could not read class names from the shard index in '%s': %s", dataset_dir, exc)
            _save_training_config(config, self.model_config, pre_fit_class_names)
        else:
            # A non-zero launcher rank is the ordinary DDP case, but a non-zero task of a multi-task `srun` step
            # (SLURM_PROCID≠0) — e.g. a per-task sweep with devices=1, where every task is its own single-process
            # run — lands here too, writing neither this file nor the dataset grids. Say so at INFO, naming the
            # variable, rather than leaving an absent file with no explanation anywhere; WARNING would fire on
            # N-1 ranks of every ordinary DDP run.
            logger.info(
                "Not the launcher's main process (RANK=%s, SLURM_PROCID=%s); skipping the start-of-run "
                "training_config.json write.",
                os.environ.get("RANK"),
                os.environ.get("SLURM_PROCID"),
            )

        module = RFDETRModelModule(self.model_config, config)
        datamodule = RFDETRDataModule(self.model_config, config)

        # Guard on the launcher's environment rather than is_main_process() because torch.distributed is not yet
        # initialized here (it is set up inside trainer.fit()).  This used to read LOCAL_RANK alone, which let one
        # process per node through on multi-node runs and every process through under srun, which sets neither
        # LOCAL_RANK nor NODE_RANK.
        if config.batch_size != "auto" and config.save_dataset_grids and _is_launcher_main_process():
            # Outside the try: building the datasets is fatal to trainer.fit() below whatever happens here, so
            # catching its failure only relabels the real cause as a grid-save warning and then reports it twice.
            # The import stays inside, where a missing visualization dependency keeps costing only the grids.
            datamodule.setup("fit")
            _save_dataset_grids(datamodule, config.output_dir)
        elif config.batch_size != "auto" and config.save_dataset_grids:
            logger.info(
                "Not the launcher's main process (RANK=%s, SLURM_PROCID=%s); skipping the dataset-grid render.",
                os.environ.get("RANK"),
                os.environ.get("SLURM_PROCID"),
            )

        trainer_kwargs: dict[str, Any] = {"accelerator": _accelerator}
        if _devices is not None:
            trainer_kwargs["devices"] = _devices
        if config.batch_size == "auto":
            from rfdetr.training.auto_batch import _DistributedAutoBatch

            trainer_kwargs["extra_callbacks"] = [_DistributedAutoBatch(_devices, pre_fit_class_names)]
        trainer = build_trainer(config, self.model_config, **trainer_kwargs)
        trainer.fit(module, datamodule, ckpt_path=checkpoint_path)

        # Sync the trained weights back so predict() / export() see the updated model. BestModelCallback.on_fit_end
        # has loaded checkpoint_best_total.pth into it, so these are the selected weights, not the final epoch's.
        self.model.model = module.model
        # They were built for the config's resolution, which may have been assigned to `model_config` directly rather
        # than passed as `resolution=`; predict(), inference() and export() default to the one cached here.
        self.model.resolution = self.model_config.resolution
        # Rebuild model.args from the real training config (#1199): it was previously left as the
        # construction-time snapshot built from a dummy TrainConfig, so overrides like lr/lr_encoder
        # never appeared in model.model.__dict__['args'] even though the optimizer used them correctly.
        self.model.args = _namespace_from_configs(self.model_config, config)
        # Rebuild the postprocessor too: the run may have aligned the keypoint schema to the dataset, and the one
        # built at construction would decode the retrained head with the pretrained layout.
        self.model.postprocess = PostProcess(
            num_select=self.model.args.num_select,
            num_keypoints_per_class=self.model.args.num_keypoints_per_class,
            trace_alpha=self.model.args.postprocess_trace_alpha,
        )
        # Mark this instance as trained so a subsequent train() call warns that it will
        # restart from pretrain_weights rather than continue from the in-memory state.
        self._has_been_trained = True
        # Invalidate any compiled inference snapshot: it was built from the pre-training
        # weights and must not survive the model reassignment above.
        self.remove_optimized_model()
        # Sync class names: prefer explicit config.class_names, otherwise fall back to dataset (#509).
        config_class_names = getattr(config, "class_names", None)
        if config_class_names is not None:
            self.model.class_names = config_class_names
        else:
            dataset_class_names = getattr(datamodule, "class_names", None)
            if dataset_class_names is not None:
                self.model.class_names = dataset_class_names

        # Rewrite the configuration saved at the start of the run, now that the dataset's class names are known.
        # Guard to main process only to avoid races in distributed/multi-GPU training; unlike the start-of-run
        # write before trainer.fit(), torch.distributed is initialized here, so the global rank is authoritative.
        if is_main_process():
            _save_training_config(config, self.model_config, self.model.class_names)

    def evaluate(
        self,
        *,
        split: Literal["test", "val"] = "test",
        conf_threshold: float = 0.5,
        iou_threshold: float = 0.5,
        **kwargs: Any,
    ) -> dict[str, float]:
        """Evaluate the current model on a dataset split and return COCO metrics.

        Runs a single evaluation pass over the requested split via the PyTorch Lightning stack and returns the COCO
        metrics (mAP, mAR, and the macro-F1 sweep) computed by
        :class:`~rfdetr.training.callbacks.coco_eval.COCOEvalCallback`. The same metrics are also printed to the
        terminal. This works both directly after :meth:`train` and on a model loaded via :meth:`from_checkpoint` — the
        weights already held in memory are evaluated; no checkpoint file is re-loaded.

        Evaluation also builds a :class:`supervision.ConfusionMatrix`, stores it on :attr:`confusion_matrix`, prints a
        summary table to the terminal, and writes ``confusion_matrix_<split>.png``,
        ``confusion_matrix_<split>_normalized.png`` (when ``matplotlib`` is installed), and
        ``confusion_matrix_<split>.json`` into ``output_dir``.

        Apart from ``split``, ``conf_threshold``, and ``iou_threshold``, this method accepts exactly the same keyword
        arguments as :meth:`train` (``dataset_dir``, ``device``, ``resolution``, ``batch_size``, ``output_dir``,
        ``num_workers``, ...); they are handled identically via the shared :func:`_prepare_run_config`. This parity is
        for convenience — the same kwargs dict used for :meth:`train` can be reused here — not a guarantee every field
        has an effect. Training-only fields (``epochs``, ``lr``, ``weight_decay``, ``ema``, ``early_stopping``,
        ``run``, ``project``, ``checkpoint_interval``, ``tensorboard``/``wandb``/``mlflow``/``clearml``, and similar)
        are silently accepted and ignored: ``evaluate()`` runs through an eval-only trainer
        (``include_training_callbacks=False``) that never builds EMA, drop-path, checkpointing, early-stopping, or
        logger callbacks, so those fields have nothing to attach to.

        Unlike :meth:`train`, this method never adapts the detection head to the dataset: the model is evaluated exactly
        as configured. If the dataset's class layout differs from the model's, a :class:`UserWarning` is emitted and
        evaluation proceeds with the model's head unchanged. The extra logit at index ``num_classes`` is available for
        raw category IDs and legacy keypoint layouts with a reserved slot zero.

        Unlike :meth:`train`, a ``resolution`` override does **not** persist: :attr:`model_config` (and any cached
        ``model.resolution`` / ``model.args`` inference context) is restored to its pre-call values once the
        eval-only config copy has captured the override, so a later :meth:`predict` / :meth:`export` / :meth:`train`
        call is unaffected by an ``evaluate(resolution=...)`` call.

        Args:
            split: Which split to evaluate. ``"test"`` evaluates the ``test/`` folder (YOLO-format datasets — plain
                YOLO datasets and Roboflow exports whose detected format is YOLO — fall back to the ``valid/`` split,
                with a logged warning, when no ``test`` split can be resolved. A Roboflow export in COCO format has
                no such fallback and still raises ``FileNotFoundError`` when its ``test`` split is missing;
                COCO/Objects365 never attempt ``test`` and always evaluate ``valid/``) via ``trainer.test``;
                ``"val"`` evaluates the ``valid/`` folder via ``trainer.validate``.
            conf_threshold: Minimum prediction confidence threshold in ``[0.0, 1.0]`` used when building the confusion
                matrix. Defaults to ``0.5``.
            iou_threshold: Minimum IoU overlap threshold in ``[0.0, 1.0]`` used when matching predictions to ground
                truth for the confusion matrix. Defaults to ``0.5``.
            **kwargs: The same keyword arguments accepted by :meth:`train` — ``dataset_dir`` is required (here or
                already on the config), and the rest are forwarded to :func:`_prepare_run_config` /
                :meth:`get_train_config`.

        Returns:
            Mapping of metric name to value for the evaluated split, e.g. ``{"test/mAP_50_95": ..., "test/mAP_50": ...,
            "test/F1": ...}``. Per-class keys (``"test/AP/<class>"``) are included only when
            ``log_per_class_metrics=True`` (default ``False``). Empty when the trainer returns no metrics.

        Raises:
            ImportError: If training dependencies are not installed. Install with
                ``pip install "rfdetr[train,loggers]"``.
            ValueError: If ``split`` is not ``"test"`` or ``"val"``, or if ``conf_threshold`` / ``iou_threshold`` is
                not in ``[0.0, 1.0]``.
        """
        from rfdetr.models.weights import _live_pe_grid, interpolate_position_embeddings

        # Training extras (pytorch_lightning et al.) are optional; mirror train()'s import guard.
        try:
            from rfdetr.evaluation.confusion_matrix import validate_confusion_matrix_thresholds
            from rfdetr.training import ConfusionMatrixCallback, RFDETRDataModule, RFDETRModelModule, build_trainer
        except ModuleNotFoundError as exc:
            if exc.name and exc.name.startswith("rfdetr."):
                raise
            raise ImportError(
                "RF-DETR training dependencies are missing. "
                'Install them with `pip install "rfdetr[train,loggers]"` and try again.',
            ) from exc

        if split not in ("test", "val"):
            raise ValueError(f"split must be 'test' or 'val', got {split!r}.")
        conf_threshold, iou_threshold = validate_confusion_matrix_thresholds(conf_threshold, iou_threshold)
        self.confusion_matrix = None

        # Same kwarg handling as train() (device, resolution, deprecated knobs, auto-batch).  A `resolution`
        # override mutates `model_config`/`model.args` in place inside `_prepare_run_config` — intentional and
        # persistent for train(), but evaluate() is documented as inspection-only, so the mutation is snapshotted
        # here and restored once the eval-only config copy below has captured the overridden values it needs.
        _orig_resolution = self.model_config.resolution
        _orig_pe = self.model_config.positional_encoding_size
        resolution_fields = {"resolution", "positional_encoding_size"}
        originally_unset = resolution_fields - self.model_config.model_fields_set
        _live_model = getattr(self, "model", None)
        _live_args = getattr(_live_model, "args", None) if _live_model is not None else None
        _orig_model_resolution = getattr(_live_model, "resolution", None) if _live_model is not None else None
        _orig_args_resolution = getattr(_live_args, "resolution", None) if _live_args is not None else None
        _orig_args_pe = getattr(_live_args, "positional_encoding_size", None) if _live_args is not None else None
        try:
            config, _accelerator, _devices = _prepare_run_config(self, for_eval=True, **kwargs)

            # Build the module without re-loading pretrain weights, then transplant the
            # already-loaded in-memory weights into it (the reverse of train()'s final
            # `self.model.model = module.model`).  This evaluates the current weights and
            # never passes ``ckpt_path``, sidestepping PTL's loop-state restore on a bare .pth.
            eval_model_config = self.model_config.model_copy(update={"pretrain_weights": None})
        finally:
            self.model_config.resolution = _orig_resolution
            self.model_config.positional_encoding_size = _orig_pe
            # Validated assignment marks restored values as explicit, even when they were derived.
            self.model_config.model_fields_set.difference_update(originally_unset)
            if _live_model is not None:
                if hasattr(_live_model, "resolution"):
                    _live_model.resolution = _orig_model_resolution
                if _live_args is not None:
                    if hasattr(_live_args, "resolution"):
                        _live_args.resolution = _orig_args_resolution
                    if hasattr(_live_args, "positional_encoding_size"):
                        _live_args.positional_encoding_size = _orig_args_pe
        # Every weight is transplanted from the live model below, so skip fetching upstream encoder weights.
        module = RFDETRModelModule(eval_model_config, config, load_encoder_weights=False)

        # Free the original model's accelerator memory for the transplant -- otherwise the resident
        # original and the freshly built (randomly initialized) eval module are both on the accelerator
        # simultaneously (peak ~2x model memory), risking OOM on the largest variants right after train()
        # just fit them.  state_dict() below returns references into the live parameter tensors, so this
        # move is reflected in `source_state` regardless of call order; restored immediately once the eval
        # module has consumed the weights, before the (possibly slow) datamodule/trainer setup below.
        _original_device = getattr(self.model, "device", None)
        _moved_to_cpu = _original_device is not None and str(_original_device) != "cpu"
        source_model = self.model.model
        if source_model is None:
            raise RuntimeError("Cannot evaluate: the base model has been cleared by a previous inplace optimization.")
        if _moved_to_cpu:
            # Through ``_locked_move``: this is the live module, so the move must not overlap the deferred
            # first-use move a concurrent ``predict()`` may be running on the same parameters.
            source_model = _locked_move(source_model, "cpu")
            self.model.model = source_model
        try:
            source_state = source_model.state_dict()
            # Reconcile DINOv2 positional embeddings when a `resolution` override, or an assignment to `model_config`
            # since the model was built, changed the PE grid (no-op when unchanged), so the transplant works at the
            # evaluation resolution. The source grid comes from the live weights: the config may no longer match them.
            interpolate_position_embeddings(
                source_state, eval_model_config.positional_encoding_size, source_pe_size=_live_pe_grid(source_model)
            )
            module.model.load_state_dict(source_state)
        finally:
            if _moved_to_cpu:
                _move_model_context_to_device(self.model)
        # `self.model_config` was already restored to its pre-call values by the `finally` block above; a
        # `resolution` override only survives on `eval_model_config`, which is what actually built `module`.
        # The datamodule must use the same config so the dataloader resizes to the resolution being evaluated.
        datamodule = RFDETRDataModule(eval_model_config, config)

        # Warn (do not adapt) when the dataset class count differs from the model's head.
        stage = "test" if split == "test" else "validate"
        datamodule.setup(stage)
        dataset_class_names, labels_remapped = datamodule._dataset_label_space()
        num_classes = self.model_config.num_classes
        # YOLO labels are already contiguous. Raw COCO and raw shards can use all num_classes + 1 logits.
        raw_labels = not labels_remapped and config.dataset_file in ("coco", "o365", "webdataset")
        background_first = self.model_config.use_grouppose_keypoints and _is_bg_first_schema(
            self.model_config.num_keypoints_per_class
        )
        reserved_zero = background_first and dataset_class_names is not None and dataset_class_names[:1] == [""]
        if dataset_class_names is not None and len(dataset_class_names) not in (
            num_classes,
            num_classes + (raw_labels or reserved_zero),
        ):
            unit = "label slots" if raw_labels or reserved_zero else "classes"
            warnings.warn(
                f"Dataset '{config.dataset_dir}' has {len(dataset_class_names)} {unit} but the model has "
                f"num_classes={num_classes}. Evaluating with the model's head unchanged; "
                "class indices may not line up with the dataset.",
                UserWarning,
                stacklevel=2,
            )

        trainer_kwargs: dict[str, Any] = {"include_training_callbacks": False}
        if _accelerator is not None:
            trainer_kwargs["accelerator"] = _accelerator
        if _devices is not None:
            trainer_kwargs["devices"] = _devices
        trainer = build_trainer(config, self.model_config, **trainer_kwargs)
        cm_callback: ConfusionMatrixCallback | None = None
        trainer_callbacks = getattr(trainer, "callbacks", None)
        if isinstance(trainer_callbacks, list):
            fallback_names = getattr(self.model, "class_names", None)
            resolved_fallback = list(fallback_names) if isinstance(fallback_names, (list, tuple)) else None
            cm_callback = ConfusionMatrixCallback(
                output_dir=config.output_dir,
                conf_threshold=conf_threshold,
                iou_threshold=iou_threshold,
                segmentation=bool(
                    eval_model_config.segmentation_head and not eval_model_config.use_grouppose_keypoints
                ),
                fallback_class_names=resolved_fallback,
                num_classes=eval_model_config.num_classes,
            )
            trainer_callbacks.append(cm_callback)

        # The eval trainer intentionally has no logger; the metric callback still logs with
        # ``logger=True``, so PTL emits one "no logger configured" warning per metric.  Suppress
        # only that specific message — the metrics are still collected from the trainer's results.
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=".*no logger configured.*")
            if split == "test":
                results = trainer.test(module, datamodule)
            else:
                results = trainer.validate(module, datamodule)

        if cm_callback is not None:
            self.confusion_matrix = cm_callback.confusion_matrix

        return {key: float(value) for key, value in results[0].items()} if results else {}

    def inference(
        self,
        compile: bool = True,
        batch_size: int = 1,
        dtype: torch.dtype | str = torch.float32,
        *,
        compile_backend: Literal["torchscript", "cudagraph", "inductor"] | None = None,
    ) -> RFDETRInference:
        """Create an independent, optimized predictor from the current base weights.

        The returned predictor owns a snapshot of the weights, configuration, class names, normalization and
        postprocessor. Creating or using it leaves this model's weights, device, dtype, training mode and optimization
        state unchanged. Later training or edits to this model do not affect the snapshot. Do not mutate or train the
        source concurrently with snapshot creation. An existing legacy optimized runtime is not copied; the current
        base weights are the source of truth.

        On MPS, the snapshot samples deformable attention with the fused ``F.grid_sample`` and, for TorchScript and
        ``compile=False`` predictors, folds each DINOv2 LayerScale into the Linear layer before it. At float32 its
        predictions match the source model's to float rounding, not bit for bit; in half precision they can differ by
        more, while staying at least as close to float32 as the source's.

        Capture the return value and call ``predictor.predict(images)``. Calling ``model.predict(images)`` continues
        to use the source model. Each factory call allocates its own weight copy; release a predictor to release its
        runtime, or release the source model when only inference is needed. The former ``inplace`` option is removed.

        Args:
            compile: Compile the snapshot for fixed batch size and resolution. Set to ``False`` to use its eager
                export-mode forward, with a fixed resolution and flexible batch size.
            batch_size: Positive batch size for compilation. Ignored when ``compile=False``.
            dtype: Floating-point dtype for the snapshot, as a ``torch.dtype`` or its string name.
            compile_backend: ``None`` picks ``"cudagraph"`` on CUDA, ``"inductor"`` on MPS, when the installed
                PyTorch can compile for it, and ``"torchscript"`` everywhere else; ``compile=False`` ignores it.
                ``"torchscript"`` traces the snapshot. ``"cudagraph"`` additionally
                freezes the trace and captures its fixed-shape CUDA work for replay, cloning graph-owned outputs before
                returning them. It is CUDA-only and retains a graph-private memory pool. ``"inductor"`` uses
                ``torch.compile``, with ``mode="reduce-overhead"`` on CUDA and the default mode elsewhere, and warms up
                the result before returning. On CUDA, this includes a second call and synchronization for CUDA Graph
                Trees. Compilation support and setup cost
                depend on the installed PyTorch version and device. TorchScript freezing does not guarantee
                bit-identical numerics. Create CUDA graph predictors before serving threads start: capture synchronizes
                the device and empties process-wide CUDA and pinned-host caches.

        Returns:
            An inference-only facade owning the optimized snapshot.

        Raises:
            TypeError: If ``dtype`` is neither a floating-point dtype nor the name of a torch dtype.
            ValueError: If the dtype is non-floating, the backend is unknown, the compiled batch size is invalid,
                or CUDA graph compilation targets a non-CUDA device.
            RuntimeError: If the source has no base weights, or compilation/capture fails. A failed CUDA graph
                capture can leave CUDA random-number state unusable; restart the process before trying another backend.
            torch.cuda.OutOfMemoryError: If copying or compiling the snapshot exhausts device memory.

        Examples:
            Requires model weights; the predictor can be reused for multiple images.

            >>> from rfdetr import RFDETRSmall  # doctest: +SKIP
            >>> model = RFDETRSmall()  # doctest: +SKIP
            >>> predictor = model.inference(compile=False)  # doctest: +SKIP
            >>> detections = predictor.predict("image.jpg")  # doctest: +SKIP
        """
        if isinstance(dtype, str):
            try:
                dtype = getattr(torch, dtype)
            except AttributeError:
                raise TypeError(f"dtype must be a torch.dtype or a string name of a dtype, got {dtype!r}") from None
        if not isinstance(dtype, torch.dtype):
            raise TypeError(f"dtype must be a torch.dtype or a string name of a dtype, got {type(dtype)!r}")
        if not dtype.is_floating_point:
            raise ValueError(f"dtype must be a floating-point torch.dtype or string name of one, got {dtype}")
        if compile_backend not in (None, "torchscript", "cudagraph", "inductor"):
            raise ValueError(
                f"compile_backend must be 'torchscript', 'cudagraph', 'inductor' or None, got {compile_backend!r}"
            )
        if compile and (isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1):
            raise ValueError("batch_size must be a positive integer when compile=True.")
        device = torch.device(self.model.device)
        if compile_backend is None:
            compile_backend = _default_compile_backend(device)
        if compile and compile_backend == "cudagraph" and device.type != "cuda":
            raise ValueError("compile_backend='cudagraph' requires a CUDA device.")
        source_model = self.model.model
        if source_model is None:
            raise RuntimeError("Cannot create a predictor: the base model has been cleared. Reload the source model.")
        if device.type == "cuda" and device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())

        # Copy only prediction state, never training callbacks or a trainer which can retain the source model.
        # Exclude both weight-bearing entries while copying metadata, then clone the base module exactly once.
        snapshot = object.__new__(RFDETR)
        cuda_ctx = torch.cuda.device(device) if device.type == "cuda" else contextlib.nullcontext()
        with cuda_ctx:
            with _device_move_lock(source_model), torch.inference_mode(False):
                snapshot.model_config, snapshot.model, snapshot.means, snapshot.stds = deepcopy(
                    (self.model_config, self.model, self.means, self.stds),
                    {id(source_model): None, id(self.model.inference_model): None},
                )
                inference_model: Any = deepcopy(source_model)
            snapshot.model.device = device
            inference_model = inference_model.to(device=device)
            inference_model.eval()
            inference_model.export()
            # Cast before the MPS rewrites so LayerScale folds in the snapshot's dtype: folding a float16 source and
            # widening afterwards would keep products that underflowed in float16.
            inference_model = inference_model.to(dtype=dtype)
            if device.type == "mps":
                # The snapshot never runs backward.
                _rewrite_for_mps_prediction(
                    inference_model, fold_layer_scales=not (compile and compile_backend == "inductor")
                )
            if compile:
                dummy_input = torch.randn(
                    batch_size,
                    snapshot.model_config.num_channels,
                    *as_pair(snapshot.model.resolution),
                    device=device,
                    dtype=dtype,
                )
                if compile_backend in ("torchscript", "cudagraph"):
                    if device.type != "cpu" and getattr(inference_model, "segmentation_head", None) is not None:
                        # The owned prediction snapshot never runs backward. Its native upsample avoids the
                        # deterministic-backward decomposition that TorchScript cannot trace on accelerators.
                        inference_model.segmentation_head._native_prediction_upsample = True
                    inference_model = _trace_for_prediction(inference_model, dummy_input)
                    if compile_backend == "cudagraph":
                        # The existing CUDA parity/latency measurements use a frozen trace; retain that capture path.
                        inference_model = torchscript_freeze(inference_model)
                        inference_model = _CUDAGraphInferenceModel(inference_model, dummy_input, device)
                else:
                    with _raised_dynamo_recompile_limit():
                        # `reduce-overhead` only adds CUDA graph trees; elsewhere it records nothing and warns on
                        # compile.
                        # The predictor runs one fixed shape. Without `dynamic=False`, Dynamo marks sizes symbolic once
                        # an earlier predictor in the process compiled the same `forward` for another resolution, and
                        # the symbolic Metal kernels can exceed the 31-buffer argument limit and fail to compile.
                        inference_model = torch.compile(
                            inference_model,
                            mode="reduce-overhead" if device.type == "cuda" else "default",
                            dynamic=False,
                        )
                        with torch.inference_mode():
                            # `predict()` passes inference tensors, and dynamo guards on that: a warm-up input built
                            # outside inference mode makes the first prediction compile again.
                            warmup_input = dummy_input.clone()
                            inference_model(warmup_input)
                            if device.type == "cuda":
                                # CUDA Graph Trees reserve memory on the first call and record on the second.
                                inference_model(warmup_input)
                                torch.cuda.synchronize(device)

        snapshot.model.inference_model = inference_model
        snapshot._is_optimized_for_inference = True
        snapshot._has_warned_about_not_being_optimized_for_inference = False
        snapshot._optimized_has_been_compiled = compile
        snapshot._optimized_batch_size = batch_size if compile else None
        snapshot._optimized_resolution = snapshot.model.resolution
        snapshot._optimized_dtype = dtype
        snapshot._optimized_inplace = False
        return RFDETRInference._from_owned_model(snapshot)

    def remove_optimized_model(self) -> None:
        """Clear legacy optimization state on this RFDETR instance.

        Predictors returned by :meth:`inference` own independent runtimes; this method does not change or release them.
        Release the predictor itself when it is no longer needed. A legacy instance optimized destructively cannot
        recover its original module, so cleanup warns and leaves that state intact.
        """
        if getattr(self, "_optimized_inplace", False):
            warnings.warn(
                "remove_optimized_model() has no effect after inplace optimization — the original model "
                "cannot be restored because export() and dtype casting mutate it. "
                "Create or reload a new RFDETR instance instead.",
                UserWarning,
                stacklevel=2,
            )
            return
        self.model.inference_model = None
        self._is_optimized_for_inference = False
        self._optimized_has_been_compiled = False
        self._optimized_batch_size = None
        self._optimized_resolution = None
        self._optimized_dtype = None
        self._optimized_inplace = False

    @property
    def is_optimized_inplace(self) -> bool:
        """Report destructive optimization state retained by a legacy RFDETR instance.

        The snapshot factory :meth:`inference` never sets this flag on its source.
        """
        return getattr(self, "_optimized_inplace", False)

    def get_train_config(self, **kwargs: Any) -> TrainConfig:
        """Retrieve the configuration parameters that will be used for training."""
        return self._train_config_class(**kwargs)

    def get_model(self, config: ModelConfig, *, trust_checkpoint: bool = False) -> ModelContext:
        """Retrieve a model context from the provided architecture configuration.

        Args:
            config: Architecture configuration.
            trust_checkpoint: Forwarded to :func:`~rfdetr.inference._build_model_context` — set
                ``True`` only when ``config.pretrain_weights`` is a checkpoint the caller
                explicitly trusts (mirrors ``RFDETR.from_checkpoint(..., trust_checkpoint=True)``).

        Returns:
            ModelContext with model, postprocess, device, resolution, args, and class_names attributes.
        """
        return _build_model_context(config, trust_checkpoint=trust_checkpoint)

    @property
    def class_names(self) -> list[str]:
        """Retrieve the class names supported by the loaded model.

        Returns:
            A list of class name strings, 0-indexed.  When no custom class names are embedded in the checkpoint, returns
            the standard 80 COCO class names.
        """
        if hasattr(self.model, "class_names") and self.model.class_names is not None:
            return list(self.model.class_names)

        return list(COCO_CLASS_NAMES)

    def _ensure_eval_mode_for_unoptimized_inference(self) -> None:
        """Put the underlying module in eval mode before unoptimized inference.

        Inference must not run with dropout / batch-norm in training mode. The registered module tree is checked on
        every call, but ``eval()`` is only applied when at least one module is in training mode. This covers both a
        directly toggled submodule and ``train()`` reassigning ``self.model.model`` to the module returned by PyTorch
        Lightning (see ``train()``). The warning that the model is not optimized is emitted at most once, but gating the
        mode check behind that once-only warning would let a later ``predict()`` silently run with dropout active, so
        the two are independent.

        When ``_is_optimized_for_inference`` is ``True``, the method returns immediately — the compiled
        ``inference_model`` snapshot is already in eval mode and ``self.model.model`` is not used for inference.
        """
        if self._is_optimized_for_inference:
            return
        if not self._has_warned_about_not_being_optimized_for_inference:
            logger.warning(
                "Model is not optimized for inference. Latency may be higher than expected."
                " Create predictor = native_model.inference(...) and use predictor.predict(...)."
                " For a checkpoint, first load native_model = RFDETR.from_checkpoint(...).",
            )
            self._has_warned_about_not_being_optimized_for_inference = True
        # self.model.model is only cleared when optimized for inference (guarded by the early return above).
        model = self.model.model
        assert model is not None
        # ``eval()`` recursively reassigns ``training`` through ``nn.Module.__setattr__`` on every node. Reading the
        # existing flags still visits the tree when it is already in eval mode, but avoids those repeated assignments.
        # If the root is in training mode, ``any`` stops on its first item before ``eval()`` performs the required walk.
        if any(module.training for module in model.modules()):
            model.eval()

    def _runtime_info(self) -> dict[str, Any]:
        """Return native runtime policy and input constraints without preparing the model."""
        # _prediction_context moves the model to its device; reading runtime_info must not.
        config = self.model_config
        batch_size = self._optimized_batch_size if self._optimized_has_been_compiled else None
        spatial_size: tuple[int | None, int | None] = (None, None)
        if self._is_optimized_for_inference and self._optimized_resolution is not None:
            spatial_size = as_pair(self._optimized_resolution)
        return {
            "backend": "pytorch",
            "device": str(self.model.device),
            "task": _task_of(config),
            "input_shape": (batch_size, config.num_channels, *spatial_size),
            "default_shape": as_pair(self.model.resolution),
            "batch_size": batch_size,
            "max_batch_size": None,
        }

    @_ensure_model_on_device
    def _prediction_context(self) -> PredictionContext:
        """Read the live native model's prediction rules for one call."""
        labels = prediction_labels(self)
        if getattr(self.model, "args", None) is None and labels.class_names == list(COCO_CLASS_NAMES):
            logger.warning_once(
                "predict(): model has no 'args' attribute — COCO sparse-ID mapping cannot activate; "
                "class_ids are treated as 0-indexed (may be wrong for pretrained COCO checkpoints)"
            )
        return PredictionContext(
            config=self.model_config,
            device=self.model.device,
            default_shape=as_pair(self.model.resolution),
            means=self.means,
            stds=self.stds,
            class_names=labels.class_names,
            class_id_to_name=labels.class_id_to_name,
            num_classes=labels.num_classes,
            num_keypoints_per_class=labels.num_keypoints_per_class,
            postprocess=self.model.postprocess,
            run=self._run_inference_batch,
            prepare=self._ensure_eval_mode_for_unoptimized_inference,
            runtime_info={"backend": "pytorch", "device": str(self.model.device)},
            # A compiled snapshot runs only the batch size it was compiled for; eager models take any.
            batch_size=self._optimized_batch_size if self._optimized_has_been_compiled else None,
            # An optimized snapshot enforces its square resolution on every batch, compiled or not.
            fixed_resolution=self._optimized_resolution if self._is_optimized_for_inference else None,
        )

    def _run_inference_batch(self, batch_tensor: torch.Tensor) -> dict[str, torch.Tensor]:
        """Execute the current eager or optimized native model."""
        if self._is_optimized_for_inference:
            optimized_height, optimized_width = (
                (None, None) if self._optimized_resolution is None else as_pair(self._optimized_resolution)
            )
            if optimized_height != batch_tensor.shape[2] or optimized_width != batch_tensor.shape[3]:
                # this could happen if someone manually changes self.model.resolution after optimizing the model,
                # or if predict(shape=...) is used with a shape that doesn't match the compiled resolution.
                _restore_hint = (
                    " Use native_model.predict(..., shape=...) on the source model for a different resolution,"
                    " or create a new predictor from a source configured for that resolution."
                )
                raise ValueError(
                    f"Resolution mismatch. "
                    f"Model was optimized for resolution {optimized_height}x{optimized_width}, "
                    f"but got {batch_tensor.shape[2]}x{batch_tensor.shape[3]}." + _restore_hint,
                )
            if self._optimized_has_been_compiled:
                if self._optimized_batch_size != batch_tensor.shape[0]:
                    _restore_hint = (
                        " Create predictor = native_model.inference(batch_size=<new_batch_size>)"
                        " and use predictor.predict(...), or use native_model.predict(...) for flexible batches."
                    )
                    raise ValueError(
                        f"Batch size mismatch. "
                        f"Optimized model was compiled for batch size {self._optimized_batch_size}, "
                        f"but got {batch_tensor.shape[0]}." + _restore_hint,
                    )

        if self._is_optimized_for_inference:
            inference_model = self.model.inference_model
            assert inference_model is not None, "inference_model is set whenever _is_optimized_for_inference is True."
            predictions = inference_model(batch_tensor.to(dtype=self._optimized_dtype))
        else:
            model = self.model.model
            assert model is not None, "self.model.model is only cleared when optimized for inference."
            predictions = model(batch_tensor)
        if isinstance(predictions, tuple):
            return_predictions = {
                "pred_logits": predictions[1],
                "pred_boxes": predictions[0],
            }
            if len(predictions) == 3:
                # Distinguish optional keypoint vs mask tuple output for legacy compiled/export shims.
                if getattr(getattr(self.model, "args", None), "use_grouppose_keypoints", False):
                    return_predictions["pred_keypoints"] = predictions[2]
                else:
                    return_predictions["pred_masks"] = predictions[2]
            predictions = return_predictions
        return cast(dict[str, torch.Tensor], predictions)

    def predict(
        self,
        images: _ImageInput | Iterable[_ImageInput],
        threshold: _ThresholdInput = 0.5,
        shape: tuple[int, int] | None = None,
        patch_size: int | None = None,
        include_source_image: bool = True,
        *,
        antialias: bool = False,
        **kwargs: Any,
    ) -> _PredictionOutput:
        """Performs model inference on the input images.

        This method accepts a single image or an iterable of images (string or path-like file path, image URL string,
        PIL Image, NumPy array, or torch.Tensor) and runs them as one batch. For NumPy arrays and tensors, use RGB
        channel order with three-channel models and RGBA channel order with four-channel models.
        A torch.Tensor must already be normalized to values in the [0, 1] range and have the shape (C, H, W); a
        (B, C, H, W) tensor is split into B images of one batch. Videos, directories, globs, manifests, webcams and
        streams are not images: predict them through ``RFDETRInference(model).predict(...)``.

        Args:
            images:
                A single image or an iterable of images to process. Images can be provided as string or path-like
                file paths, URL strings, PIL Images, NumPy arrays, or torch.Tensors. Iterables other than lists and
                tuples are read into a list first. PIL and file inputs convert to grayscale for one-channel models,
                RGB for three-channel models and RGBA for four-channel models, which refuse an image without a
                fourth channel.
                HTTP(S) URL strings are downloaded with ``requests`` using a 30-second connect and read timeout,
                which does not bound the total download time. Redirects are followed, and the whole response body is
                read into memory with no size limit or host restriction. Pass only URLs you trust; for untrusted
                URLs, download and validate the image yourself and pass the decoded image instead.
            threshold:
                The confidence score a detection must exceed to be kept. A single float applies to every class. A
                :class:`~rfdetr.ClassThresholds`, such as ``ClassThresholds({"person": 0.35}, default=0.5)``, applies
                each class's own threshold to its detections, so that a class the model finds less reliably can be
                held to a different bar. It leaves out every detection that belongs to no entry of ``class_names``:
                the no-object slot of a fine-tuned model, the background slot of a legacy keypoint checkpoint, and the
                unused category IDs of a pretrained COCO model. A threshold of ``float("inf")`` drops every detection of
                that class.
            shape:
                Resize to ``(height, width)``; defaults to the model resolution. Both dimensions must be positive
                integers divisible by ``patch_size * num_windows``. Use the model's export resolution when applicable.
            patch_size:
                Backbone patch size for shape validation. Defaults to ``model_config.patch_size``.
            include_source_image:
                Whether to attach the original image to the returned prediction. Detection and segmentation outputs use
                ``detections.metadata["source_image"]``. Keypoint outputs use per-object
                ``key_points.data["source_image"]`` because Supervision ``KeyPoints`` currently has no collection-level
                metadata field. Defaults to ``True``. Set to ``False`` to reduce memory use when source images are not
                needed.
            antialias:
                Whether to use antialiasing during the inference resize. Match it to the resize the checkpoint was
                trained with. Keep this ``False`` for checkpoints trained with the antialias-free Albumentations
                pipeline, which is what the default CPU augmentation backend uses when ``rfdetr[augment]`` is
                installed. Set it to ``True`` for checkpoints trained with torchvision resizing: the Kornia/GPU
                augmentation backend, the CPU backend without ``rfdetr[augment]``, older RF-DETR releases, or
                antialiased platform preprocessing. Whether ``rfdetr[augment]`` was installed at training time
                therefore decides which setting a default-trained checkpoint expects.
                ``RFDETRInference`` uses the artifact metadata's ``resize_antialias`` by default for exported
                models; callers can override it with an explicit ``antialias`` argument. The lower-level
                ``rfdetr.export`` runtime preprocessing helpers always resize with ``antialias=False``.
                Defaults to ``False`` to preserve the existing inference behavior.
            **kwargs:
                Unknown keyword arguments are ignored with a FutureWarning. Passing them is deprecated since
                v1.12.0 and will raise TypeError in v2.0.0. The source options of
                :meth:`RFDETRInference.predict` (``stream``, ``batch``, ``vid_stride``, ``stream_buffer``) raise
                ``TypeError`` now.

        Returns:
            One result for a single image, or a list with one result per image for an iterable or a BCHW tensor.
            Detection and segmentation return :class:`~supervision.Detections`; keypoints return
            :class:`~supervision.KeyPoints` with ``xy`` coordinates.
            ``key_points.detection_confidence`` is the per-object score used by ``threshold``. For keypoint models this
            is the postprocessed detection score and, by default, includes normalized keypoint uncertainty fusion
            controlled by ``model_config.postprocess_trace_alpha``. ``key_points.keypoint_confidence`` is separate: it
            is a ``(num_detections, num_keypoints)`` array of per-keypoint findability scores decoded from the keypoint
            head, not a repeated copy of the detection score. When RF-DETR emits keypoint precision parameters,
            ``key_points.data["covariance"]`` stores per-keypoint pixel-scaled covariance matrices per unit normalized
            box area, with shape ``(num_detections, num_keypoints, 2, 2)``. Multiply by the box area divided by the
            image area to estimate pixel-space error covariance. ``key_points.data["xyxy"]`` stores the corresponding
            detection boxes as a ``(num_detections, 4)`` array in the same row order as ``key_points.xy`` because
            Supervision ``KeyPoints`` does not have a native bounding-box field. The ``data`` dict also contains
            ``class_name`` and ``source_shape`` as per-object arrays. When ``include_source_image=True`` for keypoint
            models, ``source_image`` is stored per object until Supervision supports collection-level metadata.

        Note:
            For ``Detections`` outputs, ``source_image`` moved from ``detections.data`` to ``detections.metadata``.
            Update detection callers reading ``detections.data["source_image"]`` to use
            ``detections.metadata["source_image"]``.

        Note:
            ``class_name`` mapping uses one of three modes depending on the checkpoint. For pretrained COCO checkpoints
            (detected when ``model.args.num_classes > len(class_names)`` and ``class_names`` matches
            ``COCO_CLASS_NAMES``), raw COCO category IDs (1–90, sparse) are looked up by category ID rather than by
            position — so ``class_id=18`` yields ``"dog"``, not ``class_names[18]``. For fine-tuned detection and
            segmentation models and active-first keypoint models, ``class_id`` is a 0-based index into
            ``class_names``. In the one-class preview keypoint setup, that means ``class_id=0`` is the foreground
            class and ``class_id=1`` is ``"__background__"``.
            Legacy keypoint checkpoints with ``args.num_keypoints_per_class[0] == 0`` use a background-first layout:
            slot 0 maps to ``"__background__"`` and foreground slots map to ``class_names`` in order.

        Note:
            A CPU tensor image is pinned before its transfer to a CUDA-device model, and that transfer is
            non-blocking; passing a tensor already on the model's accelerator skips this image transfer entirely.
            But with the default ``include_source_image=True``, capturing ``source_image`` from that same tensor
            still does its own separate, blocking ``.cpu()`` call earlier in the loop — so an already-CUDA tensor
            input alone does not make the call fully round-trip-free. Pass ``include_source_image=False`` to avoid
            that copy as well. The exception is MPS with ``antialias=True`` on torch < 2.7, which has no MPS kernel
            for antialiased resize: there the whole preprocessing path, including an MPS-resident tensor input, runs
            on the CPU and the resized batch is transferred to the device once.

            Tensor and non-uint8 NumPy range checks and every input's shape check are evaluated before inference.
            PIL images, natively decoded local files and uint8 NumPy images skip a redundant range scan because
            their byte-to-float conversion guarantees values in ``[0, 1]``. Any resulting ``ValueError`` is raised
            only after all inputs have been inspected, so valid-shaped images later in a multi-image call still
            have their conversion and transfer queued before an earlier validation failure raises.

        Raises:
            TypeError: If a source option of :meth:`RFDETRInference.predict` is passed, or if ``threshold`` is neither a
                number nor a :class:`~rfdetr.ClassThresholds`, such as a list or a ``dict`` keyed by class name.
            ValueError: If ``shape`` cannot be unpacked as a two-element sequence,
                if either dimension does not support the ``__index__`` protocol (e.g. ``float``) or is a ``bool``, if
                either dimension is zero or negative, if either dimension is not divisible by ``patch_size *
                num_windows``, if ``patch_size`` is not a positive integer, if ``threshold`` is NaN, or if a
                four-channel model receives an image without a fourth channel. For :class:`~rfdetr.ClassThresholds`,
                this also applies if the model has no classes, a mapping names an unknown class, or a sequence has
                a different number of entries than ``class_names``.

        Examples:
            Classes omitted from a threshold mapping use ``default``.

            >>> from rfdetr import ClassThresholds
            >>> ClassThresholds({"person": 0.35}, default=0.5).for_classes(["person", "car", "dog"])
            [0.35, 0.5, 0.5]

            Skipped because this example requires pretrained weights and a local image file.

            >>> from rfdetr import RFDETRSmall  # doctest: +SKIP
            >>> model = RFDETRSmall()  # doctest: +SKIP
            >>> detections = model.predict("image.jpg", threshold=0.5)  # doctest: +SKIP
        """
        source_options = sorted(_SOURCE_PREDICT_OPTIONS.intersection(kwargs))
        if source_options:
            raise TypeError(
                f"RFDETR.predict does not accept {', '.join(source_options)}: it predicts images only. "
                "Use RFDETRInference(model).predict(...) for videos, directories, globs, manifests, webcams, "
                "streams and lazy results."
            )
        if kwargs:
            deprecation_warning(
                "Passing unknown keyword arguments to RFDETR.predict is deprecated since v1.12.0: "
                f"{', '.join(sorted(kwargs))}. They are ignored and will raise TypeError in v2.0.0.",
                stacklevel=2,
            )
        if isinstance(images, torch.Tensor) and images.ndim == 4:
            images = list(images.unbind(0))
        return _predict_batch(
            self._prediction_context,
            images,
            threshold,
            shape,
            patch_size,
            include_source_image,
            antialias,
        )

    def deploy_to_roboflow(
        self,
        workspace: str,
        project_id: str,
        version: int | str | None = None,
        api_key: str | None = None,
        size: str | None = None,
    ) -> None:
        """Deploy the trained RF-DETR model to Roboflow.

        Deploying with Roboflow will create a Serverless API to which you can make requests.

        You can also download weights into a Roboflow Inference deployment for use in Roboflow Workflows and on-device
        deployment.

        Args:
            workspace: The name of the Roboflow workspace to deploy to.
            project_id: The project ID to which the model will be deployed.
            version: The project version to which the model will be deployed. If not provided, the highest
                existing dataset version is resolved automatically via the Roboflow API; for a project with
                no generated versions yet the lookup falls back to version ``1``, and the Roboflow SDK then
                raises its own ``RuntimeError`` ("Version number 1 is not found.").
            api_key: Your Roboflow API key. If not provided,
                it will be read from the environment variable `ROBOFLOW_API_KEY`.
            size: The size of the model to deploy. If not provided,
                it will default to the size of the model being trained (e.g., "rfdetr-base", "rfdetr-large", etc.).

        Raises:
            ValueError: If the `api_key` is not provided and not found in the
                environment variable `ROBOFLOW_API_KEY`, or if the `size` is not set for custom architectures.
            RuntimeError: If a legacy in-place optimization cleared the base weights.

        Note:
            Bundle creation is delegated to :meth:`export_for_roboflow`, which can be called independently
            to write ``weights.pt`` and ``class_names.txt`` without a network round-trip.
        """
        if getattr(self, "_optimized_inplace", False) or self.model.model is None:
            raise RuntimeError(
                "Cannot deploy after legacy inplace optimization — "
                "the model weights have been cleared from memory. "
                "Call export_for_roboflow() before optimizing, then deploy the exported bundle."
            )

        from roboflow import Roboflow

        if api_key is None:
            api_key = os.getenv("ROBOFLOW_API_KEY")
            if api_key is None:
                raise ValueError("Set api_key=<KEY> in deploy_to_roboflow or export ROBOFLOW_API_KEY=<KEY>")

        rf = Roboflow(api_key=api_key)
        rf_workspace = rf.workspace(workspace)

        if self.size is None and size is None:
            raise ValueError("Must set size for custom architectures")

        if size is not None and self.size is not None and size != self.size:
            warnings.warn(
                f"deploy_to_roboflow(size={size!r}) overrides this model's own size {self.size!r}; "
                f"deploying as {size!r}. Omit size to deploy with the model's own size.",
                UserWarning,
                stacklevel=2,
            )
        # Explicit user argument wins; fall back to the trained model's size (documented behaviour).
        size = self.size if size is None else size
        with tempfile.TemporaryDirectory(prefix="roboflow_upload_") as tmp_out_dir:
            self.export_for_roboflow(tmp_out_dir)
            project = rf_workspace.project(project_id)
            if version is None:
                # Version ids come back as "<workspace>/<project>/<number>"; the highest number is the
                # newest dataset version. default=1 keeps the SDK's own "Version number 1 is not found."
                # as the error surface for a project with no generated versions.
                version = max(
                    (int(os.path.basename(info["id"])) for info in project.get_version_information()),
                    default=1,
                )
                logger.info(f"deploy_to_roboflow: no version given, resolved latest version {version}")
            project_version = project.version(version)
            project_version.deploy(model_type=size, model_path=tmp_out_dir, filename="weights.pt")

    def export_for_roboflow(self, output_dir: str | os.PathLike[str]) -> None:
        """Write a Roboflow upload bundle (``weights.pt`` + ``class_names.txt``) into *output_dir*.

        This is the network-free core of :meth:`deploy_to_roboflow`: it serialises the model state and
        a sanitized copy of the training args into ``weights.pt``, always embedding ``class_names`` so
        the bundle is self-contained, and writes the class labels to ``class_names.txt``.  The Roboflow
        SDK uses this format to adapt raw PyTorch-Lightning checkpoints into a deploy-ready bundle.

        Args:
            output_dir: Directory into which ``weights.pt`` and ``class_names.txt`` are written.  Created
                if it does not exist.  Existing files are silently overwritten.

        Raises:
            PermissionError: If the process lacks write access to *output_dir* or its parent directory.
            OSError: On disk-full, invalid path, or other filesystem failure during directory creation,
                file write, or ``torch.save``.
            RuntimeError: If a legacy in-place optimization cleared the base weights.
        """
        if getattr(self, "_optimized_inplace", False) or self.model.model is None:
            raise RuntimeError(
                "Cannot export after legacy inplace optimization — "
                "the model has been cleared from memory. "
                "Call export_for_roboflow() before optimizing."
            )
        os.makedirs(output_dir, exist_ok=True)
        # Write class_names.txt so the Roboflow upload pipeline can discover
        # the class labels without relying on args.class_names in the checkpoint.
        class_names_path = os.path.join(output_dir, "class_names.txt")
        with open(class_names_path, "w", encoding="utf-8", newline="\n") as f:
            f.write("\n".join(self.class_names))

        # Serialize a sanitized copy so trained bundles do not expose the caller's
        # filesystem layout.  Keep self.model.args unchanged for runtime consumers.
        args = copy(self.model.args)
        args.dataset_dir = None
        args.output_dir = "output"
        args.resume = ""
        if not hasattr(args, "class_names") or args.class_names is None:
            args.class_names = self.class_names

        outpath = os.path.join(output_dir, "weights.pt")
        torch.save({"model": self.model.model.state_dict(), "args": args}, outpath)
