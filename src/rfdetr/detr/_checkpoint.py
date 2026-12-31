# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Loading a checkpoint into the model class it was trained with."""

from __future__ import annotations

import ntpath
import os
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
from pydantic import TypeAdapter
from torch.nn.modules.utils import consume_prefix_in_state_dict_if_present

from rfdetr.config import _SIZE_ADAPTER, _coerce_legacy_resolution
from rfdetr.platform import _PLUS_EXPORTS
from rfdetr.utilities.logger import get_logger
from rfdetr.utilities.shapes import _unpack_resolution, as_pair

if TYPE_CHECKING:
    from rfdetr.detr import RFDETR

logger = get_logger()

_VARIANT_EXPORTS = (
    "RFDETRBase",
    "RFDETRKeypointPreview",
    "RFDETRLarge",
    "RFDETRLargeDeprecated",
    "RFDETRMedium",
    "RFDETRNano",
    "RFDETRSeg",
    "RFDETRSeg2XLarge",
    "RFDETRSegLarge",
    "RFDETRSegMedium",
    "RFDETRSegNano",
    "RFDETRSegPreview",
    "RFDETRSegSmall",
    "RFDETRSegXLarge",
    "RFDETRSmall",
)
_CHECKPOINT_MODEL_NAME_EXCLUDED_SYMBOLS = frozenset({"RFDETRLargeDeprecated", "RFDETRSeg"})
_CHECKPOINT_MODEL_NAME_CLASS_SYMBOLS: tuple[str, ...] = tuple(
    class_symbol for class_symbol in _VARIANT_EXPORTS if class_symbol not in _CHECKPOINT_MODEL_NAME_EXCLUDED_SYMBOLS
)
_CHECKPOINT_MODEL_MAP_ENTRIES: tuple[tuple[str, str], ...] = (
    ("keypoint-preview", "RFDETRKeypointPreview"),
    ("seg-2xlarge", "RFDETRSeg2XLarge"),
    ("seg-xxlarge", "RFDETRSeg2XLarge"),
    ("seg-xlarge", "RFDETRSegXLarge"),
    ("seg-large", "RFDETRSegLarge"),
    ("seg-medium", "RFDETRSegMedium"),
    ("seg-small", "RFDETRSegSmall"),
    ("seg-nano", "RFDETRSegNano"),
    ("seg-preview", "RFDETRSegPreview"),
    ("large", "RFDETRLarge"),
    ("medium", "RFDETRMedium"),
    ("small", "RFDETRSmall"),
    ("nano", "RFDETRNano"),
    ("base", "RFDETRBase"),
)
_CHECKPOINT_PLUS_MODEL_MAP_ENTRIES: tuple[tuple[str, str], ...] = (
    ("2xlarge", "RFDETR2XLarge"),
    ("xxlarge", "RFDETR2XLarge"),
    ("xlarge", "RFDETRXLarge"),
)
# PE-Core-T release-file stems, matched in the file name only: bare "atto" or "pico" occur in other words.
_CHECKPOINT_PLUS_STEM_ENTRIES: tuple[tuple[str, str], ...] = (
    ("rf-detr-atto", "RFDETRAtto"),
    ("rfdetr-atto", "RFDETRAtto"),
    ("rf-detr-femto", "RFDETRFemto"),
    ("rfdetr-femto", "RFDETRFemto"),
    ("rf-detr-pico", "RFDETRPico"),
    ("rfdetr-pico", "RFDETRPico"),
)


#: The lax parsing ``ModelConfig`` applies to a patch size when a model is built.
_PATCH_SIZE_ADAPTER: TypeAdapter[int] = TypeAdapter(int)


def _grid_for_resolution_override(
    saved_config: dict[str, Any], resolution: Any, patch_size: Any
) -> int | tuple[int, int] | None:
    """Return the positional-embedding grid of a new ``resolution`` when the checkpoint derived its grid from its own.

    A saved grid equal to the saved resolution divided by the patch size was derived from it, so a new resolution gets
    its own grid, as the model constructor and ``train(resolution=...)`` give it. Any other saved grid is specific to
    the pretrained weights (37 at 560 px for DINOv2's native 518 px grid) and is kept.

    Args:
        saved_config: The checkpoint's ``model_config``.
        resolution: The resolution the caller passes.
        patch_size: The patch size of the model being built.

    Returns:
        The grid for *resolution*, an ``int`` when it is square, or ``None`` to keep the saved grid, also when a value
        cannot be read.

    Examples:
        >>> saved = {"resolution": (320, 448), "positional_encoding_size": (20, 28), "patch_size": 16}
        >>> _grid_for_resolution_override(saved, (448, 320), 16), _grid_for_resolution_override(saved, 384, 16)
        ((28, 20), 24)
        >>> legacy = {"resolution": "64", "positional_encoding_size": 4.0, "patch_size": 16}
        >>> _grid_for_resolution_override(legacy, "128", 16)
        8
        >>> pretrained = {"resolution": 560, "positional_encoding_size": 37, "patch_size": 14}
        >>> _grid_for_resolution_override(pretrained, 640, 14) is None
        True
    """
    try:
        # A value the model is built from must not count as unreadable here, which would mark its grid as custom.
        saved_height, saved_width = as_pair(_SIZE_ADAPTER.validate_python(saved_config["resolution"]))
        saved_grid = as_pair(_SIZE_ADAPTER.validate_python(saved_config["positional_encoding_size"]))
        target_patch = _PATCH_SIZE_ADAPTER.validate_python(patch_size)
        saved_patch = _PATCH_SIZE_ADAPTER.validate_python(saved_config.get("patch_size", target_patch))
        height, width = as_pair(_SIZE_ADAPTER.validate_python(resolution))
    except (KeyError, TypeError, ValueError):
        return None
    if min(saved_patch, target_patch) < 1:
        return None
    if saved_grid != (saved_height // saved_patch, saved_width // saved_patch):
        return None
    return height // target_patch if height == width else (height // target_patch, width // target_patch)


def load_from_checkpoint(
    cls: type[RFDETR], path: str | os.PathLike[str], /, *, trust_checkpoint: bool = False, **kwargs: Any
) -> RFDETR:
    """Build the model a checkpoint was trained with; the body of :meth:`rfdetr.detr.RFDETR.from_checkpoint`.

    Args:
        cls: The class ``from_checkpoint`` was called on.
        path: Checkpoint file.
        trust_checkpoint: Allow loading a checkpoint that needs full unpickling.
        **kwargs: Constructor arguments that override what the checkpoint records.

    Returns:
        The loaded model.

    Examples:
        >>> load_from_checkpoint(RFDETRSmall, "checkpoint_best_total.pth")  # doctest: +SKIP
        ... # needs a trained checkpoint file
    """
    # Local import breaks the variants → detr import cycle.
    import rfdetr.variants as rfdetr_variants

    _plus_available = False
    # Raised only if the checkpoint needs a plus class: a broken rfdetr_plus must not block core checkpoints.
    _plus_import_error: ImportError | None = None
    _plus_symbols: dict[str, type[RFDETR]] = {}
    # Why each plus symbol is missing; chained onto the upgrade hint below so the cause stays visible.
    _plus_symbol_errors: dict[str, ImportError] = {}
    _plus_entries: list[tuple[str, type[RFDETR]]] = []
    _plus_stem_entries: list[tuple[str, type[RFDETR]]] = []
    from rfdetr.platform import _IS_RFDETR_PLUS_AVAILABLE

    if _IS_RFDETR_PLUS_AVAILABLE:
        try:
            import rfdetr.platform.models as platform_models

            for class_symbol in sorted(_PLUS_EXPORTS):
                try:
                    plus_obj = getattr(platform_models, class_symbol)
                except ImportError as ex:
                    # The installed rfdetr_plus predates this model; a checkpoint naming it is rejected below.
                    _plus_symbol_errors[class_symbol] = ex
                    continue
                _plus_symbols[class_symbol] = plus_obj
            _plus_entries = [
                (name, _plus_symbols[class_symbol])
                for name, class_symbol in _CHECKPOINT_PLUS_MODEL_MAP_ENTRIES
                if class_symbol in _plus_symbols
            ]
            _plus_stem_entries = [
                (name, _plus_symbols[class_symbol])
                for name, class_symbol in _CHECKPOINT_PLUS_STEM_ENTRIES
                if class_symbol in _plus_symbols
            ]
            _plus_available = True
        except ModuleNotFoundError as ex:
            if ex.name not in {"rfdetr_plus", "rfdetr_plus.models"}:
                _plus_import_error = ex
        except ImportError as ex:
            _plus_import_error = ex
        if _plus_import_error is not None:
            # Every from_checkpoint call retries the import; report the broken install once per process.
            logger.warning_once(
                "rfdetr_plus is installed but failed to import (%s); plus model checkpoints cannot be loaded.",
                _plus_import_error,
            )

    # Use the safe-load helper which tries weights_only=True first (with
    # legacy argparse.Namespace safe globals), falling back to full pickle
    # only when the caller explicitly passes trust_checkpoint=True.
    from rfdetr.utilities.io import _safe_torch_load

    ckpt: dict[str, Any] = _safe_torch_load(str(path), trust=trust_checkpoint)
    if "args" not in ckpt:
        raise ValueError(
            f"Checkpoint {os.fspath(path)!r} records no 'args' or 'model_config' — as last.ckpt and "
            "checkpoint_<epoch>.ckpt from rfdetr 1.11.0 and earlier are, and as convert_legacy_checkpoint "
            "output is (it stores the training args under 'hyper_parameters' instead) — so neither the model "
            "class nor its settings can be read from it. Load checkpoint_best_ema.pth from the same run instead "
            "(checkpoint_best_regular.pth if it trained without EMA), which records them since rfdetr 1.8.0. Or "
            "pass this file to the class it was trained with, with the architecture settings it was trained with, "
            f"e.g. RFDETRSmall(pretrain_weights={os.fspath(path)!r}, resolution=...); training_config.json lists "
            "them when the run wrote one. That route restores the weights but not the class names, which this "
            "file does not store."
        )
    args = ckpt["args"]

    _variant_name_to_class: dict[str, type[RFDETR]] = {
        getattr(variant_obj, "__name__", symbol): variant_obj
        for symbol in dir(rfdetr_variants)
        if symbol.startswith("RFDETR")
        for variant_obj in [getattr(rfdetr_variants, symbol)]
    }
    _variant_symbols: dict[str, type[RFDETR]] = {
        class_symbol: _variant_name_to_class[class_symbol] for class_symbol in _CHECKPOINT_MODEL_NAME_CLASS_SYMBOLS
    }
    # Build in three explicit segments: seg-* entries, then plus-model entries
    # (xlarge/2xlarge), then base entries — order determines lookup priority.
    _seg_map: list[tuple[str, type[RFDETR]]] = [
        (name, _variant_symbols[class_symbol])
        for name, class_symbol in _CHECKPOINT_MODEL_MAP_ENTRIES
        if name.startswith("seg-")
    ]
    _keypoint_map: list[tuple[str, type[RFDETR]]] = [
        (name, _variant_symbols[class_symbol])
        for name, class_symbol in _CHECKPOINT_MODEL_MAP_ENTRIES
        if "keypoint" in name
    ]
    _base_map: list[tuple[str, type[RFDETR]]] = [
        (name, _variant_symbols[class_symbol])
        for name, class_symbol in _CHECKPOINT_MODEL_MAP_ENTRIES
        if not name.startswith("seg-") and "keypoint" not in name
    ]
    _model_map: list[tuple[str, type[RFDETR]]] = _seg_map + _keypoint_map + _plus_entries + _base_map

    # New checkpoints store model_name directly — use it when available.
    _name_map: dict[str, type[RFDETR]] = dict(_variant_symbols)
    # Plus-model classes are resolved only when rfdetr_plus is installed.
    if _plus_available:
        _name_map.update(_plus_symbols)
    # RFDETRLargeDeprecated is excluded from _CHECKPOINT_MODEL_NAME_CLASS_SYMBOLS
    # (so forward name-map lookups always reach RFDETRLarge), but it must be
    # in _name_map so that checkpoints carrying model_name="RFDETRLargeDeprecated"
    # are reloaded with the correct class instead of falling through to the
    # substring matcher (which would wrongly pick RFDETRLarge and fail with a
    # pydantic literal_error on encoder / projector_scale fields).
    # Note: RFDETRLargeDeprecated is a _DeprecatedProxy (pyDeprecate) and has no
    # __name__; look it up by the string key it was registered under, then inject
    # into _name_map so checkpoint matching resolves directly without the substring
    # fallback.  Tests assert this mapping exists (see tests/inference/test_from_checkpoint.py).
    _large_deprecated_cls = _variant_name_to_class.get("RFDETRLargeDeprecated")
    if _large_deprecated_cls is not None:
        _name_map["RFDETRLargeDeprecated"] = _large_deprecated_cls
    saved_model_name = ckpt.get("model_name")
    model_cls: type[RFDETR] | None = None
    if isinstance(saved_model_name, str):
        normalized_name = saved_model_name.strip()
        if normalized_name:
            model_cls = _name_map.get(normalized_name)
    else:
        normalized_name = ""

    # Fall back to pretrain_weights (legacy) or, when unset-like, the checkpoint filename.
    if isinstance(args, dict):
        weights_name = str(args.get("pretrain_weights", "")).strip().lower()
    else:
        weights_name = str(getattr(args, "pretrain_weights", "")).strip().lower()
    # The sentinel set {"", "none", "null"} covers unset-like checkpoint values:
    #   ""     — pretrain_weights key absent entirely
    #   "none" — checkpoint value was None or the literal string "none";
    #            after str(...).strip().lower() both normalize to the same sentinel.
    #            This is NOT an intentional "no pretraining" flag (see
    #            test_pretrain_weights_none_warns, which operates at the config
    #            level, not the checkpoint level)
    #   "null" — checkpoint stored the literal string "null" (for example from a
    #            YAML-originated value), which is also treated as unset-like here
    _filename_fallback = False
    if weights_name in {"", "none", "null"}:
        weights_name = os.path.basename(os.fspath(path)).lower()
        _filename_fallback = True
    # A directory such as "rf-detr-pico/" names no model. ntpath splits on both "/" and "\", so a Windows-style
    # path recorded in the checkpoint (e.g. "c:\models\rf-detr-pico\rf-detr-nano.pth") also drops its directories.
    weights_file = ntpath.basename(weights_name)

    if model_cls is None:
        # Guard: plus-only checkpoints should raise an actionable install error
        # when rfdetr_plus is missing, regardless of whether class inference
        # relies on model_name (new format) or pretrain_weights (legacy format).
        plus_by_model_name = normalized_name in _PLUS_EXPORTS
        plus_by_weights_name = (
            "xlarge" in weights_name and "seg-" not in weights_name and "keypoint-preview" not in weights_name
        ) or any(name in weights_file for name, _ in _CHECKPOINT_PLUS_STEM_ENTRIES)
        if not _plus_available and (plus_by_model_name or plus_by_weights_name):
            from rfdetr.platform import _INSTALL_MSG

            reason = (
                f", which is installed but failed to import: {_plus_import_error}"
                if _plus_import_error
                else ". " + _INSTALL_MSG.format(name="platform model downloads")
            )
            raise ImportError(
                f"Checkpoint model_name={saved_model_name!r}, pretrain_weights={weights_name!r} requires the "
                f"rfdetr_plus package{reason}"
            ) from _plus_import_error
        # An installed rfdetr_plus that predates the checkpoint's model (by name or release stem): never fall back
        # to other names, which could resolve a core class (e.g. "small" in "rf-detr-pico-small-ft.pth").
        missing_symbol = normalized_name if plus_by_model_name else None
        for stem, symbol in _CHECKPOINT_PLUS_STEM_ENTRIES:
            if missing_symbol is None and stem in weights_file and symbol not in _plus_symbols:
                missing_symbol = symbol
        if missing_symbol is not None:
            from rfdetr.platform.models import _UPGRADE_MSG

            raise ImportError(
                f"Checkpoint model_name={saved_model_name!r}, pretrain_weights={weights_name!r}: "
                + _UPGRADE_MSG.format(name=missing_symbol)
            ) from _plus_symbol_errors.get(missing_symbol)

        model_cls = next((klass for name, klass in _plus_stem_entries if name in weights_file), None)
        if model_cls is None:
            for name, klass in _model_map:
                if name in weights_name:
                    model_cls = klass
                    break

        if _filename_fallback and model_cls is not None:
            logger.info(
                "pretrain_weights unset in checkpoint %r; inferred model class %s from filename %r",
                path,
                getattr(model_cls, "__name__", repr(model_cls)),
                weights_name,
            )

    if model_cls is None:
        raise ValueError(
            f"Could not infer model class from checkpoint at {path!r} "
            f"(model_name={saved_model_name!r}, pretrain_weights={weights_name!r}). "
            f"Please instantiate the model class directly."
        )

    if isinstance(args, dict):
        num_classes: int | None = args.get("num_classes")
    else:
        num_classes = getattr(args, "num_classes", None)

    constructor_kwargs: dict[str, Any] = {}
    checkpoint_config_keys: set[str] = set()  # keys injected from checkpoint, not from caller

    # Resolve model config field set once — used for both saved_model_config parsing and
    # weight-based schema inference guards (BaseConfig has extra="forbid"; unknown fields raise).
    _model_config_class = getattr(model_cls, "_model_config_class", None)
    _mc_fields: dict[str, Any] = {}
    _mc_model_fields = getattr(_model_config_class, "model_fields", None)
    if isinstance(_mc_model_fields, dict):
        _mc_fields = _mc_model_fields
    else:
        _mc_legacy = getattr(_model_config_class, "__fields__", None)
        if isinstance(_mc_legacy, dict):
            _mc_fields = _mc_legacy

    saved_model_config = ckpt.get("model_config")
    if isinstance(saved_model_config, dict):
        for key, value in saved_model_config.items():
            # device records the training host (e.g. "cuda"); the loading host keeps its own default.
            if key in ("pretrain_weights", "device"):
                continue
            if not _mc_fields or key in _mc_fields:
                constructor_kwargs[key] = value
                checkpoint_config_keys.add(key)
    elif "rfdetr_version" in ckpt or "best_total_source" in ckpt:
        # checkpoint_best_total.pth files written before strip_checkpoint kept model_config have lost it; the
        # unstripped file they were copied from, named by best_total_source, still has it. These settings then
        # fall back to class defaults without an error (a changed group_detr fails loudly on the weight shapes
        # instead; a num_queries below the default is padded by load_pretrain_weights, so it is listed too),
        # so keep warning until the caller has passed all of them.
        # Both keys discriminate, because neither is present on its own in every affected file: rfdetr_version
        # reaches back to 1.7.0 but is omitted when get_version() cannot resolve a version (editable install
        # without package metadata), while best_total_source covers those but only exists since 1.9.0.
        silent_fields = ["resolution", "num_queries", "num_select", "dec_layers"]
        segmentation_field = _mc_fields.get("segmentation_head")
        if kwargs.get("segmentation_head", getattr(segmentation_field, "default", False)) is True:
            silent_fields.append("mask_downsample_ratio")
        missing = [name for name in silent_fields if name not in kwargs]
        if missing:
            # A best-total file often travels alone (the Roboflow SDK upload path sends only this one), so the
            # sibling it was copied from is not always there to point at. Only the two source names the training
            # stack writes become a filename; anything else is reported as-is so an anomaly stays visible.
            best_total_source = ckpt.get("best_total_source")
            sibling = (
                Path(path).with_name(f"checkpoint_best_{best_total_source}.pth")
                if best_total_source in ("ema", "regular")
                else None
            )
            if sibling is not None and sibling.exists():
                remedy = (
                    f"Load {sibling.name} from the same output directory instead, or pass the training values "
                    "to from_checkpoint(); training_config.json in that directory lists them."
                )
            elif sibling is not None:
                remedy = (
                    f"{sibling.name} is not beside it, so pass the values above to from_checkpoint() "
                    "explicitly; training_config.json from the original training run lists them."
                )
            else:
                remedy = (
                    f"Its best_total_source is {best_total_source!r}, so check for an unstripped "
                    "checkpoint_best_*.pth beside it, or pass the values above to from_checkpoint() "
                    "explicitly; training_config.json from the original training run lists them."
                )
            written_by = f" (written by rfdetr {ckpt['rfdetr_version']})" if "rfdetr_version" in ckpt else ""
            logger.warning(
                "Checkpoint %r%s has no model_config, which checkpoint_best_total.pth files lost when "
                "stripped, so these settings fall back to %s defaults: %s. %s",
                str(path),
                written_by,
                getattr(model_cls, "__name__", repr(model_cls)),
                ", ".join(missing),
                remedy,
            )

    if num_classes is not None and "num_classes" not in kwargs:
        constructor_kwargs["num_classes"] = num_classes
        checkpoint_config_keys.add("num_classes")

    # Infer schema-critical fields from checkpoint weights — these are authoritative when
    # ``model_config`` is absent or stale (saved before ``model_config`` persistence was added,
    # or saved with default values before fine-tuning changed the trained schema).
    # User-supplied ``kwargs`` take precedence and are applied in the ``update`` call below.
    _ckpt_weights: dict[str, Any] = ckpt.get("model") or {}
    if not _ckpt_weights and "state_dict" in ckpt:
        prefix = "model."
        _ckpt_weights = {
            key.removeprefix(prefix): value for key, value in ckpt["state_dict"].items() if key.startswith(prefix)
        }
    # Older standalone EMA checkpoints can keep the compile wrapper in the top-level model mapping too.
    consume_prefix_in_state_dict_if_present(_ckpt_weights, "_orig_mod.")
    if _ckpt_weights:
        # num_keypoints_per_class — inferred from _kp_active_mask (shape [num_classes, max_kp]).
        # Reflects what the model actually learned; saved model_config may carry the COCO default
        # [0, 17] even after fine-tuning on a different keypoint schema.
        if "num_keypoints_per_class" not in kwargs and (not _mc_fields or "num_keypoints_per_class" in _mc_fields):
            _kp_mask = _ckpt_weights.get("_kp_active_mask")
            if isinstance(_kp_mask, torch.Tensor) and _kp_mask.ndim == 2:
                _inferred_kp = [int(n) for n in _kp_mask.sum(dim=1).tolist()]
                _current_kp = constructor_kwargs.get("num_keypoints_per_class")
                if _inferred_kp != _current_kp:
                    logger.debug(
                        "from_checkpoint: overriding num_keypoints_per_class %s → %s "
                        "(inferred from _kp_active_mask; saved model_config may be stale).",
                        _current_kp,
                        _inferred_kp,
                    )
                constructor_kwargs["num_keypoints_per_class"] = _inferred_kp
                checkpoint_config_keys.add("num_keypoints_per_class")
        # num_classes — inferred from class_embed.weight shape.
        # The head shape is ground truth for what num_classes the checkpoint uses.
        if "num_classes" not in kwargs:
            _ce_weight = _ckpt_weights.get("class_embed.weight")
            if isinstance(_ce_weight, torch.Tensor) and _ce_weight.ndim == 2:
                _inferred_nc = _ce_weight.shape[0] - 1  # shape[0] = num_classes + 1 (background)
                _current_nc = constructor_kwargs.get("num_classes")
                if _inferred_nc != _current_nc:
                    logger.debug(
                        "from_checkpoint: overriding num_classes %s → %s "
                        "(inferred from class_embed.weight; saved model_config may be stale).",
                        _current_nc,
                        _inferred_nc,
                    )
                constructor_kwargs["num_classes"] = _inferred_nc
                checkpoint_config_keys.add("num_classes")

    if "resolution" in kwargs:
        # Derive the grid and build the model from the same side length, emitting the legacy warning only once.
        kwargs["resolution"] = _coerce_legacy_resolution(_unpack_resolution(kwargs["resolution"]))
    constructor_kwargs.update(kwargs)
    if isinstance(saved_model_config, dict) and "positional_encoding_size" not in kwargs:
        # A size that neither the checkpoint nor the caller gives is the class default, as in the constructor.
        defaults = {name: getattr(_mc_fields.get(name), "default", None) for name in ("resolution", "patch_size")}
        built = defaults | constructor_kwargs
        derived_grid = _grid_for_resolution_override(
            defaults | saved_model_config, built["resolution"], built["patch_size"]
        )
        if derived_grid is None:
            # A custom grid belongs to the saved weights, not to a resolution. Left marked as set, like one passed to
            # the constructor, it is not re-derived when a config field is assigned later.
            checkpoint_config_keys.discard("positional_encoding_size")
        elif "resolution" in kwargs:
            # A saved grid derived from the saved resolution follows the caller's resolution; the saved embeddings are
            # then resized to it when the constructor loads them. It stays a checkpoint-derived field, not a user one.
            constructor_kwargs["positional_encoding_size"] = derived_grid
    # pretrain_weights is placed after **kwargs so it always wins even if
    # a caller accidentally passes pretrain_weights inside kwargs.
    # Fully resolved, because the config sends a bare filename to the model cache, which is not the file read above.
    constructor_kwargs["pretrain_weights"] = os.path.realpath(path)
    # Model construction reloads this same file via load_pretrain_weights(); without this,
    # trust_checkpoint=True would bypass the safe-load only for the metadata read above and
    # then fail identically when the constructor re-reads pretrain_weights.
    constructor_kwargs["trust_checkpoint"] = trust_checkpoint

    # Fields injected from the checkpoint but not supplied by the caller must not be
    # treated as explicit user overrides in Pydantic's model_fields_set.  Downstream
    # alignment guards (e.g. _align_num_classes_from_dataset,
    # _align_keypoint_schema_from_dataset, load_pretrain_weights) all read
    # model_fields_set to decide whether to adapt model internals to the training
    # dataset — leaving checkpoint-derived fields marked as user-set breaks them.
    checkpoint_derived_keys = checkpoint_config_keys - set(kwargs)

    model = model_cls(**constructor_kwargs)
    # The instance now carries checkpoint (trained) weights; flag it so a later
    # train() call warns that it will restart from pretrain_weights, not continue.
    model._has_been_trained = True

    if checkpoint_derived_keys:
        loaded_config = getattr(model, "model_config", None)
        # model_fields_set is the public API and returns the live backing set
        # in Pydantic v2; fall back to the private attribute only if that changes.
        fields_set = getattr(loaded_config, "model_fields_set", None)
        if fields_set is None:
            fields_set = getattr(loaded_config, "__pydantic_fields_set__", None)
        if fields_set is not None:
            fields_set.difference_update(checkpoint_derived_keys)
        # Verify num_classes specifically — if Pydantic ever returns a snapshot instead
        # of the live backing set, this assertion will catch the silent regression before
        # it causes a training-time head-adaptation failure.
        if "num_classes" in checkpoint_derived_keys:
            assert "num_classes" not in getattr(loaded_config, "model_fields_set", set()), (
                "num_classes still in model_fields_set after checkpoint load; "
                "Pydantic may return a snapshot rather than the live backing set — "
                "switch to model_construct(_fields_set=...) for Pydantic v3 compatibility."
            )

    return model
