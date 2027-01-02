# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Class names and keypoint schema read from a training dataset."""

from __future__ import annotations

import json
import os
import pickle
import stat
import warnings
import zipfile
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch

from rfdetr.config import ModelConfig, PathLikeStr, TrainConfig
from rfdetr.datasets._keypoint_schema import (
    active_keypoint_counts,
    infer_coco_keypoint_schema,
    infer_yolo_keypoint_schema,
)
from rfdetr.datasets.coco import (
    _coco_annotation_path,
    annotated_category_ids,
    filter_parent_categories,
    is_valid_coco_dataset,
)
from rfdetr.datasets.o365 import _O365_TRAIN_ANNOTATIONS, _O365_VAL_ANNOTATIONS
from rfdetr.datasets.webdataset.index import WebDatasetSplitUnavailableError, index_name, read_shard_index
from rfdetr.datasets.yolo import _extract_yolo_class_names, find_yolo_data_file, is_valid_yolo_dataset
from rfdetr.inference import ModelContext
from rfdetr.utilities.keypoints import _is_bg_first_schema
from rfdetr.utilities.logger import get_logger

logger = get_logger()


def _user_set_num_classes(model_config: ModelConfig) -> bool:
    """Tell whether ``num_classes`` is the user's own value, not one left unset or written from a dataset.

    ``num_classes`` is in ``model_fields_set`` only when it was provided at construction or assigned afterwards; an
    explicit value is honored regardless of whether it equals the class default. A checkpoint-derived value is cleared
    from that set by ``from_checkpoint`` (see PR #1106 / issue #1092), so it counts as not set.

    Args:
        model_config: Model config to inspect.

    Returns:
        ``True`` when training must keep the configured ``num_classes``.

    Examples:
        >>> from rfdetr.config import RFDETRBaseConfig
        >>> _user_set_num_classes(RFDETRBaseConfig()), _user_set_num_classes(RFDETRBaseConfig(num_classes=5))
        (False, True)
    """
    return (
        "num_classes" in getattr(model_config, "model_fields_set", set()) and not model_config._num_classes_from_dataset
    )


def _resume_file(resume: str | Path | None, output_dir: str | Path) -> str | Path | None:
    """Name the file a resumed run loads, resolving Lightning's ``"last"`` ahead of ``trainer.fit()``.

    RF-DETR's checkpoint callbacks point at *output_dir*. Select the newest existing ``last*.ckpt`` there so the
    caller can pass the same path to Lightning after building a matching head.

    Args:
        resume: ``TrainConfig.resume``.
        output_dir: ``TrainConfig.output_dir``.

    Returns:
        *resume* itself, or the newest ``last*.ckpt`` for ``"last"``, or ``None`` when there is none.

    Examples:
        >>> _resume_file("run/checkpoint_1.ckpt", "out"), _resume_file("last", "no-such-directory")
        ('run/checkpoint_1.ckpt', None)
    """
    if str(resume) != "last":
        return resume
    candidates: list[tuple[int, Path]] = []
    for path in Path(output_dir).glob("last*.ckpt"):
        try:
            file_status = path.stat()
        except FileNotFoundError:
            continue  # Lightning also excludes dangling links and checkpoints that disappear.
        if stat.S_ISREG(file_status.st_mode):
            candidates.append((file_status.st_mtime_ns, path))
    newest = max(candidates, default=None)
    return newest[1] if newest is not None else None


def _resumed_head_classes(resume: str | Path | None) -> int | None:
    """Read how many classes the detection head saved in a resume checkpoint holds.

    Args:
        resume: The checkpoint file to resume from; see :func:`_resume_file`.

    Returns:
        The class count, or ``None`` when *resume* names no readable checkpoint with a detection head.

    Examples:
        >>> _resumed_head_classes(None), _resumed_head_classes("last")
        (None, None)
    """
    if not resume or not os.path.isfile(resume):
        return None
    try:
        # Only the head's shape is needed. Keep the ZIP-only path on Torch versions affected by CVE-2025-32434.
        mmap = torch.__version__ < "2.6.0" or zipfile.is_zipfile(resume)
        checkpoint = torch.load(resume, map_location="cpu", weights_only=True, mmap=mmap)
    except (OSError, RuntimeError, pickle.UnpicklingError) as exc:
        logger.debug("Could not read the head size recorded in %s ahead of training: %s", resume, exc)
        return None
    state_dict = checkpoint.get("state_dict", {}) if isinstance(checkpoint, dict) else {}
    for key, weight in state_dict.items():
        if key.replace("_orig_mod.", "") == "model.class_embed.weight":
            # The head has one logit more than it has classes.
            return int(weight.shape[0]) - 1
    return None


def _keep_resumed_head(
    model_config: ModelConfig, model_args: Any, resume: str | Path | None, dataset_num_classes: int
) -> bool:
    """Size the head like the resume checkpoint's when that head still holds every dataset class.

    ``trainer.fit()`` cannot load a head of another size, and 1.14.0 and earlier saved a wider head for a native COCO
    or Objects365 layout than its highest category ID. A ``num_classes`` the user set is left alone.

    Args:
        model_config: Model config whose ``num_classes`` may be updated.
        model_args: The model's serialized arguments, updated along with the config, or ``None``.
        resume: ``TrainConfig.resume``.
        dataset_num_classes: Class count the dataset needs.

    Returns:
        ``True`` when the checkpoint's class count was applied.

    Examples:
        >>> from rfdetr.config import RFDETRBaseConfig
        >>> _keep_resumed_head(RFDETRBaseConfig(), None, None, dataset_num_classes=3)
        False
    """
    if _user_set_num_classes(model_config):
        return False
    resumed_num_classes = _resumed_head_classes(resume)
    if resumed_num_classes is None:
        return False
    # Keypoint labels count from zero, so the head's extra logit can hold the last class. 1.14.1 and earlier trained two
    # native COCO keypoint classes that way.
    covered_classes = resumed_num_classes + 1 if model_config.use_grouppose_keypoints else resumed_num_classes
    if covered_classes < dataset_num_classes:
        return False
    if resumed_num_classes != dataset_num_classes:
        logger.info(
            "Resuming %s with its %d-class head, though the dataset needs %d classes.",
            resume,
            resumed_num_classes,
            dataset_num_classes,
        )
    # Marked as dataset-derived even when unchanged, so pretrain weights of another size cannot replace it.
    model_config._set_num_classes_from_dataset(resumed_num_classes)
    if model_args is not None:
        model_args.num_classes = resumed_num_classes
    return True


class _DatasetLabelsMixin:
    """Dataset label methods of :class:`~rfdetr.detr.RFDETR`."""

    if TYPE_CHECKING:
        model: ModelContext
        model_config: ModelConfig
        _coco_categories_cache: dict[str, list[dict[str, Any]]]

    @staticmethod
    def _filtered_coco_categories(dataset_dir: str) -> list[dict[str, Any]]:
        """Read the train-split COCO categories that survive the grouping-category filter.

        Single source for the category basis shared by :meth:`_load_classes` and
        :meth:`_detect_num_classes_for_training`: both need the categories of ``train/_annotations.coco.json`` that
        :func:`~rfdetr.datasets.coco.filter_parent_categories` keeps. Hand-copying that read-and-filter pair into each
        method lets the two drift apart, and drift here means ``num_classes`` disagreeing with the label space.

        Args:
            dataset_dir: Path to the dataset root directory containing the ``train`` split.

        Returns:
            The kept ``categories`` entries ordered by category id — the same basis and order
            :class:`~rfdetr.datasets.coco.CocoDetection` uses to assign label indices.
        """
        coco_path = os.path.join(dataset_dir, "train", "_annotations.coco.json")
        with open(coco_path, encoding="utf-8-sig") as f:
            anns = json.load(f)
        return filter_parent_categories(anns["categories"], annotated_category_ids(anns))

    @staticmethod
    def _memoized_coco_categories(
        cache: dict[str, list[dict[str, Any]]], dataset_dir: str, dataset_file: str | None = None
    ) -> list[dict[str, Any]] | None:
        """Return :meth:`_filtered_coco_categories` for *dataset_dir*, parsing the annotation file at most once.

        :meth:`train` needs the same category basis twice back to back — once to align ``num_classes``, once to
        record the label space in ``training_config.json`` — and the annotation file can be large. The memo holds
        one directory at a time, keyed on its resolved path, so pointing the same detector at a different dataset
        replaces the entry rather than accumulating. Every :meth:`train` starts with an empty memo, because the dataset
        at a path may have been replaced since the last run. The cache is passed in rather than read off ``self`` so the
        static readers this feeds stay callable without an instance; on a test double whose attribute is not a real
        dict, membership tests are false and assignment is a no-op, so it degrades to parsing every time.

        Args:
            cache: The owning detector's ``_coco_categories_cache``.
            dataset_dir: Path to the dataset root directory.
            dataset_file: ``TrainConfig.dataset_file``. Only ``"roboflow"`` trains from this file, so nothing is
                parsed for the other formats. ``None`` reads it.

        Returns:
            The kept categories, or ``None`` when *dataset_dir* is not a COCO-style layout and there is nothing to
            parse — the readers then take their own non-COCO branches.

        Examples:
            >>> from rfdetr.detr import RFDETR
            >>> RFDETR._memoized_coco_categories({}, "/missing") is None
            True
        """
        from rfdetr.detr._core import RFDETR  # local: detr imports this module

        if dataset_file not in (None, "roboflow") or not is_valid_coco_dataset(dataset_dir):
            return None
        key = str(Path(dataset_dir).resolve())
        if key in cache:
            return cache[key]
        categories = RFDETR._filtered_coco_categories(dataset_dir)
        cache.clear()
        cache[key] = categories
        return categories

    @staticmethod
    def _dataset_label_space_on_disk(
        dataset_dir: str, dataset_file: str, *, coco_categories: list[dict[str, Any]] | None = None
    ) -> tuple[list[str] | None, bool]:
        """Read the dataset's class names and whether its labels are remapped category ids, without building it.

        :meth:`RFDETRDataModule._dataset_label_space` answers the same question from a built dataset; :meth:`train`
        has to answer it before one exists.

        Args:
            dataset_dir: Path to the dataset root directory.
            dataset_file: ``TrainConfig.dataset_file``, which picks the builder and so the label convention: only
                ``"webdataset"`` reads the train shard index, and only ``"roboflow"`` reaches
                :func:`~rfdetr.datasets.coco.build_roboflow_from_coco`, which reads ``train/_annotations.coco.json``
                and always remaps its category ids.
            coco_categories: An already-parsed :meth:`_filtered_coco_categories` result for *dataset_dir* (see
                :meth:`_memoized_coco_categories`); ``None`` reads the annotation file here.

        Returns:
            The class names, or ``None`` for a layout neither reader understands, and whether labels are remapped. A
            YOLO layout returns ``(None, False)``: its ids are already 0-based, so nothing there can shift. So do
            ``"coco"`` and ``"o365"``: they keep the source ids for detection, and their annotation files are not read
            here.
        """
        from rfdetr.detr._core import RFDETR  # local: detr imports this module

        if dataset_file == "roboflow" and is_valid_coco_dataset(dataset_dir):
            return RFDETR._load_classes(dataset_dir, coco_categories=coco_categories), True
        if dataset_file == "webdataset" and (Path(dataset_dir) / index_name("train")).exists():
            train_index = read_shard_index(dataset_dir, "train")
            return train_index.class_names(), train_index.category_ids == "remap"
        return None, False

    @staticmethod
    def _load_classes(
        dataset_dir: str, *, dataset_file: str | None = None, coco_categories: list[dict[str, Any]] | None = None
    ) -> list[str]:
        """Load class names from a COCO or YOLO dataset directory.

        Unannotated grouping categories are dropped by :func:`~rfdetr.datasets.coco.filter_parent_categories`, so the
        returned names are index-aligned with ``CocoDetection.cat2label``. See
        :meth:`_detect_num_classes_for_training` for the shared filter basis.

        Args:
            dataset_dir: Path to the dataset root directory.
            dataset_file: ``TrainConfig.dataset_file``. A directory may hold several layouts, and only the files its
                builder trains from are read. ``"roboflow"`` and ``None`` prefer ``train/_annotations.coco.json`` over
                the YOLO data file, and ``"yolo"`` reads the YOLO data file alone. ``"coco"`` and ``"o365"`` train from
                neither, so nothing is read for them.
            coco_categories: An already-parsed :meth:`_filtered_coco_categories` result for *dataset_dir*, so a
                caller holding one (see :meth:`_memoized_coco_categories`) skips the second parse. ``None`` reads
                the annotation file here. Only consulted for a COCO-style layout.
        """
        from rfdetr.detr._core import RFDETR  # local: detr imports this module

        if dataset_file in (None, "roboflow") and is_valid_coco_dataset(dataset_dir):
            if coco_categories is None:
                coco_categories = RFDETR._filtered_coco_categories(dataset_dir)
            return [category["name"] for category in coco_categories]

        yaml_path = None if dataset_file in ("webdataset", "coco", "o365") else find_yolo_data_file(dataset_dir)
        if yaml_path is not None and is_valid_yolo_dataset(dataset_dir):
            return _extract_yolo_class_names(str(yaml_path))
        if yaml_path is not None:
            # A data file that is present but whose splits do not resolve is a different
            # problem from having none, and listing the names checked for implied the latter.
            raise FileNotFoundError(
                f"Could not find class names in {dataset_dir}. Found the YOLO data file {yaml_path}, but its"
                " training and validation splits could not both be resolved, and class discovery needs both."
                " Enable debug logging to see each declaration that was rejected.",
            )
        raise FileNotFoundError(
            f"Could not find class names in {dataset_dir}."
            " Checked for COCO (train/_annotations.coco.json) and YOLO (data.yaml, data.yml) styles.",
        )

    @staticmethod
    def _detect_num_classes_for_training(
        dataset_dir: str,
        *,
        dataset_file: str | None = None,
        use_grouppose_keypoints: bool = False,
        coco_categories: list[dict[str, Any]] | None = None,
        train_annotations: PathLikeStr | None = None,
        val_annotations: PathLikeStr | None = None,
    ) -> int:
        """Detect the class count using the same category basis as training labels.

        For COCO-style datasets this counts the categories of ``train/_annotations.coco.json`` that
        :func:`~rfdetr.datasets.coco.filter_parent_categories` keeps, which is the same basis
        :class:`~rfdetr.datasets.coco.CocoDetection` uses to build ``cat2label`` — unannotated grouping categories
        consume neither a label index nor an output slot. In keypoint mode it instead counts the
        inferred RF-DETR keypoint label slots. In legacy background-first schemas (e.g. ``[0, 17]``) slot ``0`` is
        reserved for classes without keypoints; active-first schemas (e.g. ``[17]``) use normal 0-based indices.
        Native COCO keypoint training counts the slots of *train_annotations*, by default
        ``annotations/person_keypoints_train2017.json``. For a packed ``dataset_file="webdataset"`` directory
        (keypoints unsupported there, so only reached when *use_grouppose_keypoints* is false) it reads the train
        shard index instead of a raw annotation file, using the same ``"remap"``/``"raw"`` convention
        :func:`~rfdetr.datasets.webdataset.load.build_webdataset` does.
        For YOLO-style datasets it falls back to ``_load_classes``.

        Args:
            dataset_dir: Path to the dataset root directory.
            dataset_file: ``TrainConfig.dataset_file``. Only ``"webdataset"`` reads the shard index, and the loose
                files are read as :meth:`_load_classes` describes. Native COCO and Objects365 detection use raw IDs
                from their own train and validation annotations. ``None`` prefers a COCO file, then the shard index.
            use_grouppose_keypoints: Count keypoint label slots instead of detection categories.
            coco_categories: An already-parsed :meth:`_filtered_coco_categories` result for *dataset_dir* (see
                :meth:`_memoized_coco_categories`); ``None`` reads the annotation file here. Only consulted on the
                COCO detection branch — the keypoint branch parses its own schema.
            train_annotations: ``TrainConfig.train_annotations``. Only native COCO reads it.
            val_annotations: ``TrainConfig.val_annotations``. Only native COCO detection reads it.
        """
        from rfdetr.detr._core import RFDETR  # local: detr imports this module

        if dataset_file in (None, "roboflow") and is_valid_coco_dataset(dataset_dir):
            if use_grouppose_keypoints:
                coco_path = os.path.join(dataset_dir, "train", "_annotations.coco.json")
                return len(infer_coco_keypoint_schema(coco_path).class_names)
            if coco_categories is None:
                coco_categories = RFDETR._filtered_coco_categories(dataset_dir)
            return len({category["id"] for category in coco_categories})

        if use_grouppose_keypoints and dataset_file == "coco":
            keypoint_path = RFDETR._coco_keypoint_annotation_path(dataset_dir, train_annotations)
            if keypoint_path is not None:
                return len(infer_coco_keypoint_schema(keypoint_path).class_names)

        if not use_grouppose_keypoints and dataset_file in ("coco", "o365"):
            if dataset_file == "coco":
                train_path = _coco_annotation_path(dataset_dir, "train", train_annotations)
                val_path = _coco_annotation_path(dataset_dir, "val", val_annotations)
            else:
                train_path = Path(dataset_dir) / _O365_TRAIN_ANNOTATIONS
                val_path = Path(dataset_dir) / _O365_VAL_ANNOTATIONS
            with train_path.open(encoding="utf-8-sig") as annotation_file:
                categories = json.load(annotation_file)["categories"]
            if val_path.is_file():
                with val_path.open(encoding="utf-8-sig") as annotation_file:
                    categories.extend(json.load(annotation_file)["categories"])
            # Native detection labels index the head directly, which has num_classes + 1 logits.
            return max(1, max((int(category["id"]) for category in categories), default=0))

        if (
            not use_grouppose_keypoints
            and dataset_file in (None, "webdataset")
            and (Path(dataset_dir) / index_name("train")).exists()
        ):
            try:
                train_index = read_shard_index(dataset_dir, "train")
            except WebDatasetSplitUnavailableError:
                pass
            else:
                if train_index.category_ids == "raw":
                    return max((int(category["id"]) for category in train_index.categories), default=-1) + 1
                return len(train_index.cat2label() or {})

        return len(RFDETR._load_classes(dataset_dir, dataset_file=dataset_file))

    def _align_num_classes_from_dataset(
        self,
        dataset_dir: str,
        dataset_file: str | None = None,
        resume: str | Path | None = None,
        train_annotations: PathLikeStr | None = None,
        val_annotations: PathLikeStr | None = None,
    ) -> None:
        """Auto-detect the dataset class count and align ``model_config.num_classes`` in-place.

        Must be called before ``RFDETRModelModule`` is constructed so that weight loading inside the module uses the
        correct (dataset-derived) class count.

        When the user did **not** explicitly set ``num_classes`` (it is left unset, e.g. inferred from a
        checkpoint), ``model_config.num_classes`` and ``self.model.args.num_classes`` are updated to match the dataset.
        When the user *did* set ``num_classes`` explicitly — to any value, including the class default — and it differs
        from the dataset, the configured value is preserved and a warning is emitted. A count this method wrote for an
        earlier dataset is not the user's: the next ``train()`` replaces it, unless the user assigned another value.

        Failures from ``_detect_num_classes_for_training`` are caught and logged at DEBUG level so that training is
        never blocked by detection errors.

        When ``model_config.use_grouppose_keypoints`` is True and
        ``model_config.num_keypoints_per_class`` is shorter than the adjusted
        ``num_classes``, the schema is zero-padded in-place so that
        ``len(num_keypoints_per_class) == num_classes``.  Both ``model_config``
        and ``model.args`` (if present) are updated.  Appended classes receive
        zero keypoints and contribute no class-logit boost.  A native COCO
        schema is left as it is: checkpoints of 1.14.1 and earlier store it
        unpadded, and a padded one could not resume them.

        Args:
            dataset_dir: Path to the training dataset root directory.
            dataset_file: ``TrainConfig.dataset_file``; see :meth:`_detect_num_classes_for_training`.
            resume: ``TrainConfig.resume``. On a native COCO or Objects365 layout, a checkpoint head that holds
                every dataset class sets ``num_classes``; see :func:`_keep_resumed_head`.
            train_annotations: ``TrainConfig.train_annotations``; see :meth:`_detect_num_classes_for_training`.
            val_annotations: ``TrainConfig.val_annotations``; see :meth:`_detect_num_classes_for_training`.
        """
        from rfdetr.detr._core import RFDETR  # local: detr imports this module

        if not hasattr(self, "_coco_categories_cache"):
            self._coco_categories_cache = {}
        try:
            uses_keypoints = self.model_config.use_grouppose_keypoints
            cached_schema = (
                getattr(self, "_keypoint_schema_cache", {}).get((dataset_file, dataset_dir, train_annotations))
                if uses_keypoints and dataset_file == "coco"
                else None
            )
            if cached_schema is not None:
                # The training shim already read this annotation file while aligning the keypoint schema.
                dataset_num_classes = len(cached_schema[0].class_names)
            else:
                coco_categories = (
                    None
                    if uses_keypoints
                    else RFDETR._memoized_coco_categories(self._coco_categories_cache, dataset_dir, dataset_file)
                )
                dataset_num_classes = RFDETR._detect_num_classes_for_training(
                    dataset_dir,
                    dataset_file=dataset_file,
                    use_grouppose_keypoints=uses_keypoints,
                    coco_categories=coco_categories,
                    train_annotations=train_annotations,
                    val_annotations=val_annotations,
                )
        except (FileNotFoundError, ValueError, KeyError, OSError) as exc:
            # Best-effort only; do not block training if detection fails.
            logger.debug("Could not auto-detect num_classes from dataset '%s': %s", dataset_dir, exc)
            return

        model_args = getattr(self.model, "args", None)
        if dataset_file in ("coco", "o365") and _keep_resumed_head(
            self.model_config, model_args, resume, dataset_num_classes
        ):
            return

        # Hoist so both branches below can reference the schema without re-fetching.
        keypoint_schema: list[int] = []
        if self.model_config.use_grouppose_keypoints:
            # Older configs may omit the schema; absence means no schema-based class-count expansion.
            keypoint_schema = list(getattr(self.model_config, "num_keypoints_per_class", []) or [])
            if keypoint_schema:
                dataset_num_classes = max(dataset_num_classes, len(keypoint_schema))

        model_num_classes = self.model_config.num_classes

        if dataset_num_classes == model_num_classes:
            return

        # The assignment below marks num_classes as set, and must: load_pretrain_weights() reads the mark to keep
        # the dataset's count over the checkpoint's. The config remembers separately that the dataset wrote it.
        user_overrode = _user_set_num_classes(self.model_config)
        if not user_overrode:
            logger.debug(
                "Detected %d classes in dataset '%s'; auto-adjusting model num_classes from %d to %d.",
                dataset_num_classes,
                dataset_dir,
                model_num_classes,
                dataset_num_classes,
            )
            self.model_config._set_num_classes_from_dataset(dataset_num_classes)
            # Keep serialized checkpoint metadata in sync with the updated class count.
            if model_args is not None:
                model_args.num_classes = dataset_num_classes
        else:
            logger.warning(
                "Dataset '%s' has %d classes but model was initialized with num_classes=%d. "
                "Using the model's configured value (%d). If this is unintentional, "
                "reinitialize the model with num_classes=%d.",
                dataset_dir,
                dataset_num_classes,
                model_num_classes,
                model_num_classes,
                dataset_num_classes,
            )
        # Match the schema width to the final detection head without making inferred slots sticky.
        head_width = self.model_config.num_classes
        if keypoint_schema and len(keypoint_schema) < head_width and dataset_file != "coco":
            padded_schema = keypoint_schema + [0] * (head_width - len(keypoint_schema))
            if self.model_config._keypoint_schema_from_dataset:
                self.model_config._set_keypoint_schema_from_dataset(padded_schema)
            else:
                self.model_config.num_keypoints_per_class = padded_schema
            if model_args is not None:
                model_args.num_keypoints_per_class = padded_schema

    @staticmethod
    def _roboflow_keypoint_annotation_path(dataset_dir: str) -> Path | None:
        """Return the Roboflow COCO train annotation path when it exists.

        Args:
            dataset_dir: Path to the Roboflow dataset root.

        Returns:
            Train split annotation path, or ``None`` when the dataset is not Roboflow COCO style.

        Raises:
            This helper does not raise.

        Example:
            >>> from rfdetr.detr import RFDETR
            >>> RFDETR._roboflow_keypoint_annotation_path("/missing") is None
            True
        """
        if not is_valid_coco_dataset(dataset_dir):
            return None
        annotation_path = Path(dataset_dir) / "train" / "_annotations.coco.json"
        return annotation_path if annotation_path.exists() else None

    @staticmethod
    def _coco_keypoint_annotation_path(dataset_dir: str, train_annotations: PathLikeStr | None = None) -> Path | None:
        """Return the native COCO train keypoint annotation path when it exists.

        Args:
            dataset_dir: Path to the COCO dataset root.
            train_annotations: ``TrainConfig.train_annotations``.

        Returns:
            Path to *train_annotations*, by default ``annotations/person_keypoints_train2017.json``, or ``None`` when
            it is absent.

        Raises:
            This helper does not raise.

        Example:
            >>> from rfdetr.detr import RFDETR
            >>> RFDETR._coco_keypoint_annotation_path("/missing") is None
            True
        """
        annotation_path = _coco_annotation_path(dataset_dir, "train", train_annotations, use_keypoints=True)
        return annotation_path if annotation_path.exists() else None

    def _align_keypoint_schema_from_dataset(self, config: TrainConfig) -> None:
        """Infer or validate keypoint schema from COCO, Roboflow COCO, or YOLO pose metadata.

        Args:
            config: Training configuration containing dataset location and format.

        Returns:
            ``None``. The model config is updated in-place when dataset metadata is available.

        Raises:
            This method does not raise for missing or malformed metadata; later dataset construction still validates
            keypoint-mode requirements.

        Example:
            >>> from rfdetr.config import RFDETRKeypointPreviewConfig, TrainConfig
            >>> from rfdetr.detr import RFDETR
            >>> model = object.__new__(RFDETR)
            >>> model.model_config = RFDETRKeypointPreviewConfig(pretrain_weights=None)
            >>> model.model = type("Context", (), {"args": None})()
            >>> model._align_keypoint_schema_from_dataset(TrainConfig(dataset_dir="/missing", tensorboard=False))
        """

        from rfdetr.detr._core import RFDETR  # local: detr imports this module

        if not self.model_config.use_grouppose_keypoints:
            return
        dataset_file = getattr(config, "dataset_file", None)
        if dataset_file not in ("coco", "roboflow", "yolo"):
            return
        dataset_dir = getattr(config, "dataset_dir", None)
        if not dataset_dir:
            return

        if not hasattr(self, "_keypoint_schema_cache"):
            self._keypoint_schema_cache: dict[Any, Any] = {}

        train_annotations = getattr(config, "train_annotations", None)
        cache_key = (dataset_file, dataset_dir, train_annotations)
        if cache_key in self._keypoint_schema_cache:
            inferred, source_path, source_kind = self._keypoint_schema_cache[cache_key]
        else:
            try:
                if dataset_file == "coco":
                    annotation_path = RFDETR._coco_keypoint_annotation_path(dataset_dir, train_annotations)
                    if annotation_path is None:
                        return
                    source_path = annotation_path
                    source_kind = "COCO"
                    inferred = infer_coco_keypoint_schema(annotation_path)
                elif dataset_file == "roboflow":
                    annotation_path = RFDETR._roboflow_keypoint_annotation_path(dataset_dir)
                    if annotation_path is not None:
                        source_path = annotation_path
                        source_kind = "Roboflow COCO"
                        inferred = infer_coco_keypoint_schema(annotation_path)
                    else:
                        yolo_data_file = find_yolo_data_file(dataset_dir)
                        if yolo_data_file is None:
                            return
                        source_path = yolo_data_file
                        source_kind = "YOLO pose"
                        inferred = infer_yolo_keypoint_schema(yolo_data_file)
                else:
                    yolo_data_file = find_yolo_data_file(dataset_dir)
                    if yolo_data_file is None:
                        return
                    source_path = yolo_data_file
                    source_kind = "YOLO pose"
                    inferred = infer_yolo_keypoint_schema(yolo_data_file)
            except (FileNotFoundError, ValueError, KeyError, OSError) as exc:
                logger.info("Could not infer keypoint schema from dataset '%s': %s", dataset_dir, exc)
                return
            self._keypoint_schema_cache[cache_key] = (inferred, source_path, source_kind)

        inferred_schema = inferred.num_keypoints_per_class
        if not getattr(config, "keypoint_flip_pairs", []):
            config.keypoint_flip_pairs = list(inferred.keypoint_flip_pairs)
        # Older configs may omit the schema; absence lets dataset inference populate it.
        current_schema = list(getattr(self.model_config, "num_keypoints_per_class", []) or [])
        user_set_schema = (
            "num_keypoints_per_class" in self.model_config.model_fields_set
            and not self.model_config._keypoint_schema_from_dataset
        )

        if user_set_schema and active_keypoint_counts(current_schema) == active_keypoint_counts(inferred_schema):
            return

        if current_schema != inferred_schema:
            if user_set_schema:
                logger.warning(
                    "Configured num_keypoints_per_class=%s does not match dataset keypoint metadata %s from '%s'. "
                    "Using dataset metadata as the source of truth.",
                    current_schema,
                    inferred_schema,
                    source_path,
                )
            elif not self.model_config._keypoint_schema_from_dataset:
                if _is_bg_first_schema(current_schema) and inferred_schema and not _is_bg_first_schema(inferred_schema):
                    warnings.warn(
                        f"Loaded checkpoint uses a legacy background-first keypoint schema "
                        f"num_keypoints_per_class={current_schema!r}, but the dataset infers "
                        f"active-first {inferred_schema!r}. Training will shift person from slot 1 "
                        f"to slot 0; the pretrained class-head rows move with it when the weights are reloaded for "
                        f"training. "
                        f"Pass num_keypoints_per_class={current_schema!r} to the model constructor "
                        f"to keep the legacy schema.",
                        UserWarning,
                        stacklevel=2,
                    )
                logger.info(
                    "Inferred num_keypoints_per_class=%s from %s keypoint metadata at '%s'.",
                    inferred_schema,
                    source_kind,
                    source_path,
                )
            self.model_config._set_keypoint_schema_from_dataset(inferred_schema)
            model_args = getattr(self.model, "args", None)
            if model_args is not None:
                model_args.num_keypoints_per_class = inferred_schema
