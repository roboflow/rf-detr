# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""COCOEvalCallback scores crowd (``iscrowd=1``) ground truth the way pycocotools does.

``ConvertCoco`` drops crowd annotations from every dataset target so training never matches them. Evaluation must still
see them: under the COCO protocol a detection that lands on a crowd region is ignored, not counted as a false positive.
These tests drive the callback hooks with a real :class:`~rfdetr.datasets.coco.CocoDetection` built from a small
annotation file, so the crowd regions reach the callback exactly as they do from a COCO-format dataset on disk.
"""

import contextlib
import io
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, get_args
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch
import torch.nn.functional as F  # noqa: N812
from PIL import Image
from pytest_mock import MockerFixture
from torch.utils.data import DistributedSampler

from rfdetr.config import CocoEvalBackend, RFDETRBaseConfig, TrainConfig
from rfdetr.datasets import get_coco_api_from_dataset
from rfdetr.datasets.coco import CocoDetection, make_coco_transforms_square_div_64
from rfdetr.datasets.webdataset.load import WebDatasetDetection, build_webdataset_loader
from rfdetr.datasets.webdataset.pack import pack_coco_to_shards
from rfdetr.models.postprocess import PostProcess, _EvalMaskGeometry, _postprocess_eval_batch
from rfdetr.training.callbacks.coco_eval import COCOEvalCallback
from rfdetr.training.module_data import RFDETRDataModule
from rfdetr.training.module_model import RFDETRModelModule
from rfdetr.utilities.box_ops import box_xyxy_to_cxcywh
from rfdetr.utilities.tensors import make_collate_fn
from tests._markers import (
    _requires_faster_coco_eval,
    _requires_hotcoco,
    _requires_pycocotools,
    _requires_ufcoco,
    _requires_vernier,
    _requires_webdataset,
)

# Every eval backend `CocoEvalBackend` names, each carrying the skip mark for the package it needs.
_BACKEND_ONLY = {
    "hotcoco": _requires_hotcoco,
    "hotcoco_streaming": _requires_hotcoco,
    "faster_coco_eval": _requires_faster_coco_eval,
    "ufcoco": _requires_ufcoco,
    "vernier": _requires_vernier,
}
_ALL_BACKENDS = [pytest.param(backend, marks=_BACKEND_ONLY[backend]) for backend in get_args(CocoEvalBackend)]

# Power-of-two image sides keep every normalised box coordinate exact in float32, so boxes survive the
# normalise/denormalise round trip bit for bit and the metric comparisons below can be exact.
_WIDTH = 256
_HEIGHT = 128
_CATEGORIES = [
    {"id": 1, "name": "person", "supercategory": "person"},
    {"id": 2, "name": "car", "supercategory": "vehicle"},
]
# Epoch-start, batch-end and epoch-end hooks for each evaluation split.
_HOOKS = {
    "val": ("on_validation_epoch_start", "on_validation_batch_end", "on_validation_epoch_end"),
    "test": ("on_test_epoch_start", "on_test_batch_end", "on_test_epoch_end"),
}
_SPLITS = ["val", "test"]


def _annotation(
    annotation_id: int,
    image_id: int,
    bbox: list[float],
    category_id: int = 1,
    iscrowd: int = 0,
    segmentation: Any = None,
) -> dict[str, Any]:
    """Return one COCO annotation; without ``segmentation`` its mask is the ``[x, y, w, h]`` box as a polygon.

    Examples:
        >>> _annotation(7, 1, [8, 16, 32, 64], iscrowd=1)["segmentation"]
        [[8, 16, 40, 16, 40, 80, 8, 80]]
    """
    x, y, w, h = bbox
    return {
        "id": annotation_id,
        "image_id": image_id,
        "category_id": category_id,
        "bbox": list(bbox),
        "area": w * h,
        "iscrowd": iscrowd,
        "segmentation": [[x, y, x + w, y, x + w, y + h, x, y + h]] if segmentation is None else segmentation,
    }


def _uncompressed_rle(mask: np.ndarray) -> dict[str, Any]:
    """Return a binary ``mask`` as an uncompressed COCO RLE, the format COCO's own crowd annotations use.

    Examples:
        >>> _uncompressed_rle(np.array([[0, 1], [0, 1]], dtype=np.uint8))
        {'size': [2, 2], 'counts': [2, 2]}
    """
    counts: list[int] = []
    current, run = 0, 0
    for value in mask.flatten(order="F").tolist():
        if value != current:
            counts.append(run)
            current, run = value, 0
        run += 1
    counts.append(run)
    return {"size": list(mask.shape), "counts": counts}


def _coco_dataset(
    root: Path,
    annotations: list[dict[str, Any]],
    images: int = 1,
    categories: list[dict[str, Any]] | None = None,
    transforms: Any = None,
    **dataset_kwargs: Any,
) -> CocoDetection:
    """Write ``images`` blank images and a COCO file holding ``annotations``, and load them as a ``CocoDetection``.

    Image ids run from 1. ``transforms=None`` (the default) leaves targets as ``ConvertCoco`` returns them. The load is
    silenced because pycocotools prints its indexing progress.

    Examples:
        >>> import tempfile
        >>> with tempfile.TemporaryDirectory() as tmp:
        ...     dataset = _coco_dataset(Path(tmp), [_annotation(1, 2, [8, 8, 16, 16], iscrowd=1)], images=2)
        ...     len(dataset), dataset.coco.anns[1]["iscrowd"]
        (2, 1)
    """
    (root / "images").mkdir(parents=True, exist_ok=True)
    image_entries = []
    for image_id in range(1, images + 1):
        file_name = f"{image_id}.png"
        Image.new("RGB", (_WIDTH, _HEIGHT)).save(root / "images" / file_name)
        image_entries.append({"id": image_id, "file_name": file_name, "width": _WIDTH, "height": _HEIGHT})
    annotation_file = root / "annotations.json"
    annotation_file.write_text(
        json.dumps({"images": image_entries, "annotations": annotations, "categories": categories or _CATEGORIES})
    )
    with contextlib.redirect_stdout(io.StringIO()):
        return CocoDetection(root / "images", annotation_file, transforms=transforms, **dataset_kwargs)


def _eval_targets(dataset: CocoDetection) -> list[dict[str, torch.Tensor]]:
    """Return every sample's target as the evaluation loader hands it to the callback: boxes as normalised CxCyWH.

    With ``transforms=None`` the dataset returns ``ConvertCoco``'s absolute xyxy boxes; the conversion below is the
    evaluation pipeline's ``Normalize`` step.

    Examples:
        >>> import tempfile
        >>> with tempfile.TemporaryDirectory() as tmp:
        ...     dataset = _coco_dataset(Path(tmp), [_annotation(1, 1, [64, 32, 128, 64])])
        ...     _eval_targets(dataset)[0]["boxes"].tolist()
        [[0.5, 0.5, 0.5, 0.5]]
    """
    targets = []
    for index in range(len(dataset)):
        _, target = dataset[index]
        height, width = target["orig_size"].tolist()
        scale = torch.tensor([width, height, width, height], dtype=torch.float32)
        target["boxes"] = box_xyxy_to_cxcywh(target["boxes"]) / scale
        targets.append(target)
    return targets


def _prediction(
    boxes: list[list[float]],
    scores: list[float],
    labels: list[int],
    mask_grid: tuple[int, int] | None = None,
) -> dict[str, torch.Tensor]:
    """Return one image's ``PostProcess``-style prediction, boxes in original-image xyxy pixels.

    With ``mask_grid`` each box is also a filled ``[K, 1, H, W]`` mask: the box scaled from the ``_WIDTH`` x
    ``_HEIGHT`` image onto that grid.

    Examples:
        >>> prediction = _prediction([[0, 0, 128, 64]], [0.9], [1], mask_grid=(64, 128))
        >>> tuple(prediction["masks"].shape), int(prediction["masks"].sum())
        ((1, 1, 64, 128), 2048)
    """
    prediction = {
        "boxes": torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
        "scores": torch.tensor(scores, dtype=torch.float32),
        "labels": torch.tensor(labels, dtype=torch.int64),
    }
    if mask_grid is not None:
        grid_height, grid_width = mask_grid
        masks = torch.zeros(len(boxes), 1, grid_height, grid_width, dtype=torch.bool)
        for index, (x0, y0, x1, y1) in enumerate(boxes):
            rows = slice(round(y0 * grid_height / _HEIGHT), round(y1 * grid_height / _HEIGHT))
            cols = slice(round(x0 * grid_width / _WIDTH), round(x1 * grid_width / _WIDTH))
            masks[index, 0, rows, cols] = True
        prediction["masks"] = masks
    return prediction


def _module(compute_train_metrics: bool = False) -> MagicMock:
    """Return a mock detection LightningModule on CPU.

    Examples:
        >>> _module(compute_train_metrics=True).train_config.compute_train_metrics
        True
    """
    module = MagicMock(name="pl_module")
    module.device = "cpu"
    module.model_config = SimpleNamespace(use_grouppose_keypoints=False, num_classes=2)
    module.train_config = SimpleNamespace(compute_train_metrics=compute_train_metrics)
    return module


def _trainer(dataset: Any) -> MagicMock:
    """Return a mock trainer whose datamodule serves ``dataset`` for every split, with metric tables silenced.

    Examples:
        >>> _trainer("split").datamodule._dataset_test
        'split'
    """
    trainer = MagicMock(name="trainer")
    trainer.datamodule = SimpleNamespace(_dataset_train=dataset, _dataset_val=dataset, _dataset_test=dataset)
    trainer.callbacks = []
    trainer.callback_metrics = {}
    trainer.is_global_zero = False  # metric tables are printed by rank zero only
    return trainer


def test_trainer_datamodule_shim_matches_real_dataset_attribute_names() -> None:
    """``_trainer``'s mock datamodule must name the same private attributes ``RFDETRDataModule`` actually exposes.

    ``_get_crowd_regions`` resolves the split's dataset via ``getattr(datamodule, f"_dataset_{split}", None)`` — an
    f-string, not a literal lookup. ``_trainer`` restates the same two names by hand in a ``SimpleNamespace``; a rename
    in ``RFDETRDataModule`` would leave every crowd test in this file green while the real feature silently stops
    finding crowd regions in production.
    """
    model_config = RFDETRBaseConfig(pretrain_weights=None, device="cpu", num_classes=1)
    train_config = TrainConfig(
        dataset_dir="/nonexistent/dataset",
        output_dir="/nonexistent/output",
        epochs=1,
        lr=1e-4,
        lr_encoder=1.5e-4,
        batch_size=2,
        weight_decay=1e-4,
        lr_scheduler_kwargs={"lr_drop": 8},
        warmup_epochs=1.0,
        drop_path=0.0,
        multi_scale=False,
        expanded_scales=False,
        grad_accum_steps=1,
        tensorboard=False,
    )
    datamodule = RFDETRDataModule(model_config, train_config)

    for split in ("train", "val", "test"):
        assert hasattr(datamodule, f"_dataset_{split}")


def _metric_targets(
    callback: COCOEvalCallback,
    trainer: MagicMock,
    split: str,
    results: list[dict[str, torch.Tensor]],
    targets: list[dict[str, torch.Tensor]],
    mask_geometry: _EvalMaskGeometry | None = None,
) -> list[dict[str, torch.Tensor]]:
    """Run one evaluation batch through ``callback`` and return the ground truth its mAP metric received.

    Examples:
        >>> callback = COCOEvalCallback()
        >>> targets = [{"boxes": torch.tensor([[0.5, 0.5, 0.5, 0.5]]), "labels": torch.tensor([1]),
        ...             "orig_size": torch.tensor([_HEIGHT, _WIDTH])}]
        >>> _metric_targets(callback, _trainer(None), "val", [_prediction([], [], [])], targets)[0]["boxes"].tolist()
        [[64.0, 32.0, 192.0, 96.0]]
    """
    epoch_start, batch_end, _ = _HOOKS[split]
    module = _module()
    callback.setup(trainer, module, stage="fit" if split == "val" else "test")
    callback.map_metric = MagicMock(name="map_metric")
    getattr(callback, epoch_start)(trainer, module)
    outputs = {"results": results, "targets": targets, "mask_geometry": mask_geometry}
    getattr(callback, batch_end)(trainer, module, outputs, None, 0)
    return callback.map_metric.update.call_args.args[1]


def _evaluate(
    callback: COCOEvalCallback,
    trainer: MagicMock,
    split: str,
    results: list[dict[str, torch.Tensor]],
    targets: list[dict[str, torch.Tensor]],
) -> dict[str, float]:
    """Run a one-batch evaluation epoch with ``callback``'s real metrics and return the ``{split}/*`` values logged.

    Examples:
        >>> callback = COCOEvalCallback()
        >>> targets = [{"boxes": torch.tensor([[0.5, 0.5, 0.5, 0.5]]), "labels": torch.tensor([1]),
        ...             "orig_size": torch.tensor([_HEIGHT, _WIDTH])}]
        >>> prediction = _prediction([[64, 32, 192, 96]], [0.9], [1])
        >>> with contextlib.redirect_stdout(io.StringIO()):
        ...     metrics = _evaluate(callback, _trainer(None), "val", [prediction], targets)
        >>> metrics["val/mAP_50_95"]
        1.0
    """
    epoch_start, batch_end, epoch_end = _HOOKS[split]
    module = _module()
    callback.setup(trainer, module, stage="fit" if split == "val" else "test")
    getattr(callback, epoch_start)(trainer, module)
    getattr(callback, batch_end)(trainer, module, {"results": results, "targets": targets}, None, 0)
    getattr(callback, epoch_end)(trainer, module)
    return {key: float(value) for key, value in trainer.callback_metrics.items() if key.startswith(f"{split}/")}


# One person, and a crowd of people to the right of it (COCO xywh boxes).
_PERSON = [16, 16, 32, 32]
_PERSON_CROWD = [128, 16, 96, 96]
_PERSON_AND_CROWD = [_annotation(1, 1, _PERSON), _annotation(2, 1, _PERSON_CROWD, iscrowd=1)]
_NO_PREDICTION = [_prediction([], [], [])]


@pytest.mark.parametrize("split", _SPLITS)
class TestCrowdRegionsReachEvaluation:
    """Validation and test metrics see the crowd regions ``ConvertCoco`` removed from the dataset targets."""

    def test_detection_on_crowd_region_is_ignored_not_a_false_positive(self, tmp_path: Path, split: str) -> None:
        """A confident detection inside a crowd region must not cost AP, as under pycocotools.

        The only real person is found, so COCO AP is 1.0. Counting the higher-scored in-crowd detection as a false
        positive instead halves precision at full recall.
        """
        dataset = _coco_dataset(tmp_path, _PERSON_AND_CROWD)
        results = [_prediction([[16, 16, 48, 48], [144, 32, 176, 64]], [0.8, 0.9], [1, 1])]

        metrics = _evaluate(COCOEvalCallback(), _trainer(dataset), split, results, _eval_targets(dataset))

        assert metrics[f"{split}/mAP_50_95"] == pytest.approx(1.0), "in-crowd detection scored as a false positive"
        assert metrics[f"{split}/mAP_50"] == pytest.approx(1.0)
        # IoU of that detection with the crowd box is 0.11: the F1 sweep must not use it to decide.
        assert metrics[f"{split}/F1"] == pytest.approx(1.0), "in-crowd detection scored as a false positive in F1"
        assert metrics[f"{split}/precision"] == pytest.approx(1.0)

    @_requires_webdataset
    @pytest.mark.parametrize(
        ("crowd_hit", "expected_ap", "expected_f1"),
        [pytest.param(True, 1.0, 1.0, id="inside"), pytest.param(False, 0.5, 2 / 3, id="outside")],
    )
    def test_shards_score_crowd_regions_like_loose_files(
        self, tmp_path: Path, split: str, crowd_hit: bool, expected_ap: float, expected_f1: float
    ) -> None:
        """Real packed and loose targets give the same AP and F1 after resize and label remapping."""
        transforms = make_coco_transforms_square_div_64("val", 384)
        loose = _coco_dataset(tmp_path, _PERSON_AND_CROWD, transforms=transforms, remap_category_ids=True)
        pack_coco_to_shards(
            tmp_path / "images", tmp_path / "annotations.json", tmp_path / "shards", split=split, category_ids="remap"
        )
        shards = WebDatasetDetection(tmp_path / "shards", split, transforms=transforms)
        loader = build_webdataset_loader(
            shards, batch_size=1, collate_fn=make_collate_fn(), num_workers=0, fixed_epoch=False, world_size=1
        )
        _, packed_targets = next(iter(loader))
        second_box = [144, 32, 176, 64] if crowd_hit else [224, 32, 256, 64]
        results = [_prediction([[16, 16, 48, 48], second_box], [0.8, 0.9], [0, 0])]
        trainer = _trainer(None)
        setattr(trainer.datamodule, f"_dataset_{split}", shards)

        from_loose = _evaluate(COCOEvalCallback(), _trainer(loose), split, results, [loose[0][1]])
        from_shards = _evaluate(COCOEvalCallback(), trainer, split, results, packed_targets)

        assert from_shards == from_loose
        assert from_shards[f"{split}/mAP_50_95"] == pytest.approx(expected_ap)
        assert from_shards[f"{split}/F1"] == pytest.approx(expected_f1)

    @_requires_webdataset
    def test_active_loader_keeps_crowds_when_source_rank_changes(self, tmp_path: Path, split: str) -> None:
        """A second loader cannot change crowd scoring for the first loader's samples."""
        transforms = make_coco_transforms_square_div_64("val", 384)
        _coco_dataset(tmp_path, _PERSON_AND_CROWD, images=2)
        pack_coco_to_shards(
            tmp_path / "images",
            tmp_path / "annotations.json",
            tmp_path / "shards",
            split=split,
            max_shard_bytes=1,
            category_ids="raw",
        )
        shards = WebDatasetDetection(tmp_path / "shards", split, transforms=transforms)
        loader_args = dict(batch_size=1, collate_fn=make_collate_fn(), num_workers=0, fixed_epoch=False, world_size=2)
        active = build_webdataset_loader(shards, rank=0, **loader_args)
        build_webdataset_loader(shards, rank=1, **loader_args)
        _, targets = next(iter(active))
        trainer = _trainer(None)
        setattr(trainer.datamodule, f"_dataset_{split}", shards)
        setattr(trainer, f"{split}_dataloaders", active)
        results = [_prediction([[16, 16, 48, 48], [144, 32, 176, 64]], [0.8, 0.9], [1, 1])]

        metrics = _evaluate(COCOEvalCallback(), trainer, split, results, targets)

        assert metrics[f"{split}/mAP_50_95"] == pytest.approx(1.0)

    def test_crowd_region_is_appended_as_a_crowd_row(self, tmp_path: Path, split: str) -> None:
        """The metric ground truth carries the crowd box from the annotation file, in original pixels, flagged crowd."""
        dataset = _coco_dataset(tmp_path, _PERSON_AND_CROWD)

        targets = _metric_targets(COCOEvalCallback(), _trainer(dataset), split, _NO_PREDICTION, _eval_targets(dataset))

        assert targets[0]["boxes"].tolist() == [[16.0, 16.0, 48.0, 48.0], [128.0, 16.0, 224.0, 112.0]]
        assert targets[0]["labels"].tolist() == [1, 1]
        assert targets[0]["iscrowd"].tolist() == [0, 1], "the crowd region must be flagged, not scored as a person"

    def test_crowd_category_follows_the_dataset_label_space(self, tmp_path: Path, split: str) -> None:
        """Remapped datasets relabel crowd regions like any other annotation; categories without a label are skipped.

        This is the Roboflow COCO layout: a grouping category, and validation labels taken from the training split's
        mapping. A crowd of a category outside that mapping can never match a prediction's label, so it is dropped.
        """
        categories = [
            {"id": 0, "name": "animals", "supercategory": "none"},
            {"id": 1, "name": "cat", "supercategory": "animals"},
            {"id": 2, "name": "dog", "supercategory": "animals"},
            {"id": 3, "name": "bird", "supercategory": "animals"},
        ]
        annotations = [
            _annotation(1, 1, _PERSON, category_id=1),
            _annotation(2, 1, _PERSON_CROWD, category_id=2, iscrowd=1),
            _annotation(3, 1, [0, 64, 32, 32], category_id=3, iscrowd=1),
        ]
        dataset = _coco_dataset(
            tmp_path, annotations, categories=categories, remap_category_ids=True, cat2label={1: 0, 2: 1}
        )

        targets = _metric_targets(COCOEvalCallback(), _trainer(dataset), split, _NO_PREDICTION, _eval_targets(dataset))

        assert targets[0]["labels"].tolist() == [0, 1], "dog crowd takes the dog label; the unmapped bird is skipped"
        assert targets[0]["iscrowd"].tolist() == [0, 1]

    @pytest.mark.parametrize("rle", [False, True])
    def test_crowd_mask_is_decoded_onto_the_prediction_grid(self, tmp_path: Path, split: str, rle: bool) -> None:
        """Segmentation ground truth gains the crowd mask, decoded at full size and resized like the other GT masks."""
        crowd_mask = np.zeros((_HEIGHT, _WIDTH), dtype=np.uint8)
        crowd_mask[16:112, 128:224] = 1
        crowd = _annotation(2, 1, _PERSON_CROWD, iscrowd=1, segmentation=_uncompressed_rle(crowd_mask) if rle else None)
        dataset = _coco_dataset(tmp_path, [_annotation(1, 1, _PERSON), crowd], include_masks=True)
        grid = (_HEIGHT // 2, _WIDTH // 2)
        results = [_prediction([[16, 16, 48, 48]], [0.9], [1], mask_grid=grid)]

        callback = COCOEvalCallback(segmentation=True)
        targets = _metric_targets(callback, _trainer(dataset), split, results, _eval_targets(dataset))

        full_size = torch.as_tensor(dataset.coco.annToMask(crowd))[None, None].float()
        expected = F.interpolate(full_size, size=grid, mode="nearest")[0, 0].bool()
        assert targets[0]["masks"].shape == (2, *grid)
        assert torch.equal(targets[0]["masks"][1], expected)
        assert targets[0]["iscrowd"].tolist() == [0, 1]

    def test_padded_duplicate_adds_no_crowd_rows(self, tmp_path: Path, split: str) -> None:
        """DistributedSampler padding is dropped before the crowd lookup, so its crowd regions are not scored twice.

        Rank 1 of 2 over three images receives image 2 and then image 1 again as padding.
        """
        annotations = []
        for image_id in (1, 2, 3):
            annotations.append(_annotation(2 * image_id - 1, image_id, _PERSON))
            annotations.append(_annotation(2 * image_id, image_id, [100 + 8 * image_id, 16, 64, 64], iscrowd=1))
        dataset = _coco_dataset(tmp_path, annotations, images=3)
        trainer = _trainer(dataset)
        loader = MagicMock(name="loader")
        loader.sampler = DistributedSampler(list(range(3)), num_replicas=2, rank=1, shuffle=False)
        setattr(trainer, "val_dataloaders" if split == "val" else "test_dataloaders", loader)
        targets = _eval_targets(dataset)

        scored = _metric_targets(COCOEvalCallback(), trainer, split, _NO_PREDICTION * 2, [targets[1], targets[0]])

        assert len(scored) == 1
        assert scored[0]["iscrowd"].tolist() == [0, 1], "the one real image must carry exactly its own crowd region"
        assert scored[0]["boxes"][1].tolist() == [116.0, 16.0, 180.0, 80.0], "image 2 must get its own crowd region"

    def test_degenerate_crowd_box_reaches_ground_truth_without_crashing(self, tmp_path: Path, split: str) -> None:
        """A zero-width crowd bbox is appended as-is, unlike the training path, which drops degenerate boxes.

        ``crowd_regions_from_coco`` builds its crowd box straight from the raw bbox with no equivalent filter. Such a
        box has zero IoU with every prediction, so it can never be scored as a false positive either way — this only
        guards against a crash while decoding/appending it.
        """
        degenerate_crowd = _annotation(2, 1, [128, 16, 0, 96], iscrowd=1)
        dataset = _coco_dataset(tmp_path, [_annotation(1, 1, _PERSON), degenerate_crowd])

        scored = _metric_targets(COCOEvalCallback(), _trainer(dataset), split, _NO_PREDICTION, _eval_targets(dataset))

        assert scored[0]["iscrowd"].tolist() == [0, 1]
        assert scored[0]["boxes"][1].tolist() == [128.0, 16.0, 128.0, 112.0], "the zero-width box must reach GT as-is"


@_requires_pycocotools
@pytest.mark.parametrize("include_size", [True, False])
def test_crowd_row_matches_its_non_crowd_twin_under_the_eval_transform(tmp_path: Path, include_size: bool) -> None:
    """A compressed-RLE crowd and a polygon non-crowd twin covering the same box give the same box and mask.

    The twin goes through ``ConvertCoco``, the square validation resize and ``Normalize``; the crowd is read back from
    the annotation file. Both must end up in the same frame, box and mask alike, or the crowd would ignore detections
    somewhere other than where it is. Compressed (string ``counts``) RLE is what most exporters write.
    """
    from pycocotools import mask as pycocotools_mask

    crowd_mask = np.zeros((_HEIGHT, _WIDTH), dtype=np.uint8)
    crowd_mask[16:112, 128:224] = 1
    rle = pycocotools_mask.encode(np.asfortranarray(crowd_mask))
    rle["counts"] = rle["counts"].decode()
    annotations = [
        _annotation(1, 1, _PERSON_CROWD),
        _annotation(2, 1, _PERSON_CROWD, iscrowd=1, segmentation=rle),
    ]
    transforms = make_coco_transforms_square_div_64("val", 384)
    dataset = _coco_dataset(tmp_path, annotations, transforms=transforms, include_masks=True)
    image, target = dataset[0]
    target = target if include_size else {key: value for key, value in target.items() if key != "size"}
    grid = (image.shape[-2] // 4, image.shape[-1] // 4)
    prediction = _prediction([], [], [])
    prediction["masks"] = torch.zeros(0, 1, *grid, dtype=torch.bool)

    scored = _metric_targets(COCOEvalCallback(segmentation=True), _trainer(dataset), "val", [prediction], [target])

    boxes, masks = scored[0]["boxes"], scored[0]["masks"]
    assert scored[0]["iscrowd"].tolist() == [0, 1]
    torch.testing.assert_close(boxes[1], boxes[0], atol=1e-3, rtol=0, msg="crowd box left the twin's frame")
    overlap = (masks[0] & masks[1]).sum() / (masks[0] | masks[1]).sum()
    assert masks.shape == (2, *grid)
    assert float(overlap) > 0.99, f"crowd mask IoU with its twin is {float(overlap):.4f}"


@pytest.mark.parametrize("upsample", [True, False])
@pytest.mark.parametrize("padding_axis", [1, 2])
@pytest.mark.parametrize(
    "step",
    [
        pytest.param(RFDETRModelModule.validation_step, id="validation"),
        pytest.param(RFDETRModelModule.test_step, id="test"),
    ],
)
def test_eval_mask_geometry_ignores_padded_logits(upsample: bool, padding_axis: int, step: Any) -> None:
    """Foreground logits in batch padding cannot shrink target area or affect mask IoU."""
    content = torch.zeros((1, 8, 8), dtype=torch.bool)
    content[:, 2:6, 2:6] = True
    target = {
        "boxes": torch.tensor([[0.5, 0.5, 0.5, 0.5]]),
        "labels": torch.tensor([0]),
        "masks": content,
        "orig_size": torch.tensor([8, 8]),
        "size": torch.tensor([8, 8]),
    }
    image = torch.zeros(3, 8, 8)
    larger_shape = [3, 8, 8]
    larger_shape[padding_axis] = 16
    larger = torch.zeros(larger_shape)
    larger_target = {
        **target,
        "orig_size": torch.tensor(larger_shape[-2:]),
        "masks": torch.zeros((1, *larger_shape[-2:]), dtype=torch.bool),
    }
    samples, targets = make_collate_fn()([(image, target), (larger, larger_target)])
    height, width = samples.tensors.shape[-2:]
    logits = torch.full((2, 1, height // 2, width // 2), 10.0)
    native_mask = content[:, ::2, ::2]
    logits[0, :, :4, :4] = torch.where(native_mask, 10.0, -10.0)
    raw = {"pred_logits": torch.zeros(2, 1, 1), "pred_boxes": target["boxes"].expand(2, 1, 4), "pred_masks": logits}
    module = SimpleNamespace(
        model=None,
        _inductor_cudagraphs=False,
        _should_compute_val_loss=False,
        _resolve_eval_model=lambda: None,
        _eval_forward=lambda *_args, **_kwargs: raw,
        train_config=SimpleNamespace(compute_test_loss=False),
        postprocess=PostProcess(num_select=1, upsample_masks_to_image_size=upsample),
    )

    result = step(module, (samples, targets), batch_idx=0)
    callback = COCOEvalCallback(segmentation=True)
    preds = callback._convert_preds(result["results"])
    expected = content if upsample else native_mask
    metric_targets = callback._convert_targets(result["targets"], preds, mask_geometry=result["mask_geometry"])

    assert torch.equal(preds[0]["masks"], expected)
    assert torch.equal(metric_targets[0]["masks"], expected)


@pytest.mark.parametrize("transpose", [False, True])
@pytest.mark.parametrize("upsample", [True, False])
def test_eval_masks_preserve_coordinates_at_fractional_head_boundary(
    upsample: bool, transpose: bool, mocker: MockerFixture
) -> None:
    """Content ending between head cells keeps its pixel extent on base and secondary EMA evaluation."""
    content_width, foreground_start, mask_logits = (
        (9, 4, [-1.0, 0.8, 100.0, 100.0])
        if upsample
        else (
            11,
            8,
            [-1.0, -1.0, 1.0, 100.0],
        )
    )
    content_mask = (torch.arange(content_width) >= foreground_start).expand(1, 16, -1)
    canvas_logits = torch.tensor(mask_logits).expand(2, 1, 4, -1)
    if transpose:
        content_mask = content_mask.transpose(-2, -1)
        canvas_logits = canvas_logits.transpose(-2, -1)
    orig_sizes = torch.tensor([content_mask.shape[-2:], (16, 16)])
    boxes = torch.full((2, 1, 4), 0.5)
    target = {"masks": content_mask, "orig_size": orig_sizes[0], "boxes": boxes[0], "labels": torch.tensor([0])}
    peer = {**target, "masks": torch.zeros((1, 16, 16), dtype=torch.bool), "orig_size": orig_sizes[1]}
    samples, targets = make_collate_fn()(
        [(torch.zeros(3, *content_mask.shape[-2:]), target), (torch.zeros(3, 16, 16), peer)]
    )
    raw = {"pred_logits": torch.zeros(2, 1, 1), "pred_boxes": boxes, "pred_masks": canvas_logits}
    postprocess = PostProcess(num_select=1, upsample_masks_to_image_size=upsample)

    predictions, geometry = _postprocess_eval_batch(postprocess, raw, orig_sizes, samples)
    trainer = _trainer(None)
    module = _module()
    module.postprocess = postprocess
    callback = COCOEvalCallback(segmentation=True, eval_base_model=True)
    callback.setup(trainer, module, stage="fit")
    callback.map_metric = MagicMock(name="base_metric")
    callback.map_metric_ema = MagicMock(name="ema_metric")
    ema_model = MagicMock(name="ema_model", return_value=raw)
    ema = SimpleNamespace(_average_model=SimpleNamespace(module=SimpleNamespace(model=ema_model)))
    mocker.patch.object(callback, "_get_ema_callback", return_value=ema)
    outputs = {"results": predictions, "targets": list(targets), "mask_geometry": geometry}
    callback.on_validation_batch_end(trainer, module, outputs, (samples, targets), 0)

    expected = content_mask if upsample else torch.tensor(mask_logits[:3]).gt(0).expand(1, 4, -1)
    if not upsample and transpose:
        expected = expected.transpose(-2, -1)
    preds, metric_targets = callback.map_metric.update.call_args.args
    ema_preds, ema_targets = callback.map_metric_ema.update.call_args.args
    torch.testing.assert_close(preds[0]["masks"], expected)
    torch.testing.assert_close(metric_targets[0]["masks"], expected)
    torch.testing.assert_close(ema_preds[0]["masks"], expected)
    torch.testing.assert_close(ema_targets[0]["masks"], expected)


@_requires_pycocotools
def test_crowd_row_matches_its_non_crowd_twin_in_a_padded_batch(tmp_path: Path) -> None:
    """Regular and crowd annotations from a padded batch are scored in the original image frame.

    The collator places the twin's mask on a taller canvas, while the crowd annotation starts on the original grid.
    """
    from pycocotools import mask as pycocotools_mask

    crowd_mask = np.zeros((_HEIGHT, _WIDTH), dtype=np.uint8)
    crowd_mask[16:112, 128:224] = 1
    rle = pycocotools_mask.encode(np.asfortranarray(crowd_mask))
    rle["counts"] = rle["counts"].decode()
    annotations = [
        _annotation(1, 1, _PERSON_CROWD),
        _annotation(2, 1, _PERSON_CROWD, iscrowd=1, segmentation=rle),
    ]
    transforms = make_coco_transforms_square_div_64("val", 384)
    dataset = _coco_dataset(tmp_path, annotations, transforms=transforms, include_masks=True)
    image, target = dataset[0]
    taller_height = image.shape[-2] * 2
    taller = (torch.zeros(3, taller_height, image.shape[-1]), {"masks": torch.zeros(0, taller_height, image.shape[-1])})
    _, collated = make_collate_fn()([(image, target), taller])
    prediction = _prediction([], [], [])
    prediction["masks"] = torch.zeros(0, 1, _HEIGHT, _WIDTH, dtype=torch.bool)

    scored = _metric_targets(
        COCOEvalCallback(segmentation=True),
        _trainer(dataset),
        "val",
        [prediction],
        [collated[0]],
        mask_geometry=_EvalMaskGeometry((taller_height, image.shape[-1]), [(image.shape[-2], image.shape[-1])], None),
    )

    masks = scored[0]["masks"]
    assert scored[0]["iscrowd"].tolist() == [0, 1]
    expected = torch.as_tensor(crowd_mask, dtype=torch.bool).expand(2, -1, -1)
    assert torch.equal(masks, expected)


@_requires_pycocotools
def test_crowd_row_matches_its_non_crowd_twin_on_the_mask_head_grid_of_a_padded_batch(tmp_path: Path) -> None:
    """Masks scored at mask-head resolution keep a crowd region where its twin and its annotation put it.

    The canvas is about twice as tall as the image, so only the upper half of the mask-head grid covers it. The image is
    385 pixels tall, which the four-pixel grid does not divide, so resizing the crowd mask straight onto the kept rows
    lands one row off. The region lies off centre in both directions, so a mirrored or shifted crowd mask cannot match.
    """
    from pycocotools import mask as pycocotools_mask

    crowd_mask = np.zeros((_HEIGHT, _WIDTH), dtype=np.uint8)
    crowd_mask[16:64, 128:224] = 1
    rle = pycocotools_mask.encode(np.asfortranarray(crowd_mask))
    rle["counts"] = rle["counts"].decode()
    annotations = [
        _annotation(1, 1, [128, 16, 96, 48], segmentation=rle),
        _annotation(2, 1, [128, 16, 96, 48], iscrowd=1, segmentation=rle),
    ]
    transforms = make_coco_transforms_square_div_64("val", (385, 384))
    dataset = _coco_dataset(tmp_path, annotations, transforms=transforms, include_masks=True)
    image, target = dataset[0]
    content_height, content_width = image.shape[-2:]
    canvas_size = (768, content_width)
    head_size = (canvas_size[0] // 4, canvas_size[1] // 4)
    taller = (torch.zeros(3, *canvas_size), {"masks": torch.zeros(0, *canvas_size)})
    _, collated = make_collate_fn()([(image, target), taller])
    prediction = _prediction([], [], [])
    prediction["masks"] = torch.zeros(0, 1, content_height // 4, content_width // 4, dtype=torch.bool)

    scored = _metric_targets(
        COCOEvalCallback(segmentation=True),
        _trainer(dataset),
        "val",
        [prediction],
        [collated[0]],
        mask_geometry=_EvalMaskGeometry(canvas_size, [(content_height, content_width)], head_size),
    )

    # Grid row i reads image row 4 * i, which is annotation row 512 * i // 385. Annotation rows 16 to 64 are then grid
    # rows 13 to 49, where a direct resize gives 12 to 48. Annotation columns 128 to 224 are scaled by 3/8.
    expected = torch.zeros(96, 96, dtype=torch.bool)
    expected[13:49, 48:84] = True
    assert scored[0]["iscrowd"].tolist() == [0, 1]
    torch.testing.assert_close(scored[0]["masks"], expected.expand(2, -1, -1))


class TestCrowdLookupIsANoOpWithoutCocoAnnotations:
    """Datasets or targets that cannot name a crowd region leave the metric ground truth untouched."""

    @pytest.mark.parametrize(
        ("datamodule_dataset", "keep_image_id"),
        [
            pytest.param("none", True, id="no-datamodule-dataset"),
            pytest.param("no-coco-api", True, id="dataset-without-coco-api"),
            pytest.param("coco", False, id="target-without-image-id"),
        ],
    )
    def test_targets_keep_only_their_own_rows(
        self, tmp_path: Path, datamodule_dataset: str, keep_image_id: bool
    ) -> None:
        """No COCO API (custom datasets) or no ``image_id`` on the target means no crowd rows."""
        dataset = _coco_dataset(tmp_path, _PERSON_AND_CROWD)
        served = {"none": None, "no-coco-api": [dataset[0]], "coco": dataset}[datamodule_dataset]
        targets = _eval_targets(dataset)
        if not keep_image_id:
            del targets[0]["image_id"]

        scored = _metric_targets(COCOEvalCallback(), _trainer(served), "val", _NO_PREDICTION, targets)

        assert scored[0]["labels"].tolist() == [1]
        assert scored[0]["iscrowd"].tolist() == [0]

    def test_train_split_metrics_do_not_place_crowd_regions(self, tmp_path: Path) -> None:
        """Train-split metrics run on augmented images, where annotation-file crowd geometry no longer lines up."""
        dataset = _coco_dataset(tmp_path, _PERSON_AND_CROWD)
        trainer = _trainer(dataset)
        module = _module(compute_train_metrics=True)
        callback = COCOEvalCallback()
        callback.setup(trainer, module, stage="fit")
        callback.map_metric_train = MagicMock(name="map_metric_train")

        outputs = {"results": _NO_PREDICTION, "targets": _eval_targets(dataset)}
        callback.on_train_batch_end(trainer, module, outputs, None, 0)

        assert callback.map_metric_train.update.call_args.args[1][0]["iscrowd"].tolist() == [0]


def test_segmentation_ema_targets_carry_crowd_rows_on_the_ema_grid(tmp_path: Path) -> None:
    """Segmentation converts targets a second time for the EMA grid; that conversion must add the crowd too."""
    dataset = _coco_dataset(tmp_path, _PERSON_AND_CROWD, include_masks=True)
    ema_callback = MagicMock(name="ema_callback")
    ema_callback.get_ema_model_state_dict = MagicMock(name="get_ema_model_state_dict")
    ema_callback._average_model = SimpleNamespace(module=SimpleNamespace(model=MagicMock(return_value={})))
    trainer = _trainer(dataset)
    trainer.callbacks = [ema_callback]
    module = _module()
    module.postprocess.return_value = [_prediction([[16, 16, 48, 48]], [0.9], [1], mask_grid=(32, 64))]
    callback = COCOEvalCallback(segmentation=True, eval_base_model=True)
    callback.setup(trainer, module, stage="fit")
    callback.map_metric = MagicMock(name="map_metric")
    callback.map_metric_ema = MagicMock(name="map_metric_ema")
    outputs = {
        "results": [_prediction([[16, 16, 48, 48]], [0.9], [1], mask_grid=(64, 128))],
        "targets": _eval_targets(dataset),
    }

    callback.on_validation_batch_end(trainer, module, outputs, (torch.zeros(1), None), 0)

    ema_targets = callback.map_metric_ema.update.call_args.args[1]
    assert ema_targets[0]["iscrowd"].tolist() == [0, 1]
    assert ema_targets[0]["masks"].shape == (2, 32, 64)


# Three images: a crowd of people beside two people and a car, a crowd of cars beside one car, and one person with no
# crowd at all. Box coordinates are COCO xywh.
_CAR_CROWD_MASK = np.zeros((_HEIGHT, _WIDTH), dtype=np.uint8)
_CAR_CROWD_MASK[0:128, 0:128] = 1
_PARITY_ANNOTATIONS = [
    _annotation(1, 1, [16, 16, 32, 48]),
    _annotation(2, 1, [64, 16, 32, 48]),
    _annotation(3, 1, [128, 8, 112, 112], iscrowd=1),
    _annotation(4, 1, [16, 80, 64, 32], category_id=2),
    _annotation(5, 2, [0, 0, 128, 128], category_id=2, iscrowd=1, segmentation=_uncompressed_rle(_CAR_CROWD_MASK)),
    _annotation(6, 2, [160, 32, 48, 48], category_id=2),
    _annotation(7, 3, [100, 40, 40, 60]),
]
# Per image: xyxy boxes, scores, labels. In-crowd person detections lie 100%, 62.5% and 30% inside the crowd; a car in
# the person crowd stays a false positive (crowds ignore only their own category). No overlap sits exactly on a 0.05
# IoU step, where float32 and float64 threshold grids could disagree.
_PARITY_DETECTIONS = [
    (
        [
            [16, 16, 48, 64],
            [68, 20, 100, 68],
            [150, 30, 174, 54],
            [113, 24, 153, 64],
            [100, 20, 140, 60],
            [20, 82, 84, 114],
            [160, 40, 200, 80],
        ],
        [0.95, 0.6, 0.9, 0.85, 0.55, 0.8, 0.75],
        [1, 1, 1, 1, 1, 2, 2],
    ),
    (
        [[162, 30, 210, 82], [8, 8, 40, 40], [60, 60, 120, 120], [101, 90, 141, 126], [200, 90, 240, 120]],
        [0.9, 0.95, 0.5, 0.3, 0.4],
        [2, 2, 2, 2, 1],
    ),
    ([[104, 40, 140, 104], [10, 10, 30, 30]], [0.7, 0.65], [1, 1]),
]


def _pycocotools_stats(
    annotation_file: Path, results: list[dict[str, torch.Tensor]], iou_type: str, max_dets: int
) -> np.ndarray:
    """Score ``results`` (image ids 1, 2, ...) against the raw annotation file with pycocotools, crowd included.

    Examples:
        >>> import tempfile
        >>> with tempfile.TemporaryDirectory() as tmp:
        ...     _ = _coco_dataset(Path(tmp), [_annotation(1, 1, _PERSON)])
        ...     prediction = _prediction([[16, 16, 48, 48]], [0.9], [1])
        ...     stats = _pycocotools_stats(Path(tmp) / "annotations.json", [prediction], "bbox", 100)
        >>> round(float(stats[0]), 6)
        1.0
    """
    import pycocotools.mask as mask_utils
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    detections = []
    for image_id, result in enumerate(results, start=1):
        for index, (box, score, label) in enumerate(
            zip(result["boxes"].tolist(), result["scores"].tolist(), result["labels"].tolist())
        ):
            detection: dict[str, Any] = {"image_id": image_id, "category_id": label, "score": score}
            if iou_type == "bbox":
                detection["bbox"] = [box[0], box[1], box[2] - box[0], box[3] - box[1]]
            else:
                mask = result["masks"][index, 0].numpy().astype(np.uint8)
                rle = mask_utils.encode(np.asfortranarray(mask))
                rle["counts"] = rle["counts"].decode()
                detection["segmentation"] = rle
            detections.append(detection)
    with contextlib.redirect_stdout(io.StringIO()):
        ground_truth = COCO(str(annotation_file))
        evaluator = COCOeval(ground_truth, ground_truth.loadRes(detections), iou_type)
        evaluator.params.maxDets = [1, 10, max_dets]
        evaluator.evaluate()
        evaluator.accumulate()
        evaluator.summarize()
    return evaluator.stats


@_requires_pycocotools
@pytest.mark.parametrize("backend", _ALL_BACKENDS)
@pytest.mark.parametrize("segmentation", [False, True])
def test_callback_metrics_equal_pycocotools(tmp_path: Path, backend: str, segmentation: bool) -> None:
    """On a small COCO file with crowd regions, callback box and mask metrics equal pycocotools."""
    dataset = _coco_dataset(tmp_path, _PARITY_ANNOTATIONS, images=3, include_masks=segmentation)
    grid = (_HEIGHT, _WIDTH) if segmentation else None
    results = [_prediction(boxes, scores, labels, mask_grid=grid) for boxes, scores, labels in _PARITY_DETECTIONS]
    # pycocotools reads its headline stats[0] at maxDets=100 whatever the configured thresholds, so both use 100.
    callback = COCOEvalCallback(max_dets=100, segmentation=segmentation, eval_backend=backend)

    with contextlib.redirect_stdout(io.StringIO()):
        metrics = _evaluate(callback, _trainer(dataset), "val", results, _eval_targets(dataset))

    expected = {"bbox": _pycocotools_stats(tmp_path / "annotations.json", results, "bbox", 100)}
    observed = {
        "bbox": [metrics["val/mAP_50_95"], metrics["val/mAP_50"], metrics["val/mAP_75"], metrics["val/mAR"]],
    }
    stat_indices = {"bbox": [0, 1, 2, 8]}
    if segmentation:
        expected["segm"] = _pycocotools_stats(tmp_path / "annotations.json", results, "segm", 100)
        observed["segm"] = [metrics["val/segm_mAP_50_95"], metrics["val/segm_mAP_50"]]
        stat_indices["segm"] = [0, 1]
    for iou_type, values in observed.items():
        reference = [float(expected[iou_type][index]) for index in stat_indices[iou_type]]
        assert values == pytest.approx(reference, abs=1e-6), f"{iou_type}: rf-detr {values} vs {reference}"


def test_mixed_batch_crowd_rows_land_against_the_correct_image_id(tmp_path: Path) -> None:
    """Each image in a mixed three-image batch carries only its own crowd region, not a neighbor's.

    ``test_callback_metrics_equal_pycocotools`` batches a person crowd, a car crowd, and an uncrowded image through one
    ``on_validation_batch_end`` call but only asserts the final aggregate mAP/mAR. A misindexing bug that swapped two
    images' same-class crowd regions would still land on the same aggregate score, so this asserts per image instead.
    """
    dataset = _coco_dataset(tmp_path, _PARITY_ANNOTATIONS, images=3)

    scored = _metric_targets(COCOEvalCallback(), _trainer(dataset), "val", _NO_PREDICTION * 3, _eval_targets(dataset))

    assert len(scored) == 3
    # Image 1: 3 real boxes (person, person, car) plus its own person crowd, appended last.
    assert scored[0]["iscrowd"].tolist() == [0, 0, 0, 1]
    assert scored[0]["labels"].tolist()[-1] == 1
    assert scored[0]["boxes"][-1].tolist() == [128.0, 8.0, 240.0, 120.0]
    # Image 2: 1 real box (car) plus its own car crowd, not image 1's person crowd.
    assert scored[1]["iscrowd"].tolist() == [0, 1]
    assert scored[1]["labels"].tolist()[-1] == 2
    assert scored[1]["boxes"][-1].tolist() == [0.0, 0.0, 128.0, 128.0]
    # Image 3 has no crowd annotation at all.
    assert scored[2]["iscrowd"].tolist() == [0]


def test_missing_image_id_only_drops_its_own_targets_crowd_rows(tmp_path: Path) -> None:
    """One target lacking ``image_id`` in a mixed batch loses only its own crowd rows, not the whole batch's.

    ``add_crowd`` used to gate on ``all("image_id" in t for t in targets)``: one target missing ``image_id`` silently
    disabled crowd injection for every target in the batch. This pins the per-target fix on the same three-image
    fixture ``test_mixed_batch_crowd_rows_land_against_the_correct_image_id`` uses, with image 2's ``image_id``
    removed — image 1 and image 3 must still get their own crowd handling.
    """
    dataset = _coco_dataset(tmp_path, _PARITY_ANNOTATIONS, images=3)
    targets = _eval_targets(dataset)
    del targets[1]["image_id"]

    scored = _metric_targets(COCOEvalCallback(), _trainer(dataset), "val", _NO_PREDICTION * 3, targets)

    assert len(scored) == 3
    # Image 1 (image_id intact) still gets its own person crowd appended.
    assert scored[0]["iscrowd"].tolist() == [0, 0, 0, 1]
    # Image 2 (image_id missing) loses only its own crowd row — batch-wide degradation would also strip image 1's.
    assert scored[1]["iscrowd"].tolist() == [0]
    # Image 3 (image_id intact, no crowd annotation) is unaffected either way.
    assert scored[2]["iscrowd"].tolist() == [0]


def test_crowd_regions_resolved_once_and_cached_across_batches(tmp_path: Path, mocker: MockerFixture) -> None:
    """The COCO API lookup backing crowd-region resolution runs once per split, not once per batch.

    ``_get_crowd_regions`` caches its result in ``self._crowd_regions[split]`` on first use. A caching regression that
    re-resolved on every batch would repeat the ``get_coco_api_from_dataset`` lookup (and, on a real dataset, its cost)
    for every batch of every epoch instead of once for the whole run.
    """
    dataset = _coco_dataset(tmp_path, _PERSON_AND_CROWD)
    callback = COCOEvalCallback()
    trainer = _trainer(dataset)
    module = _module()
    callback.setup(trainer, module, stage="fit")
    callback.map_metric = MagicMock(name="map_metric")
    callback.on_validation_epoch_start(trainer, module)
    outputs = {"results": _NO_PREDICTION, "targets": _eval_targets(dataset)}
    get_coco_api = mocker.patch(
        "rfdetr.training.callbacks.coco_eval.get_coco_api_from_dataset", wraps=get_coco_api_from_dataset
    )

    callback.on_validation_batch_end(trainer, module, outputs, None, 0)
    callback.on_validation_batch_end(trainer, module, outputs, None, 1)

    get_coco_api.assert_called_once()
