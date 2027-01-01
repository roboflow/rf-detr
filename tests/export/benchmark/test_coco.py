# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Tests for the COCO val2017 accuracy helpers the export cookbooks score each exported model with.

Everything runs on a tiny synthetic COCO file written to ``tmp_path``; no network access and no real model.
"""

from __future__ import annotations

import io
import json
import os
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import ANY, DEFAULT, MagicMock, Mock, patch

import numpy as np
import pytest
import supervision as sv
import torch
from PIL import Image
from pytest_mock import MockerFixture

from rfdetr.export import benchmark
from rfdetr.export._benchmark import (
    CocoValSubset,
    _download,
    evaluate_coco_ap,
    evaluate_coco_map,
    evaluate_coco_predictions,
    fetch_coco_val2017,
    select_coco_val_ids,
)
from rfdetr.export._runtime.metadata import write_metadata
from tests._oriented_photo import upright_reference, write_oriented_photo
from tests.export.core.test_metadata import _make_metadata

#: Ground truth per image: one box in pixel ``xywh`` and its sparse COCO category ID.
_GT_BOXES = {1: ([8.0, 8.0, 32.0, 24.0], 18), 2: ([20.0, 4.0, 16.0, 40.0], 90), 3: ([0.0, 0.0, 30.0, 30.0], 1)}
#: Each image gets its own ``(width, height)``, so a fake runtime can tell which image it was handed.
_IMAGE_SIZES = {1: (64, 64), 2: (64, 80), 3: (80, 64)}


def _write_coco(root: Path) -> CocoValSubset:
    """Write a three-image COCO ``instances_val2017.json`` plus blank JPEGs under *root*.

    Args:
        root: Directory that receives ``annotations/`` and ``val2017/``.

    Returns:
        A subset over all three images.

    Examples:
        >>> import tempfile
        >>> len(_write_coco(Path(tempfile.mkdtemp())).image_ids)
        3
    """
    images_dir, annotations_dir = root / "val2017", root / "annotations"
    images_dir.mkdir(parents=True)
    annotations_dir.mkdir(parents=True)
    images, annotations = [], []
    for image_id, (bbox, category_id) in _GT_BOXES.items():
        file_name = f"{image_id:012d}.jpg"
        width, height = _IMAGE_SIZES[image_id]
        Image.new("RGB", (width, height)).save(images_dir / file_name)
        images.append(
            {
                "id": image_id,
                "file_name": file_name,
                "width": width,
                "height": height,
                "coco_url": f"http://images.cocodataset.org/val2017/{file_name}",
            }
        )
        annotations.append(
            {
                "id": image_id,
                "image_id": image_id,
                "bbox": bbox,
                "area": bbox[2] * bbox[3],
                "category_id": category_id,
                "iscrowd": 0,
            }
        )
    categories = [{"id": category_id, "name": str(category_id)} for category_id in (1, 18, 90)]
    annotations_path = annotations_dir / "instances_val2017.json"
    annotations_path.write_text(json.dumps({"images": images, "annotations": annotations, "categories": categories}))
    return CocoValSubset(images_dir=images_dir, annotations_path=annotations_path, image_ids=(1, 2, 3))


def _set_image_field(annotations_path: Path, image_id: int, key: str, value: str) -> None:
    """Rewrite one field of one image record in a COCO annotation file, as a tampered download would.

    Examples:
        >>> import tempfile
        >>> subset = _write_coco(Path(tempfile.mkdtemp()))
        >>> _set_image_field(subset.annotations_path, 1, "file_name", "../evil.jpg")
        >>> json.loads(subset.annotations_path.read_text())["images"][0]["file_name"]
        '../evil.jpg'
    """
    data = json.loads(annotations_path.read_text())
    next(image for image in data["images"] if image["id"] == image_id)[key] = value
    annotations_path.write_text(json.dumps(data))


def _write_ids_file(path: Path, n_images: int) -> Path:
    """Write a minimal annotation file that lists *n_images* image IDs, ``1`` to *n_images*.

    Examples:
        >>> import tempfile
        >>> json.loads(_write_ids_file(Path(tempfile.mkdtemp()) / "a.json", 2).read_text())
        {'images': [{'id': 1}, {'id': 2}]}
    """
    path.write_text(json.dumps({"images": [{"id": image_id} for image_id in range(1, n_images + 1)]}))
    return path


class _FakeResponse(io.BytesIO):
    """An ``urlopen`` response stand-in: a byte stream whose ``Content-Length`` may promise more than it holds.

    Args:
        body: Bytes the response actually delivers.
        content_length: Size the ``Content-Length`` header announces.

    Examples:
        >>> response = _FakeResponse(b"abc", content_length=100)
        >>> response.read(), response.headers["Content-Length"]
        (b'abc', '100')
    """

    def __init__(self, body: bytes, content_length: int) -> None:
        """Store *body* as the stream and announce *content_length* in the headers."""
        super().__init__(body)
        self.headers = {"Content-Length": str(content_length)}


def _image_id(image: Image.Image) -> int:
    """Recover the COCO image ID from the image's unique size.

    Examples:
        >>> _image_id(Image.new("RGB", (64, 80)))
        2
    """
    return next(image_id for image_id, size in _IMAGE_SIZES.items() if size == image.size)


def _gt_detections(image: Image.Image) -> sv.Detections:
    """Return the ground-truth box of *image* as already-decoded detections.

    Examples:
        >>> _gt_detections(Image.new("RGB", (64, 64))).xyxy.tolist()
        [[8.0, 8.0, 40.0, 32.0]]
    """
    (x, y, w, h), category_id = _GT_BOXES[_image_id(image)]
    return sv.Detections(
        xyxy=np.array([[x, y, x + w, y + h]], dtype=np.float32),
        confidence=np.array([0.9], dtype=np.float32),
        class_id=np.array([category_id]),
    )


def _gt_segments(image: Image.Image) -> sv.Detections:
    """Return the ground-truth box and its filled rectangular mask.

    Examples:
        >>> _gt_segments(Image.new("RGB", (64, 64))).mask.sum()
        np.int64(768)
    """
    detections = _gt_detections(image)
    x1, y1, x2, y2 = detections.xyxy[0].astype(int)
    mask = np.zeros((1, image.height, image.width), dtype=bool)
    mask[:, y1:y2, x1:x2] = True
    detections.mask = mask
    return detections


def _gt_keypoints(image: Image.Image) -> sv.KeyPoints:
    """Return seventeen visible person keypoints and the ground-truth box.

    Examples:
        >>> _gt_keypoints(Image.new("RGB", (64, 64))).xy.shape
        (1, 17, 2)
    """
    boxes = _gt_detections(image).xyxy
    xy = boxes[:, None, :2] + np.arange(1, 18, dtype=np.float32)[None, :, None]
    return sv.KeyPoints(
        xy=xy,
        class_id=np.array([1]),
        keypoint_confidence=np.ones((1, 17), dtype=np.float32),
        detection_confidence=np.array([0.9], dtype=np.float32),
        data={"xyxy": boxes},
    )


def _write_task_coco(root: Path, task: str) -> CocoValSubset:
    """Write synthetic mask or person-keypoint annotations alongside the instance file.

    Examples:
        >>> import tempfile
        >>> subset = _write_task_coco(Path(tempfile.mkdtemp()), "keypoints")
        >>> subset.keypoints_annotations_path.is_file()
        True
    """
    subset = _write_coco(root)
    data = json.loads(subset.annotations_path.read_text())
    for annotation in data["annotations"]:
        image = Image.new("RGB", _IMAGE_SIZES[annotation["image_id"]])
        if task == "segment":
            x, y, w, h = annotation["bbox"]
            annotation["segmentation"] = [[x, y, x + w, y, x + w, y + h, x, y + h]]
        else:
            points = _gt_keypoints(image)
            annotation["category_id"] = 1
            annotation["keypoints"] = np.concatenate([points.xy, np.full((1, 17, 1), 2)], axis=-1).flatten().tolist()
            annotation["num_keypoints"] = 17
    if task == "keypoints":
        data["categories"] = [{"id": 1, "name": "person", "keypoints": [str(i) for i in range(17)], "skeleton": []}]
        path = subset.keypoints_annotations_path
    else:
        path = subset.annotations_path
    path.write_text(json.dumps(data))
    return subset


def _gt_raw_outputs(image: Image.Image) -> tuple[np.ndarray, np.ndarray]:
    """Return raw ``dets``/``labels`` arrays (batch of one) whose top query decodes to the ground-truth box.

    Boxes are normalized ``cxcywh`` and the 91-slot logits put the only confident score at the category's own slot,
    the way an official sparse-ID COCO checkpoint does.

    Examples:
        >>> boxes, logits = _gt_raw_outputs(Image.new("RGB", (64, 64)))
        >>> boxes.shape, logits.shape
        ((1, 4, 4), (1, 4, 91))
    """
    (x, y, w, h), category_id = _GT_BOXES[_image_id(image)]
    width, height = image.size
    boxes = np.full((1, 4, 4), 0.25, dtype=np.float32)
    boxes[0, 0] = [(x + w / 2) / width, (y + h / 2) / height, w / width, h / height]
    logits = np.full((1, 4, 91), -10.0, dtype=np.float32)
    logits[0, 0, category_id] = 5.0
    return boxes, logits


def _gt_raw_outputs_without_batch(image: Image.Image) -> tuple[np.ndarray, np.ndarray]:
    """Return ``_gt_raw_outputs`` with the leading batch axis dropped, as a runtime that squeezes it would.

    Examples:
        >>> boxes, logits = _gt_raw_outputs_without_batch(Image.new("RGB", (64, 64)))
        >>> boxes.shape, logits.shape
        ((4, 4), (4, 91))
    """
    boxes, logits = _gt_raw_outputs(image)
    return boxes[0], logits[0]


@pytest.fixture
def download(mocker: MockerFixture) -> Mock:
    """Replace the image downloader with a recording mock, so no test touches the network.

    Examples:
        A pytest fixture -- it needs ``mocker`` to install the mock, so the example is not run:

        >>> download(mocker)  # doctest: +SKIP
        <MagicMock name='_download' id=...>
    """
    return mocker.patch("rfdetr.export._benchmark._download")


@pytest.fixture
def logger(mocker: MockerFixture) -> Mock:
    """Replace the benchmark module's logger with a recording mock.

    Examples:
        A pytest fixture -- it needs ``mocker`` to install the mock, so the example is not run:

        >>> logger(mocker)  # doctest: +SKIP
        <MagicMock name='logger' id=...>
    """
    return mocker.patch("rfdetr.export._benchmark.logger")


class TestSelectCocoValIds:
    """``select_coco_val_ids`` picks a seeded, reproducible subset of image IDs."""

    def test_same_seed_gives_same_ids(self, tmp_path: Path) -> None:
        """The same seed selects the same images, so every cookbook scores the identical subset.

        Cross-cookbook mAP comparisons only mean something when the evaluated images are the same everywhere.
        """
        path = _write_ids_file(tmp_path / "instances.json", 50)
        assert select_coco_val_ids(path, 10, seed=3) == select_coco_val_ids(path, 10, seed=3)

    def test_different_seeds_select_different_subsets(self, tmp_path: Path) -> None:
        """A different seed shuffles differently; without this a constant selector would pass the seed test above."""
        path = _write_ids_file(tmp_path / "instances.json", 50)
        assert select_coco_val_ids(path, 10, seed=0) != select_coco_val_ids(path, 10, seed=1)

    def test_subset_has_requested_size_and_distinct_members_of_split(self, tmp_path: Path) -> None:
        """The subset has exactly *n_images* IDs, none repeated, all from the split."""
        path = _write_ids_file(tmp_path / "instances.json", 50)
        ids = select_coco_val_ids(path, 10)
        assert len(ids) == len(set(ids)) == 10
        assert set(ids) <= set(range(1, 51))

    @pytest.mark.parametrize("n_images", [2.5, True, "3"])
    def test_non_integer_count_raises(self, tmp_path: Path, n_images: object) -> None:
        """A float, bool or string count is a type error up front, not a ``TypeError`` from deep inside NumPy."""
        subset = _write_coco(tmp_path)
        with pytest.raises(TypeError) as exc_info:
            select_coco_val_ids(subset.annotations_path, n_images)  # type: ignore[arg-type]

        assert "must be an int" in str(exc_info.value)

    @pytest.mark.parametrize("n_images", [0, -1])
    def test_fewer_than_one_image_raises(self, tmp_path: Path, n_images: int) -> None:
        """``0`` would score nothing and ``-1`` would silently select all but one image; both are refused."""
        subset = _write_coco(tmp_path)
        with pytest.raises(ValueError) as exc_info:
            select_coco_val_ids(subset.annotations_path, n_images)

        assert "at least 1" in str(exc_info.value)

    def test_none_selects_every_image_sorted(self, tmp_path: Path) -> None:
        """``n_images=None`` is the full split, in image-ID order, for the ``FULL_VAL`` path."""
        subset = _write_coco(tmp_path)
        assert select_coco_val_ids(subset.annotations_path, None) == [1, 2, 3]

    def test_more_images_than_split_raises(self, tmp_path: Path) -> None:
        """Asking for more images than exist fails loudly instead of silently evaluating fewer."""
        subset = _write_coco(tmp_path)
        with pytest.raises(ValueError) as exc_info:
            select_coco_val_ids(subset.annotations_path, 4)

        assert "only 3" in str(exc_info.value)


class TestFetchCocoVal2017:
    """``fetch_coco_val2017`` downloads only the selected images that are not on disk yet."""

    def test_downloads_only_missing_images(self, tmp_path: Path, download: Mock) -> None:
        """An image already on disk is not fetched again; a missing one is fetched from the fixed val2017 URL.

        Cookbooks rerun this cell on every session, so a second run must not re-download the subset.
        """
        _write_coco(tmp_path)
        (tmp_path / "val2017" / "000000000002.jpg").unlink()

        subset = fetch_coco_val2017(tmp_path, n_images=None)

        download.assert_called_once_with(
            "https://s3.amazonaws.com/images.cocodataset.org/val2017/000000000002.jpg",
            tmp_path / "val2017" / "000000000002.jpg",
        )
        assert subset.image_ids == (1, 2, 3)

    def test_n_images_downloads_only_selected_subset(self, tmp_path: Path, download: Mock) -> None:
        """With ``n_images`` set, only the selected images are fetched, not the whole split."""
        subset = _write_coco(tmp_path)
        for path in (tmp_path / "val2017").iterdir():
            path.unlink()

        fetched = fetch_coco_val2017(tmp_path, n_images=2)

        assert len(fetched.image_ids) == download.call_count == 2
        assert set(fetched.image_ids) <= set(subset.image_ids)

    @pytest.mark.parametrize("n_images", [0, -1])
    def test_fewer_than_one_image_raises_before_any_download(
        self, tmp_path: Path, n_images: int, download: Mock
    ) -> None:
        """An invalid ``n_images`` is refused up front, with nothing fetched."""
        _write_coco(tmp_path)

        with pytest.raises(ValueError) as exc_info:
            fetch_coco_val2017(tmp_path, n_images=n_images)

        assert "at least 1" in str(exc_info.value)
        download.assert_not_called()

    @pytest.mark.parametrize("file_name", ["../evil.jpg", "/abs/evil.jpg", "..", pytest.param("", id="empty")])
    def test_file_name_outside_images_dir_is_refused(self, tmp_path: Path, file_name: str, download: Mock) -> None:
        """A ``file_name`` that is not a bare name inside ``val2017/`` raises before anything is downloaded.

        The annotation file is downloaded third-party data, so its ``file_name`` is untrusted: a ``../`` component or an
        absolute path would otherwise choose where the image is written. ``..`` and the empty name pass a basename-only
        check, which is why the destination is also resolved against ``val2017/``.
        """
        subset = _write_coco(tmp_path)
        _set_image_field(subset.annotations_path, 2, "file_name", file_name)

        with pytest.raises(ValueError) as exc_info:
            fetch_coco_val2017(tmp_path, n_images=None)

        assert "Refusing COCO image file name" in str(exc_info.value)
        download.assert_not_called()

    def test_image_url_ignores_annotation_coco_url(self, tmp_path: Path, download: Mock) -> None:
        """Each image is fetched from the fixed val2017 host, never from the record's own ``coco_url``.

        A tampered ``coco_url`` (``file://``, another host) would otherwise turn the fetch into a local-file copy or a
        request to an attacker-chosen server.
        """
        subset = _write_coco(tmp_path)
        _set_image_field(subset.annotations_path, 2, "coco_url", "file:///etc/passwd")
        (tmp_path / "val2017" / "000000000002.jpg").unlink()

        fetch_coco_val2017(tmp_path, n_images=None)

        download.assert_called_once_with(
            "https://s3.amazonaws.com/images.cocodataset.org/val2017/000000000002.jpg",
            tmp_path / "val2017" / "000000000002.jpg",
        )

    def test_missing_annotations_use_shared_zip_downloader(self, tmp_path: Path, mocker: MockerFixture) -> None:
        """Without ``instances_val2017.json`` the annotation archive goes through the shared retrying zip downloader.

        That downloader rejects truncated archives, guards extraction against path traversal, and serializes concurrent
        callers; ``is_complete`` lets a caller queued behind another process skip an archive that process just finished.
        """
        subset = _write_coco(tmp_path)
        annotations = subset.annotations_path.read_text()
        subset.annotations_path.unlink()
        download_and_extract = mocker.patch(
            "rfdetr.datasets._develop._download_and_extract",
            side_effect=lambda *args, **kwargs: subset.annotations_path.write_text(annotations),
        )

        fetch_coco_val2017(tmp_path, n_images=None)

        download_and_extract.assert_called_once_with(
            "https://s3.amazonaws.com/images.cocodataset.org/annotations/annotations_trainval2017.zip",
            tmp_path,
            is_complete=ANY,
        )
        assert download_and_extract.call_args.kwargs["is_complete"]() is True


class TestDownload:
    """``_download`` puts a file at its destination only once the whole body has arrived."""

    def test_truncated_transfer_leaves_no_file(self, tmp_path: Path, mocker: MockerFixture) -> None:
        """A body shorter than ``Content-Length`` raises and leaves neither the image nor its ``.part`` behind.

        ``fetch_coco_val2017`` treats any file at the destination as already downloaded, so a truncated image that
        survived on disk would never be re-fetched; with nothing left behind, the next run fetches it again.
        """
        dest = tmp_path / "val2017" / "000000000002.jpg"
        mocker.patch("rfdetr.export._benchmark.urlopen", return_value=_FakeResponse(b"abc", 100))

        with pytest.raises(OSError) as exc_info:
            _download("http://images.cocodataset.org/val2017/000000000002.jpg", dest)

        assert "Truncated download" in str(exc_info.value)
        assert list(dest.parent.iterdir()) == []

    def test_stale_part_file_is_replaced_by_complete_image(self, tmp_path: Path, mocker: MockerFixture) -> None:
        """A ``.part`` left by a killed run is overwritten, and the complete body lands at the destination.

        A process killed mid-transfer leaves only the ``.part`` sibling; the rerun must recover from it, not keep it.
        """
        dest = tmp_path / "000000000002.jpg"
        (tmp_path / "000000000002.jpg.part").write_bytes(b"stale")
        mocker.patch("rfdetr.export._benchmark.urlopen", return_value=_FakeResponse(b"jpeg-bytes", 10))

        _download("http://images.cocodataset.org/val2017/000000000002.jpg", dest)

        assert [(path.name, path.read_bytes()) for path in tmp_path.iterdir()] == [("000000000002.jpg", b"jpeg-bytes")]

    def test_request_carries_timeout(self, tmp_path: Path, mocker: MockerFixture) -> None:
        """Each request is opened with a socket timeout, so a stalled server fails the cell instead of hanging it."""
        urlopen = mocker.patch("rfdetr.export._benchmark.urlopen", return_value=_FakeResponse(b"jpeg-bytes", 10))

        _download("http://images.cocodataset.org/val2017/000000000002.jpg", tmp_path / "000000000002.jpg")

        assert urlopen.call_args.kwargs["timeout"] > 0


class TestEvaluateCocoPredictions:
    """Score stored predictions on the whole subset or on parts of it, without a model or an image decode."""

    @staticmethod
    def _perfect_predictions() -> dict[int, sv.Detections]:
        """Return the ground-truth detections of every synthetic image, keyed by image ID.

        Examples:
            >>> sorted(TestEvaluateCocoPredictions._perfect_predictions())
            [1, 2, 3]
        """
        return {image_id: _gt_detections(Image.new("RGB", size)) for image_id, size in _IMAGE_SIZES.items()}

    def test_stored_predictions_score_as_run_did(self, tmp_path: Path) -> None:
        """Scoring what a run returned gives the AP :func:`evaluate_coco_ap` gives the run itself."""
        subset = _write_coco(tmp_path)
        stored = evaluate_coco_predictions(self._perfect_predictions(), subset, "detect")
        live = evaluate_coco_ap(_gt_detections, subset, "detect", progress=False)
        assert stored == live

    def test_scores_only_requested_images(self, tmp_path: Path) -> None:
        """A part of the subset is scored on its own: a miss outside it does not count, one inside it does."""
        subset = _write_coco(tmp_path)
        predictions = self._perfect_predictions() | {3: sv.Detections.empty()}
        whole = evaluate_coco_predictions(predictions, subset, "detect")
        part = evaluate_coco_predictions(predictions, subset, "detect", image_ids=[1, 2])
        assert (part.n_images, part.box_ap) == (2, pytest.approx(1.0))
        assert (whole.n_images, whole.box_ap) == (3, pytest.approx(2 / 3))

    @patch("rfdetr.evaluation.coco_eval.CocoEvaluator", autospec=True)
    def test_all_empty_predictions_score_zero_without_evaluator(self, evaluator: MagicMock, tmp_path: Path) -> None:
        empty = {image_id: sv.Detections.empty() for image_id in _IMAGE_SIZES}
        result = evaluate_coco_predictions(empty, _write_coco(tmp_path), "detect")
        assert (result.box_ap, result.box_ap50, result.task_ap, result.n_images) == (0.0, 0.0, None, 3)
        evaluator.assert_not_called()

    def test_missing_prediction_is_refused(self, tmp_path: Path) -> None:
        with pytest.raises(KeyError):
            evaluate_coco_predictions({1: sv.Detections.empty()}, _write_coco(tmp_path), "detect")

    @pytest.mark.parametrize("empty", [False, True])
    def test_duplicate_image_ids_are_refused(self, tmp_path: Path, empty: bool) -> None:
        """Reject repeated IDs before scoring so the reported count reflects the evaluated set."""
        subset = _write_coco(tmp_path)
        predictions = {1: sv.Detections.empty()} if empty else self._perfect_predictions()
        with pytest.raises(ValueError, match="image_ids must be unique"):
            evaluate_coco_predictions(predictions, subset, "detect", image_ids=[1, 1])

    def test_unknown_task_is_refused(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="Unknown COCO task"):
            evaluate_coco_predictions(self._perfect_predictions(), _write_coco(tmp_path), "pose")  # type: ignore[arg-type]


class TestEvaluateCocoAp:
    """Score public prediction results with the real COCO evaluator, without downloads."""

    def test_perfect_detect_predictions(self, tmp_path: Path) -> None:
        """Sparse COCO labels and exact boxes score full box AP."""
        result = evaluate_coco_ap(_gt_detections, _write_coco(tmp_path), "detect", progress=False)
        assert (result.box_ap, result.box_ap50, result.task_ap, result.task_ap50, result.n_images) == (
            pytest.approx(1.0),
            pytest.approx(1.0),
            None,
            None,
            3,
        )

    def test_perfect_segment_predictions(self, tmp_path: Path) -> None:
        """Exact binary masks score full mask AP as well as box AP."""
        result = evaluate_coco_ap(_gt_segments, _write_task_coco(tmp_path, "segment"), "segment", progress=False)
        assert (result.box_ap, result.box_ap50, result.task_ap, result.task_ap50) == pytest.approx((1.0, 1.0, 1.0, 1.0))

    def test_perfect_keypoint_predictions(self, tmp_path: Path) -> None:
        """Person keypoints score against the dedicated keypoint file, rather than instance categories."""
        result = evaluate_coco_ap(_gt_keypoints, _write_task_coco(tmp_path, "keypoints"), "keypoints", progress=False)
        assert (result.box_ap, result.box_ap50, result.task_ap, result.task_ap50) == pytest.approx((1.0, 1.0, 1.0, 1.0))

    @pytest.mark.parametrize("task", ["detect", "segment", "keypoints"])
    def test_no_detections_score_zero(self, tmp_path: Path, mocker: MockerFixture, task: str) -> None:
        """An empty run returns zeros without constructing a COCO evaluator."""
        subset = _write_task_coco(tmp_path, task)
        output = sv.KeyPoints.empty() if task == "keypoints" else sv.Detections.empty()
        evaluator = mocker.patch("rfdetr.evaluation.coco_eval.CocoEvaluator", autospec=True)
        result = evaluate_coco_ap(mocker.Mock(return_value=output), subset, task, progress=False)
        task_zero = None if task == "detect" else 0.0
        assert (result.box_ap, result.box_ap50, result.task_ap, result.task_ap50, result.n_images) == (
            0.0,
            0.0,
            task_zero,
            task_zero,
            3,
        )
        evaluator.assert_not_called()

    def test_no_detections_log_warning(self, tmp_path: Path, logger: Mock) -> None:
        """The zero result explains that the runtime produced no detections."""
        evaluate_coco_ap(lambda image: sv.Detections.empty(), _write_coco(tmp_path), "detect", progress=False)
        logger.warning.assert_called_once()
        assert "no detections" in logger.warning.call_args.args[0]

    def test_segment_without_mask_is_refused(self, tmp_path: Path) -> None:
        """Nonempty segmentation predictions require masks."""
        with pytest.raises(ValueError, match="mask"):
            evaluate_coco_ap(_gt_detections, _write_coco(tmp_path), "segment", progress=False)

    @pytest.mark.parametrize("field", ["confidence", "class_id"])
    def test_detections_without_required_field(self, tmp_path: Path, mocker: MockerFixture, field: str) -> None:
        """Detection scores and category IDs cannot be omitted."""
        output = _gt_detections(Image.new("RGB", (64, 64)))
        setattr(output, field, None)
        with pytest.raises(ValueError, match="confidence.*class_id"):
            evaluate_coco_ap(mocker.Mock(return_value=output), _write_coco(tmp_path), "detect", progress=False)

    def test_keypoints_without_boxes_is_refused(self, tmp_path: Path, mocker: MockerFixture) -> None:
        """Keypoint predictions require boxes for the accompanying box score."""
        output = _gt_keypoints(Image.new("RGB", (64, 64)))
        output.data = {}
        with pytest.raises(ValueError, match="xyxy"):
            evaluate_coco_ap(
                mocker.Mock(return_value=output), _write_task_coco(tmp_path, "keypoints"), "keypoints", progress=False
            )

    @pytest.mark.parametrize("task", ["detect", "segment", "keypoints"])
    def test_mismatched_output_type_is_refused(self, tmp_path: Path, mocker: MockerFixture, task: str) -> None:
        """Task and prediction type must agree even when predictions are empty."""
        output = sv.Detections.empty() if task == "keypoints" else sv.KeyPoints.empty()
        with pytest.raises(ValueError, match="task"):
            evaluate_coco_ap(mocker.Mock(return_value=output), _write_task_coco(tmp_path, task), task, progress=False)

    def test_keypoints_annotations_path(self, tmp_path: Path) -> None:
        """Keypoint annotations sit beside the instance annotations."""
        subset = _write_coco(tmp_path)
        assert subset.keypoints_annotations_path == subset.annotations_path.parent / "person_keypoints_val2017.json"

    def test_missed_image_before_first_detection_counts(self, tmp_path: Path, mocker: MockerFixture) -> None:
        """Lazy evaluator construction retains a missed image in the AP denominator."""
        run = mocker.Mock(
            side_effect=[
                sv.Detections.empty(),
                _gt_detections(Image.new("RGB", _IMAGE_SIZES[2])),
                _gt_detections(Image.new("RGB", _IMAGE_SIZES[3])),
            ]
        )
        result = evaluate_coco_ap(run, _write_coco(tmp_path), "detect", progress=False)
        assert (result.box_ap, result.box_ap50, result.n_images) == (pytest.approx(2 / 3), pytest.approx(2 / 3), 3)

    def test_wrong_mask_scores_zero_task_ap(self, tmp_path: Path, mocker: MockerFixture) -> None:
        """Perfect boxes cannot hide an incorrect mask in the task metric."""
        subset = _write_task_coco(tmp_path, "segment")
        subset = CocoValSubset(subset.images_dir, subset.annotations_path, (1,))
        output = _gt_segments(Image.new("RGB", _IMAGE_SIZES[1]))
        output.mask[:] = False
        result = evaluate_coco_ap(mocker.Mock(return_value=output), subset, "segment", progress=False)
        assert (result.box_ap, result.task_ap, result.task_ap50) == (pytest.approx(1.0), 0.0, 0.0)

    def test_wrong_keypoints_score_zero_task_ap(self, tmp_path: Path, mocker: MockerFixture) -> None:
        """Perfect boxes cannot hide incorrect keypoints in the task metric."""
        subset = _write_task_coco(tmp_path, "keypoints")
        subset = CocoValSubset(subset.images_dir, subset.annotations_path, (1,))
        output = _gt_keypoints(Image.new("RGB", _IMAGE_SIZES[1]))
        output.xy += 100
        result = evaluate_coco_ap(mocker.Mock(return_value=output), subset, "keypoints", progress=False)
        assert (result.box_ap, result.task_ap, result.task_ap50) == (pytest.approx(1.0), 0.0, 0.0)

    def test_images_are_rgb_in_subset_order(self, tmp_path: Path, mocker: MockerFixture) -> None:
        """The callable receives RGB PIL images in the selected order, including grayscale files."""
        subset = _write_coco(tmp_path)
        Image.new("L", _IMAGE_SIZES[2]).save(subset.images_dir / "000000000002.jpg")
        subset = CocoValSubset(subset.images_dir, subset.annotations_path, (2, 1))
        run = mocker.Mock(side_effect=_gt_detections)
        evaluate_coco_ap(run, subset, "detect", progress=False)
        assert [(call.args[0].mode, call.args[0].size) for call in run.call_args_list] == [
            ("RGB", _IMAGE_SIZES[2]),
            ("RGB", _IMAGE_SIZES[1]),
        ]

    def test_image_path_outside_subset_is_refused(self, tmp_path: Path, mocker: MockerFixture) -> None:
        """Annotation paths cannot escape the image directory."""
        subset = _write_coco(tmp_path)
        _set_image_field(subset.annotations_path, 1, "file_name", "../evil.jpg")
        run = mocker.Mock(side_effect=_gt_detections)
        with pytest.raises(ValueError, match="Refusing COCO image file name"):
            evaluate_coco_ap(run, subset, "detect", progress=False)
        run.assert_not_called()


class TestEvaluateCocoMap:
    """``evaluate_coco_map`` scores one runtime's batch-1 outputs against COCO ground truth."""

    @pytest.mark.parametrize(
        "run",
        [
            pytest.param(_gt_detections, id="decoded-detections"),
            pytest.param(_gt_raw_outputs, id="raw-outputs"),
            pytest.param(_gt_raw_outputs_without_batch, id="raw-outputs-without-batch-axis"),
        ],
    )
    def test_perfect_predictions_score_one(self, tmp_path: Path, run: Callable[..., object]) -> None:
        """Predictions equal to the ground truth reach mAP 1.0 in every form a runtime can return them.

        Decoded detections are the PyTorch ``predict()`` path. Raw ``dets``/``labels`` decode with sparse COCO IDs, so
        category 90 is kept: the default ``background_class_id=None`` matters, since the decoder's own default (``-1``)
        would drop slot 90 and score the image whose only object is category 90 as zero. Raw arrays with no batch axis
        (``(queries, 4)`` / ``(queries, classes)``) score the same.
        """
        result = evaluate_coco_map(run, _write_coco(tmp_path), progress=False)
        assert (result.map50_95, result.map50, result.n_images) == (pytest.approx(1.0), pytest.approx(1.0), 3)

    def test_background_class_id_is_forwarded_to_decoder(self, tmp_path: Path) -> None:
        """``background_class_id=-1`` reaches the decoder, which then drops slot 90 and misses that image's object."""
        result = evaluate_coco_map(_gt_raw_outputs, _write_coco(tmp_path), background_class_id=-1, progress=False)
        assert result.map50 < 1.0

    def test_detections_without_confidence_are_refused(self, tmp_path: Path) -> None:
        """Decoded detections need ``confidence`` and ``class_id`` to be scored; missing ones are a clear error."""

        def run(image: Image.Image) -> sv.Detections:
            return sv.Detections(xyxy=np.array([[0.0, 0.0, 10.0, 10.0]], dtype=np.float32))

        with pytest.raises(ValueError) as exc_info:
            evaluate_coco_map(run, _write_coco(tmp_path), progress=False)

        assert "confidence" in str(exc_info.value)

    def test_image_name_outside_images_dir_is_refused_before_runtime_runs(self, tmp_path: Path) -> None:
        """A tampered annotation file, or a hand-built subset, cannot make the scorer open a file outside ``val2017/``.

        ``fetch_coco_val2017`` validates names when it downloads, but ``evaluate_coco_map`` reads them again from the
        annotation file, so it needs its own guard.
        """
        subset = _write_coco(tmp_path)
        _set_image_field(subset.annotations_path, 1, "file_name", "../evil.jpg")
        run = Mock(side_effect=_gt_detections)
        with pytest.raises(ValueError) as exc_info:
            evaluate_coco_map(run, subset, progress=False)

        assert "Refusing COCO image file name" in str(exc_info.value)
        run.assert_not_called()

    def test_summary_is_not_logged(self, tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
        """COCOeval's 12-line summary stays out of the notebook output; callers get the numbers from the result.

        ``faster_coco_eval`` writes the summary through ``logger.info``, which Jupyter shows, so it is that log the test
        reads.
        """
        with caplog.at_level("INFO"):
            evaluate_coco_map(_gt_detections, _write_coco(tmp_path), progress=False)
        assert "Average Precision" not in caplog.text

    def test_no_detections_score_zero(self, tmp_path: Path) -> None:
        """A runtime that returns nothing scores 0.0 instead of crashing on an empty result set."""
        result = evaluate_coco_map(lambda image: sv.Detections.empty(), _write_coco(tmp_path), progress=False)
        assert (result.map50_95, result.map50) == (0.0, 0.0)

    def test_no_detections_log_warning(self, tmp_path: Path, logger: Mock) -> None:
        """An all-empty run reports 0.0 but says why: that is the symptom of collapsed reduced-precision logits."""
        evaluate_coco_map(lambda image: sv.Detections.empty(), _write_coco(tmp_path), progress=False)

        logger.warning.assert_called_once()
        assert "no detections" in logger.warning.call_args.args[0]

    def test_empty_subset_does_not_blame_runtime(self, tmp_path: Path, logger: Mock) -> None:
        """With no images to score nothing ran, so the collapsed-logits warning would be misleading."""
        subset = _write_coco(tmp_path)
        empty = CocoValSubset(subset.images_dir, subset.annotations_path, ())

        result = evaluate_coco_map(_gt_detections, empty, progress=False)

        assert (result.map50_95, result.n_images) == (0.0, 0)
        logger.warning.assert_not_called()


class TestCocoImagesAreUpright:
    """The scoring helpers hand the runtime each photo upright, as ``predict(path)`` and the training readers read
    it."""

    @pytest.mark.parametrize(
        "evaluate",
        [
            pytest.param(lambda run, subset: evaluate_coco_ap(run, subset, "detect", progress=False), id="ap"),
            pytest.param(lambda run, subset: evaluate_coco_map(run, subset, progress=False), id="map"),
        ],
    )
    def test_runtime_receives_tagged_photo_upright(
        self, tmp_path: Path, mocker: MockerFixture, evaluate: Callable[[Mock, CocoValSubset], object]
    ) -> None:
        """A photo stored 80 x 64 with EXIF orientation 6 reaches the runtime as ``ImageOps.exif_transpose`` shows it.

        The annotation file records it 64 x 80, the upright size its boxes are drawn on.
        """
        subset = _write_coco(tmp_path)
        photo = subset.images_dir / "000000000002.jpg"
        write_oriented_photo(photo, 6, width=80, height=64)
        run = mocker.Mock(return_value=sv.Detections.empty())

        evaluate(run, subset)

        np.testing.assert_array_equal(np.asarray(run.call_args_list[1].args[0]), upright_reference(photo))


#: A COCO file whose image and category names are not ASCII, as a dataset in any non-English language has.
#: ``Á`` holds a byte that ``cp1252`` has no character for, so that encoding fails on it as well.
_NON_ASCII_COCO = {
    "images": [{"id": 1, "file_name": "fahrzeugtür.jpg"}, {"id": 2, "file_name": "café.jpg"}],
    "categories": [{"id": 1, "name": "fahrzeugtür"}, {"id": 2, "name": "Área"}],
}

#: The same, with image names the child process can look up on disk whatever its filesystem encoding is.
_NON_ASCII_CATEGORY_COCO = {
    "images": [{"id": 1, "file_name": "000000000001.jpg"}, {"id": 2, "file_name": "000000000002.jpg"}],
    "categories": [{"id": 1, "name": "fahrzeugtür"}, {"id": 2, "name": "Área"}],
}

#: Reader under test -> the COCO file it reads, the statement that calls it, and what it should return.
#: The statement runs in the directory that holds ``annotations/instances_val2017.json``.
_ANNOTATION_READERS = {
    "select_coco_val_ids": (
        _NON_ASCII_COCO,
        "from rfdetr.export._benchmark import select_coco_val_ids\n"
        "result = select_coco_val_ids('annotations/instances_val2017.json', None)\n",
        [1, 2],
    ),
    "get_image_list": (
        _NON_ASCII_COCO,
        "from rfdetr.export.benchmark import get_image_list\n"
        "result = [image['file_name'] for image in get_image_list('annotations/instances_val2017.json')]\n",
        ["fahrzeugtür.jpg", "café.jpg"],
    ),
    "fetch_coco_val2017": (
        _NON_ASCII_CATEGORY_COCO,
        "from rfdetr.export._benchmark import fetch_coco_val2017\n"
        "result = list(fetch_coco_val2017(Path('.'), n_images=None).image_ids)\n",
        [1, 2],
    ),
}


#: Scorer under test -> the expression that calls it. It runs in the directory that holds ``annotations/`` and
#: ``val2017/``, with ``subset`` and a ``predict`` that returns one box for any image already defined.
_ANNOTATION_SCORERS = {
    "evaluate_coco_ap": 'evaluate_coco_ap(predict, subset, "detect", progress=False)',
    "evaluate_coco_predictions": (
        'evaluate_coco_predictions({image_id: predict(None) for image_id in subset.image_ids}, subset, "detect")'
    ),
    "evaluate_coco_map": "evaluate_coco_map(predict, subset, progress=False)",
}


def run_under_non_utf8_locale(source: str, directory: Path) -> subprocess.CompletedProcess[str]:
    """Run *source* as a script in an interpreter whose default encoding is not UTF-8.

    On Linux and macOS a C locale gives ASCII, which rejects the UTF-8 outright; ``cp1252`` on a stock Windows
    install decodes the same bytes to the wrong characters instead. It has to be a subprocess, because the
    default encoding is fixed when the interpreter starts, and a script file rather than ``-c``, because the
    command line itself is decoded with that same encoding.

    The script runs with *directory* as its working directory and is started by its bare name, so neither the
    command line nor *source* has to spell out a path that the child may not be able to encode.

    Args:
        source: Python source to run. Keep it ASCII, for the reason above, and refer to files by a name
            relative to *directory*.
        directory: Where to write the script, and the working directory it runs in.

    Returns:
        The finished process, with its output decoded as UTF-8.

    Examples:
        >>> import tempfile
        >>> source = "import sys; print(sys.flags.utf8_mode)"
        >>> run_under_non_utf8_locale(source, Path(tempfile.mkdtemp())).stdout.strip()
        '0'
    """
    (directory / "probe.py").write_text(source, encoding="utf-8")
    return subprocess.run(
        [sys.executable, "probe.py"],
        cwd=directory,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
        env={**os.environ, "LC_ALL": "C", "LANG": "C", "PYTHONUTF8": "0", "PYTHONCOERCECLOCALE": "0"},
    )


class TestAnnotationsAreReadAsUtf8:
    """COCO annotations are UTF-8 by the JSON spec, whatever default encoding the host happens to have.

    Read without an explicit encoding they are decoded with the host's locale encoding instead, so a dataset whose
    category or file names are not ASCII loads on one machine and fails on another.
    """

    @pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig"])
    @pytest.mark.parametrize("reader", list(_ANNOTATION_READERS))
    def test_reads_non_ascii_names_whatever_default_encoding(self, tmp_path: Path, reader: str, encoding: str) -> None:
        """Each reader of an annotation file decodes it as UTF-8 rather than as the host's locale encoding."""
        coco, call, expected = _ANNOTATION_READERS[reader]
        annotations = tmp_path / "annotations" / "instances_val2017.json"
        annotations.parent.mkdir()
        annotations.write_text(json.dumps(coco, ensure_ascii=False), encoding=encoding)
        # Already on disk, so that ``fetch_coco_val2017`` has nothing to download.
        (tmp_path / "val2017").mkdir()
        for image in _NON_ASCII_CATEGORY_COCO["images"]:
            (tmp_path / "val2017" / image["file_name"]).touch()
        source = "\n".join(
            [
                "import json",
                "from pathlib import Path",
                "",
                call.rstrip("\n"),
                'Path("result.json").write_text(json.dumps(result), encoding="utf-8")',
                "",
            ]
        )

        result = run_under_non_utf8_locale(source, tmp_path)

        assert result.returncode == 0, result.stderr
        assert json.loads((tmp_path / "result.json").read_text(encoding="utf-8")) == expected

    @pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig"])
    @pytest.mark.parametrize("scorer", list(_ANNOTATION_SCORERS))
    def test_scores_non_ascii_categories_whatever_default_encoding(
        self, tmp_path: Path, scorer: str, encoding: str
    ) -> None:
        """Each scorer loads ground truth whose category names are not ASCII on a host that is not UTF-8."""
        subset = _write_coco(tmp_path)
        coco = json.loads(subset.annotations_path.read_text(encoding="utf-8"))
        for category, name in zip(coco["categories"], ["fahrzeugtür", "Área", "café"]):
            category["name"] = name
        subset.annotations_path.write_text(json.dumps(coco, ensure_ascii=False), encoding=encoding)
        source = "\n".join(
            [
                "import json",
                "from pathlib import Path",
                "",
                "import numpy as np",
                "import supervision as sv",
                "",
                "from rfdetr.export._benchmark import (",
                "    CocoValSubset, evaluate_coco_ap, evaluate_coco_map, evaluate_coco_predictions",
                ")",
                "",
                "",
                "def predict(image):",
                "    return sv.Detections(",
                "        xyxy=np.array([[0.0, 0.0, 30.0, 30.0]], dtype=np.float32),",
                "        confidence=np.array([0.9], dtype=np.float32),",
                "        class_id=np.array([1]),",
                "    )",
                "",
                "",
                'subset = CocoValSubset(Path("val2017"), Path("annotations/instances_val2017.json"), (1, 2, 3))',
                f"result = {_ANNOTATION_SCORERS[scorer]}.n_images",
                'Path("result.json").write_text(json.dumps(result), encoding="utf-8")',
                "",
            ]
        )

        result = run_under_non_utf8_locale(source, tmp_path)

        assert result.returncode == 0, result.stderr
        assert json.loads((tmp_path / "result.json").read_text(encoding="utf-8")) == len(subset.image_ids)

    def test_benchmark_cli_reads_annotations_with_byte_order_mark(self, tmp_path: Path) -> None:
        """``main`` loads marked ground truth, and so gets as far as refusing the model file's suffix."""
        from rfdetr.export.benchmark import main

        subset = _write_coco(tmp_path)
        text = subset.annotations_path.read_text(encoding="utf-8")
        subset.annotations_path.write_text(text, encoding="utf-8-sig")

        with pytest.raises(NotImplementedError, match="Only model file names"):
            main("model.bin", coco_path=str(tmp_path))


def _write_engine_companion(engine: Path, num_select: int) -> None:
    """Write the metadata companion of *engine* with a selection cap of *num_select*.

    Examples:
        >>> import tempfile
        >>> engine = Path(tempfile.mkdtemp()) / "model.trt"
        >>> _ = engine.write_bytes(b"engine")
        >>> _write_engine_companion(engine, 10)
        >>> (engine.parent / "model.trt.rfdetr.json").exists()
        True
    """
    outputs = {"pred_boxes": "dets", "pred_logits": "labels"}
    write_metadata(
        engine, _make_metadata(format="tensorrt", input_shape=(1, 3, 8, 8), outputs=outputs, num_select=num_select)
    )


class TestEngineSelectionLimit:
    """``main`` scores a TensorRT engine with the selection cap its companion held when the engine was loaded."""

    @pytest.fixture
    def engine(self, tmp_path: Path, mocker: MockerFixture) -> Path:
        """An engine file beside COCO images, whose loaded session returns 300 queries without TensorRT."""
        _write_coco(tmp_path)
        engine = tmp_path / "model.trt"
        engine.write_bytes(b"engine")
        session = SimpleNamespace(
            engine_path=str(engine),
            input_names=["input"],
            output_names=["dets", "labels"],
            bindings={
                "input": SimpleNamespace(shape=(1, 3, 8, 8)),
                "dets": SimpleNamespace(shape=(1, 300, 4)),
            },
        )
        outputs = {"dets": torch.zeros(1, 300, 4), "labels": torch.zeros(1, 300, 2)}
        mocker.patch.object(benchmark, "_load_tensorrt_session", return_value=session)
        mocker.patch.object(benchmark, "_run_tensorrt_session", return_value=outputs)
        return engine

    @pytest.mark.parametrize(
        ("loaded_cap", "expected_count"),
        [
            pytest.param(10, 10, id="companion-at-load"),
            pytest.param(None, 300, id="no-companion-at-load"),
        ],
    )
    @patch("rfdetr.evaluation.coco_eval.CocoEvaluator")
    def test_companion_replaced_after_load_is_ignored(
        self, evaluator: MagicMock, engine: Path, mocker: MockerFixture, loaded_cap: int | None, expected_count: int
    ) -> None:
        """A companion written once the engine is loaded does not change how many detections are scored."""
        if loaded_cap is not None:
            _write_engine_companion(engine, loaded_cap)
        evaluator.return_value.coco_eval = {"bbox": SimpleNamespace(stats=np.zeros(12))}
        infer_engine = benchmark.infer_engine

        def replace_companion_and_infer(*args: Any, **kwargs: Any) -> None:
            _write_engine_companion(engine, 1)
            infer_engine(*args, **{**kwargs, "device": "cpu"})

        mocker.patch.object(benchmark, "infer_engine", side_effect=replace_companion_and_infer)

        benchmark.main(str(engine), coco_path=str(engine.parent))

        updates = [next(iter(update.args[0].values())) for update in evaluator.return_value.update.call_args_list]
        assert [len(result["scores"]) for result in updates] == [expected_count] * len(_GT_BOXES)

    @patch.object(benchmark, "infer_engine")
    def test_companion_replaced_during_load_is_refused(self, infer_engine: MagicMock, engine: Path) -> None:
        """Evaluation stops when the companion read before the load differs from the one found after it."""
        _write_engine_companion(engine, 10)

        def replace_companion(*_: Any, **__: Any) -> Any:
            _write_engine_companion(engine, 1)
            return DEFAULT

        benchmark._load_tensorrt_session.side_effect = replace_companion

        with pytest.raises(ValueError, match="changed while the engine was loading"):
            benchmark.main(str(engine), coco_path=str(engine.parent))

        infer_engine.assert_not_called()
