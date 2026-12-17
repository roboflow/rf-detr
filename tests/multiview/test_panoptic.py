# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Tests for the Panoptic readers and the people-to-3D association."""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator
from pathlib import Path
from types import GeneratorType
from typing import Any, BinaryIO

import numpy as np
import pytest
import supervision as sv
from numpy.typing import NDArray
from pytest_mock import MockerFixture
from scipy.spatial.transform import Rotation

from rfdetr._multiview import panoptic
from rfdetr._multiview.common import Camera
from tests._markers import _requires_opencv

_Scene = tuple[list[dict[str, NDArray[Any]]], dict[str, NDArray[Any]]]
_Rig = tuple[list[Camera], list[dict[str, NDArray[Any]]], list[dict[str, NDArray[Any]]]]


def _body(body_id: int, root_confidence: float, offset: float) -> dict[str, int | list[float]]:
    """One Panoptic body with 19 joints at ``(offset + joint, 0, 0)`` cm and a confidence per joint.

    Examples:
        >>> _body(3, 0.9, 10.0)["joints19"][4:8]
        [11.0, 0.0, 0.0, 0.9]
    """
    joints = []
    for joint in range(19):
        joints += [offset + joint, 0.0, 0.0, root_confidence if joint == panoptic.ROOT else 0.9]
    return {"id": body_id, "joints19": joints}


def _fail_save(output: BinaryIO, **arrays: NDArray[Any]) -> None:
    """Simulate a save that fails after writing part of an archive.

    Examples:
        >>> from io import BytesIO
        >>> output = BytesIO()
        >>> _fail_save(output)
        Traceback (most recent call last):
        ...
        OSError: interrupted
        >>> output.getvalue()
        b'partial'
    """
    output.write(b"partial")
    raise OSError("interrupted")


def _square_box_at(box: NDArray[np.floating], side: int) -> NDArray[np.floating]:
    """A square box of ``side`` pixels on the rounded centre of ``box``, so its area is exactly ``side**2``.

    Examples:
        >>> _square_box_at(np.array([0.0, 0.0, 10.0, 22.6]), 4)
        array([ 3.,  9.,  7., 13.])
    """
    centre = np.round((box[:2] + box[2:]) / 2)
    return np.concatenate([centre - side / 2, centre + side / 2]).astype(box.dtype)


#: Rank-one per-unit-area covariances with a square box size and dtype for which the rescaled determinant was seen to
#: round above zero, so a determinant sign check kept them.
_RANK_ONE_CASES = [
    pytest.param([[1.0, 3.0], [3.0, 9.0]], 144, np.float64, id="box_144_float64"),
    pytest.param([[225.0, 360.0], [360.0, 576.0]], 100, np.float32, id="box_100_float32"),
]


class TestLoadCameras:
    """Reading the Panoptic camera calibration file."""

    def test_converts_centimetres_to_millimetres_and_keeps_order(self, tmp_path: Path) -> None:
        """Cameras come back in the requested order with their translation converted from centimetres to millimetres."""
        calibrations = [
            {
                "panel": 0,
                "node": node,
                "K": np.eye(3).tolist(),
                "distCoef": [0.0] * 5,
                "R": np.eye(3).tolist(),
                "t": [[float(node)], [2.0], [3.0]],
            }
            for node in (3, 12)
        ]
        path = tmp_path / "calibration.json"
        path.write_text(json.dumps({"cameras": calibrations}))
        loaded = panoptic.load_cameras(path, ((0, 12), (0, 3)))
        np.testing.assert_array_equal(
            [loaded_camera.translation for loaded_camera in loaded], [[120.0, 20.0, 30.0], [30.0, 20.0, 30.0]]
        )


class TestLoadFrames:
    """Reading the annotated 3D bodies of a sequence."""

    @pytest.fixture
    def pose_dir(self, tmp_path: Path) -> Path:
        """Three annotated files; the second has only a low-confidence body, the third a good one and a bad one.

        Examples:
            A pytest fixture, injected by name, so the example is skipped.

            >>> pose_dir  # doctest: +SKIP
        """
        folder = tmp_path / "poses"
        folder.mkdir()
        bodies = {1: [_body(7, 0.9, 0.0)], 2: [_body(7, 0.05, 0.0)], 3: [_body(7, 0.9, 100.0), _body(8, 0.01, 0.0)]}
        for number, content in bodies.items():
            (folder / f"body3DScene_{number:08d}.json").write_text(json.dumps({"bodies": content}))
        return folder

    def test_keeps_confident_bodies_and_maps_joints_to_coco17(self, pose_dir: Path) -> None:
        """Only confident bodies are kept, and their joints are reordered to the COCO-17 layout in millimetres."""
        frames = panoptic.load_frames(pose_dir, interval=1)
        assert [int(frame["frame"]) for frame in frames] == [1, 3]
        assert frames[1]["ids"].tolist() == [7]
        # COCO-17 joint 0 is the nose, Panoptic COCO-19 index 1; x is in mm (cm * 10)
        assert frames[0]["joints"][0, 0, 0] == pytest.approx(10.0)
        assert frames[1]["joints"].shape == (1, 17, 3)

    def test_keeps_sampled_frames_without_bodies_for_rig_windows(self, pose_dir: Path) -> None:
        """A low-confidence frame keeps its position on the rig's full annotation timeline."""
        frames = panoptic.load_frames(pose_dir, interval=1, include_empty=True)
        assert [int(frame["frame"]) for frame in frames] == [1, 2, 3]
        assert frames[1]["joints"].shape == (0, 17, 3)

    def test_interval_skips_files_in_sorted_order(self, pose_dir: Path) -> None:
        """A frame interval of 2 keeps every second file in sorted order."""
        assert [int(frame["frame"]) for frame in panoptic.load_frames(pose_dir, interval=2)] == [1, 3]


@_requires_opencv
class TestGtBoxes:
    """Boxes drawn around the projected ground-truth joints."""

    def test_box_covers_the_projected_joints_with_a_margin(self, camera: Camera) -> None:
        """The box encloses every projected joint of the person."""
        joints = np.random.default_rng(0).uniform([-300, -600, -100], [300, 600, 100], size=(1, 17, 3))
        boxes, in_view = panoptic.gt_boxes(joints, np.ones((1, 17), bool), camera)
        pixels = camera.project(joints)[0]
        assert in_view[0]
        assert np.all(boxes[0, :2] <= pixels.min(0)) and np.all(boxes[0, 2:] >= pixels.max(0))

    def test_a_person_with_too_few_joints_in_the_image_is_not_in_view(self, camera: Camera) -> None:
        """A person with too few valid joints is reported as not in view."""
        joints = np.zeros((1, 17, 3))
        valid = np.zeros((1, 17), bool)
        valid[0, :3] = True
        assert not panoptic.gt_boxes(joints, valid, camera)[1][0]

    @pytest.fixture
    def pinhole(self) -> Camera:
        """A distortion-free camera at the origin looking along world ``+z``, with its principal point mid-image.

        Examples:
            A pytest fixture, injected by name, so the example is skipped.

            >>> pinhole  # doctest: +SKIP
        """
        intrinsics = np.array([[1400.0, 0.0, 960.0], [0.0, 1400.0, 540.0], [0.0, 0.0, 1.0]])
        return Camera(intrinsics, np.zeros(5), np.eye(3), np.zeros(3))

    @pytest.mark.parametrize("depth", [0.0, -2.0])
    def test_joints_on_or_behind_camera_are_not_in_view(self, pinhole: Camera, depth: float) -> None:
        """Four joints on or behind the camera plane whose projections land mid-image do not put a person in view."""
        joints = np.array([[[-0.2, -0.2, depth], [0.2, -0.2, depth], [-0.2, 0.2, depth], [0.2, 0.2, depth]]])
        assert not panoptic.gt_boxes(joints, np.ones((1, 4), bool), pinhole)[1][0]

    def test_box_ignores_joints_behind_camera(self, pinhole: Camera) -> None:
        """A person straddling the camera plane stays in view, and only the joints in front of it shape the box."""
        front = np.array([[-0.2, -0.2, 2.0], [0.2, -0.2, 2.0], [-0.2, 0.2, 2.0], [0.2, 0.2, 2.0]])
        # Behind the camera, these four joints still project inside the image, far from the joints in front.
        behind = np.array([[1.0, 0.6, -2.0], [1.0, -0.6, -2.0], [-1.0, 0.6, -2.0], [-1.0, -0.6, -2.0]])
        boxes, in_view = panoptic.gt_boxes(np.concatenate((front, behind))[None], np.ones((1, 8), bool), pinhole)
        front_boxes, _ = panoptic.gt_boxes(front[None], np.ones((1, 4), bool), pinhole)
        assert in_view[0]
        np.testing.assert_allclose(boxes, front_boxes)


class TestMatchBoxes:
    """Pairing detected boxes with ground-truth boxes."""

    def test_overlap_below_the_floor_is_not_a_match(self) -> None:
        """Two boxes that overlap less than the minimum overlap are not paired."""
        assert panoptic.match_boxes(np.array([[0.0, 0, 10, 10]]), np.array([[9.0, 9, 19, 19]]), 0.4) == []

    def test_each_box_is_used_once(self) -> None:
        """Two detections of one person give a single pair, because each reference box is used once."""
        reference = np.array([[0.0, 0, 10, 10]])
        detected = np.array([[0.0, 0, 10, 10], [1.0, 1, 11, 11]])
        assert panoptic.match_boxes(detected, reference, 0.4) == [(0, 0)]

    def test_empty_inputs_give_no_pairs(self) -> None:
        """With no detected boxes there are no pairs."""
        assert panoptic.match_boxes(np.zeros((0, 4)), np.array([[0.0, 0, 1, 1]])) == []


@_requires_opencv
class TestVideo:
    """Reading frames from a video and running a model over them."""

    @pytest.fixture(
        params=[pytest.param(("clip.avi", "MJPG"), id="avi-mjpg"), pytest.param(("clip.mp4", "mp4v"), id="mp4-mpeg4")]
    )
    def video(self, tmp_path: Path, request: pytest.FixtureRequest) -> Path:
        """A 6-frame video whose frame ``i`` is a flat image of intensity ``40 * i``, in an AVI or an MP4 file.

        Panoptic ships MP4 files. The OpenCV wheels cannot be relied on to write H.264, so the MP4 case covers the
        container with MPEG-4 Part 2, not the codec of the real videos.

        Examples:
            A pytest fixture, injected by name, so the example is skipped.

            >>> video  # doctest: +SKIP
        """
        import cv2

        name, fourcc = request.param
        path = tmp_path / name
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*fourcc), 10, (32, 24))
        assert writer.isOpened(), f"OpenCV cannot write {fourcc} on this platform"
        for index in range(6):
            writer.write(np.full((24, 32, 3), 40 * index, np.uint8))
        writer.release()
        return path

    def test_reads_only_the_wanted_frames_in_order(self, video: Path) -> None:
        """Only the requested frames are returned, in increasing order, with the right image content."""
        got = list(panoptic.read_frames(video, [4, 1, 4]))
        assert [index for index, _ in got] == [1, 4]
        assert abs(float(got[0][1].mean()) - 40) < 8 and abs(float(got[1][1].mean()) - 160) < 8

    def test_a_frame_past_the_end_raises(self, video: Path) -> None:
        """Asking for a frame after the end of the video raises an error that names the last frame."""
        with pytest.raises(ValueError, match="ends at frame 6, before frame 99"):
            list(panoptic.read_frames(video, [99]))

    @pytest.mark.parametrize("wanted", [pytest.param([0], id="first-frame"), pytest.param([], id="empty-selection")])
    def test_a_missing_video_raises(self, tmp_path: Path, wanted: list[int]) -> None:
        """A missing file reports its video path even when no frames were requested."""
        video = tmp_path / "missing.avi"
        with pytest.raises(ValueError, match="cannot open .*missing.avi"):
            list(panoptic.read_frames(video, wanted))

    @pytest.mark.parametrize(
        ("wanted", "finish"),
        [pytest.param([4], list, id="exhausted"), pytest.param([4, 5], GeneratorType.close, id="closed-by-caller")],
    )
    def test_reader_closes_without_decoding_past_the_last_frame(
        self,
        mocker: MockerFixture,
        wanted: list[int],
        finish: Callable[[Iterator[tuple[int, NDArray[np.uint8]]]], object],
    ) -> None:
        """The capture closes without extra reads on completion or when the caller closes the iterator."""
        import cv2

        capture = mocker.Mock(spec=cv2.VideoCapture)
        capture.isOpened.return_value = True
        capture.get.return_value = 0
        capture.grab.return_value = True
        capture.read.return_value = capture.retrieve.return_value = (
            True,
            np.array([[[1, 2, 3], [4, 5, 6]]], dtype=np.uint8),
        )
        open_video = mocker.patch.object(cv2, "VideoCapture", autospec=True, return_value=capture)
        frames = panoptic.read_frames("clip.avi", wanted)
        index, rgb = next(frames)
        finish(frames)
        open_video.assert_called_once_with("clip.avi")
        assert capture.grab.call_count == 5
        capture.retrieve.assert_called_once_with()
        capture.read.assert_not_called()
        capture.get.assert_not_called()
        capture.release.assert_called_once_with()
        assert index == 4 and rgb.dtype == np.uint8 and rgb.flags.c_contiguous
        np.testing.assert_array_equal(rgb, [[[3, 2, 1], [6, 5, 4]]])

    def test_frame_that_fails_to_decode_raises_and_closes_reader(self, mocker: MockerFixture) -> None:
        """A grabbed frame that OpenCV cannot retrieve raises an error naming it, and the capture is released once."""
        import cv2

        capture = mocker.Mock(spec=cv2.VideoCapture)
        capture.isOpened.return_value = True
        capture.grab.return_value = True
        capture.retrieve.return_value = (False, None)
        mocker.patch.object(cv2, "VideoCapture", autospec=True, return_value=capture)
        with pytest.raises(ValueError, match="cannot decode frame 4 of clip.avi"):
            list(panoptic.read_frames("clip.avi", [4]))
        capture.release.assert_called_once_with()

    def test_predict_people_stacks_detections_of_every_wanted_frame(self, video: Path, mocker: MockerFixture) -> None:
        """Detections from every wanted frame are stacked into one set of arrays, and the model gets the threshold."""
        keypoints = sv.KeyPoints(
            xy=np.zeros((2, 17, 2), np.float32),
            keypoint_confidence=np.full((2, 17), 0.9, np.float32),
            detection_confidence=np.array([0.8, 0.2], np.float32),
            data={
                "covariance": np.ones((2, 17, 2, 2), np.float32),
                "xyxy": np.tile([0, 0, 10, 10], (2, 1)).astype(np.float32),
            },
        )
        model = mocker.Mock(predict=mocker.Mock(return_value=[keypoints]))
        out = panoptic.predict_people(model, video, [1, 4], batch=1, threshold=0.05)
        assert out["frame"].tolist() == [1, 1, 4, 4]
        assert out["xy"].shape == (4, 17, 2) and out["covariance"].shape == (4, 17, 2, 2)
        assert model.predict.call_args.kwargs == {"threshold": 0.05}


class TestPredictPeopleErrors:
    """Reporting inputs that produce no detections."""

    def test_empty_frame_selection_reports_no_detections(self, mocker: MockerFixture) -> None:
        """An empty selection produces a contextual error."""
        mocker.patch.object(panoptic, "read_frames", autospec=True, return_value=(frame for frame in ()))
        with pytest.raises(ValueError, match="no detections"):
            panoptic.predict_people(mocker.Mock(), "unused.mp4", [])

    def test_frames_without_detections_report_the_video(self, mocker: MockerFixture) -> None:
        """A processed frame with no detections reports its source."""
        mocker.patch.object(
            panoptic,
            "read_frames",
            autospec=True,
            return_value=(frame for frame in [(0, np.zeros((2, 2, 3), np.uint8))]),
        )
        model = mocker.Mock(predict=mocker.Mock(return_value=[sv.KeyPoints(xy=np.zeros((0, 17, 2), np.float32))]))
        with pytest.raises(ValueError, match="no detections.*unused.mp4"):
            panoptic.predict_people(model, "unused.mp4", [0])

    def test_closes_frame_reader_after_model_failure(self, mocker: MockerFixture) -> None:
        """The frame reader closes even while the prediction error retains the loop's traceback."""
        reader = mocker.MagicMock(spec=GeneratorType)
        reader.__iter__.return_value = iter([(0, np.zeros((2, 2, 3), np.uint8))])
        mocker.patch.object(panoptic, "read_frames", autospec=True, return_value=reader)
        model = mocker.Mock(predict=mocker.Mock(side_effect=RuntimeError("prediction failed")))
        with pytest.raises(RuntimeError, match="prediction failed") as raised:
            panoptic.predict_people(model, "unused.mp4", [0], batch=1)
        assert raised.traceback
        reader.close.assert_called_once_with()


@_requires_opencv
class TestBuildProblems:
    """Turning detections and ground truth into pose problems."""

    @pytest.fixture
    def scene(self, camera: Camera) -> _Scene:
        """Four annotated frames of two people 600 mm apart and a perfect detector with covariance of 1 per unit area.

        Examples:
            A pytest fixture, injected by name, so the example is skipped.

            >>> scene  # doctest: +SKIP
        """
        rng = np.random.default_rng(0)
        base = rng.uniform([-200, -500, -100], [200, 500, 100], size=(17, 3))
        frames = [
            {
                "frame": np.int64(12 * frame_index),
                "joints": np.stack([base + [-600, 0, 0], base + [600, 0, 0]]),
                "valid": np.ones((2, 17), bool),
                "ids": np.array([1, 2]),
            }
            for frame_index in range(4)
        ]
        det = {key: [] for key in ("frame", "xy", "confidence", "covariance", "box", "score")}
        for frame in frames:
            boxes, _ = panoptic.gt_boxes(frame["joints"], frame["valid"], camera)
            for body in (1, 0):  # reversed, so a pairing by index would be wrong
                det["frame"].append(frame["frame"])
                det["xy"].append(camera.project(frame["joints"][body]))
                det["confidence"].append(np.full(17, 0.5 + 0.4 * body))
                det["covariance"].append(np.tile(np.eye(2), (17, 1, 1)))
                det["box"].append(boxes[body])
                det["score"].append(0.9)
        return frames, {key: np.array(value) for key, value in det.items()}

    def test_pairs_each_detection_with_its_own_body(self, camera: Camera, scene: _Scene) -> None:
        """Each detection is paired with the body it sits on, even when the detections come in reverse order."""
        frames, det = scene
        problems = panoptic.build_problems(frames, camera, det, window=1)
        assert len(problems) == 4 and [len(problem.points) for problem in problems] == [34] * 4
        projected = camera.project(problems[0].points)
        np.testing.assert_allclose(projected, problems[0].pixels, atol=1e-6)
        np.testing.assert_array_equal(problems[0].joint, np.tile(np.arange(17), 2))

    @pytest.mark.parametrize("field", ["xy", "confidence", "covariance"])
    def test_excludes_nonfinite_predictions(self, camera: Camera, scene: _Scene, field: str) -> None:
        """Nonfinite predicted pixels, confidence or covariance cannot poison a weighting row."""
        frames, det = scene
        det[field][0, 0] = np.nan
        problems = panoptic.build_problems(frames, camera, det, window=1)
        assert [len(problem.points) for problem in problems] == [33, 34, 34, 34]
        field_name = "pixels" if field == "xy" else field
        assert all(np.isfinite(getattr(problem, field_name)).all() for problem in problems)

    @pytest.mark.parametrize(
        "covariance",
        [
            pytest.param([[4.0, 2.0], [2.0, 1.0]], id="singular"),
            pytest.param([[1.0, 2.0], [2.0, 1.0]], id="indefinite"),
        ],
    )
    def test_excludes_covariance_not_positive_definite(
        self, camera: Camera, scene: _Scene, covariance: list[list[float]]
    ) -> None:
        """A finite covariance that is singular or indefinite is dropped, so no row or check has to invert it."""
        frames, det = scene
        det["covariance"][0, 0] = covariance
        problems = panoptic.build_problems(frames, camera, det, window=1)
        assert [len(problem.points) for problem in problems] == [33, 34, 34, 34]
        assert all(np.linalg.det(problem.covariance).min() > 0 for problem in problems)

    @pytest.mark.parametrize(("covariance", "side", "dtype"), _RANK_ONE_CASES)
    def test_excludes_rescaled_rank_one_covariance(
        self, camera: Camera, scene: _Scene, covariance: list[list[float]], side: int, dtype: type[np.floating]
    ) -> None:
        """A rescaled rank-one covariance is dropped, even where rounding leaves its determinant above zero."""
        frames, det = scene
        det = {key: value.astype(dtype) if key in ("covariance", "box") else value for key, value in det.items()}
        det["box"][0] = _square_box_at(det["box"][0], side)
        det["covariance"][0, 0] = covariance
        problems = panoptic.build_problems(frames, camera, det, window=1, min_iou=0.3)
        assert [len(problem.points) for problem in problems] == [33, 34, 34, 34]

    @pytest.mark.parametrize(("covariance", "side", "dtype"), _RANK_ONE_CASES)
    def test_kept_covariance_inverts_per_unit_area(
        self, camera: Camera, scene: _Scene, covariance: list[list[float]], side: int, dtype: type[np.floating]
    ) -> None:
        """Every kept covariance, divided back by its box area fraction as the calibration cell does, has an inverse."""
        frames, det = scene
        det = {key: value.astype(dtype) if key in ("covariance", "box") else value for key, value in det.items()}
        det["box"][0] = _square_box_at(det["box"][0], side)
        det["covariance"][0, 0] = covariance
        problems = panoptic.build_problems(frames, camera, det, window=1, min_iou=0.3)
        scaled, area = (
            np.concatenate([getattr(problem, name) for problem in problems]) for name in ("covariance", "area")
        )
        unit = scaled / (area / np.prod(panoptic.IMAGE_SIZE))[:, None, None]
        assert np.isfinite(np.linalg.inv(unit)).all()

    def test_excludes_every_float32_rounded_rank_one_covariance(self, camera: Camera, scene: _Scene) -> None:
        """Rank-one covariances rounded to float32 are all dropped, whatever sign rounding gives their determinants."""
        frames, det = scene
        rng = np.random.default_rng(1)
        angle = rng.uniform(0.0, np.pi, 17)
        direction = np.stack([np.cos(angle), np.sin(angle)], axis=-1)
        scale = 10 ** rng.uniform(-2.0, 4.0, 17)
        det["covariance"][0] = (scale[:, None, None] * direction[:, :, None] * direction[:, None, :]).astype(np.float32)
        problems = panoptic.build_problems(frames, camera, det, window=1)
        assert [len(problem.points) for problem in problems] == [17, 34, 34, 34]

    def test_keeps_elongated_covariance(self, camera: Camera, scene: _Scene) -> None:
        """A float32 covariance with 100,000 times more variance along one axis than across it is kept."""
        frames, det = scene
        along, across = np.array([np.cos(0.7), np.sin(0.7)]), np.array([-np.sin(0.7), np.cos(0.7)])
        det["covariance"][0, 0] = (np.outer(along, along) + 1e-5 * np.outer(across, across)).astype(np.float32)
        problems = panoptic.build_problems(frames, camera, det, window=1)
        assert [len(problem.points) for problem in problems] == [34] * 4

    def test_window_pools_consecutive_frames(self, camera: Camera, scene: _Scene) -> None:
        """A window of 2 pools the people of two consecutive frames into one problem."""
        frames, det = scene
        problems = panoptic.build_problems(frames, camera, det, window=2)
        assert len(problems) == 2 and [len(problem.points) for problem in problems] == [68, 68]
        assert [problem.frame for problem in problems] == [0, 24]

    def test_window_identity_does_not_depend_on_first_detection(self, camera: Camera, scene: _Scene) -> None:
        """Cameras with a missed first frame retain the same window identity."""
        frames, det = scene
        keep = det["frame"] != frames[0]["frame"]
        reduced = {key: value[keep] for key, value in det.items()}
        problems = panoptic.build_problems(frames, camera, reduced, window=2)
        assert [problem.frame for problem in problems] == [0, 24]

    def test_covariance_is_rescaled_by_the_box_area(self, camera: Camera, scene: _Scene) -> None:
        """The stored covariance is the model's per-unit-area covariance times the box area fraction."""
        frames, det = scene
        problems = panoptic.build_problems(frames, camera, det, window=1)
        expected = problems[0].area / np.prod(panoptic.IMAGE_SIZE)
        np.testing.assert_allclose(problems[0].covariance[:, 0, 0], expected)

    def test_too_few_keypoints_everywhere_raises(self, camera: Camera, scene: _Scene) -> None:
        """Asking for more keypoints per problem than exist anywhere raises an error."""
        frames, det = scene
        with pytest.raises(ValueError, match="no problems"):
            panoptic.build_problems(frames, camera, det, window=1, min_points=100)


@_requires_opencv
class TestBuildObservations:
    """Stacking the joints that several views see of the same person."""

    @pytest.fixture
    def rig(self, camera: Camera) -> _Rig:
        """Two cameras, two annotated frames of two people and a perfect detector in each view; the second view misses
        the first person of the second frame.

        Examples:
            A pytest fixture, injected by name, so the example is skipped.

            >>> rig  # doctest: +SKIP
        """
        second = Camera(
            intrinsics=camera.intrinsics,
            distortion=camera.distortion,
            rotation=Rotation.from_rotvec([0.0, 0.15, 0.0]).as_matrix() @ camera.rotation,
            translation=camera.translation,
        )
        base = np.random.default_rng(0).uniform([-200, -500, -100], [200, 500, 100], size=(17, 3))
        frames = [
            {
                "frame": np.int64(12 * frame_index),
                "joints": np.stack([base + [-600, 0, 0], base + [600, 0, 0]]),
                "valid": np.ones((2, 17), bool),
                "ids": np.array([1, 2]),
            }
            for frame_index in range(2)
        ]
        views = []
        for view, view_camera in enumerate((camera, second)):
            detected = {key: [] for key in ("frame", "xy", "confidence", "covariance", "box", "score")}
            for frame in frames:
                boxes, _ = panoptic.gt_boxes(frame["joints"], frame["valid"], view_camera)
                for body in (0, 1):
                    if view == 1 and frame["frame"] > 0 and body == 0:
                        continue
                    detected["frame"].append(frame["frame"])
                    detected["xy"].append(view_camera.project(frame["joints"][body]))
                    detected["confidence"].append(np.full(17, 0.8))
                    detected["covariance"].append(np.tile(np.eye(2), (17, 1, 1)))
                    detected["box"].append(boxes[body])
                    detected["score"].append(0.9)
            views.append({key: np.array(value) for key, value in detected.items()})
        return [camera, second], frames, views

    def test_keeps_joints_seen_by_two_views_with_their_ground_truth(self, rig: _Rig) -> None:
        """Joints seen by both views are kept, each with its 3D ground truth and the detections of both views."""
        cameras, frames, views = rig
        observations = panoptic.build_observations(frames, cameras, views)
        assert len(observations) == 17 * 2 + 17 and observations.mask.all()
        np.testing.assert_allclose(cameras[1].project(observations.points), observations.xy[:, 1], atol=1e-6)

    def test_a_joint_seen_by_one_view_is_dropped(self, rig: _Rig) -> None:
        """A joint that only one view detected gives no correspondence."""
        cameras, frames, views = rig
        observations = panoptic.build_observations(frames, cameras, views)
        assert (observations.mask.sum(1) >= 2).all() and observations.frame.tolist().count(12) == 17

    def test_covariance_is_rescaled_by_the_box_area(self, rig: _Rig) -> None:
        """The stored covariance is the model's per-unit-area covariance times the box area fraction."""
        cameras, frames, views = rig
        observations = panoptic.build_observations(frames, cameras, views)
        np.testing.assert_allclose(
            observations.covariance[:, 0, 0, 0], observations.area[:, 0] / np.prod(panoptic.IMAGE_SIZE)
        )

    def test_a_keypoint_with_nonfinite_covariance_counts_as_not_seen(self, rig: _Rig) -> None:
        """A keypoint with a covariance that is not a number is dropped, so it cannot poison any weighting row."""
        cameras, frames, views = rig
        views[1]["covariance"][0, 0] = np.nan
        observations = panoptic.build_observations(frames, cameras, views)
        assert len(observations) == 17 * 2 + 17 - 1
        assert np.isfinite(observations.covariance[observations.mask]).all()

    def test_singular_covariance_counts_as_not_seen(self, rig: _Rig) -> None:
        """A keypoint whose finite covariance is singular is dropped like a nonfinite one."""
        cameras, frames, views = rig
        views[1]["covariance"][0, 0] = [[4.0, 2.0], [2.0, 1.0]]
        observations = panoptic.build_observations(frames, cameras, views)
        assert len(observations) == 17 * 2 + 17 - 1

    @pytest.mark.parametrize("field", ["xy", "confidence"])
    def test_nonfinite_prediction_does_not_count_as_seen(self, rig: _Rig, field: str) -> None:
        """Every weighting drops a matched keypoint whose pixel or confidence is nonfinite."""
        cameras, frames, views = rig
        views[1][field][0, 0] = np.nan
        assert len(panoptic.build_observations(frames, cameras, views)) == 50

    def test_requires_an_annotation_frame(self, rig: _Rig) -> None:
        """An empty timeline has a contextual error."""
        cameras, _, views = rig
        with pytest.raises(ValueError, match="annotated frame"):
            panoptic.build_observations([], cameras, views)

    def test_requires_one_detection_entry_per_camera(self, rig: _Rig) -> None:
        """A mismatched list cannot be mistaken for a camera that missed every prediction."""
        cameras, frames, views = rig
        with pytest.raises(ValueError, match="one detection entry per camera"):
            panoptic.build_observations(frames, cameras, views[:1])
