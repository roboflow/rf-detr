# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Tests for the Panoptic readers and the people-to-3D association."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import supervision as sv

from rfdetr._multiview import panoptic
from rfdetr._multiview.common import Camera
from tests._markers import _requires_opencv


def _body(body_id: int, root_confidence: float, offset: float) -> dict:
    """One Panoptic body with 19 joints at ``(offset + joint, 0, 0)`` cm and a confidence per joint.

    Examples:
        >>> _body(3, 0.9, 10.0)["joints19"][4:8]
        [11.0, 0.0, 0.0, 0.9]
    """
    joints = []
    for j in range(19):
        joints += [offset + j, 0.0, 0.0, root_confidence if j == panoptic.ROOT else 0.9]
    return {"id": body_id, "joints19": joints}


class TestLoadCameras:
    def test_converts_centimetres_to_millimetres_and_keeps_order(self, tmp_path: Path) -> None:
        cams = [
            {
                "panel": 0,
                "node": node,
                "K": np.eye(3).tolist(),
                "distCoef": [0.0] * 5,
                "R": np.eye(3).tolist(),
                "t": [[1.0], [2.0], [3.0]],
            }
            for node in (3, 12)
        ]
        path = tmp_path / "calibration.json"
        path.write_text(json.dumps({"cameras": cams}))
        loaded = panoptic.load_cameras(path, ((0, 12), (0, 3)))
        assert len(loaded) == 2
        np.testing.assert_array_equal(loaded[0].t, [10.0, 20.0, 30.0])


class TestLoadFrames:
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
        frames = panoptic.load_frames(pose_dir, interval=1)
        assert [int(f["frame"]) for f in frames] == [1, 3]
        assert frames[1]["ids"].tolist() == [7]
        # COCO-17 joint 0 is the nose, Panoptic COCO-19 index 1; x is in mm (cm * 10)
        assert frames[0]["joints"][0, 0, 0] == pytest.approx(10.0)
        assert frames[1]["joints"].shape == (1, 17, 3)

    def test_interval_skips_files_in_sorted_order(self, pose_dir: Path) -> None:
        assert [int(f["frame"]) for f in panoptic.load_frames(pose_dir, interval=2)] == [1, 3]


class TestGtBoxes:
    def test_box_covers_the_projected_joints_with_a_margin(self, camera: Camera) -> None:
        joints = np.random.default_rng(0).uniform([-300, -600, -100], [300, 600, 100], size=(1, 17, 3))
        boxes, in_view = panoptic.gt_boxes(joints, np.ones((1, 17), bool), camera)
        pixels = camera.project(joints)[0]
        assert in_view[0]
        assert np.all(boxes[0, :2] <= pixels.min(0)) and np.all(boxes[0, 2:] >= pixels.max(0))

    def test_a_person_with_too_few_joints_in_the_image_is_not_in_view(self, camera: Camera) -> None:
        joints = np.zeros((1, 17, 3))
        valid = np.zeros((1, 17), bool)
        valid[0, :3] = True
        assert not panoptic.gt_boxes(joints, valid, camera)[1][0]


class TestMatchBoxes:
    def test_overlap_below_the_floor_is_not_a_match(self) -> None:
        assert panoptic.match_boxes(np.array([[0.0, 0, 10, 10]]), np.array([[9.0, 9, 19, 19]]), 0.4) == []

    def test_each_box_is_used_once(self) -> None:
        reference = np.array([[0.0, 0, 10, 10]])
        detected = np.array([[0.0, 0, 10, 10], [1.0, 1, 11, 11]])
        assert panoptic.match_boxes(detected, reference, 0.4) == [(0, 0)]

    def test_empty_inputs_give_no_pairs(self) -> None:
        assert panoptic.match_boxes(np.zeros((0, 4)), np.array([[0.0, 0, 1, 1]])) == []


@_requires_opencv
class TestVideo:
    @pytest.fixture
    def video(self, tmp_path: Path) -> Path:
        """A 6-frame MJPG video whose frame ``i`` is a flat image of intensity ``40 * i``.

        Examples:
            A pytest fixture, injected by name, so the example is skipped.

            >>> video  # doctest: +SKIP
        """
        import cv2

        path = tmp_path / "clip.avi"
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (32, 24))
        for i in range(6):
            writer.write(np.full((24, 32, 3), 40 * i, np.uint8))
        writer.release()
        return path

    def test_reads_only_the_wanted_frames_in_order(self, video: Path) -> None:
        got = list(panoptic.read_frames(video, [4, 1]))
        assert [i for i, _ in got] == [1, 4]
        assert abs(float(got[0][1].mean()) - 40) < 8 and abs(float(got[1][1].mean()) - 160) < 8

    def test_a_frame_past_the_end_raises(self, video: Path) -> None:
        with pytest.raises(ValueError, match="ends at frame"):
            list(panoptic.read_frames(video, [99]))

    def test_predict_people_stacks_detections_of_every_wanted_frame(self, video: Path, mocker) -> None:
        def predict(images: list, threshold: float) -> list[sv.KeyPoints]:
            return [
                sv.KeyPoints(
                    xy=np.zeros((2, 17, 2), np.float32),
                    keypoint_confidence=np.full((2, 17), 0.9, np.float32),
                    detection_confidence=np.array([0.8, 0.2], np.float32),
                    data={
                        "covariance": np.ones((2, 17, 2, 2), np.float32),
                        "xyxy": np.tile([0, 0, 10, 10], (2, 1)).astype(np.float32),
                    },
                )
                for _ in images
            ]

        model = mocker.Mock(predict=mocker.Mock(side_effect=predict))
        out = panoptic.predict_people(model, video, [1, 4], batch=1, threshold=0.05)
        assert out["frame"].tolist() == [1, 1, 4, 4]
        assert out["xy"].shape == (4, 17, 2) and out["covariance"].shape == (4, 17, 2, 2)
        assert model.predict.call_args.kwargs == {"threshold": 0.05}


def test_empty_frame_selection_reports_no_detections(mocker) -> None:
    """An empty selection produces a contextual error."""
    mocker.patch.object(panoptic, "read_frames", return_value=iter(()))
    with pytest.raises(ValueError, match="no detections"):
        panoptic.predict_people(mocker.Mock(), "unused.mp4", [])


def test_frames_without_detections_report_the_video(mocker) -> None:
    """A processed frame with no detections reports its source."""
    mocker.patch.object(panoptic, "read_frames", return_value=iter([(0, np.zeros((2, 2, 3), np.uint8))]))
    model = mocker.Mock(predict=mocker.Mock(return_value=[sv.KeyPoints(xy=np.zeros((0, 17, 2), np.float32))]))
    with pytest.raises(ValueError, match="no detections.*unused.mp4"):
        panoptic.predict_people(model, "unused.mp4", [0])


class TestBuildProblems:
    @pytest.fixture
    def scene(self, camera: Camera) -> tuple[list[dict], dict]:
        """Four annotated frames of two people 600 mm apart and a perfect detector with covariance of 1 per unit area.

        Examples:
            A pytest fixture, injected by name, so the example is skipped.

            >>> scene  # doctest: +SKIP
        """
        rng = np.random.default_rng(0)
        base = rng.uniform([-200, -500, -100], [200, 500, 100], size=(17, 3))
        frames = [
            {
                "frame": np.int64(12 * f),
                "joints": np.stack([base + [-600, 0, 0], base + [600, 0, 0]]),
                "valid": np.ones((2, 17), bool),
                "ids": np.array([1, 2]),
            }
            for f in range(4)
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

    def test_pairs_each_detection_with_its_own_body(self, camera: Camera, scene) -> None:
        frames, det = scene
        problems = panoptic.build_problems(frames, camera, det, window=1)
        assert len(problems) == 4 and problems.used.sum(1).tolist() == [34] * 4
        projected = camera.project(problems.points[0][problems.used[0]])
        np.testing.assert_allclose(projected, problems.pixels[0][problems.used[0]], atol=1e-6)

    def test_excludes_nonfinite_covariance_from_every_row(self, camera: Camera, scene) -> None:
        """An invalid covariance cannot poison any weighting row."""
        frames, det = scene
        det["covariance"][0, 0] = np.nan
        problems = panoptic.build_problems(frames, camera, det, window=1)
        assert problems.used.sum(1).tolist() == [33, 34, 34, 34]
        assert np.isfinite(problems.covariance[problems.used]).all()

    def test_window_pools_consecutive_frames(self, camera: Camera, scene) -> None:
        frames, det = scene
        problems = panoptic.build_problems(frames, camera, det, window=2)
        assert len(problems) == 2 and problems.used.sum(1).tolist() == [68, 68]
        assert problems.frame.tolist() == [0, 24]

    def test_window_identity_does_not_depend_on_first_detection(self, camera: Camera, scene) -> None:
        """Cameras with a missed first frame retain the same window identity."""
        frames, det = scene
        keep = det["frame"] != frames[0]["frame"]
        reduced = {key: value[keep] for key, value in det.items()}
        problems = panoptic.build_problems(frames, camera, reduced, window=2)
        assert problems.frame.tolist() == [0, 24]

    def test_covariance_is_rescaled_by_the_box_area(self, camera: Camera, scene) -> None:
        frames, det = scene
        problems = panoptic.build_problems(frames, camera, det, window=1)
        area = problems.area[0][problems.used[0]]
        expected = area / np.prod(panoptic.IMAGE_SIZE)
        np.testing.assert_allclose(problems.covariance[0][problems.used[0]][:, 0, 0], expected)

    def test_too_few_keypoints_everywhere_raises(self, camera: Camera, scene) -> None:
        frames, det = scene
        with pytest.raises(ValueError, match="no problems"):
            panoptic.build_problems(frames, camera, det, window=1, min_points=100)
