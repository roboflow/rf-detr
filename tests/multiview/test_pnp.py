# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Tests for the weighted perspective-n-point solver."""

# Camera geometry names its rotation R; keep it recognisable.
# ruff: noqa: N806

from __future__ import annotations

import numpy as np
import pytest

from rfdetr._multiview.common import WEIGHTINGS, Camera
from rfdetr._multiview.pnp import (
    MIN_POINTS,
    Problems,
    _precision,
    fit_nu,
    pad_problems,
    pose_errors,
    pose_ladder,
    ransac,
    robust,
    rotation,
    solve,
)
from tests._markers import _requires_opencv


@pytest.fixture
def start(camera: Camera) -> tuple[np.ndarray, np.ndarray]:
    """A pose near the true one: a small extra rotation and a 40 mm shift, batched to one problem.

    Examples:
        A pytest fixture, injected by name, so the example is skipped.

        >>> start  # doctest: +SKIP
    """
    return rotation(np.array([[0.02, -0.02, 0.01]])) @ camera.R, (camera.t + 40.0)[None]


class TestRotation:
    def test_is_orthonormal_with_unit_determinant(self) -> None:
        R = rotation(np.random.default_rng(0).normal(size=(4, 3)))
        np.testing.assert_allclose(R @ np.swapaxes(R, -1, -2), np.broadcast_to(np.eye(3), R.shape), atol=1e-12)
        np.testing.assert_allclose(np.linalg.det(R), 1.0)


class TestPoseErrors:
    def test_zero_for_the_true_pose(self, camera: Camera) -> None:
        rot, centre = pose_errors(camera.R[None], camera.t[None], camera)
        assert rot[0] == pytest.approx(0.0, abs=1e-4) and centre[0] == pytest.approx(0.0, abs=1e-6)

    def test_centre_error_is_the_distance_between_centres(self, camera: Camera) -> None:
        moved = camera.t + np.array([0.0, 0.0, 30.0])
        assert pose_errors(camera.R[None], moved[None], camera)[1][0] == pytest.approx(30.0)


class TestSolve:
    def test_recovers_the_pose_from_exact_keypoints(self, camera: Camera, scene, start) -> None:
        points, pixels = scene
        xn = camera.undistort(pixels)[None]
        R0, t0 = start
        R, t = solve(points[None], xn, np.broadcast_to(np.eye(2), (1, len(points), 2, 2)).copy(), R0, t0)
        assert pose_errors(R, t, camera)[1][0] < 1e-3

    def test_zero_precision_slots_are_ignored(self, camera: Camera, scene, start) -> None:
        points, pixels = scene
        xn = camera.undistort(pixels)[None].copy()
        precision = np.broadcast_to(np.eye(2), (1, len(points), 2, 2)).copy()
        xn[0, :5] += 0.3
        precision[0, :5] = 0.0
        R, t = solve(points[None], xn, precision, *start)
        assert pose_errors(R, t, camera)[1][0] < 1e-3


class TestRobust:
    def test_beats_the_plain_fit_when_keypoints_are_wrong(self, camera: Camera, scene, start) -> None:
        points, pixels = scene
        xn = camera.undistort(pixels)[None].copy()
        xn[0, :8] += np.random.default_rng(1).normal(scale=0.15, size=(8, 2))
        precision = np.broadcast_to(np.eye(2) * 1e4, (1, len(points), 2, 2)).copy()
        plain = solve(points[None], xn, precision, *start)
        soft = robust(points[None], xn, precision, *plain, nu=1.0)
        assert pose_errors(*soft, camera)[1][0] < pose_errors(*plain, camera)[1][0]

    def test_infinite_nu_is_the_plain_fit(self, camera: Camera, scene, start) -> None:
        points, pixels = scene
        xn = camera.undistort(pixels)[None]
        precision = np.broadcast_to(np.eye(2), (1, len(points), 2, 2)).copy()
        np.testing.assert_array_equal(robust(points[None], xn, precision, *start, nu=np.inf)[1], start[1])


class TestPadProblems:
    def test_permuted_precision_excludes_padding(self, camera: Camera) -> None:
        """Padding cannot donate a covariance to a real observation."""
        row = {
            "points": np.zeros((1, 3)),
            "pixels": np.zeros((1, 2)),
            "covariance": np.eye(2)[None] * 4,
            "confidence": np.ones(1),
            "area": np.array([100.0]),
            "joint": np.array([0]),
        }
        longer = {key: np.repeat(value, 2, axis=0) for key, value in row.items()}
        problems = pad_problems([row, longer], [0, 12])
        xn = np.zeros_like(problems.pixels)
        actual = _precision(problems, camera, xn, "permuted", seed=3)
        expected = _precision(problems, camera, xn, "covariance", seed=3)
        np.testing.assert_allclose(actual[problems.used], expected[problems.used])

    def test_pads_to_the_longest_and_marks_used_slots(self) -> None:
        rows = [
            {
                "points": np.zeros((m, 3)),
                "pixels": np.zeros((m, 2)),
                "covariance": np.ones((m, 2, 2)),
                "confidence": np.ones(m),
                "area": np.ones(m),
                "joint": np.arange(m),
            }
            for m in (3, 5)
        ]
        problems = pad_problems(rows, [0, 12])
        assert problems.points.shape == (2, 5, 3)
        assert problems.used.sum(1).tolist() == [3, 5]
        np.testing.assert_array_equal(problems.covariance[0, 4], np.eye(2))
        assert len(problems) == 2


@_requires_opencv
class TestRansac:
    def test_recovers_the_pose_from_exact_keypoints(self, camera: Camera, scene) -> None:
        points, pixels = scene
        R, t = ransac([points], [pixels], camera)
        assert pose_errors(R, t, camera)[1][0] < 1.0


@_requires_opencv
class TestLadder:
    @pytest.fixture
    def problems(self, scene) -> Problems:
        """One problem whose first six keypoints are far off and carry a 900x larger covariance.

        Examples:
            A pytest fixture, injected by name, so the example is skipped.

            >>> problems  # doctest: +SKIP
        """
        points, pixels = scene
        rng = np.random.default_rng(2)
        noisy = pixels + rng.normal(scale=2.0, size=pixels.shape)
        noisy[:6] += rng.normal(scale=60.0, size=(6, 2))
        covariance = np.broadcast_to(np.eye(2) * 4.0, (len(points), 2, 2)).copy()
        covariance[:6] *= 900.0
        row = {
            "points": points,
            "pixels": noisy,
            "covariance": covariance,
            "confidence": np.ones(len(points)),
            "area": np.ones(len(points)),
            "joint": np.arange(len(points)) % 17,
        }
        return pad_problems([row], [0])

    def test_reports_every_row_for_every_problem(self, camera: Camera, problems: Problems) -> None:
        out = pose_ladder(problems, camera, nus={"covariance": 4.0})
        expected = {"ransac", "ransac+confident", *WEIGHTINGS, "covariance+robust"}
        assert set(out["centre"]) == expected == set(out["rotation"])
        assert all(len(v) == 1 for v in out["centre"].values())

    def test_covariance_row_beats_unweighted_when_it_flags_the_bad_keypoints(
        self, camera: Camera, problems: Problems
    ) -> None:
        out = pose_ladder(problems, camera)
        assert out["centre"]["covariance"][0] < out["centre"]["unweighted"][0]

    def test_fit_nu_returns_a_candidate(self, camera: Camera, problems: Problems) -> None:
        start = ransac([problems.points[0]], [problems.pixels[0]], camera)
        assert fit_nu(problems, camera, start, "covariance", nus=(1.0, 8.0)) in (1.0, 8.0)


def test_min_points_covers_epnp() -> None:
    assert MIN_POINTS >= 4
