# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Tests for the weighted perspective-n-point solver."""

# Camera geometry names its rotation R; keep it recognisable.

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
    return rotation(np.array([[0.02, -0.02, 0.01]])) @ camera.rotation, (camera.translation + 40.0)[None]


class TestRotation:
    """Turning a rotation vector into a rotation matrix."""

    def test_is_orthonormal_with_unit_determinant(self) -> None:
        """Every result is a proper rotation: its rows are orthonormal and its determinant is 1."""
        rotations = rotation(np.random.default_rng(0).normal(size=(4, 3)))
        np.testing.assert_allclose(
            rotations @ np.swapaxes(rotations, -1, -2), np.broadcast_to(np.eye(3), rotations.shape), atol=1e-12
        )
        np.testing.assert_allclose(np.linalg.det(rotations), 1.0)


class TestPoseErrors:
    """Measuring the error of an estimated camera pose."""

    def test_zero_for_the_true_pose(self, camera: Camera) -> None:
        """The true pose has no rotation error and no centre error."""
        rot, centre = pose_errors(camera.rotation[None], camera.translation[None], camera)
        assert rot[0] == pytest.approx(0.0, abs=1e-4) and centre[0] == pytest.approx(0.0, abs=1e-6)

    def test_centre_error_is_the_distance_between_centres(self, camera: Camera) -> None:
        """Moving the camera by 30 units gives a centre error of 30."""
        moved = camera.translation + np.array([0.0, 0.0, 30.0])
        assert pose_errors(camera.rotation[None], moved[None], camera)[1][0] == pytest.approx(30.0)


class TestSolve:
    """The weighted least-squares pose solver."""

    def test_recovers_the_pose_from_exact_keypoints(self, camera: Camera, scene, start) -> None:
        """From exact keypoints and a nearby start the solver recovers the true camera centre."""
        points, pixels = scene
        normalized = camera.undistort(pixels)[None]
        start_rotations, start_translations = start
        rotations, translations = solve(
            points[None],
            normalized,
            np.broadcast_to(np.eye(2), (1, len(points), 2, 2)).copy(),
            start_rotations,
            start_translations,
        )
        assert pose_errors(rotations, translations, camera)[1][0] < 1e-3

    def test_zero_precision_slots_are_ignored(self, camera: Camera, scene, start) -> None:
        """Keypoints with zero precision are ignored, even when they are far wrong."""
        points, pixels = scene
        normalized = camera.undistort(pixels)[None].copy()
        precision = np.broadcast_to(np.eye(2), (1, len(points), 2, 2)).copy()
        normalized[0, :5] += 0.3
        precision[0, :5] = 0.0
        rotations, translations = solve(points[None], normalized, precision, *start)
        assert pose_errors(rotations, translations, camera)[1][0] < 1e-3


class TestRobust:
    """The Student-t reweighting on top of the solver."""

    def test_beats_the_plain_fit_when_keypoints_are_wrong(self, camera: Camera, scene, start) -> None:
        """With several wrong keypoints the robust fit ends closer to the true camera than the plain fit."""
        points, pixels = scene
        normalized = camera.undistort(pixels)[None].copy()
        normalized[0, :8] += np.random.default_rng(1).normal(scale=0.15, size=(8, 2))
        precision = np.broadcast_to(np.eye(2) * 1e4, (1, len(points), 2, 2)).copy()
        plain = solve(points[None], normalized, precision, *start)
        soft = robust(points[None], normalized, precision, *plain, nu=1.0)
        assert pose_errors(*soft, camera)[1][0] < pose_errors(*plain, camera)[1][0]

    def test_infinite_nu_is_the_plain_fit(self, camera: Camera, scene, start) -> None:
        """With infinite degrees of freedom the robust fit changes nothing, so it returns the starting pose."""
        points, pixels = scene
        normalized = camera.undistort(pixels)[None]
        precision = np.broadcast_to(np.eye(2), (1, len(points), 2, 2)).copy()
        np.testing.assert_array_equal(robust(points[None], normalized, precision, *start, nu=np.inf)[1], start[1])


class TestPadProblems:
    """Packing problems of different sizes into one padded batch."""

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
        normalized = np.zeros_like(problems.pixels)
        actual = _precision(problems, camera, normalized, "permuted", seed=3)
        expected = _precision(problems, camera, normalized, "covariance", seed=3)
        np.testing.assert_allclose(actual[problems.used], expected[problems.used])

    def test_pads_to_the_longest_and_marks_used_slots(self) -> None:
        """Problems are padded to the longest one and the real slots are marked as used."""
        rows = [
            {
                "points": np.zeros((count, 3)),
                "pixels": np.zeros((count, 2)),
                "covariance": np.ones((count, 2, 2)),
                "confidence": np.ones(count),
                "area": np.ones(count),
                "joint": np.arange(count),
            }
            for count in (3, 5)
        ]
        problems = pad_problems(rows, [0, 12])
        assert problems.points.shape == (2, 5, 3)
        assert problems.used.sum(1).tolist() == [3, 5]
        np.testing.assert_array_equal(problems.covariance[0, 4], np.eye(2))
        assert len(problems) == 2


@_requires_opencv
class TestRansac:
    """The OpenCV RANSAC baseline."""

    def test_recovers_the_pose_from_exact_keypoints(self, camera: Camera, scene) -> None:
        """From exact keypoints RANSAC finds the camera centre within one unit."""
        points, pixels = scene
        rotations, translations = ransac([points], [pixels], camera)
        assert pose_errors(rotations, translations, camera)[1][0] < 1.0


@_requires_opencv
class TestLadder:
    """Running every weighting row on the same problems."""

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
        """The result has an error for every row of the ladder, including the robust row, for every problem."""
        out = pose_ladder(problems, camera, nus={"covariance": 4.0})
        expected = {"ransac", "ransac+confident", *WEIGHTINGS, "covariance+robust"}
        assert set(out["centre"]) == expected == set(out["rotation"])
        assert all(len(values) == 1 for values in out["centre"].values())

    def test_covariance_row_beats_unweighted_when_it_flags_the_bad_keypoints(
        self, camera: Camera, problems: Problems
    ) -> None:
        """When the model gives large covariances to the wrong keypoints, the covariance row is closer to the truth than
        the unweighted row."""
        out = pose_ladder(problems, camera)
        assert out["centre"]["covariance"][0] < out["centre"]["unweighted"][0]

    def test_fit_nu_returns_a_candidate(self, camera: Camera, problems: Problems) -> None:
        """Fitting the degrees of freedom returns one of the offered candidates."""
        start = ransac([problems.points[0]], [problems.pixels[0]], camera)
        assert fit_nu(problems, camera, start, "covariance", nus=(1.0, 8.0)) in (1.0, 8.0)


def test_min_points_covers_epnp() -> None:
    """The minimum keypoints per problem is at least the four that the EPnP method needs."""
    assert MIN_POINTS >= 4
