# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Tests for the weighted perspective-n-point solver."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
from pytest_mock import MockerFixture
from scipy.spatial.transform import Rotation

from rfdetr._multiview import pnp
from rfdetr._multiview.common import WEIGHTINGS, Camera
from rfdetr._multiview.pnp import (
    MIN_POINTS,
    Problem,
    _precision,
    fit_nu,
    pose_errors,
    pose_ladder,
    ransac,
    robust,
    solve,
)
from tests._markers import _requires_opencv

_Scene = tuple[np.ndarray, np.ndarray]
_Pose = tuple[np.ndarray, np.ndarray]


@pytest.fixture
def start(camera: Camera) -> _Pose:
    """Make a starting pose with a small extra rotation and a 40 mm shift from the true pose.

    Examples:
        A pytest fixture, injected by name, so the example is skipped.

        >>> start  # doctest: +SKIP
    """
    return Rotation.from_rotvec([0.02, -0.02, 0.01]).as_matrix() @ camera.rotation, camera.translation + 40.0


class TestPoseErrors:
    """Measuring the error of an estimated camera pose."""

    def test_zero_for_the_true_pose(self, camera: Camera) -> None:
        """The true pose has no rotation error and no centre error."""
        angle, centre = pose_errors(camera.rotation[None], camera.translation[None], camera)
        assert angle[0] == pytest.approx(0.0, abs=1e-4) and centre[0] == pytest.approx(0.0, abs=1e-6)

    def test_centre_error_is_the_distance_between_centres(self, camera: Camera) -> None:
        """Moving the camera by 30 units gives a centre error of 30."""
        moved = camera.translation + np.array([0.0, 0.0, 30.0])
        assert pose_errors(camera.rotation[None], moved[None], camera)[1][0] == pytest.approx(30.0)


@_requires_opencv
class TestSolve:
    """The weighted least-squares pose solver."""

    def test_rejects_lower_cost_pose_behind_camera(self) -> None:
        """An optical-axis joint cannot cross behind the camera to improve the other reprojections."""
        points = np.array(
            [[1, 0, 4], [-1, 0, 4], [0, 1, 4], [0, -1, 4], [1, 1, 6], [-1, 1, 6], [1, -1, 6], [-1, -1, 6], [0, 0, 0.1]]
        )
        shifted = points + [0.0, 0.0, -1.0]
        rotation, translation = solve(
            points, shifted[:, :2] / shifted[:, 2:], np.broadcast_to(np.eye(2), (9, 2, 2)), np.eye(3), np.zeros(3)
        )
        np.testing.assert_allclose(rotation, np.eye(3))
        np.testing.assert_allclose(translation, np.zeros(3))

    def test_recovers_the_pose_from_exact_keypoints(self, camera: Camera, scene: _Scene, start: _Pose) -> None:
        """From exact keypoints and a nearby start the solver recovers the true camera centre."""
        points, pixels = scene
        normalized = camera.undistort(pixels)
        precision = np.broadcast_to(np.eye(2), (len(points), 2, 2))
        rotation, translation = solve(points, normalized, precision, *start)
        assert pose_errors(rotation[None], translation[None], camera)[1][0] < 1e-3

    def test_zero_precision_observations_are_ignored(self, camera: Camera, scene: _Scene, start: _Pose) -> None:
        """Keypoints with zero precision are ignored, even when they are far wrong."""
        points, pixels = scene
        normalized = camera.undistort(pixels)
        precision = np.broadcast_to(np.eye(2), (len(points), 2, 2)).copy()
        normalized[:5] += 0.3
        precision[:5] = 0.0
        rotation, translation = solve(points, normalized, precision, *start)
        assert pose_errors(rotation[None], translation[None], camera)[1][0] < 1e-3

    def test_off_diagonal_precision_whitens_the_residual(self, camera: Camera, scene: _Scene, start: _Pose) -> None:
        """Opposing precision-weighted errors at the same joint cancel and leave the true pose optimal."""
        points, pixels = scene
        normalized = camera.undistort(pixels)
        points = np.concatenate([points, points[:1]])
        normalized = np.concatenate([normalized, normalized[:1]])
        precision = np.broadcast_to(np.eye(2), (len(points), 2, 2)).copy()
        precision[0] = [[3.0, 1.0], [1.0, 2.0]]
        displacement = np.array([0.02, 0.01])
        normalized[0] += displacement
        normalized[-1] -= precision[0] @ displacement

        rotation, translation = solve(points, normalized, precision, *start)

        assert pose_errors(rotation[None], translation[None], camera)[1][0] < 1e-3

    def test_keeps_the_start_when_no_observations_have_weight(
        self, camera: Camera, scene: _Scene, start: _Pose
    ) -> None:
        """Without any weighted observations the solver returns the original starting pose."""
        points, pixels = scene
        precision = np.zeros((len(points), 2, 2))
        rotation, translation = solve(points, camera.undistort(pixels), precision, *start)
        np.testing.assert_array_equal(rotation, start[0])
        np.testing.assert_array_equal(translation, start[1])

    def test_keeps_the_start_when_it_projects_exactly(self, scene: _Scene, start: _Pose) -> None:
        """A starting pose that already fits exactly is preserved bit for bit."""
        points, _ = scene
        start_rotation, start_translation = start
        camera_points = points @ start_rotation.T + start_translation
        normalized = camera_points[:, :2] / camera_points[:, 2:3]
        precision = np.broadcast_to(np.eye(2), (len(points), 2, 2))
        rotation, translation = solve(points, normalized, precision, *start)
        np.testing.assert_array_equal(rotation, start_rotation)
        np.testing.assert_array_equal(translation, start_translation)


@_requires_opencv
class TestRobust:
    """The Student-t reweighting on top of the solver."""

    def test_beats_the_plain_fit_when_keypoints_are_wrong(self, camera: Camera, scene: _Scene, start: _Pose) -> None:
        """With several wrong keypoints the robust fit ends closer to the true camera than the plain fit."""
        points, pixels = scene
        normalized = camera.undistort(pixels)
        normalized[:8] += np.random.default_rng(1).normal(scale=0.15, size=(8, 2))
        precision = np.broadcast_to(np.eye(2) * 1e4, (len(points), 2, 2))
        plain_rotation, plain_translation = solve(points, normalized, precision, *start)
        robust_rotation, robust_translation = robust(
            points, normalized, precision, plain_rotation, plain_translation, nu=1.0
        )
        plain_error = pose_errors(plain_rotation[None], plain_translation[None], camera)[1][0]
        robust_error = pose_errors(robust_rotation[None], robust_translation[None], camera)[1][0]
        assert robust_error < plain_error

    def test_infinite_nu_is_the_plain_fit(self, camera: Camera, scene: _Scene, start: _Pose) -> None:
        """With infinite degrees of freedom the robust fit changes nothing, so it returns the starting pose."""
        points, pixels = scene
        normalized = camera.undistort(pixels)
        precision = np.broadcast_to(np.eye(2), (len(points), 2, 2))
        rotation, translation = robust(points, normalized, precision, *start, nu=np.inf)
        assert rotation is start[0]
        assert translation is start[1]


class TestPrecision:
    """Compute each weighting over the real observations of all problems."""

    def test_permuted_precision_exchanges_only_real_observations_of_the_same_joint(self, camera: Camera) -> None:
        """Matching joints in different-sized problems exchange covariances while an unmatched joint stays fixed."""
        first = Problem(
            points=np.zeros((1, 3)),
            pixels=np.zeros((1, 2)),
            covariance=4 * np.eye(2)[None],
            confidence=np.ones(1),
            area=np.full(1, 100.0),
            joint=np.array([0]),
            frame=0,
        )
        second = Problem(
            points=np.zeros((2, 3)),
            pixels=np.zeros((2, 2)),
            covariance=np.array([8.0, 16.0])[:, None, None] * np.eye(2),
            confidence=np.ones(2),
            area=np.full(2, 100.0),
            joint=np.array([0, 1]),
            frame=12,
        )
        normalized = [np.zeros_like(first.pixels), np.zeros_like(second.pixels)]
        actual_first, actual_second = _precision([first, second], camera, normalized, "permuted", seed=3)
        plain_first, plain_second = _precision([first, second], camera, normalized, "covariance", seed=3)

        np.testing.assert_allclose(actual_first, plain_second[:1])
        np.testing.assert_allclose(actual_second, np.concatenate([plain_first, plain_second[1:]]))


@_requires_opencv
class TestRansac:
    """The OpenCV RANSAC baseline."""

    def test_recovers_the_pose_from_exact_keypoints(self, camera: Camera, scene: _Scene) -> None:
        """From exact keypoints RANSAC finds the camera centre within one unit."""
        points, pixels = scene
        rotation, translation = ransac(points, pixels, camera)
        assert pose_errors(rotation[None], translation[None], camera)[1][0] < 1.0


@_requires_opencv
class TestLadder:
    """Running every weighting row on the same problems."""

    @pytest.fixture
    def problems(self, scene: _Scene) -> list[Problem]:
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
        return [
            Problem(
                points=points,
                pixels=noisy,
                covariance=covariance,
                confidence=np.ones(len(points)),
                area=np.ones(len(points)),
                joint=np.arange(len(points)) % 17,
                frame=0,
            )
        ]

    def test_reports_every_row_for_every_problem(self, camera: Camera, problems: list[Problem]) -> None:
        """The result has an error for every row of the ladder, including the robust row, for every problem."""
        out = pose_ladder(problems, camera, nus={"covariance": 4.0})
        expected = {"ransac", "ransac+confident", *WEIGHTINGS, "covariance+robust"}
        assert set(out["centre"]) == expected == set(out["rotation"])
        assert all(len(values) == 1 for values in out["centre"].values())

    def test_every_row_reports_one_error_per_problem(self, camera: Camera, problems: list[Problem]) -> None:
        """Two problems give two rotation errors and two centre errors in every row, not only the first one's."""
        out = pose_ladder(problems * 2, camera, nus={"covariance": 4.0})
        assert {len(values) for values in [*out["rotation"].values(), *out["centre"].values()]} == {2}

    def test_confident_row_solves_from_confident_keypoints_only(
        self, camera: Camera, problems: list[Problem], mocker: MockerFixture
    ) -> None:
        """With six keypoints below the confidence cut, the confident row is a RANSAC fit of the other keypoints."""
        problem = problems[0]
        confidence = np.ones(len(problem.points))
        confidence[:6] = 0.0
        solver = mocker.spy(pnp, "ransac")

        out = pose_ladder([replace(problem, confidence=confidence)], camera)

        assert solver.call_count == 2
        np.testing.assert_array_equal(solver.call_args.args[0], problem.points[6:])
        np.testing.assert_array_equal(solver.call_args.args[1], problem.pixels[6:])
        rotation, translation = solver.spy_return
        np.testing.assert_array_equal(
            out["centre"]["ransac+confident"], pose_errors(rotation[None], translation[None], camera)[1]
        )

    def test_covariance_row_beats_unweighted_when_it_flags_the_bad_keypoints(
        self, camera: Camera, problems: list[Problem]
    ) -> None:
        """When the model gives large covariances to the wrong keypoints, the covariance row is closer to the truth than
        the unweighted row."""
        out = pose_ladder(problems, camera)
        assert out["centre"]["covariance"][0] < out["centre"]["unweighted"][0]

    def test_confident_row_falls_back_when_too_few_keypoints_are_confident(
        self, camera: Camera, problems: list[Problem]
    ) -> None:
        """If fewer than the minimum keypoints meet the confidence cut, both RANSAC rows use all keypoints."""
        problem = problems[0]
        confidence = (np.arange(len(problem.points)) < MIN_POINTS - 1).astype(float)
        out = pose_ladder([replace(problem, confidence=confidence)], camera)
        np.testing.assert_array_equal(out["centre"]["ransac+confident"], out["centre"]["ransac"])
        np.testing.assert_array_equal(out["rotation"]["ransac+confident"], out["rotation"]["ransac"])

    def test_fit_nu_returns_a_candidate(self, camera: Camera, problems: list[Problem]) -> None:
        """Fitting the degrees of freedom returns one of the offered candidates."""
        assert fit_nu(problems, camera, "covariance", nus=(1.0, 8.0)) in (1.0, 8.0)


def test_min_points_covers_epnp() -> None:
    """The minimum keypoints per problem is at least the four that the EPnP method needs."""
    assert MIN_POINTS >= 4
