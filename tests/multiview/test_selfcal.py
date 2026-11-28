# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Tests for the rig self-calibration: triangulation, bundle adjustment and the ladder."""

# Camera geometry names its rotation R and similarity rotation Q; keep them recognisable.
# ruff: noqa: N806

from __future__ import annotations

import numpy as np
import pytest

from rfdetr._multiview.common import WEIGHTINGS, Camera
from rfdetr._multiview.pnp import rotation
from rfdetr._multiview.selfcal import (
    Observations,
    bundle_adjust,
    bundle_robust,
    fit_nu,
    incremental_init,
    mahalanobis,
    rig_errors,
    rig_ladder,
    rotation_error,
    similarity_align,
    triangulate,
    undistort_views,
    view_precisions,
    window_rows,
)
from tests._markers import _requires_opencv

VIEWS = 4
K = np.array([[1400.0, 0.0, 960.0], [0.0, 1400.0, 540.0], [0.0, 0.0, 1.0]])
DIST = np.array([-0.1, 0.02, 0.0, 0.0, 0.0])


def _look_at(centre: np.ndarray) -> Camera:
    """A camera at ``centre`` looking at the origin with the image's down axis along world ``-z``.

    Examples:
        >>> import numpy as np
        >>> camera = _look_at(np.array([6000.0, 0.0, 0.0]))
        >>> bool(np.allclose(camera.centre, [6000.0, 0.0, 0.0])), round(float(camera.t[2]), 6)
        (True, 6000.0)
    """
    forward = -centre / np.linalg.norm(centre)
    right = np.cross(forward, [0.0, 0.0, 1.0])
    right /= np.linalg.norm(right)
    R = np.stack([right, np.cross(forward, right), forward])
    return Camera(K=K, dist=DIST, R=R, t=-R @ centre)


def _gauge_frame(cameras: list[Camera], points: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Express a rig in the solver's gauge: camera 0 at the identity and ``|t_1| = 1``.

    Examples:
        >>> import numpy as np
        >>> cams = [_look_at(np.array([6000.0, 0.0, 0.0])), _look_at(np.array([0.0, 6000.0, 0.0]))]
        >>> R, t, X = _gauge_frame(cams, np.zeros((1, 3)))
        >>> bool(np.allclose(R[0], np.eye(3))), round(float(np.linalg.norm(t[1])), 6)
        (True, 1.0)
    """
    R = np.stack([c.R @ cameras[0].R.T for c in cameras])
    t = np.stack([c.t - r @ cameras[0].t for c, r in zip(cameras, R)])
    scale = np.linalg.norm(t[1])
    return R, t / scale, (points @ cameras[0].R.T + cameras[0].t) / scale


@pytest.fixture
def rig() -> tuple[list[Camera], np.ndarray]:
    """Four cameras on a ring of radius 6 m around the origin, and 300 joints inside their common view.

    Examples:
        A pytest fixture, injected by name, so the example is skipped.

        >>> rig  # doctest: +SKIP
    """
    angles = np.deg2rad([0.0, 80.0, 170.0, 250.0])
    cameras = [_look_at(6000.0 * np.array([np.cos(a), np.sin(a), 0.2])) for a in angles]
    points = np.random.default_rng(0).uniform([-800, -800, -900], [800, 800, 900], size=(300, 3))
    return cameras, points


def _observations(
    cameras: list[Camera], points: np.ndarray, noise: float = 0.0, frames: int = 20, seed: int = 0
) -> Observations:
    """Observations of every point in every view with ``noise`` pixels of Gaussian error, spread over ``frames``.

    Examples:
        >>> import numpy as np
        >>> obs = _observations([_look_at(np.array([6000.0, 0.0, 0.0]))] * 2, np.zeros((6, 3)), frames=3)
        >>> obs.mask.shape, len(np.unique(obs.frame))
        ((6, 2), 3)
    """
    rng = np.random.default_rng(seed)
    count = len(points)
    xy = np.stack([c.project(points) for c in cameras], 1) + noise * rng.normal(size=(count, len(cameras), 2))
    return Observations(
        xy=xy,
        covariance=np.broadcast_to(np.eye(2) * max(noise, 0.5) ** 2, (count, len(cameras), 2, 2)).copy(),
        confidence=np.full((count, len(cameras)), 0.9),
        area=np.full((count, len(cameras)), 5e4),
        mask=np.ones((count, len(cameras)), bool),
        joint=np.arange(count) % 17,
        points=points,
        frame=np.repeat(np.arange(frames), -(-count // frames))[:count] * 12,
    )


class TestRotationError:
    def test_is_the_rotation_angle_in_degrees(self) -> None:
        assert rotation_error(rotation(np.array([0.0, 0.0, np.deg2rad(7.0)])), np.eye(3)) == pytest.approx(7.0)

    def test_batches(self) -> None:
        assert rotation_error(np.broadcast_to(np.eye(3), (5, 3, 3)), np.eye(3)).shape == (5,)


class TestSimilarityAlign:
    def test_recovers_a_known_similarity(self) -> None:
        rng = np.random.default_rng(1)
        source = rng.normal(size=(20, 3))
        Q = rotation(np.array([0.4, -0.3, 0.2]))
        s, estimate, p = similarity_align(source, 3.0 * source @ Q.T + np.array([1.0, 2.0, 3.0]))
        assert s == pytest.approx(3.0)
        np.testing.assert_allclose(estimate, Q, atol=1e-9)
        np.testing.assert_allclose(p, [1.0, 2.0, 3.0], atol=1e-9)

    def test_returns_a_proper_rotation_when_a_reflection_fits_better(self) -> None:
        source = np.random.default_rng(2).normal(size=(10, 3))
        _, Q, _ = similarity_align(source, source * np.array([1.0, 1.0, -1.0]))
        assert np.linalg.det(Q) == pytest.approx(1.0)


class TestTriangulate:
    def test_recovers_points_from_exact_observations(self, rig: tuple[list[Camera], np.ndarray]) -> None:
        cameras, points = rig
        obs = _observations(cameras, points)
        xn = undistort_views(obs, cameras)
        extrinsics = np.stack([c.extrinsic for c in cameras])
        precision = np.broadcast_to(np.eye(2), xn.shape[:2] + (2, 2)).copy()
        np.testing.assert_allclose(triangulate(xn, precision, extrinsics), points, atol=1e-4)

    def test_a_point_seen_by_one_view_is_nan(self, rig: tuple[list[Camera], np.ndarray]) -> None:
        cameras, points = rig
        xn = undistort_views(_observations(cameras, points[:3]), cameras)
        precision = np.zeros(xn.shape[:2] + (2, 2))
        precision[:, 0] = np.eye(2)
        assert np.isnan(triangulate(xn, precision, np.stack([c.extrinsic for c in cameras]))).all()

    def test_mahalanobis_is_zero_at_the_truth(self, rig: tuple[list[Camera], np.ndarray]) -> None:
        cameras, points = rig
        xn = undistort_views(_observations(cameras, points[:5]), cameras)
        precision = np.broadcast_to(np.eye(2), xn.shape[:2] + (2, 2)).copy()
        distance = mahalanobis(points[:5], xn, precision, np.stack([c.extrinsic for c in cameras]))
        np.testing.assert_allclose(distance, 0.0, atol=1e-12)


class TestViewPrecisions:
    def test_unseen_views_have_zero_precision(self, rig: tuple[list[Camera], np.ndarray]) -> None:
        cameras, points = rig
        obs = _observations(cameras, points[:6])
        mask = obs.mask.copy()
        mask[:, 2] = False
        obs = Observations(**{**obs.__dict__, "mask": mask})
        precision = view_precisions(obs, undistort_views(obs, cameras), cameras, "covariance")
        assert not precision[:, 2].any() and precision[:, 0].any()

    @pytest.mark.parametrize("weighting", WEIGHTINGS)
    def test_every_weighting_gives_positive_definite_precisions(
        self, rig: tuple[list[Camera], np.ndarray], weighting: str
    ) -> None:
        cameras, points = rig
        obs = _observations(cameras, points[:30])
        precision = view_precisions(obs, undistort_views(obs, cameras), cameras, weighting)
        assert np.linalg.eigvalsh(precision).min() > 0


class TestBundleAdjust:
    @pytest.fixture
    def problem(self, rig: tuple[list[Camera], np.ndarray]) -> tuple:
        """Noisy observations, their precisions, a perturbed start and the cameras and truth they are scored against.

        Examples:
            A pytest fixture, injected by name, so the example is skipped.

            >>> problem  # doctest: +SKIP
        """
        cameras, points = rig
        obs = _observations(cameras, points, noise=0.3)
        xn = undistort_views(obs, cameras)
        precision = view_precisions(obs, xn, cameras, "unweighted")
        R, t, X = _gauge_frame(cameras, points)
        rng = np.random.default_rng(3)
        R0 = np.stack([rotation(0.02 * rng.normal(size=3)) @ r for r in R])
        R0[0] = np.eye(3)
        t0 = t + 0.02 * rng.normal(size=t.shape) * (np.arange(VIEWS) > 0)[:, None]
        t0[1] /= np.linalg.norm(t0[1])
        return cameras, points, xn, precision, (R0, t0, X + 0.02 * rng.normal(size=X.shape))

    def test_recovers_the_rig_from_a_perturbed_start(self, problem: tuple) -> None:
        cameras, points, xn, precision, start = problem
        before = rig_errors(*start, cameras, points)
        after = rig_errors(*bundle_adjust(xn, precision, *start), cameras, points)
        assert after["rotation"] < before["rotation"] and after["rotation"] < 0.2
        assert after["centre"] < before["centre"] and after["centre"] < 30.0

    def test_keeps_the_gauge(self, problem: tuple) -> None:
        _, _, xn, precision, start = problem
        R, t, _ = bundle_adjust(xn, precision, *start)
        np.testing.assert_array_equal(R[0], np.eye(3))
        assert np.linalg.norm(t[1]) == pytest.approx(1.0)

    def test_points_seen_by_one_view_come_back_nan(self, problem: tuple) -> None:
        _, _, xn, precision, start = problem
        precision = precision.copy()
        precision[0, 1:] = 0.0
        assert np.isnan(bundle_adjust(xn, precision, *start)[2][0]).all()

    def test_infinite_nu_is_the_plain_fit(self, problem: tuple) -> None:
        _, _, xn, precision, start = problem
        assert bundle_robust(xn, precision, *start, np.inf)[0] is start[0]

    def test_a_student_t_fit_resists_a_gross_outlier(self, problem: tuple) -> None:
        cameras, points, xn, precision, start = problem
        xn = xn.copy()
        xn[:20, 1] += 0.2
        plain = rig_errors(*bundle_adjust(xn, precision, *start), cameras, points)["centre"]
        resistant = rig_errors(
            *bundle_robust(xn, precision, *bundle_adjust(xn, precision, *start), 1.0), cameras, points
        )
        assert resistant["centre"] < plain


class TestRigErrors:
    def test_a_reconstruction_equal_to_the_truth_scores_zero(self, rig: tuple[list[Camera], np.ndarray]) -> None:
        cameras, points = rig
        errors = rig_errors(*_gauge_frame(cameras, points), cameras, points)
        assert errors["rotation"] == pytest.approx(0.0, abs=1e-4)
        assert errors["centre"] == pytest.approx(0.0, abs=1e-6)
        assert errors["scale"] == pytest.approx(0.0, abs=1e-6)
        assert np.abs(errors["joints"]).max() < 1e-6


class TestWindowRows:
    def test_groups_consecutive_frames_into_windows(self, rig: tuple[list[Camera], np.ndarray]) -> None:
        cameras, points = rig
        obs = _observations(cameras, points, frames=20)
        groups = window_rows(obs, 5)
        assert len(groups) == 4
        assert sum(len(g) for g in groups) == len(obs)

    def test_a_window_without_views_0_and_1_together_is_dropped(self, rig: tuple[list[Camera], np.ndarray]) -> None:
        cameras, points = rig
        obs = _observations(cameras, points, frames=20)
        mask = obs.mask.copy()
        mask[:, 0] = False
        assert window_rows(Observations(**{**obs.__dict__, "mask": mask}), 5) == []


@_requires_opencv
class TestIncrementalInit:
    def test_starts_the_adjustment_near_the_truth(self, rig: tuple[list[Camera], np.ndarray]) -> None:
        cameras, points = rig
        obs = _observations(cameras, points, noise=0.3)
        xn = undistort_views(obs, cameras)
        R, t, estimate, used = incremental_init(xn, obs.xy, obs.mask, cameras)
        assert used.all() and np.linalg.norm(t[1]) == pytest.approx(1.0)
        assert rig_errors(R, t, estimate, cameras, points)["rotation"] < 2.0


@_requires_opencv
class TestRigLadder:
    def test_scores_every_row_and_weighting_on_every_problem(self, rig: tuple[list[Camera], np.ndarray]) -> None:
        cameras, points = rig
        obs = _observations(cameras, points, noise=0.3, frames=10)
        groups = window_rows(obs, 5)
        out = rig_ladder(obs, cameras, groups, {"covariance": 1.0})
        assert set(out["centre"]) == {"ransac", *WEIGHTINGS, "covariance+robust"}
        assert all(len(v) == len(groups) for v in out["rotation"].values())
        assert out["frame"].tolist() == [obs.frame[g[0]] for g in groups]
        assert np.nanmax(out["rotation"]["covariance"]) < 1.0

    def test_fit_nu_returns_one_of_the_candidates(self, rig: tuple[list[Camera], np.ndarray]) -> None:
        cameras, points = rig
        obs = _observations(cameras, points, noise=0.3, frames=10)
        assert fit_nu(obs, cameras, window_rows(obs, 5)[:1], "unweighted", nus=(1.0, 4.0)) in (1.0, 4.0)
