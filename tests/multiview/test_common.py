# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Tests for the camera model, the weighting rows and the paired statistics."""

from __future__ import annotations

import numpy as np
import pytest

from rfdetr._multiview.common import (
    FLOOR,
    WEIGHTINGS,
    Camera,
    distort,
    distort_jacobian,
    geometric_mean,
    normalized_precision,
    paired_ratio,
    permuted_covariance,
    pixel_covariance,
    rescale_covariance,
)


class TestCamera:
    def test_undistort_inverts_project(self, camera: Camera, scene: tuple[np.ndarray, np.ndarray]) -> None:
        points, pixels = scene
        cam = points @ camera.R.T + camera.t
        np.testing.assert_allclose(camera.undistort(pixels), cam[:, :2] / cam[:, 2:3], atol=1e-9)

    def test_centre_is_where_the_camera_frame_origin_maps(self, camera: Camera) -> None:
        np.testing.assert_allclose(camera.R @ camera.centre + camera.t, 0.0, atol=1e-9)

    def test_extrinsic_stacks_rotation_and_translation(self, camera: Camera) -> None:
        np.testing.assert_array_equal(camera.extrinsic[:, :3], camera.R)
        np.testing.assert_array_equal(camera.extrinsic[:, 3], camera.t)


class TestDistortion:
    def test_jacobian_matches_finite_differences(self, camera: Camera) -> None:
        xn = np.array([[0.1, -0.2], [0.3, 0.25]])
        step = 1e-6
        numeric = np.stack(
            [
                (distort(xn + step * e, camera.dist) - distort(xn - step * e, camera.dist)) / (2 * step)
                for e in np.eye(2)
            ],
            -1,
        )
        np.testing.assert_allclose(distort_jacobian(xn, camera.dist), numeric, atol=1e-6)


@pytest.fixture
def inputs() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Six observations: diagonal covariances growing with the index, confidences rising, two joints.

    Examples:
        A pytest fixture, injected by name, so the example is skipped.

        >>> inputs  # doctest: +SKIP
    """
    covariance = np.stack([np.diag([k + 1.0, 2.0 * (k + 1)]) for k in range(6)])
    return covariance, np.linspace(0.2, 0.9, 6), np.full(6, 100.0), np.arange(6) % 2


class TestRescaleCovariance:
    def test_scales_by_box_area_fraction(self) -> None:
        covariance = np.broadcast_to(np.eye(2) * 8.0, (2, 1, 2, 2))
        boxes = np.array([[0.0, 0.0, 100.0, 100.0], [0.0, 0.0, 50.0, 100.0]])
        out = rescale_covariance(covariance, boxes, (200, 100))
        np.testing.assert_allclose(out[:, 0, 0, 0], [4.0, 2.0])

    def test_larger_person_gets_larger_error(self) -> None:
        covariance = np.broadcast_to(np.eye(2), (2, 1, 2, 2))
        boxes = np.array([[0.0, 0.0, 10.0, 10.0], [0.0, 0.0, 40.0, 40.0]])
        out = rescale_covariance(covariance, boxes, (100, 100))
        assert out[1, 0, 0, 0] > out[0, 0, 0, 0]


class TestPixelCovariance:
    @pytest.mark.parametrize("weighting", WEIGHTINGS)
    def test_every_row_is_symmetric_positive_definite_with_the_floor(self, weighting: str, inputs) -> None:
        out = pixel_covariance(weighting, *inputs)
        np.testing.assert_allclose(out, np.swapaxes(out, -1, -2))
        assert np.linalg.eigvalsh(out).min() >= FLOOR - 1e-9

    def test_unweighted_ignores_the_model(self, inputs) -> None:
        out = pixel_covariance("unweighted", *inputs)
        np.testing.assert_allclose(out, np.broadcast_to((1 + FLOOR) * np.eye(2), out.shape))

    def test_confidence_row_grows_as_confidence_falls(self, inputs) -> None:
        out = pixel_covariance("confidence", *inputs)
        assert np.all(np.diff(out[:, 0, 0]) < 0)

    def test_isotropic_is_the_mean_variance(self, inputs) -> None:
        out = pixel_covariance("isotropic", *inputs)
        np.testing.assert_allclose(out[0], (1.5 + FLOOR) * np.eye(2))

    def test_rejects_unknown_weighting(self, inputs) -> None:
        with pytest.raises(ValueError, match="unknown weighting"):
            pixel_covariance("heatmap", *inputs)


class TestPermutedCovariance:
    def test_keeps_each_joints_covariances_and_moves_them(self, inputs) -> None:
        covariance, _, area, joint = inputs
        out = permuted_covariance(covariance, area, joint)
        for value in (0, 1):
            before, after = covariance[joint == value, 0, 0], out[joint == value, 0, 0]
            assert sorted(before) == sorted(after)
        assert not np.array_equal(out, covariance)

    def test_rescales_to_the_receivers_box_area(self) -> None:
        covariance = np.stack([np.eye(2), 4 * np.eye(2)])
        out = permuted_covariance(covariance, np.array([1.0, 4.0]), np.zeros(2, dtype=int), seed=1)
        np.testing.assert_allclose(out[:, 0, 0] / np.array([1.0, 4.0]), [1.0, 1.0])


class TestNormalizedPrecision:
    def test_identity_pixel_covariance_gives_squared_focal_length(self, camera) -> None:
        xn = np.zeros((1, 2))
        out = normalized_precision(np.eye(2)[None], xn, camera)
        assert out[0, 1, 1] == pytest.approx(camera.K[1, 1] ** 2, rel=0.2)


class TestPairedRatio:
    def test_constant_ratio_has_a_degenerate_interval(self) -> None:
        first = np.arange(1.0, 21.0)
        out = paired_ratio(first, 2 * first, np.arange(20) // 2)
        assert out["ratio"] == pytest.approx(0.5)
        assert out["ci"] == pytest.approx((0.5, 0.5))

    def test_equal_errors_straddle_one(self) -> None:
        rng = np.random.default_rng(0)
        first = rng.lognormal(size=200)
        second = first * rng.lognormal(sigma=0.5, size=200)
        low, high = paired_ratio(first, second, np.arange(200) // 4)["ci"]
        assert low < 1.0 < high

    def test_clear_win_excludes_one(self) -> None:
        rng = np.random.default_rng(1)
        second = rng.lognormal(size=200)
        first = 0.7 * second * rng.lognormal(sigma=0.1, size=200)
        assert paired_ratio(first, second, np.arange(200) // 4)["ci"][1] < 1.0


class TestGeometricMean:
    def test_is_below_the_arithmetic_mean_for_a_heavy_tail(self) -> None:
        errors = np.array([1.0, 1.0, 1.0, 1000.0])
        assert geometric_mean(errors) < errors.mean()
