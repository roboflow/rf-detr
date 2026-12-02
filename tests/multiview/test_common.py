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
    """Projection, undistortion and pose of the camera model."""

    def test_undistort_inverts_project(self, camera: Camera, scene: tuple[np.ndarray, np.ndarray]) -> None:
        """Undistorting projected pixels gives back the normalized camera coordinates of the same 3D points."""
        points, pixels = scene
        cam = points @ camera.rotation.T + camera.translation
        np.testing.assert_allclose(camera.undistort(pixels), cam[:, :2] / cam[:, 2:3], atol=1e-9)

    def test_centre_is_where_the_camera_frame_origin_maps(self, camera: Camera) -> None:
        """The camera centre, mapped into the camera frame, lands on the origin."""
        np.testing.assert_allclose(camera.rotation @ camera.centre + camera.translation, 0.0, atol=1e-9)

    def test_extrinsic_stacks_rotation_and_translation(self, camera: Camera) -> None:
        """The extrinsic matrix holds the rotation in its first three columns and the translation in the last."""
        np.testing.assert_array_equal(camera.extrinsic[:, :3], camera.rotation)
        np.testing.assert_array_equal(camera.extrinsic[:, 3], camera.translation)


class TestDistortion:
    """The lens distortion function and its derivative."""

    def test_jacobian_matches_finite_differences(self, camera: Camera) -> None:
        """The analytic Jacobian of the distortion agrees with a numeric derivative taken by small steps."""
        normalized = np.array([[0.1, -0.2], [0.3, 0.25]])
        step = 1e-6
        numeric = np.stack(
            [
                (
                    distort(normalized + step * direction, camera.distortion)
                    - distort(normalized - step * direction, camera.distortion)
                )
                / (2 * step)
                for direction in np.eye(2)
            ],
            -1,
        )
        np.testing.assert_allclose(distort_jacobian(normalized, camera.distortion), numeric, atol=1e-6)


@pytest.fixture
def inputs() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Six observations: diagonal covariances growing with the index, confidences rising, two joints.

    Examples:
        A pytest fixture, injected by name, so the example is skipped.

        >>> inputs  # doctest: +SKIP
    """
    covariance = np.stack([np.diag([index + 1.0, 2.0 * (index + 1)]) for index in range(6)])
    return covariance, np.linspace(0.2, 0.9, 6), np.full(6, 100.0), np.arange(6) % 2


class TestRescaleCovariance:
    """Rescaling the model's per-unit-area covariance to pixels."""

    def test_scales_by_box_area_fraction(self) -> None:
        """A box that covers a smaller share of the image gets a proportionally smaller pixel covariance."""
        covariance = np.broadcast_to(np.eye(2) * 8.0, (2, 1, 2, 2))
        boxes = np.array([[0.0, 0.0, 100.0, 100.0], [0.0, 0.0, 50.0, 100.0]])
        out = rescale_covariance(covariance, boxes, (200, 100))
        np.testing.assert_allclose(out[:, 0, 0, 0], [4.0, 2.0])

    def test_larger_person_gets_larger_error(self) -> None:
        """A bigger person box gets a bigger pixel covariance than a smaller one."""
        covariance = np.broadcast_to(np.eye(2), (2, 1, 2, 2))
        boxes = np.array([[0.0, 0.0, 10.0, 10.0], [0.0, 0.0, 40.0, 40.0]])
        out = rescale_covariance(covariance, boxes, (100, 100))
        assert out[1, 0, 0, 0] > out[0, 0, 0, 0]


class TestPixelCovariance:
    """The weighting rows that turn model output into one pixel covariance per keypoint."""

    @pytest.mark.parametrize("weighting", WEIGHTINGS)
    def test_every_row_is_symmetric_positive_definite_with_the_floor(self, weighting: str, inputs) -> None:
        """Every weighting row returns symmetric matrices that stay at or above the variance floor."""
        out = pixel_covariance(weighting, *inputs)
        np.testing.assert_allclose(out, np.swapaxes(out, -1, -2))
        assert np.linalg.eigvalsh(out).min() >= FLOOR - 1e-9

    def test_unweighted_ignores_the_model(self, inputs) -> None:
        """The unweighted row gives every keypoint the same covariance, whatever the model said."""
        out = pixel_covariance("unweighted", *inputs)
        np.testing.assert_allclose(out, np.broadcast_to((1 + FLOOR) * np.eye(2), out.shape))

    def test_confidence_row_grows_as_confidence_falls(self, inputs) -> None:
        """In the confidence row a keypoint with lower confidence gets a larger covariance."""
        out = pixel_covariance("confidence", *inputs)
        assert np.all(np.diff(out[:, 0, 0]) < 0)

    def test_isotropic_is_the_mean_variance(self, inputs) -> None:
        """The isotropic row replaces each covariance by a round one with the same average variance."""
        out = pixel_covariance("isotropic", *inputs)
        np.testing.assert_allclose(out[0], (1.5 + FLOOR) * np.eye(2))

    def test_rejects_unknown_weighting(self, inputs) -> None:
        """Asking for a weighting row that does not exist raises a clear error."""
        with pytest.raises(ValueError, match="unknown weighting"):
            pixel_covariance("heatmap", *inputs)


class TestPermutedCovariance:
    """The control row that shuffles covariances between keypoints of the same joint."""

    def test_keeps_each_joints_covariances_and_moves_them(self, inputs) -> None:
        """Shuffling keeps the set of covariances of each joint but moves them to other keypoints."""
        covariance, _, area, joint = inputs
        out = permuted_covariance(covariance, area, joint)
        for value in (0, 1):
            before, after = covariance[joint == value, 0, 0], out[joint == value, 0, 0]
            assert sorted(before) == sorted(after)
        assert not np.array_equal(out, covariance)

    def test_rescales_to_the_receivers_box_area(self) -> None:
        """A shuffled covariance is rescaled to the box area of the keypoint that receives it."""
        covariance = np.stack([np.eye(2), 4 * np.eye(2)])
        out = permuted_covariance(covariance, np.array([1.0, 4.0]), np.zeros(2, dtype=int), seed=1)
        np.testing.assert_allclose(out[:, 0, 0] / np.array([1.0, 4.0]), [1.0, 1.0])


class TestNormalizedPrecision:
    """Converting a pixel covariance into a precision in normalized coordinates."""

    def test_identity_pixel_covariance_gives_squared_focal_length(self, camera) -> None:
        """A unit pixel covariance becomes a precision of about the focal length squared."""
        normalized = np.zeros((1, 2))
        out = normalized_precision(np.eye(2)[None], normalized, camera)
        assert out[0, 1, 1] == pytest.approx(camera.intrinsics[1, 1] ** 2, rel=0.2)


class TestPairedRatio:
    """The paired error ratio and its confidence interval."""

    def test_constant_ratio_has_a_degenerate_interval(self) -> None:
        """When one method is always exactly twice as good the ratio is 0.5 and the interval collapses to that value."""
        first = np.arange(1.0, 21.0)
        out = paired_ratio(first, 2 * first, np.arange(20) // 2)
        assert out["ratio"] == pytest.approx(0.5)
        assert out["ci"] == pytest.approx((0.5, 0.5))

    def test_equal_errors_straddle_one(self) -> None:
        """When two methods differ only by noise the interval contains 1."""
        rng = np.random.default_rng(0)
        first = rng.lognormal(size=200)
        second = first * rng.lognormal(sigma=0.5, size=200)
        low, high = paired_ratio(first, second, np.arange(200) // 4)["ci"]
        assert low < 1.0 < high

    def test_clear_win_excludes_one(self) -> None:
        """When one method is clearly better the whole interval lies below 1."""
        rng = np.random.default_rng(1)
        second = rng.lognormal(size=200)
        first = 0.7 * second * rng.lognormal(sigma=0.1, size=200)
        assert paired_ratio(first, second, np.arange(200) // 4)["ci"][1] < 1.0


class TestGeometricMean:
    """The geometric mean used to average errors."""

    def test_is_below_the_arithmetic_mean_for_a_heavy_tail(self) -> None:
        """One huge error moves the geometric mean much less than the arithmetic mean."""
        errors = np.array([1.0, 1.0, 1.0, 1000.0])
        assert geometric_mean(errors) < errors.mean()
