# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Tests for the camera model, the weighting rows and the paired statistics."""

from __future__ import annotations

from dataclasses import asdict, replace

import numpy as np
import pytest
from pytest_mock import MockerFixture
from scipy.spatial.transform import Rotation

from rfdetr._multiview.common import (
    CHI2_MEDIAN,
    ERROR_FLOOR,
    FLOOR,
    ROW_COLORS,
    ROW_KINDS,
    WEIGHTINGS,
    Camera,
    PairedRatio,
    distort_jacobian,
    draw_covariance_ellipses,
    geometric_mean,
    normalized_precision,
    paired_error_summary,
    paired_ratio,
    permuted_covariance,
    pixel_covariance,
    plot_error_cdf,
    rescale_covariance,
    rotation_error,
    row_color,
    row_kind,
    row_label,
    row_uses,
    student_t_weight,
)
from rfdetr.utilities.imports import _IS_MATPLOTLIB_INSTALLED
from tests._markers import _requires_opencv

_requires_matplotlib = pytest.mark.skipif(not _IS_MATPLOTLIB_INSTALLED, reason="matplotlib is not installed")

_CovarianceInputs = tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]


class TestCamera:
    """Projection, undistortion and pose of the camera model."""

    @_requires_opencv
    def test_undistort_inverts_project(self, camera: Camera, scene: tuple[np.ndarray, np.ndarray]) -> None:
        """Undistorting projected pixels gives back the normalized camera coordinates of the same 3D points."""
        points, pixels = scene
        camera_points = points @ camera.rotation.T + camera.translation
        np.testing.assert_allclose(camera.undistort(pixels), camera_points[:, :2] / camera_points[:, 2:3], atol=1e-9)

    def test_centre_is_where_the_camera_frame_origin_maps(self, camera: Camera) -> None:
        """The camera centre, mapped into the camera frame, lands on the origin."""
        np.testing.assert_allclose(camera.rotation @ camera.centre + camera.translation, 0.0, atol=1e-9)

    @_requires_opencv
    def test_undistort_rejects_an_inaccurate_inverse(
        self, monkeypatch: pytest.MonkeyPatch, mocker: MockerFixture
    ) -> None:
        """Strong monotonic distortion must not silently return OpenCV's unconverged iterate."""
        import cv2

        monkeypatch.setattr(
            cv2, "undistortPointsIter", mocker.Mock(return_value=np.array([[[2.82, 0.0]]])), raising=False
        )
        camera = Camera(np.eye(3), np.array([2.0, 0.0, 0.0, 0.0, 0.0]), np.eye(3), np.zeros(3))
        pixel = camera.project(np.array([1.0, 0.0, 1.0]))
        with pytest.raises(ValueError, match="undistortion did not converge"):
            camera.undistort(pixel)

    @_requires_opencv
    def test_undistort_without_iter_passes_criteria_to_undistort_points(
        self,
        camera: Camera,
        scene: tuple[np.ndarray, np.ndarray],
        monkeypatch: pytest.MonkeyPatch,
        mocker: MockerFixture,
    ) -> None:
        """Without ``undistortPointsIter``, as in OpenCV 5, ``undistortPoints`` gets the stopping criteria instead."""
        import cv2

        points, pixels = scene
        camera_points = points @ camera.rotation.T + camera.translation
        normalized = camera_points[:, :2] / camera_points[:, 2:3]
        monkeypatch.delattr(cv2, "undistortPointsIter", raising=False)
        undistort_points = mocker.patch.object(cv2, "undistortPoints", return_value=normalized.reshape(-1, 1, 2))
        np.testing.assert_allclose(camera.undistort(pixels), normalized)
        expected_criteria = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 100, 1e-12)
        assert undistort_points.call_args.kwargs == {"criteria": expected_criteria}

    def test_rejects_nonzero_intrinsic_skew(self, camera: Camera) -> None:
        """A camera with nonzero intrinsic skew is rejected."""
        intrinsics = camera.intrinsics.copy()
        intrinsics[0, 1] = 0.1
        with pytest.raises(ValueError, match="skew"):
            replace(camera, intrinsics=intrinsics)

    @_requires_opencv
    def test_project_and_undistort_preserve_empty_shapes(self, camera: Camera) -> None:
        """An empty batch preserves the leading dimensions and returns float64 coordinates."""
        pixels = camera.project(np.empty((2, 0, 3), dtype=np.float32))
        assert pixels.shape == (2, 0, 2)
        assert pixels.dtype == np.float64
        normalized = camera.undistort(pixels.astype(np.float32))
        assert normalized.shape == (2, 0, 2)
        assert normalized.dtype == np.float64

    @_requires_opencv
    def test_project_and_undistort_preserve_batch_shape(
        self, camera: Camera, scene: tuple[np.ndarray, np.ndarray]
    ) -> None:
        """Projection and undistortion preserve the leading dimensions of a nonempty batch."""
        points, pixels = scene
        np.testing.assert_array_equal(camera.project(points.reshape(4, 10, 3)), pixels.reshape(4, 10, 2))
        np.testing.assert_array_equal(
            camera.undistort(pixels.reshape(4, 10, 2)), camera.undistort(pixels).reshape(4, 10, 2)
        )


@_requires_opencv
class TestDistortion:
    """The derivative of the lens distortion map."""

    def test_jacobian_matches_finite_differences(self, camera: Camera) -> None:
        """The analytic Jacobian of the distortion agrees with a numeric derivative taken by small steps."""
        import cv2

        normalized = np.array([[0.1, -0.2], [0.3, 0.25]])
        step = 1e-6
        # Perturb each normalized coordinate at unit depth so OpenCV applies only lens distortion.
        directions = np.eye(2)[:, None, :]
        samples = normalized + step * np.stack([directions, -directions])
        points = np.column_stack([samples.reshape(-1, 2), np.ones(samples.size // 2)])
        projected = cv2.projectPoints(points, np.zeros(3), np.zeros(3), np.eye(3), camera.distortion)[0]
        forward, backward = projected.reshape(samples.shape)
        numeric = (forward - backward).transpose(1, 2, 0) / (2 * step)
        np.testing.assert_allclose(distort_jacobian(normalized, camera.distortion), numeric, atol=1e-6)


class TestRotationError:
    """The angular difference between rotations in degrees."""

    def test_measures_relative_angles_over_multiple_leading_axes(self) -> None:
        """Batched rotations are compared with the shared reference while preserving their leading shape."""
        reference = Rotation.from_euler("x", 20.0, degrees=True).as_matrix()
        expected = np.array([[0.0, 30.0], [90.0, 179.99]])
        rotation_vectors = np.deg2rad(expected.reshape(-1, 1)) * np.array([0.0, 0.0, 1.0])
        relative = Rotation.from_rotvec(rotation_vectors).as_matrix().reshape(2, 2, 3, 3)
        np.testing.assert_allclose(rotation_error(relative @ reference, reference), expected, atol=1e-10)

    def test_accepts_an_empty_batch(self) -> None:
        """An empty rotation batch produces an empty array of angles."""
        assert rotation_error(np.empty((2, 0, 3, 3)), np.eye(3)).shape == (2, 0)


class TestStudentTWeight:
    """The Student-t weights of a single problem's observations."""

    def test_uses_the_median_distance_to_set_the_scale(self) -> None:
        """The problem's median distance sets the weight scale and larger errors receive less weight."""
        distance = CHI2_MEDIAN * np.array([0.0, 3.0, 6.0])
        expected = [2.0, 4 / (2 + CHI2_MEDIAN), 4 / (2 + 2 * CHI2_MEDIAN)]
        np.testing.assert_allclose(student_t_weight(distance, nu=2.0), expected)

    def test_floors_the_scale_for_a_zero_median(self) -> None:
        """An exact fit to most observations keeps the weights finite and still downweights the outlier."""
        np.testing.assert_allclose(student_t_weight(np.array([0.0, 0.0, 1e-12]), nu=2.0), [2.0, 2.0, 4 / 3])

    def test_returns_empty_weights_for_no_observations(self) -> None:
        """No observations means there are no weights to compute."""
        assert student_t_weight(np.empty(0), nu=2.0).shape == (0,)


@pytest.fixture
def inputs() -> _CovarianceInputs:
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
    def test_every_row_is_symmetric_positive_definite_with_the_floor(
        self, weighting: str, inputs: _CovarianceInputs
    ) -> None:
        """Every weighting row returns symmetric matrices that stay at or above the variance floor."""
        out = pixel_covariance(weighting, *inputs)
        np.testing.assert_allclose(out, np.swapaxes(out, -1, -2))
        assert np.linalg.eigvalsh(out).min() >= FLOOR - 1e-9

    def test_unweighted_ignores_the_model(self, inputs: _CovarianceInputs) -> None:
        """The unweighted row gives every keypoint the same covariance, whatever the model said."""
        out = pixel_covariance("unweighted", *inputs)
        np.testing.assert_allclose(out, np.broadcast_to((1 + FLOOR) * np.eye(2), out.shape))

    def test_confidence_row_grows_as_confidence_falls(self, inputs: _CovarianceInputs) -> None:
        """In the confidence row a keypoint with lower confidence gets a larger covariance."""
        out = pixel_covariance("confidence", *inputs)
        assert np.all(np.diff(out[:, 0, 0]) < 0)

    def test_isotropic_is_the_mean_variance(self, inputs: _CovarianceInputs) -> None:
        """The isotropic row replaces each covariance by a round one with the same average variance."""
        out = pixel_covariance("isotropic", *inputs)
        np.testing.assert_allclose(out[0], (1.5 + FLOOR) * np.eye(2))

    def test_rejects_unknown_weighting(self, inputs: _CovarianceInputs) -> None:
        """Asking for a weighting row that does not exist raises a clear error."""
        with pytest.raises(ValueError, match="unknown weighting"):
            pixel_covariance("heatmap", *inputs)


class TestPermutedCovariance:
    """The control row that shuffles covariances between keypoints of the same joint."""

    def test_keeps_each_joints_covariances_and_moves_them(self, inputs: _CovarianceInputs) -> None:
        """Shuffling keeps the set of covariances of each joint but moves them to other keypoints."""
        covariance, _, area, joint = inputs
        out = permuted_covariance(covariance, area, joint)
        for value in (0, 1):
            before, after = covariance[joint == value, 0, 0], out[joint == value, 0, 0]
            assert sorted(before) == sorted(after)
        assert not np.array_equal(out, covariance)

    def test_rescales_to_the_receivers_box_area(self) -> None:
        """A shuffled covariance is rescaled to the box area of the keypoint that receives it."""
        covariance = np.stack([np.eye(2), 12 * np.eye(2)])
        out = permuted_covariance(covariance, np.array([1.0, 4.0]), np.zeros(2, dtype=int), seed=3)
        np.testing.assert_allclose(out, np.stack([3 * np.eye(2), 4 * np.eye(2)]))


class TestNormalizedPrecision:
    """Converting a pixel covariance into a precision in normalized coordinates."""

    def test_identity_pixel_covariance_gives_squared_focal_length(self, camera: Camera) -> None:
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
        assert isinstance(out, PairedRatio)
        assert out.ratio == pytest.approx(0.5)
        assert (out.low, out.high) == pytest.approx((0.5, 0.5))

    def test_equal_errors_straddle_one(self) -> None:
        """When two methods differ only by noise the interval contains 1."""
        rng = np.random.default_rng(0)
        first = rng.lognormal(size=200)
        second = first * rng.lognormal(sigma=0.5, size=200)
        interval = paired_ratio(first, second, np.arange(200) // 4)
        assert interval.low < 1.0 < interval.high

    def test_clear_win_excludes_one(self) -> None:
        """When one method is clearly better the whole interval lies below 1."""
        rng = np.random.default_rng(1)
        second = rng.lognormal(size=200)
        first = 0.7 * second * rng.lognormal(sigma=0.1, size=200)
        assert paired_ratio(first, second, np.arange(200) // 4).high < 1.0

    def test_zero_errors_on_both_sides_count_as_tie(self) -> None:
        """Zero errors on both sides count as a tie that pulls the ratio toward 1 instead of dropping the problem."""
        out = paired_ratio(np.array([0.0, 1.0]), np.array([0.0, 4.0]), np.arange(2))
        assert out.ratio == pytest.approx(0.5)

    def test_zero_error_on_one_side_counts_as_error_floor(self) -> None:
        """A zero error against an error of 1 counts as the error floor, so the ratio is finite and below 1."""
        out = paired_ratio(np.array([0.0, 1.0]), np.array([1.0, 1.0]), np.arange(2))
        assert out.ratio == pytest.approx(np.sqrt(ERROR_FLOOR))


class TestGeometricMean:
    """The geometric mean used to average errors."""

    def test_is_below_the_arithmetic_mean_for_a_heavy_tail(self) -> None:
        """One huge error moves the geometric mean much less than the arithmetic mean."""
        errors = np.array([1.0, 1.0, 1.0, 1000.0])
        assert geometric_mean(errors) < errors.mean()

    def test_zero_error_counts_as_error_floor(self) -> None:
        """An exact zero error is averaged as the error floor, so the geometric mean stays positive."""
        assert geometric_mean(np.array([0.0, 1.0])) == pytest.approx(np.sqrt(ERROR_FLOOR))


@_requires_matplotlib
class TestDrawCovarianceEllipses:
    """The ellipses drawn for a set of keypoint covariances."""

    def test_axes_and_orientation_follow_the_covariance(self) -> None:
        """A covariance that is long along the diagonal gives an ellipse of that size turned by 45 degrees."""
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        _, axes = plt.subplots()
        covariance = np.array([[[2.5, 1.5], [1.5, 2.5]]])  # eigenvalues 4 and 1 along (1, 1) and (1, -1)
        draw_covariance_ellipses(axes, np.array([[10.0, 20.0]]), covariance, level=1.0)
        ellipse = axes.patches[0]
        assert (ellipse.width, ellipse.height) == pytest.approx((4.0, 2.0))
        assert ellipse.angle % 180.0 == pytest.approx(45.0)
        assert tuple(ellipse.center) == (10.0, 20.0)
        plt.close("all")

    def test_one_ellipse_per_point(self) -> None:
        """Every point gets its own ellipse."""
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        _, axes = plt.subplots()
        draw_covariance_ellipses(axes, np.zeros((3, 2)), np.tile(np.eye(2), (3, 1, 1)))
        assert len(axes.patches) == 3
        plt.close("all")


class TestPlotErrorCdf:
    """The cumulative error curves."""

    def test_each_row_is_a_sorted_curve_ending_at_one(self, mocker: MockerFixture) -> None:
        """Each row is drawn as a step curve over its sorted errors that reaches a fraction of one."""
        axes = mocker.MagicMock()
        plot_error_cdf(axes, {"a": np.array([3.0, 1.0, 2.0])}, ["a"])
        values, fractions = axes.step.call_args.args
        assert values.tolist() == [1.0, 2.0, 3.0]
        assert fractions[-1] == 1.0
        axes.set_xscale.assert_called_once_with("log")


class TestRowNames:
    """The names and colors that tell which rows use RF-DETR's covariance."""

    @pytest.mark.parametrize(
        ("row", "kind"),
        [
            ("ransac", "standard"),
            ("unweighted+robust", "standard"),
            ("ransac+confident", "confidence"),
            ("confidence", "confidence"),
            ("isotropic+robust", "covariance"),
            ("covariance", "covariance"),
            ("permuted+robust", "control"),
        ],
    )
    def test_each_row_has_its_kind(self, row: str, kind: str) -> None:
        """A row is a standard row, an RF-DETR confidence row, an RF-DETR covariance row or the shuffled control."""
        assert row_kind(row) == kind

    def test_label_names_the_source_and_the_robust_loss(self) -> None:
        """The label starts with where the weights come from and ends with the robust loss when there is one."""
        assert row_label("covariance") == "RF-DETR covariance"
        assert row_label("covariance+robust") == "RF-DETR covariance + robust"
        assert row_label("unweighted").startswith("standard")

    def test_color_depends_only_on_the_kind(self) -> None:
        """The plain and robust version of a row share a color and the four kinds have four different colors."""
        assert row_color("covariance") == row_color("isotropic+robust") == ROW_COLORS["covariance"]
        assert len(set(ROW_COLORS.values())) == len(ROW_KINDS) == 4

    def test_unknown_row_is_rejected(self) -> None:
        """A row that no kind covers raises instead of getting a default color."""
        with pytest.raises(KeyError):
            row_kind("mystery")

    @pytest.mark.parametrize(
        ("row", "active"),
        [
            ("ransac", set()),
            ("unweighted", set()),
            ("ransac+confident", {"confidence"}),
            ("confidence+robust", {"confidence", "robust"}),
            ("isotropic", {"covariance_size"}),
            ("covariance", {"covariance_size", "covariance_shape"}),
            ("covariance+robust", {"covariance_size", "covariance_shape", "robust"}),
            ("permuted+robust", {"shuffled_covariance", "robust"}),
        ],
    )
    def test_uses_flags_the_inputs_a_row_activates(self, row: str, active: set[str]) -> None:
        """Exactly the inputs a row takes from the model are true and all others are false."""
        flags = asdict(row_uses(row))
        assert {name for name, used in flags.items() if used} == active

    def test_every_flag_is_a_bool(self) -> None:
        """Every flag is a real boolean so a table of rows shows True and False."""
        assert all(isinstance(used, bool) for used in asdict(row_uses("covariance+robust")).values())


class TestPairedErrorSummary:
    """The summary records that feed the result tables."""

    def test_every_column_name_states_its_unit(self) -> None:
        """The error column carries the given unit and the ratio and interval columns say they are unitless."""
        rows = {"first": np.array([1.0, 2.0]), "reference": np.array([2.0, 4.0])}
        record = paired_error_summary(rows, "reference", np.array([0, 1]), "centre error", "mm")[0]
        assert list(record) == [
            "row",
            "centre error, mm",
            "ratio to reference, unitless",
            "ci low, unitless",
            "ci high, unitless",
        ]

    def test_error_is_the_geometric_mean(self) -> None:
        """The error column holds the geometric mean of the row's errors."""
        rows = {"first": np.array([1.0, 4.0]), "reference": np.array([1.0, 4.0])}
        record = paired_error_summary(rows, "reference", np.array([0, 1]), "centre error", "mm")[0]
        assert record["centre error, mm"] == pytest.approx(2.0)
