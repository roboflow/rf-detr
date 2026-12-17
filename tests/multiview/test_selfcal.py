# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Tests for the rig self-calibration: triangulation, bundle adjustment and the ladder."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
from pytest_mock import MockerFixture
from scipy.spatial.transform import Rotation

from rfdetr._multiview import selfcal
from rfdetr._multiview.common import WEIGHTINGS, Camera, rotation_error
from rfdetr._multiview.selfcal import (
    Observations,
    bundle_adjust,
    bundle_robust,
    fit_nu,
    incremental_init,
    mahalanobis,
    rig_errors,
    rig_ladder,
    similarity_align,
    triangulate,
    undistort_views,
    view_precisions,
    window_rows,
)
from tests._markers import _requires_opencv

__doctest_requires__ = {"_observations": ["cv2"]}

Rig = tuple[list[Camera], np.ndarray]

#: Cameras in the synthetic reconstruction.
VIEWS = 4
#: Shared focal lengths and principal point in pixels.
INTRINSICS = np.array([[1400.0, 0.0, 960.0], [0.0, 1400.0, 540.0], [0.0, 0.0, 1.0]])
#: Brown–Conrady coefficients shared by the synthetic cameras.
DISTORTION = np.array([-0.1, 0.02, 0.0, 0.0, 0.0])


def _look_at(centre: np.ndarray) -> Camera:
    """A camera at ``centre`` looking at the origin with the image's down axis along world ``-z``.

    Examples:
        >>> import numpy as np
        >>> camera = _look_at(np.array([6000.0, 0.0, 0.0]))
        >>> bool(np.allclose(camera.centre, [6000.0, 0.0, 0.0])), round(float(camera.translation[2]), 6)
        (True, 6000.0)
    """
    forward = -centre / np.linalg.norm(centre)
    right = np.cross(forward, [0.0, 0.0, 1.0])
    right /= np.linalg.norm(right)
    rotation_matrix = np.stack([right, np.cross(forward, right), forward])
    return Camera(
        intrinsics=INTRINSICS, distortion=DISTORTION, rotation=rotation_matrix, translation=-rotation_matrix @ centre
    )


def _gauge_frame(cameras: list[Camera], points: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Express a rig in the solver's gauge: camera 0 at the identity and a unit-length translation of camera 1.

    Examples:
        >>> import numpy as np
        >>> cameras = [_look_at(np.array([6000.0, 0.0, 0.0])), _look_at(np.array([0.0, 6000.0, 0.0]))]
        >>> rotations, translations, points = _gauge_frame(cameras, np.zeros((1, 3)))
        >>> bool(np.allclose(rotations[0], np.eye(3))), round(float(np.linalg.norm(translations[1])), 6)
        (True, 1.0)
    """
    rotations = np.stack([camera.rotation @ cameras[0].rotation.T for camera in cameras])
    translations = np.stack(
        [camera.translation - rotation @ cameras[0].translation for camera, rotation in zip(cameras, rotations)]
    )
    scale = np.linalg.norm(translations[1])
    return rotations, translations / scale, (points @ cameras[0].rotation.T + cameras[0].translation) / scale


def _camera_extrinsics(cameras: list[Camera]) -> np.ndarray:
    """Stack the camera rotation and translation blocks for triangulation.

    Examples:
        >>> camera = _look_at(np.array([6000.0, 0.0, 0.0]))
        >>> _camera_extrinsics([camera]).shape
        (1, 3, 4)
    """
    return np.stack([np.column_stack((camera.rotation, camera.translation)) for camera in cameras])


@pytest.fixture
def rig() -> Rig:
    """Four cameras on a ring of radius 6 m around the origin, and 300 joints inside their common view.

    Examples:
        A pytest fixture, injected by name, so the example is skipped.

        >>> rig  # doctest: +SKIP
    """
    angles = np.deg2rad([0.0, 80.0, 170.0, 250.0])
    cameras = [_look_at(6000.0 * np.array([np.cos(angle), np.sin(angle), 0.2])) for angle in angles]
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
    xy = np.stack([camera.project(points) for camera in cameras], 1) + noise * rng.normal(size=(count, len(cameras), 2))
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
    """The angle between two rotations."""

    def test_is_the_rotation_angle_in_degrees(self) -> None:
        """A rotation of 7 degrees about one axis compared with no rotation gives 7."""
        rotation = Rotation.from_rotvec([0.0, 0.0, np.deg2rad(7.0)]).as_matrix()
        assert rotation_error(rotation, np.eye(3)) == pytest.approx(7.0)

    def test_batches(self) -> None:
        """A batch of rotations gives one angle per rotation."""
        assert rotation_error(np.broadcast_to(np.eye(3), (5, 3, 3)), np.eye(3)).shape == (5,)


class TestSimilarityAlign:
    """Finding the scale, rotation and shift that map one point set onto another."""

    def test_recovers_a_known_similarity(self) -> None:
        """A point set that was scaled, rotated and shifted is aligned back with exactly those values."""
        rng = np.random.default_rng(1)
        source = rng.normal(size=(20, 3))
        true_rotation = Rotation.from_rotvec([0.4, -0.3, 0.2]).as_matrix()
        scale, estimate, translation = similarity_align(
            source, 3.0 * source @ true_rotation.T + np.array([1.0, 2.0, 3.0])
        )
        assert scale == pytest.approx(3.0)
        np.testing.assert_allclose(estimate, true_rotation, atol=1e-9)
        np.testing.assert_allclose(translation, [1.0, 2.0, 3.0], atol=1e-9)

    def test_returns_a_proper_rotation_when_a_reflection_fits_better(self) -> None:
        """Even when a mirrored copy fits better, the result is a true rotation and not a reflection."""
        source = np.random.default_rng(2).normal(size=(10, 3))
        _, alignment, _ = similarity_align(source, source * np.array([1.0, 1.0, -1.0]))
        assert np.linalg.det(alignment) == pytest.approx(1.0)


@_requires_opencv
class TestTriangulate:
    """Finding 3D points from their images in several cameras."""

    def test_rejects_a_point_behind_both_cameras(self) -> None:
        """Perfect image agreement does not make a behind-camera triangulation valid."""
        extrinsics = np.stack((np.eye(3, 4), np.eye(3, 4)))
        extrinsics[1, 0, 3] = 1.0
        precision = np.broadcast_to(np.eye(2), (1, 2, 2, 2))
        assert np.isnan(triangulate(np.array([[[0.0, 0.0], [-0.2, 0.0]]]), precision, extrinsics)).all()

    def test_refits_without_view_that_places_point_behind_it(self) -> None:
        """A point in front of two views and behind a third is placed from the two views in front, not dropped."""
        extrinsics = np.stack([np.eye(3, 4)] * 3)
        extrinsics[1, 0, 3] = 1.0
        extrinsics[2, 2, 3] = -20.0
        point = np.array([1.0, 0.5, 5.0])
        camera_points = extrinsics[:, :, :3] @ point + extrinsics[:, :, 3]
        normalized = (camera_points[:, :2] / camera_points[:, 2:])[None]
        precision = np.broadcast_to(np.eye(2), (1, 3, 2, 2))
        np.testing.assert_allclose(triangulate(normalized, precision, extrinsics), [point], atol=1e-9)

    def test_point_in_front_of_one_view_only_is_nan(self) -> None:
        """A point that only one of three views has in front stays not a number, because one view cannot place it."""
        extrinsics = np.stack([np.eye(3, 4)] * 3)
        extrinsics[1, :, 3] = [1.0, 0.0, -20.0]
        extrinsics[2, 2, 3] = -20.0
        point = np.array([1.0, 0.5, 5.0])
        camera_points = extrinsics[:, :, :3] @ point + extrinsics[:, :, 3]
        normalized = (camera_points[:, :2] / camera_points[:, 2:])[None]
        precision = np.broadcast_to(np.eye(2), (1, 3, 2, 2))
        assert np.isnan(triangulate(normalized, precision, extrinsics)).all()

    def test_view_with_low_precision_barely_moves_point(self) -> None:
        """A wrong observation with a very small precision hardly moves the point that the other two views agree on."""
        extrinsics = np.stack([np.eye(3, 4)] * 3)
        extrinsics[1, 0, 3] = 1.0
        extrinsics[2, 1, 3] = 1.0
        point = np.array([1.0, 0.5, 5.0])
        camera_points = extrinsics[:, :, :3] @ point + extrinsics[:, :, 3]
        normalized = (camera_points[:, :2] / camera_points[:, 2:])[None]
        normalized[0, 2] += 0.05
        precision = np.stack((np.eye(2), np.eye(2), 1e-6 * np.eye(2)))[None]
        np.testing.assert_allclose(triangulate(normalized, precision, extrinsics), [point], atol=1e-3)

    def test_recovers_points_from_exact_observations(self, rig: Rig) -> None:
        """From exact observations in every view the 3D points come back to within a tenth of a millimetre."""
        cameras, points = rig
        obs = _observations(cameras, points)
        normalized = undistort_views(obs, cameras)
        extrinsics = _camera_extrinsics(cameras)
        precision = np.broadcast_to(np.eye(2), normalized.shape[:2] + (2, 2)).copy()
        np.testing.assert_allclose(triangulate(normalized, precision, extrinsics), points, atol=1e-4)

    def test_a_point_seen_by_one_view_is_nan(self, rig: Rig) -> None:
        """A point that only one view sees cannot be placed, so it comes back as not a number."""
        cameras, points = rig
        normalized = undistort_views(_observations(cameras, points[:3]), cameras)
        precision = np.zeros(normalized.shape[:2] + (2, 2))
        precision[:, 0] = np.eye(2)
        assert np.isnan(triangulate(normalized, precision, _camera_extrinsics(cameras))).all()

    def test_mahalanobis_is_zero_at_the_truth(self, rig: Rig) -> None:
        """At the true points and cameras the reprojection distance is zero in every view."""
        cameras, points = rig
        normalized = undistort_views(_observations(cameras, points[:5]), cameras)
        precision = np.broadcast_to(np.eye(2), normalized.shape[:2] + (2, 2)).copy()
        distance = mahalanobis(points[:5], normalized, precision, _camera_extrinsics(cameras))
        np.testing.assert_allclose(distance, 0.0, atol=1e-12)


@_requires_opencv
class TestViewPrecisions:
    """Turning model uncertainty into a precision for every view of every point."""

    def test_unseen_views_have_zero_precision(self, rig: Rig) -> None:
        """A view that did not see a point gets zero precision, so it adds nothing to the fit."""
        cameras, points = rig
        obs = _observations(cameras, points[:6])
        mask = obs.mask.copy()
        mask[:, 2] = False
        obs = replace(obs, mask=mask)
        precision = view_precisions(obs, undistort_views(obs, cameras), cameras, "covariance")
        assert not precision[:, 2].any() and precision[:, 0].any()

    @pytest.mark.parametrize("weighting", WEIGHTINGS)
    def test_every_weighting_gives_positive_definite_precisions(self, rig: Rig, weighting: str) -> None:
        """Every weighting row gives precisions that are positive definite."""
        cameras, points = rig
        obs = _observations(cameras, points[:30])
        precision = view_precisions(obs, undistort_views(obs, cameras), cameras, weighting)
        assert np.linalg.eigvalsh(precision).min() > 0


@_requires_opencv
class TestBundleAdjust:
    """Refining the cameras and the 3D points together."""

    @pytest.fixture
    def problem(self, rig: Rig) -> tuple:
        """Noisy observations, their precisions, a perturbed start and the cameras and truth they are scored against.

        Examples:
            A pytest fixture, injected by name, so the example is skipped.

            >>> problem  # doctest: +SKIP
        """
        cameras, points = rig
        obs = _observations(cameras, points, noise=0.3)
        normalized = undistort_views(obs, cameras)
        precision = view_precisions(obs, normalized, cameras, "unweighted")
        rotations, translations, gauge_points = _gauge_frame(cameras, points)
        rng = np.random.default_rng(3)
        start_rotations = Rotation.from_rotvec(0.02 * rng.normal(size=(VIEWS, 3))).as_matrix() @ rotations
        start_rotations[0] = np.eye(3)
        start_translations = translations + 0.02 * rng.normal(size=translations.shape) * (np.arange(VIEWS) > 0)[:, None]
        start_translations[1] /= np.linalg.norm(start_translations[1])
        return (
            cameras,
            points,
            normalized,
            precision,
            (start_rotations, start_translations, gauge_points + 0.02 * rng.normal(size=gauge_points.shape)),
        )

    def test_recovers_the_rig_from_a_perturbed_start(self, problem: tuple) -> None:
        """Starting from a slightly wrong rig, the adjustment lowers both the rotation and the camera-centre error."""
        cameras, points, normalized, precision, start = problem
        before = rig_errors(*start, cameras, points)
        after = rig_errors(*bundle_adjust(normalized, precision, *start), cameras, points)
        assert after["rotation"] < before["rotation"] and after["rotation"] < 0.2
        assert after["centre"] < before["centre"] and after["centre"] < 30.0

    def test_keeps_the_gauge(self, problem: tuple) -> None:
        """Camera 0 stays at the identity and the translation of camera 1 keeps unit length."""
        _, _, normalized, precision, start = problem
        rotations, translations, _ = bundle_adjust(normalized, precision, *start)
        np.testing.assert_array_equal(rotations[0], np.eye(3))
        assert np.linalg.norm(translations[1]) == pytest.approx(1.0)

    def test_rejects_a_projectively_equivalent_mirrored_fit(self, mocker: MockerFixture) -> None:
        """The lower-cost signed projection cannot reverse the depth of a valid starting rig."""
        rotations = np.broadcast_to(np.eye(3), (2, 3, 3))
        translations = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
        points = np.array([[0.0, 0.0, 4.0]])
        optimum = np.array([0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, -5.0])
        mocker.patch.object(selfcal, "least_squares", autospec=True, return_value=mocker.Mock(x=optimum))

        _, fitted_translations, fitted_points = bundle_adjust(
            np.array([[[0.0, 0.0], [0.2, 0.0]]]),
            np.broadcast_to(np.eye(2), (1, 2, 2, 2)),
            rotations,
            translations,
            points,
        )

        np.testing.assert_allclose(fitted_translations, translations)
        np.testing.assert_allclose(fitted_points, points)

    def test_half_of_depths_behind_cameras_keeps_starting_rig(self, mocker: MockerFixture) -> None:
        """A fit that puts half of the used observations behind their cameras is no majority, so the start stays."""
        rotations = np.broadcast_to(np.eye(3), (2, 3, 3))
        translations = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
        points = np.array([[0.0, 0.0, 4.0]])
        optimum = np.array([0.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.5])
        adjust = mocker.patch.object(selfcal, "least_squares", autospec=True, return_value=mocker.Mock(x=optimum))

        _, fitted_translations, fitted_points = bundle_adjust(
            np.array([[[0.0, 0.0], [0.2, 0.0]]]),
            np.broadcast_to(np.eye(2), (1, 2, 2, 2)),
            rotations,
            translations,
            points,
        )

        assert adjust.call_count == 1
        np.testing.assert_allclose(fitted_translations, translations)
        np.testing.assert_allclose(fitted_points, points)

    def test_refits_without_joint_placed_behind_camera(self, mocker: MockerFixture) -> None:
        """A joint the fit puts behind a camera leaves the refit with all its views, and comes back not a number."""
        rotations = np.broadcast_to(np.eye(3), (3, 3, 3))
        start_translations = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -19.0]])
        # Camera 2 sits 20 in front of camera 0, so the joint at depth 5 is behind it and the one at depth 30 is not.
        points = np.array([[1.0, 0.5, 5.0], [1.0, 0.5, 30.0]])
        fitted_translations = start_translations.copy()
        fitted_translations[2, 2] = -20.0
        camera_points = points[:, None] + fitted_translations
        normalized = camera_points[..., :2] / camera_points[..., 2:]
        fit = np.concatenate((np.zeros(3), fitted_translations[1], np.zeros(3), fitted_translations[2], points.ravel()))
        adjust = mocker.patch.object(selfcal, "least_squares", autospec=True, return_value=mocker.Mock(x=fit))

        _, translations, fitted_points = bundle_adjust(
            normalized, np.broadcast_to(np.eye(2), (2, 3, 2, 2)), rotations, start_translations, points
        )

        (counted,) = adjust.call_args_list[1].kwargs["args"]
        np.testing.assert_array_equal(counted, [[False] * 3, [True] * 3])
        np.testing.assert_allclose(translations, fitted_translations)
        np.testing.assert_allclose(fitted_points, [[np.nan] * 3, points[1]])

    def test_every_joint_behind_camera_returns_start_cameras_without_points(self, mocker: MockerFixture) -> None:
        """When every joint lands behind some camera, none is left to fit: the cameras stay and no point is kept."""
        rotations = np.broadcast_to(np.eye(3), (3, 3, 3))
        start_translations = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        # Every joint is in front of all three cameras at the start, and behind camera 2 after the fit moves it.
        points = np.array([[1.0, 0.5, 5.0], [-1.0, 0.5, 6.0]])
        fitted_translations = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, -20.0]])
        camera_points = points[:, None] + start_translations
        normalized = camera_points[..., :2] / camera_points[..., 2:]
        fit = np.concatenate((np.zeros(3), fitted_translations[1], np.zeros(3), fitted_translations[2], points.ravel()))
        mocker.patch.object(selfcal, "least_squares", autospec=True, return_value=mocker.Mock(x=fit))

        _, translations, fitted_points = bundle_adjust(
            normalized, np.broadcast_to(np.eye(2), (2, 3, 2, 2)), rotations, start_translations, points
        )

        np.testing.assert_allclose(translations, start_translations)
        assert np.isnan(fitted_points).all()

    def test_gross_outlier_costs_only_its_joint(self, problem: tuple) -> None:
        """A far-off keypoint that sends its joint behind a camera leaves the cameras where the clean fit puts them."""
        _, _, normalized, precision, start = problem
        _, clean_translations, _ = bundle_adjust(normalized, precision, *start)
        corrupted = normalized.copy()
        corrupted[0, 2, 0] += 5.0
        _, translations, points = bundle_adjust(corrupted, precision, *start)
        np.testing.assert_allclose(translations, clean_translations, atol=1e-2)
        assert np.isnan(points[0]).all()
        assert np.isfinite(points[1:]).all()

    def test_points_seen_by_one_view_come_back_nan(self, problem: tuple) -> None:
        """A point that fewer than two views use comes back as not a number."""
        _, _, normalized, precision, start = problem
        precision = precision.copy()
        precision[0, 1:] = 0.0
        assert np.isnan(bundle_adjust(normalized, precision, *start)[2][0]).all()

    def test_all_inactive_points_keep_the_initial_cameras(self, problem: tuple) -> None:
        """When no joint has two used views, return unchanged cameras and no finite points."""
        _, _, normalized, precision, start = problem
        rotations, translations, points = bundle_adjust(normalized, np.zeros_like(precision), *start)
        np.testing.assert_array_equal(rotations, start[0])
        np.testing.assert_array_equal(translations, start[1])
        assert np.isnan(points).all()

    def test_infinite_nu_is_the_plain_fit(self, problem: tuple) -> None:
        """Infinite degrees of freedom return the same camera and point arrays supplied to the robust fit."""
        _, _, normalized, precision, start = problem
        rotations, translations, points = bundle_robust(normalized, precision, *start, np.inf)
        assert rotations is start[0] and translations is start[1] and points is start[2]

    def test_a_student_t_fit_resists_a_gross_outlier(self, problem: tuple) -> None:
        """With a block of badly wrong keypoints, the robust fit ends closer to the true cameras than the plain fit."""
        cameras, points, normalized, precision, start = problem
        normalized = normalized.copy()
        normalized[:20, 1] += 0.2
        plain = rig_errors(*bundle_adjust(normalized, precision, *start), cameras, points)["centre"]
        resistant = rig_errors(
            *bundle_robust(normalized, precision, *bundle_adjust(normalized, precision, *start), 1.0), cameras, points
        )
        assert resistant["centre"] < plain


class TestBundleRobust:
    """Verify the reweighting of the Student-t bundle adjustment."""

    def test_point_without_estimate_gets_no_weight(self, mocker: MockerFixture) -> None:
        """A point that comes in as not a number has no residual to judge it by, so its observations get no weight."""
        rotations = np.broadcast_to(np.eye(3), (2, 3, 3))
        translations = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
        points = np.array([[np.nan, np.nan, np.nan], [0.0, 0.0, 5.0]])
        normalized = np.array([[[0.0, 0.0], [0.2, 0.0]]] * 2)
        adjust = mocker.patch.object(
            selfcal, "bundle_adjust", autospec=True, return_value=(rotations, translations, points)
        )

        bundle_robust(
            normalized,
            np.broadcast_to(np.eye(2), (2, 2, 2, 2)),
            rotations,
            translations,
            points,
            nu=3.0,
            iterations=1,
        )

        weighted = adjust.call_args.args[1]
        assert not weighted[0].any()
        assert weighted[1].any()


class TestRigErrors:
    """Scoring a reconstructed rig against the calibration."""

    def test_a_reconstruction_equal_to_the_truth_scores_zero(self, rig: Rig) -> None:
        """A reconstruction that equals the truth has zero rotation, centre, scale and joint error."""
        cameras, points = rig
        errors = rig_errors(*_gauge_frame(cameras, points), cameras, points)
        assert errors["rotation"] == pytest.approx(0.0, abs=1e-4)
        assert errors["centre"] == pytest.approx(0.0, abs=1e-6)
        assert errors["scale"] == pytest.approx(0.0, abs=1e-6)
        assert np.abs(errors["joints"]).max() < 1e-6

    def test_collinear_centres_refuse_ambiguous_alignment(self, rig: Rig) -> None:
        """Two camera centres do not determine the rotation about their baseline."""
        cameras, points = rig
        with pytest.raises(ValueError, match="non-collinear camera centres"):
            rig_errors(*_gauge_frame(cameras[:2], points), cameras[:2], points)


@_requires_opencv
class TestWindowRows:
    """Grouping correspondences into problems of consecutive frames."""

    def test_groups_consecutive_frames_into_windows(self, rig: Rig) -> None:
        """Twenty frames in windows of five give four problems that together hold every row."""
        cameras, points = rig
        obs = _observations(cameras, points, frames=20)
        groups = window_rows(obs, 5)
        assert len(groups) == 4
        assert sum(len(group) for group in groups) == len(obs)

    def test_a_window_without_views_0_and_1_together_is_dropped(self, rig: Rig) -> None:
        """A window where views 0 and 1 never see the same joint is dropped, because the start cannot be made."""
        cameras, points = rig
        obs = _observations(cameras, points, frames=20)
        mask = obs.mask.copy()
        mask[:, 0] = False
        assert window_rows(replace(obs, mask=mask), 5) == []

    def test_annotations_define_boundaries_and_exclude_the_tail(self, rig: Rig) -> None:
        """A missing correspondence frame does not compress the timeline, and a short final window is excluded."""
        cameras, points = rig
        obs = _observations(cameras, points, frames=5)
        timeline = np.array([0, 12, 24, 36, 48])
        keep = obs.frame != 12
        obs = Observations(**{name: value[keep] for name, value in vars(obs).items()})
        groups = window_rows(obs, 2, frame_ids=timeline)
        assert [np.unique(obs.frame[group]).tolist() for group in groups] == [[0], [24, 36]]


@_requires_opencv
class TestIncrementalInit:
    """The common starting reconstruction of every row of the ladder."""

    def test_starts_the_adjustment_near_the_truth(self, rig: Rig) -> None:
        """From noisy observations the start has a unit-length baseline and a rotation error below 2 degrees."""
        cameras, points = rig
        obs = _observations(cameras, points, noise=0.3)
        normalized = undistort_views(obs, cameras)
        rotations, translations, estimate, used = incremental_init(normalized, obs.xy, obs.mask, cameras)
        assert used.all() and np.linalg.norm(translations[1]) == pytest.approx(1.0)
        assert rig_errors(rotations, translations, estimate, cameras, points)["rotation"] < 2.0

    def test_pnp_fallback_omits_negative_depth_baseline_points(self, rig: Rig, mocker: MockerFixture) -> None:
        """A point behind the first two cameras is excluded even from fallback PnP."""
        cameras, _ = rig
        positive = np.array([[0.1, 0.1, 3.0]] * 7)
        baseline_points = np.concatenate((positive, [[0.1, 0.1, -3.0]]))
        normalized = np.zeros((8, 3, 2))
        normalized[:, 2, 0] = np.arange(8)
        mocker.patch(
            "rfdetr._multiview.selfcal.essential_pose",
            autospec=True,
            return_value=(np.eye(3), np.array([1.0, 0.0, 0.0]), np.zeros(8, dtype=bool)),
        )
        mocker.patch("rfdetr._multiview.selfcal.triangulate", autospec=True, return_value=baseline_points)
        ransac = mocker.patch.object(selfcal.pnp, "ransac", autospec=True, return_value=(np.eye(3), np.zeros(3)))
        incremental_init(normalized, normalized, np.ones((8, 3), dtype=bool), cameras[:3])
        np.testing.assert_array_equal(ransac.call_args.args[0], positive)
        np.testing.assert_array_equal(ransac.call_args.args[1][:, 0], np.arange(7))


@_requires_opencv
class TestRigLadder:
    """Running every weighting row on the same rig problems."""

    def test_scores_every_row_and_weighting_on_every_problem(self, rig: Rig) -> None:
        """The result has a score for every row and every problem, and the covariance row is accurate."""
        cameras, points = rig
        obs = _observations(cameras, points, noise=0.3, frames=10)
        groups = window_rows(obs, 5)
        out = rig_ladder(obs, cameras, groups, {"covariance": 1.0})
        assert set(out["centre"]) == {"ransac", *WEIGHTINGS, "covariance+robust"}
        assert all(len(values) == len(groups) for values in out["rotation"].values())
        assert out["frame"].tolist() == [obs.frame[group[0]] for group in groups]
        assert np.nanmax(out["rotation"]["covariance"]) < 1.0

    def test_ladder_excludes_out_of_split_covariances(self, rig: Rig) -> None:
        """A covariance change in the unused block cannot change the permutation-control score."""
        cameras, points = rig
        obs = _observations(cameras, points, noise=0.3, frames=10)
        fit, unused = window_rows(obs, 5)
        changed = obs.covariance.copy()
        changed[unused, 0] *= np.linspace(1.0, 100.0, len(unused))[:, None, None]
        before = rig_ladder(obs, cameras, [fit])["centre"]["permuted"]
        after = rig_ladder(replace(obs, covariance=changed), cameras, [fit])["centre"]["permuted"]
        np.testing.assert_array_equal(before, after)

    def test_tuning_excludes_out_of_split_covariances(self, rig: Rig, mocker: MockerFixture) -> None:
        """Changing only unused covariances must leave the precision passed to the fit unchanged."""
        cameras, points = rig
        obs = _observations(cameras, points, noise=0.3, frames=10)
        fit, unused = window_rows(obs, 5)
        changed = obs.covariance.copy()
        changed[unused, 0] *= np.linspace(1.0, 100.0, len(unused))[:, None, None]
        adjust = mocker.spy(selfcal, "bundle_adjust")
        fit_nu(obs, cameras, [fit], "permuted", nus=(np.inf,))
        before = adjust.call_args.args[1]
        fit_nu(replace(obs, covariance=changed), cameras, [fit], "permuted", nus=(np.inf,))
        np.testing.assert_array_equal(before, adjust.call_args.args[1])

    def test_covariance_weighting_reduces_the_effect_of_a_directional_outlier(self, rig: Rig) -> None:
        """Anisotropic covariance suppresses the contaminated axis and improves the camera-centre error."""
        cameras, points = rig
        obs = _observations(cameras, points, noise=0.3, frames=5)
        xy, covariance = obs.xy.copy(), obs.covariance.copy()
        xy[:45, 2, 0] += 12.0
        covariance[:45, 2, 0, 0] = 144.0
        confidence = obs.confidence.copy()
        confidence[:45, 2] = 0.1
        obs = replace(obs, xy=xy, covariance=covariance, confidence=confidence)
        scores = rig_ladder(obs, cameras, window_rows(obs, 5))["centre"]
        assert scores["covariance"][0] < scores["unweighted"][0]

    def test_fit_nu_uses_mean_log_error_across_groups(self, rig: Rig, mocker: MockerFixture) -> None:
        """The candidate with the best geometric mean wins even when it loses on arithmetic mean."""
        cameras, points = rig
        obs = _observations(cameras, points, frames=10)
        groups = window_rows(obs, 5)
        mocker.patch("rfdetr._multiview.selfcal.bundle_adjust", autospec=True, return_value=(None, None, None))
        mocker.patch("rfdetr._multiview.selfcal.bundle_robust", autospec=True, return_value=(None, None, None))
        mocker.patch(
            "rfdetr._multiview.selfcal.rig_errors",
            autospec=True,
            side_effect=[{"centre": error} for error in (4, 1, 4, 9)],
        )
        assert fit_nu(obs, cameras, groups, "unweighted", nus=(1.0, 4.0)) == 4.0

    def test_empty_fit_raises_instead_of_selecting_an_unfitted_parameter(self, rig: Rig) -> None:
        """An empty fitting split must give a clear error instead of choosing the first candidate."""
        cameras, points = rig
        obs = _observations(cameras, points, frames=10)
        with pytest.raises(ValueError, match="at least one fitting window"):
            fit_nu(obs, cameras, [], "unweighted")
