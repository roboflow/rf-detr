# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Camera pose from 2D keypoints of people whose 3D joints are known, with per-keypoint weights.

Every row of the ladder solves the same problems from the same start (OpenCV's RANSAC perspective-n-point) and differs
only in the pixel covariance each keypoint gets (:data:`rfdetr._multiview.common.WEIGHTINGS`): Levenberg-Marquardt on
the Mahalanobis reprojection error in undistorted normalized camera coordinates, optionally reweighted under a Student-t
model so far keypoints lose weight smoothly.
"""

# Camera geometry names its matrices K (intrinsics) and R (rotation); keep them recognisable.
# ruff: noqa: N803, N806

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from rfdetr._multiview.common import CHI2_MEDIAN, WEIGHTINGS, Camera, normalized_precision, pixel_covariance

__doctest_requires__ = {"ransac": ["cv2"]}

#: Fewest keypoints of a problem (EPnP needs four; two more keep near-degenerate sets out).
MIN_POINTS: int = 6
#: Inlier threshold (px) of OpenCV's RANSAC PnP, the baseline row and the start of every other row.
RANSAC_PX: float = 8.0
#: Student-t degrees of freedom the robust rows are fitted over (``inf``: no reweighting).
NUS: tuple[float, ...] = (0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, float("inf"))


@dataclass(frozen=True)
class Problems:
    """Padded perspective-n-point problems of one camera: ``S`` problems of at most ``M`` keypoints each.

    Attributes:
        points: Known 3D joints, shape ``(S, M, 3)``.
        pixels: Predicted 2D keypoints, shape ``(S, M, 2)``.
        covariance: Rescaled pixel covariances, shape ``(S, M, 2, 2)``.
        confidence: Per-keypoint findable probability, shape ``(S, M)``.
        area: Box area of each keypoint's person (any positive unit), shape ``(S, M)``.
        joint: Joint index of each keypoint, shape ``(S, M)``.
        used: Which slots hold a keypoint, shape ``(S, M)``.
        frame: First annotated frame of each window, shape ``(S,)``, even when that frame has no detection.
    """

    points: NDArray[np.float64]
    pixels: NDArray[np.float64]
    covariance: NDArray[np.float64]
    confidence: NDArray[np.float64]
    area: NDArray[np.float64]
    joint: NDArray[np.int64]
    used: NDArray[np.bool_]
    frame: NDArray[np.int64]

    def __len__(self) -> int:
        return len(self.frame)


def pad_problems(
    rows: list[dict[str, NDArray[Any]]],
    frames: list[int],
) -> Problems:
    """Stack variable-length problems into a :class:`Problems` with zero padding.

    Args:
        rows: One dict per problem with keys ``points`` ``(m, 3)``, ``pixels`` ``(m, 2)``, ``covariance``
            ``(m, 2, 2)``, ``confidence`` ``(m,)``, ``area`` ``(m,)`` and ``joint`` ``(m,)``.
        frames: First annotated frame of each problem.

    Returns:
        The padded problems.

    Raises:
        ValueError: If ``rows`` is empty.

    Examples:
        >>> import numpy as np
        >>> row = {"points": np.zeros((2, 3)), "pixels": np.zeros((2, 2)), "covariance": np.ones((2, 2, 2)),
        ...        "confidence": np.ones(2), "area": np.ones(2), "joint": np.arange(2)}
        >>> problems = pad_problems([row, {**row, "points": np.zeros((1, 3)), "pixels": np.zeros((1, 2)),
        ...                                "covariance": np.ones((1, 2, 2)), "confidence": np.ones(1),
        ...                                "area": np.ones(1), "joint": np.zeros(1, dtype=int)}], [0, 12])
        >>> problems.points.shape, problems.used.sum(1).tolist()
        ((2, 2, 3), [2, 1])
    """
    if not rows:
        raise ValueError("no problems to pad: every problem had fewer keypoints than the minimum")
    longest = max(len(row["joint"]) for row in rows)

    def pad(key: str, dtype: type = np.float64) -> NDArray[Any]:
        sample = rows[0][key]
        out: NDArray[Any] = np.zeros((len(rows), longest) + sample.shape[1:], dtype=dtype)
        for s, row in enumerate(rows):
            out[s, : len(row[key])] = row[key]
        return out

    used = np.zeros((len(rows), longest), dtype=bool)
    for s, row in enumerate(rows):
        used[s, : len(row["joint"])] = True
    covariance = pad("covariance")
    covariance[~used] = np.eye(2)
    return Problems(
        points=pad("points"),
        pixels=pad("pixels"),
        covariance=covariance,
        confidence=pad("confidence"),
        area=pad("area"),
        joint=pad("joint", np.int64),
        used=used,
        frame=np.asarray(frames, dtype=np.int64),
    )


def _skew(v: NDArray[np.float64]) -> NDArray[np.float64]:
    """Cross-product matrices ``(..., 3, 3)`` of vectors ``(..., 3)``."""
    out = np.zeros(v.shape + (3,))
    out[..., 0, 1], out[..., 0, 2], out[..., 1, 2] = -v[..., 2], v[..., 1], -v[..., 0]
    return out - np.swapaxes(out, -1, -2)


def rotation(omega: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return rotation matrices for rotation vectors (Rodrigues).

    Args:
        omega: Rotation vectors, shape ``(..., 3)``.

    Returns:
        Rotation matrices, shape ``(..., 3, 3)``.

    Examples:
        >>> import numpy as np
        >>> np.round(rotation(np.array([0.0, 0.0, np.pi / 2])), 6)
        array([[ 0., -1.,  0.],
               [ 1.,  0.,  0.],
               [ 0.,  0.,  1.]])
    """
    theta = np.linalg.norm(omega, axis=-1)[..., None, None]
    k = _skew(omega / np.where(theta[..., 0] > 1e-12, theta[..., 0], 1.0))
    return np.asarray(np.eye(3) + np.sin(theta) * k + (1 - np.cos(theta)) * k @ k, dtype=np.float64)


def _residuals(
    R: NDArray[np.float64], t: NDArray[np.float64], points: NDArray[np.float64], xn: NDArray[np.float64]
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Reprojection residual ``(S, M, 2)``, its Jacobian ``(S, M, 2, 6)`` in (rotation, translation) and depth."""
    rotated = np.einsum("sij,smj->smi", R, points)
    cam = rotated + t[:, None]
    depth = cam[..., 2]
    safe = np.where(np.abs(depth) > 1e-9, depth, 1e-9)
    u = cam[..., :2] / safe[..., None]
    du = np.zeros(u.shape + (3,))
    du[..., 0, 0] = du[..., 1, 1] = 1 / safe
    du[..., :, 2] = -u / safe[..., None]
    dcam = np.concatenate([-_skew(rotated), np.broadcast_to(np.eye(3), rotated.shape + (3,))], -1)
    return u - xn, du @ dcam, depth


def _cost(residual: NDArray[np.float64], depth: NDArray[np.float64], precision: NDArray[np.float64]) -> NDArray[Any]:
    """Weighted reprojection cost per problem, infinite when a used point lies behind the camera."""
    used = np.abs(precision).sum((-1, -2)) > 0
    distance = np.einsum("smi,smij,smj->sm", residual, precision, residual)
    return np.where((used & (depth <= 0)).any(1), np.inf, distance.sum(1))


def solve(
    points: NDArray[np.float64],
    xn: NDArray[np.float64],
    precision: NDArray[np.float64],
    R: NDArray[np.float64],
    t: NDArray[np.float64],
    iterations: int = 30,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Minimize ``sum r^T W r`` over each problem's camera pose by Levenberg-Marquardt.

    Args:
        points: Known 3D joints, shape ``(S, M, 3)``.
        xn: Observations in undistorted normalized coordinates, shape ``(S, M, 2)``.
        precision: Inverse covariances in the same coordinates, shape ``(S, M, 2, 2)``; zero marks an unused slot.
        R: Starting rotations, shape ``(S, 3, 3)``.
        t: Starting translations, shape ``(S, 3)``.
        iterations: Levenberg-Marquardt iterations.

    Returns:
        ``(R, t)``. A problem keeps its starting pose when no step lowers its cost.

    Examples:
        >>> import numpy as np
        >>> rng = np.random.default_rng(0)
        >>> X = rng.normal(size=(1, 8, 3)); t0 = np.array([[0.0, 0.0, 6.0]])
        >>> xn = (X + t0[:, None])[..., :2] / (X + t0[:, None])[..., 2:3]
        >>> R, t = solve(X, xn, np.broadcast_to(np.eye(2), (1, 8, 2, 2)).copy(), rotation(np.array([[0.05, 0, 0]])),
        ...              t0 + 0.1)
        >>> bool(np.abs(t - t0).max() < 1e-6)
        True
    """
    R, t = R.copy(), t.copy()
    residual, jac, depth = _residuals(R, t, points, xn)
    cost = _cost(residual, depth, precision)
    damping: NDArray[np.float64] = np.full(len(R), 1e-3)
    for _ in range(iterations):
        weighted = np.swapaxes(jac, -1, -2) @ precision
        hessian = (weighted @ jac).sum(1)
        gradient = (weighted @ residual[..., None]).sum(1)[..., 0]
        diagonal = np.einsum("sii->si", hessian)
        damped = hessian + (damping[:, None] * diagonal + 1e-12)[..., None] * np.eye(6)
        step = -np.linalg.solve(damped, gradient[..., None])[..., 0]
        R_new, t_new = rotation(step[:, :3]) @ R, t + step[:, 3:]
        new_residual, new_jac, new_depth = _residuals(R_new, t_new, points, xn)
        new_cost = _cost(new_residual, new_depth, precision)
        better = new_cost < cost
        R[better], t[better], cost[better] = R_new[better], t_new[better], new_cost[better]
        residual[better], jac[better] = new_residual[better], new_jac[better]
        damping = np.clip(np.where(better, damping / 10, damping * 10), 1e-12, 1e8)
    return R, t


def robust(
    points: NDArray[np.float64],
    xn: NDArray[np.float64],
    precision: NDArray[np.float64],
    R: NDArray[np.float64],
    t: NDArray[np.float64],
    nu: float,
    iterations: int = 5,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Fit the pose under a Student-t reprojection model by iteratively reweighted least squares.

    Each keypoint's precision is multiplied by ``(nu + 2) / (nu + d^2 / scale)``, with ``d^2`` its squared Mahalanobis
    distance and ``scale`` the problem's median ``d^2`` over :data:`CHI2_MEDIAN`: a soft gate, far keypoints lose
    weight smoothly instead of being dropped. ``nu = inf`` is the plain fit.

    Args:
        points: Known 3D joints, shape ``(S, M, 3)``.
        xn: Observations in undistorted normalized coordinates, shape ``(S, M, 2)``.
        precision: Inverse covariances, shape ``(S, M, 2, 2)``; zero marks an unused slot.
        R: Starting rotations, shape ``(S, 3, 3)``.
        t: Starting translations, shape ``(S, 3)``.
        nu: Student-t degrees of freedom.
        iterations: Reweighting rounds.

    Returns:
        ``(R, t)``.
    """
    if not np.isfinite(nu):
        return R, t
    used = np.abs(precision).sum((-1, -2)) > 0
    for _ in range(iterations):
        residual = _residuals(R, t, points, xn)[0]
        distance = np.einsum("smi,smij,smj->sm", residual, precision, residual)
        scale = np.nanmedian(np.where(used, distance, np.nan), 1)[:, None] / CHI2_MEDIAN
        weight = (nu + 2) / (nu + distance / np.clip(scale, 1e-12, None))
        R, t = solve(points, xn, precision * weight[..., None, None], R, t)
    return R, t


def ransac(
    points: list[NDArray[np.float64]], pixels: list[NDArray[np.float64]], camera: Camera
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Run OpenCV's RANSAC perspective-n-point per problem: the standard pipeline.

    EPnP on minimal sets, then Levenberg-Marquardt refinement on the inliers; a problem without consensus falls back
    to EPnP on all its points. ``cv2`` is imported here because it is an optional dependency.

    Args:
        points: Known 3D joints, one ``(m, 3)`` array per problem.
        pixels: Predicted keypoints, one ``(m, 2)`` array per problem.
        camera: Camera whose intrinsics and distortion OpenCV uses.

    Returns:
        ``(R, t)`` with shapes ``(S, 3, 3)`` and ``(S, 3)``.

    Examples:
        >>> import numpy as np
        >>> rng = np.random.default_rng(0)
        >>> camera = Camera(K=np.diag([500.0, 500.0, 1.0]) + np.array([[0, 0, 320], [0, 0, 240], [0, 0, 0]]),
        ...                 dist=np.zeros(5), R=np.eye(3), t=np.array([0.0, 0.0, 5.0]))
        >>> X = rng.normal(size=(12, 3))
        >>> R, t = ransac([X], [camera.project(X)], camera)
        >>> bool(np.abs(t[0] - camera.t).max() < 1e-3)
        True
    """
    import cv2

    R, t = np.empty((len(points), 3, 3)), np.empty((len(points), 3))
    for s, (X, x) in enumerate(zip(points, pixels)):
        cv2.setRNGSeed(s)
        found, rvec, tvec, inliers = cv2.solvePnPRansac(
            X,
            x,
            camera.K,
            camera.dist,
            iterationsCount=200,
            reprojectionError=RANSAC_PX,
            flags=cv2.SOLVEPNP_EPNP,
        )
        if found and inliers is not None and len(inliers) >= 4:
            rvec, tvec = cv2.solvePnPRefineLM(X[inliers[:, 0]], x[inliers[:, 0]], camera.K, camera.dist, rvec, tvec)
        else:
            _, rvec, tvec = cv2.solvePnP(X, x, camera.K, camera.dist, flags=cv2.SOLVEPNP_EPNP)
        R[s], t[s] = cv2.Rodrigues(rvec)[0], tvec.reshape(3)
    return R, t


def pose_errors(
    R: NDArray[np.float64], t: NDArray[np.float64], camera: Camera
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return rotation error (degrees) and camera-centre error (world units) against a reference camera.

    Args:
        R: Estimated rotations, shape ``(S, 3, 3)``.
        t: Estimated translations, shape ``(S, 3)``.
        camera: The reference camera.

    Returns:
        ``(rotation_error, centre_error)``, each of shape ``(S,)``.

    Examples:
        >>> import numpy as np
        >>> camera = Camera(K=np.eye(3), dist=np.zeros(5), R=np.eye(3), t=np.array([0.0, 0.0, 2.0]))
        >>> [v.tolist() for v in pose_errors(np.eye(3)[None], np.array([[0.0, 0.0, 3.0]]), camera)]
        [[0.0], [1.0]]
    """
    cosine = (np.trace(R @ camera.R.T, axis1=-2, axis2=-1) - 1) / 2
    centre = -np.einsum("sji,sj->si", R, t)
    return (
        np.degrees(np.arccos(np.clip(cosine, -1, 1))),
        np.linalg.norm(centre - camera.centre, axis=-1),
    )


def _precision(problems: Problems, camera: Camera, xn: NDArray[np.float64], weighting: str, seed: int) -> NDArray[Any]:
    """Normalized-coordinate precision ``(S, M, 2, 2)`` of one weighting row, zero on unused slots."""
    flat = problems.used.reshape(-1)
    cov = pixel_covariance(
        weighting,
        problems.covariance.reshape(-1, 2, 2)[flat],
        problems.confidence.reshape(-1)[flat],
        problems.area.reshape(-1)[flat],
        problems.joint.reshape(-1)[flat],
        seed,
    )
    precision = np.zeros_like(problems.covariance.reshape(-1, 2, 2))
    precision[flat] = normalized_precision(cov, xn.reshape(-1, 2)[flat], camera)
    return precision.reshape(problems.covariance.shape)


def fit_nu(
    problems: Problems,
    camera: Camera,
    start: tuple[NDArray[np.float64], NDArray[np.float64]],
    weighting: str,
    nus: tuple[float, ...] = NUS,
    seed: int = 0,
) -> float:
    """Pick the Student-t degrees of freedom of one weighting by held-out camera-centre error.

    Args:
        problems: Problems held out from the evaluation.
        camera: The reference camera.
        start: Starting ``(R, t)`` of every problem, normally from :func:`ransac`.
        weighting: One of :data:`WEIGHTINGS`.
        nus: Candidate degrees of freedom.
        seed: Seed of the ``permuted`` shuffle.

    Returns:
        The candidate with the lowest mean log10 camera-centre error.
    """
    xn = camera.undistort(problems.pixels)
    precision = _precision(problems, camera, xn, weighting, seed)
    base = solve(problems.points, xn, precision, *start)
    scores = {
        nu: float(
            np.mean(
                np.log10(
                    np.clip(pose_errors(*robust(problems.points, xn, precision, *base, nu), camera)[1], 1e-6, None)
                )
            )
        )
        for nu in nus
    }
    return min(scores, key=scores.__getitem__)


def pose_ladder(
    problems: Problems,
    camera: Camera,
    nus: dict[str, float] | None = None,
    confident: float = 0.5,
    seed: int = 0,
) -> dict[str, dict[str, NDArray[np.float64]]]:
    """Solve every problem with every row of the ladder and return the errors.

    Rows: ``ransac`` (OpenCV on all keypoints, the standard pipeline and the start of the rest),
    ``ransac+confident`` (the same on keypoints whose findable probability is at least ``confident``, the standard made
    fair for a model with a per-keypoint confidence), each of :data:`WEIGHTINGS`, and ``<weighting>+robust`` for every
    weighting in ``nus``.

    Args:
        problems: The problems of one camera.
        camera: The reference camera, for intrinsics and for the errors.
        nus: Student-t degrees of freedom per weighting, fitted on held-out problems with :func:`fit_nu`.
        confident: Findable-probability cut of the ``ransac+confident`` row.
        seed: Seed of the ``permuted`` shuffle.

    Returns:
        ``{"rotation": {row: (S,)}, "centre": {row: (S,)}}`` in degrees and world units.
    """
    xn = camera.undistort(problems.pixels)
    start = ransac(
        [problems.points[s, u] for s, u in enumerate(problems.used)],
        [problems.pixels[s, u] for s, u in enumerate(problems.used)],
        camera,
    )
    poses = {"ransac": start}
    keep = problems.used & (problems.confidence >= confident)
    keep = np.where((keep.sum(1) >= MIN_POINTS)[:, None], keep, problems.used)
    poses["ransac+confident"] = ransac(
        [problems.points[s, k] for s, k in enumerate(keep)], [problems.pixels[s, k] for s, k in enumerate(keep)], camera
    )
    for weighting in WEIGHTINGS:
        precision = _precision(problems, camera, xn, weighting, seed)
        poses[weighting] = solve(problems.points, xn, precision, *start)
        if nus and weighting in nus:
            poses[f"{weighting}+robust"] = robust(problems.points, xn, precision, *poses[weighting], nus[weighting])
    errors = {name: pose_errors(*pose, camera) for name, pose in poses.items()}
    return {
        "rotation": {name: err[0] for name, err in errors.items()},
        "centre": {name: err[1] for name, err in errors.items()},
    }
