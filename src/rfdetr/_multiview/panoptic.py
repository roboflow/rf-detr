# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""CMU Panoptic Studio readers and the people-to-3D association the camera cookbooks use.

Follows VoxelPose's Panoptic protocol (calibration JSON, the ``hdPose3d_stage1_coco19`` bodies, every 12th annotated
frame, bodies whose mid-hip confidence exceeds 0.1, joints above 0.1 counted as ground truth). Centimetres become
millimetres. Frame ``n`` of the shared-CRF20 HD video of a camera is the 3D annotation ``body3DScene_n``.
"""

from __future__ import annotations

import json
import subprocess
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from rfdetr._multiview.common import Camera, rescale_covariance
from rfdetr._multiview.pnp import MIN_POINTS, Problems, pad_problems
from rfdetr._multiview.selfcal import Observations
from rfdetr.utilities.logger import get_logger

__doctest_requires__ = {"read_frames": ["cv2"]}

logger = get_logger()

#: HD cameras (panel, node) of VoxelPose's Panoptic protocol.
CAMERAS: tuple[tuple[int, int], ...] = ((0, 12), (0, 6), (0, 23), (0, 13), (0, 3))
#: Every ``INTERVAL``-th annotated frame is used.
INTERVAL: int = 12
#: COCO-17 order (nose, eyes, ears, shoulders, elbows, wrists, hips, knees, ankles; left before right) as Panoptic
#: COCO-19 indices (0 neck, 1 nose, 2 mid-hip, 3-8 left arm and leg, 9-14 right, 15-18 eyes and ears).
COCO19_TO_COCO17: tuple[int, ...] = (1, 15, 17, 16, 18, 3, 9, 4, 10, 5, 11, 6, 12, 7, 13, 8, 14)
ROOT: int = 2
CONFIDENCE: float = 0.1
#: Image size ``(width, height)`` of the HD videos.
IMAGE_SIZE: tuple[int, int] = (1920, 1080)


def video_name(camera: tuple[int, int]) -> str:
    """Return the file name of a camera's HD video.

    Examples:
        >>> video_name((0, 3))
        'hd_00_03.mp4'
    """
    return "hd_{:02d}_{:02d}.mp4".format(*camera)


def load_cameras(path: str | Path, cameras: tuple[tuple[int, int], ...] = CAMERAS) -> list[Camera]:
    """Read a Panoptic calibration file into millimetre :class:`Camera` objects.

    Args:
        path: ``calibration_<sequence>.json``.
        cameras: ``(panel, node)`` of each wanted camera.

    Returns:
        One camera per entry of ``cameras``, in that order.
    """
    calibration = {(c["panel"], c["node"]): c for c in json.loads(Path(path).read_text())["cameras"]}
    return [
        Camera(
            K=np.array(calibration[key]["K"], float),
            dist=np.array(calibration[key]["distCoef"], float),
            R=np.array(calibration[key]["R"], float),
            t=np.array(calibration[key]["t"], float).reshape(3) * 10,
        )
        for key in cameras
    ]


def load_frames(pose_dir: str | Path, interval: int = INTERVAL) -> list[dict[str, Any]]:
    """Read the annotated bodies of every ``interval``-th frame, COCO-17 joints in millimetres.

    Args:
        pose_dir: The ``hdPose3d_stage1_coco19`` folder.
        interval: Keep every ``interval``-th file in sorted order.

    Returns:
        One dict per frame with bodies: ``frame`` (the frame number), ``joints`` ``(B, 17, 3)``, ``valid``
        ``(B, 17)`` and ``ids`` ``(B,)``.
    """
    frames = []
    for index, path in enumerate(sorted(Path(pose_dir).glob("body3DScene_*.json"))):
        if index % interval:
            continue
        bodies = [
            (body["id"], np.array(body["joints19"], float).reshape(-1, 4))
            for body in json.loads(path.read_text())["bodies"]
        ]
        bodies = [(i, b) for i, b in bodies if b[ROOT, 3] > CONFIDENCE]
        if bodies:
            stacked = np.stack([b for _, b in bodies])[:, list(COCO19_TO_COCO17)]
            frames.append(
                {
                    "frame": np.int64(path.stem.split("_")[-1]),
                    "joints": stacked[..., :3] * 10,
                    "valid": stacked[..., 3] > CONFIDENCE,
                    "ids": np.array([i for i, _ in bodies], int),
                }
            )
    return frames


def gt_boxes(
    joints: NDArray[np.float64],
    valid: NDArray[np.bool_],
    camera: Camera,
    min_joints: int = 4,
    margin: float = 0.1,
) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
    """Return person boxes from the projected valid joints and whether each person is in view.

    The box is the extent of the projected joints widened by ``margin`` on each side and clipped to the image.

    Args:
        joints: Joints in millimetres, shape ``(B, J, 3)``.
        valid: Valid-joint mask, shape ``(B, J)``.
        camera: The camera to project into.
        min_joints: A person is in view when at least this many valid joints project inside the image.
        margin: Fraction of the extent added on each side.

    Returns:
        ``(boxes, in_view)`` with shapes ``(B, 4)`` (``xyxy``) and ``(B,)``.
    """
    width, height = IMAGE_SIZE
    pixels = camera.project(joints)
    inside = (
        valid & (pixels[..., 0] >= 0) & (pixels[..., 0] < width) & (pixels[..., 1] >= 0) & (pixels[..., 1] < height)
    )
    boxes = np.zeros((len(joints), 4))
    for body, keep in enumerate(inside):
        if keep.any():
            low, high = pixels[body, keep].min(0), pixels[body, keep].max(0)
            pad = margin * (high - low)
            boxes[body] = np.clip(np.concatenate([low - pad, high + pad]), 0, [width - 1, height - 1] * 2)
    return boxes, inside.sum(1) >= min_joints


def box_iou(first: NDArray[np.float64], second: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return the pairwise IoU of two ``xyxy`` box sets, shape ``(len(first), len(second))``.

    Examples:
        >>> import numpy as np
        >>> box_iou(np.array([[0.0, 0, 2, 2]]), np.array([[1.0, 1, 3, 3]]))
        array([[0.14285714]])
    """
    low = np.maximum(first[:, None, :2], second[None, :, :2])
    high = np.minimum(first[:, None, 2:], second[None, :, 2:])
    inter = np.clip(high - low, 0, None).prod(-1)
    size_first = (first[:, 2] - first[:, 0]) * (first[:, 3] - first[:, 1])
    size_second = (second[:, 2] - second[:, 0]) * (second[:, 3] - second[:, 1])
    return np.asarray(inter / (size_first[:, None] + size_second[None] - inter + 1e-9), dtype=np.float64)


def match_boxes(
    detected: NDArray[np.float64], reference: NDArray[np.float64], min_iou: float = 0.4
) -> list[tuple[int, int]]:
    """Greedily pair detections with reference boxes by descending IoU.

    Association by box overlap does not look at keypoints, so it does not depend on how good the keypoints or their
    uncertainties are.

    Args:
        detected: Detected boxes, shape ``(D, 4)``.
        reference: Reference boxes, shape ``(R, 4)``.
        min_iou: Smallest overlap that still counts as the same person.

    Returns:
        ``(detection index, reference index)`` pairs, each index used once.

    Examples:
        >>> import numpy as np
        >>> boxes = np.array([[0.0, 0, 2, 2], [10, 10, 12, 12]])
        >>> match_boxes(boxes + 0.1, boxes)
        [(0, 0), (1, 1)]
    """
    if not len(detected) or not len(reference):
        return []
    iou = box_iou(detected, reference)
    pairs, used_d, used_r = [], set(), set()
    for flat in np.argsort(-iou, axis=None):
        d, r = divmod(int(flat), iou.shape[1])
        if iou[d, r] < min_iou:
            break
        if d in used_d or r in used_r:
            continue
        pairs.append((d, r))
        used_d.add(d)
        used_r.add(r)
    return sorted(pairs)


def read_frames(video: str | Path, wanted: list[int]) -> Iterator[tuple[int, NDArray[np.uint8]]]:
    """Yield ``(frame index, RGB image)`` for the wanted frame indices, decoding the video once in order.

    ``cv2`` is imported here because it is an optional dependency.

    Args:
        video: Path of the video.
        wanted: Frame indices to decode.

    Yields:
        The index and the RGB image of each wanted frame, in increasing index order.

    Raises:
        ValueError: If the video ends before a wanted frame.
    """
    import cv2

    capture = cv2.VideoCapture(str(video))
    try:
        if not capture.isOpened():
            raise ValueError(f"cannot open {video}")
        wanted = sorted(set(wanted))
        index, position = 0, 0
        while position < len(wanted):
            if not capture.grab():
                raise ValueError(f"{video} ends at frame {index}, before frame {wanted[position]}")
            if index == wanted[position]:
                yield index, np.asarray(cv2.cvtColor(capture.retrieve()[1], cv2.COLOR_BGR2RGB), dtype=np.uint8)
                position += 1
            index += 1
    finally:
        capture.release()


def predict_people(
    model: Any, video: str | Path, frame_numbers: list[int], batch: int = 8, threshold: float = 0.1
) -> dict[str, NDArray[Any]]:
    """Run an RF-DETR keypoint model over the wanted frames of a video and stack every detection.

    The threshold is low on purpose: ``detection_confidence`` already contains the keypoint uncertainty, so a normal
    threshold would remove uncertain people before any row of an ablation sees them.

    Args:
        model: An ``RFDETRKeypointPreview`` or any object whose ``predict`` takes a list of RGB images and returns one
            ``supervision.KeyPoints`` per image.
        video: Path of the video.
        frame_numbers: Frame indices to predict.
        batch: Images per ``predict`` call.
        threshold: Detection confidence threshold.

    Returns:
        Arrays over all detections: ``frame`` ``(D,)``, ``xy`` ``(D, K, 2)``, ``confidence`` ``(D, K)``,
        ``covariance`` ``(D, K, 2, 2)`` (RF-DETR's per-unit-area covariance), ``box`` ``(D, 4)`` and ``score`` ``(D,)``.
    """
    out: dict[str, list[NDArray[Any]]] = {k: [] for k in ("frame", "xy", "confidence", "covariance", "box", "score")}
    pending: list[tuple[int, NDArray[Any]]] = []

    def flush() -> None:
        results = model.predict([image for _, image in pending], threshold=threshold)
        for (number, _), key_points in zip(pending, results if isinstance(results, list) else [results]):
            if not len(key_points):
                continue
            out["frame"].append(np.full(len(key_points), number))
            out["xy"].append(key_points.xy)
            out["confidence"].append(key_points.keypoint_confidence)
            out["covariance"].append(key_points.data["covariance"])
            out["box"].append(key_points.data["xyxy"])
            out["score"].append(key_points.detection_confidence)
        pending.clear()

    for number, image in read_frames(video, frame_numbers):
        pending.append((number, image))
        if len(pending) == batch:
            flush()
    if pending:
        flush()
    return {key: np.concatenate(value) for key, value in out.items()}


def fetch(url: str, target: str | Path) -> Path:
    """Download ``url`` to ``target`` with ``curl``, resuming a partial file and skipping a finished one.

    Args:
        url: Source URL.
        target: Destination file; its parent folder must exist.

    Returns:
        ``target``.

    Examples:
        >>> import tempfile
        >>> folder = Path(tempfile.mkdtemp())
        >>> (folder / "done.txt").write_text("x")
        1
        >>> fetch("http://unused.invalid/done.txt", folder / "done.txt").name  # already there: no download
        'done.txt'
    """
    target = Path(target)
    if target.exists():
        return target
    part = target.with_suffix(target.suffix + ".part")
    subprocess.run(["curl", "-sSfL", "--retry", "5", "-C", "-", "-o", str(part), url], check=True)
    part.rename(target)
    return target


def cached_detections(
    model: Any,
    videos: str | Path,
    cache: str | Path,
    frames: list[dict[str, NDArray[Any]]],
    cameras: tuple[tuple[int, int], ...] = CAMERAS,
) -> list[dict[str, NDArray[Any]]]:
    """Return :func:`predict_people` output for every camera, running the model only for cameras not cached yet.

    Args:
        model: Passed to :func:`predict_people`.
        videos: Folder of the HD videos.
        cache: Folder of the per-camera ``.npz`` files; created when missing.
        frames: Output of :func:`load_frames`; the annotated frames are the ones predicted.
        cameras: Cameras to read, in the order of the result.

    Returns:
        One dictionary of detection arrays per camera.
    """
    cache = Path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    out = []
    for camera in cameras:
        path = cache / f"{video_name(camera)[:-4]}.npz"
        if not path.exists():
            start = time.time()
            found = predict_people(model, Path(videos) / video_name(camera), [int(f["frame"]) for f in frames])
            np.savez(path, **found)  # type: ignore[arg-type]  # the stub reads a keyword as allow_pickle
            logger.info("camera %s: %d detections in %.0f s", camera, len(found["frame"]), time.time() - start)
        out.append(dict(np.load(path)))
    return out


def build_problems(
    frames: list[dict[str, NDArray[Any]]],
    camera: Camera,
    detections: dict[str, NDArray[Any]],
    window: int = 1,
    min_iou: float = 0.4,
    min_points: int = MIN_POINTS,
) -> Problems:
    """Pair detected people with the ground-truth 3D bodies of a camera and pose the problems.

    The pairing uses the ground-truth calibration to project each body and takes the detection with the largest box
    overlap: an oracle association that isolates the weighting of the keypoints from the harder problem of telling
    people apart without a camera. A problem is one camera and ``window`` consecutive annotated frames.

    Args:
        frames: Output of :func:`load_frames`.
        camera: The camera the detections come from.
        detections: Output of :func:`predict_people` for that camera.
        window: Annotated frames pooled into one problem.
        min_iou: Smallest box overlap of a pairing.
        min_points: Fewest keypoints of a problem.

    Returns:
        The problems with at least ``min_points`` keypoints that have a valid 3D joint.
    """
    grouped: dict[int, list[dict[str, NDArray[Any]]]] = {}
    for position, frame in enumerate(frames):
        rows = np.flatnonzero(detections["frame"] == frame["frame"])
        reference, in_view = gt_boxes(frame["joints"], frame["valid"], camera)
        covariance = rescale_covariance(detections["covariance"][rows], detections["box"][rows], IMAGE_SIZE)
        area = (detections["box"][rows, 2] - detections["box"][rows, 0]) * (
            detections["box"][rows, 3] - detections["box"][rows, 1]
        )
        for d, b in match_boxes(detections["box"][rows], reference[in_view], min_iou):
            body = np.flatnonzero(in_view)[b]
            valid = frame["valid"][body]
            joint = np.flatnonzero(valid)
            grouped.setdefault(position // window, []).append(
                {
                    "points": frame["joints"][body][valid],
                    "pixels": detections["xy"][rows[d]][valid],
                    "covariance": covariance[d][valid],
                    "confidence": detections["confidence"][rows[d]][valid],
                    "area": np.full(len(joint), area[d]),
                    "joint": joint,
                    "frame": frame["frame"],
                }
            )
    rows_out, firsts = [], []
    for group in sorted(grouped):
        people = grouped[group]
        keys = ("points", "pixels", "covariance", "confidence", "area", "joint")
        merged = {key: np.concatenate([p[key] for p in people]) for key in keys}
        if len(merged["joint"]) >= min_points:
            rows_out.append(merged)
            firsts.append(int(people[0]["frame"]))
    return pad_problems(rows_out, firsts)


def build_observations(
    frames: list[dict[str, NDArray[Any]]],
    cameras: list[Camera],
    detections: list[dict[str, NDArray[Any]]],
    min_iou: float = 0.4,
) -> Observations:
    """Pair detected people with ground-truth bodies in every view and stack the (person, joint) correspondences.

    The pairing is the oracle association of :func:`build_problems`, made per view. A row is a joint with a valid 3D
    ground truth that at least two views predicted.

    Args:
        frames: Output of :func:`load_frames`.
        cameras: The rig, one camera per view.
        detections: Output of :func:`predict_people` per view, in the order of ``cameras``.
        min_iou: Smallest box overlap of a pairing.

    Returns:
        The correspondences of all frames, in frame order.
    """
    views = len(cameras)
    parts: list[dict[str, NDArray[Any]]] = []
    for frame in frames:
        bodies, joints = frame["valid"].shape
        xy, conf, area = (
            np.zeros((bodies, joints, views, 2)),
            np.zeros((bodies, joints, views)),
            np.zeros((bodies, joints, views)),
        )
        cov, seen = np.zeros((bodies, joints, views, 2, 2)), np.zeros((bodies, joints, views), bool)
        for v, (camera, det) in enumerate(zip(cameras, detections)):
            rows = np.flatnonzero(det["frame"] == frame["frame"])
            box = det["box"][rows]
            reference, in_view = gt_boxes(frame["joints"], frame["valid"], camera)
            scaled = rescale_covariance(det["covariance"][rows], box, IMAGE_SIZE)
            for d, b in match_boxes(box, reference[in_view], min_iou):
                body = int(np.flatnonzero(in_view)[b])
                valid = frame["valid"][body]
                xy[body, valid, v] = det["xy"][rows[d]][valid]
                cov[body, valid, v] = scaled[d][valid]
                conf[body, valid, v] = det["confidence"][rows[d]][valid]
                area[body, valid, v] = (box[d, 2] - box[d, 0]) * (box[d, 3] - box[d, 1])
                seen[body, valid, v] = True
        keep = frame["valid"] & (seen.sum(-1) >= 2)
        body_index, joint_index = np.nonzero(keep)
        parts.append(
            {
                "xy": xy[keep],
                "covariance": cov[keep],
                "confidence": conf[keep],
                "area": area[keep],
                "mask": seen[keep],
                "joint": joint_index,
                "points": frame["joints"][body_index, joint_index],
                "frame": np.full(len(joint_index), frame["frame"]),
            }
        )
    return Observations(**{key: np.concatenate([p[key] for p in parts]) for key in parts[0]})
