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
import time
from collections.abc import Iterator
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from zipfile import BadZipFile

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
    calibration = {(entry["panel"], entry["node"]): entry for entry in json.loads(Path(path).read_text())["cameras"]}
    return [
        Camera(
            intrinsics=np.array(calibration[key]["K"], float),
            distortion=np.array(calibration[key]["distCoef"], float),
            rotation=np.array(calibration[key]["R"], float),
            translation=np.array(calibration[key]["t"], float).reshape(3) * 10,
        )
        for key in cameras
    ]


def load_frames(pose_dir: str | Path, interval: int = INTERVAL, *, include_empty: bool = False) -> list[dict[str, Any]]:
    """Read the annotated bodies of every ``interval``-th frame, COCO-17 joints in millimetres.

    Args:
        pose_dir: The ``hdPose3d_stage1_coco19`` folder.
        interval: Keep every ``interval``-th file in sorted order.
        include_empty: Keep sampled frames without eligible bodies to preserve the annotated timeline.

    Returns:
        One dict per retained frame: ``frame`` (the frame number), ``joints`` ``(B, 17, 3)``, ``valid``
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
        bodies = [(identity, joints) for identity, joints in bodies if joints[ROOT, 3] > CONFIDENCE]
        if not bodies and not include_empty:
            continue
        joint_count = len(COCO19_TO_COCO17)
        stacked = (
            np.stack([joints for _, joints in bodies])[:, list(COCO19_TO_COCO17)]
            if bodies
            else np.empty((0, joint_count, 4))
        )
        frames.append(
            {
                "frame": np.int64(path.stem.split("_")[-1]),
                "joints": stacked[..., :3] * 10,
                "valid": stacked[..., 3] > CONFIDENCE,
                "ids": np.array([identity for identity, _ in bodies], int),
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
    pairs, used_detected, used_reference = [], set(), set()
    for flat in np.argsort(-iou, axis=None):
        detection, target = divmod(int(flat), iou.shape[1])
        if iou[detection, target] < min_iou:
            break
        if detection in used_detected or target in used_reference:
            continue
        pairs.append((detection, target))
        used_detected.add(detection)
        used_reference.add(target)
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
    out: dict[str, list[NDArray[Any]]] = {
        key: [] for key in ("frame", "xy", "confidence", "covariance", "box", "score")
    }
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
    if not out["frame"]:
        raise ValueError(f"no detections in requested frames of {video}")
    return {key: np.concatenate(value) for key, value in out.items()}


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
        for detection, target in match_boxes(detections["box"][rows], reference[in_view], min_iou):
            body = np.flatnonzero(in_view)[target]
            valid = frame["valid"][body] & np.isfinite(covariance[detection]).all(axis=(-2, -1))
            joint = np.flatnonzero(valid)
            grouped.setdefault(position // window, []).append(
                {
                    "points": frame["joints"][body][valid],
                    "pixels": detections["xy"][rows[detection]][valid],
                    "covariance": covariance[detection][valid],
                    "confidence": detections["confidence"][rows[detection]][valid],
                    "area": np.full(len(joint), area[detection]),
                    "joint": joint,
                    "frame": frame["frame"],
                }
            )
    rows_out, firsts = [], []
    for group in sorted(grouped):
        people = grouped[group]
        keys = ("points", "pixels", "covariance", "confidence", "area", "joint")
        merged = {key: np.concatenate([person[key] for person in people]) for key in keys}
        if len(merged["joint"]) >= min_points:
            rows_out.append(merged)
            firsts.append(int(frames[group * window]["frame"]))
    return pad_problems(rows_out, firsts)


def cached_detections(
    model: Any,
    videos: str | Path,
    cache: str | Path,
    frames: list[dict[str, NDArray[Any]]],
    cameras: tuple[tuple[int, int], ...] = CAMERAS,
    *,
    model_cache_key: str,
) -> list[dict[str, NDArray[Any]]]:
    """Reuse per-camera predictions when the model, video and frame selection match.

    Args:
        model: Passed to :func:`predict_people`.
        videos: Folder of the HD videos.
        cache: Folder of the per-camera archives.
        frames: Annotated frames to predict in order.
        cameras: Cameras to read, in result order.
        model_cache_key: Identity of the effective checkpoint, inference configuration and software.

    Returns:
        One dictionary of prediction arrays per camera.
    """
    if not model_cache_key:
        raise ValueError("The prediction cache requires a model identity.")
    cache = Path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    frame_ids = [int(frame["frame"]) for frame in frames]
    out = []
    for camera in cameras:
        source = Path(videos) / video_name(camera)
        video = source.resolve(strict=True)
        status = video.stat()
        key = json.dumps(
            [model_cache_key, str(video), status.st_size, status.st_mtime_ns, status.st_ctime_ns, frame_ids]
        )
        path = cache / f"{source.stem}.npz"
        try:
            with np.load(path) as arrays:
                if "_cache_key" in arrays and arrays["_cache_key"].item() == key:
                    out.append({name: arrays[name] for name in arrays.files if name != "_cache_key"})
                    continue
        except (OSError, EOFError, ValueError, BadZipFile) as error:
            if not isinstance(error, FileNotFoundError):
                logger.warning("Rebuilding unreadable prediction cache for camera %s: %s", camera, error)
        start = time.monotonic()
        found = predict_people(model, video, frame_ids)
        # Keep the existing archive readable until the replacement has been fully written and closed.
        with TemporaryDirectory(dir=cache) as temporary:
            pending = Path(temporary) / path.name
            np.savez(pending, _cache_key=key, **found)  # type: ignore[arg-type]  # the stub reads a keyword as allow_pickle
            pending.replace(path)
        logger.info("camera %s: %d detections in %.0f s", camera, len(found["frame"]), time.monotonic() - start)
        out.append(found)
    return out


def build_observations(
    frames: list[dict[str, NDArray[Any]]],
    cameras: list[Camera],
    detections: list[dict[str, NDArray[Any]]],
    min_iou: float = 0.4,
) -> Observations:
    """Pair detected people with ground-truth bodies in every view and stack the (person, joint) correspondences.

    The pairing is the oracle association of :func:`build_problems`, made per view. A row is a joint with a valid 3D
    ground truth that at least two views predicted. A keypoint counts as seen only when its pixels, confidence and
    covariance are finite.

    Args:
        frames: Output of :func:`load_frames`.
        cameras: The rig, one camera per view.
        detections: Output of :func:`predict_people` per view, in the order of ``cameras``.
        min_iou: Smallest box overlap of a pairing.

    Returns:
        The correspondences of all frames, in frame order.
    """
    if not frames:
        raise ValueError("Rig observations require at least one annotated frame.")
    if len(cameras) != len(detections):
        raise ValueError("Provide one detection entry per camera.")
    views = len(cameras)
    parts: list[dict[str, NDArray[Any]]] = []
    for frame in frames:
        bodies, joints = frame["valid"].shape
        pixels = np.zeros((bodies, joints, views, 2))
        confidence = np.zeros((bodies, joints, views))
        area = np.zeros((bodies, joints, views))
        covariance = np.zeros((bodies, joints, views, 2, 2))
        seen = np.zeros((bodies, joints, views), bool)
        for view, (camera, detected) in enumerate(zip(cameras, detections)):
            rows = np.flatnonzero(detected["frame"] == frame["frame"])
            boxes = detected["box"][rows]
            reference, in_view = gt_boxes(frame["joints"], frame["valid"], camera)
            rescaled = rescale_covariance(detected["covariance"][rows], boxes, IMAGE_SIZE)
            for detection, target in match_boxes(boxes, reference[in_view], min_iou):
                body = int(np.flatnonzero(in_view)[target])
                predicted_xy = detected["xy"][rows[detection]]
                predicted_confidence = detected["confidence"][rows[detection]]
                valid = (
                    frame["valid"][body]
                    & np.isfinite(predicted_xy).all(axis=-1)
                    & np.isfinite(predicted_confidence)
                    & np.isfinite(rescaled[detection]).all(axis=(-2, -1))
                )
                pixels[body, valid, view] = predicted_xy[valid]
                covariance[body, valid, view] = rescaled[detection][valid]
                confidence[body, valid, view] = predicted_confidence[valid]
                area[body, valid, view] = (boxes[detection, 2] - boxes[detection, 0]) * (
                    boxes[detection, 3] - boxes[detection, 1]
                )
                seen[body, valid, view] = True
        keep = frame["valid"] & (seen.sum(-1) >= 2)
        body_index, joint_index = np.nonzero(keep)
        parts.append(
            {
                "xy": pixels[keep],
                "covariance": covariance[keep],
                "confidence": confidence[keep],
                "area": area[keep],
                "mask": seen[keep],
                "joint": joint_index,
                "points": frame["joints"][body_index, joint_index],
                "frame": np.full(len(joint_index), frame["frame"]),
            }
        )
    return Observations(**{key: np.concatenate([part[key] for part in parts]) for key in parts[0]})
