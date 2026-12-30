# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
# Copied and modified from LW-DETR (https://github.com/Atten4Vis/LW-DETR)
# Copyright (c) 2024 Baidu. All Rights Reserved.
# ------------------------------------------------------------------------
"""This tool provides performance benchmarks by using ONNX Runtime and TensorRT to run inference on a given model with
the COCO validation set.

It offers reliable measurements of inference latency using ONNX Runtime or TensorRT on the device. For timing any other
callable — one export runtime, one batch size — use :func:`measure_latency` and :func:`measure_memory`, which the export
cookbooks use for every row they report.
"""

import importlib
import json
import os
import os.path as osp
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, Protocol, cast

import torch
from PIL import Image
from torch import Tensor
from tqdm.auto import tqdm

from rfdetr.export._benchmark import BenchmarkResult as BenchmarkResult
from rfdetr.export._benchmark import MemoryResult as MemoryResult
from rfdetr.export._benchmark import _load_coco_ground_truth
from rfdetr.export._benchmark import measure_latency as measure_latency
from rfdetr.export._benchmark import measure_memory as measure_memory
from rfdetr.export._runtime.metadata import METADATA_KEY, ExportMetadata, _sidecar_path, read_metadata
from rfdetr.export._runtime.preprocess import load_upright_rgb
from rfdetr.export._tensorrt.inference import (
    TimeProfiler,
    _load_tensorrt_session,
    _run_tensorrt_session,
    _TensorRTSession,
)
from rfdetr.models.postprocess import PostProcess
from rfdetr.utilities.box_ops import box_cxcywh_to_xyxy as box_cxcywh_to_xyxy
from rfdetr.utilities.logger import get_logger

# The public surface is the timing API only; the LW-DETR CLI helpers below stay importable by name but are not exported.
__all__ = ["BenchmarkResult", "MemoryResult", "measure_latency", "measure_memory"]

logger = get_logger()


class _JsonArgparseCLI(Protocol):
    """Minimal jsonargparse CLI callable interface used by this script."""

    def __call__(self, component: Callable[..., Any]) -> Any:
        """Run jsonargparse CLI for a callable component."""
        ...


def get_image_list(ann_file: str) -> list[dict[str, Any]]:
    with open(ann_file, encoding="utf-8-sig") as fin:
        data = json.load(fin)
    return list(data["images"])


def load_image(file_path: str) -> Image.Image:
    """Load an image file as an RGB image, as ``predict()`` reads a path: upright, with 16-bit grayscale scaled.

    Args:
        file_path: Image file to load.

    Returns:
        The decoded RGB image, closed from its file.
    """
    return load_upright_rgb(file_path)


_DEFAULT_INPUT_SIZE = (640, 640)
_DEFAULT_NUM_QUERIES = 300


def _static_dim(value: Any, fallback: int) -> int:
    """Coerce a tensor-shape entry to a positive int, falling back for dynamic/unknown axes.

    ONNX Runtime and TensorRT report dynamic axes as strings (e.g. ``"height"``), ``None``, or ``-1``. Such values
    cannot drive a fixed preprocessing size, so the caller-supplied *fallback* is used instead.

    Args:
        value: A single entry from a model input/output shape.
        fallback: Value to return when *value* is not a concrete positive integer.

    Returns:
        The integer dimension, or *fallback* for dynamic axes.
    """
    try:
        dim = int(value)
    except (TypeError, ValueError):
        return fallback
    return dim if dim > 0 else fallback


def _ensure_contiguous(image: Tensor, target: dict[str, Any] | None = None) -> tuple[Tensor, dict[str, Any] | None]:
    """Materialize *image* as a contiguous tensor, leaving *target* untouched.

    ``ToImage`` permutes a decoded HWC buffer to CHW without copying, so the pipeline otherwise
    yields a channels_last view. Runtimes that read the input buffer directly rather than honoring
    strides — the ExecuTorch runtime among them — then misread the image and silently return wrong
    predictions, so the copy is forced here where every export inference path picks it up.

    Args:
        image: CHW image tensor, possibly a non-contiguous view.
        target: Optional annotation dict, passed through unchanged.

    Returns:
        Tuple of ``(contiguous_image, target)``.
    """
    return image.contiguous(), target


def infer_transforms(size: tuple[int, int] = _DEFAULT_INPUT_SIZE) -> Any:
    """Build the benchmark preprocessing pipeline for a given model input size.

    Args:
        size: Target ``(height, width)`` the image is resized to before inference. Defaults to
            :data:`_DEFAULT_INPUT_SIZE` for dynamic-axis models where a static size cannot be read.

    Returns:
        A ``torchvision.transforms.v2.Compose`` that tensorizes, resizes, normalizes, and returns
        the image as a contiguous tensor.

    Note:
        Tensorize-then-resize with ``antialias=False`` mirrors ``RFDETR.predict()``'s preprocessing
        (``detr.py``): resizing the PIL image first would apply PIL's adaptive antialias filter and
        benchmark the model on inputs predict() never produces.
    """
    from torchvision.transforms.v2 import Compose, Resize, ToDtype, ToImage

    from rfdetr.datasets.transforms import Normalize

    return Compose(
        [
            ToImage(),
            ToDtype(torch.float32, scale=True),
            Resize(size, antialias=False),
            Normalize(),
            _ensure_contiguous,
        ]
    )


def _selection_limit(path: str | None, output_shape: Sequence[Any], embedded: str | None = None) -> int:
    """Use the artifact's selection cap, falling back to the query axis for legacy exports."""
    if path is not None and _sidecar_path(Path(path)).exists():
        artifact_metadata = read_metadata(path)
        # A session can outlive the file it loaded. The current companion must agree with the session's contract.
        if embedded is not None and ExportMetadata.model_validate_json(embedded) != artifact_metadata:
            raise ValueError("Loaded ONNX session metadata conflicts with the artifact metadata")
        return artifact_metadata.num_select
    if embedded is not None:
        return ExportMetadata.model_validate_json(embedded).num_select
    return _static_dim(output_shape[1] if len(output_shape) > 1 else None, _DEFAULT_NUM_QUERIES)


def _read_companion(path: str) -> ExportMetadata | None:
    """Read the metadata companion of an engine.

    Args:
        path: Engine file path.

    Returns:
        The companion's metadata, or ``None`` when the engine has no companion.

    Raises:
        ValueError: If the companion is malformed or describes other engine bytes.
    """
    return read_metadata(path) if _sidecar_path(Path(path)).exists() else None


def _loaded_engine_limit(model: "_TensorRTSession", path: str, companion: ExportMetadata | None) -> int:
    """Resolve the selection cap of an engine that was just loaded.

    An engine embeds no metadata, so only a companion that reads the same before and after the load is known to
    describe the engine in memory.

    Args:
        model: The loaded engine.
        path: Engine file path.
        companion: What :func:`_read_companion` returned before the load.

    Returns:
        The companion's ``num_select``, or the engine's query count when it was loaded without a companion.

    Raises:
        ValueError: If the companion changed during the load.
    """
    if _read_companion(path) != companion:
        raise ValueError(f"Metadata companion of {path} changed while the engine was loading. Run the benchmark again.")
    if companion is not None:
        return companion.num_select
    return _selection_limit(None, list(model.bindings[model.output_names[0]].shape))


def post_process(
    outputs: Mapping[str, Tensor], target_sizes: Tensor, num_queries: int = _DEFAULT_NUM_QUERIES
) -> list[dict[str, Tensor]]:
    """Decode the selected query/class pairs using native detection postprocessing."""
    results = PostProcess(num_select=num_queries)(
        {"pred_logits": outputs["labels"], "pred_boxes": outputs["dets"]}, target_sizes
    )
    return [{key: result[key] for key in ("scores", "labels", "boxes")} for result in results]


def infer_onnx(
    sess: Any,
    coco_evaluator: Any,
    time_profile: "TimeProfiler",
    prefix: str,
    img_list: Sequence[dict[str, Any]],
    device: str | torch.device,
    repeats: int = 1,
) -> None:
    input_shape = sess.get_inputs()[0].shape
    # fallback for dynamic-axis models (dynamic H/W report as strings or None)
    input_h = _static_dim(input_shape[2] if len(input_shape) > 3 else None, _DEFAULT_INPUT_SIZE[0])
    input_w = _static_dim(input_shape[3] if len(input_shape) > 3 else None, _DEFAULT_INPUT_SIZE[1])
    if coco_evaluator is not None:
        output_shape = sess.get_outputs()[0].shape
        embedded = sess.get_modelmeta().custom_metadata_map.get(METADATA_KEY)
        # Without embedded metadata, a companion cannot be tied to the graph the session loaded.
        artifact_path = getattr(sess, "_model_path", None) if embedded is not None else None
        num_select = _selection_limit(artifact_path, output_shape, embedded)
    transforms = infer_transforms((input_h, input_w))

    time_list = []
    for img_dict in tqdm(img_list):
        image = load_image(os.path.join(prefix, img_dict["file_name"]))
        image_tensor, _ = transforms(image, None)  # target is None

        samples = image_tensor[None].numpy()

        time_profile.reset()
        with time_profile:
            for _ in range(repeats):
                res = sess.run(None, {"input": samples})
        time_list.append(time_profile.total / repeats)
        if coco_evaluator is not None:
            outputs = {"labels": torch.Tensor(res[1]).to(device), "dets": torch.Tensor(res[0]).to(device)}
            width, height = image.size
            orig_target_sizes = torch.Tensor([[height, width]]).to(device)
            results = post_process(outputs, orig_target_sizes, num_queries=num_select)
            coco_evaluator.update({img_dict["id"]: results[0]})

    logger.info(f"Model latency with ONNX Runtime: {1000 * sum(time_list) / len(img_list)}ms")

    # accumulate predictions from all images
    stats = {}
    if coco_evaluator is not None:
        coco_evaluator.synchronize_between_processes()
        coco_evaluator.accumulate()
        coco_evaluator.summarize()
        stats["coco_eval_bbox"] = coco_evaluator.coco_eval["bbox"].stats.tolist()
        logger.info(stats)


def infer_engine(
    model: "_TensorRTSession",
    coco_evaluator: Any,
    time_profile: "TimeProfiler",
    prefix: str,
    img_list: Sequence[dict[str, Any]],
    device: str | torch.device,
    repeats: int = 1,
    *,
    num_select: int | None = None,
) -> None:
    """Time a TensorRT engine on COCO images and score its boxes when an evaluator is given.

    Args:
        model: The loaded engine.
        coco_evaluator: Evaluator that receives the decoded boxes. ``None`` only measures latency.
        time_profile: Timer around each engine call.
        prefix: Directory holding the images.
        img_list: COCO image records to run.
        device: CUDA device of the engine's inputs.
        repeats: Engine calls per image.
        num_select: Selection cap captured when the engine was loaded. ``None`` reads the companion now at the engine's
            path, which may have been replaced since the load.
    """
    input_shape = list(model.bindings[model.input_names[0]].shape)
    # fallback for dynamic-axis models
    input_h = _static_dim(input_shape[2] if len(input_shape) > 3 else None, _DEFAULT_INPUT_SIZE[0])
    input_w = _static_dim(input_shape[3] if len(input_shape) > 3 else None, _DEFAULT_INPUT_SIZE[1])
    if coco_evaluator is not None:
        output_shape = list(model.bindings[model.output_names[0]].shape)
        num_queries = num_select if num_select is not None else _selection_limit(model.engine_path, output_shape)
    transforms = infer_transforms((input_h, input_w))

    time_list = []
    for img_dict in tqdm(img_list):
        image = load_image(os.path.join(prefix, img_dict["file_name"]))
        image_tensor, _ = transforms(image, None)  # target is None

        samples = image_tensor[None].to(device)
        _, _, h, w = samples.shape
        # torch.Tensor(np.array([h, w]).reshape((1, 2)).astype(np.float32)).to(device)
        # torch.Tensor(np.array([h / height, w / width]).reshape((1, 2)).astype(np.float32)).to(device)

        time_profile.reset()
        with time_profile:
            for _ in range(repeats):
                outputs = _run_tensorrt_session(model, {"input": samples})

        time_list.append(time_profile.total / repeats)
        if coco_evaluator is not None:
            width, height = image.size
            orig_target_sizes = torch.Tensor([[height, width]]).to(device)
            results = post_process(outputs, orig_target_sizes, num_queries=num_queries)
            res = {img_dict["id"]: results[0]}
            coco_evaluator.update(res)

    logger.info(f"Model latency with TensorRT: {1000 * sum(time_list) / len(img_list)}ms")

    # accumulate predictions from all images
    stats = {}
    if coco_evaluator is not None:
        coco_evaluator.synchronize_between_processes()
        coco_evaluator.accumulate()
        coco_evaluator.summarize()
        stats["coco_eval_bbox"] = coco_evaluator.coco_eval["bbox"].stats.tolist()
        logger.info(stats)


def main(
    path: str,
    coco_path: str = "data/coco",
    device: int = 0,
    run_benchmark: bool = False,
    disable_eval: bool = False,
    *,
    engine_host_code_allowed: bool = False,
) -> None:
    """Performance benchmark tool for ONNX/TRT models.

    Args:
        path: Engine file path (.onnx or .trt/.engine).
        coco_path: COCO dataset path.
        device: CUDA device index. ONNX Runtime must activate the CUDA execution provider.
        run_benchmark: Repeat inference 10x to measure latency.
        disable_eval: Skip COCO evaluation.
        engine_host_code_allowed: Let TensorRT load a ``.trt`` engine that carries host code, which an engine built
            by TensorRT 11 with ``trt_version_compatible=True`` does. Ignored for ``.onnx`` files. Turn it on only
            for an engine you built yourself or otherwise trust.
    """
    logger.info(
        {
            "path": path,
            "coco_path": coco_path,
            "device": device,
            "run_benchmark": run_benchmark,
            "disable_eval": disable_eval,
            "engine_host_code_allowed": engine_host_code_allowed,
        }
    )
    coco_gt = osp.join(coco_path, "annotations/instances_val2017.json")
    img_list = get_image_list(coco_gt)
    prefix = osp.join(coco_path, "val2017")
    if run_benchmark:
        repeats = 10
        logger.info("Inference for each image will be repeated 10 times ...")
    else:
        repeats = 1

    if not disable_eval:
        from rfdetr.evaluation.coco_eval import CocoEvaluator

        coco_evaluator = CocoEvaluator(_load_coco_ground_truth(Path(coco_gt)), ["bbox"])
    else:
        coco_evaluator = None
    time_profile = TimeProfiler(device=f"cuda:{device}")

    if path.endswith(".onnx"):
        import onnxruntime as nxrun

        provider = "CUDAExecutionProvider"
        available_providers = nxrun.get_available_providers()
        if provider not in available_providers:
            raise RuntimeError(f"ONNX provider {provider} is unavailable. Available providers: {available_providers}.")
        sess = nxrun.InferenceSession(
            path,
            providers=[(provider, {"device_id": device})],
        )
        active_providers = sess.get_providers()
        if provider not in active_providers:
            raise RuntimeError(
                f"ONNX session did not activate requested provider {provider}. Active providers: {active_providers}."
            )
        infer_onnx(sess, coco_evaluator, time_profile, prefix, img_list, device=f"cuda:{device}", repeats=repeats)
    elif path.endswith((".trt", ".engine")):
        companion = None if disable_eval else _read_companion(path)
        model = _load_tensorrt_session(
            path, sync_mode=True, device=f"cuda:{device}", engine_host_code_allowed=engine_host_code_allowed
        )
        num_select = None if disable_eval else _loaded_engine_limit(model, path, companion)
        infer_engine(
            model,
            coco_evaluator,
            time_profile,
            prefix,
            img_list,
            device=f"cuda:{device}",
            repeats=repeats,
            num_select=num_select,
        )
    else:
        raise NotImplementedError('Only model file names ending with ".onnx", ".trt", or ".engine" are supported.')


if __name__ == "__main__":
    jsonargparse = importlib.import_module("jsonargparse")

    cast(_JsonArgparseCLI, getattr(jsonargparse, "CLI"))(main)
