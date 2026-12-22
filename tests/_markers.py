# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Shared collection-time skip markers reused across multiple test modules."""

from __future__ import annotations

import os
import platform
import sys

import pytest
import torch

from rfdetr.export._coreai import _IS_COREAI_TORCH_AVAILABLE
from rfdetr.export._tensorrt.exporter import _IS_POLYGRAPHY_AVAILABLE, _IS_TENSORRT_AVAILABLE
from rfdetr.export.imports import (
    _IS_COREAI_INSTALLED,
    _IS_ONNX_INSTALLED,
    _IS_ONNXCONVERTER_COMMON_INSTALLED,
    _IS_ONNXRUNTIME_INSTALLED,
    _IS_OPENVINO_INSTALLED,
)
from rfdetr.platform import _IS_RFDETR_PLUS_AVAILABLE
from rfdetr.utilities.imports import (
    _IS_ALBUMENTATIONS_INSTALLED,
    _IS_FASTER_COCO_EVAL_INSTALLED,
    _IS_HOTCOCO_INSTALLED,
    _IS_HUGGINGFACE_HUB_INSTALLED,
    _IS_KORNIA_INSTALLED,
    _IS_MATPLOTLIB_INSTALLED,
    _IS_OPENCV_INSTALLED,
    _IS_PEFT_INSTALLED,
    _IS_PYCOCOTOOLS_INSTALLED,
    _IS_SAFETENSORS_INSTALLED,
    _IS_SIMPLEJPEG_INSTALLED,
    _IS_TORCH_XLA_INSTALLED,
    _IS_TRITON_INSTALLED,
    _IS_UFCOCO_INSTALLED,
    _IS_VERNIER_INSTALLED,
    _IS_WEBDATASET_INSTALLED,
)

#: Skip a test node that invokes CPU-backend `torch.compile` (Inductor codegen). Windows CI runners
#: have no MSVC (``cl.exe``) on ``PATH``, so Inductor's CPU C++ codegen fails with
#: ``InvalidCxxCompiler`` before the test body's own assertions ever run. CUDA-parametrized variants
#: of the same test are unaffected by this marker: the Windows CPU CI workflow already runs with
#: ``-m "not gpu"``, so they are excluded from Windows runs by their own ``@pytest.mark.gpu`` marker,
#: not by this one.
_requires_cpu_inductor = pytest.mark.skipif(
    sys.platform == "win32",
    reason="CPU Inductor needs a C++ compiler; Windows CI runners have no MSVC on PATH",
)

#: Skip a test node when no CUDA device is present. Pair it with ``@pytest.mark.gpu`` so GPU CI selects it and CPU CI
#: deselects it; ``_cuda_marks`` is that pair for ``pytest.param(..., marks=_cuda_marks)``.
_requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
_cuda_marks = [pytest.mark.gpu, _requires_cuda]

#: GPU assignment uses the NVIDIA Triton backend on Linux.
_requires_linux = pytest.mark.skipif(sys.platform != "linux", reason="Requires Linux")

#: Native NVIDIA BF16 training requires Ampere or newer; some torch versions also report emulated support.
_requires_native_cuda_bf16 = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 8 or not torch.cuda.is_bf16_supported(),
    reason="Requires native CUDA BF16",
)

#: The device-agnostic ``torch.amp.GradScaler`` API was added in torch 2.3.
_HAS_DEVICE_AGNOSTIC_GRAD_SCALER = hasattr(torch.amp, "GradScaler")

#: Skip a test node that needs ``torch.amp.GradScaler(device, ...)`` (torch 2.3+).
_requires_device_grad_scaler = pytest.mark.skipif(
    not _HAS_DEVICE_AGNOSTIC_GRAD_SCALER, reason="torch.amp.GradScaler(device, ...) needs torch>=2.3"
)

#: Skip a test node when no Apple MPS device is present. MPS runs on the macOS CPU CI runners, so no ``gpu`` marker.
_requires_mps = pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS not available")

#: Skip a test node that drives a real XLA device when ``torch_xla`` is not installed (the ``xla`` extra). Pair it with
#: ``@pytest.mark.xla`` so the XLA CI job selects it.
_requires_torch_xla = pytest.mark.skipif(
    not _IS_TORCH_XLA_INSTALLED,
    reason="torch_xla not installed; skip XLA device tests",
)

#: Skip a test node that needs the Hugging Face Hub client, such as a DINOv2 backbone weight download.
_requires_huggingface_hub = pytest.mark.skipif(
    not _IS_HUGGINGFACE_HUB_INSTALLED, reason="huggingface_hub not installed; skip Hugging Face Hub tests"
)

#: Skip a test node that reads or writes ``.safetensors`` files, such as the DINOv2 backbone weights.
_requires_safetensors = pytest.mark.skipif(
    not _IS_SAFETENSORS_INSTALLED, reason="safetensors not installed; skip safetensors tests"
)

#: Skip a test node that applies LoRA adapters, which need the optional ``peft`` package (``rfdetr[lora]``).
_requires_peft = pytest.mark.skipif(not _IS_PEFT_INSTALLED, reason="peft not installed; `pip install rfdetr[lora]`")

#: Skip a test node that needs the ``rfdetr_plus`` package (the ``plus`` extra).
_requires_rfdetr_plus = pytest.mark.skipif(
    not _IS_RFDETR_PLUS_AVAILABLE, reason="rfdetr_plus not installed; `pip install rfdetr[plus]`"
)

#: Skip a test node that needs the ``onnx`` package (graph construction, export, checker).
_requires_onnx = pytest.mark.skipif(not _IS_ONNX_INSTALLED, reason="onnx not installed; skip ONNX tests")

#: Skip a test node that needs ``onnxruntime`` alone (running a model it was handed).
_requires_onnxruntime = pytest.mark.skipif(
    not _IS_ONNXRUNTIME_INSTALLED, reason="onnxruntime not installed; skip ONNX Runtime tests"
)

#: Skip a test node that builds a graph with ``onnx`` and runs it with ``onnxruntime``.
_requires_onnx_and_onnxruntime = pytest.mark.skipif(
    not (_IS_ONNX_INSTALLED and _IS_ONNXRUNTIME_INSTALLED),
    reason="onnx/onnxruntime not installed; skip ONNX inference tests",
)

#: Skip a test node that needs ``onnxconverter-common``, the FP16 graph rewrite behind the TensorRT INT8 source graph.
_requires_onnxconverter_common = pytest.mark.skipif(
    not _IS_ONNXCONVERTER_COMMON_INSTALLED, reason="onnxconverter-common not installed (the FP16 graph rewrite)"
)

#: Skip a test node that needs TensorRT and polygraphy, which build the engine.
_requires_tensorrt = pytest.mark.skipif(
    not (_IS_TENSORRT_AVAILABLE and _IS_POLYGRAPHY_AVAILABLE), reason="tensorrt/polygraphy not installed"
)

#: Skip a test node that needs two CUDA devices, such as a model and its input on different GPUs.
_requires_two_cuda_devices = pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs two CUDA devices")

#: Skip a test node that checks POSIX file permission bits or ownership, which Windows does not have.
_requires_posix_permissions = pytest.mark.skipif(os.name == "nt", reason="POSIX file permissions")

#: Skip a test node that creates a named pipe; ``os.mkfifo`` exists only on POSIX.
_requires_mkfifo = pytest.mark.skipif(
    not hasattr(os, "mkfifo"), reason="named pipes need os.mkfifo, which only POSIX has"
)

#: Skip a test node that spawns gloo DDP processes, which the Windows CI runners do not support.
_requires_gloo_spawn = pytest.mark.skipif(sys.platform == "win32", reason="gloo DDP spawn unsupported on Windows CI")

#: Skip a test node that needs the ``openvino`` runtime.
_requires_openvino = pytest.mark.skipif(not _IS_OPENVINO_INSTALLED, reason="openvino not installed")

#: Skip a test node that needs ``albumentations`` (the ``augment`` extra).
_requires_albumentations = pytest.mark.skipif(not _IS_ALBUMENTATIONS_INSTALLED, reason="albumentations not installed")

#: Skip a test node that needs ``kornia`` (the ``augment`` extra).
_requires_kornia = pytest.mark.skipif(not _IS_KORNIA_INSTALLED, reason="kornia not installed")

#: Skip a test node that needs ``matplotlib`` (the ``visual`` extra).
_requires_matplotlib = pytest.mark.skipif(not _IS_MATPLOTLIB_INSTALLED, reason="matplotlib not installed")

#: Skip a test node that runs RF-DETR's Triton kernels (the captured Hungarian assignment).
_requires_triton = pytest.mark.skipif(not _IS_TRITON_INSTALLED, reason="triton not installed")

#: Skip a test node that needs BF16 full-step capture to be eligible: it needs an Inductor that keeps eager precision
#: casts in the matching costs (PyTorch 2.5+). ``torch.__version__`` is a ``TorchVersion``, which compares to a string
#: as a version, not as text, so 2.10 counts as newer than 2.5.
_requires_bf16_compiled_loss = pytest.mark.skipif(
    torch.__version__ < "2.5", reason="BF16 capture requires PyTorch 2.5+"
)

#: Skip a test node that needs OpenCV (``cv2``, the ``stream`` extra).
_requires_opencv = pytest.mark.skipif(not _IS_OPENCV_INSTALLED, reason="opencv not installed")

#: Skip a test node that reads WebDataset shards, which needs ``webdataset`` (the ``data`` extra).
_requires_webdataset = pytest.mark.skipif(
    not _IS_WEBDATASET_INSTALLED, reason="webdataset not installed (optional `data` extra)"
)

#: Skip a test node that decodes JPEG files through ``simplejpeg`` (the ``train`` extra); Pillow decodes without it.
_requires_simplejpeg = pytest.mark.skipif(not _IS_SIMPLEJPEG_INSTALLED, reason="simplejpeg is not installed")

#: Skip a test node that needs a COCO evaluation backend; each gates one ``TrainConfig.eval_backend`` choice.
_requires_pycocotools = pytest.mark.skipif(not _IS_PYCOCOTOOLS_INSTALLED, reason="pycocotools not installed")
_requires_faster_coco_eval = pytest.mark.skipif(
    not _IS_FASTER_COCO_EVAL_INSTALLED, reason="faster_coco_eval not installed"
)
_requires_hotcoco = pytest.mark.skipif(not _IS_HOTCOCO_INSTALLED, reason="hotcoco not installed")
_requires_ufcoco = pytest.mark.skipif(not _IS_UFCOCO_INSTALLED, reason="ultrafast_pycocotools not installed")
_requires_vernier = pytest.mark.skipif(not _IS_VERNIER_INSTALLED, reason="vernier not installed")

#: Skip a test node that creates a symbolic link, which needs extra privileges on Windows.
_requires_symlink_privilege = pytest.mark.skipif(
    os.name == "nt", reason="creating a symbolic link needs extra privileges on Windows"
)

#: Skip a test node that runs BF16 on CUDA.
_requires_cuda_bf16 = pytest.mark.skipif(
    not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(), reason="CUDA BF16 unavailable"
)


def _coreai_runtime_available() -> bool:
    """Return whether this host can convert and run ``.aimodel`` assets (Apple silicon, macOS 27 or later).

    Converting needs ``coreai-torch``; running needs the ``coreai`` runtime package, which only loads a model on
    Apple silicon with macOS 27 or later.

    Examples:
        >>> isinstance(_coreai_runtime_available(), bool)
        True
    """
    if sys.platform != "darwin" or platform.machine() != "arm64":
        return False
    if not (_IS_COREAI_TORCH_AVAILABLE and _IS_COREAI_INSTALLED):
        return False
    return int(platform.mac_ver()[0].split(".")[0] or 0) >= 27


#: Skip a test node that exports a Core AI ``.aimodel`` and runs it.
_requires_coreai_runtime = pytest.mark.skipif(
    not _coreai_runtime_available(),
    reason="Core AI export and execution need coreai_torch, the coreai runtime, and Apple silicon on macOS 27+",
)
