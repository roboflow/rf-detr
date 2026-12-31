# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Model export methods of :class:`rfdetr.detr.RFDETR`."""

from __future__ import annotations

import inspect
import os
import warnings
from copy import deepcopy
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
from pydantic import ValidationError

from rfdetr._prediction.core import (
    _resolve_patch_size,
    _validate_shape_dims,
)
from rfdetr.config import ModelConfig
from rfdetr.detr._runtime import (
    _export_device_scope,
    _locked_move,
)
from rfdetr.inference import ModelContext
from rfdetr.utilities.logger import get_logger
from rfdetr.utilities.shapes import Resolution

logger = get_logger()


class _ExportMixin:
    """Export methods of :class:`~rfdetr.detr.RFDETR`."""

    if TYPE_CHECKING:
        model: ModelContext
        model_config: ModelConfig
        _optimized_inplace: bool

    @staticmethod
    def _resolve_export_batch(
        format: str, batch_size: int, dynamic_batch: bool, max_batch_size: int | None
    ) -> tuple[str, int, int | None]:
        """Normalize the format and validate the export's effective batch bounds.

        Args:
            format: Export format name or alias.
            batch_size: Requested export batch size.
            dynamic_batch: Whether the export has a dynamic batch dimension.
            max_batch_size: TensorRT dynamic-batch profile upper bound; warned about and dropped for other exports.

        Returns:
            The normalized format, the validated batch size, and the validated maximum batch size or ``None``.

        Raises:
            ValueError: If the batch size or the TensorRT maximum batch size is not a positive integer.

        Examples:
            >>> from rfdetr.detr import RFDETR
            >>> RFDETR._resolve_export_batch("TRT", 2, True, 4)
            ('tensorrt', 2, 4)
        """
        from rfdetr.export.prepare import validate_batch_size
        from rfdetr.export.registry import normalize_format

        export_batch_size = validate_batch_size(batch_size)
        export_max_batch_size = None
        format = normalize_format(format)
        if max_batch_size is not None and format == "tensorrt" and dynamic_batch:
            try:
                export_max_batch_size = validate_batch_size(max_batch_size)
            except ValueError:
                raise ValueError(f"max_batch_size must be a positive integer, got {max_batch_size!r}.") from None
        elif max_batch_size is not None:
            warnings.warn(
                f"`max_batch_size` is only used for format='tensorrt' with dynamic_batch=True "
                f"(got format={format!r}, dynamic_batch={dynamic_batch!r}). This argument is ignored.",
                UserWarning,
                stacklevel=3,
            )
        return format, export_batch_size, export_max_batch_size

    def write_export_metadata(
        self,
        artifact: str | os.PathLike[str],
        *,
        format: str = "onnx",
        shape: Resolution | tuple[int, int] | None = None,
        patch_size: int | None = None,
        batch_size: int = 1,
        dynamic_batch: bool = False,
        max_batch_size: int | None = None,
        backbone_only: bool = False,
        backend: str | None = None,
        soc: str | None = None,
        **export_settings: Any,
    ) -> Path | None:
        """Write inference metadata for an existing artifact from its live source model.

        Load the checkpoint the artifact was exported from and supply the same export settings. This method reads
        model configuration and prediction semantics without running the model or converting the artifact. Each
        format's exporter supplies its artifact-specific input and output mapping before metadata is written.

        Args:
            artifact: Existing exported file or model bundle.
            format: Export format, with the same names and aliases accepted by :meth:`export`.
            shape: :class:`~rfdetr.Resolution` or ``(height, width)``. Defaults to the source model's resolution.
            patch_size: Backbone patch size; must match the source model when supplied.
            batch_size: Positive batch size used to export the artifact.
            dynamic_batch: Whether the artifact was exported with a dynamic batch dimension.
            max_batch_size: TensorRT dynamic-batch profile upper bound; ignored for other exports.
            backbone_only: Whether the artifact contains only backbone features.
            backend: ExecuTorch backend used to export the artifact.
            soc: Target Qualcomm SoC for the ExecuTorch QNN backend.
            **export_settings: Format settings forwarded to the exporter's configuration builder, such as
                ``coreai_precision``. Use the values supplied to :meth:`export`. A keyword :meth:`export` does not take
                is refused.

        Returns:
            Adjacent digest-bound metadata path, or ``None`` when metadata is embedded in an ONNX artifact.

        Raises:
            FileNotFoundError: If the artifact does not exist.
            ValueError: If the format, batch bounds, shape, patch size, backend, SoC, or format settings are invalid,
                or a keyword is not one :meth:`export` takes.
            NotImplementedError: If the requested settings are unsupported by the format.
            ImportError: If embedding metadata or reading the artifact's interface needs a missing optional package.
            OSError: If the artifact cannot be read or metadata cannot be written.

        Examples:
            A real source checkpoint and its exported artifact are required.

            >>> from rfdetr import RFDETRSmall
            >>> model = RFDETRSmall(pretrain_weights="checkpoint.pth")  # doctest: +SKIP
            >>> model.write_export_metadata("output/model.xml", format="openvino")  # doctest: +SKIP
        """
        from rfdetr.detr._core import RFDETR  # local: detr imports this module
        from rfdetr.export._backend import _resolve_export_backend
        from rfdetr.export._runtime.metadata import metadata_from_model, write_metadata
        from rfdetr.export.base import reject_unsupported_dynamic_batch
        from rfdetr.export.prepare import validate_export_shape
        from rfdetr.export.registry import resolve_exporter

        # An exporter drops the keywords its format does not read, so a misspelled one would leave the default recorded.
        unknown = sorted(set(export_settings) - set(inspect.signature(_ExportMixin.export).parameters))
        if unknown:
            raise ValueError(
                f"Unknown export setting(s): {', '.join(map(repr, unknown))}. "
                "write_export_metadata() takes only keywords that export() accepts."
            )
        artifact = Path(artifact)
        if not artifact.exists():
            raise FileNotFoundError(artifact)
        format, batch_size, max_batch_size = RFDETR._resolve_export_batch(
            format, batch_size, dynamic_batch, max_batch_size
        )
        backend, soc = _resolve_export_backend(format, backend, soc)
        reject_unsupported_dynamic_batch(format, dynamic_batch=dynamic_batch)
        shape = validate_export_shape(
            shape,
            patch_size,
            self.model_config,
            self.model.resolution,
            resolve_patch_size=_resolve_patch_size,
            validate_shape_dims=_validate_shape_dims,
        )
        exporter_class = resolve_exporter(format)
        config = exporter_class.build_config(
            **export_settings,
            backbone_only=backbone_only,
            dynamic_batch=dynamic_batch,
            batch_size=batch_size,
            max_batch_size=max_batch_size,
            backend=backend,
            soc=soc,
        )
        exporter = exporter_class(config)
        metadata = metadata_from_model(
            self,
            format=format,
            shape=shape,
            batch_size=batch_size,
            dynamic_batch=dynamic_batch,
            backbone_only=backbone_only,
            backend=backend,
            max_batch_size=max_batch_size,
        )
        return write_metadata(artifact, exporter._metadata_for_artifact(metadata, artifact))

    def export(
        self,
        output_dir: str = "output",
        infer_dir: str | None = None,
        backbone_only: bool = False,
        opset_version: int = 17,
        verbose: bool = True,
        shape: Resolution | tuple[int, int] | None = None,
        batch_size: int = 1,
        dynamic_batch: bool = False,
        patch_size: int | None = None,
        format: str = "onnx",
        quantization: str | None = None,
        calibration_data: str | Path | np.ndarray[Any, Any] | None = None,
        max_images: int = 100,
        *,
        backend: str | None = None,
        soc: str | None = None,
        fp16: bool = True,
        max_batch_size: int | None = None,
        trt_metadata: bool = False,
        trt_hardware_compatibility: Literal["ampere_plus", "same_compute_capability"] | None = None,
        trt_version_compatible: bool = False,
        notes: object = None,
        output_name: str | None = None,
        trt_timing_cache: str | os.PathLike[str] | None = None,
        coreml_precision: str | None = None,
        coreml_neural_engine: bool = False,
        coreai_precision: str | None = None,
        openvino_precision: str | None = None,
        openvino_static_shape: bool = False,
        int8_keep_mlp_float: bool = False,
    ) -> Path:
        """Export the trained model to ONNX, TFLite, TensorRT, ExecuTorch, CoreML, OpenVINO, or LiteRT format.

        See the `export documentation <https://rfdetr.roboflow.com/latest/exports/>`_ for more information.

        Args:
            output_dir: Directory to write the exported model to.
            infer_dir: Optional path to a single image file for export tracing with an RGB model
                (``num_channels=3``). The file is decoded as RGB. Omit it to use a random example input.
            backbone_only: Export the encoder and feature projectors without prediction heads. Returns one NCHW
                feature map per configured ``projector_scale`` level, followed by cross-attention feature levels
                when a separate cross-attention projector is present.
            opset_version: ONNX opset version to target.
            verbose: Print export progress information.
            shape: :class:`~rfdetr.Resolution` or ``(height, width)``. Defaults to the model resolution.
                Both dimensions must be divisible by ``patch_size * num_windows``.
                OpenVINO accepts variable batches at this spatial resolution unless *openvino_static_shape* is set.
            batch_size: Static batch size to bake into the ONNX graph; a positive integer. With ``dynamic_batch=True``
                and ``format="tensorrt"`` it is also the batch the engine's optimization profile is tuned for.
            dynamic_batch: If True, export with a dynamic batch dimension
                so the model accepts variable batch sizes at runtime
                (spatial dimensions always stay fixed). Applies to the ONNX
                graph, and to ``format="tensorrt"``, where the engine is built with one
                optimization profile spanning batch ``1 .. max_batch_size`` (tuned for *batch_size*); pass
                *max_batch_size* in that case. Not supported for ExecuTorch export on
                executorch 1.3.1 (raises ``NotImplementedError``): the runtime
                cannot resize RF-DETR's windowed-attention reshapes, so a
                dynamic ``.pte`` runs only at the traced batch — export one
                ``.pte`` per batch size instead. Also unsupported for native CoreML
                (``format="coreml"``): fixed shapes are required for reliable ANE / GPU scheduling.
                Also refused for ``format="openvino"``: its batch is dynamic by default. Set
                ``openvino_static_shape=True`` for a fixed input shape.
                Also refused for ``format="tflite"``: ``onnx2tf`` fails on the dynamic-batch graph (an ``Add``
                against the dynamic-shaped encoder input reports mismatched dimensions) — export one ``.tflite``
                per batch size instead. Also unsupported for ``format="litert"``: the ``.tflite`` bakes a fixed
                input shape; export one file per batch size instead.
            patch_size: Backbone patch size. Defaults to the value stored
                in ``model_config.patch_size`` (typically 14 or 16). When
                provided explicitly it must match the instantiated model's
                patch size. Shape divisibility is validated against
                ``patch_size * num_windows``.
            format: Export format — ``"onnx"`` (default), ``"tflite"``, ``"tensorrt"`` (alias: ``"trt"``),
                ``"executorch"`` (alias: ``"pte"``), ``"coreml"``, ``"coreai"``, ``"openvino"`` or ``"litert"``,
                in any case (``"ONNX"`` works too).
                ``"tflite"`` and ``"tensorrt"`` both first export to ONNX,
                then convert: ``"tflite"`` via ``onnx2tf`` (requires
                ``pip install rfdetr[tflite]``); ``"tensorrt"`` via the
                TensorRT Python API (requires ``pip install rfdetr[tensorrt]``).
                Unlike ``"onnx"``/``"tflite"`` portable serialization,
                ``"tensorrt"`` performs target-specific compilation at
                export time and by default produces a ``.trt`` engine tied
                to the build machine's GPU and TensorRT version;
                ``trt_hardware_compatibility`` and ``trt_version_compatible``
                widen that.
                When ``"executorch"`` is selected the model is exported
                directly via ``torch.export`` to an ExecuTorch
                ``.pte`` file (no ONNX step), configured by *backend* / *soc* below.  Requires
                ``pip install rfdetr[executorch]``, or ``rfdetr[executorch-tensorrt]`` (Linux, Python 3.11 or newer)
                for ``backend="tensorrt"``; the two extras cannot share an environment. ``"openvino"`` converts
                directly from PyTorch to OpenVINO IR
                format (requires ``pip install rfdetr[openvino]``). ``"litert"`` converts directly from PyTorch to
                a LiteRT ``.tflite`` file via ``litert-torch`` (``torch.export`` capture, no ONNX or TensorFlow
                step; requires ``pip install rfdetr[litert]``) — the same file type as ``"tflite"``, reached
                without ``onnx2tf``. It writes a single float32 graph with the two-stage query selection
                inside, so it runs on LiteRT's CPU (XNNPACK) delegate; keypoint models need litert-torch 0.12.0 or
                newer and are refused before conversion on an older release.
                When ``"coreml"`` is selected the model is exported via ``torch.export`` + ``coremltools`` to a
                native ``.mlpackage`` (no ONNX step; requires
                ``pip install rfdetr[coreml]``). This is distinct from
                ExecuTorch's ``format="executorch", backend="coreml"``
                path, which still produces a ``.pte``. If you know that
                ExecuTorch delegate and expect ``format="coreml"`` to mean
                the same thing: it does not — pass
                ``format="executorch", backend="coreml"`` for the ``.pte``
                route instead. Passing both ``format="coreml"`` and
                ``backend="coreml"`` together does **not** fall through
                to the ExecuTorch delegate; ``backend`` is ignored (with
                a warning) and the native ``.mlpackage`` path always runs.
                Detection, segmentation and keypoint models all have registry-clean and numerical-parity
                test coverage for this format (see ``tests/export/coreml/test_op_coverage.py`` /
                ``tests/export/coreml/test_export.py``).
                When ``"coreai"`` is selected the model is exported via ``torch.export`` + ``coreai-torch`` to an
                Apple Core AI ``.aimodel`` (requires ``pip install rfdetr[coreai]``; the asset runs on iOS,
                iPadOS and macOS 27 or later).

                .. warning::
                    TFLite, ExecuTorch, CoreML, and LiteRT export are experimental
                    and subject to change; upstream dependency instabilities
                    (``onnx2tf``, ``ai_edge_litert``, ``executorch``,
                    ``coremltools``, ``litert-torch``) may affect results.
            quantization: Quantization mode.  Its meaning is per format, and formats not listed here ignore it
                (``format="executorch"``, for example):

                * ``format="tflite"`` — one of ``None``, ``"fp32"``, ``"fp16"``, ``"int8"``.  ``None`` / ``"fp32"``
                  / ``"fp16"`` produce FP32 + FP16 ``.tflite`` files; ``"int8"`` additionally produces a
                  **dynamic-range** INT8 model (INT8 weights, float activations; needs no calibration data).
                * ``format="onnx"`` — one of ``None``, ``"fp32"``, ``"int8"``.  ``"int8"`` writes a **static** QDQ
                  model alongside the FP32 graph, with 8-bit weights *and* activations on the matrix multiplies
                  only, and **requires** *calibration_data*.  Attention scores, detection heads, normalization and
                  the surrounding elementwise math stay in float; quantizing those costs accuracy and speed alike.
                * ``format="openvino"`` — one of ``None``, ``"fp32"``, ``"int8"``.  ``"int8"`` compresses the
                  converted IR with NNCF (``pip install nncf``, not part of the ``rfdetr[openvino]`` extra) before it
                  is written, so the ``.xml`` / ``.bin`` pair is already 8-bit, and **requires** *calibration_data*.
                * ``format="tensorrt"`` — ``None`` (an FP16 or FP32 engine, as ``fp16`` says) or ``"int8"``: most of
                  the backbone encoder and decoder run in INT8 and the rest in FP16 (placement in the TensorRT export
                  guide), with activation ranges calibrated on *calibration_data*, which is then required (a
                  detection model's backbone norms are smoothed and its backbone MLP biases corrected for INT8 on the
                  same data).  Detection, segmentation and keypoint models (the mask head and keypoint head stay
                  FP16), static batch, ``fp16=True``, TensorRT 10 or newer; the engine is named ``*_int8.trt``.
                * ``format="litert"`` — accepts only ``None`` / ``"fp32"`` (it writes one float32 ``.tflite``) and
                  raises ``NotImplementedError`` for the other modes rather than silently ignoring them.
            calibration_data: Representative data for static INT8.  **Required** for ``format="onnx"``,
                ``format="openvino"`` and ``format="tensorrt"`` with ``quantization="int8"``, where activation ranges
                are collected from it, and refused as missing there rather than defaulted.  ``format="tensorrt"``
                also refuses it without ``"int8"``.  Accepts:

                * ``None`` — the default; no calibration data.
                * A **directory path** (``str`` or :class:`~pathlib.Path`) containing images, preprocessed exactly as
                  :meth:`predict` does.
                * A path (``str`` or :class:`~pathlib.Path`) to a ``.npy`` file of shape ``(N, C, H, W)``, already
                  normalized the way the model expects.
                * A :class:`numpy.ndarray` with the same format.

                The resulting activation ranges decide the INT8 model's accuracy, so the data must be representative of
                the deployment domain — out-of-domain data yields a model that loads, runs, and is quietly wrong.

                For ``format="tflite"`` it is ignored: any value other than ``None`` raises a ``UserWarning`` and is
                never read, so a missing path or a malformed array does not fail the export. No data could change the
                exported ``.tflite`` models: ``quantization="int8"`` produces a dynamic-range model whose weight
                scales come from the weights themselves, and fp32/fp16 involve no calibration.
            max_images: Maximum number of images to load from a *calibration_data* directory (the first ones by file
                name) for ONNX / OpenVINO / TensorRT static INT8.  Defaults to ``100``.  Only used when
                *calibration_data* is a directory path; ignored for ``format="tflite"`` along with *calibration_data*.
            backend: Hardware backend to specialize the export for.  Required when ``format="executorch"`` and
                ignored — with a warning — for any other format.  Accepted values for ExecuTorch:
                ``"xnnpack"`` (portable CPU, fp32), ``"coreml"`` (Apple devices, fp16; requires ``coremltools``),
                ``"qnn"`` (Qualcomm Snapdragon HTP, fp16; requires an ExecuTorch source build against the
                QAIRT SDK — not available via pip), and ``"tensorrt"`` (NVIDIA GPUs, fp32; requires
                ``pip install rfdetr[executorch-tensorrt]`` and a CUDA device at export time; the engine is built on
                the CUDA device of the model being exported, or on the current CUDA device when the model is on the
                CPU, and runs only on GPUs and TensorRT releases compatible with it).
            soc: Target SoC (System on Chip) — the specific Qualcomm Snapdragon chip the exported model will run
                on.  Required when ``backend="qnn"``: the QNN backend compiles the ``.pte`` ahead-of-time for one
                chip's Hexagon Tensor Processor (HTP), unlike ``"xnnpack"``/``"coreml"`` which run on any device of
                their platform, so the target chip must be known at export time.  Ignored — with a warning — for
                any other backend or format.  Must be a
                :class:`~executorch.backends.qualcomm.serialization.qc_schema.QcomChipset` name, e.g. ``"SM8650"``
                (Snapdragon 8 Gen 3); see that enum for the full list of supported chips.  Has no effect for
                ``"xnnpack"``, ``"coreml"`` or ``"tensorrt"``.
            fp16: Build the TensorRT engine with FP16 precision.  Only applies when ``format="tensorrt"``
                (alias ``"trt"``); ignored for every other format.  Defaults to ``True`` for lowest latency
                on NVIDIA GPUs.  TensorRT 11+ removed the FP16 builder flag, so there the engine is built
                from an FP16-cast graph instead; engine I/O stays FP32 either way.  A lean/partial
                TensorRT < 11 wheel that lacks the FP16 builder flag falls back to an FP32 engine with a
                warning instead — see :meth:`~rfdetr.export._tensorrt.exporter.TensorRTExporter.build_engine`
                for the full precision-resolution logic.  Pass ``False`` for an FP32 engine.
            max_batch_size: Largest batch a dynamic TensorRT engine must accept.  Only read when
                ``format="tensorrt"`` and ``dynamic_batch=True``, where it is required: the engine is built with
                one optimization profile spanning batch ``1 .. max_batch_size`` and tuned for *batch_size*
                (``batch_size <= max_batch_size``).  Ignored for every other format or combination; passing a
                non-``None`` value there emits a ``UserWarning`` instead of silently doing nothing.
            trt_metadata: Also write ``<engine>.json`` beside a ``format="tensorrt"`` engine, so a consumer that does
                not import the model (a C++ service, Triton, DeepStream) can learn the engine's input size and
                normalization, output names, batch profile, the precision actually built, the TensorRT version and GPU
                it was built on, and the engine file's size and SHA-256.  A ``.trt`` file has no slot for this.  It does
                not record class names.
                ``False`` (default) writes no description.  Ignored for every other format; ``True`` there emits a
                ``UserWarning`` instead of silently doing nothing.
            trt_hardware_compatibility: Ask TensorRT for a ``format="tensorrt"`` engine that other GPUs may run too.
                ``"ampere_plus"`` targets NVIDIA Ampere GPUs (compute capability 8.x) and newer, and needs an Ampere or
                newer GPU to build; ``"same_compute_capability"`` targets GPUs that share the building GPU's compute
                capability.  Not supported on Jetson (JetPack) or DriveOS.  The engine can run slower than one built
                for a single GPU.  ``None`` (default) builds for the building GPU only.  Ignored for every other
                format; passing a non-``None`` value there emits a ``UserWarning`` instead of silently doing nothing.
            trt_version_compatible: Ask TensorRT for a ``format="tensorrt"`` engine that other releases of the same
                TensorRT major version may load.  It worked between TensorRT 11.2 and 11.3, in both directions; an
                engine did not load across major versions (10 and 11), nor between 10.13 and 10.16.  It needs
                TensorRT's lean runtime library, a separate package from ``tensorrt`` (``tensorrt-lean-cu*-libs``).
                The engine built by TensorRT 11 carries host code: load it with
                ``TRTInference(..., engine_host_code_allowed=True)``, and only from a file you trust.  ``False``
                (default) builds an engine that loads on the building TensorRT version only.  Ignored for every other
                format; ``True`` there emits a ``UserWarning`` instead of silently doing nothing.
            trt_timing_cache: File in which TensorRT keeps the kernel timings it measures while building an engine, for
                ``format="tensorrt"``.  A build loads the file when it exists and writes the merged timings back, so a
                later build with the same layer shapes at the same precision and batch profile, on the same GPU and
                TensorRT version, skips the search it already did.  The timings depend on the layers' shapes, not the
                weights, so a re-export with new weights reuses them for every layer whose shape did not change.  A
                cache from a matching dynamic-batch build helps too; reuse between a static and a dynamic profile, or
                across precisions, was not measured.  A relative path is relative to the working directory, not to
                *output_dir*.  A cache written by another TensorRT major version, or an empty or damaged file, does
                not stop the build: TensorRT logs an error, builds as if there were no cache, and the file gets this
                build's timings.  A failed cache write does fail the export, and the built engine is not saved
                (Polygraphy writes the cache before the engine is returned); the engine can simply be rebuilt.
                ``None`` (default) reads and writes no file.  Ignored for every other format; passing a non-``None``
                value there emits a ``UserWarning`` instead of silently doing nothing.
            notes: Optional user-defined metadata (string, dict, list,
                or any JSON-serialisable value) to embed in the metadata of
                the exported artifact, for a format that carries it (see
                "Read Embedded Notes" in the export documentation for where
                each format stores it).
                When ``None`` no metadata entry is written. String values
                are stored verbatim; all other types are JSON-encoded so
                consumers must call ``json.loads()`` to recover a dict or
                list. The same value can be passed to :meth:`train` so the
                checkpoint and the exported artifact share the same provenance
                information.
                **Ignored for ``format="executorch"``, ``format="openvino"``, and ``format="litert"``**: those
                artifacts have no ONNX-style metadata slot, and a non-``None`` value emits a ``UserWarning``
                instead of being embedded. Every other format refuses a value JSON cannot encode (``NaN``,
                ``Infinity``, an arbitrary object) before any model work.
            coreml_precision: ``ct.convert`` compute precision for ``format="coreml"`` — ``None`` (default) or
                ``"float32"`` selects FP32 (tight CPU parity with eager
                PyTorch); ``"float16"`` selects a smaller
                ANE-oriented bundle (expect larger numeric drift) whose outputs are still float32. Bundles
                declare iOS 15 / macOS 12 as the minimum OS. Ignored for every other format.
            coreml_neural_engine: For ``format="coreml"``, export a graph for the Apple Neural Engine, with the same
                weights: the backbone attention runs as one einsum pair per head in query chunks, and the two-stage
                query selection as a one-hot matmul. In an fp16 export, only the deformable-attention ``resample`` and
                its ``cast`` ops run on the CPU. This graph is faster than the default graph on the Neural Engine and
                slower on the CPU and the GPU, so use it only with ``CPU_AND_NE`` or ``ALL`` compute units. Ignored for
                every other format.
            coreai_precision: Precision the graph is traced and stored in for ``format="coreai"`` — ``None``
                (default) or ``"float32"``, or ``"float16"`` for a half-size asset whose input and outputs are
                float16 too. A float16 keypoint model warns: the asset aborts the process on the Neural Engine.
                Ignored for every other format.
            openvino_precision: ``"float32"``, ``"float16"``, or ``None`` (default) for ``format="openvino"``
                — ``None`` keeps OpenVINO's own ``compress_to_fp16=True`` default; ``"float32"`` disables
                FP16 weight compression, controlling IR *storage* precision only (execution precision still
                depends on the compiled device — not guaranteed to match eager PyTorch on non-CPU devices).
                Ignored for every other format.
            openvino_static_shape: Fix the OpenVINO IR input to the export batch size and spatial resolution.
                The default preserves variable batches at the traced resolution even with an explicit shape.
                Ignored for every other format.
            int8_keep_mlp_float: For ONNX INT8, also keep GELU-fed weighted projections in float. This includes the
                second layer of backbone MLPs and can include other projections, such as in segmentation heads.
                Defaults to ``False``. Refused for ONNX without ``quantization="int8"`` and ignored for other formats.
            output_name: Full filename override (without extension), e.g. ``"my-model"``. When set, takes
                precedence over the model's variant name (``self.size``) and the exported file is named
                ``{output_name}.{ext}`` verbatim — this also suppresses the ``_fp32``/``_fp16``/``_{backend}``
                detail suffix that would otherwise be appended to encode the resolved precision/backend/SoC
                (see *format* / *coreml_precision* / *backend* / *soc* / *fp16* above), and the TensorRT
                portability suffixes (``_ampere_plus``, ``_same_compute_capability``, ``_version_compatible``).
                Sanitized against path traversal: only the basename is used, with an export file extension such
                as ``.onnx`` stripped; other dots, as in ``"my-model-v1.2"``, are kept. Exception: ``format="tflite"``
                always writes multiple files (one per precision/quantization mode), so the ``_fp32``/``_fp16``/
                ``_dynamic_range_quant`` suffix is unavoidable even with
                *output_name* set — it becomes the stem
                instead of the model's variant name.
                Exceptions: ONNX, CoreML, Core AI, ExecuTorch, OpenVINO, LiteRT, and TensorRT with
                ``backbone_only=True`` append ``-backbone`` before the extension (e.g.,
                ``{output_name}-backbone.onnx``); TFLite writes per-precision files
                instead of a single ``{output_name}.tflite`` file. TFLite filenames may include a ``_gs_patched`` infix
                before the precision suffix when GridSample ops are patched, e.g.
                ``{output_name}_gs_patched_fp32.tflite``; this is the standard RF-DETR path.

        Returns:
            Path to the exported model file (``.onnx``, ``.tflite`` for both TFLite and LiteRT, ``.trt``,
            ``.pte``, ``.mlpackage``, ``.aimodel`` or ``.xml`` for OpenVINO).  With ``format="onnx"`` and
            ``quantization="int8"`` it is the quantized ``{stem}_int8.onnx``; the FP32 ``{stem}.onnx`` it was derived
            from is left beside it.

        Raises:
            ValueError: If ``format`` is unrecognized; if ``batch_size``, or ``max_batch_size`` when given, is not
                a positive integer; if
                ``format="executorch"`` and ``backend`` is missing, unrecognized, or (for ``backend="qnn"``)
                ``soc`` is missing; if the resolved export shape is not divisible by ``patch_size * num_windows``;
                if ``coreml_precision``/``coreai_precision``/``openvino_precision``, or ``quantization`` for
                ``format="tflite"``, is not one of their accepted values; if ``notes`` holds a non-finite float or a
                circular reference, for a format that embeds it; or if ``format="tensorrt"`` with
                ``dynamic_batch=True`` lacks ``max_batch_size`` or has ``batch_size > max_batch_size``; if
                ``quantization`` is not a recognized mode for ``format="onnx"`` or ``format="openvino"`` (only
                ``None``, ``"fp32"`` and ``"int8"`` are accepted there); if ``quantization="int8"`` is combined with
                ``format="onnx"`` or ``format="openvino"`` and no ``calibration_data``; or, for those two INT8
                requests, if ``calibration_data`` points to a missing path, a file that is not ``.npy``, an
                image-less directory, or an array that is not ``(N, C, H, W)`` or does not match the graph's
                input size.
                Also raised for ``format="tensorrt"`` when ``quantization`` is neither ``None`` nor ``"int8"``,
                ``calibration_data`` is given without ``"int8"``, ``"int8"`` has no ``calibration_data``,
                ``max_images`` is not a positive integer, or ``"int8"`` is combined with ``fp16=False``,
                ``dynamic_batch=True`` or ``backbone_only=True``; ``calibration_data`` that is not a directory, a
                ``.npy`` path or a non-empty ``(N, C, H, W)`` float array, a path that does not exist, a directory
                without an image, a file that is not ``.npy`` and a ``.npy`` that does not hold such an array are all
                refused before the forward pass. During the INT8 conversion, calibration data that yields no usable
                image or a non-finite range, a range too large for an FP16 scale, and attention INT8 cannot be placed
                around, also raise.
                Also raised for ``format="tensorrt"`` when ``trt_metadata`` is not a ``bool``.
                Also raised for ``format="tensorrt"`` when ``trt_hardware_compatibility`` is neither ``None``,
                ``"ampere_plus"`` nor ``"same_compute_capability"``, when ``trt_version_compatible`` is not a
                ``bool``, when the installed TensorRT has no hardware compatibility level of the requested name, or
                when ``trt_hardware_compatibility="ampere_plus"`` is asked of a CUDA device older than Ampere.
                Also raised for ``format="tensorrt"`` when ``trt_timing_cache`` is not a non-empty file path, ends in
                a path separator, is a directory, names a file of *calibration_data* or has a ``.lock`` file that is
                one, or names a file of the export (its description from an earlier export included) or a path below
                one.
            TypeError: If ``notes`` holds a value JSON cannot encode, for a format that embeds it.
            OSError: If ``format="tensorrt"`` and the directory or files of ``trt_timing_cache`` cannot be created or
                written, or it is a symbolic link to a missing file.
            NotImplementedError: If ``dynamic_batch=True`` is combined with ``format="executorch"``,
                ``format="coreml"``, ``format="coreai"``, ``format="tflite"``, or ``format="litert"`` — those
                paths require a fixed batch size — or with ``format="openvino"``, whose IR already has a dynamic
                batch unless ``openvino_static_shape=True``, so omit the keyword there; if ``format="litert"`` is
                combined with a ``quantization``
                other than ``None`` / ``"fp32"``; if ``format="litert"`` is asked to export a keypoint model
                with litert-torch older than 0.12.0 (``backbone_only=True`` still converts).
            ImportError: If the optional dependencies for the requested
                ``format``/``backend`` are not installed (e.g.
                ``rfdetr[onnx]``, ``rfdetr[tensorrt]``, ``rfdetr[executorch]``,
                ``rfdetr[coreml]``, ``coremltools`` for ExecuTorch
                ``backend="coreml"``, ``rfdetr[executorch-tensorrt]`` for ExecuTorch ``backend="tensorrt"``,
                ``openvino`` for OpenVINO export,
                ``rfdetr[litert]`` for LiteRT export,
                ``onnxruntime`` for ``format="onnx"`` with ``quantization="int8"``, ``nncf`` for
                ``format="openvino"`` with ``quantization="int8"``,
                or an ExecuTorch source build against the QAIRT SDK for
                ``backend="qnn"``); also raised for ``format="tensorrt"`` with ``fp16=True`` on a
                strongly typed TensorRT (11+) if ``onnx``/``onnxconverter-common`` are not installed
                to cast the graph — install ``rfdetr[tensorrt]`` for the complete set, or pass
                ``fp16=False``; and for ``format="tensorrt"`` with ``quantization="int8"`` without onnxruntime or
                ``onnxconverter-common``, or on a TensorRT older than 10. Each format's availability check runs before
                the model does, and so do the check for TensorRT's lean runtime library that
                ``trt_version_compatible=True`` needs and the TensorRT INT8 host checks; what they do not cover (a
                backend's extension, the TensorRT cast's packages, the Core AI runtime package, ``onnxruntime`` or
                ``nncf`` for INT8) is found missing only during the conversion.
            RuntimeError: If called after the model has undergone in-place inference optimization (the original
                model has been cleared; instantiate a new :class:`RFDETR` to export), or for ExecuTorch
                ``backend="tensorrt"`` on a host without a CUDA device.
            OSError: If ``trt_metadata=True`` and the description file cannot be written, after the engine was built.

        Examples:
            Skipped because this example requires pretrained weights and optional ONNX export dependencies.

            >>> from rfdetr import RFDETRSmall  # doctest: +SKIP
            >>> model = RFDETRSmall()  # doctest: +SKIP
            >>> model.export(format="onnx", output_dir="output")  # doctest: +SKIP
        """
        from rfdetr.detr._core import RFDETR  # local: detr imports this module
        from rfdetr.export._backend import _resolve_export_backend
        from rfdetr.export.base import reject_unsupported_dynamic_batch
        from rfdetr.export.prepare import cuda_is_missing, prepare_export_graph, validate_export_shape
        from rfdetr.export.registry import resolve_exporter

        # Every format builds its example batch from this, so it is checked before any exporter is imported.
        format, export_batch_size, export_max_batch_size = RFDETR._resolve_export_batch(
            format, batch_size, dynamic_batch, max_batch_size
        )
        for keyword, requested in (
            ("trt_metadata", trt_metadata),
            ("trt_hardware_compatibility", trt_hardware_compatibility is not None),
            ("trt_version_compatible", trt_version_compatible),
            ("trt_timing_cache", trt_timing_cache is not None),
        ):
            if requested and format != "tensorrt":
                warnings.warn(
                    f"`{keyword}` is only used for format='tensorrt' (got format={format!r}). "
                    "This argument is ignored.",
                    UserWarning,
                    stacklevel=2,
                )
        backend, soc = _resolve_export_backend(format, backend, soc)
        # Refuse a statically impossible request from the registry's own capability data, before resolving the
        # exporter imports the format's heavy optional dependency (coremltools, executorch, openvino, ...) and long
        # before the user pays for a full DINOv2 forward pass.
        reject_unsupported_dynamic_batch(format, dynamic_batch=dynamic_batch)
        if getattr(self, "_optimized_inplace", False) or self.model.model is None:
            raise RuntimeError(
                "RFDETR.export() is not available after inplace optimization. "
                "The original model has been cleared. Create a new RFDETR instance."
            )
        # The shape needs only the model's configuration, so it is checked with the arguments above, before the exporter
        # is resolved.
        shape = validate_export_shape(
            shape,
            patch_size,
            self.model_config,
            self.model.resolution,
            resolve_patch_size=_resolve_patch_size,
            validate_shape_dims=_validate_shape_dims,
        )
        exporter_class = resolve_exporter(format)
        # The exporter class owns its configuration: it picks the settings its format reads out of this method's
        # union-of-every-format signature and drops the rest, so no dispatcher here has to know which is which.
        config = exporter_class.build_config(
            output_dir=Path(output_dir),
            output_name=output_name,
            variant_name=getattr(self, "size", None),
            backbone_only=backbone_only,
            dynamic_batch=dynamic_batch,
            verbose=verbose,
            notes=notes,
            opset_version=opset_version,
            backend=backend,
            soc=soc,
            fp16=fp16,
            coreml_precision=coreml_precision,
            coreml_neural_engine=coreml_neural_engine,
            coreai_precision=coreai_precision,
            openvino_precision=openvino_precision,
            openvino_static_shape=openvino_static_shape,
            quantization=quantization,
            calibration_data=calibration_data,
            max_images=max_images,
            int8_keep_mlp_float=int8_keep_mlp_float,
            batch_size=export_batch_size,
            max_batch_size=export_max_batch_size,
            trt_metadata=trt_metadata,
            trt_hardware_compatibility=trt_hardware_compatibility,
            trt_version_compatible=trt_version_compatible,
            trt_timing_cache=trt_timing_cache,
        )
        # Constructing the exporter validates the format's own settings (precision, quantization, notes, ...), then
        # warns about the ones it ignores.
        exporter = exporter_class(config)
        # The request holds up; now the host must too. A missing install is refused here rather than inside the
        # conversion, which is reached only after prepare_export_graph's full forward pass below. It follows every check
        # of the request above, so an invalid request is reported as one whether or not the format's dependency happens
        # to be installed: installing an extra would not help it. The configuration-dependent check comes last, once the
        # packages it may import are known to be there. It runs on the model's GPU, which the conversion below builds
        # on, so a GPU check reads that one on a host with several.
        exporter_class.check_dependencies()
        device = self.model.device
        with _export_device_scope(device):
            exporter.check_environment()
        logger.info(f"Exporting model to {format} format")

        # Move the live model to CPU before deepcopying and keep it there during export. ``nn.Module.to(...)`` mutates
        # in place, so this frees GPU memory for the local export copy, ONNX tracing, TFLite conversion, and any
        # calibration tensors. The ``finally`` block restores the live model even if the copy, export or conversion
        # raises, or leaves it on the CPU with a warning when the device has no room for it. The copy runs on, and the
        # live model returns to, the configured device, or the CPU when that is a CUDA device this host does not have;
        # ``prepare_export_graph`` gets the configured one, so it reports the fallback.
        # Both moves go through ``_locked_move``: they rewrite the parameters a concurrent first ``predict()`` may be
        # moving to the accelerator at the same time. The span between them is not locked — a ``predict()`` arriving
        # mid-export can move the weights back onto the accelerator, costing this staging its freed memory.
        run_device = "cpu" if cuda_is_missing(device) else device
        model = None
        try:
            self.model.model = _locked_move(self.model.model, "cpu")
            model = deepcopy(self.model.model)
            model.to(run_device)
            os.makedirs(output_dir, exist_ok=True)
            from rfdetr.export._runtime.metadata import metadata_from_model

            try:
                metadata = metadata_from_model(
                    self,
                    format=format,
                    shape=shape,
                    batch_size=export_batch_size,
                    dynamic_batch=dynamic_batch,
                    backbone_only=backbone_only,
                    backend=backend,
                    max_batch_size=export_max_batch_size,
                )
            except ValidationError as error:
                logger.warning(
                    "Could not capture inference metadata: %s. Export will proceed without inference metadata; "
                    "load the artifact with RFDETRInference(metadata=<json>).",
                    error,
                    exc_info=True,
                )
                metadata = None

            graph = prepare_export_graph(
                model,
                self.model_config,
                shape=shape,
                device=device,
                infer_dir=infer_dir,
                batch_size=export_batch_size,
                dynamic_batch=dynamic_batch,
                backbone_only=backbone_only,
                metadata=metadata,
            )
            # The graph is on CPU by contract and carries no device, so an exporter that builds on the GPU follows
            # torch.cuda.current_device(): Torch-TensorRT's default device is that one, and the native TensorRT
            # exporter's capability and metadata probes read it. Make it the GPU the model is configured for, so a model
            # on cuda:1 is not built on GPU 0. A no-op when it is already current; a CPU-configured model keeps the
            # caller's current device.
            with _export_device_scope(device):
                return exporter(graph)
        except BaseException:
            # The live model needs back the memory the copy may still hold: all of it after a failed forward pass, part
            # of it after a failed move, which ``nn.Module.to()`` does not undo. The copy is moved rather than dropped,
            # because the traceback of this error keeps it alive.
            if model is not None:
                model.to("cpu")
            raise
        finally:
            try:
                self.model.model = _locked_move(self.model.model, run_device)
            except RuntimeError:
                # Out of memory: another process took it, or the traceback of a failed export still holds tensors.
                # Raising here would replace that export's error, or lose the path of a finished artifact. On the CPU,
                # where a new model starts too, the weights are whole and the next ``predict()`` moves them.
                self.model.model = _locked_move(self.model.model, "cpu")
                logger.warning(
                    "Could not move the model back to %s after the export; the next predict() moves it from the CPU.",
                    run_device,
                    exc_info=True,
                )
