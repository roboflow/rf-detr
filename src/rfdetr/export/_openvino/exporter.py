# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------

"""Direct PyTorch → OpenVINO IR export."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import nn

from rfdetr.export._naming import append_backbone_marker, resolve_export_stem
from rfdetr.export._openvino.quantize import VALID_QUANTIZATIONS, quantize_int8
from rfdetr.export._runtime.calibration_checks import check_calibration_data
from rfdetr.export._runtime.metadata import ExportMetadata, positional_metadata
from rfdetr.export.base import ExportConfig, Exporter
from rfdetr.export.prepare import ExportGraph
from rfdetr.utilities.logger import get_logger

logger = get_logger()


def _check_openvino_available() -> None:
    """Verify that ``openvino`` is importable.

    Shared by :class:`OpenVINOExporter` and :class:`~rfdetr.export._openvino.inference.OpenVINOInference`
    so both surface the same actionable message and tests can monkeypatch a single choke point instead
    of relying on ``openvino`` actually being absent from the environment.

    Raises:
        ImportError: If ``openvino`` cannot be imported.
    """
    try:
        import openvino  # noqa: F401
    except ImportError as error:
        raise ImportError('OpenVINO requires `openvino`. Install it with: pip install "rfdetr[openvino]"') from error


def _has_dynamic_batch(path: Path) -> bool:
    """Read the saved IR to determine whether its statically ranked input accepts a dynamic batch."""
    _check_openvino_available()
    import openvino as ov

    shape = ov.Core().read_model(path).input(0).partial_shape
    return shape.rank.is_static and not shape[0].is_static


def _model_info(metadata: ExportMetadata) -> dict[str, Any]:
    """Build the OpenVINO Model API ``model_info`` entries that describe the IR's preprocessing.

    Args:
        metadata: Inference metadata of the exported detector.

    Returns:
        The ``model_info`` keys and their values.

    Examples:
        >>> from rfdetr.export._runtime.metadata import ExportMetadata
        >>> metadata = ExportMetadata(
        ...     format="openvino", task="detect", input_shape=(1, 3, 8, 8), outputs={"pred_boxes": 0, "pred_logits": 1},
        ...     means=[0.485, 0.456, 0.406], stds=[0.229, 0.224, 0.225], class_names=["cat", "traffic light"],
        ...     class_id_to_name={1: "cat", 2: "traffic light"}, num_classes=3, num_select=1, trace_alpha=0.2,
        ...     patch_size=14, num_windows=1,
        ... )
        >>> info = _model_info(metadata)
        >>> info["mean_values"], info["scale_values"]
        ([123.675, 116.28, 103.53], [58.395, 57.12, 57.375])
        >>> info["labels"]
        ['NotDefined_000', 'cat', 'traffic_light', 'NotDefined_003']
    """
    labels = [
        metadata.class_id_to_name.get(class_id, f"NotDefined_{class_id:03d}")
        for class_id in range(metadata.num_classes + 1) # +1 because class_id 0 is background
    ]
    return {
        "model_type": "rfdetr",
        "reverse_input_channels": len(metadata.means) == 3,
        "resize_type": "standard",
        "interpolation_mode": "LINEAR",
        "mean_values": [round(mean * 255, 3) for mean in metadata.means],
        "scale_values": [round(std * 255, 3) for std in metadata.stds],
        "labels": [label.replace(" ", "_") for label in labels],
    }


@dataclass(frozen=True, slots=True)
class OpenVINOConfig(ExportConfig):
    """Settings for ``format="openvino"``.

    Attributes:
        precision: ``"float32"``, ``"float16"``, or ``None`` to keep OpenVINO's own FP16 compression default.
        quantization: ``None`` / ``"fp32"`` write the converted IR; ``"int8"`` compresses it with NNCF first.
        calibration_data: Representative images the INT8 activation ranges are collected from. Required for
            ``"int8"``, unused otherwise.
        max_images: Maximum images read from a *calibration_data* directory.
        static_input_shape: Fix all input dimensions to the tracing tensor's shape.
    """

    precision: str | None = None
    quantization: str | None = None
    calibration_data: Any = None
    max_images: int = 100
    static_input_shape: bool = False


class ModelWrapper(nn.Module):
    """Normalize an export-mode RF-DETR forward into a plain tensor tuple for ``openvino.convert_model``.

    The wrapped *model* must already be switched into export mode by the caller (see
    :class:`OpenVINOExporter`) -- ``forward_export`` always returns a
    tuple of tensors for the full detector (``(dets, labels)`` / ``(dets, labels, masks)`` /
    ``(dets, labels, keypoints)``), and the backbone-only export graph
    (:class:`rfdetr.export._backend._BackboneExport`) returns a plain list of tensors. A dict output
    only reaches this wrapper when the caller forgot the mode-switch -- that is a caller bug, not a
    shape this wrapper can flatten, so it raises instead of silently dropping keys.
    """

    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
        output = self.model(x)
        if isinstance(output, (list, tuple)):
            return tuple(output)
        if isinstance(output, dict):
            raise NotImplementedError(
                f"OpenVINO export received a dict-valued model output (keys={sorted(output)}); this "
                "means the model was not switched into export mode before wrapping (forward_export "
                "always returns a tuple/list). Call model.export() before wrapping."
            )
        raise TypeError(f"Unsupported model output type for OpenVINO export: {type(output)!r}")


class OpenVINOExporter(Exporter[OpenVINOConfig]):
    """Convert a prepared graph straight to OpenVINO IR, with no ONNX step in between.

    The conversion runs as a short sequence of steps, each its own method: import OpenVINO's converters, create
    the output directory, resolve the artifact name, translate *precision* into OpenVINO's compression flag,
    wrap the graph for tracing, then convert and save the ``.xml``/``.bin`` pair.

    Note:
        Output tensor names in the saved IR are OpenVINO-inferred, not renamed to ``dets``/``labels``/etc. --
        consumers must match outputs by **position**, mirroring the CoreML export's naming limitation.
        The inference metadata records a dynamic batch axis (``-1``) when the saved IR's batch axis is dynamic, which
        is what lets ``RFDETRInference`` predict several images in one call.

    Examples:
        Requires the optional ``openvino`` dependency and a prepared graph, so this is documentation only
        (not a doctest):

        ```python
        OpenVINOExporter(OpenVINOConfig(variant_name="rfdetr-small"))(graph)
        # -> PosixPath('output/rfdetr-small.xml')
        ```
    """

    config_class = OpenVINOConfig
    setting_names = {
        "precision": "openvino_precision",
        "quantization": "quantization",
        "calibration_data": "calibration_data",
        "max_images": "max_images",
        "static_input_shape": "openvino_static_shape",
    }
    format = "openvino"
    display_name = "OpenVINO"
    dynamic_batch_reason = "(omit dynamic_batch; the IR is dynamic unless openvino_static_shape=True)."
    pip_extra = "openvino"
    notes_reason = "OpenVINO IR has no ONNX-style metadata slot"

    def _check_capabilities(self) -> None:
        """Refuse an unrecognized *precision* or quantization mode, or an INT8 request that cannot calibrate.

        All of these are judged before the forward pass. Static INT8 derives its activation ranges from the data it is
        shown, so missing calibration data is a refusal rather than a default: absent or out-of-domain data produces
        a model that loads, runs, and is quietly wrong. What can be judged from the configuration alone -- a path that
        does not exist, a directory without images, a file that is not ``.npy``, an array that is not a non-empty
        rank-4 float array, a *max_images* that is not a positive integer -- is judged here too.

        Raises:
            ValueError: If *precision* is not ``"float32"``, ``"float16"``, or ``None``; if *quantization* is not a
                recognized mode; or if it is ``"int8"`` without usable *calibration_data*.
        """
        super()._check_capabilities()
        if self.config.precision not in (None, "float32", "float16"):
            raise ValueError(f"precision must be 'float32', 'float16', or None, got {self.config.precision!r}")
        if self.config.quantization not in VALID_QUANTIZATIONS:
            raise ValueError(
                f"Unsupported quantization mode {self.config.quantization!r} for format='openvino'. "
                f"Choose from: {sorted(q for q in VALID_QUANTIZATIONS if q is not None)}."
            )
        if self.config.quantization == "int8" and self.config.calibration_data is None:
            raise ValueError(
                "quantization='int8' requires calibration_data: a directory of representative images, a .npy path, "
                "or a preprocessed array. Static quantization reads activation ranges from this data, so there is "
                "no meaningful default."
            )
        if self.config.quantization == "int8":
            check_calibration_data(self.config.calibration_data, max_images=self.config.max_images)

    @classmethod
    def check_dependencies(cls) -> None:
        """Verify ``openvino`` is installed.

        Raises:
            ImportError: If ``openvino`` is not installed.
        """
        _check_openvino_available()

    def _import_converters(self) -> tuple[Callable[..., Any], Callable[..., Any]]:
        """Verify ``openvino`` is installed and return the two entry points the conversion needs.

        Imported here rather than at module scope so ``format="openvino"`` is the only export path that pays
        for the (optional, heavy) dependency.

        Returns:
            The ``(convert_model, save_model)`` pair from the ``openvino`` package.

        Raises:
            ImportError: If ``openvino`` is not installed.
        """
        _check_openvino_available()
        from openvino import convert_model, save_model

        return convert_model, save_model

    def _prepare_output_dir(self) -> Path:
        """Create the configured output directory if it does not exist yet.

        Returns:
            The directory the ``.xml``/``.bin`` pair is written into.
        """
        output_dir = Path(self.config.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        return output_dir

    def _resolve_export_name(self, *, backbone_only: bool) -> str:
        """Resolve the filename stem the ``.xml`` and its companion ``.bin`` share.

        ``quantization="int8"`` appends ``_int8`` so the quantized IR does not overwrite the FP32 one a previous export
        wrote under the same name -- NNCF changes the activation arithmetic, which is the kind of detail the filename
        encodes. An *output_name* is written verbatim, so a caller who gives one owns the collision.
        ``openvino_precision`` stays out of the name: it only picks how weights are stored.

        Args:
            backbone_only: Whether the graph is a backbone-only export.

        Returns:
            The artifact name, without extension.
        """
        stem, is_custom = resolve_export_stem(
            self.config.variant_name,
            self.config.output_name,
            default="backbone_model" if backbone_only else "inference_model",
        )
        if self.config.quantization == "int8" and not is_custom:
            stem = f"{stem}_int8"
        return append_backbone_marker(
            stem,
            backbone_only=backbone_only,
            named=bool(self.config.variant_name or self.config.output_name),
        )

    def _resolve_compress_to_fp16(self) -> bool:
        """Translate the configured *precision* into ``save_model``'s ``compress_to_fp16`` flag.

        ``compress_to_fp16`` controls IR *storage* precision only -- execution precision still depends on the
        compiled device and is not guaranteed to match eager PyTorch on non-CPU devices. ``None`` keeps
        OpenVINO's own compressing default, which ``"float16"`` states explicitly, and only ``"float32"`` turns
        compression off.

        The mapping spells out all three legal values rather than testing one of them, so a value that reached here
        without :meth:`_check_capabilities` refusing it raises :class:`KeyError` instead of silently compressing a
        model the caller asked to keep in FP32.

        Returns:
            Whether weights are stored compressed to FP16.

        Raises:
            KeyError: If *precision* is not one of ``None``, ``"float16"``, or ``"float32"``.
        """
        return {None: True, "float16": True, "float32": False}[self.config.precision]

    def _prepare_module_for_tracing(self, graph: ExportGraph) -> tuple[ModelWrapper, torch.Tensor]:
        """Announce the conversion, then move the graph onto CPU and wrap it for ``convert_model``.

        ``convert_model`` traces on CPU, and :class:`ModelWrapper` normalizes the export-mode forward's
        tuple/list output into the plain tensor tuple the converter accepts.

        Args:
            graph: The prepared model and its graph metadata.

        Returns:
            The wrapped model and the example input tensor, both on CPU and in eval mode.
        """
        if self.config.verbose:
            logger.info("Converting PyTorch model to OpenVINO IR...")
            logger.info(f"Input shape: {graph.input_tensors.shape}")

        model = graph.model.eval().cpu()
        wrapped_model = ModelWrapper(model)
        wrapped_model.eval()
        return wrapped_model, graph.input_tensors.cpu()

    def _convert_and_save(
        self,
        converters: tuple[Callable[..., Any], Callable[..., Any]],
        wrapped_model: ModelWrapper,
        input_tensors: torch.Tensor,
        output_xml: Path,
        *,
        compress_to_fp16: bool,
        metadata: ExportMetadata | None = None,
    ) -> None:
        """Trace *wrapped_model* into an IR graph and write it to *output_xml* (plus its ``.bin``).

        Args:
            converters: The ``(convert_model, save_model)`` pair from :meth:`_import_converters`.
            wrapped_model: The CPU, eval-mode module to trace.
            input_tensors: Example input the conversion traces with.
            output_xml: Destination path for the IR graph; the weights land beside it as ``.bin``.
            compress_to_fp16: Whether to store the weights compressed to FP16.
            metadata: Inference metadata of a full detector, written into the IR's ``rt_info`` under
                ``model_info`` (see :func:`_model_info`). ``None`` or a backbone-only export writes none.

        Raises:
            ImportError: If ``convert_model``'s lazy submodule imports fail on a partial/ABI-mismatched install, or
                if ``quantization="int8"`` was requested without ``nncf`` installed.
            NotImplementedError: If the model was not switched into export mode first (see :class:`ModelWrapper`).
            TypeError: If the model's forward returns an output type :class:`ModelWrapper` cannot wrap.
            ValueError: If the conversion rejects an argument.
            RuntimeError: If conversion or saving otherwise fails.
        """
        convert_model, save_model = converters
        try:
            with torch.no_grad():
                if self.config.static_input_shape and self.config.quantization != "int8":
                    ov_model = convert_model(
                        wrapped_model, input=list(input_tensors.shape), example_input=input_tensors
                    )
                else:
                    ov_model = convert_model(wrapped_model, example_input=input_tensors)
            if self.config.quantization == "int8":
                _, channels, height, width = input_tensors.shape
                ov_model = quantize_int8(
                    ov_model,
                    self.config.calibration_data,
                    height=int(height),
                    width=int(width),
                    channels=int(channels),
                    max_images=self.config.max_images,
                )
                # NNCF collects activation ranges from one image at a time.
                if self.config.static_input_shape:
                    ov_model.reshape(list(input_tensors.shape))
            if metadata is not None and metadata.task != "backbone":
                for key, value in _model_info(metadata).items():
                    ov_model.set_rt_info(value, ["model_info", key])
            save_model(ov_model, str(output_xml), compress_to_fp16=compress_to_fp16)
        except (ImportError, NotImplementedError, TypeError, ValueError):
            # ImportError: convert_model lazily imports private submodules that can still fail on a
            # partial/ABI-mismatched install even after the top-level `openvino` import succeeded.
            # NotImplementedError/TypeError: raised by ModelWrapper.forward's own documented contract
            # (dict output / unsupported output type) -- must reach the caller as-is, not be relabeled
            # RuntimeError by the broad except below. Mirrors the CoreML exporter's passthrough tier.
            raise
        except Exception as e:
            logger.exception("OpenVINO export failed")
            raise RuntimeError(f"Failed to export model to OpenVINO IR: {e}") from e

    def _convert(self, graph: ExportGraph) -> str:
        """Write the ``.xml``/``.bin`` IR pair and return the ``.xml`` path."""
        converters = self._import_converters()
        output_dir = self._prepare_output_dir()
        export_name = self._resolve_export_name(backbone_only=graph.backbone_only)
        output_xml = output_dir / f"{export_name}.xml"
        output_bin = output_dir / f"{export_name}.bin"
        compress_to_fp16 = self._resolve_compress_to_fp16()

        wrapped_model, input_tensors = self._prepare_module_for_tracing(graph)
        self._convert_and_save(
            converters,
            wrapped_model,
            input_tensors,
            output_xml,
            compress_to_fp16=compress_to_fp16,
            metadata=graph.metadata,
        )

        if self.config.verbose:
            logger.info(f"✓ OpenVINO IR model saved to {output_xml}")
            logger.info(f"✓ Model binary saved to {output_bin}")
        return str(output_xml)

    def _metadata_for_artifact(self, metadata: ExportMetadata, path: Path) -> ExportMetadata:
        """Record positional outputs and the saved IR's dynamic batch without changing spatial preprocessing."""
        metadata = positional_metadata(metadata)
        if _has_dynamic_batch(path):
            metadata = metadata.model_copy(update={"input_shape": (-1, *metadata.input_shape[1:])})
        return metadata
