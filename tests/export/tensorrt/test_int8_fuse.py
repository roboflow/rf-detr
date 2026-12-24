# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Tests for the INT8 graph rewrites that save TensorRT kernels.

Every rewrite runs on a small graph named and shaped like the part of an RF-DETR INT8 graph it looks for. The graph is
run in ONNX Runtime before and after, with FP16 widened to FP32 so that only real differences show.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from rfdetr import RFDETRNano
from rfdetr.export._tensorrt import exporter as tensorrt_export
from rfdetr.export._tensorrt import fuse, quantize
from rfdetr.utilities.reproducibility import seed_all
from tests._markers import _requires_onnx_and_onnxruntime, _requires_onnxconverter_common

__doctest_requires__ = {
    ("_GraphBuilder*", "_*_graph", "_with_*", "_widened", "_outputs", "_fused", "_assert_same_function"): [
        "onnx",
        "onnxruntime",
    ]
}

#: Node-name prefixes of the real graph, which the rewrites use as anchors.
EMBEDDINGS = "/backbone/backbone.0/encoder/encoder/embeddings/"
#: Node-name prefix of the DINOv2 backbone blocks.
ENCODER = "/backbone/backbone.0/encoder/encoder/encoder/"
#: Node-name prefix of the decoder.
DECODER = "/transformer/decoder/"

#: Largest difference two equal functions may show: FP32 arithmetic noise, or constants rounded to FP16.
TOLERANCES = {np.float32: 2e-5, np.float16: 1e-2}


class _GraphBuilder:
    """Collects nodes and constants into a model; an array given as a node input becomes an initializer.

    Examples:
        >>> build = _GraphBuilder()
        >>> total = build.node("Add", [build.input("x", [1, 2]), np.ones(2)], "/sum/Add")
        >>> model = build.model({"y": total})
        >>> [node.name for node in model.graph.node], model.graph.output[0].name
        (['/sum/Add', 'y_out'], 'y')
    """

    def __init__(self, dtype: type = np.float32, batch: int = 1) -> None:
        self.dtype, self.batch = dtype, batch
        self.random = np.random.default_rng(7)
        self.nodes: list[Any] = []
        self.inputs: list[Any] = []
        self.initializers: list[Any] = []

    def input(self, name: str, shape: list[int], *, integer: bool = False) -> str:
        """Declare a graph input of the graph's float type, or of INT64, and return its name.

        Examples:
            >>> _GraphBuilder().input("x", [1, 2])
            'x'
        """
        from onnx import helper

        kind = helper.np_dtype_to_tensor_dtype(np.dtype(np.int64 if integer else self.dtype))
        self.inputs.append(helper.make_tensor_value_info(name, kind, shape))
        return name

    def weights(self, *shape: int, scale: float = 1.0) -> NDArray[Any]:
        """Return seeded random weights in the graph's float type.

        Examples:
            >>> _GraphBuilder().weights(2, 3).shape
            (2, 3)
        """
        return (self.random.standard_normal(shape) * scale).astype(self.dtype)

    def node(self, op_type: str, inputs: list[Any], name: str, outputs: int = 1, **attributes: Any) -> Any:
        """Add a node and return its output name, or the list of them when *outputs* is above 1.

        Examples:
            >>> build = _GraphBuilder()
            >>> build.node("Split", [build.input("x", [2])], "/Split", outputs=2, axis=0, num_outputs=2)
            ['/Split_output_0', '/Split_output_1']
        """
        from onnx import helper, numpy_helper

        names = []
        for index, value in enumerate(inputs):
            if not isinstance(value, str):
                array = np.asarray(value)
                array = array.astype(self.dtype) if array.dtype.kind == "f" else array
                value = f"{name}_constant_{index}"
                self.initializers.append(numpy_helper.from_array(array, value))
            names.append(value)
        results = [f"{name}_output_{index}" for index in range(outputs)]
        self.nodes.append(helper.make_node(op_type, names, results, name, **attributes))
        return results[0] if outputs == 1 else results

    def reshape(self, tensor: str, shape: list[int], name: str) -> str:
        """Add a ``Reshape`` to a constant shape.

        Examples:
            >>> build = _GraphBuilder()
            >>> build.reshape(build.input("x", [2, 3]), [3, 2], "/Reshape")
            '/Reshape_output_0'
        """
        return str(self.node("Reshape", [tensor, np.array(shape, np.int64)], name))

    def norm(self, tensor: str, width: int, name: str) -> str:
        """Add a ``LayerNormalization`` over the last axis with random scale and bias.

        Examples:
            >>> build = _GraphBuilder()
            >>> build.norm(build.input("x", [2, 3]), 3, "/norm")
            '/norm/LayerNormalization_output_0'
        """
        inputs = [tensor, self.weights(width), self.weights(width)]
        return str(self.node("LayerNormalization", inputs, f"{name}/LayerNormalization", axis=-1, epsilon=1e-6))

    def quantize(self, tensor: str) -> str:
        """Add an INT8 ``QuantizeLinear``/``DequantizeLinear`` pair.

        Examples:
            >>> build = _GraphBuilder()
            >>> build.quantize(build.input("x", [2, 3]))
            'x_DQ_output_0'
        """
        step = [np.array(0.03), np.array(0, np.int8)]
        integers = self.node("QuantizeLinear", [tensor, *step], f"{tensor}_Q")
        return str(self.node("DequantizeLinear", [integers, *step], f"{tensor}_DQ"))

    def int8_weight(self, rows: int, columns: int, name: str) -> str:
        """Add a per-column INT8 weight read through a ``DequantizeLinear``.

        Examples:
            >>> _GraphBuilder().int8_weight(4, 3, "/fc")
            '/fc_weight_DQ_output_0'
        """
        values = self.random.integers(-127, 128, (rows, columns)).astype(np.int8)
        scales = self.random.uniform(0.001, 0.01, columns)
        inputs = [values, scales, np.zeros(columns, np.int8)]
        return str(self.node("DequantizeLinear", inputs, f"{name}_weight_DQ", axis=1))

    def linear(self, tensor: str, rows: int, columns: int, name: str, *, int8: bool = False) -> str:
        """Add a ``MatMul`` and a bias ``Add``, the bias first as the exporter writes it.

        Examples:
            >>> build = _GraphBuilder()
            >>> build.linear(build.input("x", [2, 4]), 4, 3, "/fc")
            '/fc/Add_output_0'
        """
        weight = self.int8_weight(rows, columns, name) if int8 else self.weights(rows, columns, scale=0.3)
        product = self.node("MatMul", [tensor, weight], f"{name}/MatMul")
        return str(self.node("Add", [self.weights(columns), product], f"{name}/Add"))

    def model(self, outputs: dict[str, str]) -> Any:
        """Return the checked model, with *outputs* mapping each graph output's name to the tensor it carries.

        Examples:
            >>> build = _GraphBuilder()
            >>> len(build.model({"y": build.node("Relu", [build.input("x", [2])], "/Relu")}).graph.node)
            2
        """
        import onnx
        from onnx import helper

        kind = helper.np_dtype_to_tensor_dtype(np.dtype(self.dtype))
        exits = [helper.make_node("Cast", [tensor], [name], f"{name}_out", to=kind) for name, tensor in outputs.items()]
        values = [helper.make_tensor_value_info(name, kind, None) for name in outputs]
        graph = helper.make_graph([*self.nodes, *exits], "part", self.inputs, values, self.initializers)
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 19)], ir_version=9)
        model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
        del model.graph.value_info[:]
        onnx.checker.check_model(model, full_check=True)
        return model


def _patch_graph(dtype: type = np.float32, batch: int = 1, *, windows: int = 2, int8: bool = True) -> Any:
    """Build the patch embedding up to the first block: 4 by 6 patches of 2 by 2 pixels cut into windows.

    Examples:
        >>> [value.name for value in _patch_graph().graph.input]
        ['image']
    """
    build, stem = _GraphBuilder(dtype, batch), f"{EMBEDDINGS}patch_embeddings/projection/"
    hidden, rows, columns = 8, 4 // windows, 6 // windows
    image = build.input("image", [batch, 3, 8, 12])
    cut = build.reshape(image, [batch, 3, 4, 2, 6, 2], f"{stem}Cut")
    ordered = build.node("Transpose", [cut], f"{stem}Order", perm=[0, 2, 4, 1, 3, 5])
    flat = build.reshape(ordered, [batch, 24, 12], f"{stem}Rows")
    weight = build.int8_weight(12, hidden, stem) if int8 else build.weights(12, hidden, scale=0.3)
    product = build.node("MatMul", [build.quantize(flat) if int8 else flat, weight], f"{stem}MatMul")
    biased = build.node("Add", [product, build.weights(hidden)], f"{stem}Bias")
    grid = build.reshape(biased, [batch, 4, 6, hidden], f"{stem}Image")
    features = build.node("Transpose", [grid], f"{stem}Channels", perm=[0, 3, 1, 2])
    tokens = build.reshape(features, [batch, hidden, -1], f"{EMBEDDINGS}patch_embeddings/Reshape")
    tokens = build.node("Transpose", [tokens], f"{EMBEDDINGS}patch_embeddings/Transpose", perm=[0, 2, 1])
    token = np.repeat(build.weights(1, 1, hidden), batch, axis=0)
    tokens = build.node("Concat", [token, tokens], f"{EMBEDDINGS}Concat", axis=1)
    tokens = build.node("Add", [tokens, build.weights(1, 25, hidden)], f"{EMBEDDINGS}Add")
    if windows > 1:
        axis = [np.array([1], np.int64)] * 2
        first = build.node("Slice", [tokens, np.array([0]), np.array([1]), *axis], f"{EMBEDDINGS}Slice")
        rest = build.node("Slice", [tokens, np.array([1]), np.array([2**63 - 1]), *axis], f"{EMBEDDINGS}Slice_1")
        shape = [batch * windows, rows, windows, columns, hidden]
        rest = build.reshape(rest, shape, f"{EMBEDDINGS}Reshape_1")
        rest = build.node("Transpose", [rest], f"{EMBEDDINGS}Transpose", perm=[0, 2, 1, 3, 4])
        rest = build.reshape(rest, [batch * windows**2, rows * columns, hidden], f"{EMBEDDINGS}Reshape_2")
        shape = [batch, windows**2, hidden]
        first = build.reshape(
            build.node("Expand", [first, np.array(shape)], f"{EMBEDDINGS}Expand"), [-1, 1, hidden], "/R"
        )
        tokens = build.node("Concat", [first, rest], f"{EMBEDDINGS}Concat_1", axis=1)
    return build.model({"tokens": build.norm(tokens, hidden, f"{ENCODER}layer.0/norm1")})


def _projector_graph(
    dtype: type = np.float32,
    batch: int = 1,
    *,
    windows: int = 2,
    residual: bool = False,
    equal_norms: bool = True,
    activation: str = "Sigmoid",
    branches: int = 1,
) -> Any:
    """Build two backbone feature maps, their norms, and *branches* projectors down to the flattened memory.

    The map is 4 by 6 patches, so swapping its axes changes the result. With *equal_norms* both feature maps go
    through one scale and bias, as RF-DETR's do.

    Examples:
        >>> [value.name for value in _projector_graph().graph.output]
        ['memory0', 'image0']
    """
    build, hidden, width, (height, columns) = _GraphBuilder(dtype, batch), 6, 8, (4, 6)
    stem, rows = "/backbone/backbone.0/", height // windows

    def block(tensor: str, name: str, channels: tuple[int, int], size: int) -> str:
        """Add a convolution, a channels-last norm and a gated activation, as the projector's ``ConvX`` does."""
        weight = build.weights(channels[1], channels[0], size, size, scale=0.3)
        pads = [size // 2] * 4
        tensor = build.node("Conv", [tensor, weight], f"{name}/conv/Conv", kernel_shape=[size] * 2, pads=pads)
        tensor = channels_last_norm(tensor, f"{name}/bn", channels[1])
        return str(build.node("Mul", [tensor, build.node(activation, [tensor], f"{name}/act/S")], f"{name}/act/Mul"))

    def channels_last_norm(tensor: str, name: str, channels: int) -> str:
        """Add a norm over the channels of a channels-first map, between two transposes."""
        tensor = build.norm(build.node("Transpose", [tensor], f"{name}/T", perm=[0, 2, 3, 1]), channels, name)
        return str(build.node("Transpose", [tensor], f"{name}/T_1", perm=[0, 3, 1, 2]))

    scale_and_bias = [build.weights(hidden), build.weights(hidden)]
    maps = []
    for index in range(2):
        tokens = build.input(f"features{index}", [batch * windows**2, 1 + 24 // windows**2, hidden])
        constants = scale_and_bias if equal_norms else [build.weights(hidden), build.weights(hidden)]
        tokens = build.node("LayerNormalization", [tokens, *constants], f"{stem}norm_{index}", axis=-1, epsilon=1e-6)
        cut = [np.array([1]), np.array([2**63 - 1]), np.array([1]), np.array([1])]
        tokens = build.node("Slice", [tokens, *cut], f"{stem}Slice_{index}")
        shape = [batch * windows, windows, rows, columns // windows, hidden]
        tokens = build.node(
            "Transpose", [build.reshape(tokens, shape, f"{stem}A{index}")], f"{stem}T{index}", perm=[0, 2, 1, 3, 4]
        )
        grid = build.reshape(tokens, [batch, height, columns, hidden], f"{stem}B{index}")
        maps.append(build.node("Transpose", [grid], f"{stem}U{index}", perm=[0, 3, 1, 2]))
    outputs = {}
    for branch in range(branches):
        name = f"{stem}projector_{branch}/"
        joined = build.node("Concat", maps, f"{name}Concat", axis=1)
        split = build.node(
            "Split", [block(joined, f"{name}cv1", (2 * hidden, width), 1), np.array([4, 4])], f"{name}Split", 2, axis=1
        )
        inner = block(block(split[1], f"{name}m.0/cv1", (4, 4), 3), f"{name}m.0/cv2", (4, 4), 3)
        if residual:
            inner = build.node("Add", [split[1], inner], f"{name}m.0/Add")
        merged = build.node("Concat", [*split, inner], f"{name}Concat_1", axis=1)
        image = channels_last_norm(block(merged, f"{name}cv2", (12, width), 1), f"{name}norm", width)
        flat = build.reshape(image, [batch, width, -1], f"/transformer/Reshape_{branch}")
        outputs[f"memory{branch}"] = build.node("Transpose", [flat], f"/transformer/T{branch}", perm=[0, 2, 1])
        outputs[f"image{branch}"] = build.node("Relu", [image], f"/segmentation_head/Relu_{branch}")
    return build.model(outputs)


def _cross_attention_graph(
    dtype: type = np.float32, batch: int = 1, *, layers: int = 2, points: int = 2, int8: bool = True
) -> Any:
    """Build *layers* deformable attentions that read one quantized memory, with 2 heads of 4 channels.

    Examples:
        >>> model = _cross_attention_graph(layers=3)
        >>> sum(node.op_type == "GridSample" for node in model.graph.node)
        3
    """
    build, heads, queries, width = _GraphBuilder(dtype, batch), 2, 5, 8
    memory, outputs = build.quantize(build.input("memory", [batch, 24, width])), {}
    for layer in range(layers):
        stem = f"{DECODER}layers.{layer}/cross_attn/"
        query = build.quantize(build.input(f"query{layer}", [batch, queries, width]))
        values = build.linear(memory, width, width, f"{stem}value_proj", int8=int8)
        values = build.node("Transpose", [values], f"{stem}Transpose", perm=[0, 2, 1])
        values = build.reshape(values, [batch * heads, width // heads, 4, 6], f"{stem}Reshape")
        weights = build.linear(query, width, heads * points, f"{stem}attention_weights", int8=int8)
        weights = build.reshape(weights, [batch, queries, heads, points], f"{stem}Reshape_1")
        weights = build.node("Softmax", [weights], f"{stem}Softmax", axis=-1)
        weights = build.node("Transpose", [weights], f"{stem}Transpose_1", perm=[0, 2, 1, 3])
        weights = build.reshape(weights, [batch * heads, 1, queries, points], f"{stem}Reshape_2")
        offsets = build.linear(query, width, heads * points * 2, f"{stem}sampling_offsets", int8=int8)
        offsets = build.reshape(offsets, [batch, queries, heads, points, 2], f"{stem}Reshape_3")
        offsets = build.node("Transpose", [offsets], f"{stem}Transpose_2", perm=[0, 2, 1, 3, 4])
        offsets = build.reshape(offsets, [-1, queries, points, 2], f"{stem}Reshape_4")
        offsets = build.node("Mul", [offsets, np.array(0.2)], f"{stem}Mul")
        sampled = build.node("GridSample", [values, offsets], f"{stem}GridSample", align_corners=0)
        weighted = build.node("Mul", [sampled, weights], f"{stem}Mul_1")
        total = build.node("ReduceSum", [weighted, np.array([-1])], f"{stem}ReduceSum", keepdims=0)
        total = build.reshape(total, [batch, width, queries], f"{stem}Reshape_5")
        outputs[f"attended{layer}"] = build.node("Transpose", [total], f"{stem}Transpose_3", perm=[0, 2, 1])
    return build.model(outputs)


def _self_attention_graph(
    dtype: type = np.float32,
    batch: int = 1,
    *,
    layers: int = 3,
    shared_position: bool = True,
    masked: bool = False,
    gemm_alpha: float = 1.0,
    queries: int = 5,
) -> Any:
    """Build *layers* decoder self-attentions with 2 heads of 4 channels; the first one reads a constant content.

    Examples:
        >>> model = _self_attention_graph()
        >>> sum(node.op_type == "Softmax" for node in model.graph.node)
        3
    """
    build, heads, width = _GraphBuilder(dtype, batch), 2, 8
    constant = np.repeat(build.weights(1, queries, width), batch, axis=0)
    content: Any = constant
    position = build.input("position", [batch, queries, width])
    for layer in range(layers):
        prefix, stem = f"{DECODER}layers.{layer}/", f"{DECODER}layers.{layer}/self_attn/"
        if layer and not shared_position:
            position = build.node("Neg", [position], f"{prefix}Neg")
        mixed = build.node("Add", [content, position], f"{prefix}Add")
        mixed = build.node("Transpose", [mixed], f"{stem}Transpose", perm=[1, 0, 2])
        parts = [build.linear(mixed, width, width, f"{stem}q"), build.linear(mixed, width, width, f"{stem}k")]
        if layer:
            turned = build.node("Transpose", [content], f"{stem}Transpose_1", perm=[1, 0, 2])
            parts.append(build.linear(turned, width, width, f"{stem}v"))
        split = []
        for index, part in enumerate(parts):
            part = build.reshape(part, [queries, batch * heads, width // heads], f"{stem}Reshape_{index}")
            part = build.node("Transpose", [part], f"{stem}T_{index}", perm=[1, 0, 2])
            split.append(build.reshape(part, [batch, heads, queries, width // heads], f"{stem}Heads_{index}"))
        key = build.node("Transpose", [split[1]], f"{stem}Transpose_5", perm=[0, 1, 3, 2])
        scaled = [
            build.node("Mul", [part, np.array([0.7 + 0.2 * i])], f"{stem}Mul_{i}")
            for i, part in enumerate((split[0], key))
        ]
        scores = build.node("MatMul", scaled, f"{stem}MatMul_3")
        if masked:
            scores = build.node("Add", [scores, build.weights(queries, queries)], f"{stem}Mask")
        shares = build.node("Softmax", [scores], f"{stem}Softmax", axis=-1)
        values: Any = split[2] if layer else build.weights(batch, heads, queries, width // heads)
        attended = build.node("MatMul", [shares, values], f"{stem}MatMul_4")
        attended = build.node("Transpose", [attended], f"{stem}Transpose_6", perm=[2, 0, 1, 3])
        attended = build.reshape(attended, [queries * batch, width], f"{stem}Reshape_6")
        weights = [build.weights(width, width, scale=0.3), build.weights(width)]
        attended = build.node("Gemm", [attended, *weights], f"{stem}Gemm", transB=1, alpha=gemm_alpha, beta=1.0)
        attended = build.reshape(attended, [queries, batch, width], f"{stem}Reshape_7")
        attended = build.node("Transpose", [attended], f"{stem}Transpose_7", perm=[1, 0, 2])
        content = build.node("Add", [content, attended], f"{prefix}Add_1")
    return build.model({"decoded": content})


def _layer_scale_graph(
    dtype: type = np.float32, batch: int = 1, *, int8: bool = True, gamma: Any = None, reshape: list[int] | None = None
) -> Any:
    """Build one projection followed by its bias, an optional ``Reshape`` to *reshape* and a LayerScale ``Mul`` by
    *gamma*.

    Examples:
        >>> [node.op_type for node in _layer_scale_graph(int8=False).graph.node]
        ['MatMul', 'Add', 'Mul', 'Cast']
    """
    build, name = _GraphBuilder(dtype, batch), f"{ENCODER}layer.0/"
    tokens = build.linear(build.input("x", [batch, 5, 8]), 8, 4, f"{name}mlp/fc2", int8=int8)
    if reshape is not None:
        tokens = build.reshape(tokens, reshape, f"{name}Reshape")
    factors = np.array([0.5, -0.25, 1.5, -2.0]) if gamma is None else np.asarray(gamma, np.float64)
    return build.model({"y": build.node("Mul", [tokens, factors], f"{name}layer_scale1/Mul")})


#: One graph per rewrite, under the name :func:`fuse.fuse_kernels` counts it by, with the count expected of it.
PARTS = [
    pytest.param(_patch_graph, "window_patches", 1, id="window_patches"),
    pytest.param(_projector_graph, "projectors", 1, id="projectors"),
    pytest.param(_cross_attention_graph, "shared_projections", 3, id="shared_projections"),
    pytest.param(_cross_attention_graph, "point_sums", 2, id="point_sums"),
    pytest.param(_self_attention_graph, "self_attentions", 3, id="self_attentions"),
    pytest.param(_layer_scale_graph, "layer_scales", 1, id="layer_scales"),
]


def _widened(model: Any) -> Any:
    """Return a copy of *model* that computes in FP32 with the values its FP16 constants hold.

    Examples:
        >>> widened = _widened(_layer_scale_graph(np.float16))
        >>> {init.data_type for init in widened.graph.initializer} <= {1, 3}  # FP32 and INT8
        True
    """
    from onnx import TensorProto, helper, numpy_helper

    copy = type(model)()
    copy.CopyFrom(model)
    for init in copy.graph.initializer:
        if init.data_type == TensorProto.FLOAT16:
            init.CopyFrom(numpy_helper.from_array(numpy_helper.to_array(init).astype(np.float32), init.name))
    for value in (*copy.graph.input, *copy.graph.output):
        if value.type.tensor_type.elem_type == TensorProto.FLOAT16:
            value.type.tensor_type.elem_type = TensorProto.FLOAT
    for node in copy.graph.node:
        for attribute in node.attribute:
            if node.op_type == "Cast" and attribute.name == "to" and attribute.i == TensorProto.FLOAT16:
                attribute.CopyFrom(helper.make_attribute("to", TensorProto.FLOAT))
            if node.op_type == "Constant" and attribute.t.data_type == TensorProto.FLOAT16:
                values = numpy_helper.to_array(attribute.t).astype(np.float32)
                attribute.CopyFrom(helper.make_attribute("value", numpy_helper.from_array(values)))
    del copy.graph.value_info[:]
    return copy


def _outputs(model: Any, feeds: dict[str, NDArray[Any]] | None = None) -> dict[str, NDArray[Any]]:
    """Run *model*, widened to FP32, on *feeds* or on seeded random inputs; return its outputs by name.

    Examples:
        >>> _outputs(_layer_scale_graph())["y"].shape
        (1, 5, 4)
    """
    import onnxruntime

    options = onnxruntime.SessionOptions()
    # The higher levels turn an INT8 weight's MatMul into one that also quantizes its activation.
    options.graph_optimization_level = onnxruntime.GraphOptimizationLevel.ORT_ENABLE_BASIC
    data = _widened(model).SerializeToString()
    session = onnxruntime.InferenceSession(data, options, providers=["CPUExecutionProvider"])
    random = np.random.default_rng(11)
    feeds = feeds or {i.name: random.standard_normal(i.shape).astype(np.float32) for i in session.get_inputs()}
    names = [output.name for output in session.get_outputs()]
    return dict(zip(names, session.run(names, feeds)))


def _fused(model: Any) -> tuple[Any, dict[str, int]]:
    """Return a rewritten copy of *model*, checked as valid ONNX, and what :func:`fuse.fuse_kernels` counted.

    Examples:
        >>> _fused(_layer_scale_graph())[1]["layer_scales"]
        1
    """
    import onnx

    copy = type(model)()
    copy.CopyFrom(model)
    counts = fuse.fuse_kernels(copy)
    onnx.checker.check_model(copy, full_check=True)
    onnx.shape_inference.infer_shapes(copy, strict_mode=True)
    return copy, counts


def _assert_same_function(model: Any, fused: Any, tolerance: float) -> None:
    """Assert that two models have the same interface and the same outputs within *tolerance*.

    Examples:
        >>> model = _layer_scale_graph()
        >>> _assert_same_function(model, model, 0.0)
    """
    assert [list(model.graph.input), list(model.graph.output)] == [list(fused.graph.input), list(fused.graph.output)]
    before, after = _outputs(model), _outputs(fused)
    for name, expected in before.items():
        np.testing.assert_allclose(after[name], expected, rtol=0, atol=tolerance, err_msg=name)


def _ops(model: Any) -> Counter[str]:
    """Count the node types of *model*.

    Examples:
        >>> _ops(_layer_scale_graph())["Mul"]
        1
    """
    return Counter(node.op_type for node in model.graph.node)


def _constants(model: Any) -> dict[str, NDArray[Any]]:
    """Map the initializers of *model* to their values.

    Examples:
        >>> sorted(values.ndim for values in _constants(_layer_scale_graph(int8=False)).values())
        [1, 1, 2]
    """
    from onnx import numpy_helper

    return {init.name: numpy_helper.to_array(init) for init in model.graph.initializer}


def _with_output(model: Any, node_name: str, *, through: str = "graph") -> Any:
    """Return a copy of *model* that also outputs what the node called *node_name* computes.

    The tensor is either a graph output itself or captured by both branches of an ``If`` (*through* ``"subgraph"``).

    Examples:
        >>> model = _with_output(_layer_scale_graph(), f"{ENCODER}layer.0/mlp/fc2/Add", through="subgraph")
        >>> model.graph.output[-1].name, model.graph.node[-1].op_type
        ('tapped', 'If')
    """
    import onnx
    from onnx import helper, numpy_helper

    copy = type(model)()
    copy.CopyFrom(model)
    tensor = next(node.output[0] for node in copy.graph.node if node.name == node_name)
    kind = copy.graph.output[0].type.tensor_type.elem_type
    if through == "graph":
        copy.graph.output.append(helper.make_tensor_value_info(tensor, kind, None))
    else:
        branches = [
            helper.make_graph(
                [helper.make_node(op, [tensor], [f"{op}_out"])],
                op,
                [],
                [helper.make_tensor_value_info(f"{op}_out", kind, None)],
            )
            for op in ("Identity", "Neg")
        ]
        copy.graph.initializer.append(numpy_helper.from_array(np.array(True), "condition"))
        copy.graph.node.append(
            helper.make_node("If", ["condition"], ["tapped"], "/If", then_branch=branches[0], else_branch=branches[1])
        )
        copy.graph.output.append(helper.make_tensor_value_info("tapped", kind, None))
    copy = onnx.shape_inference.infer_shapes(copy, strict_mode=True)
    del copy.graph.value_info[:]
    return copy


def _with_change(
    model: Any, node_name: str, inputs: dict[int, str | NDArray[Any]] | None = None, **attributes: Any
) -> Any:
    """Return a copy of *model* whose node called *node_name* reads other *inputs* or has other *attributes*.

    An input index just past the last one adds an input.

    Examples:
        >>> scale = f"{ENCODER}layer.0/layer_scale1/Mul"
        >>> model = _with_change(_layer_scale_graph(), scale, {1: np.zeros(4, np.float32)})
        >>> float(np.abs(_outputs(model)["y"]).max())
        0.0
    """
    from onnx import helper, numpy_helper

    copy = type(model)()
    copy.CopyFrom(model)
    node = next(node for node in copy.graph.node if node.name == node_name)
    for index, value in (inputs or {}).items():
        if not isinstance(value, str):
            name = f"{node_name}_changed_{index}"
            copy.graph.initializer.append(numpy_helper.from_array(value, name))
            value = name
        node.input[index : index + 1] = [value]
    kept = [attribute for attribute in node.attribute if attribute.name not in attributes]
    changed = [helper.make_attribute(name, value) for name, value in attributes.items()]
    del node.attribute[:]
    node.attribute.extend([*kept, *changed])
    return copy


def _patch_steps_per_row_graph() -> Any:
    """Build the patch embedding with one activation step per patch, so a step belongs to a place in the patch order.

    Examples:
        >>> {values.size for name, values in _constants(_patch_steps_per_row_graph()).items() if "_changed_" in name}
        {24}
    """
    rows = f"{EMBEDDINGS}patch_embeddings/projection/Rows_output_0"
    steps: dict[int, str | NDArray[Any]] = {1: np.linspace(0.005, 0.1, 24, dtype=np.float32), 2: np.zeros(24, np.int8)}
    return _with_change(_with_change(_patch_graph(), f"{rows}_Q", steps, axis=1), f"{rows}_DQ", steps, axis=1)


def _map_normed_over_its_columns_graph() -> Any:
    """Build a projector whose last norm reads the channels-first map, so it norms over the columns.

    Examples:
        >>> _outputs(_map_normed_over_its_columns_graph())["memory0"].shape
        (1, 24, 8)
    """
    norm = "/backbone/backbone.0/projector_0/norm/LayerNormalization"
    channels_first = "/backbone/backbone.0/projector_0/cv2/act/Mul_output_0"
    model = _with_change(
        _projector_graph(), norm, {0: channels_first, 1: np.ones(6, np.float32), 2: np.zeros(6, np.float32)}
    )
    for reader in ("/transformer/Reshape_0", "/segmentation_head/Relu_0"):
        model = _with_change(model, reader, {0: f"{norm}_output_0"})
    return model


def _key_with_its_own_position_graph() -> Any:
    """Build self-attentions where one key adds another position embedding to the content than its query does.

    Examples:
        >>> _outputs(_key_with_its_own_position_graph())["decoded"].shape
        (1, 5, 8)
    """
    from onnx import helper

    stem, content = f"{DECODER}layers.1/self_attn/", f"{DECODER}layers.0/Add_1_output_0"
    model = _with_change(_self_attention_graph(), f"{stem}k/MatMul", {0: "turned_key"})
    first = next(index for index, node in enumerate(model.graph.node) if node.name == f"{stem}Transpose")
    added = [
        helper.make_node("Neg", ["position"], ["key_position"]),
        helper.make_node("Add", [content, "key_position"], ["mixed_key"]),
        helper.make_node("Transpose", ["mixed_key"], ["turned_key"], perm=[1, 0, 2]),
    ]
    for offset, node in enumerate(added):
        model.graph.node.insert(first + offset, node)
    return model


def _values_projected_over_queries_graph() -> Any:
    """Build self-attentions where one value projection mixes the queries, and its split puts each element back.

    Examples:
        >>> _outputs(_values_projected_over_queries_graph())["decoded"].shape
        (1, 8, 8)
    """
    stem = f"{DECODER}layers.1/self_attn/"
    model = _with_change(_self_attention_graph(queries=8), f"{stem}Transpose_1", perm=[2, 0, 1])
    model = _with_change(model, f"{stem}Reshape_2", {1: np.array([2, 4, 8], np.int64)})
    return _with_change(model, f"{stem}T_2", perm=[0, 2, 1])


@_requires_onnx_and_onnxruntime
class TestEveryRewrite:
    """What holds for every rewrite: it applies, computes the same outputs, and is safe in a graph it does not own."""

    @pytest.mark.parametrize("dtype", [np.float32, np.float16])
    @pytest.mark.parametrize("batch", [1, 2, 3])
    @pytest.mark.parametrize(("build", "rewrite", "count"), PARTS)
    def test_outputs_are_the_same(
        self, build: Callable[..., Any], rewrite: str, count: int, batch: int, dtype: type
    ) -> None:
        """The rewrite applies at any static batch, in FP32 and FP16, and the outputs do not change."""
        model = build(dtype, batch)
        fused, counts = _fused(model)
        assert counts[rewrite] == count
        _assert_same_function(model, fused, TOLERANCES[dtype])

    @pytest.mark.parametrize(("build", "rewrite", "count"), PARTS)
    def test_a_rewritten_graph_has_nothing_left_to_rewrite(
        self, build: Callable[..., Any], rewrite: str, count: int
    ) -> None:
        """Running the rewrites on their own result changes nothing more in the part they rewrote."""
        fused, _ = _fused(build())
        again, counts = _fused(fused)
        assert (counts[rewrite], _ops(again)) == (0, _ops(fused))

    @pytest.mark.parametrize("through", ["graph", "subgraph"])
    @pytest.mark.parametrize(
        ("build", "node"),
        [
            pytest.param(_patch_graph, f"{EMBEDDINGS}patch_embeddings/projection/MatMul", id="patch-product"),
            pytest.param(_patch_graph, f"{EMBEDDINGS}Add", id="position-sum"),
            pytest.param(_projector_graph, "/backbone/backbone.0/projector_0/Concat", id="joined-maps"),
            pytest.param(_projector_graph, "/backbone/backbone.0/projector_0/cv1/act/Mul", id="first-projection"),
            pytest.param(_projector_graph, "/transformer/T0", id="memory"),
            pytest.param(_cross_attention_graph, f"{DECODER}layers.0/cross_attn/value_proj/Add", id="values"),
            pytest.param(_cross_attention_graph, f"{DECODER}layers.0/cross_attn/sampling_offsets/MatMul", id="offsets"),
            pytest.param(_cross_attention_graph, f"{DECODER}layers.0/cross_attn/ReduceSum", id="point-sum"),
            pytest.param(_cross_attention_graph, f"{DECODER}layers.0/cross_attn/Transpose_3", id="attended"),
            pytest.param(_self_attention_graph, f"{DECODER}layers.1/self_attn/Softmax", id="shares"),
            pytest.param(_self_attention_graph, f"{DECODER}layers.1/self_attn/q/Add", id="query"),
            pytest.param(_self_attention_graph, f"{DECODER}layers.1/self_attn/Transpose_7", id="decoded"),
            pytest.param(_layer_scale_graph, f"{ENCODER}layer.0/mlp/fc2/MatMul", id="product"),
            pytest.param(_layer_scale_graph, f"{ENCODER}layer.0/mlp/fc2/Add", id="unscaled"),
            pytest.param(_layer_scale_graph, f"{ENCODER}layer.0/layer_scale1/Mul", id="scaled"),
        ],
    )
    def test_a_tensor_read_elsewhere_keeps_its_name_and_value(
        self, build: Callable[..., Any], node: str, through: str
    ) -> None:
        """A tensor inside the pattern that is a graph output, or captured by a subgraph, is still computed."""
        model = _with_output(build(), node, through=through)
        fused, _ = _fused(model)
        _assert_same_function(model, fused, TOLERANCES[np.float32])

    @pytest.mark.parametrize("nested", [False, True])
    @pytest.mark.parametrize(("build", "rewrite", "count"), PARTS)
    def test_generated_names_never_reuse_a_name_in_the_graph(
        self, build: Callable[..., Any], rewrite: str, count: int, nested: bool
    ) -> None:
        """Planting every name a first run generates, at the top level or in a subgraph, forces other names."""
        from onnx import helper

        model, before = build(), set()
        for node in model.graph.node:
            before |= {node.name, *node.input, *node.output}
        fused, _ = _fused(model)
        generated = {name for node in fused.graph.node for name in (node.name, *node.input, *node.output)} - before
        planted = [helper.make_node("Constant", [], [name], name, value_float=3.0) for name in sorted(generated)]
        if nested:
            value = helper.make_tensor_value_info("branch_out", 1, [])
            planted.append(helper.make_node("Constant", [], ["branch_out"], value_float=1.0))
            branch = helper.make_graph(planted, "branch", [], [value])
            planted = [helper.make_node("If", ["flag"], ["planted"], "/If", then_branch=branch, else_branch=branch)]
            model.graph.input.append(helper.make_tensor_value_info("flag", 9, []))
            model.graph.output.append(helper.make_tensor_value_info("planted", 1, []))
        else:
            for name in sorted(generated):
                model.graph.output.append(helper.make_tensor_value_info(name, 1, []))
        model.graph.node.extend(planted)
        again, counts = _fused(model)
        names = [name for node in again.graph.node for name in node.output] + [i.name for i in again.graph.initializer]
        assert generated
        assert (counts[rewrite], len(names)) == (count, len(set(names)))


@_requires_onnx_and_onnxruntime
class TestOtherPatterns:
    """A part that differs from the pattern is left exactly as it is."""

    @pytest.mark.parametrize(
        ("model", "rewrite"),
        [
            pytest.param(lambda: _projector_graph(equal_norms=False), "projectors", id="two-backbone-norms"),
            pytest.param(lambda: _projector_graph(activation="Tanh"), "projectors", id="another-activation"),
            pytest.param(lambda: _projector_graph(residual=True), "projectors", id="residual-bottleneck"),
            pytest.param(lambda: _cross_attention_graph(int8=False), "shared_projections", id="fp16-projections"),
            pytest.param(lambda: _self_attention_graph(masked=True), "self_attentions", id="attention-mask"),
            pytest.param(lambda: _self_attention_graph(gemm_alpha=0.5), "self_attentions", id="scaled-gemm"),
            pytest.param(lambda: _layer_scale_graph(gamma=0.5), "layer_scales", id="one-factor-for-all-channels"),
            pytest.param(lambda: _self_attention_graph(layers=1), "point_sums", id="no-deformable-attention"),
            pytest.param(_layer_scale_graph, "window_patches", id="no-patch-embedding"),
        ],
    )
    def test_the_rewrite_is_not_applied(self, model: Callable[[], Any], rewrite: str) -> None:
        """The rewrite counts nothing, and the outputs stay the same."""
        original = model()
        fused, counts = _fused(original)
        assert counts[rewrite] == 0
        _assert_same_function(original, fused, TOLERANCES[np.float32])

    @pytest.mark.parametrize(
        "model",
        [
            pytest.param(lambda: _projector_graph(equal_norms=False), id="two-backbone-norms"),
            pytest.param(lambda: _projector_graph(activation="Tanh"), id="another-activation"),
            pytest.param(lambda: _self_attention_graph(masked=True), id="attention-mask"),
            pytest.param(lambda: _layer_scale_graph(gamma=0.5), id="one-factor-for-all-channels"),
        ],
    )
    def test_a_graph_without_any_pattern_is_untouched(self, model: Callable[[], Any]) -> None:
        """A graph no rewrite and no folding applies to keeps every byte."""
        original = model()
        assert _fused(original)[0].SerializeToString() == original.SerializeToString()

    @pytest.mark.parametrize(
        ("model", "rewrite", "count"),
        [
            pytest.param(_patch_steps_per_row_graph, "window_patches", 0, id="activation-step-per-patch"),
            pytest.param(
                lambda: _with_change(_projector_graph(), "/backbone/backbone.0/norm_1", epsilon=0.5),
                "projectors",
                0,
                id="another-epsilon",
            ),
            pytest.param(
                lambda: _with_change(
                    _projector_graph(), "/backbone/backbone.0/A1", {1: np.array([2, 2, 3, 2, 6], np.int64)}
                ),
                "projectors",
                0,
                id="second-map-cut-3-by-2",
            ),
            pytest.param(
                lambda: _with_change(
                    _projector_graph(),
                    "/backbone/backbone.0/projector_0/cv1/conv/Conv",
                    {2: np.linspace(-2, 2, 8, dtype=np.float32)},
                ),
                "projectors",
                0,
                id="pointwise-convolution-with-a-bias",
            ),
            pytest.param(
                lambda: _with_change(
                    _with_change(_projector_graph(), "/backbone/backbone.0/projector_0/cv1/bn/T", perm=[0, 3, 2, 1]),
                    "/backbone/backbone.0/projector_0/cv1/bn/T_1",
                    perm=[0, 3, 2, 1],
                ),
                "projectors",
                0,
                id="map-normed-on-its-side",
            ),
            pytest.param(_map_normed_over_its_columns_graph, "projectors", 0, id="map-normed-over-its-columns"),
            pytest.param(
                lambda: _with_change(
                    _projector_graph(),
                    "/backbone/backbone.0/projector_0/cv2/act/Mul",
                    {1: "/backbone/backbone.0/projector_0/cv1/act/Mul_output_0"},
                ),
                "projectors",
                0,
                id="window-order-map-times-raster-order-map",
            ),
            pytest.param(
                lambda: _with_change(_patch_graph(), f"{EMBEDDINGS}Slice", {1: np.array([1]), 2: np.array([2])}),
                "window_patches",
                0,
                id="patch-in-place-of-the-class-token",
            ),
            pytest.param(
                lambda: _with_change(
                    _cross_attention_graph(), f"{DECODER}layers.0/cross_attn/Transpose_1", perm=[0, 1, 2, 3]
                ),
                "point_sums",
                1,
                id="point-weights-reshaped-to-heads",
            ),
            pytest.param(
                lambda: _with_change(
                    _with_change(
                        _cross_attention_graph(),
                        f"{DECODER}layers.0/cross_attn/Reshape_5",
                        {1: np.array([1, 5, 8], np.int64)},
                    ),
                    f"{DECODER}layers.0/cross_attn/Transpose_3",
                    perm=[0, 1, 2],
                ),
                "point_sums",
                1,
                id="point-sum-reshaped-to-queries",
            ),
            pytest.param(
                lambda: _with_change(_self_attention_graph(), f"{DECODER}layers.1/self_attn/Gemm", beta=0.5),
                "self_attentions",
                2,
                id="scaled-gemm-bias",
            ),
            pytest.param(
                lambda: _with_change(_self_attention_graph(), f"{DECODER}layers.1/self_attn/T_0", perm=[0, 1, 2]),
                "self_attentions",
                2,
                id="query-reshaped-to-heads",
            ),
            pytest.param(
                lambda: _with_change(
                    _self_attention_graph(),
                    f"{DECODER}layers.1/self_attn/Transpose_1",
                    {0: f"{DECODER}layers.0/Add_output_0"},
                ),
                "self_attentions",
                2,
                id="value-of-another-tensor",
            ),
            pytest.param(_key_with_its_own_position_graph, "self_attentions", 2, id="key-with-its-own-position"),
            pytest.param(
                lambda: _with_change(
                    _self_attention_graph(), f"{DECODER}layers.1/Add", {1: f"{DECODER}layers.0/Add_1_output_0"}
                ),
                "self_attentions",
                2,
                id="content-added-to-itself",
            ),
            pytest.param(
                lambda: _with_change(_self_attention_graph(queries=8), f"{DECODER}layers.1/self_attn/Gemm", transA=1),
                "self_attentions",
                2,
                id="output-projection-of-turned-values",
            ),
            pytest.param(
                lambda: _with_change(
                    _cross_attention_graph(points=5),
                    f"{DECODER}layers.0/cross_attn/ReduceSum",
                    {1: np.array([2], np.int64)},
                ),
                "point_sums",
                1,
                id="samples-summed-over-the-queries",
            ),
            pytest.param(
                lambda: _with_change(
                    _projector_graph(),
                    "/backbone/backbone.0/projector_0/cv2/conv/Conv",
                    {1: np.linspace(-1, 1, 48, dtype=np.float32).reshape(8, 6, 1, 1)},
                    group=2,
                ),
                "projectors",
                1,
                id="pointwise-convolution-in-two-groups",
            ),
            pytest.param(
                lambda: _with_change(
                    _projector_graph(),
                    "/backbone/backbone.0/projector_0/cv2/conv/Conv",
                    strides=[2, 2],
                    pads=[2, 3, 2, 3],
                ),
                "projectors",
                1,
                id="pointwise-convolution-with-a-stride",
            ),
            pytest.param(
                lambda: _with_change(
                    _projector_graph(),
                    "/backbone/backbone.0/projector_0/cv2/act/Mul",
                    {1: np.linspace(-1, 1, 192, dtype=np.float32).reshape(1, 8, 4, 6)},
                ),
                "projectors",
                0,
                id="map-times-a-constant-map",
            ),
            pytest.param(
                _values_projected_over_queries_graph, "self_attentions", 2, id="values-projected-over-queries"
            ),
            pytest.param(
                lambda: _with_change(_self_attention_graph(), f"{DECODER}layers.1/self_attn/Softmax", axis=2),
                "self_attentions",
                2,
                id="softmax-over-queries",
            ),
            pytest.param(
                lambda: _with_change(
                    _layer_scale_graph(), f"{ENCODER}layer.0/mlp/fc2_weight_DQ", {2: np.full(4, 3, np.int8)}
                ),
                "layer_scales",
                0,
                id="weight-zero-point",
            ),
            pytest.param(
                lambda: _with_change(
                    _cross_attention_graph(), f"{DECODER}layers.0/cross_attn/value_proj_weight_DQ", axis=0
                ),
                "shared_projections",
                2,
                id="weight-step-per-row",
            ),
            pytest.param(
                lambda: _with_change(
                    _cross_attention_graph(),
                    f"{DECODER}layers.0/cross_attn/value_proj/Add",
                    {0: np.ones(1, np.float32)},
                ),
                "shared_projections",
                2,
                id="one-bias-for-all-channels",
            ),
            pytest.param(lambda: _layer_scale_graph(reshape=[1, 20, 1]), "layer_scales", 0, id="factors-on-a-new-axis"),
        ],
    )
    def test_a_part_that_differs_in_one_detail_is_left_alone(
        self, model: Callable[[], Any], rewrite: str, count: int
    ) -> None:
        """One changed detail gives another function of the same shapes: only the parts without it are rewritten."""
        original = model()
        fused, counts = _fused(original)
        assert counts[rewrite] == count
        _assert_same_function(original, fused, TOLERANCES[np.float32])

    @pytest.mark.parametrize(
        ("node", "perm"),
        [
            (f"{EMBEDDINGS}Transpose", [0, 2, 3, 1, 4]),
            (f"{EMBEDDINGS}patch_embeddings/projection/Order", [0, 4, 2, 1, 3, 5]),
        ],
    )
    def test_patches_in_another_order_are_left_alone(self, node: str, perm: list[int]) -> None:
        """Windows or patches cut in another order have the same shapes but are not the pattern."""
        from onnx import helper

        model = _patch_graph()
        found = next(candidate for candidate in model.graph.node if candidate.name == node)
        found.attribute[0].CopyFrom(helper.make_attribute("perm", perm))
        fused, counts = _fused(model)
        assert counts["window_patches"] == 0
        _assert_same_function(model, fused, 0.0)

    def test_attention_that_mixes_heads_up_is_left_alone(self) -> None:
        """A merge that swaps heads and channels has the same shapes but is not the pattern."""
        from onnx import helper

        model = _self_attention_graph(layers=1)
        merge = next(node for node in model.graph.node if node.name == f"{DECODER}layers.0/self_attn/Transpose_6")
        merge.attribute[0].CopyFrom(helper.make_attribute("perm", [2, 0, 3, 1]))
        assert _fused(model)[1]["self_attentions"] == 0

    def test_output_projection_whose_rows_stay_in_query_order_is_left_alone(self) -> None:
        """With two images, a result reshaped without its transpose gives rows to other queries in the right shape."""
        merge = f"{DECODER}layers.0/self_attn/"
        model = _self_attention_graph(layers=1, batch=2)
        assert _fused(model)[1]["self_attentions"] == 1
        model = _with_change(model, f"{merge}Reshape_7", {1: np.array([2, 5, 8])})
        model = _with_change(model, f"{merge}Transpose_7", perm=[0, 1, 2])

        fused, counts = _fused(model)

        assert counts["self_attentions"] == 0
        _assert_same_function(model, fused, 0.0)

    def test_output_projection_across_queries_is_left_alone(self) -> None:
        """With as many queries as channels, a projection of the queries between two transposes is not the pattern."""
        from onnx import helper

        model = _self_attention_graph(layers=1, queries=8)
        assert _fused(model)[1]["self_attentions"] == 1
        position, gemm = next((i, node) for i, node in enumerate(model.graph.node) if node.op_type == "Gemm")
        read, written = gemm.input[0], gemm.output[0]
        gemm.input[0], gemm.output[0] = "turned", "projected"
        model.graph.node.insert(position + 1, helper.make_node("Transpose", ["projected"], [written], perm=[1, 0]))
        model.graph.node.insert(position, helper.make_node("Transpose", [read], ["turned"], perm=[1, 0]))

        fused, counts = _fused(model)

        assert counts["self_attentions"] == 0
        _assert_same_function(model, fused, 0.0)


@_requires_onnx_and_onnxruntime
class TestFoldConstants:
    """Constants are folded first, so the patterns show and TensorRT gets no shape arithmetic."""

    @staticmethod
    def _shape_arithmetic() -> Any:
        """Build ``Reshape(x, Concat(Gather(Shape(x), 0), -1))``, whose shape input is known from a static ``x``.

        Examples:
            >>> [node.op_type for node in TestFoldConstants._shape_arithmetic().graph.node]
            ['Shape', 'Gather', 'Concat', 'Reshape', 'Cast']
        """
        build = _GraphBuilder()
        shape = build.node("Shape", [build.input("x", [2, 3, 4])], "/Shape")
        first = build.node("Gather", [shape, np.array([0])], "/Gather", axis=0)
        target = build.node("Concat", [first, np.array([-1])], "/Concat", axis=0)
        return build.model({"y": build.node("Reshape", ["x", target], "/Reshape")})

    def test_shape_arithmetic_of_a_static_tensor_becomes_a_constant(self) -> None:
        """The shape chain folds to one constant and the result is the same."""
        model = self._shape_arithmetic()
        fused, _ = _fused(model)
        assert _ops(fused) == {"Reshape": 1, "Cast": 1}
        _assert_same_function(model, fused, 0.0)

    def test_a_failing_evaluation_leaves_the_graph_as_it_is(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """When ONNX Runtime cannot evaluate a constant, the export goes on with the graph it had."""

        def fail(*_: Any, **__: Any) -> Any:
            """Fail as ONNX Runtime does for an op it has no kernel for."""
            raise RuntimeError("no kernel")

        monkeypatch.setattr(fuse, "_evaluate", fail)
        model = self._shape_arithmetic()
        fused, _ = _fused(model)
        assert _ops(fused)["Concat"] == 1
        _assert_same_function(model, fused, 0.0)

    @pytest.mark.parametrize(("attribute", "sizes"), [("start", [3, 4]), ("end", [2])])
    def test_a_part_of_a_shape_folds_to_that_part(self, attribute: str, sizes: list[int]) -> None:
        """``Shape`` with a start or an end folds to the sizes it selects, not to all of them."""
        build = _GraphBuilder()
        model = build.model({"y": build.node("Shape", [build.input("x", [2, 3, 4])], "/Shape", **{attribute: 1})})
        fused, _ = _fused(model)
        assert (_ops(fused)["Shape"], _outputs(fused)["y"].tolist()) == (0, sizes)

    @pytest.mark.parametrize("op", ["RandomNormal", "Dropout"])
    def test_a_random_op_over_constants_is_not_folded(self, op: str) -> None:
        """A random draw, or a Dropout in training mode, stays in the graph instead of becoming one fixed draw."""
        build = _GraphBuilder()
        if op == "RandomNormal":
            draw = build.node(op, [], "/Draw", shape=[2, 3])
        else:
            draw = build.node(op, [np.ones((2, 3)), np.array(0.5), np.array(True)], "/Draw")
        fused, _ = _fused(build.model({"y": build.node("Add", [build.input("x", [2, 3]), draw], "/Add")}))
        assert _ops(fused)[op] == 1

    def test_an_int8_weight_is_not_folded(self) -> None:
        """The DequantizeLinear of an INT8 weight reads constants only and stays: it carries the precision."""
        build = _GraphBuilder()
        weight = build.int8_weight(2, 3, "/fc")
        fused, _ = _fused(build.model({"y": build.node("Add", [build.input("x", [2, 3]), weight], "/Add")}))
        assert _ops(fused)["DequantizeLinear"] == 1

    def test_an_output_computed_from_constants_survives(self) -> None:
        """A graph output that depends on constants only keeps its name and value."""
        build = _GraphBuilder()
        constant = build.node("Add", [np.array([1.0, 2.0]), np.array([3.0, 4.0])], "/Constants")
        model = build.model({"y": build.node("Relu", [build.input("x", [2])], "/Relu"), "fixed": constant})
        fused, _ = _fused(model)
        assert _outputs(fused)["fixed"].tolist() == [4.0, 6.0]

    def test_an_output_that_is_an_initializer_survives(self) -> None:
        """A graph output defined by an initializer alone is not pruned with the unread constants."""
        from onnx import helper, numpy_helper

        model = self._shape_arithmetic()
        model.graph.initializer.append(numpy_helper.from_array(np.array([5.0], np.float32), "anchor"))
        model.graph.output.append(helper.make_tensor_value_info("anchor", 1, [1]))
        fused, _ = _fused(model)
        assert "anchor" in _constants(fused)

    def test_a_folded_constant_a_subgraph_captures_is_kept(self) -> None:
        """A constant read only inside an If branch is folded, not dropped, and the branch still finds it."""
        build = _GraphBuilder()
        build.node("Add", [np.array([1.0, 2.0]), np.array([3.0, 4.0])], "/Constants")
        model = build.model({"y": build.node("Relu", [build.input("x", [2])], "/Relu")})
        model = _with_output(model, "/Constants", through="subgraph")
        fused, _ = _fused(model)
        assert _ops(fused)["Add"] == 0
        assert _outputs(fused)["tapped"].tolist() == [4.0, 6.0]


@_requires_onnx_and_onnxruntime
class TestWindowPatches:
    """The patch embedding cuts patches in window order and adds bias, position and class token as constants."""

    @pytest.mark.parametrize("int8", [False, True])
    @pytest.mark.parametrize("windows", [1, 2])
    def test_outputs_are_the_same_with_and_without_windows(self, windows: int, int8: bool) -> None:
        """One window or four, INT8 or FP16: the same tokens."""
        model = _patch_graph(batch=2, windows=windows, int8=int8)
        fused, counts = _fused(model)
        assert counts["window_patches"] == 1
        _assert_same_function(model, fused, TOLERANCES[np.float32])

    def test_the_layout_ops_are_gone(self) -> None:
        """One Transpose, one Add and one Concat remain between the image and the first block."""
        ops = _ops(_fused(_patch_graph(batch=2))[0])
        assert (ops["Transpose"], ops["Add"], ops["Concat"], ops["Slice"]) == (1, 1, 1, 0)

    def test_each_image_keeps_its_own_position_embedding(self) -> None:
        """Positions that differ between the images of a batch are all kept, not replaced by the first image's."""
        positions = np.random.default_rng(2).standard_normal((2, 25, 8)).astype(np.float32)
        model = _with_change(_patch_graph(batch=2), f"{EMBEDDINGS}Add", {1: positions})
        fused, counts = _fused(model)
        assert counts["window_patches"] == 1
        _assert_same_function(model, fused, TOLERANCES[np.float32])

    def test_the_position_embedding_does_not_grow_with_the_batch(self) -> None:
        """The constant added to the patches is stored once, whatever the batch."""
        sizes = {
            batch: max(a.size for a in _constants(_fused(_patch_graph(batch=batch))[0]).values()) for batch in (1, 4)
        }
        assert sizes[1] == sizes[4]


@_requires_onnx_and_onnxruntime
class TestProjectors:
    """The projector runs on channels-last tokens, with one norm for all backbone feature maps."""

    @pytest.mark.parametrize("windows", [1, 2])
    def test_outputs_are_the_same_with_and_without_windows(self, windows: int) -> None:
        """One window or four give the same memory and the same feature map."""
        model = _projector_graph(batch=2, windows=windows)
        fused, counts = _fused(model)
        assert counts["projectors"] == 1
        _assert_same_function(model, fused, TOLERANCES[np.float32])

    def test_norms_and_pointwise_convolutions_are_merged(self) -> None:
        """The two backbone norms become one, and both 1x1 convolutions become MatMuls."""
        model = _projector_graph()
        before, after = _ops(model), _ops(_fused(model)[0])
        assert (before["LayerNormalization"], after["LayerNormalization"]) == (7, 6)
        assert (before["Conv"], after["Conv"], after["MatMul"]) == (4, 2, 2)

    def test_a_map_only_a_subgraph_reads_does_not_keep_the_old_projector(self) -> None:
        """A feature map an If branch captures is made from the new tokens, not by the convolutions it came from."""
        first = "/backbone/backbone.0/projector_0/cv1/act/Mul"
        model = _with_output(_projector_graph(), first, through="subgraph")
        assert _ops(_fused(model)[0])["Conv"] == 2

    def test_two_projectors_share_the_merged_norm(self) -> None:
        """A keypoint model's second projector reads the same normalized features."""
        model = _projector_graph(batch=2, branches=2)
        fused, counts = _fused(model)
        assert (counts["projectors"], _ops(fused)["LayerNormalization"]) == (2, 1 + 2 * 5)
        _assert_same_function(model, fused, TOLERANCES[np.float32])


@_requires_onnx_and_onnxruntime
class TestSharedProjections:
    """INT8 projections that read one quantized activation become one matrix multiply."""

    def test_one_matmul_per_layer_and_one_for_all_values(self) -> None:
        """Three layers keep 3 + 1 matrix multiplies of their 9."""
        assert _ops(_fused(_cross_attention_graph(layers=3))[0])["MatMul"] == 4

    def test_integers_and_scales_are_the_original_ones(self) -> None:
        """The merged weight is the original INT8 columns side by side, with their own scales."""
        model = _cross_attention_graph(np.float16, layers=1)
        before, (fused, _) = _constants(model), _fused(model)
        stem = f"{DECODER}layers.0/cross_attn/"
        columns: dict[tuple[int, ...], float] = {}
        for layer in ("sampling_offsets", "attention_weights"):
            weight, scale = (before[f"{stem}{layer}_weight_DQ_constant_{index}"] for index in (0, 1))
            columns |= {tuple(column): float(step) for column, step in zip(weight.T.tolist(), scale)}
        after = _constants(fused)
        wide = next(
            node
            for node in fused.graph.node
            if node.op_type == "DequantizeLinear" and after.get(node.input[0], np.zeros(0)).shape == (8, 12)
        )
        merged = dict(zip(map(tuple, after[wide.input[0]].T.tolist()), after[wide.input[1]].tolist()))
        assert merged == columns

    def test_the_outputs_are_bit_for_bit_the_same(self) -> None:
        """Merging INT8 projections alone does not change a single bit."""
        model, merged = _cross_attention_graph(layers=2), _cross_attention_graph(layers=2)
        editor = fuse._GraphEditor(merged)
        assert fuse._merge_shared_projections(editor) == 3
        editor.write()
        _assert_same_function(model, merged, 0.0)


@_requires_onnx_and_onnxruntime
class TestPointSums:
    """The weighted sum over sampling points is written as products of slices."""

    @pytest.mark.parametrize("points", [1, 2, 4])
    def test_any_number_of_points(self, points: int) -> None:
        """One, two or four sampling points give the same sum and leave no reduction."""
        model = _cross_attention_graph(batch=2, points=points)
        fused, _ = _fused(model)
        assert _ops(fused)["ReduceSum"] == 0
        _assert_same_function(model, fused, TOLERANCES[np.float32])


@_requires_onnx_and_onnxruntime
class TestSelfAttentions:
    """Decoder self-attention projects content and position apart, so the layers share the position's projection."""

    def test_one_position_projection_serves_every_layer(self) -> None:
        """Three layers: one shared position MatMul, two q/k/v MatMuls, then scores, context and output per layer."""
        model = _self_attention_graph(layers=3)
        ops = _ops(_fused(model)[0])
        assert (ops["MatMul"], ops["Gemm"]) == (1 + 2 + 3 * 3, 0)

    @pytest.mark.parametrize("layers", [1, 2])
    def test_few_layers(self, layers: int) -> None:
        """A decoder of one layer, whose content is constant, or of two gives the same outputs."""
        model = _self_attention_graph(batch=2, layers=layers)
        fused, counts = _fused(model)
        assert counts["self_attentions"] == layers
        _assert_same_function(model, fused, TOLERANCES[np.float32])

    def test_layers_with_their_own_position(self) -> None:
        """Layers that each add another position embedding get one position projection each."""
        model = _self_attention_graph(batch=2, layers=3, shared_position=False)
        fused, _ = _fused(model)
        assert _ops(fused)["MatMul"] == 3 + 2 + 3 * 3
        _assert_same_function(model, fused, TOLERANCES[np.float32])


@_requires_onnx_and_onnxruntime
class TestLayerScales:
    """LayerScale moves into the bias and the weight in front of it."""

    @pytest.mark.parametrize("reshaped", [False, True])
    @pytest.mark.parametrize("int8", [False, True])
    def test_the_multiply_is_gone(self, int8: bool, reshaped: bool) -> None:
        """INT8 or FP16 weights, with or without a Reshape in between: no Mul, same outputs."""
        model = _layer_scale_graph(batch=2, int8=int8, reshape=[10, 1, 4] if reshaped else None)
        fused, _ = _fused(model)
        assert _ops(fused)["Mul"] == 0
        _assert_same_function(model, fused, TOLERANCES[np.float32])

    def test_integers_change_at_most_their_sign(self) -> None:
        """The factor goes into the scales: a negative one flips the channel's integers, which stay the same size."""
        model = _layer_scale_graph(np.float16)
        before, after = (
            {a.dtype.str: a for a in _constants(m).values() if a.ndim == 2} for m in (model, _fused(model)[0])
        )
        np.testing.assert_array_equal(after["|i1"], before["|i1"] * [1, -1, 1, -1])

    @pytest.mark.parametrize("gamma", [0.0, 1e-7, 2.6e-4, 3.1e-4, -2.6e-4])
    def test_a_tiny_factor_keeps_a_positive_scale_and_the_sign_of_every_integer(self, gamma: float) -> None:
        """Scales near the end of the FP16 range stay above zero and no integer wraps around."""
        model = _layer_scale_graph(np.float16, gamma=[gamma, 1.0, 1.0, 1.0])
        fused, _ = _fused(model)
        constants = _constants(fused)
        weight_node = next(node for node in fused.graph.node if node.op_type == "DequantizeLinear")
        assert constants[weight_node.input[1]].min() > 0
        _assert_same_function(model, fused, 2e-3)

    def test_a_scale_rounded_down_does_not_wrap_the_largest_integer(self) -> None:
        """A step just above the floor rounds down in FP16 by 1.5%: 127 saturates there instead of becoming -127."""
        from onnx import numpy_helper

        step = _constants(_layer_scale_graph(np.float16))[f"{ENCODER}layer.0/mlp/fc2_weight_DQ_constant_1"][0]
        model = _layer_scale_graph(np.float16, gamma=[(2.0**-19 + 0.49 * 2.0**-24) / float(step), 1.0, 1.0, 1.0])
        weight = next(init for init in model.graph.initializer if init.name.endswith("_weight_DQ_constant_0"))
        values = numpy_helper.to_array(weight).copy()
        values[:, 0] = 127
        weight.CopyFrom(numpy_helper.from_array(values, weight.name))
        fused, counts = _fused(model)
        merged = next(values for values in _constants(fused).values() if values.dtype == np.int8 and values.ndim == 2)
        assert (counts["layer_scales"], merged[:, 0].tolist()) == (1, [127] * 8)

    def test_weights_that_would_overflow_when_negated_are_left_alone(self) -> None:
        """An INT8 weight holding -128 cannot change sign, so its LayerScale stays."""
        from onnx import numpy_helper

        model = _layer_scale_graph()
        weight = next(init for init in model.graph.initializer if init.name.endswith("_weight_DQ_constant_0"))
        values = numpy_helper.to_array(weight).copy()
        values[0, 1] = -128
        weight.CopyFrom(numpy_helper.from_array(values, weight.name))
        assert _fused(model)[1]["layer_scales"] == 0


@_requires_onnx_and_onnxruntime
@_requires_onnxconverter_common
class TestRealExport:
    """An untrained RF-DETR Nano exported at batch 2 and quantized through the real INT8 source graph."""

    @pytest.fixture(scope="class")
    @staticmethod
    def nano_graphs(tmp_path_factory: pytest.TempPathFactory) -> tuple[Any, Any, dict[str, int]]:
        """The quantized batch-2 graph without the rewrites, with them, and what they counted.

        Examples:
            A pytest fixture cannot be called directly.

            >>> plain, fused, counts = nano_graphs(tmp_path_factory)  # doctest: +SKIP
        """
        import onnx

        seed_all(7)
        folder = tmp_path_factory.mktemp("nano_batch_2")
        path = RFDETRNano(pretrain_weights=None, device="cpu").export(
            output_dir=str(folder), format="onnx", batch_size=2, verbose=False
        )
        plain, counts = onnx.ModelProto(), {}

        def keep_and_fuse(model: Any) -> dict[str, int]:
            """Keep the graph as it was before the rewrites, then run them."""
            plain.CopyFrom(model)
            counts.update(fuse.fuse_kernels(model))
            return counts

        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(quantize, "fuse_kernels", keep_and_fuse)
            with quantize.int8_source_graph(
                str(path),
                calibration_data=np.random.default_rng(5).standard_normal((2, 3, 384, 384)).astype(np.float32),
                max_images=2,
                dynamic_batch=False,
                fp16_graph=tensorrt_export.fp16_source_graph,
            ) as int8_path:
                return plain, onnx.load(int8_path), counts

    def test_every_rewrite_applies(self, nano_graphs: tuple[Any, Any, dict[str, int]]) -> None:
        """Nano has one patch embedding and projector, 24 LayerScales, 2 decoder layers and 3 shared projections."""
        assert nano_graphs[2] == {
            "window_patches": 1,
            "layer_scales": 24,
            "projectors": 1,
            "point_sums": 2,
            "self_attentions": 2,
            "shared_projections": 3,
        }

    def test_one_matmul_per_layer_for_offsets_and_weights(self, nano_graphs: tuple[Any, Any, dict[str, int]]) -> None:
        """Each decoder layer's INT8 offsets and weights are one multiply, and all value projections are one."""
        _, fused, _ = nano_graphs
        shapes = Counter(values.shape for values in _constants(fused).values() if values.dtype == np.int8)
        # 256 channels to 64 offsets and 32 weights for each of two layers; 256 values for each of two layers.
        assert (shapes[256, 96], shapes[256, 512], shapes[256, 64], shapes[256, 32]) == (2, 1, 0, 0)

    def test_the_graph_is_valid_and_keeps_its_interface(self, nano_graphs: tuple[Any, Any, dict[str, int]]) -> None:
        """The rewritten graph passes the checker and has the same inputs and outputs."""
        import onnx

        plain, fused, _ = nano_graphs
        onnx.checker.check_model(fused, full_check=True)
        onnx.shape_inference.infer_shapes(fused, strict_mode=True)
        assert list(fused.graph.input) == list(plain.graph.input)
        assert list(fused.graph.output) == list(plain.graph.output)

    def test_the_outputs_match(self, nano_graphs: tuple[Any, Any, dict[str, int]]) -> None:
        """The encoder memory and both outputs are the same for a batch of two different images.

        The rewrites run on the graph widened to FP32 and with the first 300 patches as queries: any rounding reorders
        the nearly tied scores of an untrained model, which says nothing about the arithmetic.
        """
        model = _with_output(_without_activation_rounding(_widened(nano_graphs[0])), "/transformer/Transpose")
        model = _with_fixed_queries(model)
        fused, counts = _fused(model)
        assert counts == nano_graphs[2]
        feeds = {"input": np.random.default_rng(3).standard_normal((2, 3, 384, 384)).astype(np.float32)}
        before, after = _outputs(model, feeds), _outputs(fused, feeds)
        assert sorted(before) == ["/transformer/Transpose_output_0", "dets", "labels"]
        largest = {name: float(np.abs(after[name] - before[name]).max()) for name in before}
        assert max(largest.values()) < 1e-3, largest


def _with_fixed_queries(model: Any) -> Any:
    """Return a copy of *model* whose ``TopK`` picks the first elements in order instead of the largest ones.

    Examples:
        >>> build = _GraphBuilder()
        >>> node = build.node("TopK", [build.input("x", [1, 5]), np.array([2])], "/TopK", outputs=2)
        >>> _outputs(_with_fixed_queries(build.model({"y": node[1]})))["y"].tolist()
        [[0.0, 1.0]]
    """
    from onnx import numpy_helper, shape_inference

    copy = type(model)()
    copy.CopyFrom(model)
    infos = {info.name: info for info in (*shape_inference.infer_shapes(copy).graph.value_info, *copy.graph.output)}
    for node in (node for node in copy.graph.node if node.op_type == "TopK"):
        batch, count = (size.dim_value for size in infos[node.output[1]].type.tensor_type.shape.dim)
        first = np.tile(np.arange(count), (batch, 1))
        copy.graph.initializer.append(numpy_helper.from_array(first, node.output[1]))
        node.output[1] = f"{node.output[1]}_unread"
    return copy


def _without_activation_rounding(model: Any) -> Any:
    """Return a copy of *model* whose activation Q/DQ pairs pass their input through.

    A difference of 1e-7 can move an INT8 step, which would hide whether the rewritten arithmetic is the same.

    Examples:
        >>> ops = _ops(_without_activation_rounding(_cross_attention_graph(layers=1)))
        >>> ops["DequantizeLinear"]  # the three weights
        3
    """
    copy = type(model)()
    copy.CopyFrom(model)
    sources = {node.output[0]: node.input[0] for node in copy.graph.node if node.op_type == "QuantizeLinear"}
    for node in copy.graph.node:
        if node.op_type == "DequantizeLinear" and node.input[0] in sources:
            tensor = sources[node.input[0]]
            del node.input[:], node.attribute[:]
            node.op_type = "Identity"
            node.input.append(tensor)
    return copy
