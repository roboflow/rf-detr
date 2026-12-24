# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Placement of quantize and dequantize pairs in a TensorRT INT8 build: which ONNX graph layers run in INT8."""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, NamedTuple

import numpy as np
from numpy.typing import NDArray

from rfdetr.export._tensorrt._graph import (
    _constant_weights,
    _consumers,
    _drop_unread_initializers,
    _tensor_names,
    _unique_name,
)
from rfdetr.utilities.logger import get_logger

logger = get_logger()


#: Head sizes TensorRT's INT8 fused-attention kernel accepts (TensorRT 11.3 "Attention fusion", SM75-90, SM120-121).
_FUSED_INT8_HEAD_SIZES = frozenset({16, 32, 64})


#: Longest query/key sequence that gets INT8 attention. TensorRT's INT8 fused-attention kernel accepts up to 512; this
#: is the largest window measured to pay (Medium: a little faster from a CUDA graph, about equal with a plain call, at a
#: small cost in AP). Large's 485-token windows ran no faster than with FP16 attention and lost more AP. Seg Large's
#: 442-token windows ran a little faster and lost more AP than the speedup justifies; Keypoint Preview's 577 and Seg
#: Nano's 677 tokens are above the kernel's 512 and ran much slower. Other lengths from 326 to 484 are not measured (RTX
#: 5070, TensorRT 11.3 and 11.4, COCO val2017).
_INT8_ATTENTION_MAX_TOKENS = 325


#: Node-name prefixes of the regions whose weight-bearing operations are quantized: backbone encoder and decoder. They
#: are the scope names the TorchScript ONNX exporter gives nodes (``dynamo=False`` in ``export/_onnx/exporter.py``)
#: under the current module attribute paths; another exporter or a renamed module matches no layer, and the planner
#: refuses.
_QUANTIZED_REGIONS = ("/backbone/backbone.0/encoder/", "/transformer/decoder/")


#: Node-name prefix of the backbone encoder, the first of the quantized regions: the patch embedding sits in it.
_BACKBONE_ENCODER = _QUANTIZED_REGIONS[0]


#: Node-name prefix of the region whose attention may run as INT8 fused attention. The decoder self-attention fits the
#: kernel's size limits too, but TensorRT does not fuse it in INT8 and the unfused INT8 path is slower than FP16.
_INT8_ATTENTION_REGION = "/backbone/backbone.0/encoder/"


#: Ops a projection's output passes through on its way into a batched multiply: bias, reshape to heads, scaling, and
#: taking q, k and v apart after a fused ``qkv`` projection (PE-Core-T: Atto, Femto, Pico).
_PROJECTION_PASSTHROUGH = frozenset(
    {
        "Add",
        "Cast",
        "Div",
        "Gather",
        "Identity",
        "Mul",
        "Reshape",
        "Slice",
        "Split",
        "Squeeze",
        "Transpose",
        "Unsqueeze",
    }
)


#: Ops whose inputs after the first are shapes, axes, sizes or indices, never the data a projection passes on.
_DATA_INPUT_ONLY = frozenset({"Gather", "Reshape", "Slice", "Split", "Squeeze", "Unsqueeze"})


#: Ops that read only the shape of their input and pass on none of its data.
_SHAPE_ONLY = frozenset({"Shape", "Size"})


#: Ops between a first MLP projection and its activation-path successor, including both GELU forms.
_GELU_PATH = frozenset({"Add", "Div", "Erf", "Gelu", "Mul"})


#: TensorRT padded the INT8 patch embedding's input channels to a multiple of this and stored the padding in the engine.
#: A patch embedding is quantized as a matrix multiply only when its flattened patch is a multiple of this; one that is
#: not (the segmentation and keypoint models' 432 values) is a matrix multiply that stays FP16.
_INT8_CONV_CHANNEL_MULTIPLE = 32


#: ``fc1`` and ``fc2`` of a PE-Core-T backbone block (Atto, Femto, Pico), which names its blocks ``encoder/blocks.N``
#: where the DINOv2 backbones use ``encoder/encoder/encoder/layer.N``; group 1 is the block index. The pattern matches
#: no DINOv2 layer, so the rule it serves leaves Nano to Large and every segmentation and keypoint model alone.
_PE_MLP_PROJECTION = re.compile(r"^/backbone/backbone\.0/encoder/blocks\.(\d+)/mlp/fc[12]/")


#: Number of leading PE-Core-T backbone blocks whose MLP stays FP16. The second MLP projection of block 3 reads a
#: post-GELU activation whose absolute maximum is 52 to 55 times its mean 99.9th percentile (blocks 2 and 4: 13 to 16
#: times, every other block at most 5 times), so one per-tensor INT8 step is set by a few outlier channels. Clipping the
#: range collapses AP, and neither smoothing nor bias correction touches it. Leaving the MLPs of blocks 0 to 5 in FP16
#: lowered the loss on COCO val2017 from 7.0 to 8.5 AP to 0.2 to 0.6 AP for Atto, Femto and Pico (ONNX Runtime CPU
#: simulation with FP32 scales; no TensorRT engine measured).
_PE_FLOAT_MLP_BLOCKS = 6


#: Ops that make a path a GELU.
_GELU_OPS = frozenset({"Erf", "Gelu"})


#: Ops that may sit between the attention-score multiply and its ``Softmax``: scaling and masking.
_SCORE_PASSTHROUGH = frozenset({"Add", "Cast", "Div", "Mul", "Sub", "Where"})


#: Ops that may sit between a ``Softmax`` and the multiply that reads its probabilities (eager attention casts them).
_PROBABILITY_PASSTHROUGH = frozenset({"Cast", "Identity"})


@dataclass(frozen=True)
class Int8Plan:
    """Which nodes of a graph get INT8 Q/DQ.

    Node names are stable between the FP32 export and its FP16 cast, so one plan, computed on the FP32 graph where
    shapes are known, applies to both: ranges are calibrated on the FP32 graph and Q/DQ is inserted into the FP16 one.

    Attributes:
        weighted: Weight-bearing ``MatMul``/``Gemm``/``Conv`` nodes whose weight is stored as INT8.
        activations: ``(node name, input index)`` pairs whose activation input gets a Q/DQ pair. Includes input 0 of
            every node in *weighted*, and both inputs of the batched multiplies of INT8 attention blocks.

    Examples:
        >>> Int8Plan(weighted=("fc",), activations=(("fc", 0),)).activations
        (('fc', 0),)
    """

    weighted: tuple[str, ...]
    activations: tuple[tuple[str, int], ...]


@dataclass(frozen=True)
class _Attention:
    """One ``MatMul -> Softmax -> MatMul`` attention block and the projections around it."""

    scores: Any
    context: Any
    projections: frozenset[str]
    output_projection: str | None
    int8: bool
    #: Every weight-bearing node reaching q, k or v through any op (see :func:`_weights_reaching`), a superset of the
    #: q/k/v entries of ``projections``.
    reaching: frozenset[str]


def _weight_name(node: Any, initializers: Mapping[str, Any]) -> str | None:
    """Return the name of *node*'s constant weight when INT8 per-channel weights apply to it, else ``None``.

    Only a 2-D ``MatMul``/``Gemm`` weight or a 4-D ``Conv`` kernel qualifies, and only for a node with a non-empty
    name, since a plan refers to nodes by name. A ``Gemm`` that transposes its activation input is left alone.

    Examples:
        >>> from onnx import helper, numpy_helper
        >>> weights = {"w": numpy_helper.from_array(np.zeros((4, 2), np.float32), "w")}
        >>> _weight_name(helper.make_node("MatMul", ["x", "w"], ["y"], "fc"), weights)
        'w'
        >>> _weight_name(helper.make_node("MatMul", ["x", "z"], ["y"], "bmm"), weights) is None
        True
    """
    if not node.name or node.op_type not in ("MatMul", "Gemm", "Conv") or len(node.input) < 2:
        return None
    weight = initializers.get(node.input[1])
    if weight is None:
        return None
    if node.op_type == "Gemm" and any(a.name == "transA" and a.i for a in node.attribute):
        return None
    return str(node.input[1]) if len(weight.dims) == (4 if node.op_type == "Conv" else 2) else None


def _holds_weight(node: Any, initializers: Mapping[str, Any]) -> bool:
    """Return whether *node* is a ``MatMul``/``Gemm``/``Conv`` with a constant weight, however it is named.

    Unlike :func:`_weight_name` this does not ask whether the node can be planned, so an unnamed layer, or a ``Gemm``
    that transposes its activation, still counts as a consumer of the tensor it reads.

    Examples:
        >>> from onnx import helper, numpy_helper
        >>> weights = {"w": numpy_helper.from_array(np.zeros((4, 2), np.float32), "w")}
        >>> _holds_weight(helper.make_node("MatMul", ["x", "w"], ["y"], ""), weights)
        True
        >>> _holds_weight(helper.make_node("MatMul", ["x", "z"], ["y"], "bmm"), weights)
        False
    """
    return node.op_type in ("MatMul", "Gemm", "Conv") and len(node.input) > 1 and node.input[1] in initializers


def _pads_input_channels(node: Any, initializers: Mapping[str, Any]) -> bool:
    """Return whether *node* is a ``Conv`` whose input channels TensorRT would pad to run it in INT8.

    Examples:
        >>> from onnx import helper, numpy_helper
        >>> weights = {"rgb": numpy_helper.from_array(np.zeros((8, 3, 4, 4), np.float32), "rgb")}
        >>> _pads_input_channels(helper.make_node("Conv", ["image", "rgb"], ["y"], "patch"), weights)
        True
    """
    if node.op_type != "Conv":
        return False
    groups = int(next((a.i for a in node.attribute if a.name == "group"), 1))
    channels = int(initializers[node.input[1]].dims[1]) * groups
    return channels % _INT8_CONV_CHANNEL_MULTIPLE != 0


def _dims(shapes: Mapping[str, Any], tensor: str) -> tuple[int | None, ...] | None:
    """Return the static dimensions shape inference recorded for *tensor* (``None`` per symbolic axis).

    Examples:
        >>> from onnx import TensorProto, helper
        >>> info = helper.make_tensor_value_info("t", TensorProto.FLOAT, [2, "n", 64])
        >>> _dims({"t": info}, "t")
        (2, None, 64)
        >>> _dims({}, "t") is None
        True
    """
    info = shapes.get(tensor)
    if info is None or not info.type.tensor_type.HasField("shape"):
        return None
    return tuple(d.dim_value if d.HasField("dim_value") else None for d in info.type.tensor_type.shape.dim)


class _PatchEmbedding(NamedTuple):
    """The shape of a patch embedding: the image it reads, the patches it cuts and the channels it produces."""

    batch: int
    channels: int
    height: int
    width: int
    patch: int
    out_channels: int


def _patch_kernel(node: Any, initializers: Mapping[str, Any]) -> tuple[int, int, int] | None:
    """Return ``(patch, channels, out_channels)`` when *node*'s kernel cuts non-overlapping patches, else ``None``.

    A patch embedding is an undilated ``Conv`` whose square kernel equals its stride and which has no padding. Whether
    the kernel spans every input channel (it does not in a grouped convolution) is for :func:`_patch_image`, which sees
    the image.

    Examples:
        >>> from onnx import helper, numpy_helper
        >>> weights = {"w": numpy_helper.from_array(np.zeros((8, 2, 4, 4), np.float32), "w")}
        >>> conv = helper.make_node("Conv", ["image", "w"], ["y"], "patch", kernel_shape=[4, 4], strides=[4, 4])
        >>> _patch_kernel(conv, weights)
        (4, 2, 8)
        >>> _patch_kernel(helper.make_node("Conv", ["image", "w"], ["y"], "patch"), weights) is None
        True
    """
    from onnx import helper

    attributes = {a.name: helper.get_attribute_value(a) for a in node.attribute}
    out_channels, channels, *kernel = (int(d) for d in initializers[node.input[1]].dims)
    patch = kernel[0]
    plain = (
        kernel[0] == kernel[1]
        and list(attributes.get("strides", [1, 1])) == kernel
        and list(attributes.get("dilations", [1, 1])) == [1, 1]
        and not any(attributes.get("pads", [0]))
        and attributes.get("auto_pad", b"NOTSET") in (b"NOTSET", "NOTSET")
    )
    if not plain:
        return None
    return patch, channels, out_channels


def _patch_image(dims: tuple[int | None, ...] | None, kernel: tuple[int, int, int]) -> _PatchEmbedding | None:
    """Return the patch embedding that *kernel* makes of an image of shape *dims*, or ``None`` when it does not fit.

    The image must be ``(batch, channels, height, width)`` with every size known and non-empty, the channels must be
    the ones the kernel spans, and the patches must tile the height and the width exactly.

    Examples:
        >>> _patch_image((1, 2, 8, 12), (4, 2, 8))
        _PatchEmbedding(batch=1, channels=2, height=8, width=12, patch=4, out_channels=8)
        >>> _patch_image((1, 2, 8, 10), (4, 2, 8)) is None, _patch_image((1, 2, None, 8), (4, 2, 8)) is None
        (True, True)
    """
    patch, channels, out_channels = kernel
    known = [d for d in dims or () if d]  # drops a symbolic (None) and an empty (0) dimension
    if len(known) != 4 or known[1] != channels or known[2] % patch or known[3] % patch:
        return None
    return _PatchEmbedding(known[0], channels, known[2], known[3], patch, out_channels)


def _patch_matmul_nodes(
    conv: Any,
    matmul_name: str,
    patches: _PatchEmbedding,
    graph: Any,
    weight: NDArray[Any],
    taken: set[str],
    node_names: set[str],
) -> list[Any]:
    """Build the nodes that compute *conv*'s output as a ``MatMul`` over flattened patches.

    The new constants are appended to *graph*'s initializers. The patches are cut with a ``Reshape`` and a
    ``Transpose`` into rows of ``(channel, row, column)`` values, which is the order a ``Conv`` kernel flattens in, so
    the ``MatMul`` against the transposed, flattened kernel is the same sum. The last node writes *conv*'s own output
    tensor, so everything downstream (a graph output included) is untouched.

    Args:
        conv: The ``Conv`` being replaced.
        matmul_name: Name of the new ``MatMul``, which the INT8 plan finds by its prefix.
        patches: The shape :func:`_patch_image` found for *conv*.
        graph: The graph holding *conv*.
        weight: *conv*'s kernel, ``(out_channels, channels, patch, patch)``, in the dtype the graph computes in.
        taken: Tensor names already bound in the graph, extended with the new ones.
        node_names: Node names already in the graph, extended with the new ones.

    Returns:
        The replacement nodes, in order.
    """
    from onnx import helper, numpy_helper

    batch, channels, height, width, patch, out_channels = patches
    stem = matmul_name.rsplit("/", 1)[0]
    rows, cols = (height // patch) * (width // patch), channels * patch * patch
    tensors = {
        key: _unique_name(f"{stem}/{key}", taken)
        for key in (
            "cut_shape",
            "cut",
            "ordered",
            "rows_shape",
            "rows",
            "matrix",
            "product",
            "biased",
            "image_shape",
            "image",
        )
    }
    constants = {
        "cut_shape": [batch, channels, height // patch, patch, width // patch, patch],
        "rows_shape": [batch, rows, cols],
        "image_shape": [batch, height // patch, width // patch, out_channels],
    }
    for key, dims in constants.items():
        graph.initializer.append(numpy_helper.from_array(np.array(dims, np.int64), tensors[key]))
    graph.initializer.append(
        numpy_helper.from_array(np.ascontiguousarray(weight.reshape(out_channels, -1).T), tensors["matrix"])
    )

    def node(op_type: str, inputs: list[str], output: str, name: str, **attributes: Any) -> Any:
        """Build one replacement node called ``<stem>/<name>``, which no other node in the graph has."""
        return helper.make_node(op_type, inputs, [output], _unique_name(f"{stem}/{name}", node_names), **attributes)

    nodes = [
        node("Reshape", [conv.input[0], tensors["cut_shape"]], tensors["cut"], "Cut"),
        node("Transpose", [tensors["cut"]], tensors["ordered"], "Order", perm=[0, 2, 4, 1, 3, 5]),
        node("Reshape", [tensors["ordered"], tensors["rows_shape"]], tensors["rows"], "Rows"),
        helper.make_node("MatMul", [tensors["rows"], tensors["matrix"]], [tensors["product"]], matmul_name),
    ]
    node_names.add(matmul_name)
    result = tensors["product"]
    if len(conv.input) > 2 and conv.input[2]:
        result = tensors["biased"]
        nodes.append(node("Add", [tensors["product"], conv.input[2]], result, "Bias"))
    nodes.append(node("Reshape", [result, tensors["image_shape"]], tensors["image"], "Image"))
    nodes.append(node("Transpose", [tensors["image"]], conv.output[0], "Channels", perm=[0, 3, 1, 2]))
    return nodes


def _patch_embedding_as_matmul(model: Any, *, multiple_of: int = 1) -> int:
    """Rewrite the backbone's patch-embedding ``Conv`` as a ``MatMul`` over flattened patches, in place.

    TensorRT pads a convolution's 3 input channels (to 32 for an INT8 convolution; an FP16 one may pad too, inferred
    from Tesla T4 engine sizes) and stores the padding in the engine as a constant that grows with the batch (see
    :func:`_pads_input_channels`). As a matrix multiply over ``channels * patch * patch`` values per patch (768 for an
    RGB image and 16-pixel patches, 432 for 12-pixel ones) it has no channels to pad, and an INT8 build can quantize it
    like the other backbone layers. The two compute the same sum.

    Only a ``Conv`` inside the backbone encoder that :func:`_pads_input_channels` would flag and that
    :func:`_patch_kernel` and :func:`_patch_image` accept is rewritten, unless its ``<parent>/MatMul`` name is already
    taken, in which case it is left as it is. The shape inference that finds the image size
    runs only when such a ``Conv`` exists. A kernel that is also a graph input is left alone, since it can be replaced
    at run time. The kernel of a replaced ``Conv`` is dropped when nothing else reads it (one reached through an
    ``Identity`` alias is kept). The rewrite is deterministic for a given name, so applying it to the FP32 graph that is
    planned and calibrated and to the FP16 graph that is quantized yields the same ``MatMul`` name.

    Args:
        model: ``ModelProto`` to rewrite; left untouched when it holds no such layer.
        multiple_of: At least 1. Rewrite only a patch whose flattened ``channels * patch * patch`` values are a
            multiple of this. The INT8 plan passes :data:`_INT8_CONV_CHANNEL_MULTIPLE`, which keeps the 768 values of a
            16-pixel patch and leaves out the 432 of a 12-pixel one: on Seg Small and Keypoint Preview that INT8 matrix
            multiply ran no faster than the FP16 one and lowered the AP. The default rewrites every patch embedding.

    Returns:
        The number of layers rewritten.

    Raises:
        ValueError: If *multiple_of* is below 1.
    """
    import onnx
    from onnx import numpy_helper

    if multiple_of < 1:
        raise ValueError(f"multiple_of must be at least 1, got {multiple_of}.")
    graph = model.graph
    initializers = _constant_weights(graph)
    counts = Counter(node.name for node in graph.node)
    overridable = {value.name for value in graph.input}  # a kernel listed here can be replaced at run time
    candidates = [
        (node, kernel)
        for node in graph.node
        if node.op_type == "Conv"
        and node.name.startswith(_BACKBONE_ENCODER)
        and counts[node.name] == 1
        and node.input[1] not in overridable
        and _weight_name(node, initializers)
        and _pads_input_channels(node, initializers)
        and (kernel := _patch_kernel(node, initializers))
        and (kernel[1] * kernel[0] ** 2) % multiple_of == 0
    ]
    if not candidates:
        return 0
    inferred = onnx.shape_inference.infer_shapes(model)
    shapes = {v.name: v for v in (*inferred.graph.value_info, *inferred.graph.input, *inferred.graph.output)}
    taken, node_names = _tensor_names(graph), set(counts)
    replacements: dict[str, list[Any]] = {}
    for conv, kernel in candidates:
        patches = _patch_image(_dims(shapes, conv.input[0]), kernel)
        matmul_name = f"{conv.name.rsplit('/', 1)[0]}/MatMul"
        if patches is None or matmul_name in node_names:
            continue
        weight = numpy_helper.to_array(initializers[conv.input[1]])
        replacements[conv.name] = _patch_matmul_nodes(conv, matmul_name, patches, graph, weight, taken, node_names)
    if replacements:
        kernels = [conv.input[1] for conv, _ in candidates if conv.name in replacements]
        ordered = [new for node in graph.node for new in replacements.get(node.name, [node])]
        del graph.node[:]
        graph.node.extend(ordered)
        _drop_unread_initializers(graph, kernels)
    return len(replacements)


def _trace_projection(start: str, producers: Mapping[str, Any], initializers: Mapping[str, Any]) -> str | None:
    """Walk upstream from a batched-multiply input to the weight-bearing projection that produced it.

    Follows only the shape and scaling ops a projection passes through on its way into attention, including the
    ``Split``, ``Slice`` or ``Gather`` that takes q, k and v apart after a fused ``qkv`` projection, and only the data
    input of an op with shape or index inputs. A path through shape arithmetic (``Shape`` -> ``Sqrt``) or another
    block's output ends without a match.

    Examples:
        >>> from onnx import helper, numpy_helper
        >>> weights = {"w": numpy_helper.from_array(np.zeros((4, 4), np.float32), "w")}
        >>> nodes = [helper.make_node("MatMul", ["x", "w"], ["q"], "q_proj"),
        ...          helper.make_node("Reshape", ["q", "shape"], ["q_heads"], "split")]
        >>> _trace_projection("q_heads", {o: n for n in nodes for o in n.output}, weights)
        'q_proj'
    """
    frontier, seen = [start], set()
    while frontier:
        tensor = frontier.pop()
        node = producers.get(tensor)
        if node is None or id(node) in seen:
            continue
        seen.add(id(node))
        if _weight_name(node, initializers):
            return str(node.name)
        if node.op_type not in _PROJECTION_PASSTHROUGH:
            continue
        data_inputs = node.input[:1] if node.op_type in _DATA_INPUT_ONLY else node.input
        frontier.extend(name for name in data_inputs if name and name not in initializers)
    return None


def _weights_reaching(
    starts: tuple[str, ...], producers: Mapping[str, Any], initializers: Mapping[str, Any]
) -> set[str]:
    """Return the weight-bearing nodes whose output reaches *starts* without passing another weight-bearing node.

    Walks upstream through any op, unlike :func:`_trace_projection`, so a projection behind an op the trace does not
    follow (a ``LayerNormalization`` on q, say) is still found. It ends at the ops in :data:`_SHAPE_ONLY`, which pass on
    no data, and follows only the data input of the ops in :data:`_DATA_INPUT_ONLY`.

    Examples:
        >>> from onnx import helper, numpy_helper
        >>> weights = {"w": numpy_helper.from_array(np.zeros((4, 4), np.float32), "w")}
        >>> nodes = [helper.make_node("MatMul", ["x", "w"], ["q"], "q_proj"),
        ...          helper.make_node("LayerNormalization", ["q", "scale"], ["q_norm"], "norm")]
        >>> _weights_reaching(("q_norm",), {o: n for n in nodes for o in n.output}, weights)
        {'q_proj'}
    """
    frontier, seen, found = list(starts), set(), set()
    while frontier:
        node = producers.get(frontier.pop())
        if node is None or id(node) in seen:
            continue
        seen.add(id(node))
        if _holds_weight(node, initializers):
            found.add(str(node.name))
        elif node.op_type not in _SHAPE_ONLY:
            data_inputs = node.input[:1] if node.op_type in _DATA_INPUT_ONLY else node.input
            frontier.extend(name for name in data_inputs if name and name not in initializers)
    return found


def _output_projection(context: Any, consumers: Mapping[str, list[Any]], initializers: Mapping[str, Any]) -> str | None:
    """Walk downstream from an attention block's output to the projection that is the only reader of its data.

    Examples:
        >>> from onnx import helper, numpy_helper
        >>> weights = {"w": numpy_helper.from_array(np.zeros((4, 4), np.float32), "w")}
        >>> context = helper.make_node("MatMul", ["p", "v"], ["ctx"], "context")
        >>> nodes = [helper.make_node("Transpose", ["ctx"], ["merged"], "merge"),
        ...          helper.make_node("MatMul", ["merged", "w"], ["y"], "out_proj")]
        >>> _output_projection(context, {"ctx": [nodes[0]], "merged": [nodes[1]]}, weights)
        'out_proj'
    """
    tensor = context.output[0]
    for _ in range(4):
        readers = [reader for reader in consumers.get(tensor, []) if reader.op_type not in _SHAPE_ONLY]
        if len(readers) != 1:
            return None
        reader = readers[0]
        if _weight_name(reader, initializers) and reader.input[0] == tensor:
            return str(reader.name)
        if reader.op_type not in ("Reshape", "Transpose"):
            return None
        tensor = reader.output[0]
    return None


def _scores_matmul(softmax: Any, producers: Mapping[str, Any], initializers: Mapping[str, Any]) -> Any | None:
    """Walk up from a ``Softmax`` through scaling and masking ops to the multiply that computed the scores.

    Examples:
        >>> from onnx import helper
        >>> nodes = [helper.make_node("MatMul", ["q", "k"], ["s0"], "scores"),
        ...          helper.make_node("Div", ["s0", "d"], ["s"], "scale"),
        ...          helper.make_node("Softmax", ["s"], ["p"], "softmax")]
        >>> _scores_matmul(nodes[2], {o: n for n in nodes for o in n.output}, {}).name
        'scores'
    """
    # Breadth first, inputs in order: the scores are the nearest multiply, and the first operand of a mask ``Add``.
    frontier, seen = [softmax.input[0]], set()
    while frontier:
        node = producers.get(frontier.pop(0))
        if node is None or id(node) in seen:
            continue
        seen.add(id(node))
        if node.op_type == "MatMul" and not any(name in initializers for name in node.input):
            return node
        if node.op_type in _SCORE_PASSTHROUGH:
            frontier.extend(name for name in node.input if name and name not in initializers)
    return None


def _context_matmul(softmax: Any, consumers: Mapping[str, list[Any]]) -> Any | None:
    """Return the ``MatMul`` that multiplies *softmax*'s probabilities by the values, through casts, or ``None``.

    It must be the only reader of the probabilities besides the ops in :data:`_SHAPE_ONLY`, which read none of them.

    Examples:
        >>> from onnx import helper
        >>> nodes = [helper.make_node("Softmax", ["s"], ["p"], "softmax"),
        ...          helper.make_node("Cast", ["p"], ["p16"], "cast", to=10),
        ...          helper.make_node("MatMul", ["p16", "v"], ["c"], "context")]
        >>> _context_matmul(nodes[0], {"p": [nodes[1]], "p16": [nodes[2]]}).name
        'context'
    """
    tensor = softmax.output[0]
    while True:
        readers = [reader for reader in consumers.get(tensor, []) if reader.op_type not in _SHAPE_ONLY]
        if len(readers) != 1:
            return None
        reader = readers[0]
        if reader.op_type == "MatMul" and reader.input[0] == tensor:
            return reader
        if reader.op_type not in _PROBABILITY_PASSTHROUGH:
            return None
        tensor = reader.output[0]


def _feeds_activation_matmul(softmax: Any, consumers: Mapping[str, list[Any]], initializers: Mapping[str, Any]) -> bool:
    """Return whether *softmax*'s output reaches a ``MatMul`` whose operands are both activations, as attention's does.

    The walk follows every reader of the probabilities, whatever the op (scaling, masking, ``Where``, ``Dropout``,
    shape ops), and stops only at an operation that carries a weight: a projection ends the attention path, and
    anything past it is another block's business.

    Examples:
        >>> from onnx import helper
        >>> nodes = [helper.make_node("Softmax", ["s"], ["p"], "softmax"),
        ...          helper.make_node("MatMul", ["p", "v"], ["c"], "context")]
        >>> _feeds_activation_matmul(nodes[0], {"p": [nodes[1]]}, {}), _feeds_activation_matmul(nodes[0], {}, {})
        (True, False)
    """
    frontier, seen = [softmax.output[0]], set()
    while frontier:
        for reader in consumers.get(frontier.pop(), []):
            if id(reader) in seen:
                continue
            seen.add(id(reader))
            weighted = any(name in initializers for name in reader.input)
            if reader.op_type == "MatMul" and not weighted:
                return True
            if not (weighted and reader.op_type in ("Conv", "Gemm", "MatMul")):
                frontier.extend(reader.output)
    return False


def _attention_blocks(model: Any) -> list[_Attention]:
    """Find every ``MatMul -> Softmax -> MatMul`` attention block of *model*'s top-level graph.

    Only the top-level graph is read: a ``Softmax`` inside an ``If``/``Loop`` subgraph is not seen, and RF-DETR's
    exports contain none.

    A block can run its attention in INT8 when shape inference proves its head size is one of
    :data:`_FUSED_INT8_HEAD_SIZES` and both sequence lengths are at most :data:`_INT8_ATTENTION_MAX_TOKENS`; an unknown
    dimension counts as not.

    Args:
        model: FP32 ``ModelProto`` with static spatial shapes.

    Returns:
        One entry per attention block, with the names of the projections found around it.

    Raises:
        ValueError: If a top-level ``Softmax`` feeds an activation-by-activation multiply but is not
            recognised as a block, so its projections could not be kept out of INT8 with certainty.
    """
    import onnx

    graph = model.graph
    inferred = onnx.shape_inference.infer_shapes(model)
    shapes = {v.name: v for v in (*inferred.graph.value_info, *inferred.graph.input, *inferred.graph.output)}
    initializers = _constant_weights(graph)
    producers = {output: node for node in graph.node for output in node.output}
    consumers = _consumers(graph)

    blocks = []
    for softmax in (node for node in graph.node if node.op_type == "Softmax"):
        scores = _scores_matmul(softmax, producers, initializers)
        context = _context_matmul(softmax, consumers)
        if scores is None or context is None or any(name in initializers for name in (*scores.input, context.input[1])):
            # Whatever its name: a renamed Softmax must not hide an attention block from the projection rules.
            if _feeds_activation_matmul(softmax, consumers, initializers):
                raise ValueError(
                    f"Cannot place INT8 safely: the Softmax {softmax.name!r} feeds a matrix multiply of two "
                    "activations but is not a recognised attention block. INT8 TensorRT export applies to RF-DETR "
                    "model exports only (detection, segmentation or keypoint)."
                )
            continue
        sources = (scores.input[0], scores.input[1], context.input[1])
        projections = {_trace_projection(name, producers, initializers) for name in sources}
        output_projection = _output_projection(context, consumers, initializers)
        projections.add(output_projection)
        score_dims, query_dims = _dims(shapes, scores.output[0]), _dims(shapes, scores.input[0])
        int8 = (
            score_dims is not None
            and query_dims is not None
            and query_dims[-1] in _FUSED_INT8_HEAD_SIZES
            and all(d is not None and d <= _INT8_ATTENTION_MAX_TOKENS for d in score_dims[-2:])
        )
        reaching = frozenset(_weights_reaching(sources, producers, initializers))
        blocks.append(
            _Attention(scores, context, frozenset(p for p in projections if p), output_projection, int8, reaching)
        )
    return blocks


def _feeds_gelu_into(node: Any, consumers: Mapping[str, list[Any]], initializers: Mapping[str, Any]) -> set[str]:
    """Return the weight-bearing nodes that read *node*'s output through a GELU (empty when no GELU follows it).

    Examples:
        >>> from onnx import helper, numpy_helper
        >>> weights = {n: numpy_helper.from_array(np.zeros((4, 4), np.float32), n) for n in ("w1", "w2")}
        >>> nodes = [helper.make_node("MatMul", ["x", "w1"], ["h"], "fc1"),
        ...          helper.make_node("Gelu", ["h"], ["g"], "act"),
        ...          helper.make_node("MatMul", ["g", "w2"], ["y"], "fc2")]
        >>> uses = {"h": [nodes[1]], "g": [nodes[2]]}
        >>> _feeds_gelu_into(nodes[0], uses, weights)
        {'fc2'}
    """
    # Each frontier entry remembers whether its path already went through a GELU op.
    frontier, seen, found = [(node.output[0], False)], set(), set()
    while frontier:
        tensor, through_gelu = frontier.pop()
        for reader in consumers.get(tensor, []):
            if (id(reader), through_gelu) in seen:
                continue
            seen.add((id(reader), through_gelu))
            if _holds_weight(reader, initializers):
                if through_gelu:
                    found.add(str(reader.name))
            elif reader.op_type in _GELU_PATH:
                frontier.extend((name, through_gelu or reader.op_type in _GELU_OPS) for name in reader.output)
            elif through_gelu:
                found.add(str(reader.name))  # any other reader of a GELU output runs in FP16
    return found


def _is_float_pe_mlp(name: str) -> bool:
    """Return whether *name* is an MLP projection of a PE-Core-T backbone block that stays FP16.

    Examples:
        >>> _is_float_pe_mlp("/backbone/backbone.0/encoder/blocks.3/mlp/fc2/MatMul")
        True
        >>> _is_float_pe_mlp("/backbone/backbone.0/encoder/blocks.6/mlp/fc2/MatMul")
        False
        >>> _is_float_pe_mlp("/backbone/backbone.0/encoder/blocks.3/attn/qkv/MatMul")
        False
        >>> _is_float_pe_mlp("/backbone/backbone.0/encoder/encoder/encoder/layer.3/mlp/fc2/MatMul")
        False
    """
    match = _PE_MLP_PROJECTION.match(name)
    return match is not None and int(match.group(1)) < _PE_FLOAT_MLP_BLOCKS


def _refuse_mixed_precision_attention(
    fused_blocks: list[_Attention], float_blocks: list[_Attention], weighted: set[str]
) -> None:
    """Raise unless every attention block is all INT8 or all FP16 together with the layers feeding its q, k and v.

    :func:`_trace_projection` identifies one projection per input; a layer behind any other path (a norm on q, say) is
    known only from :attr:`_Attention.reaching`. A rule that runs after the attention decision (the GELU rule, say) can
    also drop a projection of a fused block.

    Args:
        fused_blocks: The attention blocks quantized whole.
        float_blocks: The attention blocks that stay FP16.
        weighted: Names of the nodes the plan quantizes.

    Raises:
        ValueError: If a fused block lost a projection or a layer reaching it, or if a planned layer reaches an FP16
            block's q, k or v.

    Examples:
        >>> from onnx import helper
        >>> scores = helper.make_node("MatMul", ["q", "k"], ["s"], "scores")
        >>> context = helper.make_node("MatMul", ["p", "v"], ["c"], "context")
        >>> block = _Attention(scores, context, frozenset(), "out", False, frozenset({"q_proj"}))
        >>> _refuse_mixed_precision_attention([], [block], {"q_proj"})
        Traceback (most recent call last):
        ...
        ValueError: Cannot place INT8 safely: the layer 'q_proj' reaches the FP16 attention at 'scores' ...
    """
    for block in fused_blocks:
        missing = sorted((block.projections | block.reaching) - weighted)
        if missing:
            raise ValueError(
                f"Cannot place INT8 safely: the layer {missing[0]!r} feeding the INT8 attention at "
                f"{block.scores.name!r} is left in FP16 by a later placement rule. "
                "For an FP16 export, omit both quantization and calibration_data."
            )
    for block in float_blocks:
        reaching = sorted(block.reaching & weighted)
        if reaching:
            raise ValueError(
                f"Cannot place INT8 safely: the layer {reaching[0]!r} reaches the FP16 attention at "
                f"{block.scores.name!r} without being identified as its q, k or v projection, so it cannot be kept "
                "out of INT8 with that attention. For an FP16 export, omit both quantization and calibration_data."
            )


def plan_int8(model: Any) -> Int8Plan:
    """Decide which nodes of an FP32 RF-DETR graph get INT8 Q/DQ.

    The placement rules, and the measurements behind them, are in the docstring of
    :mod:`rfdetr.export._tensorrt.quantize`.

    Args:
        model: The FP32 ``ModelProto`` the engine is built from.

    Returns:
        The plan, in graph order.

    Raises:
        ValueError: If the graph has nothing to quantize, which means it is not an RF-DETR model export; if an
            attention block's output projection cannot be identified; if an attention block would mix INT8 and FP16
            with the layers feeding its q, k and v (see :func:`_refuse_mixed_precision_attention`); or if a top-level
            ``Softmax`` feeds a multiply of two activations without being a recognised attention block.
    """
    graph = model.graph
    initializers = _constant_weights(graph)
    consumers = _consumers(graph)
    names = [node.name for node in graph.node]
    duplicated = {name for name, count in Counter(names).items() if count > 1}

    weighted = {
        node.name
        for node in graph.node
        if node.name.startswith(_QUANTIZED_REGIONS)
        and node.name not in duplicated
        and _weight_name(node, initializers)
        and not _pads_input_channels(node, initializers)
    }
    blocks = _attention_blocks(model)
    backbone_blocks = [block for block in blocks if block.scores.name.startswith(_INT8_ATTENTION_REGION)]
    unfused_by_shape = [block.scores.name for block in backbone_blocks if not block.int8]
    float_blocks: list[_Attention] = []
    pending = blocks
    # Keeping a block in FP16 can remove a projection another block needs. Recheck the remaining blocks until their
    # projections stabilize, then add the attention input Q/DQ. ONNX node order cannot decide whether a block fuses.
    while True:
        fused_blocks = []
        for block in pending:
            if block.output_projection is None:
                # An output projection must share its attention's precision, which an unknown one cannot be given.
                # TensorRT 11 can compute an FP16 attention with an INT8 output projection incorrectly.
                raise ValueError(
                    f"Cannot place INT8 safely: the output projection of the attention at {block.scores.name!r} "
                    "could not be identified. INT8 TensorRT export applies to RF-DETR model exports only (detection, "
                    "segmentation or keypoint)."
                )
            in_region = block.scores.name.startswith(_INT8_ATTENTION_REGION)
            unnamed = {block.scores.name, block.context.name} & duplicated
            if block.int8 and in_region and not unnamed and (block.projections | block.reaching) <= weighted:
                fused_blocks.append(block)
                continue
            weighted -= block.projections
            float_blocks.append(block)
        if len(fused_blocks) == len(pending):
            break
        pending = fused_blocks

    attention_inputs = {
        (node.name, index) for block in fused_blocks for node in (block.scores, block.context) for index in (0, 1)
    }
    if unfused_by_shape:
        logger.info(
            f"INT8 attention in {len(fused_blocks)} of {len(backbone_blocks)} backbone attention blocks; "
            f"{len(unfused_by_shape)} stay FP16 by shape (e.g. {unfused_by_shape[0]!r}): INT8 attention needs a head "
            f"size in {sorted(_FUSED_INT8_HEAD_SIZES)} and at most {_INT8_ATTENTION_MAX_TOKENS} tokens"
        )

    # The first MLPs of a PE-Core-T backbone carry the outlier activation that INT8 cannot represent (see the constant).
    weighted -= {name for name in weighted if _is_float_pe_mlp(name)}

    # A projection feeding an FP16 consumer through a GELU comes back as NaN from TensorRT; dropping one projection can
    # expose another, so repeat until nothing changes.
    by_name = {node.name: node for node in graph.node}
    changed = True
    while changed:
        changed = False
        for name in sorted(weighted):
            if not _feeds_gelu_into(by_name[name], consumers, initializers) <= weighted:
                weighted.discard(name)
                changed = True

    _refuse_mixed_precision_attention(fused_blocks, float_blocks, weighted)
    if not weighted:
        raise ValueError(
            "Found no backbone encoder or decoder layer to quantize in this graph; INT8 TensorRT export applies to "
            "RF-DETR model exports only (detection, segmentation or keypoint). Layers are found by the node-name "
            f"prefixes {list(_QUANTIZED_REGIONS)} that the TorchScript ONNX exporter (dynamo=False) gives them."
        )
    order = {name: index for index, name in enumerate(names)}
    activations = sorted({(name, 0) for name in weighted} | attention_inputs, key=lambda key: (order[key[0]], key[1]))
    return Int8Plan(weighted=tuple(sorted(weighted, key=order.__getitem__)), activations=tuple(activations))
