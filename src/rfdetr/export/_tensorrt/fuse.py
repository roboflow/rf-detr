# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Rewrites of the quantized graph that let TensorRT run an INT8 engine in fewer kernels.

TensorRT decides which ops share a kernel from the shape of the graph it is given, so two graphs that compute the same
function can run at different speeds. :func:`fuse_kernels` edits the finished INT8 graph, after the Q/DQ pairs are in
place, into the same function written with fewer layout changes and fewer, wider matrix multiplies. The activation
scales stay what calibration made them, and so do the INT8 integers, except where a LayerScale folds into a weight: a
negative factor flips a channel's sign, and a channel whose folded step is near or below :data:`_MIN_FOLDED_STEP` is
rounded again to the step FP16 can hold. Otherwise only FP16 roundings move. No op is added between a GELU and the
projection that reads it, which would cost accuracy (see :mod:`rfdetr.export._tensorrt.quantize`).

Each rewrite looks for its own pattern and leaves that part of the graph alone when it is not there, so a backbone, a
head or a decoder depth it does not know costs speed, never correctness. What a chain of layout ops does is not assumed
from the names or the number of its nodes: the chain is run on numbered elements (:meth:`_GraphEditor.rearrangement`)
and the result is compared with the layout the rewrite replaces.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from graphlib import TopologicalSorter
from typing import Any, NamedTuple

import numpy as np
from numpy.typing import NDArray

from rfdetr.export._tensorrt._graph import (
    _QUANTIZATION_OP_TYPES,
    _consumers,
    _iter_graphs,
    _subgraphs,
    _tensor_names,
    _unique_name,
)
from rfdetr.export._tensorrt._int8_plan import _dims
from rfdetr.utilities.logger import get_logger

logger = get_logger()

#: Ops that only move, drop or repeat the elements of their first input.
_LAYOUT_OPS = frozenset(
    {"Expand", "Flatten", "Identity", "Reshape", "Slice", "Squeeze", "Tile", "Transpose", "Unsqueeze"}
)

#: Ops whose output differs from run to run, so it is no constant even when every input is.
_RANDOM_OPS = frozenset(
    {"Bernoulli", "Dropout", "Multinomial", "RandomNormal", "RandomNormalLike", "RandomUniform", "RandomUniformLike"}
)

#: The ops a projector is made of, all of which can run on channels-last tokens.
_PROJECTOR_OPS = frozenset({"Concat", "Conv", "LayerNormalization", "Mul", "Reshape", "Sigmoid", "Split", "Transpose"})

#: The matrix multiply of the DINOv2 patch embedding, as ``_int8_plan._patch_embedding_as_matmul`` names it.
_PATCH_PRODUCT = re.compile(r"^/backbone/backbone\.0/encoder/.*patch_embeddings/projection/MatMul$")

#: The first backbone norm, which reads the windows of embedded patches.
_FIRST_NORM = re.compile(r"^/backbone/backbone\.0/encoder/.*/layer\.0/norm1/LayerNormalization$")

#: The LayerScale multiplies of the DINOv2 backbone blocks.
_LAYER_SCALE = re.compile(r"^/backbone/backbone\.0/encoder/.*/layer_scale\d+/Mul$")

#: The softmax of each decoder self-attention (the keypoint decoder's ``kp_inst_self_attn`` is not one of them).
_SELF_ATTENTION = re.compile(r"^/transformer/decoder/layers\.\d+/self_attn/Softmax$")

#: The projections of a deformable attention that read the same quantized activation as another one.
_DEFORMABLE_PROJECTION = re.compile(
    r"^/transformer/decoder/layers\.\d+/\w*cross_attn/(attention_weights|sampling_offsets|value_proj)/MatMul$"
)

#: Smallest INT8 weight step a folded LayerScale may leave in FP16. Below it FP16 has too few bits for the step itself,
#: so the channel keeps this step and its integers shrink instead.
_MIN_FOLDED_STEP = 2.0**-19

#: Largest magnitude of a symmetric INT8 weight.
_INT8_MAX = 127

#: ``Slice`` end that means "to the end of the axis".
_TO_THE_END = np.iinfo(np.int64).max


def fuse_kernels(model: Any) -> dict[str, int]:
    """Rewrite the quantized *model*, in place, so that TensorRT runs the same arithmetic in fewer kernels.

    Constants are folded first. Then each rewrite is tried:

    * ``window_patches``: image patches are cut straight into window order, and the bias, position embedding and class
      token become constants;
    * ``layer_scales``: a LayerScale moves into the bias and weight before it;
    * ``projectors``: the projector runs on channels-last tokens, with one norm for all backbone feature maps;
    * ``point_sums``: a deformable attention's weighted sum becomes products of slices;
    * ``self_attentions``: the decoder self-attentions share one projection of the position embedding;
    * ``shared_projections``: INT8 projections that read one activation become one matrix multiply.

    The graph must have a static batch, which every INT8 export has; a part whose shape is not known is left alone. The
    graph's inputs and outputs are unchanged.

    Args:
        model: The quantized ``ModelProto``.

    Returns:
        How many times each rewrite applied, by the names above.

    Examples:
        >>> from onnx import TensorProto, helper
        >>> graph = helper.make_graph([helper.make_node("Relu", ["x"], ["y"])], "g",
        ...     [helper.make_tensor_value_info("x", TensorProto.FLOAT16, [1])],
        ...     [helper.make_tensor_value_info("y", TensorProto.FLOAT16, [1])])
        >>> sorted(set(fuse_kernels(helper.make_model(graph)).values()))
        [0]
    """
    folded = _fold_constants(model)
    editor = _GraphEditor(model)
    counts = {name: rewrite(editor) for name, rewrite in _REWRITES.items()}
    if any(counts.values()):
        editor.write()
    logger.debug(f"INT8 graph: folded {folded} constant node(s), {len(model.graph.node)} left, rewrites {counts}")
    return counts


def _evaluate(
    model: Any, nodes: Sequence[Any], constants: Iterable[Any], feeds: Mapping[str, NDArray[Any]], outputs: list[str]
) -> list[Any]:
    """Run *nodes* on onnxruntime's CPU provider and return the tensors called *outputs*.

    Args:
        model: The model the nodes come from, for its opset and IR version.
        nodes: The nodes to run, in dependency order.
        constants: The ``TensorProto`` constants they read.
        feeds: The other tensors they read.
        outputs: The tensors to return.

    Returns:
        One array per name in *outputs*.

    Examples:
        >>> from onnx import helper
        >>> node = helper.make_node("Neg", ["x"], ["y"])
        >>> model = helper.make_model(helper.make_graph([], "g", [], []), opset_imports=[helper.make_opsetid("", 17)],
        ...     ir_version=9)
        >>> _evaluate(model, [node], [], {"x": np.array([1.0, 2.0])}, ["y"])[0].tolist()
        [-1.0, -2.0]
    """
    import onnxruntime
    from onnx import helper

    inputs = [
        helper.make_tensor_value_info(name, helper.np_dtype_to_tensor_dtype(value.dtype), value.shape)
        for name, value in feeds.items()
    ]
    results = [helper.make_empty_tensor_value_info(name) for name in outputs]
    graph = helper.make_graph(list(nodes), "part", inputs, results, list(constants))
    part = helper.make_model(graph, opset_imports=model.opset_import, ir_version=model.ir_version)
    options = onnxruntime.SessionOptions()
    options.log_severity_level = 3  # a folded constant is expected here, not worth a warning
    session = onnxruntime.InferenceSession(part.SerializeToString(), options, providers=["CPUExecutionProvider"])
    return list(session.run(outputs, dict(feeds)))


def _static_shapes(model: Any) -> dict[str, tuple[int, ...]]:
    """Map every tensor of *model* whose shape inference knows in full to that shape, constants included.

    Examples:
        >>> from onnx import TensorProto, helper
        >>> graph = helper.make_graph([helper.make_node("Relu", ["x"], ["y"])], "g",
        ...     [helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 3])],
        ...     [helper.make_tensor_value_info("y", TensorProto.FLOAT, None)])
        >>> _static_shapes(helper.make_model(graph))["y"]
        (2, 3)
    """
    import onnx

    bare = onnx.ModelProto()
    bare.CopyFrom(model)
    del bare.graph.value_info[:]  # shapes recorded before a fold are less precise and would be kept
    graph = onnx.shape_inference.infer_shapes(bare).graph
    infos = {info.name: info for info in (*graph.value_info, *graph.input, *graph.output)}
    shapes = {name: _dims(infos, name) for name in infos}
    shapes |= {init.name: tuple(init.dims) for init in graph.initializer}
    return {
        name: tuple(size for size in shape if size is not None)
        for name, shape in shapes.items()
        if shape is not None and None not in shape
    }


def _attribute(node: Any, name: str, default: Any = None) -> Any:
    """Return the value of *node*'s attribute called *name*, or *default* when it has none.

    Examples:
        >>> from onnx import helper
        >>> _attribute(helper.make_node("Softmax", ["x"], ["y"], axis=-1), "axis"), _attribute(
        ...     helper.make_node("Softmax", ["x"], ["y"]), "axis", 1)
        (-1, 1)
    """
    from onnx import helper

    return next((helper.get_attribute_value(a) for a in node.attribute if a.name == name), default)


def _reads(node: Any) -> set[str]:
    """Return every tensor *node* reads, with the names its subgraphs mention (the outer ones among them).

    Examples:
        >>> from onnx import helper
        >>> branch = helper.make_graph([helper.make_node("Relu", ["outer"], ["inner"])], "branch", [], [])
        >>> sorted(_reads(helper.make_node("If", ["flag"], ["y"], then_branch=branch, else_branch=branch)))
        ['flag', 'outer']
    """
    nested = (inner for subgraph in _subgraphs(node) for graph in _iter_graphs(subgraph) for inner in graph.node)
    return {name for reader in (node, *nested) for name in reader.input if name}


def _in_dependency_order(nodes: Sequence[Any]) -> list[Any]:
    """Return *nodes* with each one behind the nodes whose outputs it reads, as ONNX requires.

    Examples:
        >>> from onnx import helper
        >>> nodes = [helper.make_node("Relu", ["b"], ["c"]), helper.make_node("Relu", ["a"], ["b"])]
        >>> [node.output[0] for node in _in_dependency_order(nodes)]
        ['b', 'c']
    """
    writer = {name: index for index, node in enumerate(nodes) for name in node.output if name}
    order = TopologicalSorter(
        {index: sorted({writer[name] for name in _reads(node) if name in writer}) for index, node in enumerate(nodes)}
    )
    return [nodes[index] for index in order.static_order()]


def _write_graph(graph: Any, nodes: Sequence[Any]) -> None:
    """Make *nodes* the nodes of *graph*, dropping those, and the constants, that nothing reads any more.

    Examples:
        >>> from onnx import TensorProto, helper, numpy_helper
        >>> nodes = [helper.make_node("Relu", ["x"], ["y"]), helper.make_node("Add", ["x", "one"], ["unread"])]
        >>> graph = helper.make_graph(nodes, "g", [], [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1])],
        ...     [numpy_helper.from_array(np.ones(1, np.float32), "one")])
        >>> _write_graph(graph, nodes)
        >>> [node.op_type for node in graph.node], len(graph.initializer)
        (['Relu'], 0)
    """
    writer = {name: index for index, node in enumerate(nodes) for name in node.output if name}
    read = {output.name for output in graph.output}
    pending, live = list(read), set()
    while pending:
        index = writer.get(pending.pop())
        if index is not None and index not in live:
            live.add(index)
            names = _reads(nodes[index])
            pending.extend(names - read)
            read |= names
    kept = [init for init in graph.initializer if init.name in read]
    del graph.node[:]
    graph.node.extend(node for index, node in enumerate(nodes) if index in live)
    del graph.initializer[:]
    graph.initializer.extend(kept)
    del graph.value_info[:]  # optional, and it still describes tensors that are gone


def _fold_constants(model: Any) -> int:
    """Replace every node of *model* that depends on constants only by its value, in place.

    The ``Shape`` of a tensor whose shape is static counts as a constant. Q/DQ pairs, which carry the engine's
    precision, random ops and nodes holding a subgraph are kept.

    Returns:
        The number of nodes removed.

    Examples:
        >>> from onnx import TensorProto, helper
        >>> nodes = [helper.make_node("Shape", ["x"], ["shape"]), helper.make_node("Reshape", ["x", "shape"], ["y"])]
        >>> graph = helper.make_graph(nodes, "g", [helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 3])],
        ...     [helper.make_tensor_value_info("y", TensorProto.FLOAT, [2, 3])])
        >>> _fold_constants(helper.make_model(graph))
        1
    """
    from onnx import numpy_helper

    graph, before = model.graph, len(model.graph.node)
    while values := _constant_values(model):
        graph.initializer.extend(numpy_helper.from_array(value, name) for name, value in values.items())
        _write_graph(graph, [node for node in graph.node if not values.keys() & set(node.output)])
    return before - len(graph.node)


def _constant_values(model: Any) -> dict[str, Any]:
    """Return the value of every node output of *model* that shapes and constants alone give, by tensor name.

    A ``Shape`` folded here can make the shapes behind it static, so :func:`_fold_constants` asks again after each fold.

    Examples:
        >>> from onnx import TensorProto, helper
        >>> graph = helper.make_graph([helper.make_node("Shape", ["x"], ["shape"])], "g",
        ...     [helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 3])],
        ...     [helper.make_tensor_value_info("shape", TensorProto.INT64, [2])])
        >>> _constant_values(helper.make_model(graph))["shape"].tolist()
        [2, 3]
    """
    from onnx import numpy_helper

    shapes = _static_shapes(model)
    constants = {init.name: init for init in model.graph.initializer}
    known, values, ready = set(constants), {}, []
    for node in model.graph.node:
        if node.op_type in _QUANTIZATION_OP_TYPES | _RANDOM_OPS:
            continue
        if node.op_type == "Shape" and node.input[0] in shapes:
            span = slice(_attribute(node, "start", 0), _attribute(node, "end"))
            values[node.output[0]] = np.array(shapes[node.input[0]][span], np.int64)
        elif set(filter(None, node.input)) <= known and not any(True for _ in _subgraphs(node)):
            ready.append(node)
        else:
            continue
        known.update(node.output)
    if not ready:
        return values
    read = {name for node in ready for name in node.input}
    sizes = [numpy_helper.from_array(value, name) for name, value in values.items()]
    inputs = [tensor for tensor in (*constants.values(), *sizes) if tensor.name in read]
    wanted = [name for node in ready for name in node.output if name]
    try:
        return values | dict(zip(wanted, _evaluate(model, ready, inputs, {}, wanted)))
    except Exception as error:
        # onnxruntime's errors share no base class, and folding only makes the engine faster: a constant it cannot
        # evaluate must not stop an export that builds without it.
        logger.debug(f"Constant folding of the INT8 graph stopped: {error}")
        return {}


class _GraphEditor:
    """Lookups and edits on one graph while the rewrites run.

    A rewrite adds the nodes of the new form and then lets the last one take over the name of the tensor it replaces
    (:meth:`take_over`). Every other reader of that tensor, a subgraph or a graph output included, so reads the new
    value under the old name, and a tensor inside the old form that something else still reads keeps its nodes.
    :meth:`write` drops what nothing reads any more.

    Examples:
        >>> from onnx import TensorProto, helper
        >>> graph = helper.make_graph([helper.make_node("Neg", ["x"], ["y"], "neg")], "g",
        ...     [helper.make_tensor_value_info("x", TensorProto.FLOAT, [2])],
        ...     [helper.make_tensor_value_info("y", TensorProto.FLOAT, [2])])
        >>> model = helper.make_model(graph)
        >>> editor = _GraphEditor(model)
        >>> editor.take_over("y", editor.add("Abs", ["x"]))
        >>> editor.write()
        >>> [(node.op_type, node.output[0]) for node in model.graph.node]
        [('Abs', 'y')]
    """

    def __init__(self, model: Any) -> None:
        graph = model.graph
        self.model = model
        self.nodes: list[Any] = list(graph.node)
        self.shapes = _static_shapes(model)
        self._constants = {init.name: init for init in graph.initializer}
        self._added: dict[str, Any] = {}
        self._producers = {name: node for node in graph.node for name in node.output if name}
        self._readers = _consumers(graph)
        captured = {name for node in graph.node for name in _reads(node) - set(node.input)}
        self._read_outside = captured | {output.name for output in graph.output}
        self._taken = _tensor_names(graph) | {node.name for nested in _iter_graphs(graph) for node in nested.node}

    def constant(self, tensor: str) -> NDArray[Any] | None:
        """Return the value of *tensor* when it is a constant, else ``None``."""
        from onnx import numpy_helper

        found = self._constants.get(tensor)
        return None if found is None else np.asarray(numpy_helper.to_array(found))

    def producer(self, tensor: str, op_type: str | None = None) -> Any | None:
        """Return the node that writes *tensor*, or ``None`` when there is none or it is not an *op_type*."""
        node = self._producers.get(tensor)
        return node if node is not None and op_type in (None, node.op_type) else None

    def sole_reader(self, tensor: str, op_type: str | None = None) -> Any | None:
        """Return the node that reads *tensor* when nothing else does, a subgraph or graph output included."""
        readers = self._readers.get(tensor, [])
        if len(readers) != 1 or tensor in self._read_outside or op_type not in (None, readers[0].op_type):
            return None
        return readers[0]

    def read_beside(self, tensor: str, nodes: Collection[Any]) -> bool:
        """Return whether anything other than *nodes* reads *tensor*."""
        inside = {node.output[0] for node in nodes}
        readers = self._readers.get(tensor, [])
        return tensor in self._read_outside or any(node.output[0] not in inside for node in readers)

    def matching(self, pattern: re.Pattern[str]) -> list[Any]:
        """Return the nodes whose name matches *pattern*, in graph order."""
        return [node for node in self.nodes if pattern.match(node.name)]

    def constant_operand(self, node: Any) -> tuple[NDArray[Any], str] | None:
        """Return the constant input of a two-input *node* and its other input, or ``None`` unless one is constant."""
        values = [self.constant(tensor) for tensor in node.input]
        if len(values) != 2 or (values[0] is None) == (values[1] is None):
            return None
        return (values[0], str(node.input[1])) if values[0] is not None else (np.asarray(values[1]), str(node.input[0]))

    def before_layout(self, tensor: str) -> str:
        """Return the tensor that *tensor* is a rearrangement of, walking back through the layout ops."""
        while (node := self.producer(tensor)) is not None and node.op_type in _LAYOUT_OPS:
            tensor = node.input[0]
        return tensor

    def after_layout(self, tensor: str) -> str:
        """Return the last tensor the layout ops after *tensor* make, as long as nothing else reads what is between."""
        while (node := self.sole_reader(tensor)) is not None and node.op_type in _LAYOUT_OPS:
            tensor = node.output[0]
        return tensor

    def between(self, starts: Collection[str], end: str, op_types: Collection[str]) -> list[Any] | None:
        """Return the nodes that compute *end* from *starts* and constants, in dependency order.

        Returns ``None`` when *end* also depends on anything else or on an op outside *op_types*.
        """
        found: dict[str, Any] = {}
        pending = [end]
        while pending:
            tensor = pending.pop()
            if not tensor or tensor in starts or tensor in self._constants:
                continue
            node = self._producers.get(tensor)
            if node is None or node.op_type not in op_types:
                return None
            if node.output[0] not in found:
                found[node.output[0]] = node
                pending.extend(node.input)
        return _in_dependency_order(list(found.values()))

    def rearrangement(self, start: str, end: str) -> tuple[NDArray[np.int64], NDArray[np.float64]] | None:
        """Return where each element of *end* comes from in *start*, and the constant added to it on the way.

        The ops between the two are run twice, on zeros and on numbered elements, so the answer does not depend on how
        the exporter wrote the layout change.

        Returns:
            For each element of *end*, the flat index in *start* (-1 for an element made of constants only) and the
            constant; ``None`` when the path holds an op that does more than move elements or add constants.
        """
        from onnx import TensorProto, numpy_helper

        nodes = self.between({start}, end, _LAYOUT_OPS | {"Add", "Concat"})
        shape = self.shapes.get(start)
        if nodes is None or shape is None:
            return None
        numbers = np.arange(1, math.prod(shape) + 1, dtype=np.float64).reshape(shape)
        if not nodes:
            return numbers.astype(np.int64) - 1, np.zeros(shape)
        constants = []
        for name in sorted({name for node in nodes for name in node.input} & self._constants.keys()):
            tensor = self._constants[name]
            if tensor.data_type in (TensorProto.FLOAT, TensorProto.FLOAT16):
                tensor = numpy_helper.from_array(numpy_helper.to_array(tensor).astype(np.float64), name)
            constants.append(tensor)
        offset, moved = (
            _evaluate(self.model, nodes, constants, {start: values}, [end])[0]
            for values in (np.zeros(shape, np.float64), numbers)
        )
        return np.rint(moved - offset).astype(np.int64) - 1, offset

    def moves(self, start: str, end: str) -> NDArray[np.int64] | None:
        """Return where each element of *end* comes from in *start*, or ``None`` when anything is added on the way."""
        found = self.rearrangement(start, end)
        return None if found is None or found[1].any() else found[0]

    def _store(self, values: NDArray[Any], base: str) -> str:
        """Add *values* as a constant and return its name."""
        from onnx import numpy_helper

        name = _unique_name(base, self._taken)
        self._constants[name] = self._added[name] = numpy_helper.from_array(np.ascontiguousarray(values), name)
        self.shapes[name] = values.shape
        return name

    def add_node(
        self, op_type: str, inputs: Sequence[str | NDArray[Any]], outputs: int = 1, base: str = "", **attributes: Any
    ) -> Any:
        """Add a node and return it; an array among *inputs* becomes a constant, and *base* starts the node's name."""
        from onnx import helper

        name = _unique_name(base or f"/int8_fused/{op_type}", self._taken)
        names = [
            value if isinstance(value, str) else self._store(value, f"{name}_constant_{index}")
            for index, value in enumerate(inputs)
        ]
        results = [_unique_name(f"{name}_output_{index}", self._taken) for index in range(outputs)]
        node = helper.make_node(op_type, names, results, name, **attributes)
        self.nodes.append(node)
        self._producers.update(dict.fromkeys(results, node))
        for tensor in names:
            self._readers.setdefault(tensor, []).append(node)
        return node

    def add(self, op_type: str, inputs: Sequence[str | NDArray[Any]], **attributes: Any) -> str:
        """Add a one-output node and return the name of its output."""
        return str(self.add_node(op_type, inputs, **attributes).output[0])

    def add_like(self, node: Any, inputs: Sequence[str | NDArray[Any]], **changed: Any) -> str:
        """Add a copy of *node*, named after it, that reads *inputs* with the attributes *changed*."""
        from onnx import helper

        attributes = {a.name: helper.get_attribute_value(a) for a in node.attribute}
        return str(self.add_node(node.op_type, inputs, base=node.name, **(attributes | changed)).output[0])

    def reshape(self, tensor: str, *shape: int) -> str:
        """Reshape *tensor* to the static *shape*."""
        return self.add("Reshape", [tensor, np.array(shape, np.int64)])

    def transpose(self, tensor: str, *order: int) -> str:
        """Transpose *tensor* to the axis *order*."""
        return self.add("Transpose", [tensor], perm=list(order))

    def split(self, tensor: str, sizes: Sequence[int], axis: int = -1) -> list[str]:
        """Split *tensor* into parts of *sizes* along *axis*; one part is the tensor itself."""
        if len(sizes) == 1:
            return [tensor]
        node = self.add_node("Split", [tensor, np.array(sizes, np.int64)], outputs=len(sizes), axis=axis)
        return list(node.output)

    def take_over(self, replaced: str, tensor: str) -> None:
        """Give *tensor* the name of *replaced*, so that everything that reads *replaced* reads it instead."""
        old, new = self._producers[replaced], self._producers[tensor]
        retired = _unique_name(f"{replaced}_before_fusion", self._taken)
        old.output[list(old.output).index(replaced)] = retired
        new.output[list(new.output).index(tensor)] = replaced
        self._producers |= {retired: old, replaced: new}
        del self._producers[tensor]
        for node in self._readers.pop(tensor, []):
            for index, name in enumerate(node.input):
                if name == tensor:
                    node.input[index] = replaced
            self._readers.setdefault(replaced, []).append(node)

    def write(self) -> None:
        """Put the edited nodes back into the model, without those nothing reads."""
        self.model.graph.initializer.extend(self._added.values())
        _write_graph(self.model.graph, _in_dependency_order(self.nodes))


class _Linear(NamedTuple):
    """A ``MatMul`` by a constant or quantized-constant matrix followed by its bias ``Add``."""

    product: Any
    add: Any
    data: str
    weight: str
    units: int
    bias: NDArray[Any]


def _linear(editor: _GraphEditor, output: str) -> _Linear | None:
    """Return the linear layer whose result is *output*, or ``None`` when it is not one.

    The product must be read by the ``Add`` alone, and the bias must hold one value per output channel.
    """
    add = editor.producer(output, "Add")
    operands = editor.constant_operand(add) if add is not None else None
    if operands is None:
        return None
    bias, tensor = operands
    product = editor.producer(tensor, "MatMul")
    if product is None or editor.sole_reader(tensor) is None:
        return None
    shape = editor.shapes.get(product.input[1], ())
    if len(shape) != 2 or bias.shape != (shape[1],):
        return None
    return _Linear(product, add, product.input[0], product.input[1], shape[1], bias)


class _Int8Weight(NamedTuple):
    """The constants of a symmetric INT8 weight with one scale per output channel."""

    integers: NDArray[np.int8]
    scales: NDArray[Any]


def _int8_weight(editor: _GraphEditor, tensor: str) -> _Int8Weight | None:
    """Return the INT8 constants *tensor* is dequantized from, or ``None`` when it is not such a weight."""
    node = editor.producer(tensor, "DequantizeLinear")
    if node is None or len(node.input) != 3 or _attribute(node, "axis", 1) != 1:
        return None
    integers, scales, zero_points = (editor.constant(name) for name in node.input)
    if integers is None or scales is None or zero_points is None or zero_points.any():
        return None
    if integers.dtype != np.int8 or integers.ndim != 2 or scales.shape != integers.shape[1:]:
        return None
    return _Int8Weight(integers, scales)


def _add_int8_weight(editor: _GraphEditor, integers: NDArray[np.int8], scales: NDArray[Any]) -> str:
    """Add the ``DequantizeLinear`` of a symmetric per-channel INT8 weight and return its output."""
    return editor.add("DequantizeLinear", [integers, scales, np.zeros(scales.shape, np.int8)], axis=1)


def _fold_layer_scales(editor: _GraphEditor) -> int:
    """Fold each backbone LayerScale into the bias and weight of the projection before it.

    An INT8 weight takes the factor into its per-channel scale, and its sign into the integers, so the multiply and the
    residual add that follow it stay in the projection's own kernel with nothing in between.
    """
    applied = 0
    for node in editor.matching(_LAYER_SCALE):
        operands = editor.constant_operand(node) if node.op_type == "Mul" else None
        if operands is None or editor.sole_reader(operands[1]) is None:
            continue
        factors, scaled = operands
        reshape = editor.producer(scaled, "Reshape")
        output = reshape.input[0] if reshape is not None else scaled
        linear = _linear(editor, output)
        sizes = {editor.shapes.get(tensor, (0,))[-1:] for tensor in (output, scaled)}
        if linear is None or factors.shape != (linear.units,) or sizes != {(linear.units,)}:
            continue  # a Reshape that keeps the last axis keeps the channels
        weight = _scaled_weight(editor, linear.weight, factors.astype(np.float64))
        if weight is None or editor.sole_reader(output) is None:
            continue
        bias = (linear.bias * factors.astype(np.float64)).astype(linear.bias.dtype)
        result = editor.add_like(linear.add, [editor.add_like(linear.product, [linear.data, weight]), bias])
        if reshape is not None:
            result = editor.add_like(reshape, [result, reshape.input[1]])
        editor.take_over(node.output[0], result)
        applied += 1
    return applied


def _scaled_weight(editor: _GraphEditor, tensor: str, factors: NDArray[np.float64]) -> str | NDArray[Any] | None:
    """Return the weight *tensor* with each output channel multiplied by its factor, or ``None`` if it is no weight."""
    values = editor.constant(tensor)
    if values is not None:
        return np.asarray((values * factors).astype(values.dtype))
    weight = _int8_weight(editor, tensor)
    if weight is None or weight.integers.min(initial=0) < -_INT8_MAX:  # -128 has no negative in INT8
        return None
    exact = weight.scales * factors
    scales = np.maximum(np.abs(exact), _MIN_FOLDED_STEP).astype(weight.scales.dtype)
    # The ratio is 1 or -1 for most channels. One whose folded step is near or below the floor is rounded again to the
    # step FP16 holds, which can carry 127 past the INT8 range.
    integers = np.clip(np.round(weight.integers * (exact / scales)), -_INT8_MAX, _INT8_MAX).astype(np.int8)
    return _add_int8_weight(editor, integers, scales)


def _merge_shared_projections(editor: _GraphEditor) -> int:
    """Merge the INT8 projections of the decoder's deformable attentions that read the same quantized activation.

    The sampling offsets and attention weights of one attention become one matrix multiply, and so do the value
    projections of all layers that read one encoder memory. Each output channel keeps its integers and its scale.
    """
    groups: dict[tuple[str, str], list[tuple[_Linear, _Int8Weight]]] = {}
    for node in editor.matching(_DEFORMABLE_PROJECTION):
        add = editor.sole_reader(node.output[0], "Add") if node.op_type == "MatMul" else None
        linear = _linear(editor, add.output[0]) if add is not None else None
        weight = _int8_weight(editor, linear.weight) if linear is not None else None
        if linear is None or weight is None:
            continue
        attention, layer, _ = node.name.rsplit("/", 2)
        owner = layer if layer == "value_proj" else attention
        groups.setdefault((linear.data, owner), []).append((linear, weight))
    merged = [group for group in groups.values() if len(group) > 1]
    for group in merged:
        linears, weights = zip(*group)
        integers = np.concatenate([weight.integers for weight in weights], axis=1)
        wide = _add_int8_weight(editor, integers, np.concatenate([weight.scales for weight in weights]))
        product = editor.add("MatMul", [linears[0].data, wide])
        total = editor.add("Add", [product, np.concatenate([linear.bias for linear in linears])])
        for linear, part in zip(linears, editor.split(total, [linear.units for linear in linears])):
            editor.take_over(linear.add.output[0], part)
    return len(merged)


def _write_point_sums(editor: _GraphEditor) -> int:
    """Write each deformable attention's weighted sum over its sampling points as a sum of products.

    TensorRT runs ``Mul`` and ``ReduceSum`` as two kernels and the transposes around them as more. Products of slices of
    the query-first samples are one elementwise expression, whose result is already in query order.
    """
    return sum(_write_point_sum(editor, node) for node in list(editor.nodes) if node.op_type == "ReduceSum")


class _PointSum(NamedTuple):
    """A weighted sum over sampling points: samples, weights and result, and ``(batch, query, head, point)`` sizes."""

    samples: str
    query_weights: str
    attended: str
    batch: int
    queries: int
    heads: int
    points: int
    channels: int


def _point_sum(editor: _GraphEditor, total: Any) -> _PointSum | None:
    """Return the weighted sum that the ``ReduceSum`` *total* ends, or ``None`` when it is laid out another way."""
    product = editor.producer(total.input[0], "Mul")
    axes = editor.constant(total.input[1]) if len(total.input) > 1 else None
    if product is None or axes is None or axes.tolist() != [-1] or _attribute(total, "keepdims", 1):
        return None
    samples = next((tensor for tensor in product.input if editor.producer(tensor, "GridSample")), None)
    if samples is None or editor.sole_reader(product.output[0]) is None:
        return None
    weights = product.input[1] if product.input[0] == samples else product.input[0]
    query_weights, attended = editor.before_layout(weights), editor.after_layout(total.output[0])
    shape, weight_shape = editor.shapes.get(samples, ()), editor.shapes.get(query_weights, ())
    if len(shape) != 4 or len(weight_shape) != 4:
        return None
    batch, queries, heads, points = weight_shape
    channels = shape[1]
    if shape != (batch * heads, channels, queries, points):
        return None
    if editor.shapes.get(attended) != (batch, queries, heads * channels):
        return None
    by_head = np.arange(math.prod(weight_shape)).reshape(weight_shape).transpose(0, 2, 1, 3)
    by_query = np.arange(batch * heads * channels * queries).reshape(batch, heads * channels, queries)
    if not _equal(editor.moves(query_weights, weights), by_head.reshape(-1, 1, queries, points)) or not _equal(
        editor.moves(total.output[0], attended), by_query.transpose(0, 2, 1)
    ):
        return None
    return _PointSum(samples, query_weights, attended, batch, queries, heads, points, channels)


def _write_point_sum(editor: _GraphEditor, total: Any) -> bool:
    """Rewrite one ``ReduceSum(samples * weights)`` and the transposes around it; return whether it applied."""
    found = _point_sum(editor, total)
    if found is None:
        return False
    batch, queries, heads, points, channels = found[3:]
    split_heads = editor.reshape(found.samples, batch, heads, channels, queries, points)
    values = editor.split(editor.transpose(split_heads, 0, 3, 1, 2, 4), [1] * points)
    factors = editor.split(editor.reshape(found.query_weights, batch, queries, heads, 1, points), [1] * points)
    result = ""
    for value, factor in zip(values, factors):
        term = editor.add("Mul", [value, factor])
        result = editor.add("Add", [result, term]) if result else term
    editor.take_over(found.attended, editor.reshape(result, batch, queries, heads * channels))
    return True


def _equal(found: NDArray[Any] | None, expected: NDArray[Any]) -> bool:
    """Return whether a layout was found and is the *expected* one.

    Examples:
        >>> _equal(np.array([0, 1]), np.array([0, 1])), _equal(None, np.array([0, 1]))
        (True, False)
    """
    return found is not None and np.array_equal(found, expected)


def _windows(batch: int, cells: int, height: int, width: int) -> tuple[int, int, int] | None:
    """Return ``(windows per side, rows, columns)`` of the windows a *height* by *width* grid is cut into.

    Args:
        batch: Images in the batch.
        cells: Length of the window axis, ``batch * windows per side ** 2``.
        height: Rows of patches.
        width: Columns of patches.

    Examples:
        >>> _windows(2, 8, 4, 6)
        (2, 2, 3)
        >>> _windows(1, 4, 3, 6) is None, _windows(1, 3, 6, 6) is None
        (True, True)
    """
    side = math.isqrt(cells // batch)
    if side == 0 or batch * side * side != cells or height % side or width % side:
        return None
    return side, height // side, width // side


def _window_order(batch: int, side: int, rows: int, columns: int) -> NDArray[np.int64]:
    """Return, per window and patch in it, the row-major index of that patch in the batch of patch grids.

    Examples:
        >>> _window_order(1, 2, 1, 2).tolist()
        [[0, 1], [2, 3], [4, 5], [6, 7]]
        >>> _window_order(1, 2, 2, 1).tolist()
        [[0, 2], [1, 3], [4, 6], [5, 7]]
    """
    patches = np.arange(batch * side * rows * side * columns).reshape(batch, side, rows, side, columns)
    return patches.transpose(0, 1, 3, 2, 4).reshape(batch * side * side, rows * columns)


class _PatchEmbedding(NamedTuple):
    """An embedded image: the tensors around its matrix multiply and the windows the patches are cut into."""

    image: str
    rows: str
    quantizers: list[Any]
    channels: int
    patch: int
    batch: int
    side: int
    window_rows: int
    window_columns: int


def _window_patches(editor: _GraphEditor) -> int:
    """Cut the image patches straight into window order and add bias, position and class token as constants.

    The exported graph embeds the patches in row-major order, goes through channels-first and back, adds the position
    embedding, and only then cuts windows. Only the order the patches are cut in has to change, and the bias, position
    embedding and class token then add up to one constant.
    """
    norms, products = editor.matching(_FIRST_NORM), editor.matching(_PATCH_PRODUCT)
    if len(norms) != 1 or len(products) != 1:
        return 0
    product, windowed, scale = products[0], norms[0].input[0], editor.constant(norms[0].input[1])
    found = _patch_embedding(editor, product, windowed)
    added = editor.rearrangement(product.output[0], windowed) if found is not None else None
    if found is None or added is None or scale is None:
        return 0
    windows, length, hidden = editor.shapes[windowed]
    order = _window_order(found.batch, found.side, found.window_rows, found.window_columns)
    expected = order[..., None] * hidden + np.arange(hidden)
    if not _equal(added[0][:, 1:], expected) or not (added[0][:, :1] == -1).all():
        return 0
    grid = (found.side, found.window_rows, found.patch, found.side, found.window_columns, found.patch)
    cut = editor.transpose(editor.reshape(found.image, found.batch, found.channels, *grid), 0, 2, 5, 3, 6, 1, 4, 7)
    patches = editor.reshape(cut, *editor.shapes[found.rows])
    for quantizer in found.quantizers:
        patches = editor.add_like(quantizer, [patches, *quantizer.input[1:]])
    embedded = editor.add_like(product, [patches, product.input[1]])
    offset = added[1].astype(scale.dtype)
    class_token, positions = offset[:, :1], offset[:, 1:].reshape(found.batch, -1, hidden)
    if np.array_equal(positions, np.broadcast_to(positions[:1], positions.shape)):
        positions = positions[:1]  # one copy in the engine, whatever the batch
    embedded = editor.reshape(editor.add("Add", [embedded, positions]), windows, length - 1, hidden)
    editor.take_over(windowed, editor.add("Concat", [class_token, embedded], axis=1))
    return 1


def _patch_embedding(editor: _GraphEditor, product: Any, windowed: str) -> _PatchEmbedding | None:
    """Return how *product* embeds an image cut into row-major patches and *windowed* holds the result.

    Args:
        editor: The graph.
        product: The ``MatMul`` over flattened patches, on quantized or on FP16 rows.
        windowed: The tokens the first backbone block reads, one class token and the patches of one window per row.

    Returns:
        The embedding, or ``None`` when the patches are cut in another order or the sizes do not fit.
    """
    dequantize = editor.producer(product.input[0], "DequantizeLinear")
    quantize = editor.producer(dequantize.input[0], "QuantizeLinear") if dequantize is not None else None
    quantizers = [quantize, dequantize] if quantize is not None else []
    steps = [editor.constant(quantizer.input[1]) for quantizer in quantizers]
    if any(step is None or step.size != 1 for step in steps):
        return None  # a step per row or column belongs to the order the patches have now
    rows = quantize.input[0] if quantize is not None else product.input[0]
    image = editor.before_layout(rows)
    image_shape, rows_shape, window_shape = (editor.shapes.get(tensor, ()) for tensor in (image, rows, windowed))
    if len(image_shape) != 4 or len(rows_shape) != 3 or len(window_shape) != 3:
        return None
    batch, channels, height, width = image_shape
    patch = math.isqrt(rows_shape[2] // channels)
    if not patch or height % patch or width % patch:
        return None
    grid_rows, grid_columns = height // patch, width // patch
    cut = _windows(batch, window_shape[0], grid_rows, grid_columns)
    if (
        cut is None
        or window_shape[1] != 1 + cut[1] * cut[2]
        or rows_shape[1:]
        != (
            grid_rows * grid_columns,
            channels * patch * patch,
        )
    ):
        return None
    pixels = np.arange(math.prod(image_shape)).reshape(batch, channels, grid_rows, patch, grid_columns, patch)
    if not _equal(editor.moves(image, rows), pixels.transpose(0, 2, 4, 1, 3, 5).reshape(batch, *rows_shape[1:])):
        return None
    return _PatchEmbedding(image, rows, quantizers, channels, patch, batch, *cut)


class _HeadLayout(NamedTuple):
    """Sizes of a multi-head attention: images, queries, heads and channels per query."""

    batch: int
    queries: int
    heads: int
    width: int

    def split(self) -> NDArray[np.int64]:
        """Return the flat ``(batch, query, channel)`` index of each ``(batch, head, query, channel of head)``."""
        tokens = np.arange(self.batch * self.queries * self.width)
        by_query = tokens.reshape(self.batch, self.queries, self.heads, self.width // self.heads)
        return by_query.transpose(0, 2, 1, 3)


class _SelfAttention(NamedTuple):
    """One decoder self-attention: ``softmax(query * key) @ value`` of content plus position, and its projection.

    ``content`` is a constant in the first decoder layer, which also makes ``values``, the projected values split into
    heads, one.
    """

    layout: _HeadLayout
    position: str
    content: str | NDArray[Any]
    projections: list[_Linear]
    scales: list[NDArray[Any]]
    values: str
    output_weight: NDArray[Any]
    output_bias: NDArray[Any]
    output: str


def _share_position_projections(editor: _GraphEditor) -> int:
    """Rewrite the decoder self-attentions batch first, with one projection per layer and one for all positions.

    Query and key are projections of ``content + position`` and every layer adds the same position embedding, so
    ``(content + position) @ W`` is ``content @ W + position @ W``: the second part of every layer is one matrix
    multiply, and query, key and value of a layer read the content alone, so they are another.
    """
    layers: dict[str, list[_SelfAttention]] = {}
    for softmax in editor.matching(_SELF_ATTENTION):
        attention = _self_attention(editor, softmax)
        if attention is not None:
            layers.setdefault(attention.position, []).append(attention)
    for position, attentions in layers.items():
        tables = [_weight_table(editor, attention.projections[:2]) for attention in attentions]
        shared = editor.add("MatMul", [position, np.concatenate(tables, axis=1)])
        for attention, share in zip(attentions, editor.split(shared, [table.shape[1] for table in tables])):
            _write_self_attention(editor, attention, share)
    return sum(len(attentions) for attentions in layers.values())


def _weight_table(editor: _GraphEditor, linears: Sequence[_Linear]) -> NDArray[Any]:
    """Return the constant weights of *linears* side by side."""
    return np.concatenate([np.asarray(editor.constant(linear.weight)) for linear in linears], axis=1)


def _self_attention(editor: _GraphEditor, softmax: Any) -> _SelfAttention | None:
    """Return the self-attention around *softmax*, or ``None`` when it differs from the form the rewrite replaces."""
    scores = editor.producer(softmax.input[0], "MatMul")
    context = editor.sole_reader(softmax.output[0], "MatMul")
    if scores is None or context is None or context.input[0] != softmax.output[0]:
        return None
    score_shape, context_shape = (editor.shapes.get(node.output[0], ()) for node in (scores, context))
    if len(score_shape) != 4 or len(context_shape) != 4 or _attribute(softmax, "axis", -1) != -1:
        return None
    batch, heads, queries, head_width = context_shape
    layout = _HeadLayout(batch, queries, heads, heads * head_width)
    query_key = _query_and_key(editor, scores, layout)
    if query_key is None:
        return None
    projections, scales, mixed = query_key
    found = _content_and_position(editor, mixed, context.input[1], layout)
    output = _merged_output(editor, context.output[0], layout)
    if found is None or output is None:
        return None
    content, position, value = found
    projections += [value] if value is not None else []
    return _SelfAttention(layout, position, content, projections, scales, context.input[1], *output)


def _query_and_key(
    editor: _GraphEditor, scores: Any, layout: _HeadLayout
) -> tuple[list[_Linear], list[NDArray[Any]], Any] | None:
    """Return the projections and scales of query and key behind *scores*, and the ``Add`` that both project."""
    projections, scales, sources = [], [], set()
    for tensor, order in zip(scores.input, ((0, 1, 2, 3), (0, 1, 3, 2))):
        scale = editor.producer(tensor, "Mul")
        operands = editor.constant_operand(scale) if scale is not None else None
        if operands is None or operands[0].size != 1:
            return None
        projection = _split_projection(editor, operands[1], layout, order)
        if projection is None:
            return None
        scales.append(operands[0])
        projections.append(projection[0])
        sources.add(projection[1])
    mixed = editor.producer(sources.pop(), "Add")
    return None if sources or mixed is None else (projections, scales, mixed)


def _content_and_position(
    editor: _GraphEditor, mixed: Any, values: str, layout: _HeadLayout
) -> tuple[str | NDArray[Any], str, _Linear | None] | None:
    """Tell the two inputs of *mixed* apart: the content is the one that *values* is projected from.

    Returns:
        The content, the position embedding and the value projection. A constant content (the first decoder layer) has
        constant *values* and no projection.
    """
    if len(set(mixed.input)) != 2:
        return None
    content: str | NDArray[Any]
    projection = None
    operands = editor.constant_operand(mixed)
    if operands is not None:
        content, position = operands
        if editor.constant(values) is None or content.shape[1:] != (layout.queries, layout.width):
            return None
    else:
        value = _split_projection(editor, values, layout, (0, 1, 2, 3))
        if value is None or value[1] not in mixed.input:
            return None
        projection, content = value
        position = next(tensor for tensor in mixed.input if tensor != content)
    if editor.shapes.get(position) != (layout.batch, layout.queries, layout.width):
        return None
    return content, position, projection


def _split_projection(
    editor: _GraphEditor, tensor: str, layout: _HeadLayout, order: tuple[int, int, int, int]
) -> tuple[_Linear, str] | None:
    """Return the projection whose result, split into heads, is *tensor*, and the ``(batch, query, channel)`` it reads.

    Args:
        editor: The graph.
        tensor: A query, key or value split into heads.
        layout: The sizes of the attention.
        order: The axis order of *tensor* from ``(batch, head, query, channel)``.
    """
    linear = _linear(editor, editor.before_layout(tensor))
    weight = editor.constant(linear.weight) if linear is not None else None
    if linear is None or weight is None or weight.shape != (layout.width, layout.width):
        return None
    source = editor.before_layout(linear.data)
    if editor.shapes.get(source) != (layout.batch, layout.queries, layout.width):
        return None
    read, split = editor.moves(source, linear.data), editor.moves(linear.add.output[0], tensor)
    if read is None or split is None:
        return None
    # The projection works on whole rows, so the rows it reads, then the split of its result, give the whole move.
    rows = read.reshape(-1, layout.width)
    whole_rows = _equal(rows, rows[:, :1] + np.arange(layout.width))
    if not whole_rows or not _equal(rows.reshape(-1)[split], layout.split().transpose(order)):
        return None
    return linear, source


def _merged_output(
    editor: _GraphEditor, context: str, layout: _HeadLayout
) -> tuple[NDArray[Any], NDArray[Any], str] | None:
    """Return weight, bias and result of the output projection behind *context*, the heads' weighted values."""
    merged = editor.after_layout(context)
    gemm = editor.sole_reader(merged, "Gemm")
    if gemm is None or len(gemm.input) != 3 or gemm.input[0] != merged or not _attribute(gemm, "transB", 0):
        return None
    if _attribute(gemm, "transA", 0) or _attribute(gemm, "alpha", 1.0) != 1.0 or _attribute(gemm, "beta", 1.0) != 1.0:
        return None
    weight, bias = editor.constant(gemm.input[1]), editor.constant(gemm.input[2])
    output = editor.after_layout(gemm.output[0])
    if weight is None or bias is None or weight.shape != (layout.width,) * 2 or bias.shape != (layout.width,):
        return None
    read, written = editor.moves(context, merged), editor.moves(gemm.output[0], output)
    if read is None or written is None:
        return None
    by_query = np.arange(read.size).reshape(layout.batch, layout.heads, layout.queries, -1).transpose(0, 2, 1, 3)
    # The projection works on whole rows, so each row it reads must be one query's, in any order.
    rows = read.reshape(-1, layout.width)
    if not _equal(rows[rows[:, 0].argsort()], by_query.reshape(-1, layout.width)):
        return None
    if not _equal(read.reshape(-1)[written], by_query.reshape(layout.batch, layout.queries, layout.width)):
        return None
    return weight.T, bias, output


def _write_self_attention(editor: _GraphEditor, attention: _SelfAttention, position_share: str) -> None:
    """Add the nodes of one rewritten self-attention and let them take over the output of the old one.

    Args:
        editor: The graph.
        attention: The self-attention to rewrite.
        position_share: The position embedding's part of this layer's query and key, without bias.
    """
    batch, queries, heads, width = attention.layout
    weights = _weight_table(editor, attention.projections)
    bias = np.concatenate([linear.bias for linear in attention.projections])

    def by_head(tensor: str, *order: int) -> str:
        """Split *tensor* into heads, in the axis *order* from ``(batch, query, head, channel)``."""
        return editor.transpose(editor.reshape(tensor, batch, queries, heads, width // heads), *order)

    if isinstance(attention.content, str):
        projected = editor.add("Add", [editor.add("MatMul", [attention.content, weights]), bias])
        content_share, value = editor.split(projected, [2 * width, width])
        query_key = editor.add("Add", [content_share, position_share])
        values = by_head(value, 0, 2, 1, 3)
    else:
        content = attention.content.astype(np.float64)
        query_key = editor.add("Add", [position_share, (content @ weights + bias).astype(weights.dtype)])
        values = attention.values
    query, key = editor.split(query_key, [width, width])
    query = editor.add("Mul", [by_head(query, 0, 2, 1, 3), attention.scales[0]])
    key = editor.add("Mul", [by_head(key, 0, 2, 3, 1), attention.scales[1]])
    shares = editor.add("Softmax", [editor.add("MatMul", [query, key])], axis=-1)
    merged = editor.transpose(editor.add("MatMul", [shares, values]), 0, 2, 1, 3)
    merged = editor.reshape(merged, batch, queries, width)
    product = editor.add("MatMul", [merged, attention.output_weight])
    editor.take_over(attention.output, editor.add("Add", [product, attention.output_bias]))


class _FeatureMaps(NamedTuple):
    """Backbone feature maps joined along the channels: the norms they come from and how they are cut into windows."""

    norms: tuple[Any, ...]
    batch: int
    hidden: int
    height: int
    width: int
    side: int


def _merge_projectors(editor: _GraphEditor) -> int:
    """Run each projector on channels-last tokens, with the backbone's final norms merged into one.

    The projector is channels-first convolutions with channels-last norms between them, so the exported graph transposes
    twice around every norm. Its 1x1 convolutions are matrix multiplies on tokens, which need no transpose and, like the
    norms, no window reversal: the feature maps are put back in raster order once, behind the first projection, instead
    of one by one before it.
    """
    joined = {node.output[0]: maps for node in editor.nodes if (maps := _feature_maps(editor, node)) is not None}
    if not joined:
        return 0
    applied, normalized = 0, {}
    for flatten in [node for node in editor.nodes if _attribute(node, "perm") == [0, 2, 1]]:
        nodes = editor.between(joined, flatten.output[0], _PROJECTOR_OPS)
        starts = {name for node in nodes or () for name in node.input} & joined.keys()
        if not nodes or len(starts) != 1:
            continue
        start = starts.pop()
        maps = joined[start]
        key = tuple(norm.name for norm in maps.norms)
        if key not in normalized:
            normalized[key] = _merged_norm(editor, maps)
        projector = _TokenProjector(editor, maps, start, normalized[key])
        memory = next((tokens for node in nodes if (tokens := projector.convert(node)) is not None), None)
        if memory is None:
            continue
        projector.restore_maps(nodes)
        editor.take_over(flatten.output[0], memory)
        applied += 1
    return applied


def _feature_maps(editor: _GraphEditor, concat: Any) -> _FeatureMaps | None:
    """Return the feature maps *concat* joins when each is a backbone norm's windows put back in raster order.

    The norms must have the same scale, bias and epsilon (RF-DETR applies one module to every feature map).
    """
    if concat.op_type != "Concat" or _attribute(concat, "axis") != 1:
        return None
    sources = [editor.producer(editor.before_layout(tensor), "LayerNormalization") for tensor in concat.input]
    norms = [norm for norm in sources if norm is not None]
    shapes = {editor.shapes.get(tensor, ()) for tensor in concat.input}
    if len(norms) != len(concat.input) or len(shapes) != 1 or len(shape := shapes.pop()) != 4:
        return None
    windowed = {editor.shapes.get(norm.output[0], ()) for norm in norms}
    if len(windowed) != 1 or len(window_shape := windowed.pop()) != 3 or not _same_norm(editor, norms):
        return None
    batch, hidden, height, width = shape
    cut = _windows(batch, window_shape[0], height, width)
    if cut is None or window_shape[2] != hidden or window_shape[1] < cut[1] * cut[2]:
        return None
    raster = _raster_order(window_shape, cut, (batch, height, width))
    if not all(_equal(editor.moves(norm.output[0], tensor), raster) for norm, tensor in zip(norms, concat.input)):
        return None
    return _FeatureMaps(tuple(norms), batch, hidden, height, width, cut[0])


def _raster_order(
    window_shape: tuple[int, ...], cut: tuple[int, int, int], map_shape: tuple[int, int, int]
) -> NDArray[np.int64]:
    """Return where each element of a ``(batch, channel, row, column)`` map comes from in the windows it was cut into.

    Args:
        window_shape: ``(window, token, channel)`` sizes; the tokens before the patches (class and register tokens)
            are left out of the map.
        cut: Windows per side, and the rows and columns of a window, as :func:`_windows` returns them.
        map_shape: ``(batch, rows, columns)`` of the map.

    Examples:
        >>> _raster_order((4, 2, 1), (2, 1, 1), (1, 2, 2)).tolist()
        [[[[1, 3], [5, 7]]]]
    """
    order = _window_order(map_shape[0], *cut)
    prefix, channels = window_shape[1] - order.shape[1], window_shape[2]
    patches = np.arange(math.prod(window_shape)).reshape(window_shape)[:, prefix:].reshape(-1, channels)
    return patches[np.argsort(order.reshape(-1))].reshape(*map_shape, channels).transpose(0, 3, 1, 2)


def _same_norm(editor: _GraphEditor, norms: Sequence[Any]) -> bool:
    """Return whether all *norms* are over the last axis, with one scale, bias and epsilon."""
    scale_and_bias = [[editor.constant(tensor) for tensor in norm.input[1:]] for norm in norms]
    return all(
        _attribute(norm, "axis", -1) == -1
        and _attribute(norm, "epsilon") == _attribute(norms[0], "epsilon")
        and len(constants) == 2
        and all(value is not None and _equal(first, value) for first, value in zip(scale_and_bias[0], constants))
        for norm, constants in zip(norms, scale_and_bias)
    )


def _merged_norm(editor: _GraphEditor, maps: _FeatureMaps) -> str:
    """Add one norm over all feature maps and return its ``(batch, patch, channel of all maps)`` in window order."""
    count, cells = len(maps.norms), maps.height * maps.width
    prefix = editor.shapes[maps.norms[0].output[0]][1] - cells // maps.side**2
    joined = editor.add("Concat", [norm.input[0] for norm in maps.norms], axis=2)
    bounds = [np.array([bound], np.int64) for bound in (prefix, _TO_THE_END, 1)]
    patches = editor.reshape(editor.add("Slice", [joined, *bounds]), maps.batch * cells, count, maps.hidden)
    normalized = editor.add_like(maps.norms[0], [patches, *maps.norms[0].input[1:]], axis=-1)
    return editor.reshape(normalized, maps.batch, cells, count * maps.hidden)


class _Tokens(NamedTuple):
    """A feature map as ``(batch, patch, channel)`` tokens, and the layout the exported graph holds it in."""

    tensor: str
    windowed: bool
    channels: str


class _TokenProjector:
    """Converts the nodes of one projector, in order, to nodes on channels-last tokens.

    :meth:`convert` adds new nodes and leaves the old ones, so a projector that turns out to hold something unexpected
    is given up by not using the result.
    """

    def __init__(self, editor: _GraphEditor, maps: _FeatureMaps, start: str, tokens: str) -> None:
        self.editor, self.maps, self.start = editor, maps, start
        self.cells = maps.height * maps.width
        self.tokens = {start: _Tokens(tokens, maps.side > 1, "first")}

    def convert(self, node: Any) -> str | None:
        """Convert *node*; return the memory tokens once *node* is the transpose that ends the projector."""
        data = [self.tokens[name] for name in node.input if name in self.tokens]
        converters: dict[str, Callable[[Any, list[_Tokens]], _Tokens | None]] = {
            "Transpose": self._transpose,
            "Reshape": self._flatten,
            "LayerNormalization": self._norm,
            "Conv": self._convolution,
            "Concat": self._concat,
        }
        if not data:
            return None
        if node.op_type == "Split":
            self._split(node, data[0])
            return None
        converted = converters.get(node.op_type, self._elementwise)(node, data)
        if converted is None:
            return None
        self.tokens[node.output[0]] = converted
        return self._in_raster_order(converted) if converted.channels == "memory" else None

    def restore_maps(self, nodes: Sequence[Any]) -> None:
        """Give each channels-first map that something outside *nodes* reads (the mask head) a transpose of its own."""
        for name, tokens in list(self.tokens.items()):
            if name != self.start and tokens.channels == "first" and self.editor.read_beside(name, nodes):
                self.editor.take_over(name, self._image(tokens))

    def _in_raster_order(self, tokens: _Tokens) -> str:
        """Return *tokens* with the patches in raster order instead of window by window."""
        if not tokens.windowed:
            return tokens.tensor
        maps, editor = self.maps, self.editor
        rows, columns = maps.height // maps.side, maps.width // maps.side
        windows = editor.reshape(tokens.tensor, maps.batch * maps.side, maps.side, rows, columns, -1)
        return editor.reshape(editor.transpose(windows, 0, 2, 1, 3, 4), maps.batch, self.cells, -1)

    def _image(self, tokens: _Tokens) -> str:
        """Return *tokens* as a channels-first feature map."""
        maps = self.maps
        grid = self.editor.reshape(self._in_raster_order(tokens), maps.batch, maps.height, maps.width, -1)
        return self.editor.transpose(grid, 0, 3, 1, 2)

    def _transpose(self, node: Any, data: list[_Tokens]) -> _Tokens | None:
        """Follow a transpose, which leaves tokens as they are."""
        step = (data[0].channels, tuple(_attribute(node, "perm", ())))
        after = {("first", (0, 2, 3, 1)): "last", ("last", (0, 3, 1, 2)): "first", ("flat", (0, 2, 1)): "memory"}
        return data[0]._replace(channels=after[step]) if step in after else None

    def _flatten(self, node: Any, data: list[_Tokens]) -> _Tokens | None:
        """Follow a reshape of a channels-first map to ``(batch, channel, patch)``."""
        shape = self.editor.shapes.get(node.output[0], ())
        flat = len(shape) == 3 and shape[0] == self.maps.batch and shape[2] == self.cells
        return data[0]._replace(channels="flat") if flat and data[0].channels == "first" else None

    def _norm(self, node: Any, data: list[_Tokens]) -> _Tokens | None:
        """Norm the tokens over their channels."""
        if data[0].channels != "last" or _attribute(node, "axis", -1) != -1:
            return None
        return data[0]._replace(tensor=self.editor.add_like(node, [data[0].tensor, *node.input[1:]], axis=-1))

    def _convolution(self, node: Any, data: list[_Tokens]) -> _Tokens | None:
        """Turn a 1x1 convolution into a matrix multiply; run any other one that keeps the map's size as it is."""
        editor, maps, weight = self.editor, self.maps, self.editor.constant(node.input[1])
        shape = editor.shapes.get(node.output[0], ())
        if weight is None or shape[2:] != (maps.height, maps.width) or data[0].channels != "first":
            return None
        pointwise = weight.shape[2:] == (1, 1) and all(step == 1 for step in _attribute(node, "strides", ()))
        if not pointwise or _attribute(node, "group", 1) != 1:
            image = editor.add_like(node, [self._image(data[0]), *node.input[1:]])
            tokens = editor.reshape(editor.transpose(image, 0, 2, 3, 1), maps.batch, self.cells, shape[1])
            return _Tokens(tokens, False, "first")
        if len(node.input) != 2:
            return None  # the projector's convolutions have no bias
        return data[0]._replace(tensor=editor.add("MatMul", [data[0].tensor, weight[:, :, 0, 0].T]))

    def _elementwise(self, node: Any, data: list[_Tokens]) -> _Tokens | None:
        """Apply a sigmoid, or multiply two maps of one size held in the same layout."""
        layouts = {(tokens.channels, tokens.windowed) for tokens in data}
        sizes = {self.editor.shapes.get(name) for name in node.input}
        if len(data) != len(node.input) or len(layouts) != 1 or len(sizes) != 1:
            return None
        return data[0]._replace(tensor=self.editor.add_like(node, [tokens.tensor for tokens in data]))

    def _concat(self, node: Any, data: list[_Tokens]) -> _Tokens | None:
        """Join maps along their channels."""
        if _attribute(node, "axis") != 1 or len(data) != len(node.input) or {t.channels for t in data} != {"first"}:
            return None
        return _Tokens(self.editor.add_like(node, [self._in_raster_order(t) for t in data], axis=2), False, "first")

    def _split(self, node: Any, data: _Tokens) -> None:
        """Split a map along its channels."""
        shapes = [self.editor.shapes.get(name) for name in node.output]
        sizes = [shape[1] for shape in shapes if shape is not None]
        if data.channels == "first" and _attribute(node, "axis", 0) == 1 and len(sizes) == len(node.output):
            parts = self.editor.split(self._in_raster_order(data), sizes, axis=2)
            self.tokens |= {name: _Tokens(part, False, "first") for name, part in zip(node.output, parts)}


#: The rewrites in the order they run, by the name :func:`fuse_kernels` counts them under.
_REWRITES: dict[str, Callable[[_GraphEditor], int]] = {
    "window_patches": _window_patches,
    "layer_scales": _fold_layer_scales,
    "projectors": _merge_projectors,
    "point_sums": _write_point_sums,
    "self_attentions": _share_position_projections,
    "shared_projections": _merge_shared_projections,
}
