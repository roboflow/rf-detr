# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Graph helpers shared by the TensorRT engine builder, FP16 cast and INT8 quantizer.

The FP16 cast (:mod:`rfdetr.export._tensorrt._fp16`) and the INT8 modules (``quantize``, ``_int8_plan``, ``fuse``)
import from here, and this module imports none of them, so they never need each other's privates for these helpers.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from typing import Any

from rfdetr.export.prepare import BATCH_AXIS

#: An explicitly quantized graph carries its precision in these nodes and their scale/zero-point
#: tensors, so a blanket fp16 cast contradicts it rather than converting it.
_QUANTIZATION_OP_TYPES = frozenset({"QuantizeLinear", "DequantizeLinear", "DynamicQuantizeLinear"})


def _onnx_dynamic_batch_inputs(graph: Any) -> list[str]:
    """Collect the ONNX graph inputs whose batch axis is symbolic, in graph order.

    The file-level twin of :func:`_dynamic_batch_inputs`, which asks the same
    question of an already parsed TensorRT network. Reading it from the graph is what lets a request and a graph
    that disagree be refused before an fp16 cast rewrites every weight into a second copy of the model. An axis is
    symbolic when it carries a ``dim_param`` — how ``torch.onnx.export`` marks a dynamic dimension — or nothing at
    all, rather than a ``dim_value``.

    Args:
        graph: An ``onnx.GraphProto``.

    Returns:
        Each such input's name. A rank-0 input has no batch axis and is skipped rather than indexed into, as are
        inputs that are not tensors.

    Examples:
        Needs an ``onnx.GraphProto``, so this is documentation rather than a doctest:

        ```python
        _onnx_dynamic_batch_inputs(onnx.load("output/rfdetr-medium.onnx").graph)
        # -> ['input']
        ```
    """
    dynamic_inputs = []
    for value_info in graph.input:
        dims = value_info.type.tensor_type.shape.dim
        if len(dims) > BATCH_AXIS and dims[BATCH_AXIS].WhichOneof("value") != "dim_value":
            dynamic_inputs.append(value_info.name)
    return dynamic_inputs


def _dynamic_batch_inputs(network: Any) -> dict[str, tuple[int, ...]]:
    """Collect the network inputs whose batch axis is dynamic (``-1``), in input order.

    Args:
        network: A parsed TensorRT network, or anything exposing ``num_inputs`` and ``get_input(index)`` with a
            ``name`` and a ``shape``.

    Returns:
        Each such input's name mapped to its full shape. A rank-0 input has no batch axis and is never included.

    Examples:
        >>> from types import SimpleNamespace
        >>> inputs = [
        ...     SimpleNamespace(name="input", shape=(-1, 3, 384, 384)),
        ...     SimpleNamespace(name="orig_size", shape=(1, 2)),
        ...     SimpleNamespace(name="threshold", shape=()),
        ... ]
        >>> _dynamic_batch_inputs(SimpleNamespace(num_inputs=len(inputs), get_input=inputs.__getitem__))
        {'input': (-1, 3, 384, 384)}
    """
    dynamic_inputs = {}
    for index in range(network.num_inputs):
        tensor = network.get_input(index)
        shape = tuple(int(dim) for dim in tensor.shape)
        if len(shape) > BATCH_AXIS and shape[BATCH_AXIS] == -1:
            dynamic_inputs[tensor.name] = shape
    return dynamic_inputs


def _reject_dynamic_graph_under_static_request(onnx_path: str, dynamic_inputs: Iterable[str]) -> None:
    """Refuse a graph whose batch axis is dynamic when the engine was not asked to carry one.

    Without an optimization profile, polygraphy fixes every dynamic dimension to 1 and only warns, so the build
    would hand back an engine that accepts batch 1 only. Both places that can notice the mismatch — the ONNX file
    before an fp16 cast, and the parsed network before the builder runs — raise through here, so the caller reads
    the same sentence whichever one got there first.

    Args:
        onnx_path: The caller's ``.onnx`` file, named in the error even when the mismatch was found on a cast copy.
        dynamic_inputs: Names of the inputs carrying a dynamic batch axis; empty when the graph carries none.

    Raises:
        ValueError: If *dynamic_inputs* names any input.

    Examples:
        >>> _reject_dynamic_graph_under_static_request("model.onnx", [])
        >>> try:
        ...     _reject_dynamic_graph_under_static_request("model.onnx", ["input"])
        ... except ValueError as error:
        ...     print(str(error).split(", but")[0])
        'model.onnx' has a dynamic batch axis on ['input']
    """
    named = list(dynamic_inputs)
    if not named:
        return
    raise ValueError(
        f"'{onnx_path}' has a dynamic batch axis on {named}, but dynamic_batch is off, so "
        "polygraphy would fix that axis to 1 and build an engine that accepts batch 1 only. Build it with "
        "TensorRTConfig(dynamic_batch=True, max_batch_size=<largest batch>), or export the ONNX graph without "
        "dynamic_batch for a fixed-batch engine."
    )


def _subgraphs(node: Any) -> Iterator[Any]:
    """Yield the graphs nested directly in a node's attributes (``If`` branches, ``Loop``/``Scan`` bodies).

    Args:
        node: ``NodeProto`` to inspect.

    Yields:
        Each ``GraphProto`` held by one of *node*'s attributes.

    Examples:
        Needs an ``onnx.NodeProto``; see ``TestCastOnnxToFp16`` for real invocations.

        >>> list(_subgraphs(node))  # doctest: +SKIP
        []
    """
    for attribute in node.attribute:
        if attribute.HasField("g"):
            yield attribute.g
        yield from attribute.graphs


def _iter_graphs(graph: Any) -> Iterator[Any]:
    """Yield *graph* and every graph nested below it, depth first.

    Args:
        graph: ``GraphProto`` to walk.

    Yields:
        *graph* itself, then each subgraph reachable through its nodes' attributes.

    Examples:
        Needs an ``onnx.GraphProto``; see ``TestCastOnnxToFp16`` for real invocations.

        >>> len(list(_iter_graphs(model.graph)))  # doctest: +SKIP
        1
    """
    yield graph
    for node in graph.node:
        for subgraph in _subgraphs(node):
            yield from _iter_graphs(subgraph)


def _tensor_names(graph: Any) -> set[str]:
    """Collect every tensor name bound anywhere in *graph*, subgraphs included.

    Args:
        graph: Graph to scan.

    Returns:
        Names claimed by inputs, outputs, initializers, ``value_info`` entries and node edges.

    Examples:
        Needs an ``onnx.GraphProto``; see ``TestCastOnnxToFp16`` for real invocations.

        >>> sorted(_tensor_names(model.graph))  # doctest: +SKIP
        ['input', 'output']
    """
    names: set[str] = set()
    for nested in _iter_graphs(graph):
        names.update(value.name for value in nested.input)
        names.update(value.name for value in nested.output)
        names.update(value.name for value in nested.value_info)
        names.update(initializer.name for initializer in nested.initializer)
        for node in nested.node:
            names.update(node.input)
            names.update(node.output)
    return names


def _unique_name(base: str, taken: set[str]) -> str:
    """Derive a tensor name from *base* that no existing tensor claims, reserving it in *taken*.

    Args:
        base: Preferred name.
        taken: Names already bound in the graph; the returned name is added to it.

    Returns:
        *base* when it is free, otherwise *base* with the smallest numeric suffix that is.

    Examples:
        >>> _unique_name("dets_fp16", {"dets"})
        'dets_fp16'
        >>> _unique_name("dets_fp16", {"dets_fp16"})
        'dets_fp16_1'
    """
    candidate, suffix = base, 1
    while candidate in taken:
        candidate = f"{base}_{suffix}"
        suffix += 1
    taken.add(candidate)
    return candidate


def _constant_weights(graph: Any) -> dict[str, Any]:
    """Map every tensor of *graph* that holds a constant to its ``TensorProto``.

    Besides initializers this follows ``Identity`` nodes, which the exporter emits when two layers start from identical
    weights (an untrained model's zero-initialized deformable-attention projections, say) and it stores the tensor
    once, and ``Constant`` nodes.

    Examples:
        >>> import numpy as np
        >>> from onnx import helper, numpy_helper
        >>> graph = helper.make_graph(
        ...     [helper.make_node("Identity", ["w"], ["w_alias"])], "g", [], [],
        ...     [numpy_helper.from_array(np.zeros(2, np.float32), "w")])
        >>> sorted(_constant_weights(graph))
        ['w', 'w_alias']
    """
    constants = {init.name: init for init in graph.initializer}
    for node in graph.node:
        if node.op_type == "Identity" and node.input[0] in constants:
            constants[node.output[0]] = constants[node.input[0]]
        elif node.op_type == "Constant" and node.attribute and node.attribute[0].name == "value":
            constants[node.output[0]] = node.attribute[0].t
    return constants


def _consumers(graph: Any) -> dict[str, list[Any]]:
    """Map every tensor that a node of *graph* reads to those nodes, in graph order.

    Only the top-level nodes are read: a tensor read inside an ``If``/``Loop`` subgraph is not listed for that read. A
    node that reads one tensor through two of its inputs is listed twice.

    Examples:
        >>> import numpy as np
        >>> from onnx import helper
        >>> graph = helper.make_graph(
        ...     [helper.make_node("Relu", ["x"], ["y"], "relu"), helper.make_node("Add", ["x", "y"], ["z"], "add")],
        ...     "g", [], [])
        >>> {name: [node.name for node in nodes] for name, nodes in _consumers(graph).items()}
        {'x': ['relu', 'add'], 'y': ['add']}
    """
    consumers: dict[str, list[Any]] = {}
    for node in graph.node:
        for name in node.input:
            consumers.setdefault(name, []).append(node)
    return consumers


def _drop_unread_initializers(graph: Any, names: Iterable[str]) -> None:
    """Remove the initializers called *names* that no node, subgraph, graph input or graph output refers to any more.

    Examples:
        >>> import numpy as np
        >>> from onnx import TensorProto, helper, numpy_helper
        >>> graph = helper.make_graph([helper.make_node("Relu", ["x"], ["y"])], "g", [], [],
        ...     [numpy_helper.from_array(np.zeros(1, np.float32), name) for name in ("old", "x")])
        >>> _drop_unread_initializers(graph, ["old", "x"])
        >>> [init.name for init in graph.initializer]
        ['x']
    """
    read = {name for nested in _iter_graphs(graph) for node in nested.node for name in node.input}
    read |= {value.name for value in (*graph.input, *graph.output)}
    unread = set(names) - read
    for initializer in [init for init in graph.initializer if init.name in unread]:
        graph.initializer.remove(initializer)
