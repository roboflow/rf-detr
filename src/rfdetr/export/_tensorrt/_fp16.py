# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
# Copied and modified from LW-DETR (https://github.com/Atten4Vis/LW-DETR)
# Copyright (c) 2024 Baidu. All Rights Reserved.
# ------------------------------------------------------------------------
"""Casting an ONNX graph to FP16 for the strongly typed TensorRT builds (TensorRT 11 and later, and INT8)."""

from __future__ import annotations

import contextlib
import os
import tempfile
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

from rfdetr.export._tensorrt._graph import (
    _QUANTIZATION_OP_TYPES,
    _iter_graphs,
    _onnx_dynamic_batch_inputs,
    _subgraphs,
    _tensor_names,
    _unique_name,
)
from rfdetr.export.prepare import BATCH_AXIS
from rfdetr.utilities.logger import get_logger
from rfdetr.utilities.package import is_installed

logger = get_logger()


# TensorRT 11 removed weak typing: ``BuilderFlag.FP16`` no longer exists and engine precision is
# taken from the ONNX graph's dtypes. Building FP16 there means casting the graph first, which needs
# ``onnx`` + ``onnxconverter-common`` (both in the ``rfdetr[tensorrt]`` extra). Only availability is
# resolved here; the modules themselves are imported inside the functions that use them, matching how
# ``export/_onnx/exporter.py`` handles the same optional dependency.
_IS_FP16_CASTER_AVAILABLE = all(is_installed(name) for name in ("onnx", "onnxconverter_common"))


class Fp16CastUnsupportedError(ValueError):
    """An ONNX graph cannot be cast to fp16 for a strongly typed TensorRT build.

    Subclasses ``ValueError`` so callers already guarding the conversion keep working, while the message stays in rfdetr
    terms instead of naming converter internals the caller has no way to reach.
    """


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


def _rename_tensor_uses(graph: Any, old: str, new: str) -> None:
    """Repoint every consumer of *old* at *new*, following captures into nested subgraphs.

    ``onnxconverter-common`` converts ``If``/``Loop``/``Scan`` bodies too, so a branch capturing an
    outer-scope tensor has to follow the rename or it keeps reading the restored FP32 boundary tensor.
    A subgraph binding its own tensor of that name shadows the outer one and is left alone.

    Args:
        graph: Graph whose node inputs are rewritten in place.
        old: Tensor name to stop consuming.
        new: Tensor name to consume instead.

    Examples:
        Needs an ``onnx.GraphProto``; see ``TestCastOnnxToFp16`` for real invocations.

        >>> _rename_tensor_uses(model.graph, "dets", "dets_fp16")  # doctest: +SKIP
    """
    for node in graph.node:
        for index, name in enumerate(node.input):
            if name == old:
                node.input[index] = new
        for subgraph in _subgraphs(node):
            shadowed = any(value.name == old for value in subgraph.input) or any(
                initializer.name == old for initializer in subgraph.initializer
            )
            if not shadowed:
                _rename_tensor_uses(subgraph, old, new)


def _rebind_definition(graph: Any, name: str, inner: str) -> bool:
    """Rename whatever defines *name* to *inner*, freeing the original name for a boundary cast.

    Args:
        graph: Graph searched for the definition, mutated in place.
        name: Tensor name currently defined by a node output or an initializer.
        inner: Name that definition is moved to.

    Returns:
        Whether a definition was found — a graph output defined by nothing is left untouched rather
        than pointed at a name no node produces.

    Examples:
        Needs an ``onnx.GraphProto``; see ``TestCastOnnxToFp16`` for real invocations.

        >>> _rebind_definition(model.graph, "dets", "dets_fp16")  # doctest: +SKIP
        True
    """
    for node in graph.node:
        for index, output in enumerate(node.output):
            if output == name:
                node.output[index] = inner
                return True
    for initializer in graph.initializer:
        if initializer.name == name:
            initializer.name = inner
            return True
    return False


def _retarget_float_casts(graph: Any, declared: dict[str, int] | None = None) -> int:
    """Point pre-existing ``Cast(to=FLOAT)`` nodes at FLOAT16 after a graph-wide fp16 conversion.

    ``onnxconverter-common`` relabels tensors but leaves the ``to`` attribute of ``Cast`` nodes that
    were already in the source graph untouched. RF-DETR exports 33-35 such nodes, so the tensor stays
    float32 while its ``value_info`` claims float16 and TensorRT's strongly-typed parser rejects the
    graph at the first convolution. The converter rewrites ``If``/``Loop``/``Scan`` bodies as well, so
    nested graphs are walked too, with the enclosing declarations still in scope.

    Args:
        graph: Graph of an already-converted fp16 model, mutated in place.
        declared: Tensor types declared by enclosing graphs, passed down when recursing into a subgraph.

    Returns:
        Number of ``Cast`` nodes retargeted, subgraphs included.

    Examples:
        Needs a converted fp16 ``ModelProto``; see ``TestCastOnnxToFp16`` for real invocations.

        >>> _retarget_float_casts(model.graph)  # doctest: +SKIP
        33
    """
    from onnx import TensorProto

    in_scope = dict(declared or {})
    in_scope.update(
        {value.name: value.type.tensor_type.elem_type for value in list(graph.value_info) + list(graph.output)}
    )
    retargeted = 0
    for node in graph.node:
        if node.op_type != "Cast":
            for subgraph in _subgraphs(node):
                retargeted += _retarget_float_casts(subgraph, in_scope)
            continue
        for attribute in node.attribute:
            if (
                attribute.name == "to"
                and attribute.i == TensorProto.FLOAT
                and in_scope.get(node.output[0]) == TensorProto.FLOAT16
            ):
                attribute.i = TensorProto.FLOAT16
                retargeted += 1
    return retargeted


def _restore_fp32_inputs(graph: Any, taken: set[str]) -> int:
    """Put an FP32 -> FP16 cast behind every fp16 graph input, restoring the FP32 input contract.

    Args:
        graph: Graph of an already-converted fp16 model, mutated in place.
        taken: Tensor names already bound in the graph; generated names are uniquified against it.

    Returns:
        Number of boundary ``Cast`` nodes inserted.

    Examples:
        Needs a converted fp16 ``ModelProto``; see ``TestCastOnnxToFp16`` for real invocations.

        >>> _restore_fp32_inputs(model.graph, set())  # doctest: +SKIP
        1
    """
    from onnx import TensorProto, helper

    inserted = 0
    for tensor in graph.input:
        if tensor.type.tensor_type.elem_type != TensorProto.FLOAT16:
            continue
        inner = _unique_name(f"{tensor.name}_fp16", taken)
        _rename_tensor_uses(graph, tensor.name, inner)
        graph.node.insert(
            0, helper.make_node("Cast", [tensor.name], [inner], to=TensorProto.FLOAT16, name=f"Cast_{inner}_in")
        )
        tensor.type.tensor_type.elem_type = TensorProto.FLOAT
        inserted += 1
    return inserted


def _restore_fp32_outputs(graph: Any, taken: set[str]) -> int:
    """Put an FP16 -> FP32 cast in front of every fp16 graph output, restoring the FP32 output contract.

    Whatever defines the output is renamed and its remaining consumers follow it, so a tensor that is
    both a graph output and an internal input keeps reading the fp16 value while the boundary stays
    FP32. An output that is also a graph input needs no cast at all: the input side already restored
    the tensor itself, leaving only its output declaration to correct.

    Args:
        graph: Graph of an already-converted fp16 model, mutated in place.
        taken: Tensor names already bound in the graph; generated names are uniquified against it.

    Returns:
        Number of boundary ``Cast`` nodes inserted.

    Examples:
        Needs a converted fp16 ``ModelProto``; see ``TestCastOnnxToFp16`` for real invocations.

        >>> _restore_fp32_outputs(model.graph, set())  # doctest: +SKIP
        2
    """
    from onnx import TensorProto, helper

    graph_inputs = {value.name for value in graph.input}
    inserted = 0
    for tensor in graph.output:
        if tensor.type.tensor_type.elem_type != TensorProto.FLOAT16:
            continue
        if tensor.name in graph_inputs:
            tensor.type.tensor_type.elem_type = TensorProto.FLOAT
            continue
        inner = _unique_name(f"{tensor.name}_fp16", taken)
        if not _rebind_definition(graph, tensor.name, inner):
            continue
        _rename_tensor_uses(graph, tensor.name, inner)
        graph.node.append(
            helper.make_node("Cast", [inner], [tensor.name], to=TensorProto.FLOAT, name=f"Cast_{inner}_out")
        )
        tensor.type.tensor_type.elem_type = TensorProto.FLOAT
        inserted += 1
    return inserted


def _restore_fp32_io(graph: Any) -> int:
    """Re-establish FP32 graph inputs/outputs around an fp16 body by inserting boundary casts.

    A weakly-typed TensorRT FP16 engine keeps its I/O tensors FP32, so callers feed and read float32.
    Preserving that contract keeps the strongly-typed path a drop-in replacement. This is done here
    rather than via ``convert_float_to_float16(keep_io_types=True)`` because that option wires the
    FP32 graph input straight into an FP16 convolution without inserting a ``Cast``, which TensorRT
    rejects.

    Only the top-level graph carries the engine's I/O contract — a subgraph's inputs come from its
    owning ``If``/``Loop`` node rather than from the caller — so the boundary casts are top-level by
    construction; nested graphs are still followed wherever a renamed tensor is captured inside one.

    Args:
        graph: Graph of an already-converted fp16 model, mutated in place.

    Returns:
        Number of boundary ``Cast`` nodes inserted.

    Examples:
        Needs a converted fp16 ``ModelProto``; see ``TestCastOnnxToFp16`` for real invocations.

        >>> _restore_fp32_io(model.graph)  # doctest: +SKIP
        3
    """
    taken = _tensor_names(graph)
    inserted = _restore_fp32_inputs(graph, taken) + _restore_fp32_outputs(graph, taken)

    # The boundary tensors are FP32 again, but the conversion left value_info entries still declaring
    # them FLOAT16. graph.input/graph.output already carry the authoritative type, so drop the
    # contradicting duplicates rather than trying to correct them.
    stale = {t.name for t in list(graph.input) + list(graph.output)}
    keep = [value for value in graph.value_info if value.name not in stale]
    del graph.value_info[:]
    graph.value_info.extend(keep)

    return inserted


def _reject_uncastable_graph(graph: Any, onnx_path: str) -> None:
    """Fail early on a graph that a blanket fp16 cast would invalidate rather than convert.

    An explicitly quantized graph states its precision in its ``QuantizeLinear``/``DequantizeLinear``
    pairs, and ``onnxconverter-common`` neither blocks nor special-cases those ops, so it casts their
    float inputs like any other. Below opset 19 ``QuantizeLinear`` does not even accept a float16 input,
    making the result structurally invalid; above it the cast is legal but silently restates the
    quantization. Either way a strongly typed TensorRT wants the quantized graph as-is, so refusing here
    names the real cause instead of leaving it to a parser error pointing at the wrong node.

    Args:
        graph: Graph about to be converted.
        onnx_path: Source path, quoted in the error message.

    Raises:
        Fp16CastUnsupportedError: If the graph, or any graph nested in it, carries quantization nodes.

    Examples:
        Needs an ``onnx.GraphProto``; see ``TestCastOnnxToFp16`` for real invocations.

        >>> _reject_uncastable_graph(model.graph, "model.onnx")  # doctest: +SKIP
    """
    quantized = sorted(
        {
            node.op_type
            for nested in _iter_graphs(graph)
            for node in nested.node
            if node.op_type in _QUANTIZATION_OP_TYPES
        }
    )
    if quantized:
        raise Fp16CastUnsupportedError(
            f"'{onnx_path}' is an explicitly quantized graph ({', '.join(quantized)}); casting it to fp16 "
            "wholesale would contradict that quantization and produce a model TensorRT cannot parse. "
            "Build this engine with fp16=False -- a strongly typed TensorRT takes the quantized "
            "precision from the graph itself."
        )


def _cast_onnx_to_fp16(onnx_path: str, *, dynamic_batch: bool | None = None) -> str:
    """Write an fp16 copy of an ONNX model next to it, keeping FP32 graph inputs and outputs.

    The file is a build intermediate, not a deliverable: ``build_engine`` deletes it afterwards.
    Its name is unique rather than derived from *onnx_path*, so a build never overwrites -- and then
    deletes -- a same-named file it did not create, and concurrent builds from one source model
    cannot claim each other's graph. It is written beside the source model rather than under
    ``/tmp`` because it is the same order of size as the model and ``/tmp`` is often a tmpfs.

    Args:
        onnx_path: Path to the float32 ``.onnx`` model.
        dynamic_batch: Whether the engine this cast feeds was asked to carry a dynamic batch dimension, or ``None``
            when the caller has no such request to check the graph against (a benchmark build, say). ``False``
            refuses a graph whose batch axis is dynamic here, where the model is loaded anyway, rather than leaving
            it to the parsed network — by then the cast has converted every weight and written a second copy of the
            model for a build that could not have succeeded.

    Returns:
        Path to the newly written fp16 model.

    Raises:
        ImportError: If ``onnx``/``onnxconverter-common`` are not installed.
        Fp16CastUnsupportedError: If the graph cannot be cast to fp16 — it is explicitly quantized, or
            the converter rejects it (most often because the model already is fp16).
        ValueError: If *dynamic_batch* is ``False`` and the graph's batch axis is dynamic.

    Examples:
        >>> _cast_onnx_to_fp16("output/rfdetr-medium.onnx")  # doctest: +SKIP
        'output/rfdetr-medium.fp16-h7k2p9qw.onnx'
    """
    if not _IS_FP16_CASTER_AVAILABLE:
        raise ImportError(
            "Building an FP16 engine on TensorRT >= 11 requires casting the ONNX graph to FP16 first, "
            "because TensorRT 11 removed the FP16 builder flag and takes precision from the graph. "
            "Install the caster with: pip install rfdetr[tensorrt] "
            "(or pin an older TensorRT with: pip install 'tensorrt<11')."
        )

    import onnx
    from onnxconverter_common import float16

    model = onnx.load(onnx_path)
    _reject_uncastable_graph(model.graph, onnx_path)
    if dynamic_batch is False:
        # `None` means the caller has no request to check against, which is not the same as asking for a static
        # engine -- only the latter contradicts a dynamic batch axis, so only it refuses here.
        _reject_dynamic_graph_under_static_request(onnx_path, _onnx_dynamic_batch_inputs(model.graph))
    try:
        model = float16.convert_float_to_float16(model, keep_io_types=False)
    except ValueError as error:
        # The converter rejects an already-fp16 model by naming an internal keyword argument no rfdetr
        # caller can reach; restate it in rfdetr terms and keep the original as the cause.
        raise Fp16CastUnsupportedError(
            f"'{onnx_path}' could not be cast to fp16 (most often because it already is fp16). Point the "
            "export at a float32 ONNX model, or request an FP32 engine with fp16=False."
        ) from error
    retargeted = _retarget_float_casts(model.graph)
    inserted = _restore_fp32_io(model.graph)
    logger.debug(f"fp16 cast: retargeted {retargeted} Cast node(s), inserted {inserted} boundary cast(s)")

    stem = os.path.basename(os.path.splitext(onnx_path)[0])
    handle, fp16_path = tempfile.mkstemp(prefix=f"{stem}.fp16-", suffix=".onnx", dir=os.path.dirname(onnx_path) or ".")
    os.close(handle)
    try:
        onnx.save(model, fp16_path)
    except Exception:
        # The caller only learns the path on a successful return, so nothing else can clean this up.
        os.remove(fp16_path)
        raise
    return fp16_path


@contextlib.contextmanager
def fp16_source_graph(onnx_path: str, *, dynamic_batch: bool | None = None) -> Iterator[str]:
    """Provide an fp16 copy of *onnx_path* to build from, deleting it when the block exits.

    The copy is a build intermediate, so it goes whether the build succeeds or fails. Removing it is
    best effort on purpose: the file may already be gone, or still be held open by the parser (Windows
    raises ``PermissionError`` then), and neither may replace the build's own exception.

    Args:
        onnx_path: Path to the float32 ``.onnx`` model to build from.
        dynamic_batch: The batch request the engine is being built for, forwarded to :func:`_cast_onnx_to_fp16`
            so a graph that contradicts it is refused before the copy is written. ``None`` when the caller has no
            such request.

    Yields:
        Path to the fp16 copy, valid only inside the ``with`` block.

    Raises:
        ImportError: If ``onnx``/``onnxconverter-common`` are not installed.
        Fp16CastUnsupportedError: If the graph cannot be cast to fp16.
        ValueError: If *dynamic_batch* is ``False`` and the graph's batch axis is dynamic.

    Examples:
        >>> with fp16_source_graph("output/rfdetr-medium.onnx") as fp16_path:  # doctest: +SKIP
        ...     engine_from_network(network_from_onnx_path(fp16_path))
    """
    cast_path = _cast_onnx_to_fp16(onnx_path, dynamic_batch=dynamic_batch)
    try:
        yield cast_path
    finally:
        with contextlib.suppress(OSError):
            Path(cast_path).unlink(missing_ok=True)
