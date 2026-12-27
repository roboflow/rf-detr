# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------

"""Tests for the graph preparation that ``format="executorch", backend="xnnpack"`` lowers.

ExecuTorch ``backend="coreml"`` lowering and runtime on Apple hardware (``@pytest.mark.e2e_executorch``, opt-in).

Everything else covering this backend mocks ``executorch`` away, and the portable e2e suite in ``test_export.py`` lowers
with XNNPACK. Nothing exercised the CoreML delegate itself: whether the partitioner still takes the whole graph, and
whether the resulting ``.pte`` loads and runs through the CoreML delegate at all. Both are what "ANE partitioning" risk
means in practice — an op the partitioner drops runs on ExecuTorch's portable CPU kernels and never reaches the Neural
Engine.

Inside the delegated blob, scheduling is Core ML's decision at load time, exactly as for a native ``.mlpackage``; the
fallback boundary there is pinned by ``tests/export/coreml/test_ane.py``.

Needs ``executorch`` **and** ``coremltools`` in the same environment, plus macOS to run the delegate: install
``rfdetr[executorch,coreml]``, as the ``export-parity`` matrix rows with ``extra_plus: ",coreml"`` in
``.github/workflows/ci-integrations.yml`` do.
"""

from __future__ import annotations

import sys
from pathlib import Path
from unittest import mock

import numpy as np
import pytest
import torch
import torch.nn.functional as F  # noqa: N812
from pytest_mock import MockerFixture
from torch import nn

from rfdetr import RFDETRNano, RFDETRSegNano
from rfdetr.export._coreml import _IS_COREMLTOOLS_AVAILABLE
from rfdetr.export._executorch import _IS_EXECUTORCH_AVAILABLE
from rfdetr.export._executorch.xnnpack import decompose_attention, fold_constants, unmasked_attention
from rfdetr.utilities.reproducibility import seed_all
from tests.export.conftest import _structured_parity_input, eager_reference_tensors
from tests.export.executorch.test_export import _portable_kernel_call_names

_requires_executorch = pytest.mark.skipif(not _IS_EXECUTORCH_AVAILABLE, reason="executorch not installed")


def _query_key_value(*batch: int, length: int = 7, source: int = 9, channels: int = 16) -> list[torch.Tensor]:
    """Build random ``(query, key, value)`` with the given leading dimensions.

    Args:
        *batch: Leading dimensions of each tensor.
        length: Number of queries.
        source: Number of keys and values.
        channels: Channels of each query, key and value.

    Returns:
        The query, key and value tensors.

    Examples:
        >>> [tuple(t.shape) for t in _query_key_value(2, 3)]
        [(2, 3, 7, 16), (2, 3, 9, 16), (2, 3, 9, 16)]
    """
    generator = torch.Generator().manual_seed(0)
    return [torch.randn(*batch, rows, channels, generator=generator) for rows in (length, source, source)]


class _EncoderSelfAttention(nn.Module):
    """Multi-head self-attention written the way the DINOv2 encoder writes it.

    The output goes through ``permute(...).contiguous().view(...)``, so the captured graph depends on the memory layout
    of the attention output.
    """

    def __init__(self, channels: int = 32, heads: int = 4) -> None:
        super().__init__()
        self.heads = heads
        self.query, self.key, self.value = (nn.Linear(channels, channels) for _ in range(3))

    def _split_heads(self, x: torch.Tensor) -> torch.Tensor:
        """Split the channels of *x* into attention heads.

        Args:
            x: Tensor of shape ``(batch, length, channels)``.

        Returns:
            A permuted view of shape ``(batch, heads, length, channels // heads)``.

        Examples:
            >>> tuple(_EncoderSelfAttention()._split_heads(torch.zeros(2, 6, 32)).shape)
            (2, 4, 6, 8)
        """
        batch, length, channels = x.shape
        return x.view(batch, length, self.heads, channels // self.heads).permute(0, 2, 1, 3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        query, key, value = (self._split_heads(layer(x)) for layer in (self.query, self.key, self.value))
        context = F.scaled_dot_product_attention(query, key, value)
        return context.permute(0, 2, 1, 3).contiguous().view(x.shape)


class _DecoderSelfAttention(nn.Module):
    """``nn.MultiheadAttention`` called the way the RF-DETR decoder calls it.

    The query and key carry a positional embedding and the value does not. For a key that is not the value, PyTorch
    slices the packed ``in_proj_weight`` into the query, key and value weights at run time.
    """

    def __init__(self) -> None:
        super().__init__()
        self.attention = nn.MultiheadAttention(embed_dim=32, num_heads=4, batch_first=True)
        self.position = nn.Parameter(torch.randn(6, 32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        query = x + self.position
        return self.attention(query, query, x, need_weights=False)[0]


class _MaskedAttention(nn.Module):
    """Attention with a boolean mask, which must keep the default decomposition."""

    def forward(self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
        mask = torch.ones(query.shape[-2], key.shape[-2], dtype=torch.bool).tril()
        return F.scaled_dot_product_attention(query, key, value, attn_mask=mask)


class _Doubler(nn.Module):
    """A program with no weights and no constants, so there is nothing to fold."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * 2


class _FilledConstant(nn.Module):
    """Adds a filled tensor, which ``fold_constants`` must leave as a call."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + torch.full((8, 8), 3.0)


def _export(module: nn.Module, *inputs: torch.Tensor) -> torch.export.ExportedProgram:
    """Capture *module* in eval mode as a program, without strict mode.

    Args:
        module: The module to capture.
        *inputs: Example inputs of the module.

    Returns:
        The captured program.

    Examples:
        >>> isinstance(_export(_Doubler(), torch.zeros(2)), torch.export.ExportedProgram)
        True
    """
    return torch.export.export(module.eval(), inputs, strict=False)


def _call_targets(program: torch.export.ExportedProgram) -> set[str]:
    """Name every operator that *program* calls.

    Args:
        program: The captured program.

    Returns:
        The target of each ``call_function`` node, such as ``"aten.mul.Tensor"``.

    Examples:
        >>> sorted(_call_targets(_export(_Doubler(), torch.zeros(2))))
        ['aten.mul.Tensor']
    """
    return {str(node.target) for node in program.graph.nodes if node.op == "call_function"}


class TestUnmaskedAttention:
    """``unmasked_attention`` computes the same values as ``F.scaled_dot_product_attention`` without a mask."""

    @pytest.mark.parametrize(
        "batch",
        [pytest.param((), id="2d"), pytest.param((5,), id="3d"), pytest.param((2, 3), id="4d")],
    )
    def test_matches_sdpa(self, batch: tuple[int, ...]) -> None:
        """Attention over 2-D, 3-D and 4-D inputs equals ``F.scaled_dot_product_attention``."""
        query, key, value = _query_key_value(*batch)
        expected = F.scaled_dot_product_attention(query, key, value)
        torch.testing.assert_close(unmasked_attention(query, key, value), expected)

    def test_matches_sdpa_with_a_scale(self) -> None:
        """An explicit ``scale`` is applied as ``F.scaled_dot_product_attention`` applies it."""
        query, key, value = _query_key_value(2, 3)
        expected = F.scaled_dot_product_attention(query, key, value, scale=0.3)
        torch.testing.assert_close(unmasked_attention(query, key, value, scale=0.3), expected)

    def test_matches_sdpa_for_a_different_value_width(self) -> None:
        """Values with a different channel count than the keys still match ``F.scaled_dot_product_attention``."""
        query, key, _ = _query_key_value(2, 3)
        value = torch.randn(2, 3, 9, 24)
        expected = F.scaled_dot_product_attention(query, key, value)
        torch.testing.assert_close(unmasked_attention(query, key, value), expected)

    @pytest.mark.parametrize(
        "memory_order",
        [
            pytest.param((0, 1, 2, 3), id="contiguous"),
            pytest.param((0, 2, 1, 3), id="encoder"),
            pytest.param((2, 0, 1, 3), id="multihead"),
        ],
    )
    def test_4d_output_has_the_memory_layout_of_sdpa(self, memory_order: tuple[int, int, int, int]) -> None:
        """The 4-D output has the same strides as ``F.scaled_dot_product_attention`` for each input memory order."""
        restore = sorted(range(4), key=memory_order.__getitem__)
        query, key, value = (t.permute(memory_order).contiguous().permute(restore) for t in _query_key_value(2, 3))
        expected = F.scaled_dot_product_attention(query, key, value)
        assert unmasked_attention(query, key, value).stride() == expected.stride()

    @pytest.mark.parametrize(
        "kwargs",
        [
            pytest.param({"attn_mask": torch.ones(7, 9, dtype=torch.bool)}, id="mask"),
            pytest.param({"is_causal": True}, id="causal"),
            pytest.param({"dropout_p": 0.1}, id="dropout"),
            pytest.param({"enable_gqa": True}, id="gqa"),
        ],
    )
    def test_other_calls_keep_the_default_decomposition(self, kwargs: dict[str, object]) -> None:
        """A mask, causal flag, dropout or GQA call is declined so the default decomposition handles it."""
        assert unmasked_attention(*_query_key_value(2, 3), **kwargs) is NotImplemented

    @pytest.mark.parametrize(
        ("shapes", "dtype"),
        [
            pytest.param(((2, 3, 7, 16), (1, 3, 9, 16), (1, 3, 9, 16)), torch.float32, id="broadcast-key-value"),
            pytest.param(((1, 3, 7, 16), (2, 3, 9, 16), (2, 3, 9, 16)), torch.float32, id="broadcast-query"),
            pytest.param(((2, 3, 7, 16), (9, 16), (9, 16)), torch.float32, id="2d-key-value"),
            pytest.param(((2, 3, 7, 16), (2, 3, 0, 16), (2, 3, 0, 16)), torch.float32, id="empty-source"),
            pytest.param(((2, 3, 0, 16), (2, 3, 9, 16), (2, 3, 9, 16)), torch.float32, id="empty-query"),
            pytest.param(((2, 3, 7, 16), (2, 3, 9, 16), (2, 3, 9, 16)), torch.float16, id="float16"),
            pytest.param(((2, 3, 7, 16), (2, 3, 9, 16), (2, 3, 9, 16)), torch.bfloat16, id="bfloat16"),
        ],
    )
    def test_inputs_the_decomposition_cannot_take_keep_the_default_decomposition(
        self, shapes: tuple[tuple[int, ...], ...], dtype: torch.dtype
    ) -> None:
        """Broadcast leading dimensions, empty tensors and low-precision dtypes are left to the operator.

        The decomposition flattens the leading dimensions for ``bmm``, which raised ``RuntimeError`` for the broadcast
        and empty shapes, and it normalizes in the dtype of its inputs, which loses accuracy in float16 and bfloat16.
        """
        query, key, value = (torch.zeros(shape, dtype=dtype) for shape in shapes)
        assert unmasked_attention(query, key, value) is NotImplemented


class TestDecomposeAttention:
    """``decompose_attention`` removes unmasked attention from the captured program and keeps its values."""

    @pytest.mark.parametrize(
        "module",
        [pytest.param(_EncoderSelfAttention, id="encoder"), pytest.param(_DecoderSelfAttention, id="decoder")],
    )
    def test_unmasked_attention_is_decomposed_with_the_same_output(self, module: type[nn.Module]) -> None:
        """Encoder and decoder attention lose their ``scaled_dot_product_attention`` call and keep their output."""
        x = torch.randn(2, 6, 32)
        program = _export(module(), x)
        expected = program.module()(x)
        decomposed = decompose_attention(program)
        targets = _call_targets(decomposed)
        assert not any("scaled_dot_product_attention" in target for target in targets), sorted(targets)
        torch.testing.assert_close(decomposed.module()(x), expected)

    def test_masked_attention_keeps_its_output(self) -> None:
        """Masked attention is left on the default decomposition and keeps its output."""
        inputs = _query_key_value(2, 3)
        program = _export(_MaskedAttention(), *inputs)
        expected = program.module()(*inputs)
        torch.testing.assert_close(decompose_attention(program).module()(*inputs), expected)


@_requires_executorch
@pytest.mark.e2e_executorch
class TestFoldConstants:
    """``fold_constants`` computes the weight slices of ``nn.MultiheadAttention`` at export time.

    Marked ``e2e_executorch`` so the ExecuTorch rows of ``ci-integrations.yml``, which select that marker, run it: the
    CPU jobs install no ExecuTorch, and these tests lower a real program.
    """

    @staticmethod
    def _program() -> tuple[torch.export.ExportedProgram, torch.Tensor]:
        """Capture the decoder attention with its unmasked attention decomposed.

        Returns:
            The captured program and the example input it was captured with.

        Examples:
            >>> program, x = TestFoldConstants._program()
            >>> tuple(x.shape), isinstance(program, torch.export.ExportedProgram)
            ((2, 6, 32), True)
        """
        x = torch.randn(2, 6, 32)
        return decompose_attention(_export(_DecoderSelfAttention(), x)), x

    def test_filled_tensors_are_not_folded(self) -> None:
        """``aten.full`` stays a call instead of becoming a stored constant of its full size.

        ExecuTorch's pass skips ``aten.full`` by default for that reason, but it names the op in the Edge dialect, so a
        plain call to the pass on an ATen program folds it.
        """
        program = fold_constants(_export(_FilledConstant(), torch.randn(8, 8)))
        assert "aten.full.default" in _call_targets(program)

    def test_program_without_constants_is_unchanged(self) -> None:
        """A program with nothing to fold gains no constants and computes the same values."""
        x = torch.randn(4)
        program = fold_constants(_export(_Doubler(), x))
        assert not program.constants
        torch.testing.assert_close(program.module()(x), x * 2)

    def test_weight_slices_become_constants_with_their_own_storage(self) -> None:
        """Folded weight slices own their storage instead of viewing into the packed ``in_proj_weight``."""
        program = fold_constants(self._program()[0])
        slices = [tensor for tensor in program.constants.values() if isinstance(tensor, torch.Tensor)]
        assert slices, "expected the in_proj weight and bias slices as folded constants"
        for tensor in slices:
            assert tensor.storage_offset() == 0
            assert tensor.untyped_storage().nbytes() == tensor.numel() * tensor.element_size()

    @pytest.mark.parametrize(
        "rows",
        [
            pytest.param(slice(0, 32), id="query"),
            pytest.param(slice(32, 64), id="key"),
            pytest.param(slice(64, 96), id="value"),
        ],
    )
    def test_weight_slices_hold_the_rows_of_in_proj_weight(self, rows: slice) -> None:
        """Each folded weight is the query, key or value rows of the packed ``in_proj_weight``."""
        module = _DecoderSelfAttention()
        program = fold_constants(decompose_attention(_export(module, torch.randn(2, 6, 32))))
        expected = module.attention.in_proj_weight[rows]
        folded = [constant for constant in program.constants.values() if isinstance(constant, torch.Tensor)]
        assert any(torch.equal(constant, expected) for constant in folded)

    def test_output_is_unchanged(self) -> None:
        """Folding the weight slices leaves the program's output unchanged to float32 rounding."""
        program, x = self._program()
        expected = program.module()(x)
        actual = fold_constants(program).module()(x)
        # A linear layer with a folded weight can take another matrix-multiplication path than one that slices
        # its weight at run time, so the results agree to float32 rounding, not bit for bit.
        torch.testing.assert_close(actual, expected)

    def test_lowered_program_matches_eager(self) -> None:
        """The ``.pte`` holds each weight slice, not the start of the packed ``in_proj_weight``."""
        from executorch import runtime
        from executorch.backends.xnnpack.partition.xnnpack_partitioner import XnnpackPartitioner
        from executorch.exir import to_edge_transform_and_lower

        program, x = self._program()
        expected = program.module()(x)
        lowered = to_edge_transform_and_lower(fold_constants(program), partitioner=[XnnpackPartitioner()])
        # The program reads from this buffer while it runs, so the test keeps a reference to it.
        buffer = lowered.to_executorch().buffer
        method = runtime.Runtime.get().load_program(buffer).load_method("forward")
        torch.testing.assert_close(method.execute([x])[0], expected)


class TestFoldConstantsWithoutConstantPropPass:
    """``fold_constants`` names what to upgrade when this ExecuTorch install ships without its pass."""

    def test_missing_pass_raises_an_actionable_import_error(self, mocker: MockerFixture) -> None:
        """A bare ``ModuleNotFoundError`` after ``torch.export`` ran would say nothing about the install to fix."""
        mocker.patch.dict(sys.modules, {"executorch.exir.passes.constant_prop_pass": None})

        with pytest.raises(ImportError, match="upgrade executorch"):
            fold_constants(mock.MagicMock())


# Same reason as tests/export/coreml/test_ane.py's `_EXPORT_SEED`: this fixture is module-scoped, so it runs
# before the function-scoped autouse `reset_random_seeds` — without an explicit seed the untrained weight draw
# depends on process/test order.
_EXPORT_SEED = 0


_requires_executorch_coreml = pytest.mark.skipif(
    not _IS_EXECUTORCH_AVAILABLE or not _IS_COREMLTOOLS_AVAILABLE or sys.platform != "darwin",
    reason="needs executorch, coremltools and macOS to run the CoreML delegate",
)


@pytest.fixture(scope="module")
def nano_coreml_pte(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, torch.Tensor, list[torch.Tensor]]:
    """Lower an untrained RFDETRNano through the CoreML delegate; return the ``.pte``, its input and eager outputs.

    Examples:
        Skipped: a pytest fixture needing executorch and coremltools, so it cannot run standalone.

        >>> pte_path, example, eager_outputs = nano_coreml_pte  # doctest: +SKIP
        >>> pte_path.suffix, len(eager_outputs)  # doctest: +SKIP
        ('.pte', 2)
    """
    seed_all(_EXPORT_SEED)
    detector = RFDETRNano(pretrain_weights=None)
    out_dir = tmp_path_factory.mktemp("executorch_coreml")
    pte_path = detector.export(output_dir=str(out_dir), format="executorch", backend="coreml", verbose=False)
    model = detector.model.model.to("cpu").eval()
    model.export()
    resolution = int(detector.model.resolution)
    example = _structured_parity_input(1, 3, resolution, resolution)
    return Path(pte_path), example, eager_reference_tensors(model, example)


def _delegate_call_count(pte_path: Path) -> int:
    """Return how many CoreML ``DelegateCall`` instructions the serialized ``.pte`` graph contains.

    Args:
        pte_path: Path to a serialized ExecuTorch program.

    Returns:
        Number of ``DelegateCall`` instructions across every chain in the first execution plan.

    Examples:
        Requires a real ``.pte`` artifact and the ``executorch`` package — not runnable standalone.

        >>> callable(_delegate_call_count)
        True
    """
    from executorch.exir._serialize import _deserialize_pte_binary

    plan = _deserialize_pte_binary(pte_path.read_bytes()).program.execution_plan[0]
    return sum(
        1
        for chain in plan.chains
        for instruction in chain.instructions
        if type(instruction.instr_args).__name__ == "DelegateCall"
    )


@_requires_executorch_coreml
@pytest.mark.integration
@pytest.mark.e2e_executorch
class TestExecuTorchCoreMLDelegate:
    """The CoreML delegate must take the whole graph and produce a ``.pte`` the runtime can execute."""

    def test_shipped_pte_has_no_undelegated_kernel_calls(
        self, nano_coreml_pte: tuple[Path, torch.Tensor, list[torch.Tensor]]
    ) -> None:
        """The exported ``.pte`` must contain no portable kernel call: every op belongs to the CoreML delegate.

        Read from the artifact the exporter actually wrote, not from a re-lowering, so a regression anywhere in
        ``ExecuTorchExporter``'s own lowering path is caught too. A portable kernel call here would be an op the
        partitioner dropped, which then runs on ExecuTorch's CPU kernels and never reaches the Neural Engine.
        """
        pte_path, _, _ = nano_coreml_pte

        assert _portable_kernel_call_names(pte_path) == []

    def test_shipped_pte_has_exactly_one_coreml_delegate_call(
        self, nano_coreml_pte: tuple[Path, torch.Tensor, list[torch.Tensor]]
    ) -> None:
        """The exported ``.pte`` must contain exactly one CoreML ``DelegateCall``: the graph is one delegate blob.

        The no-portable-kernel-calls test above only proves nothing fell back to portable CPU kernels; it does not prove
        the documented invariant that the partitioner produced a single CoreML delegate rather than several disjoint
        ones. Multiple delegate calls would mean the graph was split across separate Core ML subgraphs, each paying its
        own load/dispatch overhead and losing the "one native ``.mlpackage``" scheduling guarantee this module's
        docstring describes.
        """
        pte_path, _, _ = nano_coreml_pte

        assert _delegate_call_count(pte_path) == 1

    def test_runtime_outputs_match_eager_shapes(
        self, nano_coreml_pte: tuple[Path, torch.Tensor, list[torch.Tensor]]
    ) -> None:
        """The delegated ``.pte`` must load and return the eager model's output shapes, finite throughout.

        Values are not compared: the delegate runs in fp16, where raw RF-DETR outputs drift by ~1e0. Numeric parity
        for this graph is covered at fp32 by the XNNPACK suite in ``test_export.py``.

        Unlike the native ``.mlpackage`` ANE load test in ``tests/export/coreml/test_ane.py``, this delegate-path test's
        pre-fix ``develop`` baseline was not independently re-verified for this PR.
        """
        from executorch.runtime import Runtime

        pte_path, example, eager_outputs = nano_coreml_pte
        method = Runtime.get().load_program(str(pte_path)).load_method("forward")

        outputs = [np.asarray(tensor) for tensor in method.execute([example])]

        assert [output.shape for output in outputs] == [tuple(tensor.shape) for tensor in eager_outputs]
        assert all(np.isfinite(output).all() for output in outputs)

    def test_segmentation_pte_delegates_bilinear_resize_as_matmuls(self, tmp_path: Path) -> None:
        """The segmentation ``.pte`` delegates its mask resize as two matmuls with constant right operands.

        The Neural Engine's 3x ``upsample_bilinear`` moves every mask by half a mask cell. Inspect both the ExecuTorch
        plan and the Core ML program so a portable fallback cannot satisfy the regression on a host without an ANE.
        """
        import coremltools as ct
        from executorch.backends.apple.coreml import executorchcoreml
        from executorch.exir._serialize import _deserialize_pte_binary

        detector = RFDETRSegNano(pretrain_weights=None)
        pte_path = Path(detector.export(output_dir=str(tmp_path), format="executorch", backend="coreml", verbose=False))
        assert _portable_kernel_call_names(pte_path) == []

        (delegate_data,) = _deserialize_pte_binary(pte_path.read_bytes()).program.backend_delegate_data
        delegate_dir = tmp_path / "delegate"
        delegate_dir.mkdir()
        executorchcoreml.unflatten_directory_contents(bytes(delegate_data.data), str(delegate_dir))
        (bundle,) = delegate_dir.rglob("*.mlpackage")
        operations = [
            operation
            for function in ct.utils.load_spec(str(bundle)).mlProgram.functions.values()
            for block in function.block_specializations.values()
            for operation in block.operations
        ]

        assert {operation.type for operation in operations}.isdisjoint({"upsample_bilinear", "resize_bilinear"})

        # A plain matmul can be attention or the mask-logit contraction. Match the mask grid's resize weights.
        resolution = int(detector.model.resolution)
        resize_shape = (
            resolution // detector.model_config.patch_size,
            resolution // detector.model_config.mask_downsample_ratio,
        )
        resize_constants = {
            output.name
            for operation in operations
            if operation.type == "const"
            for output in operation.outputs
            if tuple(dimension.constant.size for dimension in output.type.tensorType.dimensions) == resize_shape
        }
        resize_matmuls = [
            operation
            for operation in operations
            if operation.type == "matmul" and operation.inputs["y"].arguments[0].name in resize_constants
        ]
        assert len(resize_matmuls) == 2
