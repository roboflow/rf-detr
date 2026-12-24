# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""The TensorRT runtime runs on the caller's CUDA stream without waiting: real engines, with the races held open.

Every race is paced with a long kernel queued on the stream that must come first, so a missing wait fails every time.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest
import torch
from pytest_mock import MockerFixture

from rfdetr.export._runtime.adapters import ExportRuntime, load_runtime
from rfdetr.export._runtime.metadata import ExportMetadata
from rfdetr.export._tensorrt import inference
from rfdetr.export._tensorrt.exporter import TensorRTConfig, TensorRTExporter
from tests._markers import _requires_cuda, _requires_tensorrt

__doctest_requires__ = {("_save_linear_detector",): ["onnx"]}

#: Clock cycles ``torch.cuda._sleep`` holds a stream for: tens of milliseconds, far longer than one engine run.
_LONG_KERNEL = 1 << 27

#: Largest batch of the dynamic engine.
_MAX_BATCH = 4


def _save_linear_detector(path: Path, batch: int | str) -> None:
    """Save an ONNX model whose boxes and logits are linear in the image, so every input gives its own outputs.

    Args:
        path: File to write.
        batch: Batch size, or a name for a dynamic batch axis.

    Examples:
        >>> import onnx, tempfile
        >>> with tempfile.TemporaryDirectory() as folder:
        ...     _save_linear_detector(Path(folder) / "model.onnx", "batch")
        ...     [output.name for output in onnx.load(Path(folder) / "model.onnx").graph.output]
        ['dets', 'labels']
    """
    from onnx import TensorProto, helper, numpy_helper, save

    weights = np.random.default_rng(0).normal(size=(14, 3, 8, 8)).astype(np.float32)
    graph = helper.make_graph(
        [
            helper.make_node("Conv", ["input", "weights"], ["features"]),
            helper.make_node("Reshape", ["features", "shape"], ["rows"]),
            helper.make_node("Split", ["rows", "sizes"], ["dets", "labels"], axis=2),
        ],
        "linear",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [batch, 3, 8, 8])],
        [
            helper.make_tensor_value_info("dets", TensorProto.FLOAT, [batch, 2, 4]),
            helper.make_tensor_value_info("labels", TensorProto.FLOAT, [batch, 2, 3]),
        ],
        [
            numpy_helper.from_array(weights, "weights"),
            numpy_helper.from_array(np.array([-1, 2, 7]), "shape"),
            numpy_helper.from_array(np.array([4, 3]), "sizes"),
        ],
    )
    save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8), path)


def _image(value: float, batch: int = 1) -> torch.Tensor:
    """Return a CUDA batch filled with ``value``, which fixes the outputs of the linear detector.

    Examples:
        Needs a CUDA device.

        >>> _image(0.5).shape  # doctest: +SKIP
        torch.Size([1, 3, 8, 8])
    """
    return torch.full((batch, 3, 8, 8), value, device="cuda")


@_requires_tensorrt
@_requires_cuda
@pytest.mark.gpu
@pytest.mark.integration
@pytest.mark.e2e_tensorrt
class TestCallerStream:
    """One runtime serves calls from any thread and stream, each getting the outputs of its own input."""

    @pytest.fixture(scope="class", params=["static", "dynamic"])
    @staticmethod
    def engine(request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, ExportMetadata]:
        """Build a small engine with a fixed batch of 1, or with a dynamic batch of 1 to ``_MAX_BATCH``."""
        dynamic = request.param == "dynamic"
        path = tmp_path_factory.mktemp("caller_stream") / "model.onnx"
        _save_linear_detector(path, "batch" if dynamic else 1)
        sizes = {"dynamic_batch": True, "max_batch_size": _MAX_BATCH} if dynamic else {}
        engine_path = TensorRTExporter(TensorRTConfig(fp16=False, verbose=False, **sizes)).build_engine(str(path))
        metadata = ExportMetadata(
            format="tensorrt",
            task="detect",
            input_shape=(-1 if dynamic else 1, 3, 8, 8),
            max_batch_size=_MAX_BATCH if dynamic else None,
            outputs={"pred_boxes": "dets", "pred_logits": "labels"},
            class_names=["one", "two"],
            class_id_to_name={0: "one", 1: "two"},
            num_classes=2,
            num_select=2,
            patch_size=8,
            num_windows=1,
            means=[0.0, 0.0, 0.0],
            stds=[1.0, 1.0, 1.0],
            trace_alpha=0.2,
        )
        return Path(engine_path), metadata

    @pytest.fixture
    def runtime(self, engine: tuple[Path, ExportMetadata]) -> ExportRuntime:
        """Load the engine afresh, so no event or address of another test is left on it."""
        return load_runtime(*engine)

    def test_later_run_on_another_stream_keeps_the_first_runs_outputs(
        self, runtime: ExportRuntime, mocker: MockerFixture
    ) -> None:
        """A run on a second stream does not overwrite the engine's buffers before the first run has copied them.

        A long kernel sits between the first run's launch and its copies, so a second run that does not wait for those
        copies replaces the buffers under them.
        """
        first, second = _image(1.0), _image(2.0)
        expected = runtime.run(first)["pred_boxes"].cpu()
        collect = inference._collect_tensorrt_outputs
        delays = iter([_LONG_KERNEL, 1])

        def collect_late(session: inference._TensorRTSession) -> dict[str, torch.Tensor]:
            """Queue a long kernel before the first run's copies."""
            torch.cuda._sleep(next(delays))
            return collect(session)

        mocker.patch.object(inference, "_collect_tensorrt_outputs", side_effect=collect_late)
        outputs = runtime.run(first)
        with torch.cuda.stream(torch.cuda.Stream()):
            runtime.run(second)

        assert outputs["pred_boxes"].cpu().equal(expected)

    @pytest.mark.parametrize("engine", ["static"], indirect=True)
    @pytest.mark.parametrize("own_stream", [True, False])
    def test_queued_run_keeps_the_input_address_it_was_given(self, runtime: ExportRuntime, own_stream: bool) -> None:
        """A run that has not started yet still reads its own input after a later call gave the context another one.

        A long kernel holds the first run back, so the second call, on its own stream or on the same one, changes the
        context's input address while the first run is only queued.
        """
        first, second = _image(1.0), _image(2.0)
        expected = [runtime.run(image)["pred_boxes"].cpu() for image in (first, second)]
        caller = torch.cuda.current_stream()
        torch.cuda._sleep(_LONG_KERNEL)

        outputs = [runtime.run(first)["pred_boxes"]]
        still_queued = not caller.query()
        with torch.cuda.stream(torch.cuda.Stream() if own_stream else caller):
            outputs.append(runtime.run(second)["pred_boxes"])
        torch.cuda.synchronize()

        assert still_queued
        assert [boxes.cpu().equal(wanted) for boxes, wanted in zip(outputs, expected)] == [True, True]

    def test_input_of_another_stream_outlives_the_run(self, runtime: ExportRuntime) -> None:
        """An input allocated on a second stream keeps its memory until the queued run has read it.

        The caller's stream is held back and the caller drops the input at once. The second stream then allocates and
        writes a tensor of the same size, which must not land in the memory the engine is still going to read.
        """
        expected = runtime.run(_image(1.0))["pred_boxes"].cpu()
        side = torch.cuda.Stream()
        with torch.cuda.stream(side):
            image = _image(1.0)
        side.synchronize()

        torch.cuda._sleep(_LONG_KERNEL)
        outputs = runtime.run(image)
        del image
        with torch.cuda.stream(side):
            overwriting = _image(2.0)
        side.synchronize()

        assert outputs["pred_boxes"].cpu().equal(expected)
        assert overwriting.mean() == 2.0

    def test_input_still_being_written_is_read_after_the_write(self, runtime: ExportRuntime) -> None:
        """An input whose write is still queued on the caller's stream reaches the engine with its values."""
        expected = runtime.run(_image(1.0))["pred_boxes"].cpu()
        image = _image(0.0)
        torch.cuda.synchronize()
        torch.cuda._sleep(_LONG_KERNEL)
        image.fill_(1.0)

        assert runtime.run(image)["pred_boxes"].cpu().equal(expected)

    @pytest.mark.parametrize("engine", ["static"], indirect=True)
    def test_run_returns_before_the_engine_has_run(self, runtime: ExportRuntime) -> None:
        """The host does not wait for an engine with a fixed batch: the stream is still busy when ``run`` returns."""
        runtime.run(_image(1.0))
        torch.cuda._sleep(_LONG_KERNEL)

        runtime.run(_image(1.0))

        assert not torch.cuda.current_stream().query()

    def test_two_threads_on_their_own_streams_get_their_own_outputs(self, runtime: ExportRuntime) -> None:
        """Two threads running the engine at the same time, each on its own stream, never see each other's outputs."""
        values = [float(value) for value in range(1, 101)]
        expected = [runtime.run(_image(value))["pred_boxes"].cpu() for value in values]

        def run_all(order: list[int]) -> list[tuple[int, torch.Tensor]]:
            """Run the inputs in ``order`` on a stream of this thread's own and bring the boxes to the host."""
            with torch.cuda.stream(torch.cuda.Stream()):
                return [(index, runtime.run(_image(values[index]))["pred_boxes"].cpu()) for index in order]

        with ThreadPoolExecutor(2) as pool:
            orders = [list(range(100)), list(reversed(range(100)))]
            results = [pair for rows in pool.map(run_all, orders) for pair in rows]

        assert [index for index, boxes in results if not boxes.equal(expected[index])] == []

    @pytest.mark.parametrize("engine", ["dynamic"], indirect=True)
    def test_queued_batches_of_different_sizes_return_their_own_rows(self, runtime: ExportRuntime) -> None:
        """Batches of changing size queued without waiting each return as many rows as they hold images."""
        sizes = [1, 4, 2, 3, 1]
        expected = [runtime.run(_image(float(size), size))["pred_boxes"].cpu() for size in sizes]

        torch.cuda._sleep(_LONG_KERNEL)
        outputs = [runtime.run(_image(float(size), size))["pred_boxes"] for size in sizes]

        assert [boxes.shape[0] for boxes in outputs] == sizes
        torch.testing.assert_close([boxes.cpu() for boxes in outputs], expected, rtol=0.0, atol=0.0)
