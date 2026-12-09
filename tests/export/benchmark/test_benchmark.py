# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Regression tests for the shared latency and memory benchmark helpers."""

from __future__ import annotations

import ast
import hashlib
import io
import json
import sys
import threading
from collections.abc import Callable
from contextlib import contextmanager, nullcontext, redirect_stdout, suppress
from functools import partial
from pathlib import Path
from types import CodeType, SimpleNamespace
from typing import Any
from unittest.mock import Mock, call

import numpy as np
import pytest
import supervision as sv
import torch
from PIL import Image
from pytest_mock import MockerFixture

from rfdetr.assets.coco_classes import COCO_CLASSES
from rfdetr.export._benchmark import (
    _UNKNOWN_CPU_BRAND,
    BenchmarkConfig,
    BenchmarkResult,
    BenchmarkRows,
    _artifact_size_mb,
    _decode_batch,
    _measure_cuda,
    _result_row,
    _sampled_delta_mb,
    _tile_batch,
    cpu_brand,
    export_cached,
    im_predict,
    measure_latency,
    measure_memory,
    parity,
    time_folder,
    time_predict_call,
    visualize_detections,
)


class TestMeasureLatency:
    """Check timer dispatch, sample counts, and result statistics."""

    def test_wall_clock_counts_warmups_and_returns_statistics(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """The wall-clock path excludes warmups and returns population statistics."""
        clock = Mock(side_effect=[10.0, 10.002, 11.0, 11.006])
        monkeypatch.setattr("rfdetr.export._benchmark.time.perf_counter", clock)
        call = Mock()

        result = measure_latency(call, label="cpu", device="cpu", warmup=2, runs=2)

        assert call.call_count == 4
        assert clock.call_count == 4
        assert result.label == "cpu"
        assert result.mean_ms == pytest.approx(4.0, abs=1e-9)
        assert result.std_ms == pytest.approx(2.0, abs=1e-9)
        assert result.fps == pytest.approx(250.0)

    def test_cuda_events_include_warmups_and_synchronize_each_sample(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """CUDA timing orders events around each call and synchronizes before reading elapsed time."""
        order: list[str] = []
        start = Mock()
        end = Mock()
        start.record.side_effect = lambda _stream: order.append("start")
        end.record.side_effect = lambda _stream: order.append("end")
        start.elapsed_time.side_effect = [1.0, 3.0]
        event_factory = Mock(side_effect=[start, end])
        synchronize = Mock(side_effect=lambda _device: order.append("sync"))
        call = Mock(side_effect=lambda: order.append("call"))
        monkeypatch.setattr(torch.cuda, "Event", event_factory)
        monkeypatch.setattr(torch.cuda, "synchronize", synchronize)
        monkeypatch.setattr(torch.cuda, "current_stream", Mock())

        timings = _measure_cuda(call, warmup=2, runs=2, device=torch.device("cuda"))

        expected = ["call", "call", "sync", "start", "call", "end", "sync", "start", "call", "end", "sync"]
        assert order == expected
        assert event_factory.call_count == 2
        assert all(call.kwargs == {"enable_timing": True} for call in event_factory.call_args_list)
        assert call.call_count == 4
        assert synchronize.call_count == 3
        assert [call.args for call in start.elapsed_time.call_args_list] == [(end,), (end,)]
        assert timings == [1.0, 3.0]

    def test_cuda_events_and_synchronize_target_the_requested_device(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Events record on the requested device's stream and every synchronize targets that same device.

        With ``"cuda:1"`` while GPU 0 is current, bare ``synchronize()`` and default-stream events would time GPU 0's
        idle stream instead of the work launched on GPU 1.
        """
        device = torch.device("cuda", 1)
        stream = Mock()
        current_stream = Mock(return_value=stream)
        synchronize = Mock()
        event = Mock()
        event.elapsed_time.return_value = 1.0
        monkeypatch.setattr(torch.cuda, "Event", Mock(return_value=event))
        monkeypatch.setattr(torch.cuda, "synchronize", synchronize)
        monkeypatch.setattr(torch.cuda, "current_stream", current_stream)

        _measure_cuda(Mock(), warmup=1, runs=1, device=device)

        assert synchronize.call_args_list == [call(device), call(device)]
        assert current_stream.call_args_list == [call(device)]
        assert event.record.call_args_list == [call(stream), call(stream)]

    @pytest.mark.parametrize(
        "device",
        [
            "cuda",
            "cuda:0",
            pytest.param(torch.device("cuda", 1), id="torch-device-cuda-1"),
        ],
    )
    def test_any_cuda_device_selects_the_cuda_event_timer(
        self, device: str | torch.device, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Every CUDA spelling routes to the CUDA-event timer with the parsed device.

        ``"cuda:0"`` used to miss an exact ``== "cuda"`` match and fall through to the wall-clock timer, which returns
        after the asynchronous kernel launch and reports a falsely low latency.
        """
        measure_cuda = Mock(return_value=[1.0])
        monkeypatch.setattr("rfdetr.export._benchmark._measure_cuda", measure_cuda)
        fn = Mock()

        measure_latency(fn, label="gpu", device=device, warmup=0, runs=1)

        measure_cuda.assert_called_once_with(fn, 0, 1, torch.device(device))

    @pytest.mark.parametrize("device", ["cpu", "mps", pytest.param(torch.device("cpu"), id="torch-device-cpu")])
    def test_non_cuda_device_selects_the_wall_clock_timer(
        self, device: str | torch.device, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Any non-CUDA device, string or ``torch.device``, times with ``perf_counter``.

        Non-CUDA runtimes block the calling thread, so there is no stream to synchronize and the wall clock is exact.
        """
        wall_clock = Mock(return_value=[1.0])
        monkeypatch.setattr("rfdetr.export._benchmark._measure_wall_clock", wall_clock)
        fn = Mock()

        measure_latency(fn, label="host", device=device, warmup=0, runs=1)

        wall_clock.assert_called_once_with(fn, 0, 1)

    def test_unparseable_device_string_is_rejected(self) -> None:
        """A device string torch cannot parse raises instead of silently timing with the wall clock.

        A typo such as ``"gpu"`` previously took the wall-clock path and reported a launch-only number.
        """
        with pytest.raises(RuntimeError, match="device string: gpu"):
            measure_latency(Mock(), label="typo", device="gpu", warmup=0, runs=1)

    @pytest.mark.parametrize(
        ("warmup", "runs"),
        [pytest.param(-1, 1, id="negative-warmup"), pytest.param(0, 0, id="zero-runs")],
    )
    def test_invalid_sample_counts_raise(self, warmup: int, runs: int) -> None:
        """Negative warmups and empty measurement sets must be rejected."""
        with pytest.raises(ValueError, match="warmup|runs"):
            measure_latency(lambda: None, label="invalid", warmup=warmup, runs=runs)

    def test_zero_mean_latency_has_infinite_fps(self) -> None:
        """A zero-duration sample maps to infinite FPS without division failure."""
        assert BenchmarkResult("instant", 0.0, 0.0).fps == float("inf")

    def test_measure_latency_keeps_every_timed_call(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """The result carries each call's time, with the mean and standard deviation computed from the same list."""
        monkeypatch.setattr("rfdetr.export._benchmark._measure_wall_clock", Mock(return_value=[1.0, 3.0]))

        result = measure_latency(Mock(), label="host", device="cpu", warmup=0, runs=2)

        assert result.timings_ms == (1.0, 3.0)
        assert (result.mean_ms, result.std_ms) == (pytest.approx(2.0), pytest.approx(1.0))

    def test_median_ignores_one_slow_call(self) -> None:
        """One slow call moves the mean but not the median, which is why the winners are chosen by the median."""
        result = BenchmarkResult("host", 22.0, 38.0, (1.0, 2.0, 3.0, 4.0, 100.0))

        assert result.median_ms == 3.0

    def test_p95_interpolates_between_the_nearest_ranks(self) -> None:
        """The 95th percentile of five calls lies between the fourth and the slowest."""
        result = BenchmarkResult("host", 22.0, 38.0, (1.0, 2.0, 3.0, 4.0, 100.0))

        assert result.p95_ms == pytest.approx(80.8)

    def test_median_without_timings_raises(self) -> None:
        """A result built without per-call timings has no median, and says so instead of returning ``nan``."""
        with pytest.raises(ValueError, match="no per-call timings"):
            BenchmarkResult("host", 1.0, 0.0).median_ms

    def test_p95_without_timings_raises(self) -> None:
        """A result built without per-call timings has no 95th percentile, and says so instead of returning ``nan``."""
        with pytest.raises(ValueError, match="no per-call timings"):
            BenchmarkResult("host", 1.0, 0.0).p95_ms


def _stepping_reader(readings: list[int]) -> tuple[Callable[[], int], threading.Event]:
    """Build a memory reader that walks *readings* once, then repeats the last value forever.

    The returned event is set once only the final value remains, which lets a test block until the
    sampler has definitely consumed every interesting reading — without that handshake the watcher
    thread's timing decides which values it sees, and any peak assertion becomes a race.

    Args:
        readings: Byte values to hand out in order; the last one is repeated indefinitely.

    Returns:
        The reader callable and the event marking the sequence exhausted.

    Examples:
        >>> read, exhausted = _stepping_reader([1, 2])
        >>> read(), read(), read()
        (1, 2, 2)
        >>> exhausted.is_set()
        True
    """
    remaining = list(readings)
    exhausted = threading.Event()
    lock = threading.Lock()

    def read() -> int:
        with lock:
            if len(remaining) > 1:
                return remaining.pop(0)
            exhausted.set()
            return remaining[0]

    return read, exhausted


class TestSampledDelta:
    """Check how net and peak growth are derived from a stream of memory readings."""

    def test_peak_exceeds_net_when_memory_is_released_inside_the_block(self) -> None:
        """Memory allocated and freed inside the block raises ``peak_mb`` but not ``delta_mb``.

        This is the case an endpoint-only reading cannot see, and the reason the sampler exists: a CoreML load was
        measured peaking 141 MB above where it settled, all of it compile scratch released before the block closed. A
        regression here silently reports the settled figure as though it were the cost of bringing the runtime up.
        """
        read, exhausted = _stepping_reader([100_000_000, 180_000_000, 120_000_000])

        with contextmanager(_sampled_delta_mb)(read) as result:
            assert exhausted.wait(timeout=5.0), "sampler never consumed the seeded readings"

        assert result.peak_mb == pytest.approx(80.0)
        assert result.delta_mb == pytest.approx(20.0)
        assert result.samples >= 2

    def test_net_is_negative_when_the_block_ends_below_its_baseline(self) -> None:
        """A block ending with less memory in use reports a negative ``delta_mb`` and zero ``peak_mb``.

        Observed for real when the OS reclaimed an earlier section's Neural Engine buffers during a later section's
        bracket. The negative value is information, not an error, so it must survive to the caller rather than being
        clamped away.
        """
        read, exhausted = _stepping_reader([100_000_000, 40_000_000])

        with contextmanager(_sampled_delta_mb)(read) as result:
            assert exhausted.wait(timeout=5.0), "sampler never consumed the seeded readings"

        assert result.delta_mb == pytest.approx(-60.0)
        assert result.peak_mb == pytest.approx(0.0)

    def test_watcher_thread_is_joined_before_the_block_returns(self) -> None:
        """The sampler thread is stopped and joined on exit, leaking nothing into later tests.

        A daemon thread left polling would keep calling into a torn-down mock for the rest of the session, producing
        failures attributed to whichever test ran next.
        """
        read, _exhausted = _stepping_reader([1_000_000, 2_000_000])

        with contextmanager(_sampled_delta_mb)(read):
            pass

        assert [t for t in threading.enumerate() if t.name == "measure_memory"] == []


class TestMeasureMemory:
    """Check host and device reader wiring, including exceptional block exit."""

    def test_host_delta_is_recorded_when_block_raises(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """The host memory sample is finalized while the original block error propagates.

        Export cells raise often while a notebook is being written, and the partially filled result is what tells the
        author how far the runtime got before failing.
        """
        process = Mock()
        process.memory_info.side_effect = lambda: SimpleNamespace(rss=5_000_000)
        monkeypatch.setattr("psutil.Process", Mock(return_value=process))

        with pytest.raises(RuntimeError, match="benchmark block failed"):
            with measure_memory() as result:
                raise RuntimeError("benchmark block failed")

        assert result.delta_mb == pytest.approx(0.0)

    def test_host_path_without_psutil_names_the_extra(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Entering the host-memory block without ``psutil`` raises an ``ImportError`` naming ``rfdetr[visual]``.

        ``measure_memory`` is public through ``rfdetr.export.benchmark``, while ``psutil`` is not a core dependency, so
        a plain install must learn which extra to add instead of hitting a bare ``ModuleNotFoundError``.
        """
        monkeypatch.setitem(sys.modules, "psutil", None)

        with pytest.raises(ImportError) as exc_info:
            with measure_memory():
                pass

        assert "pip install 'rfdetr[visual]'" in str(exc_info.value)

    def test_cuda_reads_device_bytes_in_use_with_synchronization(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """The CUDA path derives bytes-in-use from ``mem_get_info`` and synchronizes before reading.

        Without the sync, an async kernel's allocation may not be visible yet, so a TensorRT or ONNX Runtime CUDA row
        would under-report whatever was still in flight.
        """
        synchronize = Mock()
        monkeypatch.setattr(torch.cuda, "synchronize", synchronize)
        monkeypatch.setattr(torch.cuda, "mem_get_info", Mock(return_value=(26_000_000, 50_000_000)))

        with measure_memory(device="cuda") as result:
            pass

        assert synchronize.call_count >= 2
        assert result.delta_mb == pytest.approx(0.0)

    def test_cuda_delta_is_recorded_when_block_raises(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """The CUDA memory sample is finalized while the original block error propagates.

        Mirrors the host case: a failed engine build should still leave a readable result rather than
        an untouched default.
        """
        monkeypatch.setattr(torch.cuda, "synchronize", Mock())
        monkeypatch.setattr(torch.cuda, "mem_get_info", Mock(return_value=(17_000_000, 30_000_000)))

        with pytest.raises(RuntimeError, match="benchmark block failed"):
            with measure_memory(device="cuda") as result:
                raise RuntimeError("benchmark block failed")

        assert result.delta_mb == pytest.approx(0.0)

    def test_cuda_device_index_reaches_synchronize_and_mem_get_info(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """``"cuda:1"`` takes the device reader and reads and synchronizes GPU 1, not the current device.

        An exact ``== "cuda"`` match used to send ``"cuda:1"`` to the host RSS reader, which never sees device memory; a
        bare ``mem_get_info()`` would read whichever GPU happens to be current.
        """
        device = torch.device("cuda", 1)
        synchronize = Mock()
        mem_get_info = Mock(return_value=(10_000_000, 20_000_000))
        monkeypatch.setattr(torch.cuda, "synchronize", synchronize)
        monkeypatch.setattr(torch.cuda, "mem_get_info", mem_get_info)

        with measure_memory(device="cuda:1"):
            pass

        assert {recorded.args for recorded in mem_get_info.call_args_list} == {(device,)}
        assert {recorded.args for recorded in synchronize.call_args_list} == {(device,)}


class TestResultRow:
    """Check cookbook results-table row construction, including the FPS derivation."""

    def test_fps_scales_by_batch_size(self) -> None:
        """FPS is images-per-second, so it scales linearly with batch size at fixed per-call latency.

        A batch-4 call that takes proportionally longer than batch-1 must still report the same throughput at both rows;
        only multiplying by ``batch`` before dividing by ``mean_ms`` gives that.
        """
        end2end = BenchmarkResult("onnx", mean_ms=20.0, std_ms=1.0)

        row = _result_row("ONNX", batch=4, config="CUDA EP", forward=None, end2end=end2end, memory_mb=12.5)

        assert row["FPS [img/s] (end2end)"] == pytest.approx(200.0)
        assert row == {
            "Format": "ONNX",
            "Batch": 4,
            "Config": "CUDA EP",
            "forward [ms]": "—",
            "end2end [ms]": "20.00 ± 1.00",
            "FPS [img/s] (end2end)": pytest.approx(200.0),
            "Memory [MB]": "12.5",
        }

    def test_zero_mean_latency_reports_infinite_fps_without_raising(self) -> None:
        """A zero-latency scope routes through ``BenchmarkResult.fps`` and reports ``inf``, never raises.

        Regression guard for the pre-fix formula (``batch * 1000 / scope.mean_ms``), which raised ``ZeroDivisionError``
        on a zero-latency row instead of reporting infinite throughput.
        """
        end2end = BenchmarkResult("instant", mean_ms=0.0, std_ms=0.0)

        row = _result_row("ONNX", batch=4, config="CUDA EP", forward=None, end2end=end2end, memory_mb=None)

        assert row["FPS [img/s] (end2end)"] == float("inf")

    def test_prefers_end2end_scope_over_forward_for_fps(self) -> None:
        """When both scopes are given, FPS is derived from ``end2end``, not ``forward``."""
        forward = BenchmarkResult("forward", mean_ms=5.0, std_ms=0.0)
        end2end = BenchmarkResult("end2end", mean_ms=10.0, std_ms=0.0)

        row = _result_row("ONNX", batch=1, config="CPU", forward=forward, end2end=end2end, memory_mb=None)

        assert row["FPS [img/s] (end2end)"] == pytest.approx(100.0)
        assert row["forward [ms]"] == "5.00 ± 0.00"
        assert row["end2end [ms]"] == "10.00 ± 0.00"

    def test_missing_both_scopes_raises(self) -> None:
        """A row needs at least one timing scope to derive FPS from."""
        with pytest.raises(ValueError, match="needs at least one of forward/end2end"):
            _result_row("ONNX", batch=1, config="CPU", forward=None, end2end=None, memory_mb=None)


class TestTileBatch:
    """Check that tiling repeats one preprocessed image along the batch axis."""

    def test_stacks_copies_along_batch_axis(self) -> None:
        """Tiling a ``(1, C, H, W)`` array *batch* times produces a ``(batch, C, H, W)`` array of copies."""
        single = np.arange(12, dtype=np.float32).reshape(1, 3, 2, 2)

        tiled = _tile_batch(single, batch=3)

        assert tiled.shape == (3, 3, 2, 2)
        for i in range(3):
            np.testing.assert_array_equal(tiled[i], single[0])


class TestDecodeBatch:
    """Check that decoding dispatches once per image in the batch."""

    def test_calls_decode_detections_once_per_image_with_matching_rows(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Each image's boxes/logits row is decoded independently, in batch order."""
        decode = Mock()
        monkeypatch.setattr("rfdetr.export._benchmark.decode_detections", decode)
        boxes = np.arange(2 * 4 * 4, dtype=np.float32).reshape(2, 4, 4)
        logits = np.arange(2 * 4 * 3, dtype=np.float32).reshape(2, 4, 3)

        _decode_batch(boxes, logits, image_size=(640, 480), batch=2, threshold=0.5)

        assert decode.call_count == 2
        for i, call_args in enumerate(decode.call_args_list):
            args, kwargs = call_args
            np.testing.assert_array_equal(args[0], boxes[i])
            np.testing.assert_array_equal(args[1], logits[i])
            assert args[2] == (640, 480)
            assert kwargs == {"threshold": 0.5}


class TestArtifactSizeMb:
    """Check on-disk size summation across single files, directories, and multiple paths."""

    def test_single_file_size(self, tmp_path: Path) -> None:
        """A single file's size in bytes converts to megabytes."""
        file_path = tmp_path / "model.onnx"
        file_path.write_bytes(b"0" * 2_000_000)

        assert _artifact_size_mb(file_path) == pytest.approx(2.0)

    def test_directory_size_is_recursive(self, tmp_path: Path) -> None:
        """A directory's size sums every file it contains, including nested subdirectories."""
        bundle = tmp_path / "model.mlpackage"
        (bundle / "nested").mkdir(parents=True)
        (bundle / "top.bin").write_bytes(b"0" * 1_000_000)
        (bundle / "nested" / "weights.bin").write_bytes(b"0" * 500_000)

        assert _artifact_size_mb(bundle) == pytest.approx(1.5)

    def test_multiple_paths_are_summed(self, tmp_path: Path) -> None:
        """A bundle export passed as several paths (e.g. OpenVINO's ``.xml`` + ``.bin``) sums across all of them."""
        xml_path = tmp_path / "model.xml"
        bin_path = tmp_path / "model.bin"
        xml_path.write_bytes(b"0" * 100_000)
        bin_path.write_bytes(b"0" * 900_000)

        assert _artifact_size_mb(xml_path, bin_path) == pytest.approx(1.0)


class TestCpuBrand:
    """Check the macOS ``sysctl`` probe, its platform guard, and every fallback path.

    The cookbooks print this string in their Host cell before any measurement runs, so a raised exception here aborts
    the whole notebook on the first cell that matters. ``sysctl`` exists only on Darwin, and ``check=False`` does not
    suppress the ``FileNotFoundError`` raised when the binary is absent from ``PATH`` — the guard and the ``OSError``
    handler are what keep the x86/ARM Linux and Windows hosts these notebooks claim to support from crashing.
    """

    def test_returns_stripped_brand_string_on_macos(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """On Darwin the probe runs and its trailing newline is stripped from the reported brand.

        This is the only path that yields a real answer; ``sysctl -n`` always terminates its output with a newline,
        which would otherwise land mid-line in the Host cell's printed summary.
        """
        run = Mock(return_value=SimpleNamespace(stdout="Apple M4 Max\n"))
        monkeypatch.setattr("rfdetr.export._benchmark.platform.system", Mock(return_value="Darwin"))
        monkeypatch.setattr("rfdetr.export._benchmark.subprocess.run", run)

        assert cpu_brand() == "Apple M4 Max"

    def test_skips_the_probe_entirely_on_hosts_without_a_known_source(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """A Windows host returns the fallback without ever invoking ``sysctl``.

        Guarding before the call — rather than relying on the ``OSError`` handler — keeps the common non-macOS case free
        of a doomed subprocess spawn, and is what makes the behaviour deterministic on a host that happens to ship an
        unrelated ``sysctl``.
        """
        run = Mock()
        monkeypatch.setattr("rfdetr.export._benchmark.platform.system", Mock(return_value="Windows"))
        monkeypatch.setattr("rfdetr.export._benchmark.subprocess.run", run)

        assert cpu_brand() == "unknown CPU brand"
        run.assert_not_called()

    def test_reads_the_first_model_name_from_proc_cpuinfo_on_linux(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """A Linux host reports the first ``model name`` line of ``/proc/cpuinfo`` without running ``sysctl``."""
        cpuinfo = "processor\t: 0\nmodel name\t: Intel(R) Xeon(R) CPU @ 2.20GHz\nmodel name\t: other\n"
        run = Mock()
        monkeypatch.setattr("rfdetr.export._benchmark.platform.system", Mock(return_value="Linux"))
        monkeypatch.setattr("rfdetr.export._benchmark.subprocess.run", run)
        monkeypatch.setattr("rfdetr.export._benchmark.Path.read_text", Mock(return_value=cpuinfo))

        assert cpu_brand() == "Intel(R) Xeon(R) CPU @ 2.20GHz"
        run.assert_not_called()

    def test_falls_back_when_proc_cpuinfo_has_no_model_name(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """An ARM Linux host lists no ``model name`` and reports the fallback."""
        monkeypatch.setattr("rfdetr.export._benchmark.platform.system", Mock(return_value="Linux"))
        monkeypatch.setattr("rfdetr.export._benchmark.Path.read_text", Mock(return_value="processor\t: 0\n"))

        assert cpu_brand() == "unknown CPU brand"

    def test_falls_back_when_proc_cpuinfo_cannot_be_read(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """An unreadable ``/proc/cpuinfo`` reports the fallback instead of raising."""
        monkeypatch.setattr("rfdetr.export._benchmark.platform.system", Mock(return_value="Linux"))
        monkeypatch.setattr("rfdetr.export._benchmark.Path.read_text", Mock(side_effect=OSError("denied")))

        assert cpu_brand() == "unknown CPU brand"

    def test_falls_back_when_the_sysctl_binary_is_missing(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """A missing ``sysctl`` raises ``FileNotFoundError`` through ``check=False`` and is absorbed.

        Regression guard for the original notebook cells: ``check=False`` only suppresses a non-zero
        exit status, never the failure to spawn at all, so a Darwin host with a trimmed ``PATH``
        crashed the Host cell outright.
        """
        monkeypatch.setattr("rfdetr.export._benchmark.platform.system", Mock(return_value="Darwin"))
        monkeypatch.setattr("rfdetr.export._benchmark.subprocess.run", Mock(side_effect=FileNotFoundError("sysctl")))

        assert cpu_brand() == "unknown CPU brand"

    def test_falls_back_when_the_probe_returns_no_output(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """An empty ``stdout`` reports the fallback rather than a blank brand string.

        ``sysctl -n`` on an unknown key exits non-zero with nothing on stdout; ``check=False`` lets that through as an
        empty string, which would print as an empty pair of parentheses.
        """
        monkeypatch.setattr("rfdetr.export._benchmark.platform.system", Mock(return_value="Darwin"))
        monkeypatch.setattr("rfdetr.export._benchmark.subprocess.run", Mock(return_value=SimpleNamespace(stdout="")))

        assert cpu_brand() == "unknown CPU brand"


class TestVisualizeDetections:
    """Check detection annotation, label sourcing, and optional saving."""

    @pytest.fixture
    def image(self) -> Image.Image:
        """A small solid-color RGB image to annotate."""
        return Image.new("RGB", (64, 48), color=(10, 20, 30))

    @pytest.fixture
    def detections(self) -> sv.Detections:
        """One detection with confidence and class_id set, no ``class_name`` metadata."""
        return sv.Detections(
            xyxy=np.array([[5.0, 5.0, 30.0, 30.0]], dtype=np.float32),
            confidence=np.array([0.9]),
            class_id=np.array([1]),
        )

    def test_annotates_and_displays_valid_detections(
        self, monkeypatch: pytest.MonkeyPatch, image: Image.Image, detections: sv.Detections
    ) -> None:
        """Annotating and displaying valid detections completes without raising."""
        monkeypatch.setattr("rfdetr.export._benchmark.sv.plot_image", Mock())

        visualize_detections(detections, image)

    def test_falls_back_to_coco_classes_for_label_text(
        self, monkeypatch: pytest.MonkeyPatch, image: Image.Image, detections: sv.Detections
    ) -> None:
        """Detections with no ``class_name`` metadata get their label text from ``COCO_CLASSES``."""
        plot_image = Mock()
        monkeypatch.setattr("rfdetr.export._benchmark.sv.plot_image", plot_image)
        label_annotator = Mock(wraps=sv.LabelAnnotator(text_scale=0.6, text_thickness=1, text_padding=4).annotate)
        monkeypatch.setattr(sv.LabelAnnotator, "annotate", lambda self, **kwargs: label_annotator(**kwargs))

        visualize_detections(detections, image)

        expected_label = f"{COCO_CLASSES[1]} 0.90"
        assert label_annotator.call_args.kwargs["labels"] == [expected_label]
        plot_image.assert_called_once()

    @pytest.mark.parametrize("missing", ["class_id", "confidence"])
    def test_missing_labelling_array_raises(self, missing: str, image: Image.Image) -> None:
        """Detections without a ``class_id`` or ``confidence`` array cannot be labeled, so the call is rejected up
        front."""
        arrays = {"confidence": np.array([0.9]), "class_id": np.array([1])}
        del arrays[missing]
        detections = sv.Detections(xyxy=np.array([[5.0, 5.0, 30.0, 30.0]], dtype=np.float32), **arrays)

        with pytest.raises(ValueError) as exc_info:
            visualize_detections(detections, image)

        assert "class_id and detections.confidence" in str(exc_info.value)

    def test_saves_annotated_image_when_save_path_given(
        self,
        monkeypatch: pytest.MonkeyPatch,
        image: Image.Image,
        detections: sv.Detections,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        """When ``save_path`` is given, the annotated image is written to disk and the path is announced."""
        monkeypatch.setattr("rfdetr.export._benchmark.sv.plot_image", Mock())
        save_path = tmp_path / "annotated.png"

        visualize_detections(detections, image, save_path=save_path)

        assert save_path.is_file()
        assert str(save_path) in capsys.readouterr().out


class TestParity:
    """Check the raw-output drift summary against a reference runtime."""

    def test_reports_drift_over_confident_queries_only(self) -> None:
        """A drifting low-score query is excluded; only the confident query's drift is reported."""
        ref_logits = np.array([[3.0, -4.0], [-5.0, -6.0]])
        ref_boxes = np.zeros((2, 4))
        logits = ref_logits + np.array([[0.5, 0.5], [9.0, 9.0]])

        summary = parity(ref_boxes, ref_logits, ref_boxes + 0.01, logits)

        assert summary == "max|Δlogit| 0.5000, max|Δbox| 0.01000 over 1 confident queries"

    def test_flattens_leading_batch_axis(self) -> None:
        """A batch-1 ``(1, Q, D)`` input compares like the ``(Q, D)`` one."""
        ref_logits = np.array([[[3.0, -4.0]]])
        ref_boxes = np.zeros((1, 1, 4))

        assert parity(ref_boxes, ref_logits, ref_boxes, ref_logits) == (
            "max|Δlogit| 0.0000, max|Δbox| 0.00000 over 1 confident queries"
        )

    def test_reports_not_measured_when_no_reference_query_is_confident(self) -> None:
        """An empty or low-confidence image gives a readable summary instead of a ``max()`` of an empty array."""
        ref_logits = np.full((1, 3, 2), -9.0)
        ref_boxes = np.zeros((1, 3, 4))

        summary = parity(ref_boxes, ref_logits, ref_boxes, ref_logits)

        assert summary == "no reference query scores above 0.3; drift not measured over 0 confident queries"


class TestBenchmarkRows:
    """Check the row every runtime cookbook builds for its benchmark table."""

    def test_record_reports_images_per_second_for_the_whole_batch(self) -> None:
        """A batch-4 call of 8 ms is 500 images per second, not 125 calls per second.

        Throughput must compare across batch sizes, so the row scales the per-call rate by the batch.
        """
        rows = BenchmarkRows()

        rows.record("ONNX", BenchmarkConfig("CPU EP", "fp32"), 4, BenchmarkResult("call", 8.0, 0.5), 10.0)

        assert rows[0]["FPS [img/s]"] == pytest.approx(500.0)

    def test_record_keeps_the_config_columns_and_the_size(self) -> None:
        """The runtime, precision and quantization of the config become their own columns next to the size."""
        rows = BenchmarkRows()
        config = BenchmarkConfig("CPU", "INT8", "static NNCF")

        rows.record("OpenVINO", config, 1, BenchmarkResult("call", 2.0, 0.1), 3.0, 41.5)

        row = rows[0]
        actual = (row["Runtime"], row["Precision"], row["Quantization"], row["Size [MB]"])
        expected = ("CPU", "INT8", "static NNCF", 41.5)
        assert actual == expected

    def test_record_leaves_the_size_empty_without_an_artifact(self) -> None:
        """A row measured without an exported artifact has no size."""
        rows = BenchmarkRows()

        rows.record("PyTorch", BenchmarkConfig("eager", "fp32"), 1, BenchmarkResult("call", 2.0, 0.1), 3.0)

        assert rows[0]["Size [MB]"] is None


class TestImPredict:
    """Check the ``inference-models`` call every GPU, CPU and Apple cookbook shares."""

    def test_converts_every_prediction_with_the_threshold_and_rgb_order(self) -> None:
        """Each frame's prediction becomes ``sv.Detections``, and the model gets the threshold and the RGB order.

        The cookbooks pass RGB arrays, so a model left at its BGR default would score every row on swapped channels.
        """
        model = Mock(
            return_value=[Mock(to_supervision=Mock(return_value="a")), Mock(to_supervision=Mock(return_value="b"))]
        )
        frames = [np.zeros((2, 2, 3)), np.zeros((2, 2, 3))]

        detections = im_predict(model, frames, 0.4)

        assert detections == ["a", "b"]
        model.assert_called_once_with(frames, confidence=0.4, input_color_format="rgb")


class TestTimeFolder:
    """Check the folder throughput measurement the export cookbooks share."""

    def test_reports_the_median_pass(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Three passes of 1, 2 and 4 seconds report the 2-second pass: 8 images in 2 seconds is 4 images per second."""
        clock = Mock(side_effect=[0.0, 1.0, 10.0, 12.0, 20.0, 24.0])
        monkeypatch.setattr("rfdetr.export._benchmark.time.perf_counter", clock)
        predictor = Mock(predict=Mock(return_value=[None] * 8))

        img_s = time_folder(predictor, Path("images"), 8, 3)

        assert img_s == pytest.approx(4.0)

    def test_runs_one_warm_up_pass_besides_the_timed_ones(self) -> None:
        """Two timed passes make three ``predict`` calls, because the first pass only warms the predictor up."""
        predictor = Mock(predict=Mock(return_value=[None] * 2))

        time_folder(predictor, Path("images"), 2, 2)

        assert predictor.predict.call_count == 3

    def test_passes_the_folder_and_the_keywords_to_predict(self) -> None:
        """``predict`` gets the folder as a string with the caller's keywords."""
        predictor = Mock(predict=Mock(return_value=[None] * 2))

        time_folder(predictor, Path("images"), 2, 1, threshold=0.3, include_source_image=False)

        predictor.predict.assert_called_with("images", threshold=0.3, include_source_image=False)

    def test_rejects_a_pass_with_the_wrong_number_of_results(self) -> None:
        """A folder that gives 3 results where 4 images are expected means a predictor skipped files, so it stops."""
        predictor = Mock(predict=Mock(return_value=[None] * 3))

        with pytest.raises(ValueError, match="expected 4"):
            time_folder(predictor, Path("images"), 4, 1)


class TestTimePredictCall:
    """Check the per-call timing the TTA cookbooks share."""

    def test_cycles_through_full_batches_of_distinct_images(self) -> None:
        """Four images in batches of two give calls on images 0-1, 2-3 and then 0-1 again."""
        predictor = Mock(predict=Mock(return_value=[]))

        time_predict_call(predictor, [0, 1, 2, 3], 2, label="x", device="cpu", warmup=0, runs=3)

        assert [invocation.args[0] for invocation in predictor.predict.call_args_list] == [[0, 1], [2, 3], [0, 1]]

    def test_never_times_a_trailing_partial_batch(self) -> None:
        """Five images in batches of two leave image 4 out, because a call of one image would time a different shape."""
        predictor = Mock(predict=Mock(return_value=[]))

        time_predict_call(predictor, [0, 1, 2, 3, 4], 2, label="x", device="cpu", warmup=0, runs=4)

        assert [invocation.args[0] for invocation in predictor.predict.call_args_list] == [
            [0, 1],
            [2, 3],
            [0, 1],
            [2, 3],
        ]

    def test_passes_the_keywords_to_every_predict_call(self) -> None:
        """Warm-up and timed calls all get the caller's prediction keywords."""
        predictor = Mock(predict=Mock(return_value=[]))

        time_predict_call(predictor, [0, 1], 1, label="x", device="cpu", warmup=1, runs=2, threshold=0.5, tta=None)

        assert predictor.predict.call_count == 3
        assert all(
            invocation.kwargs == {"threshold": 0.5, "tta": None} for invocation in predictor.predict.call_args_list
        )

    def test_returns_the_median_and_the_95th_percentile_of_the_calls(self, mocker: MockerFixture) -> None:
        """The row is the median and 95th percentile of the timed calls, named for the notebook tables."""
        measured = BenchmarkResult("x", 2.0, 1.0, (1.0, 2.0, 3.0))
        timer = mocker.patch("rfdetr.export._benchmark.measure_latency", return_value=measured)

        timing = time_predict_call(Mock(), [0, 1], 1, label="arm B=1", device="cpu", warmup=4, runs=7)

        assert timing == {"call_ms": measured.median_ms, "call_p95_ms": measured.p95_ms}
        assert timer.call_args.kwargs == {"label": "arm B=1", "device": "cpu", "warmup": 4, "runs": 7}

    @pytest.mark.parametrize("batch_size", [0, 3])
    def test_rejects_a_batch_the_pool_cannot_fill(self, batch_size: int) -> None:
        """An empty batch or a pool shorter than one batch stops the timing before any call."""
        predictor = Mock()

        with pytest.raises(ValueError, match="full batch"):
            time_predict_call(predictor, [0, 1], batch_size, label="x", device="cpu", warmup=0, runs=1)

        predictor.predict.assert_not_called()


class TestExportCached:
    """Check the artifact cache the accuracy and latency cookbooks share."""

    def test_exports_into_the_directory_when_it_holds_no_artifact(self, tmp_path: Path) -> None:
        """An empty cache directory runs the export once with the caller's keywords and returns its artifact."""
        artifact = tmp_path / "onnx" / "model.onnx"
        model = Mock(export=Mock(return_value=artifact))

        result = export_cached(model, tmp_path / "onnx", "*.onnx", format="onnx", batch_size=1)

        assert result == artifact
        model.export.assert_called_once_with(output_dir=str(tmp_path / "onnx"), format="onnx", batch_size=1)

    def test_reuses_the_artifact_that_is_already_cached(self, tmp_path: Path) -> None:
        """A directory that already holds the artifact returns it without exporting again."""
        cached = tmp_path / "trt" / "model.trt"
        cached.parent.mkdir()
        cached.touch()
        model = Mock()

        result = export_cached(model, tmp_path / "trt", "*.trt")

        assert result == cached
        model.export.assert_not_called()

    def test_rejects_a_directory_with_two_matches(self, tmp_path: Path) -> None:
        """Two matching artifacts leave no way to tell which configuration is cached, so the call stops."""
        for name in ("a.trt", "b.trt"):
            (tmp_path / name).touch()

        with pytest.raises(ValueError, match="Ambiguous artifact cache"):
            export_cached(Mock(), tmp_path, "*.trt")

    def test_rejects_an_export_that_does_not_match_the_pattern(self, tmp_path: Path) -> None:
        """An INT8 pattern must not accept the FP16 file the export wrote, so the precision cannot be mixed up."""
        model = Mock(export=Mock(return_value=tmp_path / "model.trt"))

        with pytest.raises(ValueError, match="does not match"):
            export_cached(model, tmp_path, "*_int8.trt")


def _killed_rewrite(path: Path, *args: Any, **kwargs: Any) -> None:
    """Stand in for ``Path.write_text`` in a kernel killed mid-write: truncate ``path``, then stop before writing.

    Args:
        path: The file being rewritten.
        args: The text and any other positional arguments of ``write_text``, ignored.
        kwargs: The keyword arguments of ``write_text``, ignored.

    Raises:
        KeyboardInterrupt: Always, after the truncation.

    Examples:
        >>> import tempfile
        >>> with tempfile.TemporaryDirectory() as folder:
        ...     path = Path(folder) / "rows.jsonl"
        ...     _ = path.write_text("row\\n")
        ...     with suppress(KeyboardInterrupt):
        ...         _killed_rewrite(path, "new\\n")
        ...     path.read_text()
        ''
    """
    path.open("w").close()
    raise KeyboardInterrupt


class TestLatencyCookbook:
    """Check the latency notebook's cache and result identity against real input changes."""

    @staticmethod
    def _cell(cell_id: str) -> str:
        """Read the code of a named notebook cell."""
        notebook = Path(__file__).resolve().parents[3] / "docs/cookbooks/measure-latency.ipynb"
        cells = json.loads(notebook.read_text())["cells"]
        return "".join(next(cell for cell in cells if cell.get("id") == cell_id)["source"])

    def test_cache_signature_changes_with_calibration_and_weights(self, tmp_path: Path) -> None:
        """Changing calibration pixels or model weights cannot reuse an old cache key."""
        package = tmp_path / "package"
        package.mkdir()
        source = package / "__init__.py"
        source.write_text("value = 1")
        calibration = tmp_path / "calibration"
        calibration.mkdir()
        image = calibration / "sample.jpg"
        image.write_bytes(b"first")
        module = torch.nn.Linear(2, 1)
        model = SimpleNamespace(model=SimpleNamespace(model=module))
        package_module = SimpleNamespace(__file__=str(source))
        scope = {
            "RFDETR": object,
            "hashlib": hashlib,
            "json": json,
            "Path": Path,
            "torch": torch,
            "rfdetr": package_module,
            "rfdetr_plus": package_module,
            "provenance": {"torch_version": "test"},
            "NUM_CALIB": 1,
            "NUM_WARMUP": 50,
            "CALIBRATION_DIR": calibration,
            "EXPORTS": {"onnx": ("*.onnx", {})},
        }
        tree = ast.parse(self._cell("6d35247d"))
        definition = next(node for node in tree.body if isinstance(node, ast.FunctionDef))
        exec(compile(ast.Module(body=[definition], type_ignores=[]), "latency notebook", "exec"), scope)
        fingerprint = scope["artifact_signature"]
        before = fingerprint(model)
        image.write_bytes(b"second")
        after_calibration = fingerprint(model)
        module.weight.data.add_(1)

        assert before != after_calibration
        assert after_calibration != fingerprint(model)

    def test_cache_signature_ignores_runtime_options(self, tmp_path: Path) -> None:
        """A predictor option such as OpenVINO hyper-threading keeps the cached exports, which do not depend on it."""
        source = tmp_path / "__init__.py"
        source.write_text("value = 1")
        package_module = SimpleNamespace(__file__=str(source))
        model = SimpleNamespace(model=SimpleNamespace(model=torch.nn.Linear(2, 1)))
        scope = {
            "RFDETR": object,
            "hashlib": hashlib,
            "json": json,
            "Path": Path,
            "torch": torch,
            "rfdetr": package_module,
            "rfdetr_plus": package_module,
            "provenance": {"torch_version": "test", "runtime_options": '{"openvino": {"num_threads": 8}}'},
            "NUM_CALIB": 1,
            "NUM_WARMUP": 50,
            "CALIBRATION_DIR": tmp_path / "missing",
            "EXPORTS": {"onnx": ("*.onnx", {})},
        }
        tree = ast.parse(self._cell("6d35247d"))
        definition = next(node for node in tree.body if isinstance(node, ast.FunctionDef))
        exec(compile(ast.Module(body=[definition], type_ignores=[]), "latency notebook", "exec"), scope)
        before = scope["artifact_signature"](model)
        scope["provenance"] = {**scope["provenance"], "runtime_options": '{"openvino": {"num_threads": 4}}'}

        assert scope["artifact_signature"](model) == before

    def test_resume_identity_changes_with_runtime_version(self) -> None:
        """A runtime upgrade cannot reuse a measurement attributed to an older version."""
        scope = {"Any": Any, "provenance": {"torch_version": "old"}}
        exec(self._cell("2661e6d5"), scope)
        key = scope["resume_key"]
        row = {"model": "m", "config": "c", "artifact_signature": "a", "torch_version": "old"}
        assert key(row) != key({**row, "torch_version": "new"})

    @staticmethod
    def _resume_key(**settings: Any) -> tuple[Any, ...]:
        """Run the provenance and resume cells on a stub host and return the resume key of one measurement.

        Args:
            settings: Notebook globals to override, such as ``HARDWARE``, ``cpu`` or ``RUNTIME_OPTIONS``.

        Returns:
            The key the notebook would store for model ``m``, configuration ``c`` and signature ``a``.

        Examples:
            >>> TestLatencyCookbook._resume_key()[:3]
            ('m', 'c', 'a')
        """
        packages = ("rfdetr-plus", "tensorrt", "coremltools", "onnxruntime", "openvino", "nncf", "psutil")
        metadata = SimpleNamespace(
            distributions=lambda: [SimpleNamespace(metadata={"Name": name}, version="1.0") for name in packages],
            distribution=lambda name: SimpleNamespace(read_text=lambda file_name: None),
            version=lambda name: "1.0",
        )
        scope = {
            "Any": Any,
            "json": json,
            "importlib": SimpleNamespace(metadata=metadata),
            "torch": SimpleNamespace(__version__="2.0", cuda=SimpleNamespace(get_device_name=lambda: "Test GPU")),
            "HARDWARE": "cpu",
            "cpu": "Test CPU",
            "CPU_THREADS": 8,
            "NUM_IMAGES": 2,
            "RUNTIME_OPTIONS": {},
            "image_digest": hashlib.sha256(b"images"),
            **settings,
        }
        with redirect_stdout(io.StringIO()):
            exec(TestLatencyCookbook._cell("fd3b27ca"), scope)
        exec(TestLatencyCookbook._cell("2661e6d5"), scope)
        return scope["resume_key"]({**scope["provenance"], "model": "m", "config": "c", "artifact_signature": "a"})

    def test_resume_identity_changes_with_openvino_runtime_options(self) -> None:
        """Turning OpenVINO hyper-threading off cannot reuse a CPU measurement taken with it on."""
        options = {"openvino": {"num_threads": 8, "config": {"ENABLE_HYPER_THREADING": True}}}
        changed = {"openvino": {"num_threads": 8, "config": {"ENABLE_HYPER_THREADING": False}}}
        assert self._resume_key(RUNTIME_OPTIONS=options) != self._resume_key(RUNTIME_OPTIONS=changed)

    def test_resume_identity_changes_with_cuda_host_cpu(self) -> None:
        """The same GPU model in a host with another CPU cannot reuse an end-to-end CUDA measurement."""
        assert self._resume_key(HARDWARE="cuda", cpu="Host A") != self._resume_key(HARDWARE="cuda", cpu="Host B")

    @staticmethod
    def _load_saved(results: Path, cpu: str = "Test CPU") -> dict[str, Any]:
        """Run the cell that repairs and loads ``results`` on a host whose CPU is ``cpu``.

        Args:
            results: The ``results.jsonl`` file to load; its folder stands in for the work directory.
            cpu: The host CPU name the notebook read from ``cpu_brand``.

        Returns:
            The notebook globals after the cell, with ``rows`` and ``completed`` keyed by each row's ``model``.

        Examples:
            >>> import tempfile
            >>> with tempfile.TemporaryDirectory() as folder:
            ...     results = Path(folder) / "results.jsonl"
            ...     _ = results.write_text('{"model": "a"}\\n', encoding="utf-8")
            ...     sorted(TestLatencyCookbook._load_saved(results)["completed"])
            ['a']
        """
        scope = {
            "json": json,
            "WORK_DIR": results.parent,
            "RESULTS_PATH": results,
            "resume_key": lambda row: row["model"],
            "cpu": cpu,
            "_UNKNOWN_CPU_BRAND": _UNKNOWN_CPU_BRAND,
        }
        with redirect_stdout(io.StringIO()):
            exec(TestLatencyCookbook._cell("fb5adc5e"), scope)
        return scope

    def test_saved_rows_resume_unchanged(self, tmp_path: Path) -> None:
        """A results file whose rows all end with a newline loads every row and is left as it was."""
        results = tmp_path / "results.jsonl"
        text = '{"model": "a"}\n{"model": "b"}\n'
        results.write_text(text, encoding="utf-8")
        assert self._load_saved(results)["completed"] == {"a", "b"}
        assert results.read_text(encoding="utf-8") == text

    def test_unfinished_last_row_is_dropped_before_resume(self, tmp_path: Path) -> None:
        """A last row cut short by a killed kernel is removed from the file, and the complete rows still resume."""
        results = tmp_path / "results.jsonl"
        results.write_text('{"model": "a"}\n{"model": "b"}\n{"mod', encoding="utf-8")
        assert self._load_saved(results)["completed"] == {"a", "b"}
        assert results.read_text(encoding="utf-8") == '{"model": "a"}\n{"model": "b"}\n'

    def test_complete_last_row_without_newline_is_kept(self, tmp_path: Path) -> None:
        """A whole last row whose newline was never written resumes, and the file gets the newline it lacked."""
        results = tmp_path / "results.jsonl"
        results.write_text('{"model": "a"}\n{"model": "b"}', encoding="utf-8")
        assert self._load_saved(results)["completed"] == {"a", "b"}
        assert results.read_text(encoding="utf-8") == '{"model": "a"}\n{"model": "b"}\n'

    def test_interrupted_repair_keeps_complete_rows(self, tmp_path: Path, mocker: MockerFixture) -> None:
        """A repair stopped part way, here by a kernel killed while rewriting, still leaves every complete row on
        disk."""
        results = tmp_path / "results.jsonl"
        results.write_text('{"model": "a"}\n{"model": "b"}\n{"mod', encoding="utf-8")
        mocker.patch.object(Path, "write_text", _killed_rewrite)
        with suppress(KeyboardInterrupt):
            self._load_saved(results)
        assert results.read_text(encoding="utf-8").startswith('{"model": "a"}\n{"model": "b"}\n')

    def test_unknown_host_cpu_resumes_no_saved_row(self, tmp_path: Path) -> None:
        """A CUDA host that does not name its CPU cannot tell its rows from another host's, so it resumes none."""
        results = tmp_path / "results.jsonl"
        results.write_text('{"model": "a"}\n', encoding="utf-8")
        assert self._load_saved(results, cpu=_UNKNOWN_CPU_BRAND)["completed"] == set()

    def test_graph_configuration_keeps_precision(self) -> None:
        """Graph replay retains the underlying TensorRT precision in the output table."""
        import pandas as pd

        scope = {"current": pd.DataFrame({"config": ["tensorrt-fp16-graph", "onnx-int8"]})}
        exec(self._cell("e850c981"), scope)
        assert scope["current"]["precision"].tolist() == ["fp16", "int8"]
        assert scope["current"]["engine"].tolist() == ["tensorrt-graph", "onnx"]


#: Provenance of one accuracy-cookbook run with every field the notebook records, for the resume tests.
_COCO_PROVENANCE = {
    "rfdetr_version": "1.0",
    "commit": None,
    "torch_version": "2.0",
    "faster_coco_eval_version": "1.0",
    "rfdetr_plus_version": "1.0",
    "tensorrt_version": "10.0",
    "onnxruntime_version": "1.20",
    "device": "cuda: Test GPU",
    "annotation_sha256": {"instances_val2017.json": "a", "person_keypoints_val2017.json": "b"},
}


class TestCocoAccuracyCookbook:
    """Check that the accuracy notebook invalidates scores and exports on package upgrades."""

    @staticmethod
    def _cells() -> dict[str, str]:
        """Read the notebook cells that define cache and resume behavior."""
        notebook = Path(__file__).resolve().parents[3] / "docs/cookbooks/coco-accuracy.ipynb"
        return {cell.get("id"): "".join(cell["source"]) for cell in json.loads(notebook.read_text())["cells"]}

    @classmethod
    def _settings(cls) -> dict[str, Any]:
        """Run the notebook's settings cell and return the names it defines.

        Returns:
            The notebook globals after the settings cell, such as ``ARMS`` and ``ONNXRUNTIME_ARMS``.

        Examples:
            >>> TestCocoAccuracyCookbook._settings()["ONNXRUNTIME_ARMS"]
            ('tensorrt-int8', 'onnx-compact')
        """
        scope: dict[str, Any] = {"Path": Path}
        exec(cls._cells()["cdab3796"], scope)
        return scope

    @classmethod
    def _pending(cls, saved: dict[str, Any], current: dict[str, Any]) -> list[tuple[str, str]]:
        """Return the runs the notebook scores again when every run was saved under ``saved`` and the host has
        ``current``.

        The runs are Nano and the Plus model Atto on every arm of the notebook; ``onnx-compact`` exists for Atto only.

        Args:
            saved: Provenance recorded with every saved row.
            current: Provenance of this session.

        Returns:
            The model and arm pairs still to score, in the order the notebook scores them.

        Examples:
            >>> TestCocoAccuracyCookbook._pending(_COCO_PROVENANCE, _COCO_PROVENANCE)
            []
        """
        cells = cls._cells()
        scope = {**cls._settings(), "Any": Any, "MODELS": ("RFDETRNano", "RFDETRAtto"), "provenance": current}
        exec(cells["a357d2ad"], scope)
        scope["completed"] = set()
        with redirect_stdout(io.StringIO()):
            exec(cells["c3a07f58"], scope)
            scope["completed"] = {
                scope["resume_key"]({**saved, "model": name, "arm": arm}) for name, arm in scope["pairs"]
            }
            exec(cells["c3a07f58"], scope)
        return scope["pending"]

    def test_tensorrt_upgrade_rescores_only_tensorrt_arms(self) -> None:
        """A TensorRT upgrade scores both TensorRT engines again and keeps the PyTorch and compact ONNX scores."""
        current = {**_COCO_PROVENANCE, "tensorrt_version": "11.0"}
        assert self._pending(_COCO_PROVENANCE, current) == [
            ("RFDETRNano", "tensorrt-fp16"),
            ("RFDETRNano", "tensorrt-int8"),
            ("RFDETRAtto", "tensorrt-fp16"),
            ("RFDETRAtto", "tensorrt-int8"),
        ]

    def test_onnxruntime_upgrade_rescores_only_onnxruntime_arms(self) -> None:
        """An ONNX Runtime upgrade scores the INT8 engines and the compact ONNX file again and keeps the other
        scores."""
        current = {**_COCO_PROVENANCE, "onnxruntime_version": "1.21"}
        assert self._pending(_COCO_PROVENANCE, current) == [
            ("RFDETRNano", "tensorrt-int8"),
            ("RFDETRAtto", "tensorrt-int8"),
            ("RFDETRAtto", "onnx-compact"),
        ]

    def test_rows_without_onnxruntime_version_rescore_only_onnxruntime_arms(self) -> None:
        """Rows saved before the ONNX Runtime version was recorded miss for the arms that use it and resume
        otherwise."""
        saved = {field: value for field, value in _COCO_PROVENANCE.items() if field != "onnxruntime_version"}
        assert self._pending(saved, _COCO_PROVENANCE) == [
            ("RFDETRNano", "tensorrt-int8"),
            ("RFDETRAtto", "tensorrt-int8"),
            ("RFDETRAtto", "onnx-compact"),
        ]

    def test_annotation_change_rescores_every_run(self) -> None:
        """A changed annotation file scores every model and arm again."""
        hashes = {**_COCO_PROVENANCE["annotation_sha256"], "instances_val2017.json": "changed"}
        current = {**_COCO_PROVENANCE, "annotation_sha256": hashes}
        assert self._pending(_COCO_PROVENANCE, current) == [
            ("RFDETRNano", "pytorch-fp32"),
            ("RFDETRNano", "tensorrt-fp16"),
            ("RFDETRNano", "tensorrt-int8"),
            ("RFDETRAtto", "pytorch-fp32"),
            ("RFDETRAtto", "tensorrt-fp16"),
            ("RFDETRAtto", "tensorrt-int8"),
            ("RFDETRAtto", "onnx-compact"),
        ]

    def test_annotation_hash_order_resumes_every_run(self) -> None:
        """The same annotation hashes listed in the other order resume every saved score."""
        reordered = dict(reversed(list(_COCO_PROVENANCE["annotation_sha256"].items())))
        current = {**_COCO_PROVENANCE, "annotation_sha256": reordered}
        assert self._pending(_COCO_PROVENANCE, current) == []

    def test_plus_upgrade_rescores_only_plus_models(self) -> None:
        """A Plus upgrade keeps core scores and rescores Plus while unchanged versions resume."""
        cells = self._cells()
        provenance = {"rfdetr_version": "1.0", "commit": None, "rfdetr_plus_version": "1.0", "device": "cpu"}
        scope = {
            **self._settings(),
            "Any": Any,
            "PLUS_MODELS": ("RFDETRAtto",),
            "COMPACT_MODELS": (),
            "MODELS": ("RFDETRNano", "RFDETRAtto"),
            "ARMS": ("pytorch-fp32",),
            "provenance": provenance,
        }
        exec(cells["a357d2ad"], scope)
        scope["completed"] = {
            scope["resume_key"]({**provenance, "model": name, "arm": "pytorch-fp32"}) for name in scope["MODELS"]
        }
        exec(cells["c3a07f58"], scope)
        assert scope["pending"] == []

        provenance["rfdetr_plus_version"] = "2.0"
        exec(cells["c3a07f58"], scope)
        assert scope["pending"] == [("RFDETRAtto", "pytorch-fp32")]

    @pytest.mark.parametrize(
        ("cell_id", "builder", "arm", "pattern", "runtime_suffix"),
        [
            pytest.param("04ce324a", "build_tensorrt_fp16", "tensorrt-fp16", "*.trt", "", id="fp16"),
            pytest.param("07bea927", "build_tensorrt_int8", "tensorrt-int8", "*_int8.trt", "-ort-1.20", id="int8"),
            pytest.param("f87f65be", "build_onnx_compact", "onnx-compact", "*.onnx", "-ort-1.20", id="onnx"),
        ],
    )
    def test_export_cache_tracks_package_versions(
        self,
        tmp_path: Path,
        mocker: MockerFixture,
        cell_id: str,
        builder: str,
        arm: str,
        pattern: str,
        runtime_suffix: str,
    ) -> None:
        """Each builder ignores legacy exports and invalidates caches when the relevant package changes."""
        cells = self._cells()
        provenance = {
            "rfdetr_version": "1.0",
            "commit": "a" * 40,
            "rfdetr_plus_version": "1.0",
            "onnxruntime_version": "1.20",
        }
        model_name = "RFDETRAtto"
        legacy = tmp_path / model_name / arm / pattern.replace("*", "legacy")
        legacy.parent.mkdir(parents=True)
        legacy.touch()
        export = mocker.Mock(side_effect=lambda model, directory, glob, **kwargs: directory / glob.replace("*", "new"))
        compact_export = mocker.Mock(side_effect=lambda directory: directory / "new.onnx")
        scope = {
            **self._settings(),
            "Path": Path,
            "RFDETR": object,
            "RFDETRInference": lambda path, **kwargs: path,
            "PLUS_MODELS": (model_name,),
            "ENGINE_DIR": tmp_path,
            "provenance": provenance,
            "export_cached": export,
            "CALIBRATION_DIR": tmp_path,
            "N_CALIB": 2,
            "rfdetr": SimpleNamespace(RFDETRAtto=lambda **kwargs: SimpleNamespace(export_cpu_onnx=compact_export)),
        }
        exec(cells["artifact-dir"], scope)
        exec(cells[cell_id], scope)
        original = scope[builder](None, model_name)
        assert original != legacy
        versions = "rfdetr-1.0-" + "a" * 12 + "-plus-1.0" + runtime_suffix
        assert original.parent == tmp_path / model_name / versions / arm

        provenance["rfdetr_plus_version"] = "2.0"
        plus_upgrade = scope[builder](None, model_name)
        assert plus_upgrade != original
        provenance["rfdetr_version"] = "2.0"
        package_upgrade = scope[builder](None, model_name)
        assert package_upgrade != plus_upgrade
        provenance["commit"] = "b" * 40
        assert scope[builder](None, model_name) != package_upgrade

        core_before = scope["artifact_dir"]("RFDETRNano", arm)
        provenance["rfdetr_plus_version"] = "3.0"
        assert scope["artifact_dir"]("RFDETRNano", arm) == core_before

    @pytest.mark.parametrize(
        ("arm", "moves"), [("tensorrt-fp16", False), ("tensorrt-int8", True), ("onnx-compact", True)]
    )
    def test_onnxruntime_upgrade_moves_only_onnxruntime_exports(self, arm: str, moves: bool) -> None:
        """An ONNX Runtime upgrade exports the INT8 engine and the compact ONNX file again and keeps the FP16 engine."""
        scope = {**self._settings(), "ENGINE_DIR": Path("engines"), "provenance": {**_COCO_PROVENANCE}}
        exec(self._cells()["artifact-dir"], scope)
        before = scope["artifact_dir"]("RFDETRAtto", arm)
        scope["provenance"]["onnxruntime_version"] = "1.21"
        assert (scope["artifact_dir"]("RFDETRAtto", arm) != before) is moves


#: The TTA cookbooks, each with the cell that sets up its experiment and the cell that saves a result row.
_TTA_NOTEBOOKS = [
    pytest.param(
        "tta-latency-accuracy.ipynb",
        "33b0902fd34d4ace834912fa1002cf8e",
        "f5a1fa73e5044315a093ec459c9be902",
        id="latency-accuracy",
    ),
    pytest.param(
        "tta-ablation-study.ipynb",
        "28d3efd5258a48a79c179ea5c6759f01",
        "0e382214b5f147d187d36a2058b9c724",
        id="ablation-study",
    ),
]


class TestTtaCookbookResults:
    """Check that kernels saving rows of the same TTA experiment keep each other's rows."""

    @staticmethod
    def _kernel(notebook: str, setup_cell: str, record_cell: str, results: Path) -> dict[str, Any]:
        """Run a TTA notebook's ``record`` cell as one kernel does after it loaded ``results`` while it was empty.

        The row key and the lock come from the notebook itself: ``KEY`` from its setup cell and ``FileLock`` from its
        imports, so a cell that uses either without defining or importing it fails here.

        Args:
            notebook: File name of the cookbook in ``docs/cookbooks``.
            setup_cell: Id of the cell that defines ``KEY``.
            record_cell: Id of the cell that defines ``record``.
            results: The shared ``results.jsonl`` file.

        Returns:
            The kernel's globals, with its own ``saved_rows``, ``done`` and ``record``.

        Examples:
            >>> import tempfile
            >>> with tempfile.TemporaryDirectory() as folder:
            ...     kernel = TestTtaCookbookResults._kernel(
            ...         "tta-latency-accuracy.ipynb",
            ...         "33b0902fd34d4ace834912fa1002cf8e",
            ...         "f5a1fa73e5044315a093ec459c9be902",
            ...         Path(folder) / "results.jsonl",
            ...     )
            ...     kernel["KEY"][0]
            'kind'
        """
        notebook_path = Path(__file__).resolve().parents[3] / "docs/cookbooks" / notebook
        cells = json.loads(notebook_path.read_text(encoding="utf-8"))["cells"]
        sources = {cell.get("id"): "".join(cell["source"]) for cell in cells}
        # The imports cell starts with IPython magics, which are not Python.
        import_lines = sources["72eea5119410473aa328ad9291626812"].splitlines()
        imports = [
            node
            for node in ast.parse("\n".join(line for line in import_lines if not line.startswith("%"))).body
            if isinstance(node, ast.ImportFrom) and node.module == "filelock"
        ]
        key = [
            node
            for node in ast.parse(sources[setup_cell]).body
            if isinstance(node, ast.Assign) and any(getattr(target, "id", None) == "KEY" for target in node.targets)
        ]
        scope = {
            "json": json,
            "Arm": object,
            "experiment_id": "experiment",
            "provenance": {},
            "RESULTS_PATH": results,
            "saved_rows": [],
            "done": set(),
        }
        exec(compile(ast.Module(body=[*imports, *key], type_ignores=[]), notebook, "exec"), scope)
        exec(sources[record_cell], scope)
        return scope

    @pytest.mark.parametrize(("notebook", "setup_cell", "record_cell"), _TTA_NOTEBOOKS)
    def test_second_kernel_keeps_rows_first_kernel_saved(
        self, notebook: str, setup_cell: str, record_cell: str, tmp_path: Path
    ) -> None:
        """Two kernels that loaded the experiment before either saved a row leave both rows in the results file."""
        results = tmp_path / "results.jsonl"
        first = self._kernel(notebook, setup_cell, record_cell, results)
        second = self._kernel(notebook, setup_cell, record_cell, results)
        arm = SimpleNamespace(recipe="shift", name="plain", views=1, antialias=False)
        first["record"]("accuracy", "RFDETRNano", arm, box_ap=0.5)
        second["record"]("accuracy", "RFDETRSmall", arm, box_ap=0.6)
        saved = [json.loads(line) for line in results.read_text(encoding="utf-8").splitlines()]
        assert [row["model"] for row in saved] == ["RFDETRNano", "RFDETRSmall"]


class TestCookbookCocoFileNames:
    """Check that the cookbooks refuse a COCO annotation ``file_name`` that would leave its image directory."""

    @pytest.mark.parametrize("absolute", [False, True])
    @pytest.mark.parametrize(
        ("notebook", "import_cell", "cell", "settings", "poisoned_annotations"),
        [
            pytest.param(
                "coco-accuracy.ipynb",
                "da88bda6",
                "d2d9c1b4",
                {"N_CALIB": 2},
                "instances_train2017.json",
                id="accuracy-calibration",
            ),
            pytest.param(
                "measure-latency.ipynb",
                "a51b415b",
                "b788e27d",
                {"NUM_CALIB": 2, "CONFIGS": ("onnx-int8",)},
                "instances_train2017.json",
                id="latency-calibration",
            ),
            pytest.param(
                "export-cuda.ipynb",
                "c48339eb",
                "c48339eb",
                {"BENCH_CALIBRATION": "train2017", "BENCH_AP_IMAGES": 2, "N_CALIB": 1},
                "instances_val2017.json",
                id="cuda-scored-images",
            ),
            pytest.param(
                "export-cuda.ipynb",
                "c48339eb",
                "c48339eb",
                {"BENCH_CALIBRATION": "train2017", "BENCH_AP_IMAGES": 0, "N_CALIB": 2},
                "instances_train2017.json",
                id="cuda-train2017-calibration",
            ),
            pytest.param(
                "export-cuda.ipynb",
                "c48339eb",
                "c48339eb",
                {"BENCH_CALIBRATION": "val2017", "BENCH_AP_IMAGES": 0, "N_CALIB": 2},
                "instances_val2017.json",
                id="cuda-val2017-calibration",
            ),
        ],
    )
    def test_escaping_file_name_is_refused_before_its_download(
        self,
        notebook: str,
        import_cell: str,
        cell: str,
        settings: dict[str, Any],
        poisoned_annotations: str,
        absolute: bool,
        tmp_path: Path,
        mocker: MockerFixture,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A relative ``../`` or absolute annotation file name stops the download cell before anything is fetched."""
        download = mocker.patch("rfdetr.export._benchmark._download")
        monkeypatch.setitem(sys.modules, "tensorrt", SimpleNamespace(__version__="test"))
        poisoned = str(tmp_path / "escaped.jpg") if absolute else "../../escaped.jpg"
        annotations_dir = tmp_path / "coco" / "annotations"
        annotations_dir.mkdir(parents=True)
        for name in ("instances_train2017.json", "instances_val2017.json", "person_keypoints_val2017.json"):
            images = [{"id": 1, "file_name": "000000000001.jpg"}]
            images.append({"id": 2, "file_name": poisoned if name == poisoned_annotations else "000000000002.jpg"})
            (annotations_dir / name).write_text(json.dumps({"images": images}))
        notebook_path = Path(__file__).resolve().parents[3] / "docs/cookbooks" / notebook
        cells = json.loads(notebook_path.read_text(encoding="utf-8"))["cells"]
        sources = {entry.get("id"): "".join(entry["source"]) for entry in cells}
        scope = {
            "json": json,
            "COCO_ROOT": tmp_path / "coco",
            "WORK_DIR": tmp_path / "work",
            "EXPORT_DIR": tmp_path / "export",
            "BENCH_MODELS": ("Detection Nano",),
            "ort": SimpleNamespace(__version__="test"),
            **settings,
        }
        # The guard must come from the notebook's own imports, so a cell that uses it without importing it fails here.
        imports = [
            node
            for node in ast.parse(sources[import_cell]).body
            if isinstance(node, ast.ImportFrom) and node.module in ("rfdetr.export._benchmark", "urllib.parse")
        ]
        exec(compile(ast.Module(body=imports, type_ignores=[]), notebook, "exec"), scope)

        with pytest.raises(ValueError, match="Refusing COCO image file name"):
            exec(sources[cell], scope)

        assert all(Path(call_args.args[1]).name != "escaped.jpg" for call_args in download.call_args_list)


_CUDA_COOKBOOK = Path(__file__).resolve().parents[3] / "docs/cookbooks/export-cuda.ipynb"
#: Section 6 cells that build and time the managed `inference-models` TensorRT engines.
_MANAGED_ENGINE_CELLS = ("ad466743", "627feba1", "1d1b1c14")
#: The `map_results` keys of the `rfdetr` rows, which the GPU-only cells of Sections 4 to 7 would score.
_RFDETR_MAP_KEYS = (
    "PyTorch predict() fp32",
    "PyTorch inference() fp16+JIT",
    "ONNX CUDA EP",
    "TensorRT (raw .trt engine) RFDETRInference, fp16",
)
_MANAGED_ROWS = {("TensorRT", "inference-models", "auto"), ("TensorRT", "inference-models", "fp32")}
_RAW_ENGINE_ROW = ("TensorRT", ".trt engine", "fp16")


def _with_settings(source: str, settings: dict[str, Any]) -> CodeType:
    r"""Compile a notebook cell with some top-level settings set to new values, the way a reader edits them.

    Every line the cell derives from a setting still runs, so a test exercises the cell's own checks.

    Args:
        source: Code of one notebook cell.
        settings: New literal value by setting name.

    Returns:
        The compiled cell.

    Raises:
        KeyError: If the cell does not assign one of the settings at its top level, so a test would run on its default.

    Examples:
        >>> scope = {}
        >>> exec(_with_settings('SIZE = "small"\nMODEL_ID = f"rfdetr-{SIZE}"', {"SIZE": "atto"}), scope)
        >>> scope["MODEL_ID"]
        'rfdetr-atto'
    """
    tree = ast.parse(source)
    missing = set(settings)
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            if name in settings:
                node.value = ast.Constant(settings[name])
                missing.discard(name)
    if missing:
        raise KeyError(f"The cell assigns no {sorted(missing)} at its top level.")
    return compile(ast.fix_missing_locations(tree), "export-cuda notebook", "exec")


class TestCudaCookbook:
    """Run the CUDA cookbook's setup, managed-engine, scoring and table cells on the CPU with the GPU work stubbed."""

    @staticmethod
    def _cells() -> dict[str, str]:
        """Read the code of every cell by its id."""
        cells = json.loads(_CUDA_COOKBOOK.read_text(encoding="utf-8"))["cells"]
        return {cell.get("id"): "".join(cell["source"]) for cell in cells}

    @classmethod
    def _run_settings(
        cls, settings: dict[str, Any], mocker: MockerFixture, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> dict[str, Any]:
        """Run the Section 2 setup cell on a pretend CUDA host with the given reader settings and return its
        namespace."""
        mocker.patch("torch.cuda.is_available", return_value=True)
        mocker.patch("torch.cuda.get_device_name", return_value="test GPU")
        # The cell creates its export folder in the working directory.
        monkeypatch.chdir(tmp_path)
        scope: dict[str, Any] = {}
        exec(_with_settings(cls._cells()["f885262e"], settings), scope)
        return scope

    @classmethod
    def _run_benchmarks_and_tables(
        cls,
        managed_engine: bool,
        mocker: MockerFixture,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
        skip_managed_cells: bool = False,
    ) -> tuple[dict[str, Any], Mock]:
        """Run Sections 6, 6.1 and 7 and the results table with stubbed runtimes; return the namespace and
        ``AutoModel``.

        Each `inference-models` model is a mock that records its backend, so a test can tell which engines were built
        and which ones reached ``im_predict``. The GPU-only `rfdetr` rows are seeded with one stub latency and mAP each.
        """
        auto_model = Mock()
        prediction = Mock(to_supervision=Mock(return_value=sv.Detections.empty()))
        auto_model.from_pretrained.side_effect = lambda model_id, backend, **kwargs: Mock(
            backend=backend, return_value=[prediction]
        )
        backend_type = SimpleNamespace(TRT="trt", ONNX="onnx", TORCH="torch")
        monkeypatch.setitem(
            sys.modules, "inference_models", SimpleNamespace(AutoModel=auto_model, BackendType=backend_type)
        )
        # IPython is not installed in the CPU test job; the table cells only need its `display`.
        display_module = SimpleNamespace(display=Mock())
        monkeypatch.setitem(sys.modules, "IPython", SimpleNamespace(display=display_module))
        monkeypatch.setitem(sys.modules, "IPython.display", display_module)
        scope = cls._run_settings({"MANAGED_ENGINE": managed_engine}, mocker, monkeypatch, tmp_path)
        image = Image.new("RGB", (8, 8))
        latency = {batch: BenchmarkResult("stub", 10.0, 1.0) for batch in scope["BATCH_SIZES"]}
        memory = dict.fromkeys(scope["BATCH_SIZES"], 1.0)
        coco_result = SimpleNamespace(map50_95=0.5, map50=0.7, n_images=1)

        def evaluate_coco_map(run: Callable[[Image.Image], Any], subset: object) -> SimpleNamespace:
            """Send one image through the row's predict call, as scoring does, and return a fixed mAP."""
            run(image)
            return coco_result

        scope.update(
            # Imported by the Section 4 cell, which needs a GPU.
            partial=partial,
            measure_memory=Mock(return_value=nullcontext(SimpleNamespace(delta_mb=1.0))),
            measure_latency=Mock(return_value=BenchmarkResult("stub", 10.0, 1.0)),
            im_predict=Mock(side_effect=lambda model, images, threshold: [sv.Detections.empty() for _ in images]),
            visualize_detections=Mock(),
            evaluate_coco_map=evaluate_coco_map,
            image=image,
            frame=np.zeros((8, 8, 3), dtype=np.uint8),
            coco_subset=SimpleNamespace(),
            map_results=dict.fromkeys(_RFDETR_MAP_KEYS, coco_result),
            pytorch_fp32_results=latency,
            pytorch_fp16_jit_results=latency,
            pytorch_fp16_jit_memory_mb=memory,
            pytorch_fp16_cudagraph_results=latency,
            pytorch_fp16_cudagraph_memory_mb=memory,
            onnx_end2end_results=latency,
            onnx_memory_by_batch=memory,
            onnx_size_mb=10.0,
            trt_raw_end2end_results=latency,
            trt_raw_memory_mb=memory,
            trt_raw_engine_size_mb=10.0,
        )
        cells = cls._cells()
        managed_cells = () if skip_managed_cells else _MANAGED_ENGINE_CELLS
        for cell_id in (*managed_cells, "6a699ef6", "2e89bccf", "7aefc19f", "ebcd3f5b", "420fb2d4"):
            exec(cells[cell_id], scope)
        return scope, auto_model

    def test_plus_size_without_license_is_refused(
        self, mocker: MockerFixture, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """A Plus detection size stops the setup cell until the reader accepts its license."""
        with pytest.raises(ValueError, match="ACCEPT_PLATFORM_MODEL_LICENSE"):
            self._run_settings(
                {"MODEL_SIZE": "atto", "TASK": "detection", "ACCEPT_PLATFORM_MODEL_LICENSE": False},
                mocker,
                monkeypatch,
                tmp_path,
            )

    @pytest.mark.parametrize(
        ("model_size", "task"), [("Atto", "detection"), ("ATTO", "detection"), ("xlarge", "Detection")]
    )
    def test_setting_in_other_letter_case_is_refused(
        self, model_size: str, task: str, mocker: MockerFixture, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """A size or task typed in another letter case stops the setup cell instead of skipping the license check."""
        with pytest.raises(ValueError, match="must be"):
            self._run_settings(
                {"MODEL_SIZE": model_size, "TASK": task, "ACCEPT_PLATFORM_MODEL_LICENSE": False},
                mocker,
                monkeypatch,
                tmp_path,
            )

    @pytest.mark.parametrize(
        ("model_size", "task", "accepted", "model_class", "model_kwargs"),
        [
            pytest.param("small", "detection", False, "RFDETRSmall", {}, id="apache-detection"),
            pytest.param(
                "xlarge",
                "detection",
                True,
                "RFDETRXLarge",
                {"accept_platform_model_license": True},
                id="plus-detection-accepted",
            ),
            pytest.param("xlarge", "segmentation", False, "RFDETRSegXLarge", {}, id="apache-segmentation"),
        ],
    )
    def test_listed_setting_picks_class_and_license_keyword(
        self,
        model_size: str,
        task: str,
        accepted: bool,
        model_class: str,
        model_kwargs: dict[str, bool],
        mocker: MockerFixture,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        """A listed size and task name the `rfdetr` class, and only a Plus detection size passes the license keyword."""
        scope = self._run_settings(
            {"MODEL_SIZE": model_size, "TASK": task, "ACCEPT_PLATFORM_MODEL_LICENSE": accepted},
            mocker,
            monkeypatch,
            tmp_path,
        )
        assert (scope["MODEL_CLASS"], scope["MODEL_KWARGS"]) == (model_class, model_kwargs)

    @pytest.mark.parametrize("managed_engine", [True, False])
    def test_managed_engine_is_built_only_when_enabled(
        self, managed_engine: bool, mocker: MockerFixture, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """Running every cell builds the two managed TensorRT engines only with ``MANAGED_ENGINE = True``."""
        _, auto_model = self._run_benchmarks_and_tables(managed_engine, mocker, monkeypatch, tmp_path)
        backends = [call_args.kwargs["backend"] for call_args in auto_model.from_pretrained.call_args_list]
        assert backends.count("trt") == (2 if managed_engine else 0)

    @pytest.mark.parametrize("managed_engine", [True, False])
    def test_coco_table_lists_managed_rows_only_when_enabled(
        self, managed_engine: bool, mocker: MockerFixture, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """The COCO table keeps the raw ``.trt`` row and lists managed engines only with ``MANAGED_ENGINE = True``."""
        scope, _ = self._run_benchmarks_and_tables(managed_engine, mocker, monkeypatch, tmp_path)
        rows = {(format_label, config.runtime, config.precision) for format_label, config, _ in scope["map_rows"]}
        assert _RAW_ENGINE_ROW in rows
        assert rows & _MANAGED_ROWS == (_MANAGED_ROWS if managed_engine else set())

    @pytest.mark.parametrize("managed_engine", [True, False])
    def test_results_table_lists_managed_rows_only_when_enabled(
        self, managed_engine: bool, mocker: MockerFixture, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """The results table keeps the raw ``.trt`` row and has managed engines only with ``MANAGED_ENGINE = True``."""
        scope, _ = self._run_benchmarks_and_tables(managed_engine, mocker, monkeypatch, tmp_path)
        rows = {index[:3] for index in scope["decision"].index}
        assert _RAW_ENGINE_ROW in rows
        assert rows & _MANAGED_ROWS == (_MANAGED_ROWS if managed_engine else set())

    def test_inference_models_section_runs_when_managed_cells_are_skipped(
        self, mocker: MockerFixture, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """With ``MANAGED_ENGINE = False`` the managed cells can be skipped and Section 6.1 still loads its models."""
        _, auto_model = self._run_benchmarks_and_tables(False, mocker, monkeypatch, tmp_path, skip_managed_cells=True)
        backends = [call_args.kwargs["backend"] for call_args in auto_model.from_pretrained.call_args_list]
        assert backends == ["onnx", "torch"]

    def test_rescoring_after_opt_out_skips_managed_engines(
        self, mocker: MockerFixture, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """Scoring again after switching ``MANAGED_ENGINE`` to False sends no image to an engine an earlier run
        built."""
        scope, _ = self._run_benchmarks_and_tables(True, mocker, monkeypatch, tmp_path)
        scope["MANAGED_ENGINE"] = False
        scope["im_predict"].reset_mock()
        exec(self._cells()["7aefc19f"], scope)
        backends = {call_args.args[0].backend for call_args in scope["im_predict"].call_args_list}
        assert backends == {"onnx", "torch"}
