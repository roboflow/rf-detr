# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------

"""Tests for rfdetr.utilities.console — Rich console helpers for callbacks.

Tests for rfdetr.utilities.logger — the shared logger factory.

``_RedirectAwareStreamHandler`` exists because ``pytorch_lightning``'s ``RichProgressBar`` (installed with
``leave=True`` by ``build_trainer``, see ``training/trainer.py``) relies on Rich's ``Live`` display temporarily swapping
*both* the ``sys.stdout`` and ``sys.stderr`` module attributes for proxies (``redirect_stdout`` and ``redirect_stderr``
default to ``True`` in ``rich.live.Live``) so that ordinary writes print above the live-rendered progress bar instead of
corrupting it. A handler that captured a stale reference to the pre-swap stream at construction time — as a plain
``logging.StreamHandler(sys.stdout)`` does, and ``get_logger()`` is called at import time, well before any redirect
happens — would bypass that coordination and garble the progress bar. This applies equally to stdout (e.g.
``logger.info`` on a new best checkpoint) and stderr (e.g. ``logger.warning`` from ``BestModelCallback`` when EMA
weights are unavailable).
"""

from __future__ import annotations

import io
import logging
import sys
from unittest.mock import MagicMock, patch

import pytest

from rfdetr.utilities.console import (
    _IS_RICH_AVAILABLE,
    _build_summary_renderable,
    _get_rich_console,
    _has_progress_bar,
    _render_overall_merged,
    _render_summary_tables,
)
from rfdetr.utilities.logger import _RedirectAwareStreamHandler, get_logger


def _make_trainer(callbacks: list[object] | None = None) -> MagicMock:
    """Return a minimal mock Trainer.

    Examples:
        >>> trainer = _make_trainer()
        >>> trainer.callbacks
        []
        >>> trainer = _make_trainer(callbacks=["cb"])
        >>> trainer.callbacks
        ['cb']
    """
    trainer = MagicMock(name="trainer")
    trainer.callbacks = callbacks or []
    return trainer


def _minimal_overall(max_dets: int = 500) -> dict:
    """Return an overall dict with the minimal keys _render_overall_merged expects.

    Examples:
        >>> overall = _minimal_overall()
        >>> sorted(overall)
        ['F1', 'Precision', 'Recall', 'mAP 50', 'mAP 50:95', 'mAP 75', 'mAR @500']
        >>> overall["mAP 50"]
        0.6
    """
    return {
        "mAP 50:95": 0.4,
        "mAP 50": 0.6,
        "mAP 75": 0.3,
        f"mAR @{max_dets}": 0.5,
        "F1": 0.55,
        "Precision": 0.6,
        "Recall": 0.5,
    }


class TestRenderOverallMerged:
    """_render_overall_merged renders a multi-line ASCII table string."""

    def test_returns_string(self) -> None:
        """Result is a non-empty multi-line string."""
        result = _render_overall_merged("Val", _minimal_overall(), 500)
        assert isinstance(result, str)
        assert "\n" in result

    @pytest.mark.parametrize(
        ("title", "max_dets", "expected"),
        [
            pytest.param("Test", 500, "Test", id="title-prefix"),
            pytest.param("Val", 500, "0.4000", id="metric-value"),
            pytest.param("Val", 100, "@100", id="mar-label-uses-max-dets"),
        ],
    )
    def test_table_shows_title_metrics_and_mar_label(self, title: str, max_dets: int, expected: str) -> None:
        """The title prefix, formatted metric values and the MAR ``max_dets`` label appear in the table."""
        result = _render_overall_merged(title, _minimal_overall(max_dets), max_dets)
        assert expected in result

    @pytest.mark.parametrize(
        ("metric", "value"),
        [
            pytest.param("mAP 50:95", float("nan"), id="nan"),
            pytest.param("mAP 50", -1.0, id="pycocotools-sentinel"),
        ],
    )
    def test_unavailable_value_renders_as_em_dash(self, metric: str, value: float) -> None:
        """NaN and the pycocotools sentinel -1 render as '—' (em-dash) in the value row."""
        overall = _minimal_overall()
        overall[metric] = value
        result = _render_overall_merged("Val", overall, 500)
        # The title holds an em-dash too, so only the value row (second to last) can show the formatting.
        assert result.splitlines()[-2].count("—") == 1

    def test_segm_group_present_when_key_exists(self) -> None:
        """Segm mAP group rendered when segm keys present."""
        overall = _minimal_overall()
        overall["segm mAP 50:95"] = 0.3
        overall["segm mAP 50"] = 0.5
        result = _render_overall_merged("Val", overall, 500)
        assert "segm mAP" in result

    def test_segm_group_absent_when_key_missing(self) -> None:
        """Segm mAP group not rendered when keys absent."""
        result = _render_overall_merged("Val", _minimal_overall(), 500)
        assert "segm mAP" not in result

    def test_optional_groups_absent_by_default(self) -> None:
        """Without gated or agnostic keys the table is the one rendered before those groups existed."""
        result = _render_overall_merged("Val", _minimal_overall(), 500)
        assert "N≥" not in result
        assert "agnostic" not in result
        assert result == _render_overall_merged("Val", _minimal_overall(), 500, min_class_support=10)

    @pytest.mark.parametrize(
        ("applied", "expected", "unexpected"),
        [
            (1.0, "mAP N≥10", "unmet"),
            (0.0, "mAP all (N≥10 unmet)", "mAP N≥10"),
        ],
    )
    def test_gated_header_reflects_whether_the_gate_applied(
        self, applied: float, expected: str, unexpected: str
    ) -> None:
        """The all-class fallback is not labelled ``mAP N≥k``; an absent flag keeps the plain gated header."""
        overall = {**_minimal_overall(), "gated mAP 50:95": 0.4, "gated applied": applied}
        result = _render_overall_merged("Val", overall, 500, min_class_support=10)
        assert expected in result
        assert unexpected not in result
        assert len({len(line) for line in result.splitlines()[1:]}) == 1

    def test_fallback_without_valid_ap_does_not_blame_support_floor(self) -> None:
        """Eligible classes without a valid AP get their own header, not the 'N≥k unmet' one."""
        overall = {**_minimal_overall(), "gated mAP 50:95": 0.4, "gated applied": 0.0, "gated no valid AP": 1.0}
        result = _render_overall_merged("Val", overall, 500, min_class_support=10)
        assert "mAP all (no valid AP)" in result
        assert "unmet" not in result

    @pytest.mark.parametrize(
        ("extra", "expected", "unexpected"),
        [
            pytest.param({"gated mAP 50:95": 0.6111}, ["mAP N≥10", "0.6111"], ["segm 50:95", "agnostic"], id="gated"),
            pytest.param(
                {"gated mAP 50:95": 0.6111, "gated segm mAP 50:95": 0.5222},
                ["mAP N≥10", "0.6111", "segm 50:95", "0.5222"],
                ["agnostic"],
                id="gated-segm",
            ),
            pytest.param(
                {"agnostic mAP 50:95": 0.7333, "agnostic mAP 50": 0.8444},
                ["agnostic mAP", "0.7333", "0.8444"],
                ["N≥"],
                id="agnostic",
            ),
            pytest.param({"gated mAP 50:95": float("nan")}, ["mAP N≥10", "—"], [], id="gated-nan"),
        ],
    )
    def test_gated_and_agnostic_groups(self, extra: dict, expected: list[str], unexpected: list[str]) -> None:
        """Gated and class-agnostic scores each render as their own column group, only when present."""
        result = _render_overall_merged("Val", {**_minimal_overall(), **extra}, 500, min_class_support=10)
        # The title holds an em-dash too, so search the table below it.
        table = result.split("\n", 1)[1]
        assert all(text in table for text in expected)
        assert not any(text in table for text in unexpected)
        # Every box row keeps the same width, so the added groups did not break the merged-header layout.
        assert len({len(line) for line in result.splitlines()[1:]}) == 1


class TestHasProgressBar:
    """_has_progress_bar detects any callback whose class name ends with ProgressBar."""

    def test_returns_false_with_no_callbacks(self) -> None:
        """Returns False when trainer has no callbacks."""
        assert not _has_progress_bar(_make_trainer())

    @pytest.mark.parametrize("class_name", ["TQDMProgressBar", "RichProgressBar"])
    def test_returns_true_for_progress_bar_callback(self, class_name: str) -> None:
        """Returns True when a TQDMProgressBar or RichProgressBar callback is present."""
        bar_cls = type(class_name, (), {})
        trainer = _make_trainer(callbacks=[bar_cls()])
        assert _has_progress_bar(trainer)

    def test_returns_false_for_non_progress_bar_callback(self) -> None:
        """Returns False when callbacks don't end with ProgressBar."""
        trainer = _make_trainer(callbacks=[MagicMock(name="SomeOtherCallback")])
        assert not _has_progress_bar(trainer)


#: Skip a test node that needs ``rich``.
_requires_rich = pytest.mark.skipif(not _IS_RICH_AVAILABLE, reason="Rich not installed")


@_requires_rich
class TestGetRichConsole:
    """_get_rich_console returns the PTL RichProgressBar console or a fresh one."""

    def test_returns_fresh_console_with_no_callbacks(self) -> None:
        """Returns a Console instance when no RichProgressBar present."""
        from rich.console import Console

        result = _get_rich_console(_make_trainer())
        assert isinstance(result, Console)

    def test_returns_rich_progress_bar_console_when_active(self) -> None:
        """Returns _console from RichProgressBar when callback present and _console set."""
        rich_bar_cls = type("RichProgressBar", (), {})
        expected_console = MagicMock(name="expected_console")
        cb = rich_bar_cls()
        cb._console = expected_console  # type: ignore[attr-defined]
        trainer = _make_trainer(callbacks=[cb])

        result = _get_rich_console(trainer)

        assert result is expected_console

    def test_falls_back_when_console_attribute_is_none(self) -> None:
        """Falls back to fresh Console when _console is None (outside active stage)."""
        from rich.console import Console

        rich_bar_cls = type("RichProgressBar", (), {})
        cb = rich_bar_cls()
        cb._console = None  # type: ignore[attr-defined]
        trainer = _make_trainer(callbacks=[cb])

        result = _get_rich_console(trainer)

        assert isinstance(result, Console)

    def test_mro_subclass_detected(self) -> None:
        """Subclass of RichProgressBar is detected via MRO name check."""
        rich_bar_cls = type("RichProgressBar", (), {})
        themed_bar_cls = type("ThemedProgressBar", (rich_bar_cls,), {})
        expected_console = MagicMock(name="expected_console")
        cb = themed_bar_cls()
        cb._console = expected_console  # type: ignore[attr-defined]
        trainer = _make_trainer(callbacks=[cb])

        result = _get_rich_console(trainer)

        assert result is expected_console


@_requires_rich
class TestBuildSummaryRenderable:
    """_build_summary_renderable returns a Rich Group for console.print()."""

    @pytest.mark.parametrize(
        "per_class",
        [
            pytest.param([], id="without-per-class"),
            pytest.param(
                [{"name": "cat", "ap": 0.5, "ar": 0.6, "f1": 0.55, "precision": 0.6, "recall": 0.5}],
                id="with-per-class",
            ),
        ],
    )
    def test_returns_group(self, per_class: list[dict]) -> None:
        """Returns a Group renderable whether or not per_class rows are present."""
        from rich.console import Group

        result = _build_summary_renderable("Val", "overall-text", per_class)
        assert isinstance(result, Group)

    def test_nan_per_class_renders_as_em_dash(self) -> None:
        """NaN in per-class metric renders without error."""
        from rich.console import Console, Group

        per_class = [{"name": "cat", "ap": float("nan"), "ar": -1.0, "f1": 0.0, "precision": 0.0, "recall": 0.0}]
        result = _build_summary_renderable("Val", "overall-text", per_class)
        assert isinstance(result, Group)
        console = Console(force_terminal=True)
        with console.capture() as capture:
            console.print(result)
        # The table title holds an em-dash too, so only the class row can show the formatting of ap and ar.
        class_row = next(line for line in capture.get().splitlines() if "cat" in line)
        assert class_row.count("—") == 2

    @pytest.mark.parametrize(("support", "shown"), [(12, True), (None, False)])
    def test_support_column_only_when_rows_carry_it(self, support: int | None, shown: bool) -> None:
        """Rows with a ``support`` count add a Support column; rows without it render the original columns."""
        from rich.console import Console

        row = {"name": "cat", "ap": 0.5, "ar": 0.6, "f1": 0.55, "precision": 0.6, "recall": 0.5}
        if support is not None:
            row["support"] = support
        console = Console(width=200, color_system=None)
        with console.capture() as capture:
            console.print(_build_summary_renderable("Val", "overall-text", [row]))
        printed = capture.get()
        assert ("Support" in printed) is shown
        assert ("12" in printed) is shown

    @pytest.mark.parametrize(("threshold", "shown"), [(0.45, True), (None, False)])
    def test_threshold_column_only_when_rows_carry_it(self, threshold: float | None, shown: bool) -> None:
        """Rows with a ``threshold`` value add a Threshold column; rows without it keep the original columns."""
        from rich.console import Console

        row: dict[str, object] = {"name": "cat", "ap": 0.5, "ar": 0.6, "f1": 0.55, "precision": 0.6, "recall": 0.5}
        if threshold is not None:
            row["threshold"] = threshold
        console = Console(width=200, color_system=None)
        with console.capture() as capture:
            console.print(_build_summary_renderable("Val", "overall-text", [row]))
        printed = capture.get()
        assert ("Threshold" in printed) is shown
        assert ("0.4500" in printed) is shown

    def test_threshold_column_renders_em_dash_when_missing_on_sibling_row(self) -> None:
        """If only some rows carry ``threshold``, rows missing it render '—' without failing."""
        from rich.console import Console

        rows = [
            {"name": "cat", "ap": 0.5, "ar": 0.6, "f1": 0.55, "precision": 0.6, "recall": 0.5, "threshold": 0.4},
            {"name": "dog", "ap": 0.4, "ar": 0.5, "f1": 0.45, "precision": 0.5, "recall": 0.4},
        ]
        console = Console(width=200, color_system=None)
        with console.capture() as capture:
            console.print(_build_summary_renderable("Val", "overall-text", rows))
        printed = capture.get()
        dog_row = next(line for line in printed.splitlines() if "dog" in line)
        assert "Threshold" in printed
        assert "0.4000" in printed
        assert "—" in dog_row

    @pytest.mark.parametrize(
        "name",
        [
            "helmet[red]",
            "car [parked]",
            "sign[/]",
            "price:dollar:",
            r"a\[b]",
            "[bold]x[/bold]",
            "[link=https://example.com]y[/link]",
            "[[x]]",
            "日本語",
            "[",
            "]",
            "\\",
            None,
            1234,
        ],
    )
    def test_class_name_renders_verbatim(self, name: object) -> None:
        """A class name is data, not Rich markup or an emoji code, so it prints as written, non-``str`` included.

        A COCO annotation file can carry ``"name": null`` or a number, and ``COCOEvalCallback`` passes it through
        uncoerced, so it is coerced to text instead of aborting the table render: ``Text`` must not be handed the raw
        value.
        """
        from rich.console import Console

        per_class = [{"name": name, "ap": 0.5, "ar": 0.6, "f1": 0.55, "precision": 0.6, "recall": 0.5}]
        console = Console(width=200, color_system=None)
        with console.capture() as capture:
            console.print(_build_summary_renderable("Val", "overall-text", per_class))
        assert str(name) in capture.get()

    @pytest.mark.parametrize(
        "name",
        [
            "a\nb",
            pytest.param("x" * 500, id="long-name"),
            pytest.param("", id="empty-name"),
        ],
    )
    def test_awkward_class_name_renders_without_error(self, name: str) -> None:
        """Names Rich legitimately alters (newline split, truncation, empty) still render a table.

        These cannot be asserted verbatim: a newline splits the cell and ``no_wrap=True`` truncates a long name, so
        the contract is only that the render completes and prints the table.
        """
        from rich.console import Console

        per_class = [{"name": name, "ap": 0.5, "ar": 0.6, "f1": 0.55, "precision": 0.6, "recall": 0.5}]
        console = Console(width=200, color_system=None)
        with console.capture() as capture:
            console.print(_build_summary_renderable("Val", "overall-text", per_class))
        assert "Per-class Metrics" in capture.get()


class TestRenderSummaryTables:
    """_render_summary_tables delegates to console.print when Rich available."""

    @_requires_rich
    def test_calls_console_print_once(self) -> None:
        """console.print called exactly once with the Group renderable."""
        console = MagicMock(name="console")
        _render_summary_tables(console, "Val", "overall-text", [])
        console.print.assert_called_once()

    @patch("rfdetr.utilities.console._IS_RICH_AVAILABLE", False)
    def test_no_op_when_rich_unavailable(self) -> None:
        """No call made when Rich not installed."""
        console = MagicMock(name="console")
        _render_summary_tables(console, "Val", "overall-text", [])
        console.print.assert_not_called()


def _make_record(message: str, level: int = logging.INFO) -> logging.LogRecord:
    """Build a minimal LogRecord at *level* carrying *message*.

    Examples:
        >>> record = _make_record("hi")
        >>> record.getMessage()
        'hi'
    """
    return logging.LogRecord(
        name="test",
        level=level,
        pathname=__file__,
        lineno=1,
        msg=message,
        args=(),
        exc_info=None,
    )


class TestRedirectAwareStreamHandler:
    """_RedirectAwareStreamHandler must always write through the CURRENT sys.stdout/sys.stderr."""

    @pytest.mark.parametrize("stream_name", ["stdout", "stderr"])
    def test_emit_writes_to_stream_present_at_construction(self, monkeypatch: pytest.MonkeyPatch, stream_name: str):
        """Baseline: with no reassignment in play, emit writes to whatever sys.<stream_name> already is."""
        buffer = io.StringIO()
        monkeypatch.setattr(sys, stream_name, buffer)
        handler = _RedirectAwareStreamHandler(stream_name)
        handler.setFormatter(logging.Formatter("%(message)s"))

        handler.emit(_make_record("hello"))

        assert "hello" in buffer.getvalue()

    @pytest.mark.parametrize("stream_name", ["stdout", "stderr"])
    def test_emit_follows_reassignment_after_construction(self, monkeypatch: pytest.MonkeyPatch, stream_name: str):
        """A sys.<stream_name> swap AFTER construction (Rich's Live redirect) must be honoured, not bypassed."""
        handler = _RedirectAwareStreamHandler(stream_name)
        handler.setFormatter(logging.Formatter("%(message)s"))
        pre_redirect_stream = handler.stream
        redirected_stream = io.StringIO()
        monkeypatch.setattr(sys, stream_name, redirected_stream)

        handler.emit(_make_record("best checkpoint saved"))

        assert "best checkpoint saved" in redirected_stream.getvalue()
        if isinstance(pre_redirect_stream, io.StringIO):
            assert "best checkpoint saved" not in pre_redirect_stream.getvalue()

    def test_stdout_handler_never_writes_to_stderr(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Regression: a stdout handler must track sys.stdout specifically, never sys.stderr."""
        handler = _RedirectAwareStreamHandler("stdout")
        handler.setFormatter(logging.Formatter("%(message)s"))
        stdout_buffer = io.StringIO()
        stderr_buffer = io.StringIO()
        monkeypatch.setattr(sys, "stdout", stdout_buffer)
        monkeypatch.setattr(sys, "stderr", stderr_buffer)

        handler.emit(_make_record("stdout only"))

        assert "stdout only" in stdout_buffer.getvalue()
        assert "stdout only" not in stderr_buffer.getvalue()

    def test_stdout_handler_falls_back_to_stderr_when_stdout_is_none(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """A stdout handler must preserve records when Python temporarily removes sys.stdout."""
        handler = _RedirectAwareStreamHandler("stdout")
        handler.setFormatter(logging.Formatter("%(message)s"))
        stderr_buffer = io.StringIO()
        monkeypatch.setattr(sys, "stdout", None)
        monkeypatch.setattr(sys, "stderr", stderr_buffer)

        handler.emit(_make_record("fallback to stderr"))

        assert stderr_buffer.getvalue() == "fallback to stderr\n"


class TestGetLoggerUsesRedirectAwareHandlers:
    """get_logger()'s stdout AND stderr handlers must be redirect-aware, not plain StreamHandlers."""

    @pytest.mark.parametrize(
        ("stream_name", "level"),
        [
            pytest.param("stdout", logging.DEBUG, id="stdout-handler-takes-debug-and-up"),
            pytest.param("stderr", logging.WARNING, id="stderr-handler-takes-warning-and-up"),
        ],
    )
    def test_handler_is_redirect_aware(self, stream_name: str, level: int) -> None:
        """The handler get_logger installs at *level* is a _RedirectAwareStreamHandler bound to *stream_name*."""
        logger = get_logger(f"rf-detr-test-redirect-aware-{stream_name}-handler")

        handlers = [h for h in logger.handlers if h.level == level]

        assert len(handlers) == 1
        assert isinstance(handlers[0], _RedirectAwareStreamHandler)
        assert handlers[0]._stream_name == stream_name
