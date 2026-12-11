# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Tests for the export guardian job of the integration workflow.

`export-priority-guardian` turns the results of the export parity jobs into one pass or fail. A parity job missing from
its `needs`, or from the condition of its failing step, can fail or be cancelled while the guardian stays green.
"""

import re
from pathlib import Path
from typing import Any

import pytest
import yaml

#: The workflow under test, relative to the repository root.
WORKFLOW = ".github/workflows/ci-integrations.yml"
#: Id of the job that turns the results of the export parity jobs into one pass or fail.
GUARDIAN_JOB = "export-priority-guardian"
#: Name of the guardian step that exits non-zero when a needed job did not succeed.
FAIL_STEP = "❌ Fail guardian unless every export job succeeded"
#: Job id ending that marks an export parity job.
PARITY_SUFFIX = "-parity"
#: The export parity jobs the workflow defines today. Discovering jobs by suffix alone would pass with nothing to
#: check if a job were renamed, so the discovery itself is pinned to these names.
KNOWN_PARITY_JOBS = {"export-parity", "tensorrt-parity", "executorch-tensorrt-parity"}
#: One clause of the failing step's condition; the `job` group is the id of the needed job it checks.
NOT_SUCCESS_CLAUSE = re.compile(r"needs\.(?P<job>[\w-]+)\.result != 'success'")


def _parity_jobs(jobs: dict[str, Any]) -> set[str]:
    """Return the ids of the workflow jobs that run an export parity suite.

    Args:
        jobs: The `jobs` mapping of a parsed workflow.

    Returns:
        Every job id ending in `-parity`.

    Examples:
        >>> sorted(_parity_jobs({"onnx-parity": {}, "platform-extras": {}, "tensorrt-parity": {}}))
        ['onnx-parity', 'tensorrt-parity']
    """
    return {name for name in jobs if name.endswith(PARITY_SUFFIX)}


def _failing_needs(condition: str) -> set[str]:
    """Return the jobs whose result, unless `success`, makes a guardian failure condition true.

    The condition must be an `||` chain of `needs.<job>.result != 'success'` clauses. Any other clause raises, so a
    condition rewritten into a shape this parser does not read fails the test instead of passing it.

    Args:
        condition: The `if` expression of the guardian's failing step.

    Returns:
        The job id named by each clause.

    Raises:
        ValueError: A clause is not of the form `needs.<job>.result != 'success'`.

    Examples:
        >>> sorted(_failing_needs("needs.b-parity.result != 'success' ||\\n  needs.a-parity.result != 'success'"))
        ['a-parity', 'b-parity']
        >>> _failing_needs("needs.a-parity.result == 'failure'")
        Traceback (most recent call last):
        ...
        ValueError: unexpected guardian failure clause: "needs.a-parity.result == 'failure'"
    """
    jobs = set()
    for clause in condition.split("||"):
        match = NOT_SUCCESS_CLAUSE.fullmatch(clause.strip())
        if match is None:
            raise ValueError(f"unexpected guardian failure clause: {clause.strip()!r}")
        jobs.add(match.group("job"))
    return jobs


@pytest.fixture(scope="module")
def integration_jobs(repo_root: Path) -> dict[str, Any]:
    """The `jobs` mapping of the integration workflow.

    Examples:
        >>> integration_jobs  # doctest: +SKIP
        pytest fixture; parses .github/workflows/ci-integrations.yml.
    """
    workflow = yaml.safe_load((repo_root / WORKFLOW).read_text(encoding="utf-8"))
    return workflow["jobs"]


class TestExportPriorityGuardian:
    """The guardian goes red whenever any export parity job does not succeed."""

    def test_parity_jobs_found_by_suffix(self, integration_jobs: dict[str, Any]) -> None:
        """Every known export parity job ends in `-parity`, so the checks below cover each of them."""
        assert KNOWN_PARITY_JOBS - _parity_jobs(integration_jobs) == set()

    def test_guardian_needs_every_parity_job(self, integration_jobs: dict[str, Any]) -> None:
        """Every parity job is listed in the guardian's `needs`, so the guardian waits for it and sees its result."""
        needs = integration_jobs[GUARDIAN_JOB]["needs"]
        needs = {needs} if isinstance(needs, str) else set(needs)
        assert _parity_jobs(integration_jobs) - needs == set()

    def test_guardian_fails_unless_every_need_succeeded(self, integration_jobs: dict[str, Any]) -> None:
        """Every job the guardian needs has a clause in the failing step, so its failure, cancel or skip turns red."""
        guardian = integration_jobs[GUARDIAN_JOB]
        needs = guardian["needs"]
        needs = {needs} if isinstance(needs, str) else set(needs)
        fail_step = {step.get("name"): step for step in guardian["steps"]}[FAIL_STEP]
        assert needs - _failing_needs(fail_step["if"]) == set()

    def test_guardian_runs_after_failed_needs(self, integration_jobs: dict[str, Any]) -> None:
        """The guardian runs even when a job it needs failed, so it reports that failure instead of being skipped."""
        assert integration_jobs[GUARDIAN_JOB].get("if") == "always()"
