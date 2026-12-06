import asyncio
from copy import deepcopy
from pathlib import Path
import shutil

import pytest

from swe_grader.protocol import binding, check_job
from taskpilot.adapters.http_grader import HTTPGrader
from taskpilot.adapters.interfaces import AdapterError, GradeRequest
from taskpilot.lifecycle import ErrorKind
from taskpilot.validation.executable import ExecutableValidator


class StubClient:
    def __init__(self, baseline="fail", gold="pass", p2p="pass", missing=False, rejected=False):
        self.baseline, self.gold, self.p2p = baseline, gold, p2p
        self.missing, self.rejected = missing, rejected
        self.calls = []
        self.requests = []

    def evaluate(self, request, **_):
        self.requests.append(deepcopy(request))
        outcome = self.baseline if request["mode"] == "baseline" else self.gold
        tests = [dict(test_id="tests/test_hidden.py::test_add", outcome=outcome),
                 dict(test_id="tests/test_calc.py::test_multiply", outcome=self.p2p)]
        if self.missing:
            tests.pop()
        if self.rejected and request["mode"] == "patch":
            tests = []
        report = dict(schema_version=1, job_id="job-1", binding=binding(request), execution=request["execution"],
            patch_sha256=request["patch_ref"]["sha256"] if request["patch_ref"] else None,
            tests=tests, success=False if not tests else all(t["outcome"] == "pass" for t in tests), logs=[],
            outcome="patch_rejected" if not tests else "tests_complete", error=None)
        job = dict(schema_version=1, job_id="job-1", binding=binding(request), state="completed", report=report)
        check_job(job, request)
        return job


@pytest.fixture
def adapter(tmp_path):
    root = tmp_path / "bundle"
    shutil.copytree(Path(__file__).resolve().parents[1] / "tests/fixtures/bundle", root)
    def make(client):
        return HTTPGrader(root, "tasks/task-001/r1.json", client, tmp_path/"audit", dict(timeout_s=10, cpus=1, memory_mb=256))
    return make


def test_validator_checks_each_test_and_keeps_original_digests(adapter):
    client = StubClient()
    grader = adapter(client)
    record, _ = ExecutableValidator(grader).validate_sync("validate-1")
    assert record["valid"]
    assert record["gold_sha256"] == next(digest for kind, _, _, digest in grader.package.identities if kind == "gold")
    assert client.requests[0]["patch_ref"] is None
    assert client.requests[1]["patch_ref"] == grader.gold_artifact()
    assert client.requests[0]["attempt_id"] != client.requests[1]["attempt_id"]


@pytest.mark.parametrize("baseline,gold,p2p", [("pass", "pass", "pass"), ("skip", "pass", "pass"),
    ("xfail", "pass", "pass"), ("error", "pass", "pass"), ("fail", "skip", "pass"),
    ("fail", "xfail", "pass"), ("fail", "fail", "pass"), ("fail", "pass", "fail")])
def test_aggregate_baseline_failure_is_not_enough(adapter, baseline, gold, p2p):
    record, _ = ExecutableValidator(adapter(StubClient(baseline, gold, p2p))).validate_sync()
    assert not record["valid"]
    assert record["error"]["kind"] == "invalid_task"


def test_missing_selected_response_never_produces_valid_record(adapter):
    record, _ = ExecutableValidator(adapter(StubClient(missing=True))).validate_sync()
    assert not record["valid"]
    assert record["error"]["code"] == "response_tests"


def test_patch_rejected_does_not_fabricate_tests(adapter):
    grader = adapter(StubClient(rejected=True))
    record, _ = ExecutableValidator(grader).validate_sync()
    assert not record["valid"]
    assert record["error"]["code"] == "gold_patch_rejected"
    request = GradeRequest("request-1", "attempt-1", grader.package.grading, grader.package.environment, grader.gold_artifact())
    with pytest.raises(AdapterError) as exc:
        asyncio.run(grader.grade(request))
    assert exc.value.kind == ErrorKind.TASK_FAILURE


def test_shared_report_converts_to_approved_grade_record(adapter):
    grader = adapter(StubClient())
    request = GradeRequest("request-1", "attempt-1", grader.package.grading, grader.package.environment, grader.gold_artifact())
    result = asyncio.run(grader.grade(request))
    assert result["success"]
    assert result["request_id"] == request.request_id
    assert result["patch_sha256"] == request.patch["sha256"]
