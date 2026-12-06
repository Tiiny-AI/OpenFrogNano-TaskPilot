"""Backend-independent requests and protocols for pipeline adapters."""

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Protocol

from taskpilot.contracts.bundle import _artifact, _same, read_json_file
from taskpilot.contracts.shapes import ContractError, validate_document
from taskpilot.lifecycle import ErrorKind


EVIDENCED_GRADING_FAILURE_CODES = frozenset({
    "solver_patch_collection", "solver_patch_prepare", "solver_test_timeout",
    "solver_test_killed", "solver_test_crashed",
})
VALIDATED_GRADING_FAILURE_CODES = EVIDENCED_GRADING_FAILURE_CODES - {"solver_patch_collection"}


class AdapterError(RuntimeError):
    def __init__(self, kind: ErrorKind, code: str, message: str, *, request_id: str, evidence: dict | None = None):
        super().__init__(message)
        self.kind, self.code, self.request_id = kind, code, request_id
        self.evidence = evidence


@dataclass(frozen=True)
class RolloutRequest:
    request_id: str
    attempt_id: str
    solver_input: dict
    checkpoint: str
    seed: int
    sampling: dict
    budget: dict

    def __post_init__(self):
        validate_document("solver-row", self.solver_input)
        validate_document("checkpoint", self.checkpoint)
        from taskpilot.contracts.shapes import BUDGET, COUNT, ID, SAMPLING, _shape
        for value, spec, name in ((self.request_id, ID, "request_id"), (self.attempt_id, ID, "attempt_id"),
                                  (self.seed, COUNT, "seed"), (self.sampling, SAMPLING, "sampling"), (self.budget, BUDGET, "budget")):
            _shape(value, spec, name)


@dataclass(frozen=True)
class RolloutResult:
    trace_path: Path | None
    patch_path: Path | None
    end_reason: str
    error: AdapterError | None


@dataclass(frozen=True)
class GradeRequest:
    request_id: str
    attempt_id: str
    grading: dict
    environment: dict
    patch: dict

    def __post_init__(self):
        from taskpilot.contracts.shapes import ABS_ARTIFACT, ID, _shape
        validate_document("grading", self.grading)
        validate_document("environment", self.environment)
        _shape(self.patch, ABS_ARTIFACT, "patch")
        _shape(self.request_id, ID, "request_id")
        _shape(self.attempt_id, ID, "attempt_id")
        _same((self.grading["environment_id"], self.grading["environment_revision"]),
              (self.environment["environment_id"], self.environment["revision"]), "grade.environment")
        _same(self.grading["result_parser"], self.environment["test_runner"]["result_parser"], "grade.result_parser")


def check_grade_response(request: GradeRequest, response: dict) -> None:
    validate_document("grade-record", response)
    expected = {
        "request_id": request.request_id, "attempt_id": request.attempt_id,
        "task_id": request.grading["task_id"], "task_revision": request.grading["task_revision"],
        "grading_id": request.grading["resource_id"], "grading_revision": request.grading["revision"],
        "patch_sha256": request.patch["sha256"],
    }
    for name, value in expected.items():
        _same(response[name], value, f"grade.{name}")
    _same({item["test_id"] for item in response["tests"]},
          set(request.grading["f2p_tests"] + request.grading["p2p_tests"]), "grade.tests")


def check_solver_failure_response(request: GradeRequest, response: dict) -> None:
    """Check receipt identities and evidence bytes once at each trust boundary."""
    validate_document("solver-failure-record", response)
    expected = dict(request_id=request.request_id, attempt_id=request.attempt_id,
                    task_id=request.grading["task_id"], task_revision=request.grading["task_revision"],
                    grading_id=request.grading["resource_id"], grading_revision=request.grading["revision"],
                    patch_sha256=request.patch["sha256"])
    for name, value in expected.items():
        _same(response[name], value, f"solver-failure.{name}")
    proof = response["attribution"]
    for key in solver_failure_artifact_keys(response):
        ref = proof[key]
        path = Path(ref["path"])
        _artifact(path.parent, dict(ref, path=path.name))
    if response["code"] in VALIDATED_GRADING_FAILURE_CODES:
        from swe_grader.protocol import ProtocolError, check_job
        job = read_json_file(Path(proof["report_ref"]["path"]))[0]
        try:
            check_job(job, dict(schema_version=1, **job["binding"]))
        except (ProtocolError, KeyError, TypeError) as exc:
            raise ContractError("An attributed solver failure requires a valid original grader report") from exc
        if response["code"] == "solver_patch_prepare":
            preparation = patch_prepare_failure(job)
            if (preparation is None or preparation[0] != proof["exception"]
                    or proof["prepare_log_ref"]["sha256"] != preparation[1]["sha256"]):
                raise ContractError("Patch preparation stage, exception or logs differ from the original grading report")
        else:
            classifier = {"solver_test_timeout": test_timeout_group,
                          "solver_test_killed": test_killed_group,
                          "solver_test_crashed": test_crashed_group}[response["code"]]
            group = classifier(job)
            if (group != proof["test_group"]
                    or proof["test_log_ref"]["sha256"] != job["report"]["logs"][-1]["sha256"]):
                raise ContractError("Test exception stage or logs differ from the original grading report")
        bound = job["binding"]
        for key, value in dict(attempt_id=request.attempt_id, task_id=request.grading["task_id"],
                               task_revision=request.grading["task_revision"], mode="patch").items():
            _same(bound[key], value, f"timeout.{key}")
        _same(bound["patch_ref"]["sha256"], request.patch["sha256"], "timeout.patch_sha256")
        for ref_key, identity in (("environment_ref", request.environment), ("grading_ref", request.grading)):
            id_key = "environment_id" if ref_key == "environment_ref" else "resource_id"
            _same(bound[ref_key][id_key], identity[id_key], f"solver-failure.{id_key}")
            _same(bound[ref_key]["revision"], identity["revision"], "solver-failure.resource_revision")
        validation = read_json_file(Path(proof["validation_ref"]["path"]))[0]
        validate_document("validation-record", validation)
        if (not validation["valid"] or validation["error"] is not None
                or (validation["task_id"], validation["task_revision"]) != (response["task_id"], response["task_revision"])):
            raise ContractError("Scoring a solver failure as zero requires a valid validation record for this task")
        for kind in ("environment", "grading"):
            _same(bound[kind + "_ref"]["sha256"], validation[kind + "_sha256"],
                  "Validated resource digest used for the test timeout")


def solver_failure_artifact_keys(response: dict) -> tuple[str, ...]:
    if response["code"] == "solver_patch_collection":
        return "patched_log_ref", "unpatched_log_ref"
    if response["code"] == "solver_patch_prepare":
        return "validation_ref", "report_ref", "prepare_log_ref"
    return "validation_ref", "report_ref", "test_log_ref"


def test_timeout_group(job: dict) -> str | None:
    """Only a killed F2P/P2P command is a solver test execution timeout."""
    report = job.get("report") or {}
    if (job.get("state") != "error" or report.get("outcome") != "execution_error"
            or (report.get("error") or {}).get("code") != "execution_timeout"
            or report.get("cleanup_error") or not report.get("steps") or not report.get("logs")):
        return None
    step = report["steps"][-1]
    label = step.get("label")
    if label not in {"f2p-test", "p2p-test"} or step.get("returncode") != -9:
        return None
    if not Path(report["logs"][-1]["path"]).name.endswith("-" + label + ".log"):
        return None
    return label.split("-")[0]


def test_killed_group(job: dict) -> str | None:
    """A SIGKILL during fixed F2P/P2P execution counts zero without OOM attribution."""
    report = job.get("report") or {}
    if (job.get("state") != "error" or report.get("outcome") != "execution_error"
            or report.get("cleanup_error") or not report.get("steps") or not report.get("logs")):
        return None
    step = report["steps"][-1]
    label = step.get("label")
    if (label not in {"f2p-test", "p2p-test"} or step.get("returncode") not in {-9, 137}
            or (report.get("error") or {}).get("code") != label + "_failed"
            or not Path(report["logs"][-1]["path"]).name.endswith("-" + label + ".log")):
        return None
    return label.split("-")[0]


def test_crashed_group(job: dict) -> str | None:
    """A fixed-test SIGABRT (shell status 134) is a failed solver patch."""
    report = job.get("report") or {}
    if (job.get("state") != "error" or report.get("outcome") != "execution_error"
            or report.get("cleanup_error") or not report.get("steps") or not report.get("logs")):
        return None
    step = report["steps"][-1]
    label = step.get("label")
    if (label not in {"f2p-test", "p2p-test"} or step.get("returncode") != 134
            or (report.get("error") or {}).get("code") != label + "_failed"
            or not Path(report["logs"][-1]["path"]).name.endswith("-" + label + ".log")):
        return None
    try:
        raw = Path(report["logs"][-1]["path"]).read_bytes()
    except OSError:
        return None
    if b"Aborted" not in raw or b"core dumped" not in raw:
        return None
    return label.split("-")[0]


def patch_prepare_failure(job: dict) -> tuple[str, dict] | None:
    """Return a patch-induced source parse failure during environment preparation."""
    report = job.get("report") or {}
    if (job.get("state") != "error" or report.get("outcome") != "execution_error"
            or report.get("cleanup_error") or not report.get("steps") or not report.get("logs")
            or (report.get("error") or {}).get("code") not in {
                "environment_prepare_failed", "environment_prepare_modified_source"}):
        return None
    for index in range(min(len(report["steps"]), len(report["logs"])) - 1, -1, -1):
        step = report["steps"][index]
        if step.get("label") == "environment-prepare" and step.get("returncode") not in {None, 0}:
            log = report["logs"][index]
            if not Path(log["path"]).name.endswith("-environment-prepare.log"):
                return None
            try:
                raw = Path(log["path"]).read_bytes()
            except OSError:
                return None
            match = re.search(rb"(?m)^[ \t]*(?:E[ \t]+)?(SyntaxError|IndentationError|TabError):", raw)
            if match is None or b"/testbed/" not in raw:
                return None
            return match.group(1).decode(), log
    return None


def episode_action(parsed_tool_calls: list | None, *, parse_error: bool = False) -> str:
    """Fixed contract after the adapter parses native/OpenAI/XML tool syntax."""
    if parse_error or (parsed_tool_calls is not None and type(parsed_tool_calls) is not list):
        raise ContractError("Malformed tool call cannot count as a natural finish")
    if parsed_tool_calls and any(type(call) is not dict or not call for call in parsed_tool_calls):
        raise ContractError("Malformed tool call cannot count as a natural finish")
    return "continue" if parsed_tool_calls else "final"


class Solver(Protocol):
    """Continue on parsed tool calls, execute multiple calls in order, otherwise end."""

    async def rollout(self, request: RolloutRequest) -> RolloutResult: ...


class Grader(Protocol):
    async def grade(self, request: GradeRequest) -> dict: ...
