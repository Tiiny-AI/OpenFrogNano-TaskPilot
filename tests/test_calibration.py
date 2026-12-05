"""Single-use calibration with fake backend boundaries; no GPU/network during tests."""

import asyncio
from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import shutil

import pytest

from taskpilot.adapters.interfaces import AdapterError, RolloutResult
from taskpilot.adapters.molt_runtime import normalized_end_reason, hermes_payload, export_command
from taskpilot.calibration import CalibrationRunner, freeze_context, reference, save
from taskpilot.contracts.shapes import ContractError
from taskpilot.lifecycle import ErrorKind
from taskpilot.adapters.http_grader import HTTPGrader as RealHTTPGrader

spec = importlib.util.spec_from_file_location("fixture_builder", Path(__file__).parents[1] / "scripts/build_offline_example.py")
builder = importlib.util.module_from_spec(spec)
spec.loader.exec_module(builder)


@pytest.fixture
def case(tmp_path):
    destination = builder.build(tmp_path / "example")
    root = destination / "dataset"
    save(root / "calibration-context-ref.json", dict(reference(root / "calibration/context.json", root), scope="bundle"))
    (root / "validation").mkdir()
    shutil.copy2(root / "calibration/task-001/r1/validation.json", root / "validation/validation.json")
    # Remove prebuilt completed attempts so the runner must exercise its pipeline.
    shutil.rmtree(root / "calibration/task-001")
    config = json.loads((root / "calibration/effective-config.json").read_text())
    return root, config


class Solver:
    def __init__(self, root, *, infra=False, uncertain=False, patch=b"fake solver patch\n", end_reason="final"):
        self.root, self.infra, self.uncertain = root, infra, uncertain
        self.patch, self.end_reason = patch, end_reason
        self.calls = []

    async def rollout(self, request):
        self.calls.append(request)
        if self.uncertain:
            raise ConnectionError("lost HTTP response; execution may still run")
        directory = self.root / "traces" / request.attempt_id
        directory.mkdir(parents=True)
        save(directory / "trace.json", dict(seed=request.seed, request_id=request.request_id))
        (directory / "solver.patch").write_bytes(self.patch)
        if self.infra:
            return RolloutResult(directory / "trace.json", None, "infra_error",
                                 AdapterError(ErrorKind.INFRA_ERROR, "container_stopped", "known terminated", request_id=request.request_id))
        return RolloutResult(directory / "trace.json", directory / "solver.patch", self.end_reason, None)


class Grader:
    def __init__(self, *, fail=False):
        self.calls, self.fail = [], fail

    async def grade(self, request):
        self.calls.append(request)
        if self.fail:
            raise AdapterError(ErrorKind.INFRA_ERROR, "grading_down", "unavailable", request_id=request.request_id)
        tests = [{"test_id": t, "outcome": "pass" if "s101" in request.attempt_id else "fail"}
                 for t in request.grading["f2p_tests"] + request.grading["p2p_tests"]]
        return dict(schema_version=1, request_id=request.request_id, attempt_id=request.attempt_id,
                    task_id=request.grading["task_id"], task_revision=request.grading["task_revision"],
                    grading_id=request.grading["resource_id"], grading_revision=request.grading["revision"],
                    patch_sha256=request.patch["sha256"], success=all(t["outcome"] == "pass" for t in tests), tests=tests, logs=[])


def failure_evidence(request, root):
    logs = []
    for name, raw in (("patched", b"ERROR collecting tests/test_hidden.py\nE   SyntaxError: invalid syntax\n"),
                      ("unpatched", b"1 test collected\n")):
        path = root / (request.attempt_id + "-" + name + ".log")
        path.write_bytes(raw)
        logs.append(reference(path))
    return dict(schema_version=1, request_id=request.request_id, attempt_id=request.attempt_id,
                task_id=request.grading["task_id"], task_revision=request.grading["task_revision"],
                grading_id=request.grading["resource_id"], grading_revision=request.grading["revision"],
                patch_sha256=request.patch["sha256"], code="solver_patch_collection", message="Solver introduced SyntaxError",
                attribution=dict(method="unpatched_collection_succeeded", exception="SyntaxError", test_group="f2p",
                                 patched_exit_code=2, unpatched_exit_code=0, patched_log_ref=logs[0], unpatched_log_ref=logs[1]),
                logs=logs)


class AttributedGrader(Grader):
    def __init__(self, root, *, malformed=False):
        super().__init__()
        self.root, self.malformed = root, malformed

    async def grade(self, request):
        if "s101" in request.attempt_id:
            return await super().grade(request)
        self.calls.append(request)
        evidence = failure_evidence(request, self.root)
        if self.malformed:
            evidence["attribution"]["unpatched_exit_code"] = 2
        raise AdapterError(ErrorKind.TASK_FAILURE, "solver_patch_collection", evidence["message"],
                           request_id=request.request_id, evidence=evidence)


def test_attributed_failure_counts_and_keeps_verified_evidence(case):
    from taskpilot.contracts.dataset import check_calibration_summary
    root, config = case
    solver, grader = Solver(root), AttributedGrader(root)
    result = run(root, config, solver, grader)
    assert (result["valid_attempts"], result["successes"], result["admission"]) == (2, 1, "admitted")
    path = next(root.glob("calibration/task-001/*s102*/attempt.json"))
    record = json.loads(path.read_text())
    assert record["end_reason"] == "final" and record["patch_ref"] and record["trace_ref"]
    assert record["grade_ref"] is None and record["error"]["kind"] == "task_failure"
    assert record["grading_failure_ref"]
    summary_path = "calibration/task-001/summary.json"
    check_calibration_summary(root, summary_path)
    failure = root / record["grading_failure_ref"]["path"]
    failure.write_text(failure.read_text() + "\n")
    with pytest.raises(ContractError, match="SHA-256"):
        check_calibration_summary(root, summary_path)


def test_failed_control_is_not_accepted_as_solver_evidence(case):
    root, config = case
    result = run(root, config, Solver(root), AttributedGrader(root, malformed=True))
    assert result["valid_attempts"] == result["successes"] == 1
    assert result["admission"] == "incomplete"
    assert not list(root.glob("calibration/task-001/*/grading-failure.json"))


def test_failure_evidence_is_hashed_once_per_acceptance(case, monkeypatch):
    from taskpilot.adapters import interfaces
    root, config = case
    runner = CalibrationRunner(root, "tasks/task-001/r1.json", config, Solver(root), Grader())
    patch = root / "solver.patch"; patch.write_bytes(b"implementation patch\n")
    from taskpilot.adapters.interfaces import GradeRequest
    request = GradeRequest("grade-once", "attempt-once", runner.package.grading,
                           runner.package.environment, reference(patch))
    evidence = timeout_evidence(request, root)
    checked = []
    original = interfaces._artifact
    def artifact(directory, ref):
        checked.append(ref["sha256"])
        return original(directory, ref)
    monkeypatch.setattr(interfaces, "_artifact", artifact)
    runner._check_failure(dict(attempt_id=request.attempt_id, patch_ref=reference(patch, root)), evidence, request.request_id)
    assert checked == [evidence["attribution"][key]["sha256"] for key in interfaces.solver_failure_artifact_keys(evidence)]
    evidence["request_id"] = "wrong-request"
    with pytest.raises(ContractError, match="request_id"):
        runner._check_failure(dict(attempt_id=request.attempt_id, patch_ref=reference(patch, root)), evidence, request.request_id)


def test_timeout_artifact_locations_are_not_part_of_identity(case, tmp_path):
    from taskpilot.adapters.interfaces import GradeRequest, check_solver_failure_response, solver_failure_artifact_keys
    from taskpilot.contracts.bundle import load_task_package
    root, _ = case
    package = load_task_package(root, "tasks/task-001/r1.json")
    patch = root / "solver.patch"; patch.write_bytes(b"implementation patch\n")
    request = GradeRequest("grade-move", "attempt-move", package.grading, package.environment, reference(patch))
    evidence = timeout_evidence(request, root)
    archive = tmp_path / "relocated-artifacts"; archive.mkdir()
    for key in solver_failure_artifact_keys(evidence):
        old = evidence["attribution"][key]
        path = archive / (key + Path(old["path"]).suffix)
        shutil.copy2(old["path"], path)
        evidence["attribution"][key] = reference(path)
    evidence["logs"] = [evidence["attribution"][key] for key in solver_failure_artifact_keys(evidence)]
    relocated = archive / "solver.patch"; shutil.copy2(patch, relocated)
    request = GradeRequest(request.request_id, request.attempt_id, package.grading, package.environment, reference(relocated))
    check_solver_failure_response(request, evidence)
    Path(evidence["attribution"]["test_log_ref"]["path"]).write_bytes(b"changed evidence\n")
    with pytest.raises(ContractError, match="SHA-256"):
        check_solver_failure_response(request, evidence)


def test_grader_protocol_failure_never_becomes_solver_failure(case):
    root, config = case
    class BrokenGrader(Grader):
        async def grade(self, request):
            if "s101" in request.attempt_id:
                return await super().grade(request)
            raise AdapterError(ErrorKind.PROTOCOL_FAILURE, "bad_report", "Scorer failed", request_id=request.request_id)
    solver, grader = Solver(root), BrokenGrader()
    result = run(root, config, solver, grader)
    assert result['valid_attempts'] == result['successes'] == 1 and result['admission'] == 'incomplete'
    rollout = json.loads(next(root.glob('calibration/task-001/*s102*/rollout.json')).read_text())
    assert rollout['trace_ref'] and rollout['patch_ref']
    assert not list(root.glob('calibration/task-001/*s102*/attempt.json'))


@pytest.mark.parametrize("attributed", [False, True])
def test_http_grader_excludes_unproven_collection_errors(case, tmp_path, attributed):
    from taskpilot.adapters.http_grader import HTTPGrader
    from taskpilot.adapters.interfaces import GradeRequest
    root, config = case
    adapter = HTTPGrader(root, "tasks/task-001/r1.json", None, tmp_path / "audit", {})
    patch = root / "solver.patch"
    patch.write_bytes(b"implementation patch\n")
    request = GradeRequest("grade-1", "attempt-1", adapter.package.grading, adapter.package.environment, reference(patch))
    if attributed:
        evidence = failure_evidence(request, root)
        report = dict(outcome="solver_failure", logs=evidence["logs"],
                      failure={k: evidence[k] for k in ("code", "message", "attribution")})
        job = dict(state="completed", report=report)
    else:
        job = dict(state="error", report=dict(outcome="execution_error",
                   error=dict(category="protocol_failure", code="test_execution", message="Pytest exited 2")))
    adapter.execute = lambda *args: job
    with pytest.raises(AdapterError) as caught:
        asyncio.run(adapter.grade(request))
    assert caught.value.kind == (ErrorKind.TASK_FAILURE if attributed else ErrorKind.INFRA_ERROR)
    assert (caught.value.evidence is not None) == attributed


def run(root, config, solver, grader):
    return asyncio.run(CalibrationRunner(root, "tasks/task-001/r1.json", config, solver, grader).run())


def test_calibration_is_single_use_and_never_replays_calls(case):
    root, config = case
    solver, grader = Solver(root), Grader()
    runner = CalibrationRunner(root, "tasks/task-001/r1.json", config, solver, grader)
    result = asyncio.run(runner.run())
    assert (result["N"], result["valid_attempts"], result["successes"], result["admission"]) == (2, 2, 1, "admitted")
    assert [r.seed for r in solver.calls] == [101, 102]
    with pytest.raises(ContractError, match="不支持再次执行"):
        asyncio.run(runner.run())
    with pytest.raises(ContractError, match="不支持再次执行"):
        run(root, config, solver, grader)
    assert len(solver.calls) == len(grader.calls) == 2
    assert not list(root.rglob("binding.json")) and not list(root.rglob("progress.json"))


@pytest.mark.parametrize("fault", ["solver_infra", "transport", "grading"])
def test_infrastructure_failure_is_terminal_without_extra_sampling(case, fault):
    from taskpilot.contracts.dataset import check_calibration_summary
    root, config = case
    solver = Solver(root, infra=fault == "solver_infra", uncertain=fault == "transport")
    grader = Grader(fail=fault == "grading")
    result = run(root, config, solver, grader)
    assert result["N"] == 2 and result["valid_attempts"] == result["successes"] == 0
    assert result["admission"] == "incomplete" and len(solver.calls) == 2
    assert len(grader.calls) == (2 if fault == "grading" else 0)
    if fault != "solver_infra":
        assert result["attempts"] == []
        assert len(json.loads((root / "calibration/task-001/errors.json").read_text())["failures"]) == 2
    if fault == "grading":
        assert len(list(root.glob("calibration/task-001/*/rollout.json"))) == 2
        assert len(list(root.glob("calibration/task-001/*/solver.patch"))) == 2
    check_calibration_summary(root, "calibration/task-001/summary.json")


def test_rollout_observer_cannot_reduce_the_N_dispatch(case):
    root, config = case
    solver, grader = Solver(root), Grader()
    observed = []
    def observe():
        observed.append(1)
        return False  # Reporting callback is not a dispatch gate.
    runner = CalibrationRunner(root, "tasks/task-001/r1.json", config, solver, grader, on_rollout=observe)
    result = asyncio.run(runner.run())
    assert len(observed) == len(solver.calls) == len(grader.calls) == 2
    assert result['N'] == result['valid_attempts'] == 2


def timeout_job(adapter, request, *, group="f2p", code="execution_timeout", stage=None, returncode=-9):
    from swe_grader.protocol import binding
    from swe_grader.service import failure_report
    wire = adapter.request(request.attempt_id, request.patch)
    stage = stage or group + "-test"
    log = adapter.output_root / (request.attempt_id + "-" + stage + ".log")
    log.write_text("bash: line 3: 385 Aborted (core dumped) python -m pytest\n" if returncode == 134
                   else "Test command stalled until execution deadline\n")
    report = failure_report("job-timeout", wire, code, "Execution deadline exceeded")
    report.update(logs=[reference(log)], steps=[dict(label=stage, returncode=returncode)], cleanup_error=None)
    return dict(schema_version=1, job_id="job-timeout", binding=binding(wire), state="error", report=report)


def timeout_evidence(request, root):
    path = f"tasks/{request.grading['task_id']}/r{request.grading['task_revision']}.json"
    adapter = RealHTTPGrader(root, path, None, root / "timeout-audit",
                             dict(timeout_s=900, cpus=1, memory_mb=256))
    job = timeout_job(adapter, request)
    adapter.execute = lambda *args: job
    # Helper is used inside asynchronous fake grading boundaries.
    from taskpilot.calibration import save
    saved = adapter.output_root / (request.attempt_id + ".json")
    save(saved, job)
    proof = dict(method="validated_task_test_timeout", test_group="f2p",
                 validation_ref=reference(root / "validation/validation.json"),
                 report_ref=reference(saved), test_log_ref=job["report"]["logs"][-1])
    return dict(schema_version=1, request_id=request.request_id, attempt_id=request.attempt_id,
                task_id=request.grading["task_id"], task_revision=request.grading["task_revision"],
                grading_id=request.grading["resource_id"], grading_revision=request.grading["revision"],
                patch_sha256=request.patch["sha256"], code="solver_test_timeout", message="Execution deadline exceeded",
                attribution=proof, logs=[proof[k] for k in ("validation_ref", "report_ref", "test_log_ref")])


@pytest.mark.parametrize("group", ["f2p", "p2p"])
@pytest.mark.parametrize("termination,returncode", [
    ("timeout", -9), ("killed", 137), ("killed", -9), ("crashed", 134),
])
def test_http_test_failure_counts_zero_and_keeps_evidence(case, group, termination, returncode):
    from taskpilot.contracts.dataset import check_calibration_summary
    root, config = case
    adapter = RealHTTPGrader(root, "tasks/task-001/r1.json", None, root / "timeout-audit",
                             dict(timeout_s=900, cpus=1, memory_mb=256))
    normal, calls = Grader(), []
    adapter.execute = lambda attempt, patch: timeout_job(
        adapter, request_for(attempt, patch), group=group, returncode=returncode,
        code="execution_timeout" if termination == "timeout" else group + "-test_failed")
    from taskpilot.adapters.interfaces import GradeRequest
    def request_for(attempt, patch):
        return GradeRequest("transport", attempt, adapter.package.grading, adapter.package.environment, patch)
    class TimeoutGrader:
        async def grade(self, request):
            calls.append(request)
            return await normal.grade(request) if "s101" in request.attempt_id else await adapter.grade(request)
    grader, solver = TimeoutGrader(), Solver(root)
    result = run(root, config, solver, grader)
    assert (result["valid_attempts"], result["successes"], result["admission"]) == (2, 1, "admitted")
    check_calibration_summary(root, "calibration/task-001/summary.json")
    record_path = next(root.glob("calibration/task-001/*s102*/attempt.json"))
    record = json.loads(record_path.read_text())
    assert record["error"]["code"] == "solver_test_" + termination and record["grade_ref"] is None
    assert record["patch_ref"] and record["trace_ref"] and record["grading_failure_ref"]
    assert len(calls) == len(solver.calls) == 2
    evidence = json.loads((root / record["grading_failure_ref"]["path"]).read_text())
    Path(evidence["attribution"]["test_log_ref"]["path"]).write_text("tampered\n")
    with pytest.raises(ContractError, match="SHA-256"):
        check_calibration_summary(root, "calibration/task-001/summary.json")


@pytest.mark.parametrize("fault", ["prepare", "completed_command", "service_interrupted", "cleanup_error",
                                    "no_validation", "invalid_validation", "wrong_revision"])
@pytest.mark.parametrize("termination", ["timeout", "killed", "crashed"])
def test_test_failure_policy_excludes_infrastructure_and_unvalidated_tasks(case, fault, termination):
    from taskpilot.adapters.interfaces import GradeRequest
    root, _ = case
    adapter = RealHTTPGrader(root, "tasks/task-001/r1.json", None, root / "timeout-audit",
                             dict(timeout_s=900, cpus=1, memory_mb=256))
    patch = root / "solver.patch"; patch.write_bytes(b"implementation patch\n")
    request = GradeRequest("grade-timeout", "attempt-timeout", adapter.package.grading,
                           adapter.package.environment, reference(patch))
    job = timeout_job(adapter, request, stage="create" if fault == "prepare" else None,
                      returncode=0 if fault == "completed_command" else (
                          -9 if termination == "timeout" else (137 if termination == "killed" else 134)),
                      code=fault if fault in {"service_interrupted", "cleanup_error"} else (
                          "execution_timeout" if termination == "timeout" else "f2p-test_failed"))
    validation = root / "validation/validation.json"
    if fault == "no_validation":
        validation.unlink()
    elif fault in {"invalid_validation", "wrong_revision"}:
        record = json.loads(validation.read_text())
        record.update(valid=False) if fault == "invalid_validation" else record.update(task_revision=2)
        save(validation, record)
    adapter.execute = lambda *args: job
    with pytest.raises(AdapterError) as caught:
        asyncio.run(adapter.grade(request))
    assert caught.value.kind == ErrorKind.INFRA_ERROR and caught.value.evidence is None


def prepare_job(adapter, request):
    from swe_grader.protocol import binding
    from swe_grader.service import failure_report
    wire = adapter.request(request.attempt_id, request.patch)
    log = adapter.output_root / (request.attempt_id + "-environment-prepare.log")
    log.write_text("  File \"/testbed/package/source.py\", line 4\n    value = 1\nIndentationError: unexpected indent\n")
    report = failure_report("job-prepare", wire, "environment_prepare_failed", "Editable install failed")
    report.update(logs=[reference(log)], steps=[dict(label="environment-prepare", returncode=1)], cleanup_error=None)
    return dict(schema_version=1, job_id="job-prepare", binding=binding(wire), state="error", report=report)


def test_validated_patch_prepare_failure_counts_zero(case):
    from taskpilot.adapters.interfaces import GradeRequest
    root, config = case
    adapter = RealHTTPGrader(root, "tasks/task-001/r1.json", None, root / "prepare-audit",
                             dict(timeout_s=900, cpus=1, memory_mb=256))
    normal = Grader()
    class PrepareGrader:
        async def grade(self, request):
            if "s101" in request.attempt_id:
                return await normal.grade(request)
            adapter.execute = lambda *args: prepare_job(adapter, request)
            return await adapter.grade(request)
    result = run(root, config, Solver(root), PrepareGrader())
    assert (result["valid_attempts"], result["successes"], result["admission"]) == (2, 1, "admitted")
    record = json.loads(next(root.glob("calibration/task-001/*s102*/attempt.json")).read_text())
    assert record["error"]["code"] == "solver_patch_prepare"
    evidence = json.loads((root / record["grading_failure_ref"]["path"]).read_text())
    assert evidence["attribution"]["exception"] == "IndentationError"


def test_patch_export_failure_counts_zero_without_grading(case):
    from taskpilot.contracts.dataset import check_calibration_summary
    from taskpilot.contracts.shapes import validate_document
    root, config = case
    class ExportFailureSolver(Solver):
        async def rollout(self, request):
            result = await super().rollout(request)
            if "s102" in request.attempt_id:
                return RolloutResult(result.trace_path, None, "final", AdapterError(
                    ErrorKind.TASK_FAILURE, "patch_export", "export failed", request_id=request.request_id))
            return result
    solver, grader = ExportFailureSolver(root), Grader()
    result = run(root, config, solver, grader)
    assert (result["valid_attempts"], result["successes"], result["admission"]) == (2, 1, "admitted")
    check_calibration_summary(root, "calibration/task-001/summary.json")
    record_path = next(root.glob("calibration/task-001/*s102*/attempt.json"))
    record = json.loads(record_path.read_text())
    assert record["end_reason"] == "final" and record["trace_ref"]
    assert record["error"]["code"] == "patch_export" and record["error"]["kind"] == "task_failure"
    assert record["patch_ref"] is None and record["grade_ref"] is None
    assert "grading_failure_ref" not in record
    assert len(solver.calls) == 2 and len(grader.calls) == 1
    for key, value in (("trace_ref", None), ("patch_ref", record["trace_ref"]),
                       ("grade_ref", record["trace_ref"]), ("grading_failure_ref", record["trace_ref"])):
        malformed = dict(record, **{key: value})
        with pytest.raises(ContractError):
            validate_document("attempt-record", malformed)


def test_freeze_context_copies_config_and_rejects_input_changes(case):
    root, config = case
    original = root / "calibration/effective-config.json"
    assert freeze_context(root, original).config == config
    before = (root / "context/calibration-context.json").read_bytes()
    assert freeze_context(root, original).config == config
    assert (root / "context/calibration-context.json").read_bytes() == before
    changed = deepcopy(config)
    changed["run_id"] = "different"
    save(original, changed)
    with pytest.raises(ContractError, match="冻结文件"):
        freeze_context(root, original)


def test_freeze_context_never_scans_pool_but_checks_index_digest(case, monkeypatch):
    from taskpilot.contracts import runtime
    root, config = case
    original = root / "calibration/effective-config.json"
    scans = []
    check = runtime.check_environment_index

    def scan(path):
        scans.append(path)
        return check(path)

    monkeypatch.setattr(runtime, "check_environment_index", scan)
    # Neither standalone calibration nor round startup walks the entire pool.
    checked = freeze_context(root, original)
    freeze_context(root, original)
    assert len(scans) == 0
    assert freeze_context(root, original, checked_config=checked.config).config == config
    assert freeze_context(root, original, checked_config=checked.config).config == config
    assert len(scans) == 0
    index = Path(config["inputs"]["environment_index"]["path"])
    index.write_bytes(index.read_bytes() + b"\n")
    with pytest.raises(ContractError, match="SHA-256"):
        freeze_context(root, original, checked_config=checked.config)


def test_freeze_context_rejects_config_changed_after_round_check(case):
    root, config = case
    original = root / "calibration/effective-config.json"
    checked = freeze_context(root, original)
    changed = deepcopy(config)
    changed["run_id"] = "different"
    save(original, changed)
    with pytest.raises(ContractError, match="整轮已检查配置"):
        freeze_context(root, original, checked_config=checked.config)


@pytest.mark.parametrize("calls,wire,expected", [
    (1, [{"prompt_tokens": 10, "sampling": {"max_tokens": 128}}], "max_tokens"),
    (1, [{"prompt_tokens": 900, "sampling": {"max_tokens": 124}}], "max_context"),
    (2, [{"prompt_tokens": 10, "sampling": {"max_tokens": 128}}], "max_context"),
    (1, [], "max_context"),
])
def test_context_limit_uses_actual_token_request(calls, wire, expected):
    assert normalized_end_reason("max_tokens", calls, wire, {"max_context_tokens": 1024}) == expected


def test_payload_projects_no_private_resources_and_uses_attempt_environment(case):
    root, config = case
    from taskpilot.adapters.interfaces import RolloutRequest
    from taskpilot.contracts.bundle import load_task_package, solver_row
    cp = config["inputs"]["checkpoint"]
    package = load_task_package(root, "tasks/task-001/r1.json")
    request = RolloutRequest("req-1", "attempt-1", solver_row(package), cp, 101,
                             config["calibration"]["sampling"], config["calibration"]["budget"])
    payload = hermes_payload(request, "http://policy/v1", "policy", "EMPTY")
    task = payload["tasks"][0]
    assert task["task_id"] == task["rollout_id"] == "attempt-1"
    assert not {"gold_patch_ref", "grading_ref", "provenance_ref", "source", "docker_volumes"} & task.keys()
    assert "git clean -fd" in task["docker_init_command"]
    assert not task["docker_init_command"].startswith("bash -lc")
    assert payload["reward_mode"] == "none" and payload["top_k"] == -1


def test_export_includes_committed_and_untracked_source_against_base(tmp_path):
    import base64
    import subprocess
    repo = tmp_path / "git-repo"
    repo.mkdir()
    def git(*args):
        return subprocess.check_output(["git", "-C", str(repo), *args], stderr=subprocess.DEVNULL)
    git("init")
    git("config", "user.name", "Test")
    git("config", "user.email", "test@example.invalid")
    (repo / "existing.py").write_text("old = True\n")
    git("add", ".")
    git("commit", "-m", "base")
    base = git("rev-parse", "HEAD").decode().strip()
    (repo / "existing.py").write_text("new = True\n")
    git("add", ".")
    git("commit", "-m", "solver committed change")
    (repo / "new.py").write_text("created = True\n")
    response = json.loads(subprocess.check_output(["bash", "-lc", export_command(base)], cwd=repo))
    patch = base64.b64decode(response["patch_b64"])
    git("reset", "--hard", base)
    git("clean", "-fd")
    subprocess.run(["git", "apply", "-"], input=patch, cwd=repo, check=True)
    assert (repo / "existing.py").read_text() == "new = True\n"
    assert (repo / "new.py").read_text() == "created = True\n"


def test_two_N8_calibrations_submit_all_rollouts_and_grades_without_gates(case, tmp_path):
    root, base_config = case
    second = tmp_path / 'second-bundle'
    shutil.copytree(root, second)
    tracker = dict(rollouts=0, grades=0)

    async def exercise():
        all_rollouts, release_rollouts, all_grades, release_grades = (asyncio.Event() for _ in range(4))
        class ConcurrentSolver(Solver):
            async def rollout(self, request):
                tracker['rollouts'] += 1
                if tracker['rollouts'] == 16: all_rollouts.set()
                await release_rollouts.wait()
                return await super().rollout(request)
        class ConcurrentGrader(Grader):
            async def grade(self, request):
                tracker['grades'] += 1
                if tracker['grades'] == 16: all_grades.set()
                await release_grades.wait()
                return await super().grade(request)
        runners = []
        for index, bundle in enumerate([root, second]):
            config = deepcopy(base_config)
            config['run_id'] = 'ungated-' + str(index)
            config['calibration'].update(N=8, seeds=list(range(101, 109)))
            effective = bundle / 'calibration/effective-config.json'
            save(effective, config)
            context_path = bundle / 'calibration/context.json'
            context = json.loads(context_path.read_text())
            context['run_config_ref'] = reference(effective, bundle)
            save(context_path, context)
            save(bundle / "calibration-context-ref.json", dict(reference(context_path, bundle), scope="bundle"))
            runners.append(CalibrationRunner(bundle, 'tasks/task-001/r1.json', config,
                           ConcurrentSolver(bundle), ConcurrentGrader()))
        futures = [asyncio.create_task(r.run()) for r in runners]
        try:
            await asyncio.wait_for(all_rollouts.wait(), 5)
            release_rollouts.set()
            await asyncio.wait_for(all_grades.wait(), 5)
        finally:
            release_rollouts.set()
            release_grades.set()
        return await asyncio.gather(*futures)
    summaries = asyncio.run(exercise())
    assert tracker == dict(rollouts=16, grades=16)
    assert all(s['N'] == s['valid_attempts'] == 8 for s in summaries)
