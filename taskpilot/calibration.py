"""Single-use calibration without client concurrency gates or retries."""

import asyncio
import hashlib
import json
from pathlib import Path
import time
import uuid

from taskpilot.adapters.interfaces import (AdapterError, GradeRequest, RolloutRequest, check_grade_response,
                                           check_solver_failure_response, EVIDENCED_GRADING_FAILURE_CODES,
                                           VALIDATED_GRADING_FAILURE_CODES)
from taskpilot.contracts.bundle import _artifact, load_task_package, read_json_file, solver_row
from taskpilot.contracts.dataset import (CONTEXT_LINK, CONTEXT_PATH, CalibrationContext, _Reader, _context,
                                        check_calibration_summary, load_calibration_context)
from taskpilot.contracts.shapes import ContractError, validate_document
from taskpilot.lifecycle import (ErrorKind, admission_decision, admission_target, attempt_counts,
                                 calibration_metric, required_final_successes)


def encoded(data):
    return (json.dumps(data, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)+"\n").encode()


def save(path, data, *, exclusive=False):
    raw = encoded(data)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb" if exclusive else "wb") as stream:
        stream.write(raw)
        stream.flush()
    # Read back instead of assuming shared-FUSE atomic/transactional semantics.
    if path.read_bytes() != raw:
        raise ContractError(f"Record write verification failed: {path}")


def reference(path, root=None):
    path = Path(path).resolve(strict=True)
    return dict(path=path.relative_to(root).as_posix() if root else str(path),
                sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def freeze_context(root, config_path, *, checked_config=None, shared_config=False) -> CalibrationContext:
    """Archive and load one approved calibration context at the run root.

    Existing archived inputs must match byte for byte.
    Round controllers may supply their checked config for identity binding.
    Direct input SHA checks still run; startup never scans the full pool.
    """
    from taskpilot.config import check_run_inputs
    root = Path(root).resolve()
    config, _ = read_json_file(config_path)
    validate_document("run-config", config)
    if checked_config is not None and config != checked_config:
        raise ContractError("Calibration configuration differs from the validated round configuration")
    check_run_inputs(config)

    def copy(source, destination):
        source, destination = Path(source), Path(destination)
        data = source.read_bytes()
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists():
            if destination.read_bytes() != data:
                raise ContractError(f"Frozen file already contains different data: {destination}. Create a new run")
        else:
            with destination.open("xb") as stream:
                stream.write(data)

    context = root / ("pipeline/context" if shared_config else "context")
    if not shared_config:
        copy(config_path, context / "run-config.json")
    document = dict(schema_version=1,
                    run_config_ref=reference(config_path if shared_config else context / "run-config.json", root))
    destination = context / 'calibration-context.json'
    if destination.exists():
        if read_json_file(destination)[0] != document:
            raise ContractError("Existing calibration context differs. Create a new run")
    else:
        save(destination, document, exclusive=True)
    return _context(_Reader(root), dict(reference(destination, root), scope="run"))


class CalibrationRunner:
    def __init__(self, bundle_root, task_path, config, solver, grader, *, context: CalibrationContext | None = None,
                 on_rollout=None):
        self.root, self.task_path = Path(bundle_root).resolve(), task_path
        validate_document("run-config", config)
        self.config, self.solver, self.grader = config, solver, grader
        self.on_rollout = on_rollout
        self.package = load_task_package(self.root, task_path)
        self.context = context if context is not None else load_calibration_context(self.root)
        self.checkpoint = self.context.checkpoint
        if self.context.config != config:
            raise ContractError("Cannot change the configuration of an existing run")
        if self.context.reference["scope"] == "run":
            if self.root == self.context.root or not self.root.is_relative_to(self.context.root):
                raise ContractError("Task bundle must be inside the owning run context directory")
        elif self.root != self.context.root:
            raise ContractError("Bundle context must be inside the current bundle")
        self.validation_path = self.root / "validation/validation.json"
        self.record_root = self.root / "calibration" / self.package.task["task_id"]
        if self.record_root.exists():
            raise ContractError("Calibration directory already exists. Create a new run to calibrate again")
        _, task_sha = read_json_file(self.root / task_path)
        identities = {kind: digest for kind, _, _, digest in self.package.identities}
        self.identity = dict(schema_version=1, task_id=self.package.task["task_id"],
                            task_revision=self.package.task["revision"], task_sha256=task_sha,
                            run_config_sha256=self.context.document["run_config_ref"]["sha256"], grading_sha256=identities["grading"])
        from taskpilot.contracts.dataset import _Reader, _validation
        self.validation_ref = reference(self.validation_path, self.root)
        _validation(_Reader(self.root), self.validation_ref, self.package, task_sha)
        if context is not None:
            save(self.root / CONTEXT_LINK, self.context.reference, exclusive=True)

    def _attempt_id(self, seed):
        revision = self.package.task['revision']
        suffix = "" if revision == 1 else f"-r{revision}"
        return f"{self.config['run_id']}-{self.package.task['task_id']}{suffix}-s{seed}"

    def _check_failure(self, record, failure, request_id):
        patch = dict(record["patch_ref"], path=str(_artifact(self.root, record["patch_ref"])))
        check_solver_failure_response(GradeRequest(request_id, record["attempt_id"],
                                                  self.package.grading, self.package.environment, patch), failure)
        if failure["code"] in VALIDATED_GRADING_FAILURE_CODES:
            if failure["attribution"]["validation_ref"]["sha256"] != self.validation_ref["sha256"]:
                raise ContractError("Solver failure evidence is not bound to the validation record for this task")

    async def _attempt(self, seed):
        attempt_id = self._attempt_id(seed)
        directory = self.record_root / attempt_id
        directory.mkdir()
        if ensure_ready := getattr(self.solver, "ensure_ready", None):
            ensure_ready()
        request_id = "rollout-" + uuid.uuid4().hex
        request = RolloutRequest(request_id, attempt_id, solver_row(self.package), self.checkpoint,
                                 seed, self.config["calibration"]["sampling"], self.config["calibration"]["budget"])
        result = await self.solver.rollout(request)
        trace = reference(result.trace_path) if result.trace_path else None
        patch = None
        if result.patch_path:
            destination = directory / "solver.patch"
            if destination.resolve() != result.patch_path.resolve():
                with destination.open("xb") as stream:
                    stream.write(result.patch_path.read_bytes())
            patch = reference(destination, self.root)
        error = dict(kind=result.error.kind.value, code=result.error.code, message=str(result.error)) if result.error else None
        record = dict(self.identity, attempt_id=attempt_id, request_id=request_id, seed=seed,
                      end_reason=result.end_reason, trace_ref=trace, patch_ref=patch, grade_ref=None, error=error)
        # Archive the finished rollout even if scoring fails. This file is never
        # read by the scheduler and cannot trigger another solver/grader call.
        save(directory / "rollout.json", record, exclusive=True)
        grade = None
        if record["patch_ref"] is not None and record["end_reason"] not in {"infra_error", "protocol_failure"}:
            grade_id = "grade-" + uuid.uuid4().hex
            try:
                grade = await self.grader.grade(GradeRequest(
                    grade_id, attempt_id, self.package.grading, self.package.environment,
                    dict(patch, path=str(self.root / patch["path"]))))
            except AdapterError as exc:
                if exc.kind == ErrorKind.TASK_FAILURE and exc.code in EVIDENCED_GRADING_FAILURE_CODES:
                    if exc.evidence is None:
                        raise ContractError("An attributed solver failure requires grading evidence") from exc
                    failure = exc.evidence
                    self._check_failure(record, failure, grade_id)
                    failure_path = directory / "grading-failure.json"
                    save(failure_path, failure, exclusive=True)
                    record.update(error=dict(kind="task_failure", code=failure["code"], message=failure["message"]),
                                  grading_failure_ref=reference(failure_path, self.root))
                elif exc.kind in {ErrorKind.INFRA_ERROR, ErrorKind.INVALID_TASK}:
                    raise
                elif exc.kind == ErrorKind.PROTOCOL_FAILURE:
                    raise AdapterError(ErrorKind.INFRA_ERROR, exc.code, str(exc), request_id=exc.request_id) from exc
                else:
                    record["patch_ref"] = None
            if grade:
                check_grade_response(GradeRequest(grade_id, attempt_id, self.package.grading, self.package.environment,
                                                  dict(patch, path=str(self.root / patch["path"]))), grade)
                save(directory / "grade.json", grade, exclusive=True)
                record["grade_ref"] = reference(directory / "grade.json", self.root)
        validate_document("attempt-record", record)
        if record["end_reason"] != "infra_error" and record["trace_ref"] is None:
            raise ContractError("A valid attempt requires a complete trajectory")
        save(directory / "attempt.json", record, exclusive=True)
        return record, grade

    async def run(self):
        # Claim this calibration once, before any external call. Existing output
        # is never loaded or overwritten, including after a failed execution.
        try:
            self.record_root.mkdir(parents=True)
        except FileExistsError as exc:
            raise ContractError("Calibration directory already exists. Create a new run to calibrate again") from exc
        failures = []

        async def slot(seed):
            if self.on_rollout is not None:
                self.on_rollout()
            try:
                return await self._attempt(seed)
            except Exception as exc:
                failures.append(dict(seed=seed, attempt_id=self._attempt_id(seed),
                                     message=f"{type(exc).__name__}: {exc}"))
                return None
            except asyncio.CancelledError:
                if asyncio.current_task().cancelling():
                    raise
                failures.append(dict(seed=seed, attempt_id=self._attempt_id(seed), message='Rollout episode cancelled'))
                return None

        results = await asyncio.gather(*(slot(seed) for seed in self.config["calibration"]["seeds"]))
        admission = self.config['admission']
        metric = calibration_metric(admission)
        records, valid, successes, final_successes, truncated_successes = [], 0, 0, 0, 0
        for result in results:
            if result is None:
                continue
            record, grade = result
            good, success, final, truncated = attempt_counts(record, grade, metric=metric)
            records.append(reference(self.record_root / record["attempt_id"] / "attempt.json", self.root))
            valid += int(good)
            successes += int(success)
            final_successes += int(final)
            truncated_successes += int(truncated)
        save(self.record_root / "errors.json", dict(failures=failures), exclusive=True)
        n = self.config["calibration"]["N"]
        minimum = admission.get('min_final_successes')
        require_final_majority = admission.get('require_final_majority', False)
        scored_counts = 'success_metric' in admission or require_final_majority
        decision = admission_decision(n, valid, successes, admission_target(admission['iteration'], admission.get('success_counts')),
            final_successes=final_successes, min_final_successes=minimum, require_final_majority=require_final_majority)
        summary = {k: self.identity[k] for k in ("schema_version", "task_id", "task_revision", "task_sha256", "grading_sha256")}
        summary.update(context_ref=self.context.reference, validation_ref=reference(self.validation_path, self.root),
                       attempts=records, N=n, valid_attempts=valid, successes=successes, admission=decision,
                       reason=f"{successes}/{n}; {decision}" + ("; errors: " + "; ".join(f["message"] for f in failures) if failures else ""))
        if minimum is not None or scored_counts:
            summary.update(final_successes=final_successes, truncated_successes=truncated_successes)
            required = required_final_successes(successes, minimum, require_final_majority)
            summary['reason'] += f'; final={final_successes} (minimum={required}); truncated={truncated_successes}'
        if scored_counts:
            summary.update(success_metric=metric, graded_successes=final_successes+truncated_successes)
            summary['reason'] += f'; success_metric={metric}'
        validate_document("calibration-summary", summary)
        destination = self.record_root / "summary.json"
        save(destination, summary, exclusive=True)
        check_calibration_summary(self.root, destination.relative_to(self.root).as_posix())
        return summary
