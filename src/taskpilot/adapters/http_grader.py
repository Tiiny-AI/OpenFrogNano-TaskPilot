"""TaskPilot records around the shared, lightweight swe-grader client."""

from taskpilot.async_io import run_blocking
from pathlib import Path
import uuid

from taskpilot.adapters.interfaces import (AdapterError, GradeRequest, check_grade_response,
                                           check_solver_failure_response,
                                           patch_prepare_failure, test_crashed_group,
                                           test_timeout_group, test_killed_group)
from taskpilot.contracts.bundle import load_task_package, read_json_file
from taskpilot.lifecycle import ErrorKind


class HTTPGrader:
    def __init__(self, bundle_root, task_path, client, output_root, execution):
        self.root = Path(bundle_root).resolve()
        self.task_path = task_path
        self.package = load_task_package(self.root, task_path)
        self.client, self.execution = client, dict(execution)
        self.output_root = Path(output_root).resolve()
        self.output_root.mkdir(parents=True, exist_ok=True)

    def request(self, attempt_id, patch=None):
        task = self.package.task
        env_ref = task["environment_ref"]
        grading_ref = task["grading_ref"]
        grading_path = self.root / grading_ref["path"]
        _, grading_sha = read_json_file(grading_path)
        return dict(schema_version=1, attempt_id=attempt_id, mode="baseline" if patch is None else "patch",
                    task_id=task["task_id"], task_revision=task["revision"],
                    environment_ref=dict(env_ref, path=str(self.root / env_ref["path"])),
                    grading_ref=dict(grading_ref, path=str(grading_path), sha256=grading_sha),
                    patch_ref=patch, execution=self.execution)

    def execute(self, attempt_id, patch=None):
        from swe_grader.client import ClientError
        from swe_grader.protocol import ProtocolError, encode
        request = self.request(attempt_id, patch)
        call_start = len(self.client.calls)
        audit_id = uuid.uuid4().hex
        audit = dict(request=request, job=None, error=None, calls=[])
        try:
            job = self.client.evaluate(request)
            audit["job"] = job
            report = job["report"]
            if report["outcome"] == "tests_complete":
                expected = set(self.package.grading["f2p_tests"] + self.package.grading["p2p_tests"])
                actual = {test['test_id'] for test in report['tests']}
                pending = ('hidden_test_files' in self.package.grading and 'authored_tests' not in self.package.grading)
                if pending:
                    authored = actual - expected
                    files = set(self.package.grading['hidden_test_files'])
                    if (not expected <= actual or not authored or
                            {t.split('::')[0] for t in authored} != files):
                        raise ProtocolError('response_tests', 'Response does not cover every hidden file and original P2P', 502)
                elif actual != expected:
                    raise ProtocolError("response_tests", "Response tests differ from authoritative selection", 502)
            return job
        except (ClientError, ProtocolError) as exc:
            audit["error"] = dict(code=exc.code, message=str(exc))
            raise
        finally:
            audit["calls"] = self.client.calls[call_start:]
            (self.output_root / (audit_id + ".json")).write_bytes(encode(audit))

    async def grade(self, request: GradeRequest) -> dict:
        from swe_grader.client import ClientError
        from swe_grader.protocol import ProtocolError
        if 'hidden_test_files' in self.package.grading and 'authored_tests' not in self.package.grading:
            raise AdapterError(ErrorKind.INVALID_TASK, 'unvalidated_selection', 'Hidden tests have not been classified by validation', request_id=request.request_id)
        if request.grading != self.package.grading or request.environment != self.package.environment:
            raise AdapterError(ErrorKind.INVALID_TASK, "request_identity", "GradeRequest differs from adapter task package", request_id=request.request_id)
        try:
            job = await run_blocking(self.execute, request.attempt_id, request.patch)
        except (ClientError, ProtocolError) as exc:
            raise AdapterError(ErrorKind.INFRA_ERROR, exc.code, str(exc), request_id=request.request_id) from exc
        report = job["report"]
        group = None
        failure_code = method = None
        for code, evidence_method, classifier in (
            ("solver_test_timeout", "validated_task_test_timeout", test_timeout_group),
            ("solver_test_killed", "validated_task_test_killed", test_killed_group),
            ("solver_test_crashed", "validated_task_test_crashed", test_crashed_group),
        ):
            group = classifier(job)
            if group is not None:
                failure_code, method = code, evidence_method
                break
        preparation = patch_prepare_failure(job) if group is None else None
        if group is not None or preparation is not None:
            # Baseline/gold validation uses execute(), never this solver policy.
            from taskpilot.calibration import reference, save
            from taskpilot.contracts.dataset import _Reader, _validation
            from taskpilot.contracts.shapes import ContractError
            validation_path = self.root / "validation/validation.json"
            try:
                validation_ref = reference(validation_path, self.root)
                _validation(_Reader(self.root), validation_ref, self.package,
                            read_json_file(self.root / self.task_path)[1])
            except (ContractError, OSError):
                # Without prior executable validation the failure is unclassified.
                group = preparation = None
            if group is not None or preparation is not None:
                if preparation is not None:
                    failure_code, method = "solver_patch_prepare", "validated_task_prepare_failed"
                path = self.output_root / (failure_code + "-" + uuid.uuid4().hex + ".json")
                save(path, job, exclusive=True)
                if preparation is not None:
                    proof = dict(method=method, exception=preparation[0],
                                 validation_ref=reference(validation_path), report_ref=reference(path),
                                 prepare_log_ref=preparation[1])
                    proof_logs = ("validation_ref", "report_ref", "prepare_log_ref")
                else:
                    proof = dict(method=method, test_group=group,
                                 validation_ref=reference(validation_path), report_ref=reference(path),
                                 test_log_ref=report["logs"][-1])
                    proof_logs = ("validation_ref", "report_ref", "test_log_ref")
                evidence = dict(schema_version=1, request_id=request.request_id, attempt_id=request.attempt_id,
                                task_id=request.grading["task_id"], task_revision=request.grading["task_revision"],
                                grading_id=request.grading["resource_id"], grading_revision=request.grading["revision"],
                                patch_sha256=request.patch["sha256"], code=failure_code,
                                message=report["error"]["message"], attribution=proof,
                                logs=[proof[k] for k in proof_logs])
                check_solver_failure_response(request, evidence)
                raise AdapterError(ErrorKind.TASK_FAILURE, evidence["code"], evidence["message"],
                                   request_id=request.request_id, evidence=evidence)
        if report["outcome"] == "solver_failure":
            failure = report["failure"]
            evidence = dict(schema_version=1, request_id=request.request_id, attempt_id=request.attempt_id,
                            task_id=request.grading["task_id"], task_revision=request.grading["task_revision"],
                            grading_id=request.grading["resource_id"], grading_revision=request.grading["revision"],
                            patch_sha256=request.patch["sha256"], code=failure["code"], message=failure["message"],
                            attribution=failure["attribution"], logs=report["logs"])
            check_solver_failure_response(request, evidence)
            raise AdapterError(ErrorKind.TASK_FAILURE, failure["code"], failure["message"],
                               request_id=request.request_id, evidence=evidence)
        if job["state"] == "error" or report["outcome"] == "patch_rejected":
            error = report.get("error")
            # Only the separate, evidenced solver_failure outcome proves a
            # collection failure belongs in the solver denominator. A grader
            # protocol error is a scoring fault, including standalone calibration.
            kind = ErrorKind.TASK_FAILURE if report["outcome"] == "patch_rejected" else (
                ErrorKind.INVALID_TASK if error["category"] == "invalid_task" else ErrorKind.INFRA_ERROR)
            raise AdapterError(kind, error["code"] if error else "patch_rejected", error["message"] if error else "Patch cannot apply to pinned base", request_id=request.request_id)
        result = dict(schema_version=1, request_id=request.request_id, attempt_id=request.attempt_id,
                      task_id=request.grading["task_id"], task_revision=request.grading["task_revision"],
                      grading_id=request.grading["resource_id"], grading_revision=request.grading["revision"],
                      patch_sha256=request.patch["sha256"], success=report["success"], tests=report["tests"], logs=report["logs"])
        check_grade_response(request, result)
        return result

    def gold_artifact(self):
        ref = self.package.gold["patch"]
        return dict(ref, path=str(self.root / ref["path"]))
