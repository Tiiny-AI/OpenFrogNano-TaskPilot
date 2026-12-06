"""Validate exact baseline/gold behavior, never infer it from aggregate success."""

from taskpilot.async_io import run_blocking
import hashlib
import json
import uuid

from taskpilot.contracts.bundle import read_json_file, load_task_package, solver_row
from taskpilot.contracts.shapes import validate_document


class ExecutableValidator:
    def __init__(self, grader):
        self.grader = grader

    def classify(self, baseline, gold):
        """Derive selection from the two authoritative executions; do not rerun."""
        package = self.grader.package
        grading = package.grading
        fixed = grading['p2p_tests']
        authored = [t for t in baseline if t not in set(fixed)]
        if (set(baseline) != set(gold) or not set(fixed) <= set(baseline)
                or {t.split('::')[0] for t in authored} != set(grading['hidden_test_files'])
                or any(baseline[t] not in {'pass', 'fail'} or gold[t] != 'pass' for t in authored)
                or any(baseline[t] != 'pass' or gold[t] != 'pass' for t in fixed)):
            raise ValueError('Baseline/gold must cover the same complete hidden inventory; gold and original P2P must pass')
        f2p = [t for t in authored if baseline[t] == 'fail']
        p2p = fixed + [t for t in authored if baseline[t] == 'pass']
        if not f2p:
            raise ValueError('At least one hidden test must fail on baseline and pass on gold')
        finalized = dict(grading, revision=grading['revision'] + 1,
                         authored_tests=authored, f2p_tests=f2p, p2p_tests=p2p)
        validate_document('grading', finalized)
        return finalized

    def finalize(self, finalized, jobs, input_sha):
        """Bind the derived manifest and preserve the pre-classification evidence."""
        grader = self.grader
        raw = (json.dumps(finalized, ensure_ascii=False, indent=2) + '\n').encode()
        digest = hashlib.sha256(raw).hexdigest()
        receipt = dict(schema_version=1, input_grading_sha256=input_sha, grading_sha256=digest,
            hidden_test_files=finalized['hidden_test_files'], authored_tests=finalized['authored_tests'],
            f2p_tests=finalized['f2p_tests'], p2p_tests=finalized['p2p_tests'],
            jobs={mode: dict(binding=job.get('binding'), tests=job['report']['tests'],
                             logs=job['report']['logs']) for mode, job in jobs.items()})
        # Coverage prose is diagnostic, never an extra selection or validity gate.
        candidate_path = grader.root / 'generation/candidate.json'
        if candidate_path.exists():
            from taskpilot.generation.exporter import coverage_warnings
            candidate, _ = read_json_file(candidate_path)
            warnings = coverage_warnings(dict(candidate, f2p_tests=finalized['f2p_tests']), finalized['p2p_tests'])
            if warnings:
                receipt['warnings'] = warnings
        evidence = grader.root / 'validation/test-selection.json'
        evidence.parent.mkdir(parents=True, exist_ok=True)
        evidence_raw = (json.dumps(receipt, ensure_ascii=False, indent=2) + '\n').encode()
        with evidence.open('xb') as stream:
            stream.write(evidence_raw)
        if evidence.read_bytes() != evidence_raw:
            raise OSError('Test-selection evidence readback mismatch')
        # The grader has pinned the input revision during baseline/gold. Keep
        # that file intact and publish the classified selection as a new revision.
        old_path = grader.package.task['grading_ref']['path']
        path = (grader.root / old_path).with_name(f"manifest.r{finalized['revision']}.json")
        with path.open('xb') as stream:
            stream.write(raw)
        task = dict(grader.package.task, grading_ref=dict(
            resource_id=finalized['resource_id'], revision=finalized['revision'],
            path=path.relative_to(grader.root).as_posix()))
        task_path = grader.root / grader.task_path
        task_path.write_text(json.dumps(task, ensure_ascii=False, indent=2) + '\n')
        grader.package = load_task_package(grader.root, grader.task_path)
        (grader.root / 'solver/tasks.jsonl').write_text(
            json.dumps(solver_row(grader.package), ensure_ascii=False) + '\n')
        if read_json_file(path)[1] != digest:
            raise ValueError('Final grading manifest readback mismatch')
        return digest, dict(path=str(evidence.resolve()), sha256=hashlib.sha256(evidence.read_bytes()).hexdigest())

    def validate_sync(self, validation_id=None):
        from swe_grader.client import ClientError
        from swe_grader.protocol import ProtocolError
        grader = self.grader
        package = grader.package
        validation_id = validation_id or "validation-" + uuid.uuid4().hex
        _, task_sha = read_json_file(grader.root / grader.task_path)
        _, grading_sha = read_json_file(grader.root / package.task["grading_ref"]["path"])
        record = dict(schema_version=1, task_id=package.task["task_id"], task_revision=package.task["revision"],
                      task_sha256=task_sha, environment_sha256=package.task["environment_ref"]["sha256"],
                      gold_sha256=next(digest for kind, _, _, digest in package.identities if kind == "gold"), grading_sha256=grading_sha, valid=False,
                      baseline=dict(f2p_failed=[], p2p_passed=[]), gold=dict(f2p_passed=[], p2p_passed=[]), logs=[], error=None)
        jobs = {}
        for mode, patch in (("baseline", None), ("gold", grader.gold_artifact())):
            try:
                job = grader.execute(validation_id + "." + mode, patch)
                jobs[mode] = job
                record["logs"].extend(job["report"]["logs"])
            except (ClientError, ProtocolError) as exc:
                record["error"] = dict(kind="infra_error", code=exc.code, message=str(exc))
                break
            if job["state"] == "error":
                error = job["report"]["error"]
                kind = "infra_error" if error["category"] == "infra_error" else "invalid_task"
                record["error"] = dict(kind=kind, code=error["code"], message=error["message"])
                break
            if job["report"]["outcome"] == "patch_rejected":
                record["error"] = dict(kind="invalid_task", code="gold_patch_rejected", message="Gold patch cannot apply")
                break
            if job['report']['outcome'] != 'tests_complete':
                record['error'] = dict(kind='invalid_task', code='validation_execution',
                                       message='Baseline/gold must return complete test results')
                break
        if "baseline" in jobs and "gold" in jobs and record["error"] is None:
            baseline = {test["test_id"]: test["outcome"] for test in jobs["baseline"]["report"]["tests"]}
            gold = {test["test_id"]: test["outcome"] for test in jobs["gold"]["report"]["tests"]}
            if 'hidden_test_files' in package.grading and 'authored_tests' not in package.grading:
                try:
                    finalized = self.classify(baseline, gold)
                except ValueError as exc:
                    record['error'] = dict(kind='invalid_task', code='hidden_test_classification', message=str(exc))
                else:
                    record['grading_sha256'], evidence = self.finalize(finalized, jobs, grading_sha)
                    record['logs'].append(evidence)
                    package = grader.package
                    record['task_sha256'] = read_json_file(grader.root / grader.task_path)[1]
            f2p, p2p = package.grading["f2p_tests"], package.grading["p2p_tests"]
            record["baseline"] = dict(f2p_failed=[t for t in f2p if baseline.get(t) == "fail"], p2p_passed=[t for t in p2p if baseline.get(t) == "pass"])
            record["gold"] = dict(f2p_passed=[t for t in f2p if gold.get(t) == "pass"], p2p_passed=[t for t in p2p if gold.get(t) == "pass"])
            record["valid"] = record['error'] is None and bool(f2p) and all(baseline.get(t) == "fail" and gold.get(t) == "pass" for t in f2p) and all(baseline.get(t) == gold.get(t) == "pass" for t in p2p)
            if not record["valid"] and record['error'] is None:
                record["error"] = dict(kind="invalid_task", code="baseline_gold_mismatch", message="Selected tests do not satisfy F2P/P2P baseline/gold conditions")
        validate_document("validation-record", record)
        return record, dict(validation_id=validation_id, jobs=jobs,
                            manual_review_required=["gold does not disable tests", "hidden tests cover problem statement"])

    async def validate(self, request):
        if request.package != self.grader.package or request.execution != self.grader.execution:
            raise ValueError("Validation request differs from bound package/execution budget")
        record, _ = await run_blocking(self.validate_sync, request.request_id)
        return record
