"""Read-only dataset admission, identity, projection and publication checks."""

from dataclasses import dataclass
from pathlib import Path

from taskpilot.adapters.interfaces import (GradeRequest, VALIDATED_GRADING_FAILURE_CODES,
                                           check_grade_response, check_solver_failure_response)
from taskpilot.contracts.bundle import (
    TaskPackage, _artifact, _file, _same, check_bundle, parse_json, read_json_file, solver_row,
)
from taskpilot.contracts.shapes import CONTEXT_REF, ContractError, _shape, validate_document
from taskpilot.lifecycle import admission_decision, admission_target, attempt_counts, calibration_metric


class _Reader:
    def __init__(self, root: Path, files: dict[str, str] | None = None):
        self.root, self.files = root.resolve(), files

    def artifact(self, ref: dict) -> Path:
        if self.files is not None:
            if ref["path"] not in self.files:
                raise ContractError(f"dataset.files is missing a referenced file: {ref['path']}")
            _same(ref["sha256"], self.files[ref["path"]], "dataset file digest")
        return _artifact(self.root, ref)

    def read(self, ref: dict, kind: str) -> dict:
        data, _ = read_json_file(self.artifact(ref))
        validate_document(kind, data)
        return data


@dataclass(frozen=True)
class CalibrationContext:
    document: dict
    checkpoint: str
    config: dict
    root: Path
    reference: dict


CONTEXT_PATH = "context/calibration-context.json"
CONTEXT_LINK = "calibration-context-ref.json"


def load_calibration_context(bundle_root: Path, reference: dict | None = None) -> CalibrationContext:
    """Resolve only context references outside a bundle, within its owning run.

    Run context lives at a fixed path in the nearest containing run. No absolute
    paths or '..' references are needed; moving the entire run keeps links valid.
    All other task/grade artifacts continue to use their bundle's _Reader.
    """
    root = Path(bundle_root).resolve()
    if reference is None:
        reference = read_json_file(_file(root, CONTEXT_LINK))[0]
    _shape(reference, CONTEXT_REF, "calibration context reference")
    if reference["scope"] == "run":
        _same(read_json_file(_file(root, CONTEXT_LINK))[0], reference, "task context binding")
        if reference["path"] not in {CONTEXT_PATH, 'pipeline/context/calibration-context.json'}:
            raise ContractError("Run context must use the fixed path context/calibration-context.json")
        root = next((parent for parent in root.parents if (parent / reference['path']).exists()), None)
        if root is None:
            raise ContractError("Run context is unavailable. Keep the task and the shared context of its owning run together")
    return _context(_Reader(root), reference)


def _context(reader: _Reader, reference: dict) -> CalibrationContext:
    context = reader.read(reference, "calibration-context")
    config = reader.read(context["run_config_ref"], "run-config")
    # Frozen original paths are provenance; consumers use the self-contained copies.
    checkpoint = config["inputs"]["checkpoint"]
    return CalibrationContext(context, checkpoint, config, reader.root, reference)


def _identity(record: dict, package: TaskPackage, task_digest: str):
    _same((record["task_id"], record["task_revision"], record["task_sha256"]),
          (package.task["task_id"], package.task["revision"], task_digest), "calibration task")
    identities = {kind: digest for kind, _, _, digest in package.identities}
    _same(record["grading_sha256"], identities["grading"], "calibration grading")
    return identities


def _validation(reader: _Reader, reference: dict, package: TaskPackage, task_digest: str) -> dict:
    if 'hidden_test_files' in package.grading and 'authored_tests' not in package.grading:
        raise ContractError('The full hidden test suite has not been classified by validation')
    record = reader.read(reference, "validation-record")
    identities = _identity(record, package, task_digest)
    _same(record["environment_sha256"], identities["environment"], "validation environment")
    _same(record["gold_sha256"], identities["gold"], "validation gold")
    if not record["valid"] or record["error"] is not None:
        raise ContractError("Published task lacks a successful execution validation record")
    for actual, expected, name in (
        (record["baseline"]["f2p_failed"], package.grading["f2p_tests"], "baseline F2P"),
        (record["baseline"]["p2p_passed"], package.grading["p2p_tests"], "baseline P2P"),
        (record["gold"]["f2p_passed"], package.grading["f2p_tests"], "gold F2P"),
        (record["gold"]["p2p_passed"], package.grading["p2p_tests"], "gold P2P"),
    ):
        _same(set(actual), set(expected), f"validation {name}")
    return record


def _summary(reader: _Reader, reference: dict, package: TaskPackage, task_digest: str,
             context_ref: dict, context: CalibrationContext, seen_attempts: set, seen_requests: set) -> dict:
    summary = reader.read(reference, "calibration-summary")
    _identity(summary, package, task_digest)
    _same(summary["context_ref"], context_ref, "calibration context")
    _same(summary["N"], context.config["calibration"]["N"], "calibration N")
    _validation(reader, summary["validation_ref"], package, task_digest)
    expected_hashes = {
        "run_config_sha256": context.document["run_config_ref"]["sha256"],
    }
    admission = context.config['admission']
    metric = calibration_metric(admission)
    require_final_majority = admission.get('require_final_majority', False)
    scored_counts = 'success_metric' in admission or require_final_majority
    default_metric = None if require_final_majority else 'graded_patch'
    _same(summary.get('success_metric', default_metric), metric, 'calibration success metric')
    valid, successes, final_successes, truncated_successes, valid_seeds = 0, 0, 0, 0, set()
    for reference in summary["attempts"]:
        attempt = reader.read(reference, "attempt-record")
        _identity(attempt, package, task_digest)
        for name, digest in expected_hashes.items():
            _same(attempt[name], digest, f"attempt.{name}")
        if attempt["attempt_id"] in seen_attempts or attempt["request_id"] in seen_requests:
            raise ContractError("Duplicate attempt_id or rollout request_id. A cached result cannot count as a new attempt")
        seen_attempts.add(attempt["attempt_id"])
        seen_requests.add(attempt["request_id"])
        if attempt["seed"] not in context.config["calibration"]["seeds"]:
            raise ContractError("Attempt seed is not in the fixed calibration configuration")
        grade = None
        if attempt["patch_ref"] is not None:
            patch_path = reader.artifact(attempt["patch_ref"])
        if attempt["grade_ref"] is not None:
            grade = reader.read(attempt["grade_ref"], "grade-record")
            if grade["request_id"] in seen_requests:
                raise ContractError("Duplicate grading request_id")
            seen_requests.add(grade["request_id"])
            request = GradeRequest(
                grade["request_id"], attempt["attempt_id"], package.grading, package.environment,
                {"path": str(patch_path), "sha256": attempt["patch_ref"]["sha256"]},
            )
            check_grade_response(request, grade)
        if attempt.get("grading_failure_ref") is not None:
            failure = reader.read(attempt["grading_failure_ref"], "solver-failure-record")
            if failure["request_id"] in seen_requests:
                raise ContractError("Duplicate grading request_id")
            seen_requests.add(failure["request_id"])
            check_solver_failure_response(GradeRequest(
                failure["request_id"], attempt["attempt_id"], package.grading, package.environment,
                {"path": str(patch_path), "sha256": attempt["patch_ref"]["sha256"]}), failure)
            if failure["code"] in VALIDATED_GRADING_FAILURE_CODES:
                _same(failure["attribution"]["validation_ref"]["sha256"],
                      summary["validation_ref"]["sha256"], "Validation record supporting the solver failure")
            _same((attempt["error"]["code"], attempt["error"]["message"]),
                  (failure["code"], failure["message"]), "Grading failure evidence")
        is_valid, success, final, truncated = attempt_counts(attempt, grade, metric=metric)
        if is_valid:
            if attempt["trace_ref"] is None:
                raise ContractError("Valid attempt is missing its full trajectory archive reference")
            if attempt["end_reason"] != "protocol_failure" and attempt["error"] is None and attempt["patch_ref"] is not None and grade is None:
                raise ContractError("Valid attempt has no final patch grade")
            if attempt["seed"] in valid_seeds:
                raise ContractError("Valid calibration attempts reused a seed")
            valid_seeds.add(attempt["seed"])
            valid += 1
            successes += int(success)
            final_successes += int(final)
            truncated_successes += int(truncated)
    _same((summary["valid_attempts"], summary["successes"]), (valid, successes), "calibration summary counts")
    for name, count in (('final_successes', final_successes), ('truncated_successes', truncated_successes)):
        if ('min_final_successes' in admission or scored_counts) and name not in summary:
            raise ContractError('Admission policy requires calibration count: ' + name)
        if name in summary:
            _same(summary[name], count, 'calibration summary ' + name)
    if scored_counts and 'graded_successes' not in summary:
        raise ContractError('Admission policy requires calibration count: graded_successes')
    if 'graded_successes' in summary:
        _same(summary['graded_successes'], final_successes+truncated_successes, 'total passing calibration patches')
    decision = admission_decision(summary['N'], valid, successes, admission_target(admission['iteration'], admission.get('success_counts')),
        final_successes=final_successes, min_final_successes=admission.get('min_final_successes'),
        require_final_majority=require_final_majority)
    _same(summary["admission"], decision, "calibration admission decision")
    return summary


def check_calibration_summary(bundle_root: Path, summary_path: str) -> dict:
    reader = _Reader(bundle_root)
    summary, digest = read_json_file(_file(reader.root, summary_path))
    validate_document("calibration-summary", summary)
    context = load_calibration_context(reader.root, summary["context_ref"])
    packages = check_bundle(reader.root)
    package = next((p for p in packages if (p.task["task_id"], p.task["revision"]) == (summary["task_id"], summary["task_revision"])), None)
    if package is None:
        raise ContractError("No matching task revision for the calibration summary")
    task_paths = sorted((reader.root / "tasks").rglob("*.json"))
    task_path = next(p for p in task_paths if read_json_file(p)[0] == package.task)
    _, task_digest = read_json_file(task_path)
    return _summary(reader, {"path": summary_path, "sha256": digest}, package, task_digest,
                    summary["context_ref"], context, set(), set())


@dataclass(frozen=True)
class DatasetPackage:
    manifest: dict
    tasks: tuple[TaskPackage, ...]
    context: CalibrationContext
    summaries: tuple[dict, ...]


def check_dataset(bundle_root: Path) -> DatasetPackage:
    root = bundle_root.resolve()
    manifest, _ = read_json_file(_file(root, "manifest.json"))
    validate_document("dataset", manifest)
    files = {ref["path"]: ref["sha256"] for ref in manifest["files"]}
    reader = _Reader(root, files)
    for ref in manifest["files"]:
        reader.artifact(ref)
    actual = set()
    for path in root.rglob("*"):
        if path.is_symlink() and not path.resolve().is_relative_to(root):
            raise ContractError("Dataset file and directory links must stay inside the dataset")
        if path.is_file() and path != root / "manifest.json":
            actual.add(path.relative_to(root).as_posix())
    _same(set(files), actual, "dataset.files coverage")
    packages = check_bundle(root)
    _same({p.relative_to(root).as_posix() for p in (root / "tasks").rglob("*.json")},
          {entry["path"] for entry in manifest["tasks"]}, "published task path index")
    by_identity = {(p.task["task_id"], p.task["revision"]): p for p in packages}
    _same(set(by_identity), {(entry["task_id"], entry["revision"]) for entry in manifest["tasks"]}, "published task index")
    if manifest["calibration_context_ref"]["scope"] != "bundle":
        raise ContractError("A published dataset must include its own shared calibration context")
    context = _context(reader, manifest["calibration_context_ref"])
    selected, task_digests = [], {}
    for entry in manifest["tasks"]:
        task, digest = read_json_file(_file(root, entry["path"]))
        validate_document("task", task)
        identity = (entry["task_id"], entry["revision"])
        _same((task["task_id"], task["revision"]), identity, "dataset task path")
        package = by_identity[identity]
        _same(task, package.task, "published task content")
        selected.append(package)
        task_digests[identity] = digest
    train_path = _file(root, manifest["train_file"])
    try:
        lines = train_path.read_text(encoding="utf-8").splitlines()
        rows = [parse_json(line) for line in lines]
    except (OSError, ValueError) as exc:
        raise ContractError(f"Cannot parse train.jsonl: {exc}") from exc
    _same(len(rows), manifest["task_count"], "training row count")
    for row, package in zip(rows, selected):
        validate_document("solver-row", row)
        _same(row, solver_row(package), "solver projection of approved training fields")
    summaries, found, seen_attempts, seen_requests = [], set(), set(), set()
    summary_paths = sorted(p for p in files if p.startswith("calibration/") and p.endswith("/summary.json"))
    for path in summary_paths:
        ref = {"path": path, "sha256": files[path]}
        summary = reader.read(ref, "calibration-summary")
        identity = (summary["task_id"], summary["task_revision"])
        if identity in found or identity not in by_identity:
            raise ContractError("Duplicate calibration summary or unknown published task")
        found.add(identity)
        result = _summary(reader, ref, by_identity[identity], task_digests[identity],
                          manifest["calibration_context_ref"], context, seen_attempts, seen_requests)
        if result["admission"] != "admitted":
            raise ContractError("Published task has not completed N valid calibration attempts or has not met its admission target")
        summaries.append(result)
    _same(found, set(by_identity), "published calibration summary coverage")
    return DatasetPackage(manifest, tuple(selected), context, tuple(summaries))
