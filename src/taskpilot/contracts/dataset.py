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
                raise ContractError(f"dataset.files 未覆盖引用：{ref['path']}")
            _same(ref["sha256"], self.files[ref["path"]], "dataset 文件摘要")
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
    _shape(reference, CONTEXT_REF, "校准上下文引用")
    if reference["scope"] == "run":
        _same(read_json_file(_file(root, CONTEXT_LINK))[0], reference, "题目上下文关联")
        if reference["path"] not in {CONTEXT_PATH, 'pipeline/context/calibration-context.json'}:
            raise ContractError("run 上下文必须使用固定 context/calibration-context.json 路径")
        root = next((parent for parent in root.parents if (parent / reference['path']).exists()), None)
        if root is None:
            raise ContractError("run 上下文不可达；请同时保留题目和所属 run 的公共上下文")
    return _context(_Reader(root), reference)


def _context(reader: _Reader, reference: dict) -> CalibrationContext:
    context = reader.read(reference, "calibration-context")
    config = reader.read(context["run_config_ref"], "run-config")
    # Frozen original paths are provenance; consumers use the self-contained copies.
    checkpoint = config["inputs"]["checkpoint"]
    return CalibrationContext(context, checkpoint, config, reader.root, reference)


def _identity(record: dict, package: TaskPackage, task_digest: str):
    _same((record["task_id"], record["task_revision"], record["task_sha256"]),
          (package.task["task_id"], package.task["revision"], task_digest), "校准任务")
    identities = {kind: digest for kind, _, _, digest in package.identities}
    _same(record["grading_sha256"], identities["grading"], "校准 grading")
    return identities


def _validation(reader: _Reader, reference: dict, package: TaskPackage, task_digest: str) -> dict:
    if 'hidden_test_files' in package.grading and 'authored_tests' not in package.grading:
        raise ContractError('完整隐藏测试尚未通过 validate 分类')
    record = reader.read(reference, "validation-record")
    identities = _identity(record, package, task_digest)
    _same(record["environment_sha256"], identities["environment"], "验证 environment")
    _same(record["gold_sha256"], identities["gold"], "验证 gold")
    if not record["valid"] or record["error"] is not None:
        raise ContractError("发布任务没有成功的可执行验证记录")
    for actual, expected, name in (
        (record["baseline"]["f2p_failed"], package.grading["f2p_tests"], "baseline F2P"),
        (record["baseline"]["p2p_passed"], package.grading["p2p_tests"], "baseline P2P"),
        (record["gold"]["f2p_passed"], package.grading["f2p_tests"], "gold F2P"),
        (record["gold"]["p2p_passed"], package.grading["p2p_tests"], "gold P2P"),
    ):
        _same(set(actual), set(expected), f"验证 {name}")
    return record


def _summary(reader: _Reader, reference: dict, package: TaskPackage, task_digest: str,
             context_ref: dict, context: CalibrationContext, seen_attempts: set, seen_requests: set) -> dict:
    summary = reader.read(reference, "calibration-summary")
    _identity(summary, package, task_digest)
    _same(summary["context_ref"], context_ref, "校准上下文")
    _same(summary["N"], context.config["calibration"]["N"], "校准 N")
    _validation(reader, summary["validation_ref"], package, task_digest)
    expected_hashes = {
        "run_config_sha256": context.document["run_config_ref"]["sha256"],
    }
    admission = context.config['admission']
    metric = calibration_metric(admission)
    require_final_majority = admission.get('require_final_majority', False)
    scored_counts = 'success_metric' in admission or require_final_majority
    default_metric = None if require_final_majority else 'graded_patch'
    _same(summary.get('success_metric', default_metric), metric, '校准计分口径')
    valid, successes, final_successes, truncated_successes, valid_seeds = 0, 0, 0, 0, set()
    for reference in summary["attempts"]:
        attempt = reader.read(reference, "attempt-record")
        _identity(attempt, package, task_digest)
        for name, digest in expected_hashes.items():
            _same(attempt[name], digest, f"attempt.{name}")
        if attempt["attempt_id"] in seen_attempts or attempt["request_id"] in seen_requests:
            raise ContractError("重复 attempt_id 或 rollout request_id；缓存不能充当新尝试")
        seen_attempts.add(attempt["attempt_id"])
        seen_requests.add(attempt["request_id"])
        if attempt["seed"] not in context.config["calibration"]["seeds"]:
            raise ContractError("尝试 seed 不属于固定校准配置")
        grade = None
        if attempt["patch_ref"] is not None:
            patch_path = reader.artifact(attempt["patch_ref"])
        if attempt["grade_ref"] is not None:
            grade = reader.read(attempt["grade_ref"], "grade-record")
            if grade["request_id"] in seen_requests:
                raise ContractError("重复 grading request_id")
            seen_requests.add(grade["request_id"])
            request = GradeRequest(
                grade["request_id"], attempt["attempt_id"], package.grading, package.environment,
                {"path": str(patch_path), "sha256": attempt["patch_ref"]["sha256"]},
            )
            check_grade_response(request, grade)
        if attempt.get("grading_failure_ref") is not None:
            failure = reader.read(attempt["grading_failure_ref"], "solver-failure-record")
            if failure["request_id"] in seen_requests:
                raise ContractError("重复 grading request_id")
            seen_requests.add(failure["request_id"])
            check_solver_failure_response(GradeRequest(
                failure["request_id"], attempt["attempt_id"], package.grading, package.environment,
                {"path": str(patch_path), "sha256": attempt["patch_ref"]["sha256"]}), failure)
            if failure["code"] in VALIDATED_GRADING_FAILURE_CODES:
                _same(failure["attribution"]["validation_ref"]["sha256"],
                      summary["validation_ref"]["sha256"], "求解失败所依赖的验证记录")
            _same((attempt["error"]["code"], attempt["error"]["message"]),
                  (failure["code"], failure["message"]), "评分失败证据")
        is_valid, success, final, truncated = attempt_counts(attempt, grade, metric=metric)
        if is_valid:
            if attempt["trace_ref"] is None:
                raise ContractError("有效尝试缺少完整轨迹归档引用")
            if attempt["end_reason"] != "protocol_failure" and attempt["error"] is None and attempt["patch_ref"] is not None and grade is None:
                raise ContractError("有效尝试尚未完成最终补丁评分")
            if attempt["seed"] in valid_seeds:
                raise ContractError("校准有效尝试复用了相同 seed")
            valid_seeds.add(attempt["seed"])
            valid += 1
            successes += int(success)
            final_successes += int(final)
            truncated_successes += int(truncated)
    _same((summary["valid_attempts"], summary["successes"]), (valid, successes), "校准汇总计数")
    for name, count in (('final_successes', final_successes), ('truncated_successes', truncated_successes)):
        if ('min_final_successes' in admission or scored_counts) and name not in summary:
            raise ContractError('新录取策略缺少校准计数: ' + name)
        if name in summary:
            _same(summary[name], count, '校准汇总 ' + name)
    if scored_counts and 'graded_successes' not in summary:
        raise ContractError('新录取策略缺少校准计数: graded_successes')
    if 'graded_successes' in summary:
        _same(summary['graded_successes'], final_successes+truncated_successes, '校准补丁通过总数')
    decision = admission_decision(summary['N'], valid, successes, admission_target(admission['iteration'], admission.get('success_counts')),
        final_successes=final_successes, min_final_successes=admission.get('min_final_successes'),
        require_final_majority=require_final_majority)
    _same(summary["admission"], decision, "校准录取决定")
    return summary


def check_calibration_summary(bundle_root: Path, summary_path: str) -> dict:
    reader = _Reader(bundle_root)
    summary, digest = read_json_file(_file(reader.root, summary_path))
    validate_document("calibration-summary", summary)
    context = load_calibration_context(reader.root, summary["context_ref"])
    packages = check_bundle(reader.root)
    package = next((p for p in packages if (p.task["task_id"], p.task["revision"]) == (summary["task_id"], summary["task_revision"])), None)
    if package is None:
        raise ContractError("校准摘要找不到对应任务版本")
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
            raise ContractError("dataset 文件／目录链接不能越界")
        if path.is_file() and path != root / "manifest.json":
            actual.add(path.relative_to(root).as_posix())
    _same(set(files), actual, "dataset.files 完整文件覆盖")
    packages = check_bundle(root)
    _same({p.relative_to(root).as_posix() for p in (root / "tasks").rglob("*.json")},
          {entry["path"] for entry in manifest["tasks"]}, "发布任务路径索引")
    by_identity = {(p.task["task_id"], p.task["revision"]): p for p in packages}
    _same(set(by_identity), {(entry["task_id"], entry["revision"]) for entry in manifest["tasks"]}, "发布任务索引")
    if manifest["calibration_context_ref"]["scope"] != "bundle":
        raise ContractError("发布数据集必须包含自身的公共校准上下文")
    context = _context(reader, manifest["calibration_context_ref"])
    selected, task_digests = [], {}
    for entry in manifest["tasks"]:
        task, digest = read_json_file(_file(root, entry["path"]))
        validate_document("task", task)
        identity = (entry["task_id"], entry["revision"])
        _same((task["task_id"], task["revision"]), identity, "dataset task 路径")
        package = by_identity[identity]
        _same(task, package.task, "发布任务内容")
        selected.append(package)
        task_digests[identity] = digest
    train_path = _file(root, manifest["train_file"])
    try:
        lines = train_path.read_text(encoding="utf-8").splitlines()
        rows = [parse_json(line) for line in lines]
    except (OSError, ValueError) as exc:
        raise ContractError(f"train.jsonl 无法解析：{exc}") from exc
    _same(len(rows), manifest["task_count"], "训练行数")
    for row, package in zip(rows, selected):
        validate_document("solver-row", row)
        _same(row, solver_row(package), "训练行 solver 白名单投影")
    summaries, found, seen_attempts, seen_requests = [], set(), set(), set()
    summary_paths = sorted(p for p in files if p.startswith("calibration/") and p.endswith("/summary.json"))
    for path in summary_paths:
        ref = {"path": path, "sha256": files[path]}
        summary = reader.read(ref, "calibration-summary")
        identity = (summary["task_id"], summary["task_revision"])
        if identity in found or identity not in by_identity:
            raise ContractError("发布校准摘要重复或对应未知任务")
        found.add(identity)
        result = _summary(reader, ref, by_identity[identity], task_digests[identity],
                          manifest["calibration_context_ref"], context, seen_attempts, seen_requests)
        if result["admission"] != "admitted":
            raise ContractError("发布任务尚未完成 N 次有效校准或未达到录取目标")
        summaries.append(result)
    _same(found, set(by_identity), "发布校准摘要覆盖")
    return DatasetPackage(manifest, tuple(selected), context, tuple(summaries))
