"""Read-only reference, digest and identity checks for approved task bundles."""

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path, PurePosixPath
import shlex

from taskpilot.contracts.shapes import ContractError, RELATIVE, _shape, validate_document


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ContractError(f"JSON 包含重复键：{key}")
        result[key] = value
    return result


def _reject_constant(value):
    raise ContractError(f"JSON 不接受非有限数值：{value}")


def parse_json(text: str):
    return json.loads(text, object_pairs_hook=_unique_object, parse_constant=_reject_constant)


def read_json_file(path: Path) -> tuple[dict, str]:
    try:
        raw = path.read_bytes()
        data = parse_json(raw.decode("utf-8"))
    except (OSError, ValueError) as exc:
        raise ContractError(f"无法读取 JSON {path}：{exc}") from exc
    return data, hashlib.sha256(raw).hexdigest()


def _file(root: Path, relative: str) -> Path:
    _shape(relative, RELATIVE, "引用路径")
    if str(PurePosixPath(relative)) != relative:
        raise ContractError(f"引用路径不规范：{relative}")
    try:
        resolved = (root / relative).resolve(strict=True)
    except (OSError, RuntimeError, ValueError) as exc:
        raise ContractError(f"引用文件不可用：{relative}：{exc}") from exc
    if not resolved.is_relative_to(root) or not resolved.is_file():
        raise ContractError(f"引用必须为 bundle 内文件：{relative}")
    return resolved


def _artifact(root: Path, reference: dict) -> Path:
    path = _file(root, reference["path"])
    digest = hashlib.sha256()
    try:
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
    except OSError as exc:
        raise ContractError(f"无法校验资源文件：{reference['path']}：{exc}") from exc
    if digest.hexdigest() != reference["sha256"]:
        raise ContractError(f"SHA-256 不匹配：{reference['path']}")
    return path


def _same(actual, expected, location):
    if actual != expected:
        raise ContractError(f"{location} 身份／引用不一致")


@dataclass(frozen=True)
class TaskPackage:
    task: dict
    environment: dict
    gold: dict
    grading: dict
    provenance: dict
    identities: tuple[tuple[str, str, int, str], ...]


def load_task_package(bundle_root: Path, task_path: str) -> TaskPackage:
    root = bundle_root.resolve()
    task, _ = read_json_file(_file(root, task_path))
    validate_document("task", task)
    env_ref = task["environment_ref"]
    environment, env_digest = read_json_file(_file(root, env_ref["path"]))
    _same(env_digest, env_ref["sha256"], "environment SHA-256")
    validate_document("environment", environment)
    env_id = (environment["environment_id"], environment["revision"])
    _same(env_id, (env_ref["environment_id"], env_ref["revision"]), "environment")
    if str(PurePosixPath(environment["cwd"])) != environment["cwd"]:
        raise ContractError("environment.cwd 不是规范绝对路径")
    identities = [("environment", *env_id, env_digest)]
    resources = {}
    for kind, field in (("gold", "gold_patch_ref"), ("grading", "grading_ref"), ("provenance", "provenance_ref")):
        ref = task[field]
        resource, digest = read_json_file(_file(root, ref["path"]))
        validate_document(kind, resource)
        identity = (resource["resource_id"], resource["revision"])
        _same(identity, (ref["resource_id"], ref["revision"]), kind)
        identities.append((kind, *identity, digest))
        resources[kind] = resource
    gold, grading, provenance = (resources[k] for k in ("gold", "grading", "provenance"))
    task_id = (task["task_id"], task["revision"])
    for kind, resource in (("gold", gold), ("grading", grading)):
        _same((resource["environment_id"], resource["environment_revision"]), env_id, f"{kind}.environment")
    for kind, resource in (("grading", grading), ("provenance", provenance)):
        _same((resource["task_id"], resource["task_revision"]), task_id, f"{kind}.task")
    _same(provenance["parent_revision"], task["parent_revision"], "provenance.parent_revision")
    _same(
        (provenance["source"]["dataset"], provenance["source"]["instance_id"]),
        (environment["provenance"]["source_dataset"], environment["provenance"]["source_instance_id"]),
        "provenance.source",
    )
    _same(grading["result_parser"], environment["test_runner"]["result_parser"], "grading.result_parser")
    inventory, _ = read_json_file(_artifact(root, environment["existing_tests"]))
    validate_document("existing-tests", inventory)
    if 'authored_tests' in grading or 'hidden_test_files' in grading:
        from swe_grader.authored_tests import check_selection
        try:
            check_selection(grading, inventory['tests'])
        except ValueError as exc:
            raise ContractError(str(exc)) from exc
    elif not set(grading['p2p_tests']) <= set(inventory['tests']):
        raise ContractError('grading 的 P2P 不属于环境已有测试清单')
    _artifact(root, gold["patch"])
    _artifact(root, grading["hidden_test_patch"])
    for record in provenance["records"]:
        _artifact(root, record)
    return TaskPackage(task, environment, gold, grading, provenance, tuple(identities))


def check_bundle(bundle_root: Path) -> list[TaskPackage]:
    """Check all tasks/**/*.json; do not interpret this as a published dataset."""
    root = bundle_root.resolve()
    task_directory = root / "tasks"
    if not task_directory.is_dir():
        raise ContractError("bundle 缺少 tasks 目录")
    # Also confine the discovery directory, not only individual references.
    if not task_directory.resolve().is_relative_to(root):
        raise ContractError("tasks 目录不能指向 bundle 外部")
    files = sorted(task_directory.rglob("*.json"))
    if not files:
        raise ContractError("bundle 没有任务清单")
    tasks, identities, packages = set(), {}, []
    for path in files:
        package = load_task_package(root, path.relative_to(root).as_posix())
        identity = (package.task["task_id"], package.task["revision"])
        if identity in tasks:
            raise ContractError(f"重复任务 revision：{identity}")
        tasks.add(identity)
        for kind, resource_id, revision, digest in package.identities:
            key = (kind, resource_id, revision)
            if key in identities and identities[key] != digest:
                raise ContractError(f"同一资源身份对应不同内容：{key}")
            identities[key] = digest
        packages.append(package)
    return packages


def solver_row(package: TaskPackage) -> dict:
    """Project only approved fields; do not execute initialization commands."""
    task, env = package.task, package.environment
    command = "set -e\ncd -- " + shlex.quote(env["cwd"])
    for step in env["initialization"]:
        command += "\n" + step["command"] + "\n"
    row = {
        "prompt": task["problem_statement"],
        "task": {
            "task_id": task["task_id"], "revision": task["revision"],
            "environment_id": env["environment_id"], "environment_revision": env["revision"],
            "base_commit": env["base_commit"], "docker_image": env["image_ref"],
            "cwd": env["cwd"], "docker_init_command": "bash -lc " + shlex.quote(command),
        },
    }
    validate_document("solver-row", row)
    return row
