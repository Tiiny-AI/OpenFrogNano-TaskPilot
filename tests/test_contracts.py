"""Contract, visibility and cross-file corruption checks for offline bundles."""

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

from jsonschema import Draft202012Validator
import pytest

from taskpilot.cli import main
from taskpilot.contracts import (
    ContractError, check_bundle, load_task_package, schema_document, solver_row, validate_document,
)
from taskpilot.contracts.shapes import SHAPES, schema_filename

REPO = Path(__file__).resolve().parents[1]
FIXTURE = REPO / "tests/fixtures/bundle"
TASK = "tasks/task-001/r1.json"
ENV = "environments/env-001/r1.json"
GOLD = "resources/gold-001/r1/manifest.json"
GRADING = "resources/grading-001/r1/manifest.json"
PROVENANCE = "resources/provenance-001/r1/manifest.json"


@pytest.fixture
def bundle(tmp_path):
    root = tmp_path / "bundle"
    shutil.copytree(FIXTURE, root)
    return root


def read(root, relative):
    return json.loads((root / relative).read_text(encoding="utf-8"))


def write(root, relative, data):
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def test_two_revisions_share_gold_but_have_independent_grading_and_provenance():
    packages = check_bundle(FIXTURE)
    assert [p.task["revision"] for p in packages] == [1, 2]
    assert packages[0].task["gold_patch_ref"] == packages[1].task["gold_patch_ref"]
    assert packages[0].grading["task_revision"] == 1
    assert packages[1].grading["task_revision"] == 2
    expected = [json.loads(line) for line in (FIXTURE / "solver/tasks.jsonl").read_text().splitlines()]
    assert [solver_row(package) for package in packages] == expected


def test_solver_projection_excludes_hidden_resources_and_diagnostics():
    package = load_task_package(FIXTURE, TASK)
    # Diagnostics cannot enter the projection, even if added to an in-memory record.
    package.provenance["diagnostic"] = "PRIVILEGED_DIAGNOSTIC"
    row = solver_row(package)
    assert set(row) == {"prompt", "task"}
    assert set(row["task"]) == {
        "task_id", "revision", "environment_id", "environment_revision",
        "base_commit", "docker_image", "cwd", "docker_init_command",
    }
    serialized = json.dumps(row)
    for forbidden in ("gold-001", "grading-001", "provenance-001", "hidden-tests.patch", "PRIVILEGED_DIAGNOSTIC"):
        assert forbidden not in serialized


@pytest.mark.parametrize("field", ["source", "provenance"])
def test_removed_task_fields_are_rejected(field):
    task = read(FIXTURE, TASK)
    task[field] = "legacy"
    with pytest.raises(ContractError, match="(?i)unknown field"):
        validate_document("task", task)


@pytest.mark.parametrize("field", ["gold_patch_ref", "grading_ref"])
def test_task_does_not_duplicate_resource_checksums(field):
    task = read(FIXTURE, TASK)
    task[field]["sha256"] = "0" * 64
    with pytest.raises(ContractError, match="(?i)unknown field"):
        validate_document("task", task)


def test_removed_snapshot_check_is_rejected():
    env = read(FIXTURE, ENV)
    env["snapshot_check"] = "git rev-parse HEAD"
    with pytest.raises(ContractError, match="(?i)unknown field"):
        validate_document("environment", env)


@pytest.mark.parametrize("mutation", ["missing_id", "version", "bool_revision", "float_revision", "parent"])
def test_invalid_task_identity_and_version(mutation):
    task = read(FIXTURE, TASK)
    if mutation == "missing_id":
        del task["task_id"]
    elif mutation == "version":
        task["schema_version"] = 2
    elif mutation == "bool_revision":
        task["revision"] = True
    elif mutation == "float_revision":
        task["revision"] = 1.0
    else:
        task["parent_revision"] = 1
    with pytest.raises(ContractError):
        validate_document("task", task)


@pytest.mark.parametrize("cwd", ["/../testbed", "/a/../b", "//testbed", "/testbed/", "testbed"])
def test_noncanonical_container_cwd_is_rejected(cwd):
    env = read(FIXTURE, ENV)
    env["cwd"] = cwd
    with pytest.raises(ContractError):
        validate_document("environment", env)


@pytest.mark.parametrize("path", ["../outside.json", "/tmp/outside.json", "resources/./a.json", "resources//a.json", "resources\\a.json"])
def test_invalid_reference_paths_are_rejected(path):
    task = read(FIXTURE, TASK)
    task["gold_patch_ref"]["path"] = path
    with pytest.raises(ContractError):
        validate_document("task", task)


@pytest.mark.parametrize("artifact", [
    ENV,
    "resources/gold-001/r1/implementation.patch",
    "resources/grading-001/r1/hidden-tests.patch",
    "resources/environment-tests/env-001/r1.json",
])
def test_file_corruption_is_detected(bundle, artifact):
    with (bundle / artifact).open("ab") as stream:
        stream.write(b"\n")
    with pytest.raises(ContractError, match="SHA-256"):
        check_bundle(bundle)


def test_missing_resource_file_is_rejected(bundle):
    (bundle / "resources/gold-001/r1/implementation.patch").unlink()
    with pytest.raises(ContractError, match="Referenced file unavailable"):
        check_bundle(bundle)


@pytest.mark.parametrize(("relative", "field", "value", "message"), [
    (GOLD, "resource_id", "other-gold", "gold"),
    (GOLD, "environment_revision", 2, "gold.environment"),
    (GRADING, "task_revision", 2, "grading.task"),
    (GRADING, "environment_id", "other-env", "grading.environment"),
    (GRADING, "result_parser", "other-parser", "result_parser"),
    (GRADING, "p2p_tests", ["unknown::test"], "P2P"),
    (PROVENANCE, "task_id", "other-task", "provenance.task"),
])
def test_cross_file_identity_and_test_mismatches(bundle, relative, field, value, message):
    data = read(bundle, relative)
    data[field] = value
    write(bundle, relative, data)
    with pytest.raises(ContractError, match=message):
        check_bundle(bundle)


@pytest.mark.parametrize("problem", ["overlap", "duplicate", "empty", "skip"])
def test_ambiguous_grading_conditions_are_rejected(problem):
    grading = read(FIXTURE, GRADING)
    if problem == "overlap":
        grading["f2p_tests"] = grading["p2p_tests"][:]
    elif problem == "duplicate":
        grading["p2p_tests"] *= 2
    elif problem == "empty":
        grading["f2p_tests"] = []
    else:
        grading["result_policy"]["skip"] = "pass"
    with pytest.raises(ContractError):
        validate_document("grading", grading)


def test_duplicate_task_revision_is_rejected(bundle):
    shutil.copyfile(bundle / TASK, bundle / "tasks/duplicate.json")
    with pytest.raises(ContractError, match="Duplicate task revision"):
        check_bundle(bundle)


def test_same_resource_identity_cannot_have_different_contents(bundle):
    relative = "resources/grading-001/r2/manifest.json"
    grading = read(bundle, relative)
    grading["revision"] = 1
    write(bundle, relative, grading)
    task = read(bundle, "tasks/task-001/r2.json")
    task["grading_ref"]["revision"] = 1
    write(bundle, "tasks/task-001/r2.json", task)
    with pytest.raises(ContractError, match="Conflicting content for resource identity"):
        check_bundle(bundle)


def test_same_environment_identity_cannot_have_different_contents(bundle):
    env = read(bundle, ENV)
    env["repository"] = "fixture/other-repository"
    relative = "environments/env-001/conflicting.json"
    write(bundle, relative, env)
    task = read(bundle, "tasks/task-001/r2.json")
    task["environment_ref"]["path"] = relative
    task["environment_ref"]["sha256"] = hashlib.sha256((bundle / relative).read_bytes()).hexdigest()
    write(bundle, "tasks/task-001/r2.json", task)
    with pytest.raises(ContractError, match="Conflicting content for resource identity"):
        check_bundle(bundle)


def test_symlink_cannot_escape_bundle(bundle, tmp_path):
    outside = tmp_path / "outside.patch"
    original = bundle / "resources/gold-001/r1/implementation.patch"
    shutil.copyfile(original, outside)
    original.unlink()
    original.symlink_to(outside)
    with pytest.raises(ContractError, match="file inside the bundle"):
        check_bundle(bundle)


def test_provenance_source_must_match_environment(bundle):
    provenance = read(bundle, PROVENANCE)
    provenance["source"]["dataset"] = "other-source"
    write(bundle, PROVENANCE, provenance)
    with pytest.raises(ContractError, match="provenance.source"):
        check_bundle(bundle)


def test_generated_provenance_requires_checked_config_and_prompt(bundle):
    provenance = read(bundle, PROVENANCE)
    config_path, prompt_path = "resources/generation/config.json", "resources/generation/prompt.txt"
    write(bundle, config_path, {"model": "default", "fixture": True})
    (bundle / prompt_path).write_text("Offline generation fixture; no model request.")
    provenance.update(
        creation_kind="generated", prompt_ref=prompt_path,
        generator={"model_name": "glm5.3 flash", "deployment_version": None, "request_model": "default", "config_ref": config_path},
        records=[{"path": path, "sha256": hashlib.sha256((bundle / path).read_bytes()).hexdigest()} for path in (config_path, prompt_path)],
    )
    write(bundle, PROVENANCE, provenance)
    check_bundle(bundle)
    incomplete = deepcopy(provenance)
    incomplete["records"] = []
    with pytest.raises(ContractError, match="with digests"):
        validate_document("provenance", incomplete)
    (bundle / prompt_path).write_text("Changed fixture prompt.")
    with pytest.raises(ContractError, match="SHA-256"):
        check_bundle(bundle)


@pytest.mark.parametrize("problem", ["duplicate_key", "nan", "invalid_json"])
def test_invalid_json_cannot_hide_identity_errors(bundle, problem):
    path = bundle / TASK
    if problem == "duplicate_key":
        text = path.read_text().replace('"schema_version": 1,', '"schema_version": 1, "schema_version": 1,')
    elif problem == "nan":
        text = path.read_text().replace('"revision": 1,', '"revision": NaN,', 1)
    else:
        text = "{"
    path.write_text(text)
    with pytest.raises(ContractError):
        check_bundle(bundle)


def test_cli_reports_bundle_errors_and_outputs_only_one_solver_row(bundle, capsys):
    assert main(["check-bundle", str(bundle)]) == 0
    assert "2 task revisions" in capsys.readouterr().out
    assert main(["show-solver-input", str(bundle), TASK]) == 0
    row = json.loads(capsys.readouterr().out)
    assert row["task"]["revision"] == 1
    assert main(["show-solver-input", str(bundle), "missing.json"]) == 2
    output = capsys.readouterr()
    assert not output.out
    assert "Contract check failed" in output.err


def test_schema_export_to_requested_directory(tmp_path):
    output = tmp_path / "dist" / "schemas"
    subprocess.run([sys.executable, str(REPO / "scripts/export_schemas.py"), str(output)], cwd=tmp_path, check=True)
    expected = {schema_filename(kind): schema_document(kind) for kind in SHAPES}
    assert {path.name: json.loads(path.read_text()) for path in output.iterdir()} == expected


def test_contract_schemas_validate_examples():
    packages = check_bundle(FIXTURE)
    samples = {
        "task": packages[0].task, "environment": packages[0].environment,
        "gold": packages[0].gold, "grading": packages[0].grading,
        "provenance": packages[0].provenance, "solver-row": solver_row(packages[0]),
        "existing-tests": read(FIXTURE, "resources/environment-tests/env-001/r1.json"),
    }
    for kind in samples:
        schema = schema_document(kind)
        Draft202012Validator.check_schema(schema)
        Draft202012Validator(schema).validate(samples[kind])
        invalid = deepcopy(samples[kind])
        invalid["unapproved_field"] = "value"
        assert not Draft202012Validator(schema).is_valid(invalid)
        with pytest.raises(ContractError):
            validate_document(kind, invalid)


def test_protocol_cli_is_offline_and_does_not_load_backend_modules():
    code = """
import sys, socket, importlib.abc
sys.path.insert(0, sys.argv[1])
class Guard(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'torch', 'ray', 'vllm', 'molt', 'httpx', 'openai', 'docker', 'jsonschema'}:
            raise AssertionError('Backend import: ' + fullname)
sys.meta_path.insert(0, Guard())
def reject(*args, **kwargs):
    raise AssertionError('Network connection')
socket.socket.connect = reject
socket.socket.connect_ex = reject
socket.create_connection = reject
from taskpilot.cli import main
assert main(['check-bundle', sys.argv[2]]) == 0
"""
    result = subprocess.run(
        [sys.executable, "-I", "-c", code, str(REPO), str(FIXTURE)],
        capture_output=True, text=True, timeout=20,
    )
    assert result.returncode == 0, result.stderr
