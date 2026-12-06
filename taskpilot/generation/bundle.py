"""Decode complete exports and construct the already-approved task resources."""

import base64
import hashlib
import json
from pathlib import Path
import shlex

from taskpilot.contracts import ContractError, load_task_package, solver_row, validate_document
from taskpilot.generation.environments import encoded, write


def decode_export(metadata, *, expected=None):
    """Validate the file inventory and digests before returning the raw bytes."""
    export = metadata.get("patch_export") or {}
    if export.get("status") == "infra_error" or not export.get("passed"):
        raise RuntimeError("Artifact export failed: " + str(export.get("error") or export.get("status")))
    from taskpilot.generation.exporter import decode
    result = decode(export.get("output", ""))
    if result.get("status") == "infra_error":
        raise RuntimeError(result.get("error", "export infrastructure error"))
    if result.get("status") != "exported" or result.get("export_version") != 1:
        raise ContractError(result.get("error", "Invalid artifact export"))
    expected = expected if expected is not None else {"problem_statement.md", "candidate.json", "implementation.patch", "hidden-tests.patch"}
    files = {}
    for item in result.get("files", []):
        if set(item) != {"name", "content_b64", "sha256"} or item["name"] not in expected or item["name"] in files:
            raise ContractError("Unknown or duplicate exported file")
        raw = base64.b64decode(item["content_b64"], validate=True)
        if hashlib.sha256(raw).hexdigest() != item["sha256"]:
            raise ContractError("Export artifact digest mismatch")
        files[item["name"]] = raw
    if set(files) != expected:
        raise ContractError("Incomplete export")
    return files


def build_bundle(root, task_id, environment, inventory, config, rendered_prompt, files, call_record, *, extra_records=None):
    root = Path(root)
    from taskpilot.generation.exporter import decode, coverage_warnings
    candidate = decode(files["candidate.json"])
    if not isinstance(candidate, dict):
        raise ContractError("candidate-work must be a JSON object")
    validate_document("existing-tests", inventory)
    discover = 'f2p_tests' not in candidate
    # Until validate classifies the hidden tests, only the original P2P is fixed.
    if 'authored_tests' in candidate:
        from swe_grader.authored_tests import check_selection
        check_selection(dict(candidate, result_parser=environment['test_runner']['result_parser']), inventory['tests'])
    else:
        candidate = dict(candidate, p2p_tests=list(inventory["tests"]))
    validate_document("candidate-work", candidate)
    er = write(root, "environment/existing-tests.json", encoded(inventory))
    environment = dict(environment, existing_tests=er)
    env_ref = write(root, "environment/manifest.json", encoded(environment))
    gold = dict(schema_version=1, resource_id=task_id + ".gold", revision=1,
        environment_id=environment["environment_id"], environment_revision=environment["revision"],
        patch=write(root, "resources/gold/implementation.patch", files["implementation.patch"]))
    gold_ref = write(root, "resources/gold/manifest.json", encoded(gold))
    hidden = write(root, "resources/grading/hidden-tests.patch", files["hidden-tests.patch"])
    commands = {name: "python -m pytest -rA --tb=short " + " ".join(shlex.quote(t) for t in (
                candidate['hidden_test_files'] if discover and name == 'f2p' else candidate[name + "_tests"])) +
                " --junitxml=/tmp/" + name + ".xml" for name in ("f2p", "p2p")}
    grading = dict(schema_version=1, resource_id=task_id + ".grading", revision=1, task_id=task_id, task_revision=1,
        environment_id=environment["environment_id"], environment_revision=environment["revision"],
        hidden_test_patch=hidden, f2p_tests=candidate.get("f2p_tests", []), p2p_tests=candidate["p2p_tests"], commands=commands,
        result_parser=environment["test_runner"]["result_parser"], result_policy=dict(skip="reject", xfail="reject", zero_tests="error"))
    if 'authored_tests' in candidate:
        grading['authored_tests'] = candidate['authored_tests']
    if discover:
        grading['hidden_test_files'] = candidate['hidden_test_files']
    grading_ref = write(root, "resources/grading/manifest.json", encoded(grading))
    records = [write(root, path, raw) for path, raw in (
        ("generation/config.json", encoded(config)), ("generation/prompt.json", encoded(rendered_prompt)),
        ("generation/candidate.json", files["candidate.json"]), ("generation/call.json", encoded(call_record)))]
    for name, raw in (extra_records or {}).items():
        if name != 'issue-first.json':
            raise ContractError('Unexpected generation composition record')
        records.append(write(root, 'generation/data-pipeline/' + name, raw))
    warnings = [] if discover else coverage_warnings(candidate, inventory["tests"])
    if warnings:
        records.append(write(root, "generation/warnings.json", encoded(dict(
            schema_version=1, task_id=task_id, task_revision=1, warnings=warnings))))
    provenance = dict(schema_version=1, resource_id=task_id + ".provenance", revision=1, task_id=task_id,
        task_revision=1, creation_kind="generated", source=dict(dataset=environment["provenance"]["source_dataset"],
        instance_id=environment["provenance"]["source_instance_id"]), run_id=config["run_id"], parent_revision=None,
        generator=dict(model_name=config["generation"]["model_name"], deployment_version=config["generation"]["deployment_version"],
        request_model=config["generation"]["request_model"], config_ref="generation/config.json"),
        prompt_ref="generation/prompt.json", records=records)
    provenance_ref = write(root, "resources/provenance/manifest.json", encoded(provenance))
    task = dict(schema_version=1, task_id=task_id, revision=1, parent_revision=None,
        environment_ref=dict(environment_id=environment["environment_id"], revision=environment["revision"], **env_ref),
        problem_statement=files["problem_statement.md"].decode(),
        gold_patch_ref=dict(resource_id=gold["resource_id"], revision=1, path=gold_ref["path"]),
        grading_ref=dict(resource_id=grading["resource_id"], revision=1, path=grading_ref["path"]),
        provenance_ref=dict(resource_id=provenance["resource_id"], revision=1, path=provenance_ref["path"]))
    task_path = "tasks/" + task_id + "/r1.json"
    write(root, task_path, encoded(task))
    package = load_task_package(root, task_path)
    write(root, "solver/tasks.jsonl", (json.dumps(solver_row(package), ensure_ascii=False) + "\n").encode())
    return task_path
