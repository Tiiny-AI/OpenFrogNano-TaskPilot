"""Project only environment metadata from an authorized filtered training pool."""

import hashlib
import json
from pathlib import Path

from taskpilot.contracts import ContractError, validate_document


def encoded(value):
    return (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode()


def write(root, relative, raw):
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        stream.write(raw)
    return dict(path=relative, sha256=hashlib.sha256(raw).hexdigest())


def prepare_environment(dataset, instance_id, output, run_id):
    dataset, output = Path(dataset).resolve(strict=True), Path(output).resolve()
    manifest_path = dataset / "selected/manifest.json"
    manifest = json.loads(manifest_path.read_text())
    matches = [r for r in manifest["tasks"] if r["instance_id"] == instance_id]
    if len(matches) != 1 or manifest["selection_status"] != "selected":
        raise ContractError("环境必须唯一地来自 selected 集合")
    selected = matches[0]
    return project_environment(dataset, selected, output, run_id,
                               hashlib.sha256(manifest_path.read_bytes()).hexdigest())


def _environment_document(dataset, selected, run_id, inventory_path):
    """One projection used by standalone environments and the flat shared pool."""
    instance_id = selected["instance_id"]
    official = selected["official"]
    tests = official["PASS_TO_PASS"]
    if isinstance(tests, str):
        tests = json.loads(tests)
    validate_document("existing-tests", dict(schema_version=1, tests=tests))
    # Never copy the official issue, patches, F2P IDs, or old rollout settings.
    inventory_raw = encoded(dict(schema_version=1, tests=tests))
    inventory = dict(path=inventory_path, sha256=hashlib.sha256(inventory_raw).hexdigest())
    # New records freeze a complete recipe. Upgrade legacy activation-only
    # records at projection, using only install metadata (never original tests).
    initialization = selected['docker_init_command']
    if 'taskpilot-environment-preparation-v1' not in initialization and selected.get('source') == 'SWE-rebench':
        from swe_grader.preparation import build_initialization
        initialization = build_initialization(official.get('install_config'), initialization)
    revision = 2 if 'taskpilot-environment-preparation-v1' in initialization else 1
    environment = dict(schema_version=1, environment_id="env-" + instance_id, revision=revision,
        repository="https://github.com/" + official["repo"], base_commit=official["base_commit"],
        image_ref=selected["image_ref"], cwd="/testbed",
        initialization=[dict(shell="bash", command=initialization)],
        test_runner=dict(framework="pytest", default_command="python -m pytest -rA", result_parser="pytest-junit-v1"),
        existing_tests=inventory, provenance=dict(source_dataset=Path(dataset).name + "/selected",
        source_instance_id=instance_id, preparation_run_id=run_id))
    validate_document("environment", environment)
    return environment, inventory_raw


def project_environment(dataset, selected, output, run_id, manifest_sha):
    """Project one selected record; callers read a large source manifest once."""
    dataset, output = Path(dataset), Path(output)
    environment, inventory_raw = _environment_document(dataset, selected, run_id, "environment/existing-tests.json")
    output.mkdir(parents=True, exist_ok=False)
    write(output, "environment/existing-tests.json", inventory_raw)
    ref = write(output, "environment/manifest.json", encoded(environment))
    write(output, "environment/source.json", encoded(dict(dataset=str(dataset), instance_id=selected['instance_id'],
        selected_manifest_sha256=manifest_sha,
        projection="repo/base/image/init/install_config/P2P only; issue/gold/test_patch/F2P omitted")))
    return dict(path=str(output / ref["path"]), sha256=ref["sha256"])


def prepare_pool(dataset, output, run_id):
    dataset, output = Path(dataset).resolve(strict=True), Path(output).resolve()
    return _prepare_pool(dataset, output, run_id, (dataset / "selected/manifest.json").read_bytes())


def _prepare_pool(dataset, output, run_id, raw):
    from taskpilot.contracts.bundle import parse_json
    manifest = parse_json(raw.decode())
    rows = manifest["tasks"]
    if manifest["selection_status"] != "selected" or not rows:
        raise ContractError("Only the complete selected pool is allowed")
    ids = [row["instance_id"] for row in rows]
    if len(set(ids)) != len(ids):
        raise ContractError("Duplicate source instance identity")
    output.mkdir(parents=True, exist_ok=False)
    source_sha = hashlib.sha256(raw).hexdigest()
    refs, sampling_records = [], []
    for i, row in enumerate(rows):
        inventory_path = "inventories/" + str(i).zfill(4) + ".json"
        try:
            env, inventory_raw = _environment_document(dataset, row, run_id, inventory_path)
        except (ContractError, KeyError, ValueError) as exc:
            sampling_records.append(dict(source_instance_id=row['instance_id'], environment_ref=None,
                                         preparation_error=f'{type(exc).__name__}: {exc}'))
            continue
        write(output, inventory_path, inventory_raw)
        env_ref = write(output, "manifests/" + str(i).zfill(4) + ".json", encoded(env))
        item = dict(environment_id=env["environment_id"], revision=env["revision"], **env_ref)
        refs.append(item)
        sampling_records.append(dict(source_instance_id=row['instance_id'], environment_ref=item, preparation_error=None))
    if not refs:
        raise ContractError('Pool contains no protocol-valid environments')
    index_ref = write(output, "environment-index.json", encoded(dict(schema_version=1, environments=refs)))
    write(output, "pool-source.json", encoded(dict(dataset=str(dataset), selected_manifest_sha256=source_sha,
          source_instance_ids=ids, source_count=len(ids), sampling="uniform_with_replacement", sampling_records=sampling_records)))
    return dict(path=str(output / index_ref["path"]), sha256=index_ref["sha256"])
