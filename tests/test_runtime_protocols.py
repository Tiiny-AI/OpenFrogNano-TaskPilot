"""Artifact integration and failure boundaries using real temp files, no services."""

from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys

from jsonschema import Draft202012Validator
import pytest

from taskpilot.adapters import GradeRequest, RolloutRequest, check_grade_response, episode_action
from taskpilot.cli import main
from taskpilot.config import ConfigError, apply_overrides, freeze_run_config, load_run_config
from taskpilot.contracts import (
    ContractError, check_checkpoint, check_environment_index,
    load_task_package, schema_document, solver_row, validate_document,
)
from taskpilot.contracts.dataset import check_calibration_summary, check_dataset
from taskpilot.contracts.shapes import SHAPES, schema_filename
from taskpilot.generation.quality_review import statement_index
from taskpilot.lifecycle import TaskState, admission_decision, check_transition
from test_analysis import evidence, context_for, config_for
from test_analysis_molt import native

REPO = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("offline_fixture", REPO / "scripts/build_offline_example.py")
builder = importlib.util.module_from_spec(spec)
spec.loader.exec_module(builder)
RECORDS = "calibration/task-001/r1"


@pytest.fixture
def example(tmp_path):
    return builder.build(tmp_path / "example")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def update(path, field, value):
    data = read(path)
    data[field] = value
    builder.write(path, data)


def reseal(root):
    """Re-hash containers after a deliberate mutation to exercise deeper invariants."""
    def references(value):
        if isinstance(value, dict):
            if "path" in value and "sha256" in value and not value["path"].startswith("/"):
                value["sha256"] = builder.artifact(root / value["path"])["sha256"]
            for child in value.values():
                references(child)
        elif isinstance(value, list):
            for child in value:
                references(child)
    for path in [root / "calibration/context.json", *sorted((root / RECORDS).glob("attempt-*.json")), root / RECORDS / "summary.json"]:
        data = read(path)
        references(data)
        builder.write(path, data)
    manifest = read(root / "manifest.json")
    manifest["files"] = [builder.artifact(p, root) for p in sorted(root.rglob("*")) if p.is_file() and p.name != "manifest.json"]
    # Resource manifests are included too (their name is also manifest.json).
    manifest["files"] += [builder.artifact(p, root) for p in sorted((root / "resources").rglob("manifest.json"))]
    builder.write(root / "manifest.json", manifest)


def test_complete_example_has_consistent_config_profile_checkpoint_and_admission(example, capsys):
    assert check_checkpoint(example / "model") == str(example / "model")
    assert not (example / "checkpoint.json").exists()
    assert not (example / "profile").exists()
    assert check_environment_index(example / "dataset/environment-index.json")
    config = load_run_config(example / "run.toml", ready=True)
    assert config.ready
    package = check_dataset(example / "dataset")
    assert package.summaries[0]["successes"] == 1
    # Only the naturally finished synthetic attempt contributes a success.
    assert check_calibration_summary(example / "dataset", RECORDS + "/summary.json")["admission"] == "admitted"
    for args in (
        ["check-checkpoint", str(example / "model")],
        ["check-environment-index", str(example / "dataset/environment-index.json")],
        ["check-run-config", str(example / "run.toml"), "--ready"],
        ["check-dataset", str(example / "dataset")],
        ["check-calibration", str(example / "dataset"), RECORDS + "/summary.json"],
    ):
        assert main(args) == 0
    assert not capsys.readouterr().err


@pytest.mark.parametrize('version', [1, 2])
def test_published_archive_reads_retired_run_config_without_loading_prompts(example, tmp_path, version):
    from taskpilot.config import validate_execution_mode
    from test_next_v2_config import pipeline
    from test_quality_config import quality_settings
    root = example/'dataset'
    config_path = root/'calibration/effective-config.json'
    config = read(config_path)
    config['quality'] = quality_settings()
    config['data_pipeline'] = pipeline(tmp_path, version)
    # The archive reader validates reference SHAPES, not active runtime templates.
    for ref in config['data_pipeline']['prompts'].values():
        Path(ref['path']).unlink()
    builder.write(config_path, config)
    digest = builder.artifact(config_path)['sha256']
    for path in (root/RECORDS).glob('attempt-*.json'):
        update(path, 'run_config_sha256', digest)
    reseal(root)
    manifest = read(root/'manifest.json')
    manifest['calibration_context_ref']['sha256'] = builder.artifact(root/'calibration/context.json')['sha256']
    builder.write(root/'manifest.json', manifest)
    assert check_dataset(root).manifest['task_count'] == 1
    with pytest.raises(ConfigError, match='migrate to issue_first'):
        validate_execution_mode(config)


def test_fifth_round_uses_its_rule_without_a_second_target_setting(example):
    config = load_run_config(example / 'run.toml', ready=True, overrides=[
        'admission.iteration=5', 'calibration.N=3', 'calibration.seeds=[101,102,103]'])
    assert config.ready and 'target' not in config.data['admission']
    from taskpilot.lifecycle import admission_target
    assert admission_decision(3, 3, 1, admission_target(config.data['admission']['iteration'])) == 'admitted'


def test_all_exported_schemas_accept_real_fixtures_and_reject_unknown_fields(example, evidence, native, tmp_path):
    root = example / "dataset"
    package = load_task_package(root, "tasks/task-001/r1.json")
    samples = {
        "candidate-work": read(example / "candidate-work.json"),
        "generation-config": read(example / "generation-config.json"),
        "task": package.task, "environment": package.environment, "gold": package.gold,
        "grading": package.grading, "provenance": package.provenance, "solver-row": solver_row(package),
        "existing-tests": read(root / "resources/environment-tests/env-001/r1.json"),
        "checkpoint": str(example / "model"),
        "environment-index": read(root / "environment-index.json"), "run-config": read(root / "calibration/effective-config.json"),
        "calibration-context": read(root / "calibration/context.json"), "validation-record": read(root / RECORDS / "validation.json"),
        "grade-record": read(root / RECORDS / "grade-1.json"), "attempt-record": read(root / RECORDS / "attempt-1.json"),
        "calibration-summary": read(root / RECORDS / "summary.json"), "dataset": read(root / "manifest.json"),
    }
    from test_calibration import failure_evidence
    attempt = samples['attempt-record']
    request = GradeRequest('grade-failure-1', attempt['attempt_id'], package.grading, package.environment,
                           dict(attempt['patch_ref'], path=str(root / attempt['patch_ref']['path'])))
    samples['solver-failure-record'] = failure_evidence(request, example)
    from test_quality_config import quality_report
    samples['quality-report'] = quality_report()
    index = statement_index(package.task['problem_statement'], '')
    samples['quality-review'] = dict(schema_version=2, verdict='clean', findings=[],
        requirements=[dict(statement_id=index['statements'][0]['paragraphs'][0]['statement_id'],
                           explanation='Checked the current requirement and its evidence.')])
    samples['validation-evidence'] = evidence
    samples['proposer-context'] = context_for(evidence)
    samples['analysis-config'] = read(config_for(tmp_path, evidence))
    samples['molt-validation-selection'] = native[2]
    # Keep the registry-wide check exhaustive as planning and fit protocols evolve.
    samples['quality-review-planned'] = dict(samples['quality-review'], schema_version=3, task_type_id=None)
    samples['quality-review-planned-v4'] = dict(samples['quality-review'], schema_version=4,
        assigned_type_fit='match', type_fit_reason='Current observable requirement matches the assigned type.',
        type_fit_statement_ids=[index['statements'][0]['paragraphs'][0]['statement_id']])
    from taskpilot import planning
    from test_batch_planning import example as planning_example, Fake, response
    old_root = tmp_path / 'schema-planning-v1'
    old_root.mkdir()
    old_path, old_config, taxonomy, allocation = planning_example(old_root)
    old_receipt = planning.plan(old_path, old_root/'output', transport=Fake(response(taxonomy), response(allocation)))
    graph = planning.load_manifest(old_receipt['manifest_ref'])
    samples.update({'batch-planning-config': old_config, 'batch-plan': graph['plan'],
        'batch-plan-manifest': graph['manifest'], 'batch-taxonomy': graph['taxonomy'],
        'planning-profile': graph['profile'], 'planning-targets': graph['targets'], 'planning-catalog': graph['catalog']})
    from test_planning_v2 import fixture as v2_fixture, Model, run_v2
    new_root = tmp_path / 'schema-planning-v2'
    new_root.mkdir()
    new_path, new_config, taxonomy, allocation = v2_fixture(new_root)
    graph = planning.load_manifest(run_v2(new_path, new_root/'output', Model(taxonomy, allocation))['manifest_ref'])
    samples.update({'batch-planning-config-v2': new_config, 'batch-plan-v2': graph['plan'],
        'batch-plan-manifest-v2': graph['manifest'], 'batch-environment-pools': graph['pools'],
        'batch-environment-reviews': graph['reviews'],
        'direction-environment-review': graph['reviews']['reviews'][0]})
    from test_data_pipeline_config import evidence as design_evidence
    from test_next_v2_config import pipeline as archived_pipeline, issue_pipeline
    samples['data-pipeline-config'] = issue_pipeline(tmp_path)
    samples['design-evidence'] = design_evidence()
    samples['data-pipeline-config-v2'] = archived_pipeline(tmp_path)
    # Archived union branches remain structurally readable, never executable.
    for version in (1, 2):
        archived = archived_pipeline(tmp_path, version)
        validate_document('data-pipeline-config', archived)
        Draft202012Validator(schema_document('data-pipeline-config')).validate(archived)
    design_v2 = deepcopy(samples['design-evidence'])
    design_v2['schema_version'] = 2
    design_v2['private']['proposed_skills'] = design_v2['private'].pop('learning_targets')
    samples['design-evidence-v2'] = design_v2
    assert set(samples) == set(SHAPES)
    for kind, sample in samples.items():
        schema = schema_document(kind)
        Draft202012Validator.check_schema(schema)
        Draft202012Validator(schema).validate(sample)
        validate_document(kind, sample)
        assert read(REPO / "schemas" / schema_filename(kind)) == schema
        invalid = {**sample, "unapproved_field": "value"} if isinstance(sample, dict) else {"model_dir": sample}
        assert not Draft202012Validator(schema).is_valid(invalid)
        with pytest.raises(ContractError):
            validate_document(kind, invalid)


def test_draft_lists_missing_parameters_and_cannot_be_frozen(tmp_path, capsys):
    config = load_run_config(REPO / "configs/run.toml")
    assert config.data['calibration']['N'] == 8
    assert config.data['admission']['target_task_count'] == 300
    assert config.data['refinement']['max_revisions'] == 4
    assert set(config.data['refinement']) == {'enabled', 'max_revisions'}
    assert config.data['refinement']['enabled'] is False
    assert "calibration.N" not in config.pending
    assert "generation.max_tokens" not in config.pending
    assert config.data["generation"]["max_tokens"] is None
    assert config.data["generation"]["deployment_version"] is None
    with pytest.raises(ConfigError, match="待定字段"):
        load_run_config(REPO / "configs/run.toml", ready=True)
    destination = tmp_path / "effective.json"
    with pytest.raises(ConfigError, match="不能冻结"):
        freeze_run_config(config, destination)
    assert not destination.exists()
    assert main(["check-run-config", str(REPO / "configs/run.toml"), "--ready"]) == 2
    assert "generation.timeout_seconds" in capsys.readouterr().err


def test_overrides_are_typed_frozen_and_cannot_overwrite(example):
    config = load_run_config(example / "run.toml", ready=True, overrides=["calibration.budget.max_turns=5"])
    output = example / "effective.json"
    digest = freeze_run_config(config, output)
    assert read(output)["calibration"]["budget"]["max_turns"] == 5
    assert builder.artifact(output)["sha256"] == digest
    original = output.read_bytes()
    with pytest.raises(ConfigError, match="无法写入"):
        freeze_run_config(config, output)
    assert output.read_bytes() == original
    with pytest.raises(ConfigError, match="未知字段"):
        apply_overrides({}, ["calibration.termination_rule=\"legacy\""])


@pytest.mark.parametrize("override", [
    "calibration.N=3", "calibration.N=true", "calibration.N=0",
    "calibration.seeds=[101,101]", "calibration.sampling.temperature=0",
    "calibration.sampling.top_p=0", "calibration.sampling.temperature=NaN",
    "admission.target=\"positive_up_to_half\"", "calibration.budget.max_context_tokens=10",
    "execution.hermes_endpoint=\"http://user:password@example.invalid\"", "limits.max_rollouts=1",
    "limits.max_generation_calls=1", "limits.max_time_seconds=1",
    "execution.hermes_endpoint=\"http://example.invalid:bad-port\"",
])
def test_invalid_effective_configuration_is_rejected(example, override):
    with pytest.raises(ConfigError):
        load_run_config(example / "run.toml", ready=True, overrides=[override])


def test_ready_config_checks_actual_prompt_and_input_digests(example):
    (example / "prompts/initial.txt").write_text("changed prompt")
    with pytest.raises(ConfigError, match="SHA-256"):
        load_run_config(example / "run.toml", ready=True)


@pytest.mark.parametrize("field", ["harness", "termination_rule", "tool_execution"])
def test_fixed_hermes_behavior_is_not_a_run_field(example, field):
    config = read(example / "dataset/calibration/effective-config.json")
    config[field] = "legacy"
    with pytest.raises(ContractError, match="未知字段"):
        validate_document("run-config", config)


def test_hermes_end_rule_and_rollout_visibility_boundary(example):
    from taskpilot.adapters.molt_runtime import hermes_payload

    assert episode_action(None) == episode_action([]) == "final"
    assert episode_action([{"name": "terminal", "arguments": {}}]) == "continue"
    with pytest.raises(ContractError, match="解析失败"):
        episode_action([], parse_error=True)
    root = example / "dataset"
    package = load_task_package(root, "tasks/task-001/r1.json")
    config = read(root / "calibration/effective-config.json")
    request = dict(request_id="request", attempt_id="attempt", solver_input=solver_row(package),
                   checkpoint=str(example / "model"),
                   seed=101, sampling=config["calibration"]["sampling"], budget=config["calibration"]["budget"])
    payload = hermes_payload(RolloutRequest(**request), "http://solver.test/v1", "policy", "EMPTY")
    assert payload["visible_reasoning"] is False
    assert "reasoning_disabled" not in payload
    request["solver_input"]["gold_patch_ref"] = package.task["gold_patch_ref"]
    with pytest.raises(ContractError, match="未知字段"):
        RolloutRequest(**request)


@pytest.mark.parametrize("mutation", ["missing_weights", "missing_tokenizer", "missing_config", "latest", "escape", "not_directory", "relative"])
def test_checkpoint_detects_incomplete_or_mutable_exports(example, mutation):
    model = example / "model"
    if mutation == "missing_weights":
        (model / "model.safetensors").unlink()
    elif mutation == "missing_tokenizer":
        (model / "tokenizer.json").unlink()
    elif mutation == "missing_config":
        (model / "config.json").unlink()
    elif mutation == "latest":
        model = example / "latest"
        model.symlink_to(example / "model", target_is_directory=True)
    elif mutation == "not_directory":
        model = model / "config.json"
    elif mutation == "relative":
        model = Path("relative/model")
    else:
        weight = model / "model.safetensors"
        outside = example / "outside.safetensors"
        outside.write_bytes(weight.read_bytes())
        weight.unlink()
        weight.symlink_to(outside)
    with pytest.raises(ContractError):
        check_checkpoint(model)


def test_checkpoint_never_opens_weights_or_requires_a_file_inventory(example, monkeypatch):
    weights = example / 'model/model.safetensors'
    weights.write_bytes(b'weights changed since export')
    builder.write(example / 'model/added_tokens.json', {})
    original = Path.open

    def no_weights(self, *args, **kwargs):
        if self == weights:
            pytest.fail('checkpoint check attempted to read model weights')
        return original(self, *args, **kwargs)

    monkeypatch.setattr(Path, 'open', no_weights)
    assert check_checkpoint(example / 'model') == str(example / 'model')


@pytest.mark.parametrize('shard', ['missing.safetensors', '../outside.safetensors', 'invalid.txt', 1])
def test_checkpoint_verifies_indexed_shards(example, shard):
    model = example / "model"
    (model / "model.safetensors").rename(model / "model-00001-of-00001.safetensors")
    index = model / "model.safetensors.index.json"
    builder.write(index, {"weight_map": {"layer": "model-00001-of-00001.safetensors"}})
    check_checkpoint(model)
    builder.write(index, {"weight_map": {"layer": shard}})
    with pytest.raises(ContractError):
        check_checkpoint(model)


def test_checkpoint_rejects_empty_chat_template(example):
    model = example / "model"
    builder.write(model / "tokenizer_config.json", {"chat_template": "   "})
    with pytest.raises(ContractError, match="chat template"):
        check_checkpoint(model)


def test_checkpoint_checks_separate_template_and_alternative_hf_files(example):
    model = example / 'model'
    builder.write(model / 'tokenizer_config.json', {})
    (model / 'chat_template.jinja').write_text('template {{ messages }}')
    (model / 'tokenizer.json').unlink()
    (model / 'vocab.json').write_text('{}')
    (model / 'merges.txt').write_text('fixture')
    (model / 'model.safetensors').rename(model / 'pytorch_model.bin')
    assert check_checkpoint(model) == str(model)
    (model / 'chat_template.jinja').write_text('  ')
    with pytest.raises(ContractError, match='chat template'):
        check_checkpoint(model)


def test_old_checkpoint_manifest_is_rejected(example):
    config = load_run_config(example / 'run.toml').data
    config['inputs']['checkpoint'] = {'path': '/old/checkpoint.json', 'sha256': '0' * 64}
    with pytest.raises(ContractError):
        validate_document('run-config', config)


def test_environment_index_binds_ids_digests_and_unique_versions(example):
    path = example / "dataset/environment-index.json"
    index = read(path)
    index["environments"][0]["environment_id"] = "wrong-id"
    builder.write(path, index)
    with pytest.raises(ContractError, match="身份"):
        check_environment_index(path)
    index["environments"].append(deepcopy(index["environments"][0]))
    builder.write(path, index)
    with pytest.raises(ContractError, match="重复"):
        check_environment_index(path)


@pytest.mark.parametrize("field,value", [
    ("publication", {"dataset_id":"old", "version":"v1", "destination":"/old"}),
    ("profile", {}),
])
def test_removed_run_metadata_is_rejected(example, field, value):
    config = read(example / "dataset/calibration/effective-config.json")
    config[field] = value
    with pytest.raises(ContractError, match="未知字段"):
        validate_document("run-config", config)


@pytest.mark.parametrize("mutation", ["status", "count", "duplicate", "checksum", "unlisted", "projection", "identity", "incomplete", "seed", "attempt_id", "validation", "grade", "test_coverage", "config_binding", "missing_grade", "task_path"])
def test_dataset_rejects_invalid_publication_or_calibration(example, mutation):
    root = example / "dataset"
    if mutation in {"status", "count", "duplicate"}:
        manifest = read(root / "manifest.json")
        if mutation == "status":
            manifest["status"] = "staging"
        elif mutation == "count":
            manifest["task_count"] = 2
        else:
            manifest["tasks"].append(deepcopy(manifest["tasks"][0]))
            manifest["task_count"] = 2
        builder.write(root / "manifest.json", manifest)
    elif mutation == "checksum":
        (root / "train.jsonl").write_text("damaged")
    elif mutation == "unlisted":
        (root / "unlisted.txt").write_text("unlisted")
    else:
        if mutation == "projection":
            row = json.loads((root / "train.jsonl").read_text())
            row["prompt"] = "different issue"
            (root / "train.jsonl").write_text(json.dumps(row) + "\n")
        elif mutation == "identity":
            update(root / RECORDS / "attempt-1.json", "run_config_sha256", "0" * 64)
        elif mutation == "incomplete":
            summary = read(root / RECORDS / "summary.json")
            summary.update(attempts=summary["attempts"][:1], valid_attempts=1, successes=1, admission="incomplete")
            builder.write(root / RECORDS / "summary.json", summary)
        elif mutation == "seed":
            update(root / RECORDS / "attempt-2.json", "seed", 101)
        elif mutation == "attempt_id":
            update(root / RECORDS / "attempt-2.json", "attempt_id", "attempt-1")
        elif mutation == "validation":
            update(root / RECORDS / "validation.json", "valid", False)
        elif mutation == "grade":
            update(root / RECORDS / "grade-1.json", "patch_sha256", "0" * 64)
        elif mutation == "test_coverage":
            grade = read(root / RECORDS / "grade-1.json")
            grade["tests"] = grade["tests"][:1]
            builder.write(root / RECORDS / "grade-1.json", grade)
        elif mutation == "config_binding":
            config = read(root / "calibration/effective-config.json")
            config["inputs"]["checkpoint"] = str(example / "different-model")
            builder.write(root / "calibration/effective-config.json", config)
        elif mutation == "task_path":
            alias = root / "resources/task-alias.json"
            shutil.copyfile(root / "tasks/task-001/r1.json", alias)
            manifest = read(root / "manifest.json")
            manifest["tasks"][0]["path"] = "resources/task-alias.json"
            builder.write(root / "manifest.json", manifest)
        else:
            update(root / RECORDS / "attempt-1.json", "grade_ref", None)
        reseal(root)
    with pytest.raises(ContractError):
        check_dataset(root)


def test_published_dataset_requires_its_own_context(example):
    root = example / "dataset"
    manifest = read(root / "manifest.json")
    manifest["calibration_context_ref"]["scope"] = "run"
    builder.write(root / "manifest.json", manifest)
    with pytest.raises(ContractError, match="自身的公共校准上下文"):
        check_dataset(root)


def test_dataset_is_portable_without_original_config_profile_and_run_paths(example, tmp_path):
    relocated = tmp_path / "relocated-dataset"
    shutil.copytree(example / "dataset", relocated)
    shutil.rmtree(example)
    package = check_dataset(relocated)
    assert package.manifest["task_count"] == 1


def test_infrastructure_error_does_not_count_as_model_failure(example):
    root = example / "dataset"
    attempt = read(root / RECORDS / "attempt-2.json")
    attempt.update(end_reason="infra_error", error={"kind": "infra_error", "code": "unavailable", "message": "fixture service unavailable"})
    builder.write(root / RECORDS / "attempt-2.json", attempt)
    summary = read(root / RECORDS / "summary.json")
    summary.update(valid_attempts=1, admission="incomplete")
    builder.write(root / RECORDS / "summary.json", summary)
    reseal(root)
    assert check_calibration_summary(root, RECORDS + "/summary.json")["valid_attempts"] == 1
    with pytest.raises(ContractError, match="尚未完成"):
        check_dataset(root)


def test_grade_response_must_echo_request_and_exact_tests(example):
    root = example / "dataset"
    package = load_task_package(root, "tasks/task-001/r1.json")
    grade = read(root / RECORDS / "grade-1.json")
    request = GradeRequest(grade["request_id"], grade["attempt_id"], package.grading, package.environment,
                           builder.artifact(root / RECORDS / "attempt-1.patch"))
    check_grade_response(request, grade)
    grade["request_id"] = "wrong-request"
    with pytest.raises(ContractError, match="request_id"):
        check_grade_response(request, grade)


@pytest.mark.parametrize(("n", "valid", "successes", "target", "decision"), [
    (4, 4, 2, "exact_half", "admitted"), (4, 4, 1, "exact_half", "refinement_required"),
    (4, 3, 2, "exact_half", "incomplete"), (5, 5, 2, "positive_up_to_half", "admitted"),
    (5, 5, 0, "positive_up_to_half", "refinement_required"), (5, 5, 3, "positive_up_to_half", "refinement_required"),
])
def test_admission_requires_complete_n_and_exact_iteration_boundary(n, valid, successes, target, decision):
    assert admission_decision(n, valid, successes, target) == decision


def test_task_transition():
    check_transition(TaskState.GENERATED, TaskState.VALIDATED)
    with pytest.raises(ContractError):
        check_transition(TaskState.GENERATED, TaskState.ADMITTED)
    with pytest.raises(ContractError):
        check_transition(TaskState.REFINEMENT_REQUIRED, TaskState.GENERATED)


def test_all_phase_zero_checks_work_with_backend_imports_and_network_forbidden(example):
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
socket.socket.connect = socket.socket.connect_ex = socket.create_connection = reject
from pathlib import Path
from taskpilot.cli import main
root = Path(sys.argv[2])
assert main(['check-checkpoint', str(root/'model')]) == 0
assert main(['check-run-config', str(root/'run.toml'), '--ready']) == 0
assert main(['check-dataset', str(root/'dataset')]) == 0
"""
    result = subprocess.run([sys.executable, "-I", "-c", code, str(REPO / "src"), str(example)], capture_output=True, text=True, timeout=20)
    assert result.returncode == 0, result.stderr
