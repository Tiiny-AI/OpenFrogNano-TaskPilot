"""Offline configuration bindings for an opt-in resident solver; no runtime start."""
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path

from jsonschema import Draft202012Validator
import pytest

from taskpilot import runner
from taskpilot.config import ConfigError, RunConfig, check_run_inputs, load_run_config
from taskpilot.contracts import ContractError, schema_document, validate_document
import offline_example as builder
from round_inputs import cli_args


@pytest.fixture(autouse=True)
def local_source_only(monkeypatch):
    monkeypatch.delenv('SOURCE_ROOT', raising=False)


def effective(example, tmp_path, *extra):
    return runner.build_config(runner.parser().parse_args(
        cli_args(example, tmp_path / 'external-solver-run') + list(extra)))[1]


@pytest.fixture
def manifest(tmp_path):
    path = tmp_path / 'resident.json'
    # Format belongs to the runtime; configuration binds these exact bytes only.
    path.write_bytes(b'{ "fixture": "resident solver", "schema_version": 999 }\n')
    return path


def test_default_runtime_and_legacy_frozen_bytes_are_unchanged(example, tmp_path):
    config = effective(example, tmp_path)
    assert config['runtime'] == dict(actor_cpus=1.0, max_concurrency=2400,
        engines_per_node=8, tensor_parallel_size=1, gpu_memory_utilization=.9,
        max_num_batched_tokens=32768, engine_seed=42, solver_memory_mib=4096,
        grading_cpus=2, grading_memory_mib=4096, grading_wait_seconds=2100)
    assert 'external_solver' not in config['runtime']
    frozen = RunConfig(config, ()).encoded()
    check_run_inputs(config)
    validate_document('run-config', config)
    assert RunConfig(config, ()).encoded() == frozen
    assert RunConfig(effective(example, tmp_path), ()).encoded() == frozen
    legacy = load_run_config(example / 'run.toml', ready=True)
    assert 'runtime' not in legacy.data
    assert load_run_config(example / 'run.toml', ready=True).encoded() == legacy.encoded()


def test_cli_binds_resolved_path_and_exact_bytes(example, tmp_path, manifest, monkeypatch):
    monkeypatch.chdir(tmp_path)
    args = runner.parser().parse_args(cli_args(example, tmp_path / 'external-solver-run')
        + ['--solver.manifest', manifest.name])
    assert vars(args)['solver.manifest'] == Path(manifest.name)
    _, config = runner.build_config(args)
    assert config['runtime']['external_solver'] == dict(path=str(manifest.resolve()),
        sha256=hashlib.sha256(manifest.read_bytes()).hexdigest())
    assert not (tmp_path / 'external-solver-run').exists()


def test_dry_run_only_prints_binding(example, tmp_path, manifest, capsys):
    assert runner.main(cli_args(example, tmp_path / 'dry-run')
        + ['--solver.manifest', str(manifest), '--dry-run']) == 0
    config = json.loads(capsys.readouterr().out)
    assert config['runtime']['external_solver'] == runner.artifact(manifest)
    assert not (tmp_path / 'dry-run').exists()


def test_modified_manifest_is_rejected(example, tmp_path, manifest):
    config = effective(example, tmp_path, '--solver.manifest', str(manifest))
    manifest.write_bytes(manifest.read_bytes() + b' ')
    with pytest.raises(ContractError, match='SHA-256'):
        check_run_inputs(config)


@pytest.mark.parametrize('raw', [b'not JSON', b'{"x": 1, "x": 2}', b'{"x": NaN}', b'\xff'])
def test_local_manifest_must_be_json_data(example, tmp_path, manifest, raw):
    manifest.write_bytes(raw)
    with pytest.raises(ContractError):
        effective(example, tmp_path, '--solver.manifest', str(manifest))


@pytest.mark.parametrize('kind', ['missing', 'directory', 'fifo'])
def test_local_manifest_must_be_regular_file(example, tmp_path, kind):
    path = tmp_path / 'not-a-manifest'
    if kind == 'directory':
        path.mkdir()
    elif kind == 'fifo':
        os.mkfifo(path)
    with pytest.raises(ValueError, match='solver.manifest'):
        effective(example, tmp_path, '--solver.manifest', str(path))
    config = effective(example, tmp_path)
    config['runtime']['external_solver'] = dict(path=str(path), sha256='0' * 64)
    with pytest.raises(ContractError):
        check_run_inputs(config)


def test_toml_and_override_preserve_explicit_binding(example, tmp_path, manifest):
    config = effective(example, tmp_path, '--solver.manifest', str(manifest))
    toml_path = tmp_path / 'external.toml'
    toml_path.write_text(builder.toml_text(config), encoding='utf-8')
    loaded = load_run_config(toml_path, ready=True)
    assert loaded.data['runtime']['external_solver'] == config['runtime']['external_solver']
    validate_document('run-config', loaded.data)
    Draft202012Validator(schema_document('run-config')).validate(loaded.data)
    legacy = load_run_config(example / 'run.toml', ready=True,
        overrides=['runtime=' + json.dumps(config['runtime'])])
    assert legacy.data['runtime']['external_solver'] == config['runtime']['external_solver']
    manifest.write_text('{}', encoding='utf-8')
    with pytest.raises(ConfigError, match='SHA-256'):
        load_run_config(toml_path, ready=True)


@pytest.mark.parametrize('binding', [None, {}, {'path': '/resident.json'},
    {'path': 'relative.json', 'sha256': 'a' * 64},
    {'path': '/resident.json', 'sha256': 'A' * 64},
    {'path': '/resident.json', 'sha256': 'a' * 64, 'endpoint': 'http://extra.test'}])
def test_invalid_bindings_fail_contract_schema_and_toml_override(example, tmp_path, binding):
    config = effective(example, tmp_path)
    config['runtime']['external_solver'] = deepcopy(binding)
    with pytest.raises(ContractError):
        validate_document('run-config', config)
    assert list(Draft202012Validator(schema_document('run-config')).iter_errors(config))
    with pytest.raises(ConfigError):
        load_run_config(example / 'run.toml', ready=True, check_inputs=False,
            overrides=['runtime=' + json.dumps(config['runtime'])])


def test_unknown_runtime_field_still_fails(example, tmp_path):
    config = effective(example, tmp_path)
    config['runtime']['external_solver_typo'] = {}
    with pytest.raises(ContractError):
        validate_document('run-config', config)
    with pytest.raises(ConfigError):
        load_run_config(example / 'run.toml', ready=True, check_inputs=False,
            overrides=['runtime=' + json.dumps(config['runtime'])])


def test_run_schema_allows_optional_external_solver():
    schema = schema_document('run-config')
    runtime = schema['properties']['runtime']
    assert 'external_solver' in runtime['properties']
    assert 'external_solver' not in runtime['required']


def test_cli_binding_routes_to_runtime_without_start(example, tmp_path, manifest, monkeypatch):
    from taskpilot.generation.round import make_runtime
    calls = []
    sentinel = object()
    def capture(*args, **kwargs):
        calls.append((args, kwargs))
        return sentinel
    monkeypatch.setattr('taskpilot.adapters.molt_runtime.MoltRuntime', capture)
    config = effective(example, tmp_path, '--solver.manifest', str(manifest))
    assert make_runtime(config, tmp_path / 'output') is sentinel
    assert calls[-1][1]['external_solver'] == config['runtime']['external_solver']
    legacy = effective(example, tmp_path)
    assert make_runtime(legacy, tmp_path / 'legacy-output') is sentinel
    assert 'external_solver' not in calls[-1][1]


@pytest.mark.parametrize('inherit_cache_dirs', [False, True])
def test_solver_runtime_cache_and_concurrency_defaults(tmp_path, monkeypatch, inherit_cache_dirs):
    from taskpilot.adapters.molt_runtime import runtime_from_config

    monkeypatch.setenv('TRITON_CACHE_DIR', '/tmp/custom-triton')
    config = {
        'execution': {'hermes_endpoint': 'http://test-hermes', 'solver_endpoint': 'http://test-solver',
                      'ray_address': 'local', 'control_node': 'node', 'solver_nodes': ['node'],
                      'resources': {'cpus_per_environment': 2, 'rollout_resource_name': 'GPU'}},
        'calibration': {'budget': {'max_context_tokens': 8192}},
        'runtime': {'grading_cpus': 2},
    }
    runtime = runtime_from_config(config, 'fixture', tmp_path, inherit_cache_dirs=inherit_cache_dirs)
    assert runtime.runtime_env['env_vars']['TRITON_CACHE_DIR'] == (
        '/tmp/custom-triton' if inherit_cache_dirs else '/tmp/taskpilot/triton')
    assert runtime.max_concurrency == 1000
    assert runtime_from_config(config, 'fixture', tmp_path, default_max_concurrency=64).max_concurrency == 64
    config['runtime']['max_concurrency'] = 8
    assert runtime_from_config(config, 'fixture', tmp_path, default_max_concurrency=64).max_concurrency == 8
