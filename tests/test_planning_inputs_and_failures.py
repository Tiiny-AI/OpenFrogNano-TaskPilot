"""Offline SWE preparation, public CLI, binding and reservation failure tests."""
import asyncio
from copy import deepcopy
import json
from pathlib import Path

import pytest

from taskpilot import cli, planning, runner
from taskpilot.contracts import ContractError
from taskpilot.generation import planned, round as rounds
from taskpilot.generation.environments import encoded
from test_batch_planning import Fake, response, write_ref
from test_generation import author
from test_planned_round import configure_planned, execute, make_manifest, planned_transport
from test_refinement import round_setup
from test_runner import cli_args
from test_runtime_protocols import example


def test_offline_preparation_and_public_planner_commands(round_setup, tmp_path, monkeypatch, capsys):
    x = round_setup
    config, _ = configure_planned(x, tmp_path, names=('lib.meaning', 'lib.handoff'))
    graph = planning.load_manifest(config.pop('planning'))
    run_path = tmp_path/'unplanned-run.json'
    run_path.write_bytes(encoded(config))
    target_path = tmp_path/'public-targets.json'
    target_path.write_bytes(encoded(graph['targets']))
    prepared = tmp_path/'prepared-planning'
    assert cli.main(['prepare-swe-planning', str(run_path), str(target_path), str(prepared)]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result['model_calls'] == 0 and result['environments'] == 1
    cfg = json.loads((prepared/'planner-config.json').read_text())
    catalog = json.loads(Path(cfg['catalog_ref']['path']).read_text())
    assert all(row['readiness'] == 'unknown' for row in catalog['environments'])
    assert all('test_runner=' in row['capabilities'][0] for row in catalog['environments'])
    assert x['runtime_instances'] == []
    uncreated = tmp_path/'dry-run-does-not-exist'
    assert cli.main(['plan-batch', str(prepared/'planner-config.json'), str(uncreated), '--dry-run']) == 0
    capsys.readouterr()
    assert not uncreated.exists()
    fake = Fake(response(graph['taxonomy']), response(graph['plan']))
    monkeypatch.setattr(planning, 'http_transport', fake)
    output = tmp_path/'public-plan-result'
    assert cli.main(['plan-batch', str(prepared/'planner-config.json'), str(output)]) == 0
    capsys.readouterr()
    assert len(fake.calls) == 2
    assert cli.main(['check-batch-plan', str(output/'manifest.json')]) == 0
    assert '目标录取 2' in capsys.readouterr().out
    with pytest.raises(FileExistsError):
        planned.prepare_inputs(run_path, target_path, prepared)


def test_run_cli_planning_flag_is_opt_in_and_dry_run_only(example, tmp_path, monkeypatch, capsys):
    monkeypatch.delenv('SOURCE_ROOT', raising=False)
    root = tmp_path/'future-planned-run'
    context = tmp_path/'context.md'
    context.write_text('# Offline author context\n')
    args = cli_args(example, root) + ['--pipeline.target_tasks', '2', '--no-quality.post_review_enabled',
        '--generation.proposer_context', str(context), '--generation.proposer_context_format', 'markdown',
        '--generation.proposer_context_checkpoint', str(example/'model'),
        '--generation.proposer_context_revision', 'offline-revision']
    config = runner.build_config(runner.parser().parse_args(args))[1]
    assert 'planning' not in config
    ref, _ = make_manifest(config, tmp_path/'cli-plan')
    assert runner.main(args + ['--planning.plan', ref['path'], '--dry-run']) == 0
    actual = json.loads(capsys.readouterr().out)
    assert actual == dict(config, planning=ref, planning_policy=dict(candidate_multiplier=2, type_check_mode='assigned_fit'))
    assert not root.exists()


@pytest.mark.parametrize('mutation', ['target', 'calibration', 'context', 'quality', 'checkpoint', 'admission-policy'])
def test_swe_semantic_binding_rejects_mismatched_run_before_execution(round_setup, tmp_path, mutation):
    x = round_setup
    config, _ = configure_planned(x, tmp_path)
    if mutation == 'target': config['admission']['target_task_count'] += 1
    elif mutation == 'calibration': config['calibration']['budget']['max_turns'] += 1
    elif mutation == 'context': config['generation']['proposer_context']['sha256'] = 'f'*64
    elif mutation == 'quality': config['quality']['enabled'] = False
    elif mutation == 'checkpoint': config['inputs']['checkpoint'] = '/another/checkpoint'
    else: config['admission']['iteration'] = 2
    with pytest.raises(ContractError): planned.load(config)
    assert x['runtime_instances'] == []


def test_catalog_cannot_substitute_same_bytes_from_an_unbound_environment_file(round_setup, tmp_path):
    x = round_setup
    config, _ = configure_planned(x, tmp_path)
    graph = planning.load_manifest(config['planning'])
    catalog = graph['catalog']
    original = Path(catalog['environments'][0]['source_ref']['path'])
    copy = tmp_path/'different-environment.json'
    copy.write_bytes(original.read_bytes())
    catalog['environments'][0]['source_ref'] = write_ref(copy, copy.read_bytes(), raw=True)
    catalog_ref = write_ref(tmp_path/'changed-catalog.json', catalog)
    manifest = graph['manifest']
    manifest['bindings']['catalog_ref'] = catalog_ref
    config['planning'] = write_ref(tmp_path/'changed-manifest.json', manifest)
    planning.load_manifest(config['planning'])
    with pytest.raises(ContractError, match='pool reference'): planned.load(config)


@pytest.mark.parametrize('fault', ['assignment', 'selection', 'selected'])
def test_persistence_failure_does_not_consume_or_leak_direction_quota(round_setup, tmp_path, monkeypatch, fault):
    x = round_setup
    configure_planned(x, tmp_path, target=1, names=('one-type',))
    transport, _ = planned_transport(x)
    module = planned if fault == 'assignment' else rounds
    original = module.write
    def write(root, name, raw):
        selected = (fault == 'selected' and name.startswith('selected/'))
        if name == fault + '.json' or selected:
            raise OSError('trusted offline persistence failure')
        return original(root, name, raw)
    monkeypatch.setattr(module, 'write', write)
    with pytest.raises(ContractError, match='persistence|persist|replayed'):
        execute(x, transport)
    coverage = json.loads((x['output']/'planning/coverage.json').read_text())
    assert all(row['selected'] == row['inflight'] == 0 for row in coverage['directions'])
    assert coverage['selected_task_directions'] == {}


def test_policy_only_entry_cannot_ignore_a_bound_batch_plan(round_setup, tmp_path):
    from taskpilot.generation.policy import run_policy_round
    x = round_setup
    configure_planned(x, tmp_path)
    with pytest.raises(ContractError, match='full taskpilot round'):
        asyncio.run(run_policy_round(x['gen_path'], x['run_path'], x['output']))
    assert x['runtime_instances'] == []
