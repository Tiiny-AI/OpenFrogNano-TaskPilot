"""Dynamic-plan transport and real round scheduling with offline SWE fixtures."""
import asyncio
from copy import deepcopy
import hashlib
import json
from pathlib import Path

import pytest

from taskpilot import cli, planning, runner
from taskpilot.adapters import teacher_hermes
from taskpilot.adapters.task_images import ImageTasks
from taskpilot.contracts import ContractError, load_task_package, solver_row, validate_document
from taskpilot.generation import planned, quality, refinement
from taskpilot.generation.environments import encoded
from taskpilot.generation.round import prepare, run
from taskpilot.planning_runtime import AUTHOR_SYSTEM, REVIEW_SYSTEM, QuotaLedger
from test_batch_planning import Fake, response, write_ref
from test_generation import author
from test_quality import configure_round, metadata, quality_bundle
from test_quality_review import IDENTITY, STATEMENT, model_report
from test_refinement import round_setup, run_stopped
from test_runner import cli_args
from test_runtime_protocols import example


def make_manifest(config, folder, *, adapter_id='swe-taskpilot', names=('meaning', 'handoff')):
    folder.mkdir()
    index = json.loads(Path(config['inputs']['environment_index']['path']).read_text())
    index_path = Path(config['inputs']['environment_index']['path'])
    source = index['environments'][0]
    env_id = source['environment_id']
    profile = dict(schema_version=1, profile_id='offline-plan', adapter_id=adapter_id,
        solver_id='offline-solver', settings=dict(checkpoint=config['inputs']['checkpoint'],
        solver_revision='offline-revision', calibration=config['calibration'], admission=config['admission'],
        environment_index=config['inputs']['environment_index']))
    taxonomy = dict(schema_version=1, types=[dict(type_id=name, name=name, definition='Observable ' + name,
        includes=['A coherent public behavior'], excludes=['Unrelated changes'], evidence_task_ids=['target-' + name]) for name in names],
        task_assignments=[dict(task_id='target-' + name, type_id=name) for name in names],
        unknown_task_ids=[], limitations=['Synthetic examples, not measured model ability'])
    target = config['admission']['target_task_count']
    assert target >= len(names)
    quotas = [1] * len(names)
    quotas[-1] += target - len(names)
    allocation = dict(schema_version=1, directions=[dict(direction_id='direction-' + name, type_id=name,
        quota=quota, environment_ids=[env_id], author_brief='Exercise ' + name + ' only',
        rationale='Trusted offline example') for name, quota in zip(names, quotas)],
        coverage_gaps=[], limitations=['Environment setup still requires source checks'])
    catalog = dict(schema_version=1, environments=[dict(environment_id=env_id, adapter_id=adapter_id,
        description='Trusted synthetic Python package', capabilities=list(names), readiness='unknown',
        source_ref=dict(path=str((index_path.parent / source['path']).resolve()), sha256=source['sha256']))])
    cfg = dict(schema_version=1, profile_ref=write_ref(folder/'profile.json', profile),
        targets_ref=write_ref(folder/'targets.json', dict(schema_version=1, tasks=[dict(task_id='target-' + name,
            statement='Public ' + name + ' requirement') for name in names])),
        catalog_ref=write_ref(folder/'catalog.json', catalog),
        context_ref={key: config['generation']['proposer_context'][key] for key in ('path', 'sha256')},
        target_selected=target, planner=dict(endpoint='https://offline.invalid/v1', request_model='fake-planner',
            credential_env=None, temperature=0, max_tokens=1000, timeout_seconds=2))
    config_path = folder/'planner-config.json'
    config_path.write_bytes(encoded(cfg))
    fake = Fake(response(taxonomy), response(allocation))
    receipt = planning.plan(config_path, folder/'result', transport=fake)
    return receipt['manifest_ref'], config_path


def configure_planned(x, tmp_path, *, target=2, names=('meaning', 'handoff')):
    config = configure_round(x)
    config['quality']['post_review_enabled'] = False
    config['quality']['refinement_check_enabled'] = False
    config['execution']['max_inflight_tasks'] = 4
    config['ramp'] = dict(initial=4, tick_seconds=300, batch=1, batch_seconds=0, step=30, slow_step=10)
    config['admission']['target_task_count'] = target
    context = tmp_path/'global-context.md'
    context.write_text('# Private author observations\nCONTEXT_AUTHOR_ONLY\n')
    config['generation']['proposer_context'] = dict(write_ref(context, context.read_bytes(), raw=True),
        format='markdown', solver=dict(checkpoint=config['inputs']['checkpoint'], revision='offline-revision',
                                      identity_basis='operator_attested'))
    ref, config_path = make_manifest(config, tmp_path/'planner', names=names)
    config['planning'] = ref
    gen = json.loads(x['gen_path'].read_text())
    gen['execution']['max_inflight_tasks'] = config['execution']['max_inflight_tasks']
    gen['generation']['proposer_context'] = config['generation']['proposer_context']
    x['gen_path'].write_bytes(encoded(gen))
    x['run_path'].write_bytes(encoded(config))
    x['controls']['successes'] = {1: 4, 2: 4, 3: 4}
    return config, config_path


def planned_transport(x, *, type_override='assigned', schema=3, defect_first=False):
    calls = []
    source = b'def test_case():\n    from lib import value\n    assert value == 2\n'
    async def transport(config, body, episode):
        if not episode.endswith('-pre_review') and not episode.endswith('-quality-repair'):
            return await x['transport'](config, body, episode)
        inputs = Path(body['tasks'][0]['docker_volumes'][0].split(':/taskpilot-input:ro')[0])
        package = load_task_package(inputs/'parent', 'task.json')
        if episode.endswith('-pre_review'):
            assignment = json.loads((x['output']/'candidates'/package.task['task_id']/'assignment.json').read_text())
            actual = assignment['type_id'] if type_override == 'assigned' else type_override
            model = model_report(package.task['problem_statement'],
                verdict='defect' if defect_first and package.task['revision'] == 1 else 'clean', kind='test_gap')
            if schema == 3:
                model.update(schema_version=3, task_type_id=actual)
            elif schema == 4:
                index = json.loads((inputs/'statement-index.json').read_text())
                model.update(schema_version=4, task_type_id=actual, assigned_type_fit='match',
                    type_fit_reason='Current public requirement matches the assigned synthetic behavior.',
                    type_fit_statement_ids=[next(row['paragraphs'][0]['statement_id'] for row in index['statements'] if row['source'] == 'current')])
            files = {'review.json': encoded(model)}
            if model.get('counterexample'):
                files['counterexample.py'] = source
            calls.append((package.task['task_id'], package.task['revision'], deepcopy(body), actual))
        else:
            canonical = json.loads((inputs/'review.json').read_text())
            candidate = json.loads((inputs/'parent/generation/candidate.json').read_text())
            counter = canonical['counterexample']
            candidate['hidden_test_files'].append(counter['test_file'])
            files = {'problem_statement.md': package.task['problem_statement'].encode(),
                'candidate.json': encoded(candidate),
                'implementation.patch': (inputs/'parent'/package.gold['patch']['path']).read_bytes(),
                'hidden-tests.patch': (inputs/'parent'/package.grading['hidden_test_patch']['path']).read_bytes()
                    + quality.counterexample_patch(counter, source)}
            assert 'AUTHOR_ASSIGNMENT_JSON' in body['tasks'][0]['prompt']
        return dict(results=[dict(task_id=episode, success=True, completed=True, partial=False,
            metadata=dict(metadata(files), last_model_response=dict(content='{"status":"ready_for_export"}')))])
    return transport, calls


def execute(x, transport, *, after=None):
    prepare(x['gen_path'], x['run_path'], x['output'], selection_seed=17)
    if after is not None:
        return asyncio.run(run_stopped(x['gen_path'], x['run_path'], x['output'], after=after,
                                      transport=transport, validator=x['validator']))
    return asyncio.run(asyncio.wait_for(run(x['gen_path'], x['run_path'], x['output'],
        transport=transport, validator=x['validator'], images=ImageTasks([])), timeout=15))


def test_quota_ledger_reserves_final_selected_counts_and_rejects_duplicate_completions():
    ledger = QuotaLedger([dict(direction_id='one', type_id='arbitrary-z', quota=1),
                          dict(direction_id='two', type_id='different-domain', quota=2)])
    ledger.reserve('first', 'one')
    assert ledger.remaining('one') == 0
    with pytest.raises(ContractError): ledger.reserve('extra', 'one')
    with pytest.raises(ContractError): ledger.reserve('first', 'two')
    ledger.finish('first')
    assert ledger.remaining('one') == 1
    ledger.reserve('replacement', 'one')
    ledger.finish('replacement', accepted=True)
    with pytest.raises(ContractError): ledger.finish('replacement', accepted=True)
    assert ledger.summary()['directions'][0]['selected'] == 1
    assert ledger.summary()['selected_task_directions'] == {'replacement': 'one'}
    assert ledger.summary()['complete'] is False


@pytest.mark.parametrize('type_id', ['random-type', None])
def test_planned_schema_normalizes_type_separately_from_canonical_quality(type_id):
    model = model_report()
    model.update(schema_version=3, task_type_id=type_id)
    validate_document('quality-review-planned', model)
    canonical, _ = quality.parse_report(metadata({'review.json': encoded(model)}), IDENTITY, STATEMENT,
        'Original', task_type_ids=['random-type'])
    assert canonical['schema_version'] == 1 and 'task_type_id' not in canonical


def test_unknown_type_and_legacy_schema_cannot_satisfy_planned_review():
    for schema, type_id in [(2, None), (3, 'unlisted')]:
        model = model_report()
        if schema == 3: model.update(schema_version=3, task_type_id=type_id)
        with pytest.raises(ContractError):
            quality.parse_report(metadata({'review.json': encoded(model)}), IDENTITY, STATEMENT,
                                 'Original', task_type_ids=['random-type'])


def test_closed_contracts_stay_closed_and_profile_settings_are_explicitly_open():
    from taskpilot.contracts.shapes import _shape
    with pytest.raises(ContractError):
        _shape({'unexpected': True}, {'type': 'object', 'required': [], 'properties': {}}, 'closed')
    _shape({'custom': {'nested': [1, 'x']}}, {'type': 'object', 'additionalProperties': True}, 'open')
    with pytest.raises(ContractError): _shape(['a', 'b'], {'type': 'array', 'items': {'type': 'string'}, 'maxItems': 1}, 'array')
    with pytest.raises(ContractError): _shape('abc', {'type': 'string', 'maxLength': 2}, 'string')


def test_real_round_fills_each_dynamic_quota_without_surplus_or_solver_leak(round_setup, tmp_path):
    x = round_setup
    configure_planned(x, tmp_path)
    transport, calls = planned_transport(x)
    result = execute(x, transport)
    assert result['target_met'] and result['planning']['complete']
    assert len(result['selected']) == 2 and result['surplus'] == []
    assert result['initial_tasks'] == 2
    assert {row['selected'] for row in result['planning']['directions']} == {1}
    assert all(row['inflight'] == 0 for row in result['planning']['directions'])
    assert all(REVIEW_SYSTEM in call[2]['system_prompt'] for call in calls)
    for task_id, body in x['calls']:
        assert AUTHOR_SYSTEM in body['system_prompt']
        assert 'AUTHOR_ASSIGNMENT_JSON' in body['tasks'][0]['prompt']
    for item in result['selected']:
        visible = json.dumps(solver_row(load_task_package(Path(item['bundle_root']), item['task_path'])))
        assert 'CONTEXT_AUTHOR_ONLY' not in visible and 'AUTHOR_ASSIGNMENT_JSON' not in visible
    assert (x['output']/'planning/coverage.json').exists()


def test_same_direction_survives_full_refinement_with_fresh_type_review(round_setup, tmp_path):
    x = round_setup
    configure_planned(x, tmp_path, target=1, names=('opaque-capability',))
    x['controls']['successes'] = {1: 0, 2: 4}
    transport, calls = planned_transport(x)
    result = execute(x, transport)
    assert result['target_met'] and result['refinement_calls'] == 1
    assert [item[1] for item in calls] == [1, 2]
    assert all(item[3] == 'opaque-capability' for item in calls)
    assert all('AUTHOR_ASSIGNMENT_JSON' in body['tasks'][0]['prompt'] for _, body in x['calls'])


@pytest.mark.parametrize('type_id', [None, 'other-valid'])
def test_wrong_or_uncertain_type_rejects_before_calibration(round_setup, tmp_path, type_id):
    x = round_setup
    configure_planned(x, tmp_path, names=('expected', 'other-valid'))
    original, _ = planned_transport(x, type_override=type_id)
    if type_id is not None:
        # Return the other valid type for each actual assignment, never an invented ID.
        async def transport(config, body, episode):
            response = await original(config, body, episode)
            if episode.endswith('-pre_review'):
                from taskpilot.generation.bundle import decode_export
                files = decode_export(response['results'][0]['metadata'], expected={'review.json'})
                model = json.loads(files['review.json'])
                inputs = Path(body['tasks'][0]['docker_volumes'][0].split(':/taskpilot-input:ro')[0])
                task = json.loads((inputs/'parent/task.json').read_text())
                assigned = json.loads((x['output']/'candidates'/task['task_id']/'assignment.json').read_text())['type_id']
                model['task_type_id'] = 'other-valid' if assigned == 'expected' else 'expected'
                response['results'][0]['metadata'].update(metadata({'review.json': encoded(model)}))
            return response
    else:
        transport = original
    result = execute(x, transport, after=2)
    assert not result['target_met'] and result['rollouts_dispatched'] == 0
    assert all(item['error']['code'] in {'assignment_uncertain', 'assignment_mismatch'} for item in result['results'])
    assert all(row['selected'] == row['inflight'] == 0 for row in result['planning']['directions'])


def test_planned_repair_rechecks_current_type_instead_of_legacy_skip(round_setup, tmp_path, monkeypatch):
    x = round_setup
    configure_planned(x, tmp_path, target=1, names=('repair-capability',))
    transport, calls = planned_transport(x, defect_first=True)
    async def replay(self, folder, task_path, report, source, name, **kwargs):
        counter = report['counterexample']
        return dict(status='complete', decision='repairable', gold_failed=False, solver_failed=False,
                    supported_test_gap=True, counterexample_tests=[counter['test_file'] + '::test_case'])
    monkeypatch.setattr(quality.QualityGate, 'replay', replay)
    result = execute(x, transport)
    assert result['target_met'] and result['quality_repair_calls'] == 1
    assert [item[1] for item in calls] == [1, 2]
    assert result['selected'][0]['revision'] == 2
    current = result['results'][0]['revisions'][-1]['pre_review']
    assert current['task_type_id'] == 'repair-capability' and current['decision'] == 'clean'


def test_source_failures_block_only_run_environment_and_end_with_coverage_gap(round_setup, tmp_path, monkeypatch):
    x = round_setup
    configure_planned(x, tmp_path)
    async def reject(endpoint, body):
        return dict(check_version=1, key=body['key'], status='rejected', code='source_p2p_inventory_mismatch')
    monkeypatch.setattr('taskpilot.generation.source_check.check_remote', reject)
    transport, _ = planned_transport(x)
    result = execute(x, transport)
    assert not result['target_met'] and result['stop_reason'] == 'planning_blocked'
    assert result['generation_calls'] == 0
    assert result['planning']['blocked_environment_ids']
    assert all(item['inflight'] == 0 for item in result['planning']['directions'])


def test_swe_adapter_rejects_other_profile_before_runtime_creation(round_setup, tmp_path):
    x = round_setup
    config, _ = configure_planned(x, tmp_path)
    bundle = planning.load_manifest(config['planning'])
    bundle['profile']['adapter_id'] = 'terminal-adapter'
    # A valid generic terminal plan still must not enter the SWE executor.
    root = tmp_path/'other-profile'
    config.pop('planning')
    ref, _ = make_manifest(config, root, adapter_id='terminal-adapter')
    config['planning'] = ref
    with pytest.raises(ContractError, match='swe-taskpilot'):
        planned.load(config)
    assert x['runtime_instances'] == []
