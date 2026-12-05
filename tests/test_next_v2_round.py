"""Controller boundary tests; real native composition/execution is in E2E tests."""
import asyncio
from copy import deepcopy
import io
import json
from pathlib import Path
import socket

import pytest

from taskpilot.contracts import ContractError, load_task_package
from taskpilot.generation import data_pipeline as dp, quality
from taskpilot.generation import round as rounds
from taskpilot.generation.bundle import decode_export
from taskpilot.generation.environments import encoded, write
from taskpilot.generation.task_revision import build_revision
from taskpilot.runner import artifact
from test_generation import author, offline_task_images
from test_next_v2_config import issue_pipeline, pipeline as archived_pipeline
from test_quality import configure_round, execute_round
from test_refinement import round_setup


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '')
    monkeypatch.setenv('RAY_ENABLE_AUTO_CONNECT', '0')
    def denied(*args, **kwargs):
        pytest.fail('Round test attempted network access')
    monkeypatch.setattr(socket, 'create_connection', denied)
    monkeypatch.setattr(socket.socket, 'connect', denied)


@pytest.fixture
def next_round(round_setup, monkeypatch, tmp_path):
    x = round_setup
    config = configure_round(x)
    off_config = deepcopy(config)
    config['data_pipeline'] = issue_pipeline(tmp_path)
    config['generation'].pop('prompts')
    prompts = Path(__file__).parents[1]/'prompts'
    config['quality']['prompts'] = {stage: artifact(prompts/name) for stage, name in {
        'pre_review': 'issue-first-quality-pre-review.json',
        'post_review': 'issue-first-quality-post-review.json',
        'refinement_check': 'issue-first-quality-refinement-check.json'}.items()}
    config['quality'].update(post_review_enabled=True, refinement_check_enabled=False,
                             max_repairs=1, max_post_review_repairs=1)
    config['admission']['success_counts'] = [3, 4]
    config['refinement']['max_revisions'] = 3
    views, repairs, compositions, author_calls, outcomes = [], [], [], [], {}
    failure = {}

    class Pipeline:
        def __init__(self, config, author, teacher, transport, measure):
            self.teacher, self.measure = teacher, measure
        async def compose(self, folder, environment, inventory, tid, revision, **kwargs):
            if failure:
                raise dp.StageFailure(failure['phase'], 'Stage failed', kind=failure['kind'],
                                      state=failure['state'], record={'preserved': True})
            compositions.append(dict(revision=revision, **deepcopy(kwargs)))
            async def composed():
                # Deliberately reuse only the existing controller fixture export.
                # This is not a replacement for real collector/grader E2E coverage.
                response = await x['transport']({}, {'tasks': [{'task_id': tid}]}, tid)
                files = decode_export(response['results'][0]['metadata'])
                if revision > 1:
                    files['problem_statement.md'] = b'Expose value two with precise public behavior.\n'
                write(folder/'data-pipeline/issue', 'prompt.json', encoded(dict(
                    prompt_version='controller-fixture', system='fixture', user='fixture')))
                write(folder/'data-pipeline/issue/input', 'input-manifest.json', encoded(dict(snapshot_version=1, files={})))
                return files, {}
            return await self.teacher.run('initial' if revision == 1 else 'refinement', tid, revision,
                lambda: self.measure('issue', tid, revision, composed))

    class Gate:
        def __init__(self, config, author, teacher, transport, measure, **kwargs):
            self.author, self.teacher, self.measure = author, teacher, measure
        async def review(self, folder, task_path, stage, *args, **kwargs):
            package = load_task_package(folder/'bundle', task_path)
            revision = package.task['revision']
            async def reviewed():
                views.append((stage, revision))
                outcome = outcomes.get((stage, revision), 'clean')
                decision = outcome if isinstance(outcome, dict) else dict(decision=outcome)
                return dict(stage=stage, report={'counterexample': {'test_file':
                    'test_taskpilot_quality_fixture.py', 'test_ids': ['fixture']}}, **decision), {
                    'counterexample.py': b'def test_fixture(): pass\n'}
            return await self.teacher.run(stage, package.task['task_id'], revision,
                lambda: self.measure(stage, package.task['task_id'], revision, reviewed))
        async def replay(self, *args, **kwargs):
            return dict(status='complete', gold_failed=False)
        async def repair(self, folder, task_path, destination, *args):
            package = load_task_package(folder/'bundle', task_path)
            tid, revision = package.task['task_id'], package.task['revision']
            async def repaired():
                repairs.append(revision)
                files = {'problem_statement.md': package.task['problem_statement'].encode(),
                    'candidate.json': (folder/'bundle/generation/candidate.json').read_bytes(),
                    'implementation.patch': (folder/'bundle'/package.gold['patch']['path']).read_bytes(),
                    'hidden-tests.patch': (folder/'bundle'/package.grading['hidden_test_patch']['path']).read_bytes()}
                records = {'config.json': encoded(self.author), 'prompt.json': encoded({'prompt_version': 'fixture'})}
                return build_revision(folder/'bundle', task_path, destination/'bundle', files, records,
                    package.provenance['generator'], config['run_id'], kind_prefix='quality-repair-r' + str(revision + 1))
            return await self.teacher.run('quality_repair', tid, revision + 1,
                lambda: self.measure('quality_repair', tid, revision + 1, repaired))

    monkeypatch.setattr(dp, 'NextPipeline', Pipeline)
    monkeypatch.setattr(quality, 'QualityGate', Gate)
    async def transport(author_config, body, episode):
        author_calls.append((episode, deepcopy(body)))
        return await x['transport'](author_config, body, episode)
    transport.capabilities = {'artifact_submission_protocols': [2], 'generation_workflows': {'issue_first': 1}}

    def run(successes, *, decisions=None, q=1, r=1, mode='issue_first'):
        chosen = config
        if mode is None:
            chosen = deepcopy(off_config)
        elif mode in {'next_v1', 'next_v2'}:
            chosen = deepcopy(off_config)
            chosen['data_pipeline'] = archived_pipeline(tmp_path, 1 if mode == 'next_v1' else 2)
        chosen['quality'].update(max_repairs=q, max_post_review_repairs=r)
        generation = json.loads(x['gen_path'].read_text())
        generation['generation']['prompt_ref'] = (chosen['data_pipeline']['prompts']['issue']
            if mode == 'issue_first' else chosen['generation']['prompts']['initial'])
        x['gen_path'].write_bytes(encoded(generation))
        x['controls']['successes'] = successes
        outcomes.update(decisions or {})
        x['run_path'].write_bytes(encoded(chosen))
        return execute_round(x, transport)
    return dict(run=run, config=config, x=x, transport=transport, author_calls=author_calls,
                views=views, repairs=repairs, compositions=compositions, failure=failure)


@pytest.mark.parametrize('stage', ['pre_review', 'post_review', 'refinement_check'])
def test_quality_uncertainty_is_incomplete_not_backend_failure(next_round, stage):
    x = next_round
    revision = 2 if stage == 'refinement_check' else 1
    x['config']['quality']['refinement_check_enabled'] = stage == 'refinement_check'
    result = x['run']({1: 8 if revision == 2 else 4, 2: 4}, decisions={
        (stage, revision): dict(decision='incomplete', verdict='uncertain')})
    row = result['results'][0]
    assert row['state'] == 'incomplete' and row['error']['kind'] == 'quality_uncertain'
    assert row['error']['phase'] == stage
    assert not rounds.teacher_overload(row) and not result['selected']
    assert result['quality_repair_calls'] == 0


def test_quality_clean_goes_directly_to_calibration_without_learning_artifacts(next_round):
    result = next_round['run']({1: 4})
    assert result['target_met'] and result['rollouts_dispatched'] == 8
    assert next_round['views'] == [('pre_review', 1), ('post_review', 1)]
    assert not hasattr(dp.NextPipeline, 'evaluate')


def test_initial_and_full_refinement_use_one_composition_and_public_feedback(next_round):
    x = next_round
    result = x['run']({1: 8, 2: 4})
    assert result['target_met'] and result['refinement_calls'] == 1
    assert [row['revision'] for row in x['compositions']] == [1, 2]
    feedback = x['compositions'][1]['feedback']
    assert feedback['calibration']['successes'] == 8
    assert all(set(row) == {'attempt_id', 'seed', 'end_reason', 'valid', 'success'} for row in feedback['attempts'])
    assert not any(word in json.dumps(feedback) for word in ('gold.patch', 'solver.patch', 'test_ids', 'messages_path'))
    assert result['rollouts_dispatched'] == 16


@pytest.mark.parametrize('q,r', [(1, 1), (2, 2), (3, 1)])
def test_post_repair_refresh_cannot_start_q_or_refine_or_curriculum(next_round, q, r):
    x = next_round
    result = x['run']({1: 4, 2: 4}, decisions={('post_review', 1): 'repairable', ('pre_review', 2): 'repairable'}, q=q, r=r)
    assert not result['target_met'] and result['curriculum_count'] == 0
    assert result['quality_repair_calls'] == 1 and result['refinement_calls'] == 0
    assert x['repairs'] == [1]
    assert x['views'] == [('pre_review', 1), ('post_review', 1), ('pre_review', 2)]
    rows = result['results'][0]['revisions']
    assert [row['quality_repairs'] for row in rows] == [0, 0]
    assert [row['post_review_repairs'] for row in rows] == [0, 1]
    assert 'calibration' not in rows[-1]


def test_pre_repair_refresh_cannot_consume_second_q(next_round):
    x = next_round
    result = x['run']({1: 4, 2: 4}, decisions={('pre_review', 1): 'repairable', ('pre_review', 2): 'repairable'}, q=2)
    assert not result['target_met'] and result['quality_repair_calls'] == 1
    assert x['repairs'] == [1] and result['rollouts_dispatched'] == 0
    assert [row['quality_repairs'] for row in result['results'][0]['revisions']] == [0, 1]


def test_q_and_multiple_r_budgets_remain_independent(next_round):
    x = next_round
    result = x['run']({2: 4, 3: 4, 4: 4}, decisions={('pre_review', 1): 'repairable',
        ('post_review', 2): 'repairable', ('post_review', 3): 'repairable'}, q=2, r=2)
    assert result['target_met'] and result['quality_repair_calls'] == 3, result['results']
    assert x['repairs'] == [1, 2, 3]
    rows = result['results'][0]['revisions']
    assert [row['quality_repairs'] for row in rows] == [0, 1, 1, 1]
    assert [row['post_review_repairs'] for row in rows] == [0, 0, 1, 2]
    assert rows[-1]['post_review']['decision'] == 'skipped_after_final_repair'
    assert result['rollouts_dispatched'] == 24


def test_second_q_available_on_new_full_refinement_not_repair_refresh(next_round):
    x = next_round
    result = x['run']({2: 8, 4: 4, 5: 4, 6: 4}, decisions={('pre_review', 1): 'repairable',
        ('pre_review', 3): 'repairable', ('post_review', 4): 'repairable', ('post_review', 5): 'repairable'}, q=2, r=2)
    assert result['target_met'] and result['quality_repair_calls'] == 4, result['results']
    assert result['refinement_calls'] == 1 and x['repairs'] == [1, 3, 4, 5]
    rows = result['results'][0]['revisions']
    assert [row['quality_repairs'] for row in rows] == [0, 1, 1, 2, 2, 2]
    assert [row['post_review_repairs'] for row in rows] == [0, 0, 0, 0, 1, 2]
    assert result['rollouts_dispatched'] == 32


@pytest.mark.parametrize('kind,state', [('infra_error', 'incomplete'), ('invalid_review', 'incomplete'), ('issue_assessment', 'discarded')])
@pytest.mark.parametrize('phase', ['tests', 'rewrite'])
def test_stagefailure_preserves_true_phase_state_kind_and_record(next_round, kind, state, phase):
    x = next_round
    x['failure'].update(phase=phase, kind=kind, state=state)
    result = x['run']({1: 4});row = result['results'][0]
    assert row['state'] == state and row['error'] == dict(kind=kind, phase=phase, message='Stage failed', record={'preserved': True})
    assert rounds.teacher_overload(row) is (kind == 'infra_error')


def test_missing_capability_fails_before_started_marker_or_runtime(next_round):
    x = next_round;x['transport'].capabilities = {'ok': True}
    with pytest.raises(ContractError, match='matching Hermes'):x['run']({1: 4})
    assert not (x['x']['output']/'started.json').exists()
    assert not x['x']['runtime_instances'] and not x['compositions']


def test_async_capability_checked_before_runtime_and_first_teacher(next_round):
    x = next_round;probes = []
    async def capabilities(endpoint):
        assert not x['x']['runtime_instances'] and not x['compositions']
        probes.append(endpoint)
        return dict(ok=True, artifact_submission_protocols=[2], generation_workflows={'issue_first': 1})
    x['transport'].capabilities = capabilities
    assert x['run']({1: 4})['target_met'] and len(probes) == 1


@pytest.mark.parametrize('mode', ['next_v1', 'next_v2'])
def test_retired_workflows_rejected_before_execution(next_round, mode):
    with pytest.raises((ContractError, ValueError), match='retired|退役|issue_first'):
        next_round['run']({1: 4}, mode=mode)
    assert not next_round['x']['runtime_instances']


@pytest.mark.parametrize('mode', ['next_v1', 'next_v2'])
def test_retired_prepared_config_rejected_before_loading_generation_prompt(next_round, tmp_path, mode):
    x = next_round
    raw = json.loads(x['x']['run_path'].read_text())
    raw['data_pipeline'] = archived_pipeline(tmp_path, 1 if mode == 'next_v1' else 2)
    x['x']['run_path'].write_bytes(encoded(raw))
    with pytest.raises((ContractError, ValueError), match='retired|退役|issue_first'):
        rounds.load(tmp_path/'missing-generation-config.json', x['x']['run_path'])
    assert not x['x']['runtime_instances']


def test_protocol_two_without_workflow_marker_cannot_start(next_round):
    next_round['transport'].capabilities = {'artifact_submission_protocols': [2]}
    with pytest.raises(ContractError, match='does not support issue_first'):
        next_round['run']({1: 4})
    assert not next_round['x']['runtime_instances']


@pytest.mark.parametrize('protocols,accepted', [([2], True), ([1, 2], True), ([True], False), ([1], False), (None, False)])
def test_runtime_preflight_checks_actual_workflow_payload(monkeypatch, protocols, accepted):
    opened = []
    class Opener:
        def open(self, request, timeout):
            opened.append((request.full_url, timeout))
            return io.BytesIO(json.dumps(dict(ok=True, artifact_submission_protocols=protocols,
                generation_workflows={'issue_first': 1})).encode())
    monkeypatch.setattr(rounds.urllib.request, 'build_opener', lambda *args: Opener())
    if accepted:asyncio.run(rounds.ensure_submission_capability('http://fixture.invalid/v1/'))
    else:
        with pytest.raises(ContractError, match='matching Hermes'):
            asyncio.run(rounds.ensure_submission_capability('http://fixture.invalid/v1/'))
    assert opened == [('http://fixture.invalid/v1/taskpilot/capabilities', 10)]
