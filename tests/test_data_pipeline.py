"""Focused composition units; real collectors and grading are covered by E2E."""
import asyncio
from copy import deepcopy
import hashlib
import json
import time

import pytest

from taskpilot.contracts import ContractError
from taskpilot.generation import data_pipeline as dp
from taskpilot.generation.admission import TeacherAdmission
from taskpilot.generation.environments import encoded, write


STATEMENT = b'Public API returns an independent snapshot.\r\n'


def fixture_pipeline():
    pipeline = object.__new__(dp.IssueFirstPipeline)
    pipeline.author = {'author_environment': {'allowed_categories': ['bug_fix'],
        'allowed_new_hidden_test_pattern': 'test_taskpilot_*.py'}}
    environment = dict(repository='fixture/repo', base_commit='a'*40, cwd='/testbed', test_runner={})
    inventory = {'tests': ['tests/test_original.py::test_original']}
    return pipeline, environment, inventory


def role_output(role, decision='accept'):
    if role == 'tests':
        value = dict(hidden_test_files=['tests/test_taskpilot_new.py'] if decision == 'accept' else [],
            requirements_coverage=[dict(requirement='Public behavior', tests=['tests/test_taskpilot_new.py::test_new'])]
                if decision == 'accept' else [],
            issue_assessment=dict(decision=decision, reason='Controlled unit assessment', quotes=[]))
        result = {'tests.json': encoded(value)}
        if decision == 'accept':result['hidden-tests.patch'] = b'CONTROLLED_TEST_PATCH'
        return result
    return {'gold.json': encoded(dict(implementation_files=['lib.py'], repair_explanation='GOLD_PRIVATE')),
            'implementation.patch': b'CONTROLLED_GOLD_PATCH'}


@pytest.mark.parametrize('limit', [1, 2])
def test_parallel_writers_obey_G_and_freeze_same_public_bytes(tmp_path, limit):
    pipeline, environment, inventory = fixture_pipeline()
    admission = TeacherAdmission(limit, [], started=time.monotonic())
    views = {};active = peak = 0
    async def episode(folder, role, env, inv, tid, revision, documents, **kwargs):
        async def accepted():
            nonlocal active, peak
            active += 1;peak = max(peak, active)
            views[role] = (deepcopy(documents), deepcopy(kwargs))
            try:
                await asyncio.sleep(.01)
                write(folder/'data-pipeline'/role, 'receipt.json', encoded({'unit_role': role}))
                return role_output(role)
            finally:active -= 1
        return await admission.run(role, tid, revision, accepted)
    pipeline.episode = episode
    files, records = asyncio.run(pipeline.writers(tmp_path, environment, inventory, 'task', 1,
        STATEMENT, dict(category='bug_fix', rationale='AUTHOR_PRIVATE_DIAGNOSIS')))
    assert peak == limit and files['problem_statement.md'] == STATEMENT
    assert set(records) == {'issue-first.json'}
    for role, (documents, kwargs) in views.items():
        assert set(documents) == {'problem_statement.md', 'issue.json', 'base.json'}
        assert documents['problem_statement.md'] == STATEMENT
        assert kwargs['binding']['statement_sha256'] == hashlib.sha256(STATEMENT).hexdigest()
        assert 'AUTHOR_PRIVATE_DIAGNOSIS' not in repr(documents)
        assert 'GOLD_PRIVATE' not in repr(documents) and 'CONTROLLED_TEST_PATCH' not in repr(documents)
    assert views['tests'] == views['gold']


def test_one_sided_failure_drains_other_writer_before_return(tmp_path):
    pipeline, environment, inventory = fixture_pipeline();done = []
    async def episode(folder, role, *args, **kwargs):
        if role == 'tests':raise dp.StageFailure(role, 'fixture failure')
        await asyncio.sleep(.01);done.append(role)
        return role_output(role)
    pipeline.episode = episode
    with pytest.raises(dp.StageFailure, match='fixture failure'):
        asyncio.run(pipeline.writers(tmp_path, environment, inventory, 'task', 1,
            STATEMENT, dict(category='bug_fix', rationale='private')))
    assert done == ['gold'] and not (tmp_path/'export/candidate.json').exists()


def test_outer_cancellation_does_not_abandon_dispatched_sibling(tmp_path):
    pipeline, environment, inventory = fixture_pipeline();finished = []
    async def scenario():
        ready = asyncio.Event();release = asyncio.Event();started = []
        async def episode(folder, role, *args, **kwargs):
            started.append(role)
            if len(started) == 2:ready.set()
            await release.wait();finished.append(role)
            write(folder/'data-pipeline'/role, 'receipt.json', encoded({'unit_role': role}))
            return role_output(role)
        pipeline.episode = episode
        task = asyncio.create_task(pipeline.writers(tmp_path, environment, inventory, 'task', 1,
            STATEMENT, dict(category='bug_fix', rationale='private')))
        await ready.wait();task.cancel();await asyncio.sleep(0)
        assert not task.done()
        release.set()
        with pytest.raises(asyncio.CancelledError):await task
    asyncio.run(scenario())
    assert set(finished) == {'tests', 'gold'} and not (tmp_path/'export/candidate.json').exists()


@pytest.mark.parametrize('decision,state', [('solution_disclosure', 'discarded'), ('underspecified', 'discarded'), ('uncertain', 'incomplete')])
def test_issue_assessment_rejects_without_rewrite_or_partial_bundle(tmp_path, decision, state):
    pipeline, environment, inventory = fixture_pipeline();roles = []
    async def episode(folder, role, *args, **kwargs):
        roles.append(role)
        return role_output(role, decision)
    pipeline.episode = episode
    with pytest.raises(dp.StageFailure) as failure:
        asyncio.run(pipeline.writers(tmp_path, environment, inventory, 'task', 1,
            STATEMENT, dict(category='bug_fix', rationale='private')))
    assert failure.value.phase == 'issue_assessment' and failure.value.state == state
    assert set(roles) == {'tests', 'gold'} and len(roles) == 2
    assert not (tmp_path/'bundle').exists() and not (tmp_path/'export/candidate.json').exists()


def test_repair_projection_only_mounts_own_old_patch_and_test_only_counterexample(tmp_path):
    pipeline, environment, inventory = fixture_pipeline();views = {}
    async def episode(folder, role, env, inv, tid, revision, documents, **kwargs):
        views[role] = deepcopy(documents)
        write(folder/'data-pipeline'/role, 'receipt.json', encoded({'unit_role': role}))
        return role_output(role)
    pipeline.episode = episode
    previous = {'tests': dict(patch=b'PRIVATE_OLD_TESTS', metadata=dict(hidden_test_files=['tests/test_old.py'])),
                'gold': dict(patch=b'PRIVATE_OLD_GOLD', metadata=dict(implementation_files=['lib.py']))}
    asyncio.run(pipeline.writers(tmp_path, environment, inventory, 'task', 2, STATEMENT,
        dict(category='bug_fix', rationale='PRIVATE_AUTHOR'), previous=previous,
        counterexample=dict(source=b'PRIVATE_COUNTEREXAMPLE', test_file='tests/test_taskpilot_quality_new.py'),
        repair_requirements=dict(requirements=['Public API returns an independent snapshot.'])))
    assert views['tests']['previous.patch'] == b'PRIVATE_OLD_TESTS'
    assert views['gold']['previous.patch'] == b'PRIVATE_OLD_GOLD'
    assert b'PRIVATE_OLD_GOLD' not in views['tests'].values()
    assert 'counterexample.py' not in views['gold'] and 'counterexample.json' not in views['gold']
    assert 'PRIVATE_OLD_TESTS' not in repr(views['gold']) and 'PRIVATE_COUNTEREXAMPLE' not in repr(views['gold'])
    assert 'PRIVATE_AUTHOR' not in repr(views)


def test_seed_gold_and_hidden_material_never_enter_issue_writer(tmp_path):
    pipeline, environment, inventory = fixture_pipeline();captured = {}
    async def episode(folder, role, env, inv, tid, revision, documents, **kwargs):
        assert role == 'issue';captured.update(documents)
        return {'problem_statement.md': STATEMENT, 'issue.json': encoded(dict(category='bug_fix', rationale='private'))}
    async def writers(*args, **kwargs):return {}, {}
    async def rewrite_statement(folder, tid, revision, statement): return statement
    pipeline.episode, pipeline.writers, pipeline.rewrite_statement = episode, writers, rewrite_statement
    asyncio.run(pipeline.compose(tmp_path, environment, inventory, 'task', 1,
        seed=dict(seed_id='seed', problem_statement='Public seed', gold_patch='SECRET_GOLD', hidden_tests_patch='SECRET_TESTS')))
    assert captured['seed.json'] == dict(seed_id='seed', problem_statement='Public seed')
    assert 'SECRET_' not in repr(captured)


def test_composition_has_no_learning_or_variant_admission_gate():
    assert not hasattr(dp, 'check_learning')
    assert not hasattr(dp.IssueFirstPipeline, 'evaluate')


def rewriting_pipeline():
    pipeline, environment, inventory = fixture_pipeline()
    pipeline.config = {'generation': dict(endpoint='http://localhost:9/v1', request_model='fixture',
        timeout_seconds=10, sampling={'temperature': .7})}
    pipeline.prompts = {'rewrite': dict(prompt_version='rewrite-v1', system='Report observed behavior.',
        user_template='{{PROBLEM_STATEMENT}}')}
    pipeline.teacher = TeacherAdmission(1, [], started=time.monotonic())
    async def measure(stage, tid, revision, call): return await call()
    pipeline.measure = measure
    return pipeline, environment, inventory


@pytest.mark.parametrize('revision', [1, 2])
def test_compose_rewrites_once_before_freezing_and_both_writers(tmp_path, revision):
    pipeline, environment, inventory = rewriting_pipeline()
    pipeline.config['refinement'] = {'enabled': True}
    final = '# Observed behavior\n\nThe public call should return an independent snapshot.\r\n'
    order, views = [], {}
    async def episode(folder, role, env, inv, tid, rev, documents, **kwargs):
        order.append(role)
        if role == 'issue':
            assert 'existing_test_ids' not in documents['base.json']
            assert inventory['tests'][0] not in repr(documents)
            assert inv == inventory
            if revision == 2:
                assert documents['parent-issue.md'] == STATEMENT
                assert documents['feedback.json'] == {'direction': 'harder'}
            return {'problem_statement.md': STATEMENT,
                'issue.json': encoded(dict(category='bug_fix', rationale='PRIVATE_ROOT_CAUSE'))}
        views[role] = deepcopy(documents)
        assert documents['base.json']['existing_test_ids'] == inventory['tests']
        assert documents['problem_statement.md'] == final.encode()
        assert kwargs['binding']['statement_sha256'] == hashlib.sha256(final.encode()).hexdigest()
        write(folder/'data-pipeline'/role, 'receipt.json', encoded({'unit_role': role}))
        return role_output(role)
    async def editor(settings, body, request_id):
        order.append('rewrite')
        assert order == ['issue', 'rewrite']
        assert request_id == f'task-r{revision}-rewrite'
        assert pipeline.teacher.active == 1
        assert body['messages'][1] == dict(role='user', content=STATEMENT.decode())
        assert 'PRIVATE_ROOT_CAUSE' not in repr(body) and 'base_commit' not in repr(body)
        assert 'tools' not in body and len(body['messages']) == 2
        return {'choices': [{'finish_reason': 'stop', 'message': {'content': final}}]}
    pipeline.episode, pipeline.rewrite_transport = episode, editor
    files, records = asyncio.run(pipeline.compose(tmp_path, environment, inventory, 'task', revision,
        parent_statement=STATEMENT.decode() if revision == 2 else None,
        feedback={'direction': 'harder'} if revision == 2 else None))
    assert order[:2] == ['issue', 'rewrite'] and sorted(order[2:]) == ['gold', 'tests']
    assert files['problem_statement.md'] == final.encode()
    composition = json.loads(records['issue-first.json'])
    assert composition['rewrite']['source_statement_sha256'] == hashlib.sha256(STATEMENT).hexdigest()
    assert composition['rewrite']['statement_sha256'] == composition['binding']['statement_sha256']
    assert (tmp_path/'data-pipeline/rewrite/input/problem_statement.md').read_bytes() == STATEMENT
    assert (tmp_path/'data-pipeline/frozen-issue/problem_statement.md').read_bytes() == final.encode()
    assert views['tests'] == views['gold']


@pytest.mark.parametrize('failure', ['truncated', 'empty', 'network'])
def test_rewrite_failure_stops_before_writers_without_fallback(tmp_path, failure):
    pipeline, environment, inventory = rewriting_pipeline()
    roles = []
    async def episode(folder, role, *args, **kwargs):
        roles.append(role)
        assert role == 'issue'
        return {'problem_statement.md': STATEMENT,
            'issue.json': encoded(dict(category='bug_fix', rationale='private'))}
    async def editor(*args):
        if failure == 'network':raise TimeoutError('response missing')
        return {'choices': [{'finish_reason': 'length' if failure == 'truncated' else 'stop',
            'message': {'content': 'Partial' if failure == 'truncated' else ' '}}]}
    pipeline.episode, pipeline.rewrite_transport = episode, editor
    with pytest.raises(dp.StageFailure) as caught:
        asyncio.run(pipeline.compose(tmp_path, environment, inventory, 'task', 1))
    assert roles == ['issue'] and caught.value.phase == 'rewrite'
    assert caught.value.kind == ('infra_error' if failure == 'network' else 'invalid_task')
    assert (tmp_path/'data-pipeline/rewrite/result.json').exists()
    assert not (tmp_path/'data-pipeline/frozen-issue').exists()
    assert not (tmp_path/'export').exists()
    assert pipeline.teacher.active == 0


def test_rewrite_cancellation_drains_request_and_keeps_teacher_slot(tmp_path):
    pipeline, _, _ = rewriting_pipeline()
    async def scenario():
        started, release = asyncio.Event(), asyncio.Event()
        async def editor(*args):
            started.set()
            await release.wait()
            return {'choices': [{'finish_reason': 'stop', 'message': {'content': 'Final issue'}}]}
        pipeline.rewrite_transport = editor
        task = asyncio.create_task(pipeline.rewrite_statement(tmp_path, 'task', 1, STATEMENT))
        await started.wait()
        task.cancel()
        await asyncio.sleep(0)
        assert not task.done() and pipeline.teacher.active == 1
        release.set()
        with pytest.raises(asyncio.CancelledError):await task
        assert pipeline.teacher.active == 0
    asyncio.run(scenario())
    assert (tmp_path/'data-pipeline/rewrite/problem_statement.md').read_text() == 'Final issue'
