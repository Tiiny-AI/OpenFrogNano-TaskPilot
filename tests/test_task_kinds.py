"""Task-kind quotas are orthogonal to the planner's capability directions."""
import json
import random

import pytest

from collections import Counter

from taskpilot import runner
from taskpilot.adapters.teacher_hermes import render_prompt
from taskpilot.contracts import ContractError
from taskpilot.generation.planned import PlannedRound
from taskpilot.planning_runtime import KindLedger, QuotaLedger, kind_quotas

KINDS = [
    dict(kind='bug_fix', weight=82, instruction='Fix one public defect.'),
    dict(kind='feature_request', weight=13, instruction='Add one public capability.'),
    dict(kind='refactor', weight=2, instruction='Change structure without changing behavior.'),
    dict(kind='performance_optimization', weight=3, instruction='Make one measurable improvement.'),
]


def test_kind_quotas_sum_to_target_and_follow_weights():
    assert kind_quotas(KINDS, 300) == [246, 39, 6, 9]
    assert sum(kind_quotas(KINDS, 300)) == 300


def test_kind_quotas_require_a_positive_slot_per_kind():
    with pytest.raises(ContractError):
        kind_quotas(KINDS, 3)


def test_kind_ledger_reserve_commit_release():
    ledger = KindLedger(KINDS, target_task_count=300)
    ledger.reserve('t1', 'bug_fix')
    assert ledger.remaining('bug_fix') == 246 * 1 - 1
    assert ledger.prepare_commit('t1')
    ledger.finish('t1', accepted=True)
    assert ledger.selected['bug_fix'] == 1
    assert ledger.final_remaining('bug_fix') == 245


def test_kind_ledger_release_does_not_consume_quota():
    ledger = KindLedger(KINDS, target_task_count=300)
    ledger.reserve('t1', 'refactor')
    ledger.finish('t1', accepted=False)
    assert ledger.selected['refactor'] == 0
    assert ledger.final_remaining('refactor') == 6


def test_kind_choose_skips_full_kinds():
    ledger = KindLedger([dict(KINDS[0], weight=1), dict(KINDS[1], weight=1)], target_task_count=2)
    ledger.reserve('t1', 'bug_fix')
    assert ledger.prepare_commit('t1')
    ledger.finish('t1', accepted=True)
    rng = random.Random(0)
    assert ledger.choose(rng) == 'feature_request'


def test_kind_choose_stops_when_every_kind_is_full():
    ledger = KindLedger([KINDS[0]], target_task_count=1)
    ledger.reserve('t1', 'bug_fix')
    assert ledger.prepare_commit('t1')
    ledger.finish('t1', accepted=True)
    assert ledger.choose(random.Random(0)) is None


def test_parse_task_kinds_validates_and_requires_allowed_categories():
    parsed = runner.parse_task_kinds(json.dumps(KINDS), ['bug_fix', 'feature_request', 'refactor',
                                                        'performance_optimization'])
    assert [row['kind'] for row in parsed] == [row['kind'] for row in KINDS]
    assert runner.parse_task_kinds(None, ['bug_fix']) is None
    with pytest.raises(ValueError, match='Duplicate'):
        runner.parse_task_kinds(json.dumps([KINDS[0], KINDS[0]]), ['bug_fix'])
    with pytest.raises(ValueError, match='allowed_categories'):
        runner.parse_task_kinds(json.dumps([KINDS[1]]), ['bug_fix'])
    with pytest.raises(ValueError, match='Unknown task kind'):
        runner.parse_task_kinds(json.dumps([dict(kind='docs', weight=1, instruction='x')]), ['bug_fix'])
    with pytest.raises(ValueError, match='positive integer'):
        runner.parse_task_kinds(json.dumps([dict(kind='bug_fix', weight=0, instruction='x')]), ['bug_fix'])


def test_planned_reserve_returns_kind_to_the_author_and_exporter(tmp_path):
    plan = object.__new__(PlannedRound)
    plan.ledger = QuotaLedger([dict(direction_id='dir-1', type_id='type-1', quota=1,
                                    author_brief='Exercise the public behavior.')])
    plan.types = [dict(type_id='type-1', name='Type', definition='Public behavior', includes=[], excludes=[])]
    plan.ref = dict(path='/planning/manifest.json', sha256='a' * 64)
    plan.sampling_by_task = {}
    plan.sampling_counts = Counter()
    plan.sampled_environments = {}
    result = plan.reserve('task-1', 'dir-1', tmp_path, 'env-1',
                          kind='feature_request', kind_instruction='Add one public capability.')
    assert result['kind'] == 'feature_request'
    assert result['kind_instruction'] == 'Add one public capability.'
    archived = json.loads((tmp_path / 'assignment.json').read_text())
    assert archived['kind'] == result['kind']
    assert archived['kind_instruction'] == result['kind_instruction']


def test_render_prompt_adds_the_assigned_kind():
    prompt = dict(prompt_version='fixture', system='BASE SYSTEM',
                  user_template='ENV {{ENVIRONMENT_JSON}}\nREQ {{CREATION_REQUEST}}')
    environment = dict(repository='https://github.com/x/y', base_commit='a' * 40, cwd='/testbed',
                       initialization=[], test_runner=dict(framework='pytest'))
    inventory = dict(tests=['tests/test_x.py::test_x'])
    author = dict(allowed_implementation_roots=['*'], allowed_new_hidden_test_pattern='test_taskpilot_*.py',
                  allowed_categories=['feature_request'])
    assignment = dict(kind='feature_request', kind_instruction='Add one public capability.')
    rendered = render_prompt(prompt, environment, inventory, author, assignment=assignment)
    assert 'TASK KIND' in rendered['system']
    assert 'feature_request' in rendered['system']
    assert 'Add one public capability.' in rendered['system']
    assert 'AUTHOR_ASSIGNMENT_JSON' in rendered['user']
