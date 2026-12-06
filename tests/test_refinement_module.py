"""Detachable difficulty refinement and independent frozen R3 editor, offline."""
import asyncio
from copy import deepcopy
import json
from pathlib import Path

from jsonschema import Draft202012Validator
import pytest

from taskpilot import PROMPT_ROOT, runner
from taskpilot.config import (check_run_inputs, load_refinement_prompt, load_run_config,
                             refinement_round_limit)
from taskpilot.contracts import ContractError, schema_document
from taskpilot.generation import data_pipeline, refinement, quality, round as rounds
from taskpilot.generation.admission import TeacherAdmission
from taskpilot.generation.config import generation_from_run
from taskpilot.generation.environments import encoded
from test_generation import author, offline_task_images
from round_fixtures import controller_round
from test_refinement import round_setup
from round_inputs import cli_args

REPO = Path(__file__).resolve().parents[1]


pytestmark = pytest.mark.usefixtures('offline_only')


def effective(example, tmp_path, flags=()):
    return runner.build_config(runner.parser().parse_args(
        cli_args(example, tmp_path/'new-run') + list(flags)))[1]


def test_new_cli_binds_r3_separately_from_issue_and_freezes_custom_override(example, tmp_path):
    c = effective(example, tmp_path, ['--refinement.enabled'])
    assert c['refinement']['enabled'] is True
    ref = c['refinement']['prompt']
    prompt = load_refinement_prompt(c)
    assert ref == runner.artifact(PROMPT_ROOT / 'issue-first-refine.json')
    assert prompt['prompt_version'] == 'taskpilot-refine-20261111-r3-soft-few-shot-review-v2-real-parents'
    assert c['data_pipeline']['prompts']['issue'] != ref
    custom = tmp_path/'custom.json'
    custom.write_text(json.dumps(dict(prompt, prompt_version='custom-editor')))
    changed = effective(example, tmp_path, ['--refinement.enabled', '--refinement.prompt', str(custom)])
    assert load_refinement_prompt(changed)['prompt_version'] == 'custom-editor'
    assert changed['data_pipeline'] == c['data_pipeline']
    custom.write_text('{}')
    with pytest.raises(ContractError, match='SHA'):
        check_run_inputs(changed)


@pytest.mark.parametrize('flags,enabled', [([], False), (['--quality.refinement_check_enabled'], False), (['--refinement.enabled'], True), (['--no-refinement.enabled'], False),
    (['--no-refinement.enabled', '--refinement.enabled'], True)])
def test_cli_switch_and_round_budget(example, tmp_path, flags, enabled):
    c = effective(example, tmp_path, flags)
    assert c['refinement']['enabled'] is enabled
    assert ('prompt' in c['refinement']) is enabled
    assert refinement_round_limit(c) == (3 if enabled else 1)
    assert Draft202012Validator(schema_document('run-config')).is_valid(c)


@pytest.mark.parametrize('check_flags', [[], ['--quality.refinement_check_enabled']])
def test_disabled_does_not_resolve_any_editor_or_refinement_check_prompt(example, tmp_path, check_flags):
    c = effective(example, tmp_path, ['--no-refinement.enabled', '--refinement.prompt', '/missing-r3',
        '--prompts.quality_refinement_check', '/missing-check']+check_flags)
    assert 'prompt' not in c['refinement']
    assert not c['quality']['refinement_check_enabled']
    assert 'refinement_check' not in c['quality']['prompts']
    c['refinement']['prompt'] = dict(path='/missing-r3', sha256='a'*64)
    c['quality']['refinement_check_enabled'] = True
    c['quality']['prompts']['refinement_check'] = dict(path='/missing-check', sha256='b'*64)
    check_run_inputs(c)
    assert load_refinement_prompt(c) is None
    assert Draft202012Validator(schema_document('run-config')).is_valid(c)
    c['quality']['prompts'].pop('refinement_check')
    from taskpilot.contracts import validate_document
    validate_document('run-config', c)
    assert Draft202012Validator(schema_document('run-config')).is_valid(c)


@pytest.mark.parametrize('value', [0, 1, 'false', None])
def test_refinement_switch_is_strict_boolean(example, tmp_path, value):
    from taskpilot.contracts import validate_document
    c = effective(example, tmp_path)
    c['refinement']['enabled'] = value
    with pytest.raises(ContractError):validate_document('run-config', c)
    assert not Draft202012Validator(schema_document('run-config')).is_valid(c)


@pytest.mark.parametrize('successes,expected', [(8, 'refinement_disabled'), (0, 'refinement_disabled'), (4, 'target_met')])
def test_off_runs_initial_n8_without_followup_or_feedback(controller_round, monkeypatch, successes, expected):
    x = controller_round
    x['config']['refinement'].update(enabled=False, max_revisions=9,
                                    prompt=dict(path='/missing-r3', sha256='a'*64))
    def forbidden(*args, **kwargs):pytest.fail('Disabled refinement made feedback')
    monkeypatch.setattr(refinement, 'public_feedback', forbidden)
    result = x['run']({1: successes, 2: 4})
    assert result['results'][0]['state'] == expected
    assert result['rollouts_dispatched'] == 8 and result['refinement_calls'] == 0
    assert len(x['compositions']) == 1 and x['compositions'][0]['revision'] == 1
    assert not list(x['x']['output'].glob('candidates/*/revisions/*'))


def test_off_preserves_quality_repairs_and_their_resource_revisions(controller_round):
    x = controller_round
    x['config']['refinement']['enabled'] = False
    assert quality.max_resource_revisions(x['config']) == 3  # initial + Q1 + R1
    result = x['run']({2: 4}, decisions={('pre_review', 1): 'repairable'})
    assert result['target_met'] and result['refinement_calls'] == 0
    assert result['quality_repair_calls'] == 1 and x['repairs'] == [1]
    assert len(x['compositions']) == 1
    assert result['selected'][0]['revision'] == 2


def test_disabled_composer_rejects_parent_before_writing_or_calling(tmp_path):
    pipeline = object.__new__(data_pipeline.IssueFirstPipeline)
    pipeline.config = {'refinement': {'enabled': False, 'max_revisions': 3}}
    with pytest.raises(ContractError, match='refinement is disabled'):
        asyncio.run(pipeline.compose(tmp_path/'unused', None, None, 't', 2, parent_statement='old'))
    assert not (tmp_path/'unused').exists()


@pytest.mark.parametrize('editing', [False, True])
def test_actual_issue_request_uses_separate_prompt_without_changing_protocol(round_setup, editing):
    x = round_setup
    from round_inputs import issue_pipeline
    c = deepcopy(x['config'])
    c['data_pipeline'] = issue_pipeline(x['tmp_path'])
    c['refinement'].update(enabled=True, prompt=runner.artifact(PROMPT_ROOT / 'issue-first-refine.json'))
    author_config = generation_from_run(c)
    async def measure(stage, tid, revision, call):return await call()
    requests = []
    async def transport(author, body, episode):
        requests.append(body)
        raise RuntimeError('stop-after-request-inspection')
    teacher = TeacherAdmission(1, [], started=0)
    pipeline = data_pipeline.IssueFirstPipeline(c, author_config, teacher, transport, measure)
    inv = {'schema_version': 1, 'tests': x['params']['existing_test_ids']}
    docs = {'base.json': pipeline.base(x['environment'], inv)}
    if editing:docs.update({'parent-issue.md': b'Old public issue', 'feedback.json': {'direction': 'above_target'}})
    folder = x['tmp_path']/'request-inspection'
    with pytest.raises(data_pipeline.StageFailure, match='stop-after-request-inspection'):
        asyncio.run(pipeline.episode(folder, 'issue', x['environment'], inv, 'fixture', 2, docs))
    rendered = json.loads((folder/'data-pipeline/issue/prompt.json').read_text())
    expected = load_refinement_prompt(c) if editing else pipeline.prompts['issue']
    assert rendered['prompt_version'] == expected['prompt_version']
    assert rendered['system'] == expected['system'] and len(requests) == 1
    assert requests[0]['system_prompt'] == expected['system']
    # Still an issue submission: the test/gold stages are not folded into refine.
    context = json.loads(rendered['user'])
    assert context['role'] == 'issue'
    assert ('parent-issue.md' in context['input_files']) is editing
    assert 'existing_test_ids' not in docs['base.json']


def test_new_toml_defaults_off_and_opt_in_binds_r3_without_rewriting_input(example, tmp_path):
    c = effective(example, tmp_path, ['--refinement.enabled'])
    overrides = [key+'='+json.dumps(c[key]) for key in ['generation','quality','data_pipeline']]
    overrides.append('refinement='+json.dumps(dict(max_revisions=3)))
    before = (example/'run.toml').read_bytes()
    prepared = load_run_config(example/'run.toml', ready=True, overrides=overrides).data
    assert prepared['refinement']['enabled'] is False
    assert 'prompt' not in prepared['refinement']
    enabled = load_run_config(example/'run.toml', ready=True,
        overrides=overrides+['refinement.enabled=true']).data
    assert load_refinement_prompt(enabled)['prompt_version'] == load_refinement_prompt(c)['prompt_version']
    assert (example/'run.toml').read_bytes() == before
    off = load_run_config(example/'run.toml', ready=True,
        overrides=overrides+['refinement.enabled=false']).data
    assert off['refinement']['enabled'] is False and 'prompt' not in off['refinement']


def test_explicit_new_module_cannot_silently_fall_back_to_author_prompt(example, tmp_path):
    from taskpilot.contracts import validate_document
    from taskpilot.config import ConfigError
    c = effective(example, tmp_path, ['--refinement.enabled']);c['refinement'].pop('prompt')
    with pytest.raises(ContractError, match='prompt'):validate_document('run-config',c)
    assert not Draft202012Validator(schema_document('run-config')).is_valid(c)
    with pytest.raises(ConfigError, match='prompt'):load_refinement_prompt(c)


def test_enabled_round_archives_editor_binding_and_keeps_initial_binding(controller_round):
    x = controller_round;c = x['config']
    editor = runner.artifact(PROMPT_ROOT / 'issue-first-refine.json')
    c['refinement'].update(enabled=True, prompt=editor)
    result = x['run']({1:8,2:4})
    assert result['target_met'] and result['refinement_calls'] == 1
    assert result['rollouts_dispatched'] == 16
    assert [row['revision'] for row in x['compositions']] == [1,2]
    selected = result['selected'][0];b = Path(selected['bundle_root'])
    archived = json.loads((b/'refinement/config.json').read_text())
    assert archived['generation']['prompt_ref'] == editor
    first = x['x']['output']/'candidates'/selected['task_id']/'initial/bundle/generation/config.json'
    assert json.loads(first.read_text())['generation']['prompt_ref'] == c['data_pipeline']['prompts']['issue']


def test_disabled_refinement_continues_authoring_new_candidates(round_setup):
    x = round_setup
    c = json.loads(x['run_path'].read_text())
    c['refinement']['enabled'] = False
    x['run_path'].write_bytes(encoded(c));x['controls']['successes'] = {1:8}
    result = x['execute'](initial=2)
    # W=2 may admit a replacement while the second candidate drains; the test's
    # stop-after-two hook is not a hard production admission cap.
    assert len(result['results']) >= 2 and result['initial_calls'] >= 2
    assert sum(r['state'] == 'refinement_disabled' for r in result['results']) >= 2
    assert result['refinement_calls'] == 0 and result['rollouts_dispatched'] >= 16
    assert result['rollouts_dispatched'] % 8 == 0
    assert not result['selected'] and result['window']['final_inflight'] == 0


def test_round_import_does_not_require_optional_refinement_module():
    import os
    import subprocess
    import sys
    code = '''
import importlib.abc,sys
class Guard(importlib.abc.MetaPathFinder):
 def find_spec(self,fullname,path=None,target=None):
  if fullname == 'taskpilot.generation.refinement':
   raise AssertionError('inactive refinement dependency imported')
sys.meta_path.insert(0,Guard())
from taskpilot.generation import round
assert 'taskpilot.generation.refinement' not in sys.modules
'''
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(REPO),os.environ.get('PYTHONPATH', '')]),
               PYTHONDONTWRITEBYTECODE='1', CUDA_VISIBLE_DEVICES='', RAY_ENABLE_AUTO_CONNECT='0')
    result = subprocess.run([sys.executable,'-c',code],env=env,capture_output=True,text=True,timeout=30)
    assert result.returncode == 0,result.stdout+result.stderr


@pytest.mark.parametrize('stage', ['pre_review', 'post_review', 'refinement_check'])
def test_quality_uncertainty_is_incomplete_not_backend_failure(controller_round, stage):
    x = controller_round
    revision = 2 if stage == 'refinement_check' else 1
    x['config']['quality']['refinement_check_enabled'] = stage == 'refinement_check'
    result = x['run']({1: 8 if revision == 2 else 4, 2: 4}, decisions={
        (stage, revision): dict(decision='incomplete', verdict='uncertain')})
    row = result['results'][0]
    assert row['state'] == 'incomplete' and row['error']['kind'] == 'quality_uncertain'
    assert row['error']['phase'] == stage
    assert not rounds.teacher_overload(row) and not result['selected']
    assert result['quality_repair_calls'] == 0


def test_initial_and_full_refinement_use_one_composition_and_public_feedback(controller_round):
    x = controller_round
    result = x['run']({1: 8, 2: 4})
    assert result['target_met'] and result['refinement_calls'] == 1
    assert [row['revision'] for row in x['compositions']] == [1, 2]
    feedback = x['compositions'][1]['feedback']
    assert feedback['calibration']['successes'] == 8
    assert all(set(row) == {'attempt_id', 'seed', 'end_reason', 'valid', 'success'} for row in feedback['attempts'])
    assert not any(word in json.dumps(feedback) for word in ('gold.patch', 'solver.patch', 'test_ids', 'messages_path'))
    assert result['rollouts_dispatched'] == 16


def test_pre_repair_refresh_cannot_consume_second_q(controller_round):
    x = controller_round
    result = x['run']({1: 4, 2: 4}, decisions={('pre_review', 1): 'repairable', ('pre_review', 2): 'repairable'}, q=2)
    assert not result['target_met'] and result['quality_repair_calls'] == 1
    assert x['repairs'] == [1] and result['rollouts_dispatched'] == 0
    assert [row['quality_repairs'] for row in result['results'][0]['revisions']] == [0, 1]


def test_second_q_available_on_new_full_refinement_not_repair_refresh(controller_round):
    x = controller_round
    result = x['run']({2: 8, 4: 4, 5: 4, 6: 4}, decisions={('pre_review', 1): 'repairable',
        ('pre_review', 3): 'repairable', ('post_review', 4): 'repairable', ('post_review', 5): 'repairable'}, q=2, r=2)
    assert result['target_met'] and result['quality_repair_calls'] == 4, result['results']
    assert result['refinement_calls'] == 1 and x['repairs'] == [1, 3, 4, 5]
    rows = result['results'][0]['revisions']
    assert [row['quality_repairs'] for row in rows] == [0, 1, 1, 2, 2, 2]
    assert [row['post_review_repairs'] for row in rows] == [0, 0, 0, 0, 1, 2]
    assert result['rollouts_dispatched'] == 32


def test_post_repair_refresh_cannot_start_q_or_refine_or_curriculum(controller_round):
    x = controller_round
    result = x['run']({1: 4, 2: 4}, decisions={('post_review', 1): 'repairable', ('pre_review', 2): 'repairable'}, q=2, r=2)
    assert not result['target_met'] and result['curriculum_count'] == 0
    assert result['quality_repair_calls'] == 1 and result['refinement_calls'] == 0
    assert x['repairs'] == [1]
    assert x['views'] == [('pre_review', 1), ('post_review', 1), ('pre_review', 2)]
    rows = result['results'][0]['revisions']
    assert [row['quality_repairs'] for row in rows] == [0, 0]
    assert [row['post_review_repairs'] for row in rows] == [0, 1]
    assert 'calibration' not in rows[-1]


@pytest.mark.parametrize('kind,state,phase', [
    ('infra_error', 'incomplete', 'tests'), ('invalid_review', 'incomplete', 'rewrite'),
    ('issue_assessment', 'discarded', 'tests'),
])
def test_stagefailure_preserves_true_phase_state_kind_and_record(controller_round, kind, state, phase):
    x = controller_round
    x['failure'].update(phase=phase, kind=kind, state=state)
    result = x['run']({1: 4});row = result['results'][0]
    assert row['state'] == state and row['error'] == dict(kind=kind, phase=phase, message='Stage failed', record={'preserved': True})
    assert rounds.teacher_overload(row) is (kind == 'infra_error')
