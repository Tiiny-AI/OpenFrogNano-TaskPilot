"""Issue-first configuration and prompt bindings; no production access."""
import json
from pathlib import Path
import subprocess
import sys

from jsonschema import Draft202012Validator
import pytest

from taskpilot import runner
from taskpilot.config import (ConfigError, check_run_inputs, load_data_pipeline_prompts,
                             load_run_config, normalize_quality)
from taskpilot.contracts import ContractError, schema_document, validate_document
from round_inputs import cli_args, issue_pipeline

REPO = Path(__file__).resolve().parents[1]
ROLES = ('issue', 'rewrite', 'tests', 'gold')


pytestmark = pytest.mark.usefixtures('offline_only')


def effective(example, tmp_path, extra=()):
    return runner.build_config(runner.parser().parse_args(cli_args(example, tmp_path/'pipeline-run') + list(extra)))[1]


def issue_options(config):
    return ['--data_pipeline.mode', 'issue_first', *[part for role in ROLES for part in
        ('--data_pipeline.prompts.'+role, config['prompts'][role]['path'])]]


def test_cli_defaults_to_issue_first_with_native_pre_review(example, tmp_path, monkeypatch):
    original = runner.artifact
    def checked(path):
        assert not Path(path).name.startswith(('initial-', 'policy-refinement-'))
        return original(path)
    monkeypatch.setattr(runner, 'artifact', checked)
    config = effective(example, tmp_path)
    assert config['data_pipeline']['mode'] == 'issue_first'
    assert config == effective(example, tmp_path, ['--data_pipeline.mode', 'issue_first'])
    assert config['quality']['post_review_enabled'] is False
    assert 'prompts' not in config['generation']
    assert set(config['quality']['prompts']) == {'pre_review'}


def test_explicit_role_refs_are_frozen_without_legacy_prompt_dependencies(example, tmp_path):
    pipeline = issue_pipeline(tmp_path)
    config = effective(example, tmp_path, issue_options(pipeline))
    assert config['data_pipeline'] == pipeline
    assert 'prompts' not in config['generation']
    assert set(config['quality']['prompts']) == {'pre_review'}
    Draft202012Validator(schema_document('run-config')).validate(config)
    assert set(load_data_pipeline_prompts(pipeline)) == set(ROLES)


@pytest.mark.parametrize('key', ['initial', 'policy_refinement', 'quality_repair'])
@pytest.mark.parametrize('mode', [[], ['--data_pipeline.mode', 'issue_first']])
def test_unused_combined_prompt_override_is_rejected_not_ignored(example, tmp_path, key, mode):
    with pytest.raises(SystemExit):
        effective(example, tmp_path, mode + ['--prompts.'+key, '/does-not-exist'])


@pytest.mark.parametrize('field', ['generation', 'quality'])
def test_issue_first_schema_rejects_unused_combined_prompt_fields(example, tmp_path, field):
    config = effective(example, tmp_path, ['--data_pipeline.mode', 'issue_first'])
    legacy_ref = dict(path='/unused-fixture.json', sha256='a'*64)
    if field == 'generation':
        config['generation']['prompts'] = dict(initial=legacy_ref, policy_refinement=legacy_ref)
    else:
        config['quality']['prompts']['repair'] = legacy_ref
    with pytest.raises(ContractError):
        validate_document('run-config', config)
    assert not Draft202012Validator(schema_document('run-config')).is_valid(config)


@pytest.mark.parametrize('role', ROLES)
def test_role_override_uses_default_issue_first_mode(example, tmp_path, role):
    pipeline = issue_pipeline(tmp_path)
    ref = pipeline['prompts'][role]
    config = effective(example, tmp_path, ['--data_pipeline.prompts.'+role, ref['path']])
    assert config['data_pipeline']['prompts'][role] == ref
    assert load_data_pipeline_prompts(config['data_pipeline'])[role]['prompt_version']


@pytest.mark.parametrize('stage', ['post_review', 'refinement_check'])
def test_optional_native_stages_only_load_when_explicitly_enabled(example, tmp_path, stage):
    with pytest.raises(ValueError, match='requires enabling'):
        effective(example, tmp_path, ['--data_pipeline.mode', 'issue_first', '--prompts.quality_'+stage, '/missing'] +
            (['--refinement.enabled'] if stage == 'refinement_check' else []))
    config = effective(example, tmp_path, ['--data_pipeline.mode', 'issue_first', '--quality.'+stage+'_enabled'] +
        (['--refinement.enabled'] if stage == 'refinement_check' else []))
    assert config['quality'][stage+'_enabled'] is True
    assert config['quality']['prompts'][stage]['path'].endswith('issue-first-quality-'+stage.replace('_', '-')+'.json')


@pytest.mark.parametrize('enabled', [False, None])
def test_issue_first_requires_quality_in_both_checkers(example, tmp_path, enabled):
    config = effective(example, tmp_path, ['--data_pipeline.mode', 'issue_first'])
    if enabled is None:
        config.pop('quality')
    else:
        config['quality']['enabled'] = enabled
    with pytest.raises(ContractError, match='quality'):
        validate_document('run-config', config)
    assert not Draft202012Validator(schema_document('run-config')).is_valid(config)


@pytest.mark.parametrize('role', ROLES)
def test_every_role_sha_is_checked_before_loading(example, tmp_path, role):
    config = effective(example, tmp_path, issue_options(issue_pipeline(tmp_path)))
    Path(config['data_pipeline']['prompts'][role]['path']).write_text('changed')
    with pytest.raises(ContractError, match='SHA-256'):
        load_data_pipeline_prompts(config['data_pipeline'])
    with pytest.raises(ContractError, match='SHA-256'):
        check_run_inputs(config)


@pytest.mark.parametrize('prompt', [
    [], {'system':'text', 'user_template':'{{PIPELINE_CONTEXT_JSON}}'},
    {'prompt_version':'v1', 'system':'', 'user_template':'{{PIPELINE_CONTEXT_JSON}}'},
    {'prompt_version':'v1', 'system':'text', 'user_template':'{{QUALITY_CONTEXT_JSON}}'},
    {'prompt_version':'v1', 'system':'{{UNBOUND}}', 'user_template':'{{PIPELINE_CONTEXT_JSON}}'},
    {'prompt_version':'v1', 'system':'text', 'user_template':'{{PIPELINE_CONTEXT_JSON}}', 'extra':'x'},
])
def test_role_prompt_closed_shape(tmp_path, prompt):
    config = issue_pipeline(tmp_path)
    path = Path(config['prompts']['tests']['path'])
    path.write_text(json.dumps(prompt))
    config['prompts']['tests'] = runner.artifact(path)
    with pytest.raises(ConfigError, match='data_pipeline.*prompt'):
        load_data_pipeline_prompts(config)


@pytest.mark.parametrize('role', ROLES)
def test_role_system_accepts_literal_nested_json_but_rejects_placeholders(tmp_path, role):
    config = issue_pipeline(tmp_path)
    path = Path(config['prompts'][role]['path'])
    prompt = json.loads(path.read_text())
    literal = 'Submit {"issue_assessment":{"decision":"accept"}} unchanged.'
    prompt['system'] = literal
    path.write_text(json.dumps(prompt))
    config['prompts'][role] = runner.artifact(path)
    assert load_data_pipeline_prompts(config)[role]['system'] == literal

    prompt['system'] = literal + ' {{UNBOUND}}'
    path.write_text(json.dumps(prompt))
    config['prompts'][role] = runner.artifact(path)
    with pytest.raises(ConfigError, match='data_pipeline.*prompt'):
        load_data_pipeline_prompts(config)


def test_actual_issue_first_cli_dry_run_has_hard_backend_import_and_network_guards(example, tmp_path):
    code = '''
import sys,importlib.abc,socket
sys.path.insert(0,sys.argv[1])
class Guard(importlib.abc.MetaPathFinder):
 def find_spec(self,fullname,path=None,target=None):
  if fullname.split('.')[0] in {'ray','docker','torch','vllm','molt','openai','httpx'}:raise AssertionError(fullname)
sys.meta_path.insert(0,Guard())
def denied(*a,**k):raise AssertionError('network')
socket.create_connection=denied
socket.socket.connect=denied
from taskpilot.runner import main
raise SystemExit(main(sys.argv[2:]))
'''
    root = tmp_path/'actual-dry-run'
    result = subprocess.run([sys.executable, '-I', '-c', code, str(REPO),
        *cli_args(example, root), '--dry-run'], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    config = json.loads(result.stdout)
    assert config['data_pipeline']['mode'] == 'issue_first'
    assert 'prompts' not in config['generation'] and not root.exists()


@pytest.mark.parametrize('mutation', [
    lambda v: v.update(schema_version=2), lambda v: v.update(schema_version=True),
    lambda v: v.update(extra=True),
    lambda v: v['prompts'].pop('tests'),
    lambda v: v['prompts'].update(evidence_review=dict(path='/unused', sha256='a'*64)),
])
def test_issue_first_exact_closed_shape(tmp_path, mutation):
    value = issue_pipeline(tmp_path)
    mutation(value)
    with pytest.raises(ContractError):
        validate_document('data-pipeline-config', value)
    assert not Draft202012Validator(schema_document('data-pipeline-config')).is_valid(value)

def test_retired_workflow_rejected_before_io(example, tmp_path):
    from taskpilot.config import validate_execution_mode

    with pytest.raises(ConfigError, match='issue_first'):
        validate_execution_mode({'data_pipeline': {'mode': 'next_v2'}})
    with pytest.raises(SystemExit):
        runner.parser().parse_args(cli_args(example, tmp_path/'run') + ['--data_pipeline.mode', 'next_v2'])
