"""Archived next shapes remain readable, but only issue_first can execute."""
import json
from pathlib import Path
import socket

from jsonschema import Draft202012Validator
import pytest

from taskpilot import runner
from taskpilot.config import (ConfigError, check_run_inputs, load_data_pipeline_prompts,
                             load_run_config, validate_execution_mode)
from taskpilot.contracts import ContractError, schema_document, validate_document
from taskpilot.contracts.shapes import schema_filename
from test_runtime_protocols import example
from test_runner import cli_args

ROLES = ('reporter', 'blind_contract', 'public_contract', 'evidence_review')
ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '')
    monkeypatch.setenv('RAY_ENABLE_AUTO_CONNECT', '0')
    def denied(*args, **kwargs):
        pytest.fail('Offline configuration test attempted network access')
    monkeypatch.setattr(socket, 'create_connection', denied)
    monkeypatch.setattr(socket.socket, 'connect', denied)


def pipeline(tmp_path, version=2):
    """Historical fixture, not an executable mode."""
    roles = ROLES if version == 2 else tuple(r for r in ROLES if r != 'public_contract')
    refs = {}
    for role in roles:
        path = tmp_path / (role + f'-{version}.json')
        path.write_text(json.dumps(dict(prompt_version=f'{role}-v{version}', system='Archived context.',
                                       user_template='{{PIPELINE_CONTEXT_JSON}}')))
        refs[role] = runner.artifact(path)
    return dict(schema_version=version, mode=f'next_v{version}', prompts=refs)


def issue_pipeline(tmp_path):
    refs = {}
    for role in ('issue', 'rewrite', 'tests', 'gold'):
        path = tmp_path / (role + '.json')
        path.write_text(json.dumps(dict(prompt_version=f'issue-first-{role}-v1', system='Use trusted role context.',
                                       user_template='{{PROBLEM_STATEMENT}}' if role == 'rewrite' else '{{PIPELINE_CONTEXT_JSON}}')))
        refs[role] = runner.artifact(path)
    return dict(schema_version=1, mode='issue_first', prompts=refs)


@pytest.mark.parametrize('version', [1, 2])
def test_archive_shapes_still_validate_but_execution_rejects_before_io(example, tmp_path, monkeypatch, version):
    archived = pipeline(tmp_path, version)
    validate_document('data-pipeline-config', archived)
    Draft202012Validator(schema_document('data-pipeline-config')).validate(archived)
    from test_quality_config import quality_settings
    baseline = load_run_config(example/'run.toml', ready=True).data
    baseline['quality'] = quality_settings()
    baseline['data_pipeline'] = archived
    validate_document('run-config', baseline)
    Draft202012Validator(schema_document('run-config')).validate(baseline)
    # Structural archive loading does not inspect prompt paths.
    loaded = load_run_config(example/'run.toml', ready=True, check_inputs=False, overrides=[
        'quality=' + json.dumps(baseline['quality']), 'data_pipeline=' + json.dumps(archived)])
    assert loaded.data['data_pipeline'] == archived
    def denied(*args, **kwargs):
        pytest.fail('Retired execution reached file input loading')
    monkeypatch.setattr(Path, 'open', denied)
    for call in (lambda: validate_execution_mode(baseline),
                 lambda: check_run_inputs(baseline), lambda: load_data_pipeline_prompts(archived)):
        with pytest.raises(ConfigError, match='migrate to issue_first'):
            call()


@pytest.mark.parametrize('value', [None, [], 'issue_first'])
def test_execution_policy_rejects_non_object_pipeline(value):
    with pytest.raises(ConfigError, match='配置对象'):
        validate_execution_mode({'data_pipeline': value})
    validate_execution_mode({})


@pytest.mark.parametrize('mode', ['next_v1', 'next_v2', 'off'])
def test_cli_does_not_offer_retired_or_implicit_modes(example, tmp_path, mode):
    with pytest.raises(SystemExit):
        runner.parser().parse_args(cli_args(example, tmp_path/'run') + ['--data_pipeline.mode', mode])


@pytest.mark.parametrize('mutation', [
    lambda v: v.update(schema_version=2), lambda v: v.update(schema_version=True),
    lambda v: v.update(mode='next_v2'), lambda v: v.update(extra=True),
    lambda v: v['prompts'].pop('tests'),
    lambda v: v['prompts'].update(evidence_review=dict(path='/unused', sha256='a'*64)),
])
def test_issue_first_exact_closed_shape(tmp_path, mutation):
    value = issue_pipeline(tmp_path)
    mutation(value)
    with pytest.raises(ContractError):
        validate_document('data-pipeline-config', value)
    assert not Draft202012Validator(schema_document('data-pipeline-config')).is_valid(value)


def test_issue_first_defaults_load_only_new_role_and_native_quality_templates(example, tmp_path, monkeypatch):
    original = runner.artifact
    calls = []
    def checked(path):
        calls.append(Path(path).name)
        assert not Path(path).name.startswith(('initial-', 'policy-refinement-', 'data-pipeline-', 'quality-'))
        return original(path)
    monkeypatch.setattr(runner, 'artifact', checked)
    config = runner.build_config(runner.parser().parse_args(cli_args(example, tmp_path/'run') + [
        '--data_pipeline.mode', 'issue_first']))[1]
    assert set(config['data_pipeline']['prompts']) == {'issue', 'rewrite', 'tests', 'gold'}
    assert 'prompts' not in config['generation']
    assert set(config['quality']['prompts']) == {'pre_review'}
    assert config['quality']['post_review_enabled'] is False
    assert config['quality']['refinement_check_enabled'] is False
    assert 'issue-first-quality-pre-review.json' in calls
    Draft202012Validator(schema_document('run-config')).validate(config)
    assert set(load_data_pipeline_prompts(config['data_pipeline'])) == {'issue', 'rewrite', 'tests', 'gold'}
    assert not (tmp_path/'run').exists()


@pytest.mark.parametrize('kind', ['run-config', 'candidate-work', 'data-pipeline-config',
                                 'data-pipeline-config-v2', 'design-evidence-v2'])
def test_relevant_schema_copies_match_canonical(kind):
    assert (ROOT/'schemas'/schema_filename(kind)).read_text() == json.dumps(schema_document(kind), ensure_ascii=False, indent=2) + '\n'
