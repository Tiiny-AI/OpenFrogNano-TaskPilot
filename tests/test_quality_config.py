"""Offline quality configuration, CLI, prompt, and report-contract coverage."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import subprocess
import sys

from jsonschema import Draft202012Validator
import pytest

from taskpilot import runner
from taskpilot.config import (ConfigError, check_run_inputs, load_run_config,
                             normalize_quality, quality_reviewer)
from taskpilot.contracts import ContractError, schema_document, validate_document
from taskpilot.generation.config import generation_from_run
from test_runtime_protocols import example
from test_runner import cli_args

REPO = Path(__file__).resolve().parents[1]
PROMPTS = ('pre_review', 'post_review', 'repair', 'refinement_check')


def quality_report():
    """A standalone sample, deliberately unrelated to legacy run fixtures."""
    return dict(schema_version=1, binding=dict(task_id='task-001', task_revision=1,
        task_sha256='a' * 64, grading_sha256='b' * 64, gold_patch_sha256='c' * 64,
        solver_patch_sha256=None, input_manifest_sha256='d' * 64), verdict='clean',
        requirements=[dict(quote='Return the requested value.', explanation='The public result is required.')],
        findings=[], counterexample=None)


def finding(kind='gold_error'):
    return dict(kind=kind, requirement_quote='Return the requested value.',
        explanation='The implementation violates the quoted requirement.',
        expected='The requested value.', actual='A different value.')


def counterexample():
    return dict(test_file='package/tests/test_taskpilot_quality_value.py',
        test_ids=['package/tests/test_taskpilot_quality_value.py::test_value'])


def quality_settings():
    """Historical config fixture, independent of production prompt versions."""
    return dict(enabled=True, max_repairs=1, reviewer=None,
        prompts={key: runner.artifact(Path(__file__).parent / 'fixtures/reviewer-protocol.json')
                 for key in PROMPTS})


def effective(example, tmp_path, extra=()):
    return runner.build_config(runner.parser().parse_args(cli_args(example, tmp_path / 'quality-run') + list(extra)))[1]


def test_legacy_quality_absence_is_preserved_and_does_not_change_frozen_bytes(example):
    config = load_run_config(example / 'run.toml', ready=True)
    assert 'quality' not in config.data
    before, digest = config.encoded(), config.sha256
    normalized = normalize_quality(config.data)
    assert normalized == config.data and 'quality' not in normalized
    assert config.encoded() == before and config.sha256 == digest
    validate_document('run-config', normalized)
    assert 'quality' not in generation_from_run(normalized)




def test_quality_context_and_inflight_repair_options_are_optional(example):
    config = deepcopy(load_run_config(example / 'run.toml', ready=True).data)
    config['quality'] = quality_settings()
    config['quality']['repair_after_admission_close'] = True
    config['generation']['max_context_tokens'] = 200000
    validate_document('run-config', config)
    config['generation']['max_context_tokens'] = 0
    with pytest.raises(ContractError):
        validate_document('run-config', config)


def test_quality_defaults_normalize_only_explicit_config_and_inherit_teacher(example):
    config = load_run_config(example / 'run.toml', ready=True).data
    settings = quality_settings()
    settings.pop('max_repairs')
    settings.pop('reviewer')
    explicit = deepcopy(config)
    explicit['quality'] = deepcopy(settings)
    normalized = normalize_quality(explicit)
    assert explicit['quality'] == settings  # no mutation, including no implicit enable
    assert normalized['quality']['max_repairs'] == 1
    assert normalized['quality']['max_post_review_repairs'] == 1
    assert normalized['quality']['refinement_check_enabled'] is False
    assert normalized['quality']['reviewer'] is None
    validate_document('run-config', normalized)
    reviewer = quality_reviewer(normalized)
    assert reviewer == {key: value for key, value in config['generation'].items() if key != 'prompts'}
    reviewer['endpoint'] = 'http://changed.test/v1'
    assert normalized['generation']['endpoint'] != reviewer['endpoint']


def test_toml_loader_accepts_explicit_quality_and_normalizes_model_defaults(example):
    teacher = load_run_config(example / 'run.toml', ready=True).data['generation']
    settings = quality_settings()
    settings.pop('max_repairs')
    settings['reviewer'] = {key: value for key, value in teacher.items() if key not in
                            {'prompts', 'api_mode', 'credential_env', 'reasoning', 'sampling', 'deployment_version'}}
    config = load_run_config(example / 'run.toml', ready=True,
        overrides=['quality=' + json.dumps(settings)]).data
    assert config['quality']['max_repairs'] == 1
    assert config['quality']['reviewer']['api_mode'] == 'chat_completions'
    assert config['quality']['reviewer']['credential_env'] is None
    assert 'quality' not in generation_from_run(config)


def test_reviewer_effort_only_normalizes_nullable_summary(example):
    teacher = load_run_config(example / 'run.toml', ready=True).data['generation']
    settings = quality_settings()
    settings['reviewer'] = {key: value for key, value in teacher.items() if key != 'prompts'}
    settings['reviewer']['reasoning'] = {'effort': 'high'}
    config = load_run_config(example / 'run.toml', ready=True,
        overrides=['quality=' + json.dumps(settings)]).data
    assert config['quality']['reviewer']['reasoning'] == {'effort': 'high', 'summary': None}
    validate_document('run-config', config)
    validator = Draft202012Validator(schema_document('run-config'))
    validator.validate(config)
    assert quality_reviewer(config)['reasoning']['summary'] is None

    config['quality']['reviewer']['reasoning']['summary'] = 'unsupported'
    with pytest.raises(ContractError):
        validate_document('run-config', config)
    assert not validator.is_valid(config)


@pytest.mark.parametrize('extra,enabled', [([], True), (['--quality.enabled'], True),
    (['--no-quality.enabled'], False), (['--no-quality.enabled', '--quality.enabled'], True)])
def test_cli_quality_boolean_default_and_explicit_switches(example, tmp_path, extra, enabled):
    if not enabled:
        with pytest.raises(ContractError, match='quality.enabled'):
            effective(example, tmp_path, extra)
        assert not (tmp_path / 'quality-run').exists()
        return
    config = effective(example, tmp_path, extra)
    settings = config['quality']
    assert settings['enabled'] is enabled and settings['max_repairs'] == 1
    assert settings['max_post_review_repairs'] == 1
    assert settings['refinement_check_enabled'] is False
    assert settings['reviewer'] is None
    assert set(settings['prompts']) == {'pre_review'}
    for key, ref in settings['prompts'].items():
        assert Path(ref['path']).is_absolute()
        assert ref['sha256'] == hashlib.sha256(Path(ref['path']).read_bytes()).hexdigest()
    assert not (tmp_path / 'quality-run').exists()


@pytest.mark.parametrize('field', ['max_repairs', 'max_post_review_repairs'])
@pytest.mark.parametrize('value', ['0', '1', '2', '5'])
def test_cli_repair_budget_is_nonnegative(example, tmp_path, field, value):
    assert effective(example, tmp_path, ['--quality.' + field, value])['quality'][field] == int(value)


@pytest.mark.parametrize('field', ['max_repairs', 'max_post_review_repairs'])
@pytest.mark.parametrize('value', ['-1', 'true', '1.0'])
def test_cli_rejects_other_repair_budgets(example, tmp_path, field, value):
    with pytest.raises(SystemExit):
        runner.parser().parse_args(cli_args(example, tmp_path / 'invalid') + ['--quality.' + field, value])


def test_cli_reviewer_override_is_complete_normalized_teacher_clone(example, tmp_path):
    config = effective(example, tmp_path, ['--quality.reviewer_model', 'reviewer-id',
        '--quality.reviewer_endpoint', 'https://reviewer.test/v1'])
    reviewer = config['quality']['reviewer']
    expected = {key: value for key, value in config['generation'].items() if key != 'prompts'}
    expected.update(model_name='reviewer-id', request_model='reviewer-id',
                    endpoint='https://reviewer.test/v1', deployment_version=None)
    assert reviewer == expected == quality_reviewer(config)
    assert 'prompts' not in reviewer and config['generation']['request_model'] == 'fixture'


@pytest.mark.parametrize('extra', [
    ['--quality.reviewer_endpoint', 'https://u:secret@reviewer.test/v1'],
    ['--quality.reviewer_endpoint', 'https://reviewer.test/v1/responses'],
    ['--quality.reviewer_model', 'gpt-6.1-sol'],
])
def test_cli_reviewer_uses_same_model_validation(example, tmp_path, extra):
    with pytest.raises(ContractError):
        effective(example, tmp_path, extra)
    assert not (tmp_path / 'quality-run').exists()


@pytest.mark.parametrize('stage', ['pre_review', 'post_review', 'refinement_check'])
def test_cli_quality_prompt_overrides_are_bound_and_checked(example, tmp_path, stage):
    prompt = tmp_path / 'review.json'
    content = dict(prompt_version='custom-v1', system='Review read-only inputs.', user_template='{{QUALITY_CONTEXT_JSON}}')
    prompt.write_text(json.dumps(content))
    flags = ([] if stage == 'pre_review' else ['--quality.' + stage + '_enabled']) + [
        '--prompts.quality_' + stage, str(prompt)]
    if stage == 'refinement_check':
        flags.append('--refinement.enabled')
    config = effective(example, tmp_path, flags)
    assert config['quality']['prompts'][stage] == runner.artifact(prompt)
    prompt.write_text(json.dumps(dict(content, user_template='{{OTHER_CONTEXT}}')))
    with pytest.raises(ConfigError, match='QUALITY_CONTEXT_JSON'):
        effective(example, tmp_path, flags)
    with pytest.raises(ContractError):
        check_run_inputs(config)  # original artifact digest no longer matches


@pytest.mark.parametrize('field,value', [
    ('enabled', 'true'), ('enabled', 1), ('max_repairs', True), ('max_repairs', -1),
    ('max_repairs', 1.0), ('unknown', 1), ('reviewer', {}),
    ('max_post_review_repairs', True), ('max_post_review_repairs', -1), ('max_post_review_repairs', 1.0),
    ('reviewer', {'endpoint': 'https://reviewer.test/v1'}),
])
def test_quality_rejects_invalid_types_unknowns_and_partial_reviewer(example, field, value):
    config = load_run_config(example / 'run.toml', ready=True).data
    config['quality'] = quality_settings()
    config['quality'][field] = value
    with pytest.raises(ContractError):
        validate_document('run-config', config)


@pytest.mark.parametrize('field', ['prompts', 'endpoint', 'budget'])
def test_quality_reviewer_rejects_unknown_fields_and_wrong_endpoint(example, field):
    config = load_run_config(example / 'run.toml', ready=True).data
    config['quality'] = quality_settings()
    reviewer = quality_reviewer(config)
    reviewer[field] = {'unexpected': True} if field != 'endpoint' else 'https://user:secret@reviewer.test'
    config['quality']['reviewer'] = reviewer
    with pytest.raises(ContractError):
        validate_document('run-config', config)


def test_quality_rejects_extra_prompt_names_and_relative_artifacts(example):
    config = load_run_config(example / 'run.toml', ready=True).data
    config['quality'] = quality_settings()
    config['quality']['prompts']['unknown'] = config['quality']['prompts']['pre_review']
    with pytest.raises(ContractError):
        validate_document('run-config', config)
    config['quality']['prompts'].pop('unknown')
    config['quality']['prompts']['pre_review']['path'] = 'relative/fixture-reviewer.json'
    with pytest.raises(ContractError):
        validate_document('run-config', config)


@pytest.mark.parametrize('verdict,kind', [('clean', None), ('uncertain', None),
    ('defect', 'gold_error'), ('defect', 'test_gap'), ('defect', 'contradiction'),
    ('defect', 'requirement_drift')])
def test_report_contract_accepts_verdicts_with_required_evidence(verdict, kind):
    report = quality_report()
    report['verdict'] = verdict
    if kind:
        report['findings'] = [finding(kind)]
        if kind in {'gold_error', 'test_gap'}:
            report['counterexample'] = counterexample()
            report['binding']['solver_patch_sha256'] = 'e' * 64
    validate_document('quality-report', report)
    schema = schema_document('quality-report')
    Draft202012Validator.check_schema(schema)
    Draft202012Validator(schema).validate(report)


@pytest.mark.parametrize('case', ['clean_finding', 'clean_counterexample', 'defect_empty',
    'gold_without_proof', 'gap_without_proof', 'uncertain_gold_without_proof', 'unknown',
    'empty_requirements', 'empty_quote', 'bad_kind', 'bad_verdict', 'bad_version',
    'bad_digest', 'binding_extra', 'finding_extra', 'empty_expected',
    'duplicate_test_ids', 'empty_test_ids', 'counterexample_extra', 'absolute_test',
    'parent_test', 'dot_test', 'double_slash', 'backslash', 'wrong_test_filename'])
def test_report_contract_rejects_invalid_data_in_both_validators(case):
    report = quality_report()
    if case == 'clean_finding':
        report['findings'] = [finding('contradiction')]
    elif case == 'clean_counterexample':
        report['counterexample'] = counterexample()
    elif case == 'defect_empty':
        report['verdict'] = 'defect'
    elif case in {'gold_without_proof', 'gap_without_proof', 'uncertain_gold_without_proof'}:
        report['verdict'] = 'uncertain' if case.startswith('uncertain') else 'defect'
        report['findings'] = [finding('test_gap' if case.startswith('gap') else 'gold_error')]
    elif case == 'unknown':
        report['unexpected'] = True
    elif case == 'empty_requirements':
        report['requirements'] = []
    elif case == 'empty_quote':
        report['requirements'][0]['quote'] = ' \n'
    elif case == 'bad_verdict':
        report['verdict'] = 'approved'
    elif case == 'bad_version':
        report['schema_version'] = True
    elif case == 'bad_digest':
        report['binding']['input_manifest_sha256'] = 'F' * 64
    elif case == 'binding_extra':
        report['binding']['extra'] = None
    else:
        report.update(verdict='defect', findings=[finding()], counterexample=counterexample())
        if case == 'bad_kind':
            report['findings'][0]['kind'] = 'style'
        elif case == 'finding_extra':
            report['findings'][0]['extra'] = 'no'
        elif case == 'empty_expected':
            report['findings'][0]['expected'] = ''
        elif case == 'duplicate_test_ids':
            report['counterexample']['test_ids'] *= 2
        elif case == 'empty_test_ids':
            report['counterexample']['test_ids'] = []
        elif case == 'counterexample_extra':
            report['counterexample']['source'] = 'print(1)'
        else:
            report['counterexample']['test_file'] = {
                'absolute_test': '/tests/test_taskpilot_quality_x.py',
                'parent_test': 'tests/../test_taskpilot_quality_x.py',
                'dot_test': './test_taskpilot_quality_x.py',
                'double_slash': 'tests//test_taskpilot_quality_x.py',
                'backslash': 'tests\\test_taskpilot_quality_x.py',
                'wrong_test_filename': 'tests/test_taskpilot_x.py',
            }[case]
    with pytest.raises(ContractError):
        validate_document('quality-report', report)
    assert not Draft202012Validator(schema_document('quality-report')).is_valid(report)




def test_quality_schema_copy_is_exported_and_synchronized():
    result = subprocess.run([sys.executable, str(REPO / 'scripts/export_schemas.py'), '--check'],
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    exported = json.loads((REPO / 'schemas/quality-report-v1.schema.json').read_text())
    assert exported == schema_document('quality-report')
