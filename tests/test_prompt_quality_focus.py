"""Prompt artifacts and real render/payload boundaries, without model execution."""
import json
from pathlib import Path
import pytest

from taskpilot.contracts import load_task_package
from taskpilot.generation import quality
from taskpilot.generation.environments import encoded
from test_generation import author
from test_quality import quality_bundle, metadata, review_report

PROMPTS = Path(__file__).resolve().parents[1] / 'prompts'
VERSIONS = {
    'issue-first-quality-pre-review': 'taskpilot-issue-first-quality-pre-review-v2',
    'issue-first-quality-post-review': 'taskpilot-issue-first-quality-post-review-v1',
    'issue-first-quality-refinement-check': 'taskpilot-issue-first-quality-refinement-check-v1',
}


def prompt(name):
    return json.loads((PROMPTS / (name + '.json')).read_text())


@pytest.mark.parametrize('name,version', VERSIONS.items())
def test_current_prompt_artifact_versions_and_context_contract(name, version):
    value = prompt(name)
    assert set(value) == {'prompt_version', 'system', 'user_template'}
    assert value['prompt_version'] == version
    assert value['user_template'] == '{{QUALITY_CONTEXT_JSON}}'
    assert '\x00' not in value['system']


@pytest.mark.parametrize('name', VERSIONS)
def test_native_review_output_and_submission_contract(name):
    system = prompt(name)['system']
    for marker in ('statement-index.json', 'statement_id', 'review.json', 'counterexample.py',
                   'counterexample_test_file', 'gold_error', 'test_gap', 'submit_artifacts'):
        assert marker in system
    assert '{{' not in system


@pytest.mark.parametrize('stage,name', [('pre_review', 'issue-first-quality-pre-review'),
                                       ('post_review', 'issue-first-quality-post-review'),
                                       ('refinement_check', 'issue-first-quality-refinement-check')])
def test_review_focus_reaches_real_hermes_payload_without_extra_messages(stage, name, quality_bundle, tmp_path):
    x = quality_bundle
    package = load_task_package(x['root'], x['path'])
    identity = quality.binding(x['root'], x['path'])
    value = prompt(name)
    rendered = quality.render(value, package, identity, stage)
    inputs = tmp_path/'review-input'
    inputs.mkdir()
    body, _ = quality.payload(x['config'], package, rendered, inputs, {'sha256': 'd'*64}, stage)
    assert rendered['system'] == body['system_prompt'] == value['system']
    assert rendered == quality.render(value, package, identity, stage)
    context = json.loads(body['tasks'][0]['prompt'])
    assert context['stage'] == stage
    assert 'solver_patch_path' not in context
    assert 'binding' not in context
    assert set(context['environment']) == {'repo', 'base_commit', 'cwd'}
    assert 'proposer_context' not in context
    assert 'messages' not in body
    assert body['tasks'][0]['docker_volumes'] == [str(inputs) + ':/taskpilot-input:ro']


@pytest.mark.parametrize('kind', ['requirement_drift', 'contradiction'])
def test_concrete_semantic_findings_fit_existing_report_without_replay_artifacts(kind):
    statement = 'Report invalid input through usage and exit nonzero.'
    identity = dict(task_id='fixture', task_revision=1, task_sha256='a'*64,
                    grading_sha256='b'*64, gold_patch_sha256='c'*64,
                    solver_patch_sha256=None, input_manifest_sha256='d'*64)
    report = review_report(identity, statement, verdict='defect', kind=kind)
    report['requirements'][0]['explanation'] = (
        'Fixture evidence: CLI exit 1 conforms, but a mock records default rc as None; '
        'no alternative-patch artifact protocol is requested.')
    accepted, files = quality.parse_report(metadata({'review.json': encoded(report)}), identity,
                                           statement, statement)
    assert accepted['verdict'] == 'defect' and accepted['counterexample'] is None
    assert set(files) == {'review.json'}


def test_correct_default_argument_alternative_can_be_rejected_by_an_inaccurate_mock():
    def usage(message, rc=1):
        raise SystemExit(rc)

    def alternative(hook):
        hook('invalid address')

    with pytest.raises(SystemExit) as exit_info:
        alternative(usage)
    assert exit_info.value.code == 1
    recorded = []
    alternative(lambda message, rc=None: recorded.append((message, rc)))
    assert recorded == [('invalid address', None)]
    assert recorded[0][1] != 1


def test_green_oracle_checks_do_not_verify_a_final_example_with_changed_parameters():
    def shift(values, periods):
        return [values[i-periods] if 0 <= i-periods < len(values) else None
                for i in range(len(values))]

    values = ['a', 'a', 'b', 'a']
    observed_probe = shift(values, -3)
    assert observed_probe == ['a', None, None, None]
    assert shift(values, 1) == [None, 'a', 'a', 'b']
    assert shift(values, 1) != observed_probe
