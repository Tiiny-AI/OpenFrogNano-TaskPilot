"""Prompt artifacts and real render/payload boundaries, without model execution."""
import json
import pytest

from taskpilot import PROMPT_ROOT
from taskpilot.contracts import load_task_package
from taskpilot.generation import quality
from taskpilot.generation.environments import encoded
from test_generation import author
from test_quality import quality_bundle, metadata, review_report

VERSIONS = {
    'issue-first-quality-pre-review': 'taskpilot-issue-first-quality-pre-review-v3',
    'issue-first-quality-post-review': 'taskpilot-issue-first-quality-post-review-v2',
    'issue-first-quality-refinement-check': 'taskpilot-issue-first-quality-refinement-check-v2',
}


def prompt(name):
    return json.loads((PROMPT_ROOT / (name + '.json')).read_text())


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
    from taskpilot.generation.data_pipeline import submission_spec
    body, _ = quality.payload(x['config'], package, rendered, inputs, {'sha256': 'd'*64}, stage,
                              artifact_submission=submission_spec('quality', {}))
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
    from test_quality_review import model_report
    report = model_report(statement, verdict='defect', kind=kind)
    report['requirements'][0]['explanation'] = (
        'Fixture evidence: CLI exit 1 conforms, but a mock records default rc as None; '
        'no alternative-patch artifact protocol is requested.')
    accepted, files = quality.parse_report({'review.json': encoded(report)}, identity,
                                           statement, statement)
    assert accepted['verdict'] == 'defect' and accepted['counterexample'] is None
    assert set(files) == {'review.json'}
