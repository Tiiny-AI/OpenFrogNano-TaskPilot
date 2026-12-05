"""Complete task revisions with real local Git, discovery and pytest; no services."""

import asyncio
from copy import deepcopy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

import pytest

from test_generation import author, git, simulate_pre39_pathlib
from test_quality import LocalClient, metadata, review_report, configure_round, review_transport, execute_round
from test_quality_repair import repair, unpack
from test_refinement import round_setup
from taskpilot.contracts import ContractError, load_task_package
from taskpilot.generation import quality, quality_repair, quality_repair_exporter, refinement
from taskpilot.generation.environments import encoded


@pytest.fixture
def revised(repair):
    x = repair
    params = dict(x['params'], operation='refinement')
    git(x['repo'], 'reset', '--hard', params['base_commit'])
    git(x['repo'], 'clean', '-fd')
    for path in x['output'].iterdir():
        path.unlink()
    quality_repair_exporter.prepare(params)
    # Remove the parent's authored tests, change the required value and add a
    # baseline-passing regression. Classification must be computed afresh.
    (x['repo']/'tests/test_taskpilot_new.py').unlink()
    (x['repo']/'lib/__init__.py').write_text('value = 3\n')
    name = 'tests/test_taskpilot_revised.py'
    (x['repo']/name).write_text('def test_three():\n    from lib import value\n    assert value == 3\n\ndef test_control():\n    assert True\n')
    candidate = json.loads((x['output']/'candidate.json').read_text())
    candidate.update(hidden_test_files=[name], rationale='Change the requirement from two to three and replace test_taskpilot_new.py; retain a control regression.',
                     requirements_coverage=[dict(requirement='Expose value three.', tests=[name+'::test_three'])])
    (x['output']/'candidate.json').write_bytes(encoded(candidate))
    (x['output']/'problem_statement.md').write_text('Expose value three.\n')
    records = dict(x['records'], **{'feedback.json': encoded(dict(target=dict(direction='above_target')))})
    return dict(x, params=params, records=records, name=name)


def build(x, tmp_path):
    files = unpack(quality_repair_exporter.collect(x['params']))
    destination = tmp_path/'revised-bundle'
    task_path = refinement.build_revision(x['root'], x['task_path'], destination, files,
                                         x['records'], x['generator'], x['config']['run_id'])
    return destination, task_path, files


def test_bootstrap_and_standalone_export_allow_complete_refinement(revised):
    from taskpilot.adapters.teacher_hermes import export_request
    x = revised
    # The repair counterexample is not implicitly inserted for refinement.
    assert not (x['repo']/x['review']['counterexample']['test_file']).exists()
    request = export_request(x['params'], source_path=quality_repair_exporter.__file__)
    process = subprocess.run(shlex.split(request['command']), input=request['stdin_data'].encode(),
                             capture_output=True, timeout=30, env=dict(os.environ, PYTHONPATH=''))
    assert process.returncode == 0, process.stderr
    files = unpack(json.loads(process.stdout))
    assert files['problem_statement.md'] == b'Expose value three.\n'
    assert b'+value = 3' in files['implementation.patch']
    assert b'test_taskpilot_new.py' not in files['hidden-tests.patch']
    assert not {'f2p_tests', 'authored_tests'} & json.loads(files['candidate.json']).keys()
    # Both complete patches apply independently of parent working-tree state.
    git(x['repo'], 'reset', '--hard', x['params']['base_commit'])
    git(x['repo'], 'clean', '-fd')
    for name in ['implementation.patch', 'hidden-tests.patch']:
        subprocess.run(['git','apply','--binary','-'], cwd=x['repo'], input=files[name], check=True)
    assert (x['repo']/'lib/__init__.py').read_text() == 'value = 3\n'
    assert (x['repo']/x['name']).is_file()


def test_revision_is_immutable_and_rediscovered_with_real_baseline_gold(revised, tmp_path):
    from taskpilot.adapters.http_grader import HTTPGrader
    from taskpilot.validation.executable import ExecutableValidator
    x = revised
    before = {p:p.read_bytes() for p in x['root'].rglob('*') if p.is_file()}
    bundle, path, files = build(x, tmp_path)
    package = load_task_package(bundle, path)
    assert package.task['revision'] == 2 and package.task['parent_revision'] == 1
    assert package.task['problem_statement'] == 'Expose value three.\n'
    assert package.environment == x['package'].environment
    assert package.grading['p2p_tests'] == x['params']['existing_test_ids']
    assert package.grading['f2p_tests'] == [] and 'authored_tests' not in package.grading
    changes = json.loads((bundle/'refinement/changes.json').read_text())
    assert changes['statement_changed'] and changes['gold_changed']
    assert {v['path']:v['change'] for v in changes['tests']} == {
        'tests/test_taskpilot_new.py':'removed', x['name']:'added'}
    client = LocalClient(x['repo'], bundle, tmp_path)
    grader = HTTPGrader(bundle, path, client, bundle/'validation-http', dict(timeout_s=10,cpus=1,memory_mb=512))
    record, _ = ExecutableValidator(grader).validate_sync()
    assert record['valid'], record
    assert len(client.calls) == 2
    package = load_task_package(bundle, path)
    assert package.grading['f2p_tests'] == [x['name']+'::test_three']
    assert x['name']+'::test_control' in package.grading['p2p_tests']
    assert all(p.read_bytes() == raw for p,raw in before.items())


def test_refinement_can_modify_a_parent_hidden_file(revised, tmp_path):
    x = revised
    original = 'tests/test_taskpilot_new.py'
    (x['repo']/original).write_bytes((x['repo']/x['name']).read_bytes())
    (x['repo']/x['name']).unlink()
    candidate = json.loads((x['output']/'candidate.json').read_text())
    candidate.update(hidden_test_files=[original], rationale='Update the old value-two tests to the new value-three requirement.',
                     requirements_coverage=[dict(requirement='Expose value three.', tests=[original+'::test_three'])])
    (x['output']/'candidate.json').write_bytes(encoded(candidate))
    bundle, _, _ = build(x, tmp_path)
    changes = json.loads((bundle/'refinement/changes.json').read_text())
    assert [(v['path'],v['change']) for v in changes['tests']] == [(original,'modified')]


@pytest.mark.parametrize('fault', ['input','head','existing_test','configuration','undeclared_file','output_symlink','extra_output'])
def test_full_refinement_keeps_structural_boundaries(revised, fault):
    x = revised
    if fault == 'input':
        (x['inputs']/'parent/problem_statement.md').write_text('changed')
    elif fault == 'head':
        x['params']['base_commit'] = '0'*40
    elif fault in {'existing_test','configuration','undeclared_file'}:
        name = {'existing_test':'tests/test_existing.py','configuration':'pytest.ini','undeclared_file':'lib/extra.py'}[fault]
        (x['repo']/name).write_text('changed\n')
    elif fault == 'output_symlink':
        (x['output']/'problem_statement.md').unlink()
        (x['output']/'problem_statement.md').symlink_to(x['inputs']/'parent/problem_statement.md')
    else:
        (x['output']/'extra.json').write_text('{}')
    with pytest.raises((ValueError, subprocess.CalledProcessError)):
        quality_repair_exporter.collect(x['params'])


def test_full_refinement_requires_actual_readonly_mount(revised):
    with pytest.raises(ValueError, match='actual read-only mount'):
        quality_repair_exporter.collect(dict(revised['params'], require_readonly_mount=True))


def test_full_refinement_accepts_large_statement_and_old_pathlib(revised, monkeypatch):
    x = revised
    statement = b'Expose value three.\n' * 300000
    (x['output']/'problem_statement.md').write_bytes(statement)
    manifest = (x['inputs']/'input-manifest.json').read_bytes() + b' '*(5*1024*1024)
    (x['inputs']/'input-manifest.json').write_bytes(manifest)
    x['params']['input_manifest_sha256'] = hashlib.sha256(manifest).hexdigest()
    simulate_pre39_pathlib(monkeypatch)
    files = unpack(quality_repair_exporter.collect(x['params']))
    assert refinement.decode(metadata(files))['problem_statement.md'] == statement


def test_refinement_payload_prepares_parent_and_has_no_allowed_fields(revised):
    x = revised
    rendered = refinement.render(dict(prompt_version='fixture', system='Revise complete task.',
        user_template='{{ENVIRONMENT_JSON}}{{PARENT_CONTEXT_JSON}}{{PARENT_PROBLEM_STATEMENT}}{{CALIBRATION_FEEDBACK_JSON}}'),
        x['package'], dict(calibration=dict(successes=8)), x['config']['author_environment'])
    assert 'allowed_fields' not in rendered['user']
    assert 'allowed_new_hidden_test_pattern' in rendered['user']
    body, episode = refinement.payload(x['config'], x['package'], rendered, x['inputs'], x['ref'])
    parameters = json.loads(body['tasks'][0]['patch_export']['stdin_data'])['parameters']
    assert parameters['operation'] == 'refinement'
    assert parameters['existing_test_ids'] == x['params']['existing_test_ids']
    assert episode.endswith('-r2-teacher') and 'TASKPILOT_QUALITY_REPAIR' in body['tasks'][0]['docker_init_command']


@pytest.mark.parametrize('stage', ['pre_review','post_review'])
def test_retired_root_requirement_cannot_define_current_review(stage):
    identity = dict(task_id='task',task_revision=2,task_sha256='a'*64,grading_sha256='b'*64,
                    gold_patch_sha256='c'*64,solver_patch_sha256=None,input_manifest_sha256='d'*64)
    report = review_report(identity, 'Old requirement.', 'defect', 'contradiction')
    with pytest.raises(ContractError, match='anchored'):
        quality.parse_report(metadata({'review.json':encoded(report)}), identity,
                             'New requirement.', 'Old requirement.', stage=stage)
    accepted, _ = quality.parse_report(metadata({'review.json':encoded(report)}), identity,
        'New requirement.', 'Old requirement.', parent_statement='Old requirement.', stage='refinement_check')
    assert accepted['verdict'] == 'defect'


def test_full_revision_retains_repair_history_even_if_regression_is_retired(revised, tmp_path):
    x = revised
    # A previous repair is chain history even when its obsolete regression is
    # explicitly retired by an allowed difficulty/requirement change.
    package = x['package']
    provenance = deepcopy(package.provenance)
    marker = x['root']/'quality-repair/review.json'
    marker.parent.mkdir(); marker.write_text('{}')
    provenance['records'].append(dict(path='quality-repair/review.json',sha256=hashlib.sha256(marker.read_bytes()).hexdigest()))
    (x['root']/package.task['provenance_ref']['path']).write_bytes(encoded(provenance))
    bundle, path, _ = build(x, tmp_path)
    current = load_task_package(bundle, path)
    assert any(ref['path'].startswith('quality-repair/') for ref in current.provenance['records'])
    # History no longer forbids a later repair; it still requires valid exports.
    with pytest.raises(ContractError, match='four standard exported files'):
        quality_repair.build_revision(bundle,path,tmp_path/'second-repair',{}, {}, {}, x['config']['run_id'])


def test_full_refinement_is_exportable_by_existing_selected_publisher(round_setup, tmp_path):
    x = round_setup
    result = x['execute']()
    assert result['target_met'], result['results']
    workspace = Path(os.environ.get('TASKPILOT_TEST_WORKSPACE', Path(__file__).resolve().parents[2]))
    publisher_path = workspace/'scripts/export_taskpilot_selected.py'
    if not publisher_path.is_file():
        pytest.skip('External workspace publisher is not part of this checkout: ' + str(publisher_path))
    spec = importlib.util.spec_from_file_location('full_refinement_publisher', publisher_path)
    publisher = importlib.util.module_from_spec(spec)
    # dataclass annotation lookup requires its actual module entry.
    sys.modules[spec.name] = publisher
    spec.loader.exec_module(publisher)
    stats = publisher.export_selected([x['output']/'selected'], tmp_path/'dataset', workers=1)
    row = json.loads((tmp_path/'dataset/train.jsonl').read_text())
    assert row['prompt'] == 'Expose value two with precise behavior.\n'
    assert not list((tmp_path/'dataset').rglob('implementation.patch'))
    selected = result['selected'][0]
    package = load_task_package(Path(selected['bundle_root']), selected['task_path'])
    assert (tmp_path/'dataset/grading'/selected['task_id']/'hidden-tests.patch').read_bytes() == (
        Path(selected['bundle_root'])/package.grading['hidden_test_patch']['path']).read_bytes()


def test_refinement_check_sees_reclassified_current_and_parent_material(round_setup):
    x = round_setup; configure_round(x)
    transport, seen = review_transport(x)
    result = execute_round(x, transport)
    assert result['target_met'], result['results']
    check = next(body for stage, _, body in seen if stage == 'refinement_check')
    context = json.loads(check['tasks'][0]['prompt'])
    inputs = Path(check['tasks'][0]['docker_volumes'][0].split(':/taskpilot-input:ro')[0])
    assert (inputs/'parent/validation/test-selection.json').is_file()
    for key in ['revision_changes_path','parent_gold_patch_path','parent_hidden_patch_path','calibration_feedback_path']:
        assert (inputs/context[key].removeprefix('/taskpilot-input/')).is_file()
    assert [stage for stage,_,_ in seen] == ['pre_review','refinement_check','pre_review','post_review']


def test_refined_task_can_be_repaired_without_restoring_root_statement(round_setup, monkeypatch):
    x = round_setup; config = configure_round(x)
    config['refinement']['max_revisions'] = 2
    x['run_path'].write_bytes(encoded(config))
    x['controls']['successes'] = {1:0, 3:4}
    wrapped, seen = review_transport(x, verdicts={('pre_review',2):'defect'})
    source = b'def test_case():\n    from lib import value\n    assert value == 2\n'
    repaired_statements = []

    async def replay(*args, **kwargs):
        return dict(status='complete',decision='repairable',gold_failed=False,solver_failed=False,
                    supported_test_gap=True)

    async def transport(author_config, body, episode):
        if not episode.endswith('-quality-repair'):
            return await wrapped(author_config, body, episode)
        inputs = Path(body['tasks'][0]['docker_volumes'][0].split(':/taskpilot-input:ro')[0])
        task = json.loads((inputs/'parent/task.json').read_text())
        candidate = json.loads((inputs/'parent/generation/candidate.json').read_text())
        gold = json.loads((inputs/'parent'/task['gold_patch_ref']['path']).read_text())
        grading = json.loads((inputs/'parent'/task['grading_ref']['path']).read_text())
        counter = json.loads((inputs/'review.json').read_text())['counterexample']
        assert (inputs/'counterexample.py').read_bytes() == source
        candidate['hidden_test_files'].append(counter['test_file'])
        candidate['rationale'] = 'Add the verified counterexample for the current task.'
        files = {'problem_statement.md':task['problem_statement'].encode(), 'candidate.json':encoded(candidate),
                 'implementation.patch':(inputs/'parent'/gold['patch']['path']).read_bytes(),
                 'hidden-tests.patch':(inputs/'parent'/grading['hidden_test_patch']['path']).read_bytes()
                                      + quality.counterexample_patch(counter,source)}
        repaired_statements.append(task['problem_statement'])
        return dict(results=[dict(task_id=episode,success=True,completed=True,partial=False,
            metadata=dict(metadata(files),last_model_response=dict(content='{"status":"ready_for_export"}')))])

    monkeypatch.setattr(quality.QualityGate,'replay',replay)
    result = execute_round(x,transport)
    assert result['target_met'], result['results']
    assert result['refinement_calls'] == result['quality_repair_calls'] == 1
    assert result['rollouts_dispatched'] == 16
    selected = result['selected'][0]
    package = load_task_package(Path(selected['bundle_root']),selected['task_path'])
    assert selected['revision'] == 3
    assert package.task['problem_statement'] == repaired_statements[0] == 'Expose value two with precise behavior.\n'
    assert [r['difficulty_round'] for r in result['results'][0]['revisions']] == [1,2,2]
    assert [stage for stage,_,_ in seen] == ['pre_review','refinement_check','pre_review','post_review']
