"""Fixed-input isolation, real grader resource contracts, replay and failure accounting."""
import argparse
import asyncio
import base64
import json
from pathlib import Path
import shutil
import subprocess
import threading
import time
import urllib.request

import pytest

from taskpilot.generation import next_protocol
from taskpilot.prompt_test import tests_runner as runner, test_evaluation as evaluation
from taskpilot.prompt_test.test_suite import digest, read, verify
from taskpilot.prompt_test.resources import save
from swe_grader.resources import ResourceLoader


FIXED = 'tests/test_calc.py::test_multiply'
BUG = 'tests/test_taskpilot_calc.py::test_add'
CONTROL = 'tests/test_taskpilot_calc.py::test_negative'
PATCH = b'''diff --git a/tests/test_taskpilot_calc.py b/tests/test_taskpilot_calc.py
new file mode 100644
--- /dev/null
+++ b/tests/test_taskpilot_calc.py
@@ -0,0 +1,6 @@
+from calc import add
+
+def test_add():
+    assert add(2, 3) == 5
+def test_negative():
+    assert add(-2, -3) == -5
'''


@pytest.fixture
def experiment(tmp_path):
    bundle = Path(__file__).resolve().parents[1] / 'examples/bundle'
    source = tmp_path / 'source'
    save(source / 'pipeline/selected/task-001.json', dict(task_id='task-001', revision=1,
        bundle_root=str(bundle), task_path='tasks/task-001/r1.json'))
    prompt = tmp_path / 'prompt.json'
    save(prompt, dict(prompt_version='test', system='Inspect public behavior and submit tests.',
        user_template='{{PIPELINE_CONTEXT_JSON}}'))
    cfg = tmp_path / 'services.json'
    save(cfg, dict(generation=dict(endpoint='http://localhost:9/v1', request_model='fixture',
        hermes_endpoint='http://localhost:9'), max_concurrency=2, image_prepare_concurrency=2,
        evaluation=dict(endpoint='http://localhost:9', concurrency=2)))
    return argparse.Namespace(source_run=str(source), suite_from=None, evaluate_from=None,
        task_count=1, task_ids=None, sampling_seed=42, prompts=['a=' + str(prompt), 'b=' + str(prompt)],
        candidates=None, config=str(cfg), output=str(tmp_path / 'experiment'), generate_only=False)


class Resources:
    def register(self, ids):
        self.ids = list(ids)
    def begin_prepare(self, images):
        self.images = images
    def prepare_image(self, ref, *, should_stop):
        return dict(status='ready', ref=ref)
    def cleanup(self, **kwargs):
        self.cleanup_args = kwargs
        return dict(complete=not kwargs['uncertain_tasks'])


def response(body, tid, decision='accept'):
    spec = body['artifact_submission']
    files = {'tests.json': json.dumps(dict(hidden_test_files=['tests/test_taskpilot_calc.py'] if decision == 'accept' else [],
        requirements_coverage=[dict(requirement='Addition', tests=[BUG, CONTROL])] if decision == 'accept' else [],
        issue_assessment=dict(decision=decision, reason='Public behavior checked.',
            quotes=[spec['context']['problem_statement']] if decision == 'solution_disclosure' else []))).encode()}
    if decision == 'accept':
        files['hidden-tests.patch'] = PATCH
    inner = next_protocol.normalize_export(dict(export_version=1, status='exported', files=[dict(
        name=n, content_b64=base64.b64encode(v).decode(), sha256=digest(v)) for n, v in files.items()]), spec)
    output = json.dumps(inner)
    exported = dict(passed=True, status='passed', exit_code=0, output=output)
    verdict = next_protocol.validate_export(exported, spec)
    assert verdict['accepted']
    receipt = dict(version=2, status='accepted', episode_id=tid, role='tests',
        input_digest=spec['input_digest'], artifact_digests=verdict['artifact_digests'], export_sha256=digest(output.encode()))
    return dict(results=[dict(task_id=tid, success=True, completed=True, partial=False,
        metadata=dict(patch_export=exported, artifact_submission=receipt,
            last_model_response=dict(finish_reason='tool_calls', tool_calls=[dict(name='submit_artifacts', arguments={})])))])


async def transport(cfg, body, tid):
    return response(body, tid)


def fake_evaluator(root, cfg, sample, variant):
    # Exercise real resource loading and its root-relative artifact identities.
    folder = root / 'evaluations' / sample['sample_id'] / variant['id']
    request = evaluation.grading_request(root, cfg, sample, folder, variant)
    snap = ResourceLoader([cfg['evaluation']['resource_root']]).load(request)
    assert snap.hidden_patch == PATCH
    assert snap.grading['p2p_tests'] == [FIXED]
    values = {FIXED: 'pass', BUG: 'fail' if variant['id'] == 'baseline' else 'pass',
              CONTROL: 'fail' if variant['id'] == 'bad' else 'pass'}
    return dict(variant, sample_id=sample['sample_id'], status='complete',
        tests=[dict(test_id=k, outcome=v) for k, v in values.items()])


def add_candidate(experiment, label='known_bad', pid='bad'):
    path = Path(experiment.config).parent / 'candidate.patch'
    path.write_bytes(b'fixture implementation patch')
    manifest = path.with_suffix('.json')
    save(manifest, [dict(task_id='task-001', id=pid, label=label, path=path.name,
        sha256=digest(path.read_bytes()), reason='Reviewed fixture regression')])
    experiment.candidates = str(manifest)


def test_prepare_freezes_paired_public_inputs_and_evaluator_only_answers(experiment, monkeypatch):
    def forbidden(*a, **kw):
        raise AssertionError('Offline prepare must not invoke Docker or network')
    monkeypatch.setattr(subprocess, 'run', forbidden)
    monkeypatch.setattr(urllib.request.OpenerDirector, 'open', forbidden)
    add_candidate(experiment)
    root, cfg = runner.prepare(experiment)
    verify(root, prepared=True)
    assert [s['prompt_id'] for s in cfg['samples']] == ['a', 'b']
    snapshots = []
    for s in cfg['samples']:
        folder = root / 'samples' / s['sample_id']
        body = read(folder / 'request.json')
        assert body['artifact_submission']['role'] == 'tests'
        assert read(folder / 'input/base.json')['existing_test_ids'] == [FIXED]
        assert body['artifact_submission']['context']['existing_test_ids'] == [FIXED]
        assert body['tasks'][0]['docker_volumes'] == [str(folder / 'input') + ':/taskpilot-input:ro']
        assert set(read(folder / 'input/input-manifest.json')['files']) == {'base.json', 'issue.json', 'problem_statement.md'}
        assert 'rationale' not in read(folder / 'input/issue.json')
        assert 'evaluation-inputs' not in json.dumps(body)
        snapshots.append((folder / 'input/input-manifest.json').read_bytes())
    assert snapshots[0] == snapshots[1]
    (root / 'evaluation-inputs/env-001/gold.patch').write_text('changed')
    with pytest.raises(ValueError, match='Frozen input changed'):
        verify(root, prepared=True)


def test_generate_grade_and_replay_without_model_or_original_source(experiment, monkeypatch):
    add_candidate(experiment)
    root, cfg = runner.prepare(experiment)
    assert asyncio.run(runner.run(root, cfg, transport=transport, resources=Resources(), evaluator=fake_evaluator)) == 0
    summary = read(root / 'summary.json')
    assert summary['common_valid_task_repeats'] == 1
    assert summary['prompts']['a']['incremental_detections'] == 1
    assert summary['prompts']['a']['new_p2p'] == 1
    assert summary['paired_candidates']['b']['incremental_detections'] == 1
    assert read(root / 'samples/env-001/a/r01/result.json')['artifact_sha256']['hidden-tests.patch'] == digest(PATCH)
    shutil.rmtree(experiment.source_run)
    experiment.evaluate_from, experiment.source_run = str(root), None
    experiment.output = str(root.parent / 'replay')
    experiment.task_count = experiment.sampling_seed = experiment.prompts = experiment.candidates = None
    replay, cfg = runner.prepare(experiment)
    assert not list(replay.glob('samples/**/request.json'))
    async def forbidden(*a):
        raise AssertionError('Replay called model')
    assert asyncio.run(runner.run(replay, cfg, transport=forbidden, resources=Resources(), evaluator=fake_evaluator)) == 0
    verify(replay)
    assert read(replay / 'summary.json')['prompts']['a']['incremental_detections'] == 1
    with pytest.raises(ValueError, match='never-launched'):
        verify(replay, prepared=True)


@pytest.mark.parametrize('decision', ['uncertain', 'solution_disclosure', 'underspecified'])
def test_rejected_issue_never_graded(experiment, decision):
    root, cfg = runner.prepare(experiment)
    async def reject(cfg, body, tid):
        return response(body, tid, decision)
    def forbidden(*a):
        raise AssertionError('Rejected issue was graded')
    assert asyncio.run(runner.run(root, cfg, transport=reject, resources=Resources(), evaluator=forbidden)) == 1
    assert read(root / 'summary.json')['prompts']['a']['generation'] == {'issue_rejected': 1}


def rows(gold='pass', candidate='fail', fixed='pass'):
    return [dict(id=pid, label='known_bad' if pid == 'bad' else pid, reason='reviewed', status='complete',
        tests=[dict(test_id=FIXED, outcome=fixed if pid == 'bad' else 'pass'),
               dict(test_id=BUG, outcome='fail' if pid == 'baseline' else gold if pid == 'gold' else 'pass'),
               dict(test_id=CONTROL, outcome=candidate if pid == 'bad' else 'pass')])
        for pid in ('baseline', 'gold', 'bad')]


@pytest.mark.parametrize('change', ['gold', 'fixed', 'skip', 'missing', 'collection', 'mismatch'])
def test_disagreements_and_incomplete_executions_do_not_inflate_detection(change):
    data = rows(gold='fail' if change == 'gold' else 'pass',
        candidate='skip' if change == 'skip' else 'fail', fixed='fail' if change == 'fixed' else 'pass')
    if change == 'missing':
        data[-1]['tests'].pop()
    if change == 'collection':
        data[-1]['status'] = 'infra_error'
    if change == 'mismatch':
        data[1]['tests'].pop()
    result = evaluation.analyze([FIXED], ['tests/test_taskpilot_calc.py'], data)
    assert not result['candidates'][0]['incremental_detection']
    if change == 'gold':
        assert result['validation'] == 'gold_disagreement'


def test_correct_alternative_false_rejection_is_separate():
    data = rows()
    data[-1]['label'] = 'known_good'
    candidate = evaluation.analyze([FIXED], ['tests/test_taskpilot_calc.py'], data)['candidates'][0]
    assert candidate['false_rejection'] and not candidate['incremental_detection']
    assert candidate['new_p2p_failures'] == [CONTROL]


def test_lost_model_reply_closes_admission_and_preserves_uncertain_container(experiment):
    root, cfg = runner.prepare(experiment)
    cfg['max_concurrency'] = 1
    calls = []
    async def lost(cfg, body, tid):
        calls.append(tid)
        raise ConnectionError('lost reply')
    resources = Resources()
    assert asyncio.run(runner.run(root, cfg, transport=lost, resources=resources)) == 1
    assert len(calls) == 1
    assert resources.cleanup_args['uncertain_tasks'] == calls
    assert read(root / 'lifecycle.json')['status'] == 'failed'


def test_independent_concurrency_limits_and_streaming_evaluation(experiment):
    root, cfg = runner.prepare(experiment)
    cfg['max_concurrency'], cfg['evaluation']['concurrency'] = 1, 2
    grading_started = threading.Event()
    counts = dict(generation=0, evaluations=0, peak=0)
    lock = threading.Lock()
    async def generate(cfg, body, tid):
        counts['generation'] += 1
        if counts['generation'] == 2:
            # First sample must already be grading before the next author finishes.
            for _ in range(100):
                if grading_started.is_set():
                    break
                await asyncio.sleep(.01)
            assert grading_started.is_set()
        return response(body, tid)
    def evaluate(*args):
        with lock:
            counts['evaluations'] += 1
            counts['peak'] = max(counts['peak'], counts['evaluations'])
        grading_started.set()
        time.sleep(.03)
        row = fake_evaluator(*args)
        with lock:
            counts['evaluations'] -= 1
        return row
    assert asyncio.run(runner.run(root, cfg, transport=generate, resources=Resources(), evaluator=evaluate)) == 0
    assert counts['peak'] == 2


def test_actual_grader_resource_loader_and_pytest_on_toy_regression(experiment, tmp_path):
    """Execute real generated tests on BASE, gold and a repair that regresses negatives."""
    root, cfg = runner.prepare(experiment)
    cfg['generate_only'] = True
    assert asyncio.run(runner.run(root, cfg, transport=transport, resources=Resources())) == 0
    sample = cfg['samples'][0]
    request = evaluation.grading_request(root, cfg, sample, root / 'probe', runner.variants(root, sample)[0])
    snap = ResourceLoader([root]).load(request)
    repo = tmp_path / 'toy'
    repo.mkdir()
    subprocess.run(['git', 'init', '-q', str(repo)], check=True)
    subprocess.run(['git', 'apply', '-'], input=snap.hidden_patch, cwd=repo, check=True)
    import sys
    import xml.etree.ElementTree as ET
    observed = {}
    for name, expression in [('baseline', 'a+b if a<0 else 0'), ('gold', 'a+b'), ('bad', 'abs(a+b)')]:
        (repo / 'calc.py').write_text('def add(a,b):\n    return ' + expression + '\n')
        shutil.rmtree(repo / '__pycache__', ignore_errors=True)
        completed = subprocess.run([sys.executable, '-m', 'pytest', '-q', '--junitxml=result.xml',
            'tests/test_taskpilot_calc.py'], cwd=repo, capture_output=True, text=True)
        assert completed.returncode in {0, 1}, completed.stdout + completed.stderr
        observed[name] = {t.attrib['name']: t.find('failure') is None for t in ET.parse(repo / 'result.xml').iter('testcase')}
    assert observed == {'baseline': {'test_add': False, 'test_negative': True},
        'gold': {'test_add': True, 'test_negative': True}, 'bad': {'test_add': True, 'test_negative': False}}


def test_reuse_suite_with_new_prompt_does_not_read_original_bundle(experiment):
    root, cfg = runner.prepare(experiment)
    experiment.suite_from, experiment.source_run = str(root), None
    experiment.task_count = experiment.sampling_seed = None
    experiment.output = str(root.parent / 'next-version')
    experiment.prompts = [experiment.prompts[0].replace('a=', 'new=', 1)]
    other, new = runner.prepare(experiment)
    assert (root / 'environments/env-001/problem_statement.md').read_bytes() == (
        other / 'environments/env-001/problem_statement.md').read_bytes()
    assert cfg['samples'][0]['task_id'] != new['samples'][0]['task_id']
    assert new['samples'][0]['prompt_id'] == 'new'
    verify(other, prepared=True)


def test_replay_refuses_changed_generated_patch(experiment):
    experiment.generate_only = True
    root, cfg = runner.prepare(experiment)
    assert asyncio.run(runner.run(root, cfg, transport=transport, resources=Resources())) == 0
    (root / 'samples/env-001/a/r01/hidden-tests.patch').write_text('tampered')
    experiment.evaluate_from, experiment.source_run = str(root), None
    experiment.task_count = experiment.sampling_seed = experiment.prompts = None
    experiment.generate_only = False
    experiment.output = str(root.parent / 'bad-replay')
    with pytest.raises(ValueError, match='Generated artifact changed'):
        runner.prepare(experiment)


def test_lost_grader_reply_is_archived_once_and_closes_admission(experiment):
    root, cfg = runner.prepare(experiment)
    cfg['evaluation']['concurrency'] = 1
    calls = []
    class LostClient:
        def __init__(self, *args, **kwargs):
            self.calls = []
        def evaluate(self, request):
            self.calls.append(dict(method='POST', attempt_id=request['attempt_id']))
            calls.append(request)
            raise ConnectionError('Reply lost after submission')
    def evaluate(*args):
        return evaluation.execute(*args, client_factory=LostClient)
    assert asyncio.run(runner.run(root, cfg, transport=transport, resources=Resources(), evaluator=evaluate)) == 1
    assert len(calls) == 1
    state = read(root / 'lifecycle.json')
    assert len(state['uncertain_evaluations']) == 1
    assert read(root / 'evaluations/env-001/a/r01/baseline/transport.json')[0]['method'] == 'POST'


def test_candidate_sha_and_out_of_suite_task_fail_closed(experiment):
    add_candidate(experiment)
    path = Path(experiment.candidates)
    rows = read(path)
    rows[0]['sha256'] = '0' * 64
    save(path, rows)
    with pytest.raises(ValueError, match='SHA mismatched'):
        runner.prepare(experiment)
    rows[0]['task_id'] = 'outside-suite'
    save(path, rows)
    experiment.output += '-second'
    with pytest.raises(ValueError, match='outside the frozen suite'):
        runner.prepare(experiment)


def test_stable_grader_root_serves_multiple_experiments(experiment):
    config = read(experiment.config)
    config['evaluation']['resource_root'] = str(Path(experiment.output).parent)
    save(Path(experiment.config), config)
    for suffix in ('first', 'second'):
        experiment.output += '-' + suffix
        root, cfg = runner.prepare(experiment)
        assert asyncio.run(runner.run(root, cfg, transport=transport, resources=Resources(), evaluator=fake_evaluator)) == 0
        assert read(root / 'summary.json')['prompts']['a']['valid'] == 1
