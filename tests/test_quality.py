"""Quality evidence, immutable audit resources and full-round offline integration."""

import asyncio
import base64
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

from test_generation import author, make_config, git, offline_task_images
from test_refinement import round_setup, run_stopped
from taskpilot.contracts import ContractError, load_task_package, solver_row
from taskpilot.generation import quality, quality_exporter, refinement
from taskpilot.generation.bundle import build_bundle
from taskpilot.generation.environments import encoded


def quality_config():
    # Historical protocol coverage uses a synthetic fixture, not a retired model prompt.
    prompt = Path(__file__).parent/'fixtures/reviewer-protocol.json'
    return dict(enabled=True, post_review_enabled=True, refinement_check_enabled=True, max_repairs=1, reviewer=None, prompts={
        name: dict(path=str(prompt), sha256=hashlib.sha256(prompt.read_bytes()).hexdigest())
        for name in ['pre_review', 'post_review', 'refinement_check']})


def review_report(identity, statement, verdict='clean', kind='gold_error'):
    return dict(schema_version=1, binding=identity, verdict=verdict,
        requirements=[dict(quote=statement.strip(), explanation='Explicit required behavior')],
        findings=[] if verdict == 'clean' else [dict(kind=kind, requirement_quote=statement.strip(),
            explanation='Boundary not handled', expected='specified result', actual='different result')],
        counterexample=None if verdict == 'clean' or kind in {'requirement_drift', 'contradiction'} else dict(
            test_file='tests/test_taskpilot_quality_case.py', test_ids=['tests/test_taskpilot_quality_case.py::test_case']))


def metadata(files):
    return dict(patch_export=dict(passed=True, status='passed', output=json.dumps(dict(export_version=1, status='exported', files=[
        dict(name=name, content_b64=base64.b64encode(raw).decode(), sha256=hashlib.sha256(raw).hexdigest())
        for name, raw in files.items()]))))


@pytest.fixture
def quality_bundle(author, tmp_path):
    from round_inputs import fixture_export as collect
    from taskpilot.generation.bundle import decode_export
    repo, output, params = author
    from taskpilot.generation.config import load_config
    config, env, inventory, _ = load_config(make_config(tmp_path, params))
    files = decode_export(dict(patch_export=dict(passed=True, output=json.dumps(collect(params)))))
    root = tmp_path/'bundle'
    path = build_bundle(root, 'quality-task', env, inventory, config, dict(prompt_version='fixture', system='system', user='user'), files, {})
    return dict(repo=repo, root=root, path=path, files=files, params=params, config=config, environment=env)


def test_snapshot_binds_all_private_inputs_and_does_not_expand_solver(quality_bundle, tmp_path):
    x = quality_bundle
    package = load_task_package(x['root'], x['path'])
    before = (x['root']/x['path']).read_bytes()
    identity, ref = quality.snapshot(x['root'], x['path'], tmp_path/'input', package.task['problem_statement'])
    assert identity['task_sha256'] == hashlib.sha256(before).hexdigest()
    assert identity['input_manifest_sha256'] == ref['sha256']
    manifest = json.loads((tmp_path/'input/input-manifest.json').read_text())
    for name, sha in manifest['files'].items():
        assert hashlib.sha256((tmp_path/'input'/name).read_bytes()).hexdigest() == sha
    assert (tmp_path/'input/parent/generation/candidate.json').is_file()
    assert (x['root']/x['path']).read_bytes() == before
    row = json.dumps(solver_row(package))
    assert all(secret not in row for secret in ['gold_patch', 'counterexample', 'quality-report', 'hidden_test', 'requirement_quote'])


class LocalClient:
    """Real git+pytest execution of grader requests, without Docker or any network."""
    def __init__(self, repo, allowed_root, tmp_path):
        self.repo, self.allowed_root, self.temp = repo, allowed_root, tmp_path
        self.calls = []
        self.inventories = []

    def evaluate(self, request):
        from swe_grader.authored_tests import check_collection, collection_command
        from swe_grader.executor import selected_test_paths
        from swe_grader.resources import ResourceLoader
        from swe_grader.parsers import parse_junit
        import shlex
        snap = ResourceLoader([self.allowed_root]).load(request)
        run = self.temp/('execution-' + str(len(self.calls)))
        self.calls.append(request)
        subprocess.run(['git', 'clone', '-q', '--shared', str(self.repo), str(run)], check=True, capture_output=True)
        subprocess.run(['git', 'reset', '--hard', snap.environment['base_commit']], cwd=run, check=True, capture_output=True)
        if snap.patch:
            subprocess.run(['git', 'apply', '--binary', '-'], input=snap.patch, cwd=run, check=True, capture_output=True)
        # Exercise the current executor's literal numstat comparison, not just
        # git apply (which also accepts paths the executor cannot yet decode).
        touched = subprocess.check_output(['git', 'apply', '--numstat', '-'], input=snap.hidden_patch, cwd=run)
        paths = {line.split('\t', 2)[2] for line in touched.decode().splitlines()}
        assert paths == set(snap.grading['hidden_test_files'])
        assert paths <= set(selected_test_paths(snap.grading))
        subprocess.run(['git', 'apply', '--binary', '-'], input=snap.hidden_patch, cwd=run, check=True, capture_output=True)
        env = dict(os.environ, PYTHONPATH=str(run), PYTEST_DISABLE_PLUGIN_AUTOLOAD='1', PYTHONDONTWRITEBYTECODE='1')
        inventory_path = run/'authored-inventory.json'
        command = shlex.split(collection_command(snap.grading['hidden_test_files'], str(inventory_path)))
        command[0] = sys.executable
        process = subprocess.run(command, cwd=run, env=env, capture_output=True, timeout=30)
        assert process.returncode == 0, process.stderr + process.stdout
        authored = check_collection(snap.grading, json.loads(inventory_path.read_text()))
        self.inventories.append(authored)
        tests = []
        for group in ['f2p', 'p2p']:
            selected = authored if group == 'f2p' else snap.grading['p2p_tests']
            paths = snap.grading['hidden_test_files'] if group == 'f2p' else selected
            xml = run/(group + '.xml')
            process = subprocess.run([sys.executable, '-m', 'pytest', '-q', '-p', 'no:cacheprovider',
                *paths, '--junitxml=' + str(xml)], cwd=run, capture_output=True, env=env, timeout=30)
            assert process.returncode in (0, 1), process.stderr + process.stdout
            parsed = parse_junit(xml.read_bytes(), selected, strict=True)
            tests.extend(dict(test_id=t, outcome=v) for t, v in parsed.items())
        return dict(state='completed', report=dict(outcome='tests_complete', tests=tests, logs=[]))


@pytest.mark.parametrize('gold_expected,solver_expected,decision', [
    (2,None,'repairable'), (3,None,'repairable'), (2,1,'repairable'),
    (3,1,'repairable'), (2,2,'rejected'), (3,3,'repairable')])
def test_counterexample_replay_uses_fresh_git_and_pytest(quality_bundle, tmp_path, gold_expected, solver_expected, decision):
    x = quality_bundle
    source = ('def test_case():\n    from lib import value\n    assert value == %d\n' % gold_expected).encode()
    report = review_report(dict(), 'Expose value two.', 'defect')
    selected = None
    if solver_expected is not None:
        # The baseline implementation is an intentionally weak solver answer.
        raw = x['files']['implementation.patch'].replace(b'+value = 2', ('+value = %d' % solver_expected).encode())
        patch = x['root']/'solver.patch'; patch.write_bytes(raw)
        selected = dict(patch_ref=dict(path=str(patch), sha256=hashlib.sha256(raw).hexdigest()))
    client = LocalClient(x['repo'], x['root'], tmp_path)
    originals = {p: p.read_bytes() for p in [x['root']/x['path'], x['root']/'resources/grading/manifest.json']}
    receipt = quality.replay(x['root'], x['path'], report, source, x['root']/'quality-audits/local',
        'http://never-called.invalid', dict(timeout_s=10, cpus=1, memory_mb=512), selected=selected, client=client)
    assert receipt['status'] == 'complete' and receipt['decision'] == decision
    assert receipt['gold_failed'] is (gold_expected != 2)
    assert len(client.calls) == (3 if selected else 2)
    assert len({call['grading_ref']['path'] for call in client.calls}) == 1
    assert all(path.read_bytes() == raw for path, raw in originals.items())
    assert not list(x['repo'].glob('*xml'))


def test_audit_resource_scope_accepts_nested_audit_not_other_revisions(quality_bundle, tmp_path):
    from swe_grader.resources import ResourceLoader
    from swe_grader.protocol import ProtocolError
    x = quality_bundle
    candidates = tmp_path/'candidates'
    # Exact production layout, including nested audit roots and same task identity.
    root = candidates/'run-task-0001/initial/bundle'
    import shutil
    shutil.copytree(x['root'], root)
    scope = dict(root=str(candidates), run_id='run', layout='taskpilot_round', max_revisions=2)
    loader = ResourceLoader(scopes=[scope])
    nested = root/'quality-audits/pre_review/receipt.json'; nested.parent.mkdir(parents=True); nested.write_text('{}')
    assert loader.read(str(nested), identity=('run-task-0001',1))[0] == b'{}'
    with pytest.raises(ProtocolError): loader.read(str(nested), identity=('run-task-0001',2))


def test_audits_register_in_one_grader_without_weakening_immutability(quality_bundle, tmp_path):
    from swe_grader.protocol import ProtocolError
    from swe_grader.resources import ResourceLoader
    from swe_grader.service import JobManager, failure_report
    from taskpilot.adapters.http_grader import HTTPGrader
    x = quality_bundle
    # Exercise actual loading, identity pinning and submission, without Docker.
    executor = SimpleNamespace(execute=lambda job_id, request, snapshot, **kwargs:
        failure_report(job_id, request, 'offline_fixture', 'No execution required'))
    manager = JobManager(ResourceLoader([x['root']]), executor, workers=1)
    source = b'def test_case():\n    from lib import value\n    assert value == 2\n'
    counter = review_report({}, 'Expose value two.', 'defect')['counterexample']
    requests, identities = [], set()
    try:
        for stage in ['repair-regression', 'pre_review', 'post_review', 'refinement_check']:
            audit_path = quality.audit_bundle(x['root'], x['path'], x['root']/'quality-audits'/stage,
                counter, source, regression=stage == 'repair-regression')
            grader = HTTPGrader(x['root'], audit_path, None, tmp_path/'http'/stage,
                dict(timeout_s=1, cpus=1, memory_mb=256))
            stage_requests = [grader.request(stage + '-baseline'),
                grader.request(stage + '-gold', grader.gold_artifact()),
                grader.request(stage + '-solver', grader.gold_artifact())]
            assert len({r['grading_ref']['sha256'] for r in stage_requests}) == 1
            for request in stage_requests:
                manager.submit(request)
                identities.add((request['grading_ref']['resource_id'], request['grading_ref']['revision']))
            requests.extend(stage_requests)
        assert len(identities) == 4
        # The fix must not allow changing content under an already frozen ID.
        changed = deepcopy(requests[-1])
        path = Path(changed['grading_ref']['path'])
        manifest = json.loads(path.read_bytes())
        manifest['commands']['f2p'] += ' '
        path.write_bytes(encoded(manifest))
        changed['grading_ref']['sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
        with pytest.raises(ProtocolError) as caught:
            manager.submit(changed)
        assert caught.value.code == 'resource_revision_conflict'
    finally:
        manager.close()


@pytest.mark.parametrize('changed_source', [False, True])
def test_audit_identity_is_deterministic_and_tracks_counterexample_content(quality_bundle, tmp_path, changed_source):
    import shutil
    x = quality_bundle
    mirror = tmp_path/'mirror'
    shutil.copytree(x['root'], mirror)
    counter = review_report({}, 'Expose value two.', 'defect')['counterexample']
    identities = []
    for root, expected in [(x['root'], 2), (mirror, 3 if changed_source else 2)]:
        source = ('def test_case():\n    from lib import value\n    assert value == %d\n' % expected).encode()
        audit_path = quality.audit_bundle(root, x['path'], root/'quality-audits/pre_review', counter, source)
        identities.append(load_task_package(root, audit_path).task['grading_ref']['resource_id'])
    assert (identities[0] != identities[1]) is changed_source


def configure_round(x):
    config = json.loads(x['run_path'].read_text())
    config['quality'] = quality_config()
    config['execution']['max_inflight_tasks'] = 1
    gen = json.loads(x['gen_path'].read_text()); gen['execution']['max_inflight_tasks'] = 1
    x['gen_path'].write_bytes(encoded(gen)); x['run_path'].write_bytes(encoded(config))
    return config


def review_transport(x, *, verdicts=None, failure=None):
    verdicts = verdicts or {}
    seen = []
    async def transport(author_config, body, episode):
        stage = next((name for name in ['pre_review','post_review','refinement_check'] if episode.endswith('-'+name)), None)
        if stage is None:
            return await x['transport'](author_config, body, episode)
        if failure == stage: raise TimeoutError('review infrastructure failed once')
        inputs = Path(body['tasks'][0]['docker_volumes'][0].split(':/taskpilot-input:ro')[0])
        identity = json.loads((inputs/'binding.json').read_text())
        manifest_sha = hashlib.sha256((inputs/'input-manifest.json').read_bytes()).hexdigest()
        identity['input_manifest_sha256'] = manifest_sha
        statement = (inputs/'parent/problem_statement.md').read_text()
        verdict = verdicts.get((stage, identity['task_revision']), 'clean')
        from round_inputs import submitted
        from test_quality_review import model_report
        kind = 'requirement_drift' if stage == 'refinement_check' else 'test_gap'
        spec = body['artifact_submission']
        report = model_report(statement, verdict=verdict, kind=kind)
        files = {'review.json': encoded(report)}
        if report.get('counterexample'):
            files['counterexample.py'] = b'def test_case():\n    from lib import value\n    assert value == 2\n'
        seen.append((stage, identity, deepcopy(body)))
        return submitted(episode, spec, files)
    return transport, seen


def execute_round(x, transport, validator=None):
    from taskpilot.generation.round import prepare
    prepare(x['gen_path'], x['run_path'], x['output'], selection_seed=17)
    return asyncio.run(run_stopped(x['gen_path'], x['run_path'], x['output'], after=1,
                                  transport=transport, validator=validator or x['validator']))


def configure_stage_efforts(x, config, independent=False):
    from taskpilot.config import quality_reviewer
    gen = json.loads(x['gen_path'].read_text())
    gen['generation']['reasoning'] = dict(effort='high', summary=None)
    config['generation']['reasoning'] = deepcopy(gen['generation']['reasoning'])
    config['quality']['reviewer'] = quality_reviewer(config)
    config['quality']['reviewer']['reasoning']['effort'] = 'low'
    if independent:
        config['quality']['reviewer'].update(
            model_name='DeepSeek Flash', request_model='deepseek-flash',
            endpoint='https://api.deepseek.com', api_mode='chat_completions',
            credential_env='DEEPSEEK_API_KEY', thinking=True, sampling=None,
            reasoning=dict(effort='high', summary=None))
    x['gen_path'].write_bytes(encoded(gen))
    x['run_path'].write_bytes(encoded(config))


@pytest.mark.parametrize('independent', [False, True])
def test_stage_efforts_reach_initial_refinement_and_all_three_reviews(round_setup, independent):
    x = round_setup
    configure_stage_efforts(x, configure_round(x), independent)
    author = json.loads(x['gen_path'].read_text())['generation']
    wrapped, _ = review_transport(x)
    observed = []
    async def transport(author_config, body, episode):
        review = any(episode.endswith('-' + stage) for stage in
                     ['pre_review', 'post_review', 'refinement_check'])
        expected = 'low' if review and not independent else 'high'
        assert body['reasoning_effort'] == expected
        assert author_config['generation']['reasoning']['effort'] == expected
        if independent:
            assert body['model'] == ('deepseek-flash' if review else author['request_model'])
            from taskpilot.model_config import base_url
            assert body['model_base_url'] == ('https://api.deepseek.com' if review else
                base_url(author['endpoint'], author.get('api_mode', 'chat_completions')))
            assert body.get('model_api_key_env') == ('DEEPSEEK_API_KEY' if review else author.get('credential_env'))
            assert body.get('thinking') == (True if review else author.get('thinking'))
            if review:
                assert not {'temperature', 'top_p', 'top_k', 'model_api_key'} & body.keys()
        observed.append(episode)
        return await wrapped(author_config, body, episode)
    result = execute_round(x, transport)
    assert result['target_met'] and result['refinement_calls'] == 1
    assert all(any(e.endswith('-' + stage) for e in observed)
               for stage in ['pre_review', 'post_review', 'refinement_check'])


def test_full_round_reviews_success_before_admission_and_refinement(round_setup):
    x = round_setup
    configure_round(x)
    x['controls']['successes'] = {1:4}
    transport, seen = review_transport(x)
    result = execute_round(x, transport)
    assert result['target_met'] and result['rollouts_dispatched'] == 8
    assert [s[0] for s in seen] == ['pre_review','post_review']
    assert seen[1][1]['solver_patch_sha256']
    assert result['teacher_admission']['dispatched'] == 6
    assert result['quality_review_calls'] == 2 and result['quality_repair_calls'] == 0
    assert result['teacher_admission']['active'] == result['window']['final_inflight'] == 0


def test_post_review_unsupported_rejection_never_repairs_or_refines(round_setup, monkeypatch):
    x = round_setup; configure_round(x)
    x['controls']['successes'] = {1:4}
    transport, seen = review_transport(x, verdicts={('post_review',1):'defect'})
    async def replay(self, folder, task_path, report, *args, **kwargs):
        return dict(status='complete', decision='rejected', gold_failed=False, solver_failed=False,
                    counterexample_tests=[report['counterexample']['test_file']+'::test_case'])
    monkeypatch.setattr(quality.QualityGate, 'replay', replay)
    result = execute_round(x, transport)
    assert not result['admitted'] and result['refinement_calls'] == result['quality_repair_calls'] == 0
    assert result['rollouts_dispatched'] == 8 and result['automatic_retries'] == 0
    assert result['results'][0]['error']['kind'] == 'quality_rejection'
    assert [s[0] for s in seen] == ['pre_review','post_review']


def test_zero_success_skips_post_review_but_checks_refinement_requirements(round_setup):
    x = round_setup; configure_round(x)
    transport, seen = review_transport(x, verdicts={('refinement_check',2):'defect'})
    result = execute_round(x, transport)
    assert not result['admitted'] and result['rollouts_dispatched'] == 8
    assert [s[0] for s in seen] == ['pre_review','refinement_check']
    assert result['results'][0]['error']['phase'] == 'refinement_check'


@pytest.mark.parametrize('stage', ['pre_review','post_review'])
def test_review_infrastructure_failure_does_not_retry_or_admit(round_setup, stage):
    x = round_setup; configure_round(x); x['controls']['successes'] = {1:4}
    transport, seen = review_transport(x, failure=stage)
    result = execute_round(x, transport)
    assert not result['admitted'] and result['quality_repair_calls'] == 0
    assert result['results'][0]['error']['kind'] == 'infra_error'
    assert result['results'][0]['state'] == 'incomplete'
    assert result['teacher_admission']['active'] == result['window']['final_inflight'] == 0
    assert result['quality_review_calls'] == (1 if stage == 'pre_review' else 2)


def test_incomplete_calibration_is_not_a_review_pass(round_setup):
    x = round_setup; configure_round(x); x['controls']['fault'] = 'rollout'
    transport, seen = review_transport(x)
    result = execute_round(x, transport)
    assert not result['admitted'] and result['results'][0]['state'] == 'incomplete'
    assert [s[0] for s in seen] == ['pre_review']


def test_first_success_uses_configured_seed_order_not_summary_sort(round_setup):
    x = round_setup; configure_round(x); x['controls']['successes'] = {1:4}
    transport, _ = review_transport(x)
    result = execute_round(x, transport)
    chosen = result['selected'][0]
    selected = quality.first_success(Path(chosen['bundle_root']), chosen['task_path'], [45,44,43,42,46,47,48,49])
    assert selected['attempt']['seed'] == 45
    assert quality.first_success(Path(chosen['bundle_root']), chosen['task_path'], list(range(42,50)))['attempt']['seed'] == 42


def test_zero_repair_budget_rejects_defect_without_dispatching_repair(round_setup, monkeypatch):
    x = round_setup; config = configure_round(x)
    config['quality']['max_repairs'] = 0
    x['run_path'].write_bytes(encoded(config))
    transport, seen = review_transport(x, verdicts={('pre_review', 1): 'defect'})
    async def replay(self, folder, task_path, report, *args, **kwargs):
        return dict(status='complete', decision='repairable', gold_failed=False, solver_failed=False,
                    counterexample_tests=[report['counterexample']['test_file']+'::test_case'])
    monkeypatch.setattr(quality.QualityGate, 'replay', replay)
    result = execute_round(x, transport)
    assert not result['admitted']
    assert result['quality_repair_calls'] == result['rollouts_dispatched'] == 0
    assert result['results'][0]['error']['kind'] == 'quality_rejection'
    assert [s[0] for s in seen] == ['pre_review']


def test_frozen_quality_prompt_cannot_change_between_chains(round_setup, tmp_path):
    x = round_setup; config = configure_round(x)
    path = tmp_path/'pre-review.json'
    old = config['quality']['prompts']['pre_review']
    path.write_bytes(Path(old['path']).read_bytes() + b'\n')
    config['quality']['prompts']['pre_review'] = dict(old, path=str(path))
    with pytest.raises(ContractError, match='frozen configuration'):
        quality.QualityGate(config, json.loads(x['gen_path'].read_text()), None, None, None)


def test_validation_infrastructure_does_not_start_quality_repair(round_setup):
    x = round_setup; configure_round(x)
    transport, seen = review_transport(x)
    async def validator(folder, task_path):
        return dict(valid=False, error=dict(kind='infra_error', message='grader unavailable')), {}
    result = execute_round(x, transport, validator)
    assert not seen and result['rollouts_dispatched'] == result['quality_repair_calls'] == 0
    assert result['results'][0]['state'] == 'incomplete'
    assert result['automatic_retries'] == 0


@pytest.mark.parametrize('fault', ['skip', 'xfail', 'error', 'baseline_p2p', 'gold_p2p', 'grader_error'])
def test_replay_separates_test_evidence_from_incomplete_execution(quality_bundle, tmp_path, fault):
    x = quality_bundle
    package = load_task_package(x['root'], x['path'])
    counter = dict(test_file='tests/test_taskpilot_quality_case.py', test_ids=['tests/test_taskpilot_quality_case.py::test_case'])
    class Client:
        def __init__(self): self.calls = []
        def evaluate(self, request):
            mode = 'baseline' if not self.calls else 'gold'
            self.calls.append(request)
            fixed = package.grading['p2p_tests']
            outcome = fault if fault in {'skip','xfail','error'} else 'fail' if mode == 'baseline' else 'pass'
            tests = [dict(test_id=t, outcome='fail' if fault == mode + '_p2p' else 'pass') for t in fixed]
            tests += [dict(test_id=counter['test_ids'][0], outcome=outcome)]
            return dict(state='error' if fault == 'grader_error' else 'completed',
                        report=dict(outcome='execution_error' if fault == 'grader_error' else 'tests_complete', tests=tests))
    client = Client()
    receipt = quality.replay(x['root'], x['path'], dict(counterexample=counter), b'def test_case():\n    assert True\n',
        x['root']/'quality-audits/error', 'http://never-called.invalid', dict(timeout_s=1,cpus=1,memory_mb=512), client=client)
    if fault == 'gold_p2p':
        assert receipt['status'] == 'complete' and receipt['decision'] == 'repairable'
        assert receipt['gold_failed'] and receipt['p2p_regressions']['gold']
    else:
        assert receipt['status'] == receipt['decision'] == 'incomplete'
        assert len(client.calls) == 1


@pytest.mark.parametrize('phase', ['pre_review','post_review','refinement_check','quality_repair'])
def test_quality_teacher_failures_slow_ramp(phase):
    from taskpilot.generation.round import teacher_overload
    assert teacher_overload(dict(error=dict(kind='infra_error', phase=phase)))
    assert not teacher_overload(dict(error=dict(kind='quality_rejection', phase=phase)))


def test_scoped_grader_loads_complete_audit_resources(quality_bundle, tmp_path):
    import shutil
    from taskpilot.adapters.http_grader import HTTPGrader
    from swe_grader.resources import ResourceLoader
    x = quality_bundle
    # ResourceLoader binds the request identity to the outer directory name.
    package = load_task_package(x['root'], x['path'])
    tid = package.task['task_id']
    run_id = tid.removesuffix('-task')
    # Use a valid task identity built for the production scope layout.
    root = tmp_path/'scoped/candidates/scope-task-0001/initial/bundle'
    shutil.copytree(x['root'], root)
    for p in root.rglob('*.json'):
        raw = p.read_text()
        p.write_text(raw.replace(tid, 'scope-task-0001'))
    path = x['path'].replace(tid, 'scope-task-0001')
    old_task = root/x['path']
    (root/path).parent.mkdir(parents=True,exist_ok=True)
    old_task.rename(root/path)
    counter = dict(test_file='tests/test_taskpilot_quality_scope.py', test_ids=['tests/test_taskpilot_quality_scope.py::test_scope'])
    audit_path = quality.audit_bundle(root,path,root/'quality-audits/pre',counter,b'def test_scope():\n    assert True\n')
    grader = HTTPGrader(root,audit_path,None,tmp_path/'http',dict(timeout_s=1,cpus=1,memory_mb=512))
    loader = ResourceLoader(scopes=[dict(root=str(tmp_path/'scoped/candidates'),run_id='scope',layout='taskpilot_round',max_revisions=2)])
    baseline = loader.load(grader.request('quality-baseline'))
    gold = loader.load(grader.request('quality-gold',grader.gold_artifact()))
    assert baseline.patch is None and gold.patch
    assert baseline.hidden_patch == gold.hidden_patch
    assert b'test_scope' in baseline.hidden_patch


@pytest.mark.parametrize('source', [b'def test_case():\n    assert True\n', b'def test_case():\n    assert True',
                                   b'def test_case():\r\n    assert True\r\n', b'def test_case():\r    assert True\r'])
@pytest.mark.parametrize('path', ['tests/test_taskpilot_quality_case.py',
    'unit tests/subdirectory-é/test_taskpilot_quality_case.py', 'unit tests/test_taskpilot_quality_"case".py'])
def test_counterexample_addition_patch_preserves_source_bytes(tmp_path, source, path):
    git(tmp_path,'init','-q')
    counter = dict(test_file=path)
    patch = quality.counterexample_patch(counter,source)
    subprocess.run(['git','apply','-'],cwd=tmp_path,input=patch,check=True,capture_output=True)
    assert (tmp_path/counter['test_file']).read_bytes() == source


def test_direct_round_quality_works_without_external_workspace_scripts(round_setup, tmp_path):
    from taskpilot.generation.round import run
    x = round_setup; config = configure_round(x)
    config['selection_seed'] = 17
    x['controls']['successes'] = {1:4}
    transport, seen = review_transport(x)
    root = tmp_path/'direct-run'
    for name in ['pipeline/candidates','logs','rollouts','evaluations']:
        (root/name).mkdir(parents=True,exist_ok=True)
    result = asyncio.run(run(config,output=root/'pipeline',transport=transport,validator=x['validator']))
    assert result['target_met'] and [s[0] for s in seen] == ['pre_review','post_review']
    assert json.loads((root/'config.json').read_text()) == config
    assert not (root/'pipeline/prepared.json').exists()
    assert result['window']['final_inflight'] == result['teacher_admission']['active'] == 0


def test_seed_bank_is_teacher_only_and_selected_deterministically(round_setup, tmp_path):
    from taskpilot.generation.round import run
    x = round_setup; config = configure_round(x)
    config['selection_seed'] = 17
    environment_index = json.loads(Path(config['inputs']['environment_index']['path']).read_text())
    environment_id = environment_index['environments'][0]['environment_id']
    seed_path = tmp_path/'seed-bank.json'
    seed_path.write_text(json.dumps(dict(version=1, seeds=[dict(
        seed_id='seed-1', source='fixture', environment_id=environment_id,
        problem_statement='A seed-only unrelated behavior: mutate a different parser setting.',
        p2p_tests=['tests/test_old.py::test_old'],
        hidden_test_files=['tests/test_taskpilot_seed_old.py'])])))
    config['generation']['seed_bank'] = dict(
        path=str(seed_path), sha256=hashlib.sha256(seed_path.read_bytes()).hexdigest())
    x['run_path'].write_bytes(encoded(config))
    x['controls']['successes'] = {1:4}
    transport, seen = review_transport(x)
    root = tmp_path/'seed-run'
    for name in ['pipeline/candidates','logs','rollouts','evaluations']:
        (root/name).mkdir(parents=True,exist_ok=True)
    result = asyncio.run(run(config,output=root/'pipeline',transport=transport,validator=x['validator']))
    candidates = [p for p in (root/'pipeline/candidates').iterdir() if p.is_dir()]
    assert len(candidates) == 1 and result['initial_tasks'] == 1
    initial = candidates[0]/'initial'
    selection = json.loads((initial/'seed-selection.json').read_text())
    assert selection['seed_id'] == 'seed-1' and selection['environment_id'] == environment_id
    seed_input = json.loads((initial/'data-pipeline/issue/input/seed.json').read_text())
    assert seed_input['seed_id'] == 'seed-1'
    assert 'p2p_tests' not in seed_input and 'hidden_test_files' not in seed_input
    for role in ('tests', 'gold'):
        assert not (initial/'data-pipeline'/role/'input/seed.json').exists()


def test_clean_too_easy_task_is_retained_as_curriculum(round_setup, tmp_path, monkeypatch):
    from taskpilot.generation import round as round_module
    from taskpilot.generation.round import run
    x = round_setup; config = configure_round(x)
    config['selection_seed'] = 17
    config['refinement']['max_revisions'] = 1
    x['run_path'].write_bytes(encoded(config))
    x['controls']['successes'] = {1:8}
    transport, seen = review_transport(x)
    root = tmp_path/'curriculum-run'
    for name in ['pipeline/candidates','logs','rollouts','evaluations']:
        (root/name).mkdir(parents=True,exist_ok=True)
    admission = asyncio.Event()
    original_write = round_module.write

    def write(path, name, raw):
        result = original_write(path, name, raw)
        if str(name).startswith('curriculum/'):
            admission.set()
        return result
    monkeypatch.setattr(round_module, 'write', write)
    result = asyncio.run(run(config, output=root/'pipeline', transport=transport,
                             validator=x['validator'], admission_event=admission))
    assert result['selected'] == [] and result['curriculum_count'] == 1
    files = list((root/'pipeline/curriculum').glob('*.json'))
    assert len(files) == 1
    record = json.loads(files[0].read_text())
    assert record['reason'] == 'valid_clean_too_easy'
    assert record['calibration']['admission'] == 'refinement_required'
    assert result['results'][0]['revisions'][0]['tier'] == 'curriculum'


def test_quality_episodes_share_g_without_releasing_w(round_setup):
    x = round_setup; config = configure_round(x)
    x['controls']['distinct_patches'] = True
    config['execution'].update(max_inflight_tasks=2,max_teacher_episodes=1)
    config['admission']['target_task_count'] = 2
    x['run_path'].write_bytes(encoded(config))
    gen = json.loads(x['gen_path'].read_text())
    gen['execution'].update(max_inflight_tasks=2,max_teacher_episodes=1)
    x['gen_path'].write_bytes(encoded(gen))
    x['controls']['successes'] = {1:4}
    wrapped, seen = review_transport(x)
    active, peak = 0, 0
    async def transport(*args):
        nonlocal active, peak
        active += 1; peak = max(peak,active)
        try:
            await asyncio.sleep(.005)
            return await wrapped(*args)
        finally:
            active -= 1
    from taskpilot.generation.round import prepare
    prepare(x['gen_path'],x['run_path'],x['output'],selection_seed=17)
    result = asyncio.run(run_stopped(x['gen_path'],x['run_path'],x['output'],after=2,transport=transport,validator=x['validator']))
    assert result['target_met'] and result['initial_tasks'] >= 2
    # Normal window refill can admit a surplus chain before the second result;
    # each completed chain has four authoring episodes and two reviews.
    assert len(seen) == 2 * result['initial_tasks']
    assert result['window']['peak'] == 2
    assert result['teacher_admission']['peak_active'] == peak == 1
    assert result['teacher_admission']['dispatched'] == 6 * result['initial_tasks']
    assert result['teacher_admission']['active'] == result['window']['final_inflight'] == active == 0


@pytest.mark.parametrize('path', ['tests/test_taskpilot_quality_case.py',
    'unit tests/test_taskpilot_quality_case.py'])
def test_replay_discovers_full_file_without_claiming_witness_ids_are_complete(quality_bundle, tmp_path, path):
    x = quality_bundle
    report = review_report({}, 'Expose value two.', 'defect')
    report['counterexample'] = dict(test_file=path, test_ids=[path + '::test_case'])
    source = (b'import pytest\n'
              b'def test_case():\n    from lib import value\n    assert value == 2\n'
              b'@pytest.mark.parametrize("case", [0, 1])\n'
              b'def test_control(case):\n    assert case in (0, 1)\n')
    client = LocalClient(x['repo'], x['root'], tmp_path)
    receipt = quality.replay(x['root'], x['path'], report, source, x['root']/'quality-audits/whole-file',
        'http://never-called.invalid', dict(timeout_s=10, cpus=1, memory_mb=512), client=client)
    assert receipt['status'] == 'complete' and receipt['supported_test_gap']
    expected = sorted([path + '::test_case', path + '::test_control[0]', path + '::test_control[1]'])
    assert receipt['counterexample_tests'] == expected
    assert all(sorted(ids) == expected for ids in client.inventories)
    assert len(client.inventories) == 2
    grading = json.loads(Path(client.calls[0]['grading_ref']['path']).read_text())
    assert grading['f2p_tests'] == [] and 'authored_tests' not in grading
    assert grading['hidden_test_files'] == [path]


@pytest.mark.parametrize('fault', ['missing_witness', 'inventory_drift', 'skipped_control'])
def test_replay_requires_witness_and_stable_explicit_complete_file_results(quality_bundle, tmp_path, fault):
    x = quality_bundle
    report = review_report({}, 'Expose value two.', 'defect')
    source = b'from lib import value\ndef test_case():\n    assert value == 2\n'
    if fault == 'missing_witness':
        report['counterexample']['test_ids'] = [report['counterexample']['test_file'] + '::test_missing']
    elif fault == 'inventory_drift':
        source += b'if value == 1:\n    def test_control():\n        assert True\n'
    else:
        source += b'import pytest\n@pytest.mark.skip(reason="not evidence")\ndef test_control():\n    assert True\n'
    client = LocalClient(x['repo'], x['root'], tmp_path)
    receipt = quality.replay(x['root'], x['path'], report, source, x['root']/'quality-audits/incomplete',
        'http://never-called.invalid', dict(timeout_s=10, cpus=1, memory_mb=512), client=client)
    assert receipt['status'] == receipt['decision'] == 'incomplete'
    assert len(client.calls) == (2 if fault == 'inventory_drift' else 1)


@pytest.mark.parametrize('closed,stopped,option,expected', [
    (False, False, False, True),
    (True, False, False, False),
    (True, False, True, True),
    (True, True, True, False),
    (False, True, True, False),
])
def test_repair_after_admission_close_is_explicit_and_operator_stop_wins(closed, stopped, option, expected):
    from taskpilot.generation.round import repair_allowed_after_close
    config = dict(quality=dict(repair_after_admission_close=option))
    assert repair_allowed_after_close(closed, stopped, config) is expected


def test_admission_event_closes_without_being_an_operator_stop(round_setup, tmp_path):
    from taskpilot.generation.round import run
    x = round_setup; config = configure_round(x)
    config['selection_seed'] = 17
    root = tmp_path/'admission-closed'
    for name in ['pipeline/candidates', 'logs', 'rollouts', 'evaluations']:
        (root/name).mkdir(parents=True, exist_ok=True)
    admission = asyncio.Event(); admission.set()
    result = asyncio.run(run(config, output=root/'pipeline', transport=x['transport'],
                             validator=x['validator'], admission_event=admission))
    assert result['initial_tasks'] == 0
    assert result['window']['final_inflight'] == 0
    assert result['target_met'] is False


def test_explicit_option_dispatches_inflight_repair_after_admission_event(round_setup, monkeypatch):
    from taskpilot.generation import round as round_module
    x = round_setup; config = configure_round(x)
    config['quality']['repair_after_admission_close'] = True
    x['run_path'].write_bytes(encoded(config))
    x['controls']['successes'] = {1: 4}
    transport, _ = review_transport(x, verdicts={('pre_review', 1): 'defect'})
    repairs = []
    original_review = quality.QualityGate.review
    admission = asyncio.Event()

    async def review(self, folder, task_path, stage, statement, **kwargs):
        if stage == 'pre_review':
            admission.set()
        return await original_review(self, folder, task_path, stage, statement, **kwargs)

    async def replay(self, folder, task_path, report, *args, **kwargs):
        return dict(status='complete', decision='repairable', gold_failed=False,
                    solver_failed=False, supported_test_gap=True,
                    counterexample_tests=[report['counterexample']['test_file']+'::test_case'])

    async def repair(*args, **kwargs):
        repairs.append(args)
        raise RuntimeError('repair dispatched')

    monkeypatch.setattr(quality.QualityGate, 'review', review)
    monkeypatch.setattr(quality.QualityGate, 'replay', replay)
    monkeypatch.setattr(round_module.data_pipeline.IssueFirstPipeline, 'repair', repair)
    round_module.prepare(x['gen_path'], x['run_path'], x['output'], selection_seed=17)
    result = asyncio.run(asyncio.wait_for(round_module.run(
        x['gen_path'], x['run_path'], x['output'], transport=transport,
        validator=x['validator'], admission_event=admission), timeout=20))
    assert repairs, result['results']
    assert result['results'][0]['state'] != 'target_closed'


@pytest.mark.parametrize('boundary', ['operator_stop', 'target_reached'])
def test_pending_pre_review_cannot_start_repair_after_admission_closes(round_setup, monkeypatch, boundary):
    from taskpilot.generation import round as round_module
    x = round_setup; config = configure_round(x)
    maximum = 2 if boundary == 'target_reached' else 1
    config['execution'].update(max_inflight_tasks=maximum, max_teacher_episodes=maximum)
    x['run_path'].write_bytes(encoded(config))
    gen = json.loads(x['gen_path'].read_text())
    gen['execution'].update(max_inflight_tasks=maximum, max_teacher_episodes=maximum)
    x['gen_path'].write_bytes(encoded(gen))
    x['controls']['successes'] = {1:4}
    transport, _ = review_transport(x)
    repairs = []
    original_review, original_write = quality.QualityGate.review, round_module.write

    async def scenario():
        waiting, release, stop = asyncio.Event(), asyncio.Event(), asyncio.Event()
        blocked_suffix = '0002' if boundary == 'target_reached' else '0001'
        async def review(self, folder, task_path, stage, statement, **kwargs):
            package = load_task_package(Path(folder)/'bundle', task_path)
            if stage == 'pre_review' and package.task['task_id'].endswith(blocked_suffix):
                waiting.set()
                await release.wait()
                return dict(decision='repairable'), {}
            if stage == 'pre_review':
                await waiting.wait()
            return await original_review(self, folder, task_path, stage, statement, **kwargs)
        async def repair(*args, **kwargs):
            repairs.append(args)
            raise AssertionError('Repair must not dispatch after admission closes')
        def write(root, name, raw):
            result = original_write(root, name, raw)
            if boundary == 'target_reached' and Path(root) == x['output'] and name.startswith('selected/'):
                release.set()
            return result
        monkeypatch.setattr(quality.QualityGate, 'review', review)
        monkeypatch.setattr(round_module.data_pipeline.IssueFirstPipeline, 'repair', repair)
        monkeypatch.setattr(round_module, 'write', write)
        round_module.prepare(x['gen_path'], x['run_path'], x['output'], selection_seed=17)
        async def stop_while_review_pending():
            await waiting.wait()
            stop.set()
            release.set()
        stopper = asyncio.create_task(stop_while_review_pending()) if boundary == 'operator_stop' else None
        try:
            return await asyncio.wait_for(round_module.run(x['gen_path'], x['run_path'], x['output'],
                transport=transport, validator=x['validator'], stop_event=stop), timeout=20)
        finally:
            if stopper is not None:
                await stopper
    result = asyncio.run(scenario())
    blocked = next(r for r in result['results'] if r['task_id'].endswith('0002' if boundary == 'target_reached' else '0001'))
    assert blocked['state'] == 'target_closed' and blocked['error'] is None
    assert len(blocked['revisions']) == 1 and blocked['revisions'][0]['quality_repairs'] == 0
    assert not repairs and result['quality_repair_calls'] == result['refinement_calls'] == 0
    assert result['rollouts_dispatched'] == (8 if boundary == 'target_reached' else 0)
    assert result['target_met'] is (boundary == 'target_reached')
    assert result['window']['final_inflight'] == result['teacher_admission']['active'] == 0
