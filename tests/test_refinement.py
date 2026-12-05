"""Revision isolation, complete feedback, real Git boundaries and round budgets."""

import asyncio
import base64
from copy import deepcopy
import hashlib
import importlib.util
import json
from pathlib import Path
import shlex
import shutil
import subprocess

import pytest

from test_generation import author, make_config, git, simulate_pre39_pathlib, legacy_prompt
from test_calibration import failure_evidence, timeout_evidence
from taskpilot.adapters.interfaces import AdapterError, RolloutResult
from taskpilot.contracts import ContractError, load_task_package, solver_row
from taskpilot.generation.environments import encoded, prepare_pool
from taskpilot.generation.exporter import collect
from taskpilot.generation import refinement
from taskpilot.generation.round import prepare, run
from taskpilot.lifecycle import ErrorKind


async def run_stopped(*args, after, images=None, **kwargs):
    """An operator stop for finite failure fixtures, never a production budget."""
    from taskpilot.adapters.task_images import ImageTasks
    stop = asyncio.Event()
    delegate = images if images is not None else ImageTasks([])
    class Images:
        completed = 0
        async def retain(self, *values):return await delegate.retain(*values)
        async def release(self, *values):
            try:return await delegate.release(*values)
            finally:
                self.completed += 1
                if self.completed >= after:stop.set()
    return await run(*args, images=Images(), stop_event=stop, **kwargs)


@pytest.fixture
def round_setup(author, tmp_path, monkeypatch):
    repo, out, params = author
    gen_path = make_config(tmp_path, params)
    gen = json.loads(gen_path.read_text())
    module_path = Path(__file__).parents[1] / 'scripts/build_offline_example.py'
    spec = importlib.util.spec_from_file_location('round_inputs', module_path)
    builder = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(builder)
    fixture = builder.build(tmp_path / 'inputs')
    config = json.loads((fixture/'dataset/calibration/effective-config.json').read_text())
    config['run_id'] = gen['run_id']
    environment_path = Path(gen['environment_ref']['path'])
    environment = json.loads(environment_path.read_text())
    index_path = environment_path.parent.parent / 'environment-index.json'
    env_ref = dict(environment_id=environment['environment_id'], revision=environment['revision'],
                   path=environment_path.relative_to(index_path.parent).as_posix(), sha256=gen['environment_ref']['sha256'])
    index_path.write_bytes(encoded(dict(schema_version=1, environments=[env_ref])))
    artifact = lambda p: dict(path=str(p), sha256=hashlib.sha256(p.read_bytes()).hexdigest())
    config['inputs']['environment_index'] = artifact(index_path)
    refine_prompt = legacy_prompt(tmp_path, 'refinement')
    config['generation'].update({k: gen['generation'][k] for k in ('model_name', 'endpoint', 'request_model', 'sampling', 'max_tokens', 'timeout_seconds')})
    config['generation']['prompts'] = dict(initial=gen['generation']['prompt_ref'], policy_refinement=artifact(refine_prompt))
    config['execution'].update(max_inflight_tasks=2, grading_endpoint=gen['validation']['endpoint'])
    config['calibration'].update(N=8, seeds=list(range(42, 50)))
    config['refinement']['max_revisions'] = 4
    config['admission']['target_task_count'] = 1
    gen_path.write_bytes(encoded(gen))
    run_path = tmp_path / 'run.json'
    run_path.write_bytes(encoded(config))
    output = tmp_path / 'round'
    exported = collect(params)
    calls, validations, runtime_instances = [], [], []
    controls = dict(successes={1: 0, 2: 4}, fault=None)

    class Runtime:
        def __init__(self):
            self.starts = self.closes = 0
            self.requests = []
            runtime_instances.append(self)
        def start(self): self.starts += 1
        def close(self): self.closes += 1
        def ensure_ready(self): pass
        async def rollout(self, request):
            self.requests.append(request)
            await asyncio.sleep(.001)
            if controls['fault'] == 'rollout':
                raise AdapterError(ErrorKind.INFRA_ERROR, 'offline_fault', 'Fault', request_id=request.request_id)
            folder = output/'rollouts'/request.attempt_id
            folder.mkdir(parents=True)
            messages = [dict(role='system', content='fixed solver'), dict(role='user', content=request.solver_input['prompt']),
                        dict(role='assistant', content='Reasoning ' + 'full evidence '*200),
                        dict(role='tool', content='Result ' + 'full output '*200), dict(role='assistant', content='Done')]
            reason = controls.get('end_reasons', {}).get((request.solver_input['task']['revision'], request.seed), 'final')
            trace = dict(results=[dict(task_id=request.attempt_id, end_reason=reason, metadata=dict(messages=messages))])
            (folder/'trace.json').write_bytes(encoded(trace))
            (folder/'solver.patch').write_text('fake patch\n')
            return RolloutResult(folder/'trace.json', folder/'solver.patch', reason, None)

    class Grader:
        def __init__(self, *args, **kwargs): self.root = args[0]
        async def grade(self, request):
            if controls['fault'] == 'grading_protocol':
                raise AdapterError(ErrorKind.PROTOCOL_FAILURE, 'test_execution', 'Pytest exited 4', request_id=request.request_id)
            revision = request.grading['task_revision']
            seed = int(request.attempt_id.split('-s')[-1].split('-')[0])
            if controls['fault'] in {'grading_solver', 'grading_timeout'} and seed == 49:
                evidence = (timeout_evidence(request, self.root) if controls['fault'] == 'grading_timeout'
                            else failure_evidence(request, output))
                raise AdapterError(ErrorKind.TASK_FAILURE, evidence['code'], evidence['message'],
                                   request_id=request.request_id, evidence=evidence)
            success = seed - 42 < controls['successes'].get(revision, 0)
            return dict(schema_version=1, request_id=request.request_id, attempt_id=request.attempt_id,
                task_id=request.grading['task_id'], task_revision=revision, grading_id=request.grading['resource_id'],
                grading_revision=request.grading['revision'], patch_sha256=request.patch['sha256'], success=success,
                tests=[dict(test_id=t, outcome='pass' if success or t in request.grading['p2p_tests'] else 'fail')
                       for t in request.grading['f2p_tests'] + request.grading['p2p_tests']], logs=[])

    monkeypatch.setattr('taskpilot.adapters.http_grader.HTTPGrader', Grader)
    monkeypatch.setattr('taskpilot.generation.round.make_runtime', lambda config, output: Runtime())

    async def transport(config, body, identity):
        calls.append((identity, deepcopy(body)))
        await asyncio.sleep(.001)
        refined = 'docker_volumes' in body['tasks'][0]
        if refined and controls['fault'] == 'refine':
            raise RuntimeError('Ambiguous transport failure; no resend')
        files = exported
        if refined:
            inputs = Path(body['tasks'][0]['docker_volumes'][0].split(':/taskpilot-input:ro')[0])
            task = json.loads((inputs/'parent/task.json').read_text())
            gold = json.loads((inputs/'parent'/task['gold_patch_ref']['path']).read_text())
            grading = json.loads((inputs/'parent'/task['grading_ref']['path']).read_text())
            candidate = json.loads((inputs/'parent/generation/candidate.json').read_text())
            candidate['rationale'] = 'Clarify value behavior based on failed trajectories; retain tests.'
            raw_files = {'problem_statement.md': b'Expose value two with precise behavior.\n',
                         'candidate.json': encoded(candidate),
                         'implementation.patch': (inputs/'parent'/gold['patch']['path']).read_bytes(),
                         'hidden-tests.patch': (inputs/'parent'/grading['hidden_test_patch']['path']).read_bytes()}
            files = dict(export_version=1, status='exported', files=[dict(name=name,
                content_b64=base64.b64encode(raw).decode(), sha256=hashlib.sha256(raw).hexdigest())
                for name, raw in raw_files.items()])
        final = 'Summary\n{"status":"ready_for_export"}'
        if refined and controls['fault'] == 'unable':
            final = '{"status":"unable_to_complete","reason":"No compliant rewrite"}'
        return dict(results=[dict(task_id=identity, success=True, completed=True, partial=False,
            metadata=dict(last_model_response=dict(content=final),
                          patch_export=dict(passed=True, status='passed', output=json.dumps(files))))])

    async def validator(folder, task_path):
        package = load_task_package(folder/'bundle', task_path)
        if 'hidden_test_files' in package.grading and 'authored_tests' not in package.grading:
            from types import SimpleNamespace
            from taskpilot.validation.executable import ExecutableValidator
            from taskpilot.generation.quality_repair import _hidden
            grading = package.grading
            candidate = json.loads((folder/'bundle/generation/candidate.json').read_text())
            tests = [test for item in candidate['requirements_coverage'] for test in item['tests']]
            contents = _hidden((folder/'bundle'/grading['hidden_test_patch']['path']).read_bytes(), grading['hidden_test_files'])
            import re
            tests = sorted(set(tests) | {name+'::'+test for name, raw in contents.items()
                for test in re.findall(r'^def (test_\w+)\(', raw.decode(), re.M)})
            baseline = {t:'pass' for t in grading['p2p_tests']} | {t:'fail' for t in tests}
            gold_results = {t:'pass' for t in baseline}
            grader = SimpleNamespace(root=folder/'bundle', package=package, task_path=task_path)
            executable = ExecutableValidator(grader)
            finalized = executable.classify(baseline, gold_results)
            jobs = {mode:dict(report=dict(tests=[dict(test_id=t,outcome=v) for t,v in values.items()], logs=[]))
                    for mode,values in [('baseline',baseline),('gold',gold_results)]}
            sha = hashlib.sha256((folder/'bundle'/package.task['grading_ref']['path']).read_bytes()).hexdigest()
            executable.finalize(finalized, jobs, sha)
            package = grader.package
        task = package.task
        validations.append((task['task_id'], task['revision']))
        identities = {kind: sha for kind, _, _, sha in package.identities}
        valid = not (controls['fault'] == 'validation' and task['revision'] > 1)
        record = dict(schema_version=1, task_id=task['task_id'], task_revision=task['revision'],
            task_sha256=hashlib.sha256((folder/'bundle'/task_path).read_bytes()).hexdigest(),
            environment_sha256=identities['environment'], gold_sha256=identities['gold'], grading_sha256=identities['grading'],
            valid=valid, baseline=dict(f2p_failed=package.grading['f2p_tests'], p2p_passed=package.grading['p2p_tests']),
            gold=dict(f2p_passed=package.grading['f2p_tests'], p2p_passed=package.grading['p2p_tests']), logs=[],
            error=None if valid else dict(kind='invalid_task', code='offline_invalid', message='Invalid'))
        return record, dict(manual_review_required=['ignored historical annotation'])

    def execute(initial=1):
        # The old tests used the initial budget to exercise a single chain.
        # Keep that fixture finite using an explicit operator stop and W=1.
        for path in (gen_path, run_path):
            settings = json.loads(path.read_text())
            settings['execution']['max_inflight_tasks'] = min(initial, settings['execution']['max_inflight_tasks'])
            path.write_bytes(encoded(settings))
        prepare(gen_path, run_path, output, selection_seed=17)
        return asyncio.run(run_stopped(gen_path, run_path, output, after=initial, transport=transport, validator=validator))
    return locals()


def test_derived_configuration_runs_initial_refine_and_admission_without_profile(round_setup):
    from taskpilot.generation.config import generation_from_run
    x = round_setup
    config = json.loads(x['run_path'].read_text())
    config['generation'].update(max_time_seconds=321, max_turns=19)
    x['run_path'].write_bytes(encoded(config))
    generation = generation_from_run(config)
    assert 'environment_ref' not in generation
    x['gen_path'].write_bytes(encoded(generation))
    result = x['execute']()
    assert result['target_met'] and result['refinement_calls'] == 1
    assert result['rollouts_dispatched'] == 16
    for _, body in x['calls']:
        assert body['max_time_seconds'] == 321 and body['max_turns'] == 19
    context_files = sorted(p.relative_to(x['output'] / 'context').as_posix()
                           for p in (x['output'] / 'context').rglob('*') if p.is_file())
    assert context_files == ['calibration-context.json', 'run-config.json']
    assert not list(x['output'].rglob('profile.json'))
    for path in x['output'].rglob('attempt.json'):
        attempt = json.loads(path.read_text())
        assert 'profile_sha256' not in attempt
        assert attempt['run_config_sha256']


def test_refine_new_revision_has_fresh_identity_and_full_trajectories(round_setup):
    x = round_setup; result = x['execute']()
    assert result['target_met'] and len(result['selected']) == 1 and result['refinement_calls'] == 1, result['results']
    assert result['admitted'] and not result['published']
    assert x['validations'] == [('fixture-generation-task-0001', 1), ('fixture-generation-task-0001', 2)]
    runtime = x['runtime_instances'][0]
    assert runtime.starts == runtime.closes == 1 and len(runtime.requests) == 16
    assert len({r.attempt_id for r in runtime.requests}) == 16
    assert all('docker_volumes' not in solver_row(load_task_package(Path(r['bundle_root']), r['task_path']))['task'] for r in result['selected'])
    selected = result['selected'][0]
    new = load_task_package(Path(selected['bundle_root']), selected['task_path'])
    old_root = x['output']/'candidates'/selected['task_id']/'initial/bundle'
    old = load_task_package(old_root, f"tasks/{selected['task_id']}/r1.json")
    assert new.task['parent_revision'] == 1 and new.environment == old.environment
    assert new.gold['patch'] == old.gold['patch'] and new.grading['hidden_test_patch'] == old.grading['hidden_test_patch']
    assert new.grading['f2p_tests'] == old.grading['f2p_tests'] and new.grading['task_revision'] == 2
    assert 'authored_tests' in new.grading
    assert (Path(selected['bundle_root'])/'refinement/changes.json').is_file()
    inputs = x['output']/'candidates'/selected['task_id']/'refinement/from-r1/input'
    feedback = json.loads((inputs/'feedback.json').read_text())
    assert feedback['calibration']['successes'] == 0 and len(feedback['attempts']) == 8
    assert feedback['target']['direction'] == 'below_target' and len(feedback['representatives']) == 1
    for row in feedback['attempts']:
        trace = json.loads((inputs/row['trace_path'].removeprefix('/taskpilot-input/')).read_text())
        messages = [json.loads(line)['message'] for line in (inputs/row['messages_path'].removeprefix('/taskpilot-input/')).read_text().splitlines()]
        assert messages == trace['results'][0]['metadata']['messages']
    teacher = x['calls'][1][1]['tasks'][0]
    embedded_feedback = json.loads(teacher['prompt'].split('CALIBRATION_FEEDBACK_JSON\n', 1)[1])
    assert embedded_feedback == {key: value for key, value in feedback.items() if key != 'representatives'}
    assert teacher['docker_volumes'] == [str(inputs)+':/taskpilot-input:ro']
    export = teacher['patch_export']
    parameters = json.loads(export['stdin_data'])['parameters']
    assert parameters['input_directory'] == '/taskpilot-input' and parameters['require_readonly_mount']
    assert max(len(arg.encode()) for arg in shlex.split(export['command'])) < 4096


@pytest.mark.parametrize('fault', ['refine', 'unable', 'validation', 'rollout', 'grading_protocol'])
def test_failed_calls_and_incomplete_grading_do_not_retry_or_repair(round_setup, fault):
    x = round_setup; x['controls']['fault'] = fault
    result = x['execute']()
    assert not result['target_met'] and not result['selected']
    assert not result['admitted'] and not result['published']
    assert result['automatic_retries'] == result['automatic_fault_investigations'] == 0
    assert len(x['calls']) == (1 if fault in {'rollout', 'grading_protocol'} else 2)
    assert result['window']['final_inflight'] == 0
    if fault in {'rollout', 'grading_protocol'}:
        assert result['results'][0]['state'] == 'incomplete'


@pytest.mark.parametrize('fault', ['grading_solver', 'grading_timeout'])
def test_attributed_solver_failure_keeps_full_denominator_and_refines(round_setup, fault):
    x = round_setup
    x['controls'].update(fault=fault, successes={1: 8, 2: 4})
    result = x['execute']()
    assert result['target_met'] and result['refinement_calls'] == 1, result['results']
    assert result['rollouts_dispatched'] == 16 and len(result['selected']) == 1
    summaries = [json.loads(p.read_text()) for p in x['output'].rglob('summary.json')
                 if '/calibration/' in str(p)]
    assert sorted((s['valid_attempts'], s['successes']) for s in summaries) == [(8, 4), (8, 7)]
    failures = list(x['output'].rglob('grading-failure.json'))
    assert len(failures) == 3  # Two committed receipts plus the teacher's read-only projection.
    feedback_path = (x['output'] / 'candidates' / result['selected'][0]['task_id'] /
                     'refinement/from-r1/input/feedback.json')
    inputs = feedback_path.parent
    feedback = json.loads(feedback_path.read_text())
    row = next(row for row in feedback['attempts'] if row['seed'] == 49)
    assert row['valid'] and not row['success'] and len(row['test_logs']) == (3 if fault == 'grading_timeout' else 2)
    score = json.loads((inputs / row['score_path'].removeprefix('/taskpilot-input/')).read_text())
    receipt = json.loads((inputs / score['grading_failure_path'].removeprefix('/taskpilot-input/')).read_text())
    from taskpilot.adapters.interfaces import solver_failure_artifact_keys
    for key in solver_failure_artifact_keys(receipt):
        ref = receipt['attribution'][key]
        path = inputs / ref['path'].removeprefix('/taskpilot-input/')
        assert hashlib.sha256(path.read_bytes()).hexdigest() == ref['sha256']


def test_four_revision_limit_and_rollout_counts(round_setup, monkeypatch):
    from taskpilot.contracts import runtime
    scans = []
    check = runtime.check_environment_index

    def scan(path):
        scans.append(path)
        return check(path)

    monkeypatch.setattr(runtime, 'check_environment_index', scan)
    x = round_setup; x['controls']['successes'] = {}
    result = x['execute']()
    assert result['refinement_calls'] == 3 and result['rollouts_dispatched'] == 32
    assert len(result['results'][0]['revisions']) == 4
    assert result['results'][0]['state'] == 'refinement_budget_exhausted'
    assert len({r.attempt_id for r in x['runtime_instances'][0].requests}) == 32
    # Startup and revisions check selected artifacts, never the entire pool.
    assert len(scans) == 0
    contexts = list(x['output'].rglob('calibration-context.json'))
    links = list(x['output'].rglob('calibration-context-ref.json'))
    assert contexts == [x['output'] / 'context/calibration-context.json']
    assert len(links) == 4
    refs = [json.loads(path.read_text()) for path in links]
    assert all(ref == refs[0] and ref['scope'] == 'run' for ref in refs)
    assert not (x['output'] / 'context/checkpoint.json').exists()
    assert 'checkpoint_ref' not in json.loads(contexts[0].read_text())
    frozen = json.loads((x['output'] / 'context/run-config.json').read_text())
    assert frozen['inputs']['checkpoint'] == x['runtime_instances'][0].requests[0].checkpoint
    assert all('checkpoint_sha256' not in json.loads(path.read_text())
               for path in x['output'].rglob('attempt.json'))
    assert not list((x['output'] / 'candidates').rglob('context'))


def test_shared_context_and_summaries_remain_readable_after_run_move(round_setup, tmp_path):
    from taskpilot.contracts.dataset import check_calibration_summary, load_calibration_context
    x = round_setup
    result = x['execute']()
    selected = result['selected'][0]
    bundle_relative = Path(selected['bundle_root']).relative_to(x['output'])
    moved = tmp_path / 'moved-run'
    shutil.move(x['output'], moved)
    bundle = moved / bundle_relative
    context = load_calibration_context(bundle)
    assert context.root == moved and context.reference['scope'] == 'run'
    summary = check_calibration_summary(bundle, f"calibration/{selected['task_id']}/summary.json")
    assert summary['admission'] == 'admitted' and summary['context_ref'] == context.reference


@pytest.mark.parametrize('fault', ['context_hash', 'config_artifact', 'link_mismatch', 'missing_context', 'path_escape', 'symlink_escape'])
def test_shared_context_rejects_invalid_references_and_archives(round_setup, tmp_path, fault):
    from taskpilot.contracts.dataset import check_calibration_summary, load_calibration_context
    x = round_setup
    result = x['execute']()
    selected = result['selected'][0]
    bundle = Path(selected['bundle_root'])
    manifest = x['output'] / 'context/calibration-context.json'
    link = bundle / 'calibration-context-ref.json'
    if fault == 'context_hash':
        manifest.write_bytes(manifest.read_bytes() + b'\n')
    elif fault == 'config_artifact':
        context = load_calibration_context(bundle)
        config = x['output'] / context.document['run_config_ref']['path']
        config.write_bytes(config.read_bytes() + b'\n')
    elif fault in {'link_mismatch', 'path_escape'}:
        ref = json.loads(link.read_text())
        ref['sha256'] = '0' * 64
        if fault == 'path_escape':
            ref['path'] = '../context/calibration-context.json'
        link.write_bytes(encoded(ref))
    elif fault == 'missing_context':
        manifest.unlink()
    else:
        outside = tmp_path / 'outside-context.json'
        shutil.move(manifest, outside)
        manifest.symlink_to(outside)
    with pytest.raises(ContractError):
        check_calibration_summary(bundle, f"calibration/{selected['task_id']}/summary.json")


def test_cached_context_cannot_be_attached_outside_its_run(round_setup, tmp_path):
    from taskpilot.calibration import CalibrationRunner
    from taskpilot.contracts.dataset import load_calibration_context
    x = round_setup
    result = x['execute']()
    selected = result['selected'][0]
    source = Path(selected['bundle_root'])
    context = load_calibration_context(source)
    outside = tmp_path / 'unrelated-bundle'
    shutil.copytree(source, outside)
    shutil.rmtree(outside / 'calibration')
    with pytest.raises(ContractError, match='所属 run'):
        CalibrationRunner(outside, selected['task_path'], context.config, None, None, context=context)


def test_with_replacement_target_close_and_surplus_keep_unique_task_ids(round_setup):
    x = round_setup; x['controls']['successes'] = {1: 4}
    result = x['execute'](initial=3)
    assert result['initial_tasks'] == 2 and len(result['selected']) == len(result['surplus']) == 1
    assert result['refinement_calls'] == 0 and result['window']['peak'] == 2
    assert len({d['environment_ref']['environment_id'] for d in result['selection']['draws']}) == 1
    assert result['selected'][0]['task_id'] != result['surplus'][0]['task_id']


def test_one_initial_chain_can_still_refine_without_cumulative_limits(round_setup):
    x = round_setup
    result = x['execute']()
    assert result['initial_tasks'] == 1 and result['generation_calls'] == 2
    assert result['refinement_calls'] == 1 and result['target_met']
    assert result['rollouts_dispatched'] == 16


def test_round_clock_does_not_stop_refinement_or_split_N(round_setup, monkeypatch):
    from types import SimpleNamespace
    from itertools import count
    import time
    import taskpilot.generation.round as module
    ticks = count(0, 300000)
    monkeypatch.setattr(module, 'time', SimpleNamespace(monotonic=lambda: next(ticks), time=time.time))
    x = round_setup
    result = x['execute']()
    assert result['elapsed_seconds'] > 259200
    assert result['target_met'] and result['refinement_calls'] == 1
    assert result['rollouts_dispatched'] == 16
    assert all(r['calibration']['valid_attempts'] == 8 for r in result['results'][0]['revisions'])


def test_pool_projects_all_sources_without_benchmark_answers(tmp_path):
    dataset = tmp_path/'dataset'; (dataset/'selected').mkdir(parents=True)
    rows = [dict(instance_id='org__repo-'+str(i), image_ref='registry/image@sha256:'+'1'*64, docker_init_command='true',
            official=dict(repo='org/repo', base_commit='1'*40, PASS_TO_PASS=['tests/test_old.py::test_old'],
                          problem_statement='SECRET_ORIGINAL_ISSUE', patch='SECRET_ORIGINAL_PATCH')) for i in range(3)]
    (dataset/'selected/manifest.json').write_bytes(encoded(dict(selection_status='selected', tasks=rows)))
    ref = prepare_pool(dataset, tmp_path/'pool', 'pool-test')
    from taskpilot.contracts.runtime import check_environment_index
    index = check_environment_index(Path(ref['path']))
    assert len(index['environments']) == 3
    text = ''.join(p.read_text() for p in (tmp_path/'pool').rglob('*.json'))
    assert 'SECRET_ORIGINAL' not in text


def test_new_round_prepare_checks_shared_pool_freshness_before_binding(round_setup, monkeypatch):
    from taskpilot.generation import shared_pool
    x = round_setup
    config = json.loads(x['run_path'].read_text())
    pool_path = Path(config['inputs']['environment_index']['path'])
    (pool_path.parent / 'pool-build.json').write_bytes(encoded(dict(inputs=dict(dataset='source-dataset'))))
    calls = []

    def refresh(dataset, cache):
        calls.append((dataset, cache))
        return dict(path='/new/pool/environment-index.json', sha256='a' * 64)

    monkeypatch.setattr(shared_pool, 'ensure_pool', refresh)
    with pytest.raises(ContractError, match='Shared pool inputs changed'):
        prepare(x['gen_path'], x['run_path'], x['output'].parent / 'new-round', selection_seed=42)
    assert calls == [('source-dataset', pool_path.parent.parent)]


def test_empty_p2p_stays_in_random_pool_and_is_discarded_without_replacement(round_setup):
    x = round_setup
    config = json.loads(x['run_path'].read_text())
    index_path = Path(config['inputs']['environment_index']['path'])
    index = json.loads(index_path.read_text())
    source = dict(source_count=2, sampling='uniform_with_replacement', source_instance_ids=['valid', 'empty'],
        sampling_records=[dict(source_instance_id='valid', environment_ref=index['environments'][0], preparation_error=None),
                          dict(source_instance_id='empty', environment_ref=None, preparation_error='Empty P2P')])
    (index_path.parent/'pool-source.json').write_bytes(encoded(source))
    for path in (x['gen_path'], x['run_path']):
        cfg = json.loads(path.read_text()); cfg['execution']['max_inflight_tasks'] = 1
        path.write_bytes(encoded(cfg))
    prepare(x['gen_path'], x['run_path'], x['output'], selection_seed=0)
    result = asyncio.run(run_stopped(x['gen_path'], x['run_path'], x['output'], after=1, transport=x['transport'], validator=x['validator']))
    assert result['selection']['pool_count'] == 2
    assert result['selection']['draws'][0]['source_instance_id'] == 'empty'
    assert result['initial_tasks'] == 1 and result['generation_calls'] == 0 and not x['calls']
    assert result['results'][0]['state'] == 'discarded' and not result['selected']


def test_wildcard_source_scope_cannot_modify_existing_tests_or_dependencies(author):
    repo, output, params = author
    params['allowed_implementation_roots'] = ['*']
    assert collect(params)['status'] == 'exported'
    c = json.loads((output/'candidate.json').read_text())
    c['implementation_files'].append('tests/test_existing.py')
    (repo/'tests/test_existing.py').write_text('changed')
    (output/'candidate.json').write_bytes(encoded(c))
    with pytest.raises(ValueError, match='allowed roots'): collect(params)


@pytest.fixture(autouse=True)
def offline_task_images(monkeypatch):
    from taskpilot.adapters.task_images import ImageTasks
    monkeypatch.setattr(ImageTasks, 'request', lambda *args: {})


def test_image_cleanup_failure_does_not_close_admission_or_replace_teacher_error(round_setup):
    from taskpilot.adapters.task_images import ImageError
    x=round_setup
    x['controls']['successes']={1:4}
    for path in (x['gen_path'],x['run_path']):
        settings=json.loads(path.read_text());settings['execution']['max_inflight_tasks']=1
        path.write_bytes(encoded(settings))
    class Images:
        def __init__(self):self.retained=[];self.released=[]
        async def retain(self,owner,ref):self.retained.append(owner)
        async def release(self,owner):
            self.released.append(owner)
            if owner.endswith('0001'):raise ImageError('HTTP Error 409: container cleanup pending')
    async def transport(config,body,identity):
        if identity.endswith('0001'):raise TimeoutError('original teacher timeout')
        return await x['transport'](config,body,identity)
    images=Images()
    prepare(x['gen_path'],x['run_path'],x['output'],selection_seed=17)
    result=asyncio.run(run(x['gen_path'],x['run_path'],x['output'],transport=transport,
                          validator=x['validator'],images=images))
    assert result['target_met'] and len(result['selected'])==1
    assert result['initial_tasks']==2 and not result['terminal_persistence_failures']
    assert len(images.retained)==len(images.released)==2
    record=json.loads((x['output']/'candidates'/images.retained[0]/'result.json').read_text())
    assert record['state']=='discarded' and 'original teacher timeout' in record['error']['message']
    assert '409' in record['image_cleanup']['errors'][0]


def test_image_cleanup_failure_keeps_successful_admission(round_setup):
    from taskpilot.adapters.task_images import ImageError
    x=round_setup;x['controls']['successes']={1:4}
    class Images:
        async def retain(self,*args):pass
        async def release(self,*args):raise ImageError('HTTP Error 409: still has containers')
    prepare(x['gen_path'],x['run_path'],x['output'],selection_seed=17)
    result=asyncio.run(run(x['gen_path'],x['run_path'],x['output'],transport=x['transport'],
                          validator=x['validator'],images=Images()))
    assert result['target_met'] and not result['terminal_persistence_failures']
    accepted=result['selected'][0]
    record=json.loads((x['output']/'candidates'/accepted['task_id']/'result.json').read_text())
    assert record['state']=='target_met' and record['error'] is None
    assert '409' in record['image_cleanup']['errors'][0]


def test_busy_image_release_does_not_close_round_after_teacher_timeout(round_setup,monkeypatch):
    from taskpilot.adapters.task_images import ImageTasks,TaskImages
    from test_task_images import Docker
    x=round_setup
    x['controls']['successes']={1:4}
    for path in (x['gen_path'],x['run_path']):
        settings=json.loads(path.read_text());settings['execution']['max_inflight_tasks']=1
        path.write_bytes(encoded(settings))
    docker=Docker()
    store=TaskImages(docker=docker,prefix='',floor=0)
    monkeypatch.setattr(ImageTasks,'request',lambda self,endpoint,action,ref,owner:getattr(store,action)(ref,owner))
    images=ImageTasks(['http://local-test'])
    held=[]
    async def transport(config,body,identity):
        if not held:
            ref=body['tasks'][0]['docker_image']
            context=store.using([ref]);context.__enter__()
            held.append((context,store.entries[ref]))
            raise TimeoutError('teacher HTTP response timed out; backend still executing')
        return await x['transport'](config,body,identity)
    prepare(x['gen_path'],x['run_path'],x['output'],selection_seed=17)
    try:
        result=asyncio.run(run(x['gen_path'],x['run_path'],x['output'],transport=transport,
                               validator=x['validator'],images=images))
        assert result['target_met'] and len(result['selected'])==1
        assert result['initial_tasks']==2 and not result['terminal_persistence_failures']
        first=next((x['output']/'candidates').glob('*0001'))
        record=json.loads((first/'result.json').read_text())
        assert record['state']=='discarded' and record['error']['phase']=='generation'
        assert record['error'].get('code')!='image_cleanup_unconfirmed'
        assert not docker.removed and held[0][1].pending_release
    finally:
        for context,entry in held:
            context.__exit__(None,None,None)
            if entry.deleting is not None:entry.deleting.result(5)
    assert store.status()=={} and len(docker.removed)==1


def test_ramp_target_grows_linearly_and_more_slowly_on_teacher_failure():
    from taskpilot.generation import round as round_module
    grow = round_module.ramp_target
    # 干净 tick 也只增加固定小步长，窗口较大时不会重新转为翻倍。
    assert grow(10, 300, 0) == 40
    assert grow(128, 300, 0) == 158
    assert grow(280, 300, 0) == 300
    assert grow(200, 200, 0) == 200
    assert grow(32, 4, 0) == 4
    # 有教师故障时，步长进一步缩小。
    assert grow(10, 300, 1) == 20
    assert grow(64, 200, 7) == 74
    assert grow(200 - 1, 200, 3) == 200
    # 窗口单调不减：任何观测下都不会收窄，因此在途链永不被 ramp 打断
    for target in (32, 64, 128, 200):
        for overloads in (0, 1, 9):
            assert grow(target, 200, overloads) >= target


def test_teacher_overload_counts_only_generation_stage_failures():
    from taskpilot.generation.round import teacher_overload
    assert not teacher_overload(dict(error=None))
    # 非基础设施失败一律不计，即使发生在生成阶段
    assert not teacher_overload(dict(error=dict(kind='invalid_task', phase='generation')))
    # 源检查失败与并发无关（实测从 3 到 83 的并发下都照常发生），不参与加宽节奏
    assert not teacher_overload(dict(error=dict(kind='infra_error', phase='source_check',
                                                code='source_environment_error',
                                                source_check_ref=dict(path='/x/record.json', sha256='a' * 64))))
    # 验证与校准阶段的基础设施故障同样与 GLM 负载无关
    assert not teacher_overload(dict(error=dict(kind='infra_error', phase='validation')))
    assert not teacher_overload(dict(error=dict(kind='infra_error', phase='calibration')))
    # 死在教师生成调用中的故障按阶段计数，因此超时、503 和任何没见过的故障模式都自动计入
    assert teacher_overload(dict(error=dict(kind='infra_error', phase='generation',
                                            message='RuntimeError: APITimeoutError: Request timed out.')))
    assert teacher_overload(dict(error=dict(kind='infra_error', phase='generation',
                                            message='RuntimeError: Error code: 503 - upstream overloaded')))


class _WindowImages:
    def __init__(self): self.active = self.peak = 0
    async def retain(self, owner, ref):
        self.active += 1
        self.peak = max(self.peak, self.active)
        await asyncio.sleep(.001)
    async def release(self, owner): self.active -= 1


def _round_with_window(x, monkeypatch, *, window, ramp_initial, initial_tasks):
    from taskpilot.generation import round as round_module
    monkeypatch.setattr(round_module, 'RAMP_INITIAL_TASKS', ramp_initial)
    # tick 远大于本次运行，窗口在测试期间不会加宽，只考察开局填充宽度
    monkeypatch.setattr(round_module, 'RAMP_TICK_SECONDS', 3600.0)
    # 此处只验证窗口宽度；发射间隔由虚拟时钟测试覆盖。
    monkeypatch.setattr(round_module, 'RAMP_BATCH_SECONDS', 0.0)
    # 端到端 W 必须同时出现在生成配置和运行配置里
    gen = json.loads(x['gen_path'].read_text())
    gen['execution']['max_inflight_tasks'] = window
    x['gen_path'].write_bytes(encoded(gen))
    config = json.loads(x['run_path'].read_text())
    config['execution']['max_inflight_tasks'] = window
    x['run_path'].write_bytes(encoded(config))
    x['controls']['successes'] = {1: 4}
    images = _WindowImages()
    prepare(x['gen_path'], x['run_path'], x['output'], selection_seed=17)
    result = asyncio.run(run(x['gen_path'], x['run_path'], x['output'],
                             transport=x['transport'], validator=x['validator'], images=images))
    return result, images


def test_startup_ramp_holds_admission_below_the_window(round_setup, monkeypatch):
    x = round_setup
    result, images = _round_with_window(x, monkeypatch, window=4, ramp_initial=1, initial_tasks=4)
    assert images.peak == 1 and result['window']['peak'] == 1
    # 第一条链录取即达到 T，入口随之关闭，因此没有第二条链被发射
    assert result['initial_tasks'] == 1 and result['target_met']


def test_source_check_rejections_do_not_brake_the_ramp(round_setup, monkeypatch):
    """链全部死在源检查时，ramp 既不刹车也不停摆：名额立刻回收，target 照常加宽。"""
    from taskpilot.generation import round as round_module
    x = round_setup
    monkeypatch.setattr(round_module, 'RAMP_INITIAL_TASKS', 1)
    # tick 取 0：每次唤醒都调整，测试不依赖墙钟
    monkeypatch.setattr(round_module, 'RAMP_TICK_SECONDS', 0.0)
    monkeypatch.setattr(round_module, 'RAMP_BATCH_SECONDS', 0.0)

    async def rejected(endpoint, body):
        return dict(check_version=1, key=body['key'], status='rejected',
                    code='source_p2p_inventory_mismatch', duplicate_ids=[])
    monkeypatch.setattr('taskpilot.generation.source_check.check_remote', rejected)

    gen = json.loads(x['gen_path'].read_text()); gen['execution']['max_inflight_tasks'] = 4
    x['gen_path'].write_bytes(encoded(gen))
    config = json.loads(x['run_path'].read_text()); config['execution']['max_inflight_tasks'] = 4
    x['run_path'].write_bytes(encoded(config))
    x['controls']['successes'] = {1: 4}
    prepare(x['gen_path'], x['run_path'], x['output'], selection_seed=17)
    result = asyncio.run(run_stopped(x['gen_path'], x['run_path'], x['output'], after=6,
                             transport=x['transport'], validator=x['validator']))

    adjusts = [e for e in json.loads((x['output'] / 'round-metrics.json').read_text())['events']
               if e.get('stage') == 'ramp']
    # 源检查拒绝带 source_check_ref，不计入刹车信号，因此 target 单调加宽到 W
    assert adjusts and all(e['overloads'] == 0 for e in adjusts)
    assert [e['target'] for e in adjusts] == sorted(e['target'] for e in adjusts)
    assert adjusts[-1]['target'] == 4
    # 候选被逐个消耗，窗口没有停摆；全程没有发生任何教师调用
    assert result['initial_tasks'] >= 6 and not x['calls']
    assert not result['selected'] and not result['target_met']
    assert all(r['error']['kind'] == 'invalid_task' and 'source_check_ref' in r['error']
               for r in result['results'])


def test_generation_failure_records_its_phase_and_slows_the_ramp(round_setup, monkeypatch):
    """教师失败保留 phase 证据，并选用比干净 tick 更小的加宽步长。"""
    from taskpilot.generation import round as round_module
    x = round_setup
    monkeypatch.setattr(round_module, 'RAMP_INITIAL_TASKS', 1)
    monkeypatch.setattr(round_module, 'RAMP_TICK_SECONDS', 0.0)
    monkeypatch.setattr(round_module, 'RAMP_BATCH_SECONDS', 0.0)
    monkeypatch.setattr(round_module, 'RAMP_STEP_TASKS', 2)
    monkeypatch.setattr(round_module, 'RAMP_SLOW_STEP_TASKS', 1)
    gen = json.loads(x['gen_path'].read_text()); gen['execution']['max_inflight_tasks'] = 8
    x['gen_path'].write_bytes(encoded(gen))
    config = json.loads(x['run_path'].read_text()); config['execution']['max_inflight_tasks'] = 8
    x['run_path'].write_bytes(encoded(config))

    async def overloaded(config, body, identity):
        raise RuntimeError('Error code: 503 - upstream overloaded')
    prepare(x['gen_path'], x['run_path'], x['output'], selection_seed=17)
    result = asyncio.run(run_stopped(x['gen_path'], x['run_path'], x['output'], after=4,
                             transport=overloaded, validator=x['validator']))

    assert [r['error'] for r in result['results']] == [dict(kind='infra_error', phase='generation',
        message='RuntimeError: Error code: 503 - upstream overloaded')] * result['initial_tasks']
    adjusts = [e for e in json.loads((x['output'] / 'round-metrics.json').read_text())['events']
               if e.get('stage') == 'ramp']
    assert adjusts and all(e['overloads'] >= 1 for e in adjusts)
    assert adjusts[0]['target'] == 2  # 若误走干净分支则为 3。


def test_window_opens_at_once_when_ramp_is_disabled(round_setup, monkeypatch):
    x = round_setup
    result, images = _round_with_window(x, monkeypatch, window=4, ramp_initial=4, initial_tasks=4)
    assert images.peak == 4 and result['window']['peak'] == 4
    assert result['initial_tasks'] == 4


def test_slow_ramp_reaches_300_with_timed_single_task_batches(round_setup, monkeypatch):
    """Run the real controller for 45 virtual minutes, with all chains held active."""
    from types import SimpleNamespace
    from taskpilot.generation import round as module
    x = round_setup
    for path in (x['gen_path'], x['run_path']):
        settings = json.loads(path.read_text())
        settings['execution']['max_inflight_tasks'] = 300
        path.write_bytes(encoded(settings))
    clock, issued, widths = SimpleNamespace(now=0.0), [], []
    stop, release = asyncio.Event(), asyncio.Event()
    original_candidate = module.candidate

    def candidate(*args):
        issued.append(clock.now)
        return original_candidate(*args)

    async def sleep(seconds):
        clock.now += seconds
        await asyncio.sleep(0)

    async def wait(futures, *, return_when, timeout):
        futures = set(futures)
        widths.append(len(futures))
        await asyncio.sleep(0)
        if len(futures) == 300:
            assert timeout is None
            stop.set()
            release.set()
            return await asyncio.wait(futures, return_when=return_when)
        assert timeout is not None
        clock.now += timeout
        return set(), futures

    class Images:
        async def retain(self, owner, ref):
            await release.wait()
            raise RuntimeError('Offline fixture ended after reaching W')
        async def release(self, owner):
            pass

    monkeypatch.setattr(module, 'candidate', candidate)
    monkeypatch.setattr(module, 'time', SimpleNamespace(time=module.time.time, monotonic=lambda: clock.now))
    monkeypatch.setattr(module, 'asyncio', SimpleNamespace(create_task=asyncio.create_task,
        sleep=sleep, wait=wait, FIRST_COMPLETED=asyncio.FIRST_COMPLETED))
    prepare(x['gen_path'], x['run_path'], x['output'], selection_seed=17)
    result = asyncio.run(run(x['gen_path'], x['run_path'], x['output'], images=Images(),
        runtime=x['Runtime'](), stop_event=stop, transport=x['transport'], validator=x['validator']))
    metrics = json.loads((x['output'] / 'round-metrics.json').read_text())
    adjusts = [e for e in metrics['events'] if e['stage'] == 'ramp']
    assert widths[:2] == [30, 60] and max(widths) == 300
    assert [e['target'] for e in adjusts] == list(range(60, 301, 30))
    assert adjusts[0]['elapsed_seconds'] == 300
    assert adjusts[-1]['elapsed_seconds'] == 45 * 60
    assert issued[:30] == [i * 5 for i in range(30)]
    assert all(b - a >= 5 for a, b in zip(issued, issued[1:]))
    assert result['window'] == dict(max_inflight_tasks=300, peak=300, final_inflight=0)
    assert result['initial_tasks'] == 300 and not x['calls']
