"""Online feedback selection and author isolation, entirely offline."""
import asyncio
from copy import deepcopy
import hashlib
import json
from pathlib import Path

import pytest

from taskpilot import runner
from taskpilot.config import validate_run_semantics
from taskpilot.contracts import ContractError, validate_document
from taskpilot.generation import solver_feedback as sf
from taskpilot.generation.environments import encoded
from test_generation import author, offline_task_images
from test_refinement import round_setup, run_stopped
from round_fixtures import controller_round
from round_inputs import cli_args


pytestmark = pytest.mark.usefixtures('offline_only')


def configuration(**settings):
    return dict(inputs={'checkpoint': '/fixed/solver-step90'},
        execution={'solver_endpoint': 'http://solver', 'hermes_endpoint': 'http://hermes'},
        validation={'timeout_seconds': 240},
        calibration=dict(N=8, seeds=list(range(8)), sampling={'temperature': 1}, budget={'max_turns': 75}),
        admission=dict(iteration=1, success_counts=[2, 3, 4, 5], min_final_successes=1),
        solver_feedback=dict(enabled=True, tokenizer_path='/fixed/teacher', **settings))


def test_profile_digest_survives_sorted_native_config_roundtrip():
    config = configuration()
    config['runtime'] = dict(max_concurrency=2000, engines_per_node=2,
        external_solver={'path': '/fixed/manifest.json', 'sha256': 'a' * 64})
    frozen = json.loads(json.dumps(config, sort_keys=True))
    assert sf.profile(config) == sf.profile(frozen)
    assert sf.digest(sf.profile(config)) == sf.digest(sf.profile(frozen))
    changed = deepcopy(frozen)
    changed['calibration']['budget']['max_turns'] += 1
    assert sf.digest(sf.profile(config)) != sf.digest(sf.profile(changed))


def pool(tmp_path, *, clock=None, count_tokens=None, **settings):
    return sf.FeedbackPool(tmp_path/'feedback', configuration(**settings),
        count_tokens=count_tokens or (lambda text: len(text.split())),
        **({'clock': clock} if clock else {}))


def add(p, i, band='target', statement=None, repo=None):
    statement = statement or f'Public task {i}: preserve the observable behavior across concurrent operations.'
    card = dict(case_id=f'task-{i}-r1', band=band, problem_statement=statement,
        successes={'target': 3, 'too_easy': 8, 'too_hard': 0}[band], N=8,
        final_successes={'target': 3, 'too_easy': 8, 'too_hard': 0}[band], end_reasons={'final': 8})
    return p._accept(card, dict(task_id=f'task-{i}', repository=repo or f'repo/{i}',
        profile_id=p.profile_id, statement_sha256=hashlib.sha256(statement.encode()).hexdigest()))


def ids(document):
    return [case['case_id'] for case in document['cases']]


@pytest.mark.parametrize('k,finals,valid,expected', [(0, 0, 8, 'too_hard'), (1, 1, 8, 'too_hard'),
    (2, 2, 8, 'target'), (5, 1, 8, 'target'), (5, 0, 8, None), (6, 0, 8, 'too_easy'),
    (8, 8, 8, 'too_easy'), (0, 0, 7, None)])
def test_bands_follow_actual_admission_and_final_minimum(k, finals, valid, expected):
    summary = dict(N=8, successes=k, final_successes=finals, valid_attempts=valid,
                   admission='incomplete' if valid < 8 else 'refinement_required')
    assert sf.difficulty_band(summary, configuration()) == expected
    c = configuration();c['admission']['success_counts'] = [2, 5]
    summary.update(successes=3, final_successes=3, valid_attempts=8, admission='refinement_required')
    assert sf.difficulty_band(summary, c) is None


def test_reservoir_is_bounded_reproducible_and_not_a_recent_queue(tmp_path):
    a = pool(tmp_path/'a', pool_per_band=5)
    b = pool(tmp_path/'b', pool_per_band=5)
    for i in range(120):
        add(a, i);add(b, i)
    assert a.reservoir == b.reservoir
    assert len(a.reservoir['target']) == 5 and a.counts['target'] == 120
    assert min(row['sequence'] for row in a.reservoir['target']) < 100
    previous = deepcopy(a.reservoir)
    assert add(a, 0)['reason'] == 'duplicate_task'
    assert a.counts['target'] == 120 and a.reservoir == previous


def test_cold_fill_rotation_and_immutable_episode_snapshot(tmp_path):
    now = [0.0]
    p = pool(tmp_path, clock=lambda: now[0])
    assert p.snapshot() is None
    for i in range(9):
        add(p, i, sf.BANDS[i % 3])
    first = p.snapshot(task_id='author-1')
    first_ref = deepcopy(p.current)
    frozen = (p.root/first_ref['path']).read_bytes()
    assert len(ids(first)) == 9
    for i in range(9, 60):
        add(p, i, sf.BANDS[i % 3])
    now[0] = 299
    assert p.snapshot() == first
    now[0] = 300
    second = p.snapshot(task_id='author-2')
    assert len(set(ids(first)) - set(ids(second))) == 3
    for band in sf.BANDS:
        old = {c['case_id'] for c in first['cases'] if c['band'] == band}
        new = {c['case_id'] for c in second['cases'] if c['band'] == band}
        assert len(old - new) == 1
    second['cases'][0]['problem_statement'] = 'caller changed its own copy'
    assert p.snapshot()['cases'][0]['problem_statement'] != second['cases'][0]['problem_statement']
    assert (p.root/first_ref['path']).read_bytes() == frozen
    assert len(set(ids(first)) & set(ids(p.snapshot()))) == 6


def test_empty_slots_fill_without_resetting_rotation_cooldown(tmp_path):
    now = [0]
    p = pool(tmp_path, clock=lambda: now[0])
    add(p, 0)
    first = p.snapshot()
    now[0] = 290
    for i in range(1, 5):add(p, i)
    filled = p.snapshot()
    assert len(ids(filled)) == 3 and ids(first)[0] in ids(filled)
    now[0] = 300
    rotated = p.snapshot()
    assert ids(first)[0] not in ids(rotated)
    assert len(set(ids(filled)) - set(ids(rotated))) == 1


def test_no_new_eligible_case_keeps_snapshot(tmp_path):
    now = [0]
    p = pool(tmp_path, clock=lambda: now[0])
    add(p, 0)
    first = p.snapshot()
    now[0] = 100000
    assert p.snapshot() == first


def test_oldest_display_rotates_even_without_new_calibrations(tmp_path):
    now = [0]
    p = pool(tmp_path, clock=lambda: now[0])
    for i in range(6):add(p, i)
    first = p.snapshot()
    for step in range(1, 4):
        now[0] = step * 300
        document = p.snapshot()
        assert len(set(ids(first)) & set(ids(document))) == 3 - step
    now[0] = 1200
    assert p.snapshot() == document  # all reservoir entries have now been shown


def test_repository_diversity_is_preferred(tmp_path):
    p = pool(tmp_path)
    for i, repo in enumerate(['same', 'same', 'different', 'third']):
        add(p, i, repo=repo)
    assert ids(p.snapshot()) == ['task-0-r1', 'task-2-r1', 'task-3-r1']


def test_budget_counts_exact_serialization_and_never_truncates(tmp_path):
    # A deterministic byte-token codec exercises the exact serialization boundary.
    p = pool(tmp_path, count_tokens=lambda text: len(text.encode()), token_budget=2400)
    short = 'Unicode café\nA complete public requirement.\n'
    add(p, 0, statement='x' * 2500)
    add(p, 1, statement=short)
    add(p, 2, 'too_easy', statement=short)
    add(p, 3, 'too_hard', statement=short)
    result = p.snapshot()
    assert len(encoded(result)) <= 2400
    assert all(case['problem_statement'] == short for case in result['cases'])
    assert 'task-0-r1' not in ids(result)
    assert 'token_budget_exclusion' in (p.root/'events.jsonl').read_text()


def test_default_budget_counts_mounted_utf8_bytes(tmp_path, monkeypatch):
    config = configuration()
    del config['solver_feedback']['tokenizer_path']
    monkeypatch.setattr(sf, 'teacher_counter', lambda *_: pytest.fail('byte mode loaded a tokenizer'))
    first = sf.create(config, tmp_path/'first')
    add(first, 0, statement='Date format🙂' * 20)
    snapshot = first.snapshot()
    size = len(encoded(snapshot))
    assert size > len(encoded(snapshot).decode('utf-8'))
    event = next(json.loads(line) for line in (first.root/'events.jsonl').read_text().splitlines()
                 if json.loads(line)['event'] == 'published')
    assert event['bytes'] == size and 'tokens' not in event

    for limit in (size, size - 1):
        config['solver_feedback']['token_budget'] = limit
        other = sf.create(config, tmp_path/str(limit))
        add(other, 0, statement='Date format🙂' * 20)
        assert (other.snapshot() is not None) == (limit == size)


def test_oversize_replacement_keeps_previous_snapshot(tmp_path):
    now = [0]
    p = pool(tmp_path, clock=lambda: now[0], count_tokens=len, token_budget=2000, display_per_band=1)
    add(p, 0)
    first = p.snapshot()
    add(p, 1, statement='X' * 2000)
    now[0] = 300
    assert p.snapshot() == first


@pytest.mark.parametrize('fault', ['tokenizer', 'card', 'snapshot', 'profile'])
def test_bad_feedback_falls_back_without_raising(tmp_path, monkeypatch, fault):
    p = pool(tmp_path)
    add(p, 0)
    first = p.snapshot()
    if fault == 'tokenizer':
        def broken(text):raise RuntimeError('tokenizer unavailable')
        p.count_tokens = broken
    elif fault == 'card':
        (p.root/p.reservoir['target'][0]['ref']['path']).write_text('{}')
        add(p, 1)
    elif fault == 'snapshot':
        (p.root/p.current['path']).write_text('{}')
    else:
        p.profile_id = 'different-solver'
    assert p.snapshot() is None
    assert p.disabled
    assert first['cases'][0]['case_id'] == 'task-0-r1'
    assert 'disabled' in (p.root/'events.jsonl').read_text()


def test_profile_changes_with_solver_budget_scoring_and_harness(tmp_path):
    original = configuration()
    before = sf.profile(original)
    for section, field, value in [('inputs', 'checkpoint', '/other/solver'),
        ('calibration', 'budget', {'max_turns': 100}),
        ('admission', 'min_final_successes', 2), ('execution', 'hermes_endpoint', 'other'),
        ('execution', 'grading_endpoint', 'different-grader'),
        ('execution', 'resources', {'cpus_per_environment': 4})]:
        changed = deepcopy(original);changed[section][field] = value
        assert sf.digest(sf.profile(changed)) != sf.digest(before)
    p = pool(tmp_path)
    assert sf.create(original, p.root) is None  # never silently resume or overwrite


def test_cli_is_offline_and_refine_remains_disabled(example, tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):pytest.fail('Configuration loaded tokenizer')
    monkeypatch.setattr(sf, 'teacher_counter', forbidden)
    args = cli_args(example, tmp_path/'run')
    config = runner.build_config(runner.parser().parse_args(args))[1]
    assert not config['refinement']['enabled'] and config['solver_feedback']['enabled']
    assert 'tokenizer_path' not in config['solver_feedback']
    disabled = runner.build_config(runner.parser().parse_args(args + ['--no-solver_feedback.enabled']))[1]
    assert disabled['solver_feedback'] == {'enabled': False}
    assert sf.create(disabled, tmp_path/'disabled') is None
    from taskpilot.config import load_run_config
    draft = example/'run.toml'
    assert load_run_config(draft).data['solver_feedback'] == {'enabled': True}
    assert load_run_config(draft, overrides=['solver_feedback.enabled=false']).data['solver_feedback'] == {'enabled': False}
    legacy = deepcopy(config)
    del legacy['solver_feedback']
    validate_document('run-config', legacy)
    assert sf.create(legacy, tmp_path/'legacy') is None
    enabled = runner.build_config(runner.parser().parse_args(args + ['--solver_feedback.tokenizer_path', '/not-loaded-during-config']))[1]
    validate_document('run-config', enabled)
    validate_run_semantics(enabled)
    assert enabled['solver_feedback']['pool_per_band'] == 50
    assert not enabled['refinement']['enabled']
    from jsonschema import Draft202012Validator
    from taskpilot.contracts import schema_document
    schema = Draft202012Validator(schema_document('run-config'))
    assert schema.is_valid(enabled)
    missing_tokenizer = deepcopy(enabled)
    missing_tokenizer['solver_feedback'].pop('tokenizer_path')
    assert schema.is_valid(missing_tokenizer)
    validate_run_semantics(missing_tokenizer)
    enabled['solver_feedback']['display_per_band'] = 51
    with pytest.raises(ContractError, match='display_per_band'):
        validate_run_semantics(enabled)


@pytest.mark.parametrize('successes,expected', [(0, 'too_hard'), (4, 'target'), (8, 'too_easy')])
def test_first_calibration_enters_pool_with_refine_off(controller_round, monkeypatch, successes, expected):
    x = controller_round
    x['config']['refinement']['enabled'] = False
    x['config']['solver_feedback'] = dict(enabled=True, tokenizer_path='/teacher')
    monkeypatch.setattr(sf, 'teacher_counter', lambda path: lambda text: len(text.split()))
    result = x['run']({1: successes})
    assert result['refinement_calls'] == 0 and result['rollouts_dispatched'] == 8
    root = x['x']['output']/'solver-feedback'
    state = json.loads((root/'state.json').read_text())
    assert state['counts'][expected] == 1
    case = json.loads(next((root/'cases').glob('*.json')).read_text())
    assert case['public']['successes'] == successes
    assert case['public']['end_reasons'] == {'final': 8}
    assert case['private']['calibration_ref']['sha256']


def test_later_author_receives_feedback_without_refinement(controller_round, monkeypatch):
    from taskpilot.generation.round import prepare
    x = controller_round
    x['config']['refinement']['enabled'] = False
    x['config']['solver_feedback'] = dict(enabled=True, tokenizer_path='/teacher')
    monkeypatch.setattr(sf, 'teacher_counter', lambda path: lambda text: len(text.split()))
    def execute_two(fixture, transport):
        prepare(fixture['gen_path'], fixture['run_path'], fixture['output'], selection_seed=17)
        return asyncio.run(run_stopped(fixture['gen_path'], fixture['run_path'], fixture['output'],
            after=2, transport=transport, validator=fixture['validator']))
    result = x['run']({1: 8}, execute=execute_two)
    assert len(x['compositions']) == 2
    assert 'solver_feedback' not in x['compositions'][0]
    packet = x['compositions'][1]['solver_feedback']
    assert packet['cases'][0]['successes'] == 8
    assert result['refinement_calls'] == 0 and result['rollouts_dispatched'] == 16
    assert all(row['revision'] == 1 for row in x['compositions'])
    assert all(request.solver_input['prompt'].find('cumulative_eligible_counts') < 0
        for runtime in x['x']['runtime_instances'] for request in runtime.requests)


def test_incomplete_calibration_does_not_look_hard(controller_round):
    x = controller_round
    x['config']['refinement']['enabled'] = False
    x['config']['solver_feedback'] = dict(enabled=True, tokenizer_path='/teacher')
    x['x']['controls']['fault'] = 'rollout'
    result = x['run']({1: 0})
    assert not result['selected']
    state = json.loads((x['x']['output']/'solver-feedback/state.json').read_text())
    assert sum(state['counts'].values()) == 0


def test_refined_calibration_never_enters_pool(controller_round):
    x = controller_round
    x['config']['solver_feedback'] = dict(enabled=True, tokenizer_path='/teacher')
    result = x['run']({1: 8, 2: 4})
    assert result['refinement_calls'] == 1
    state = json.loads((x['x']['output']/'solver-feedback/state.json').read_text())
    assert state['counts'] == dict(target=0, too_easy=1, too_hard=0)
    assert 'solver_feedback' not in x['compositions'][1]


def test_post_review_repair_does_not_replace_first_calibration(controller_round):
    x = controller_round
    x['config']['refinement']['enabled'] = False
    x['config']['solver_feedback'] = dict(enabled=True, tokenizer_path='/teacher')
    x['run']({1: 4, 2: 4}, decisions={('post_review', 1): 'repairable'})
    state = json.loads((x['x']['output']/'solver-feedback/state.json').read_text())
    assert sum(state['counts'].values()) == 0


def test_pre_calibration_quality_repair_can_enter_pool(controller_round):
    x = controller_round
    x['config']['refinement']['enabled'] = False
    x['config']['solver_feedback'] = dict(enabled=True, tokenizer_path='/teacher')
    x['run']({2: 4}, decisions={('pre_review', 1): 'repairable'})
    state = json.loads((x['x']['output']/'solver-feedback/state.json').read_text())
    assert state['counts']['target'] == 1
    assert state['reservoir']['target'][0]['case_id'].endswith('-r2')


@pytest.mark.parametrize('fault', ['profile', 'summary', 'statement'])
def test_native_feedback_rejects_mismatched_evidence(controller_round, tmp_path, fault):
    x = controller_round
    x['config']['refinement']['enabled'] = False
    result = x['run']({1: 4})
    selected = result['selected'][0]
    bundle = Path(selected['bundle_root'])
    summary = json.loads((bundle/f'calibration/{selected["task_id"]}/summary.json').read_text())
    from taskpilot.contracts import load_task_package
    statement = load_task_package(bundle, selected['task_path']).task['problem_statement']
    config = deepcopy(x['config'])
    if fault == 'profile':config['calibration']['budget']['max_turns'] += 1
    if fault == 'summary':summary['successes'] = 0
    sha = hashlib.sha256(statement.encode()).hexdigest() if fault != 'statement' else '0'*64
    p = sf.FeedbackPool(tmp_path/'isolated', config)
    receipt = p.record(bundle, selected['task_path'], summary,
        dict(validation=True, pre_review={'decision': 'clean'}, post_review={'decision': 'clean'}),
        initial_calibration=True, statement_sha256=sha)
    assert receipt['status'] == 'disabled' and sum(p.counts.values()) == 0


def test_atomic_publish_failure_keeps_previous_version_and_falls_back(tmp_path, monkeypatch):
    p = pool(tmp_path)
    add(p, 0)
    first = p.snapshot()
    current = (p.root/'current.json').read_bytes()
    add(p, 1)
    def denied(*args, **kwargs):raise OSError('simulated rename failure')
    monkeypatch.setattr(sf.os, 'replace', denied)
    assert p.snapshot() is None
    assert (p.root/'current.json').read_bytes() == current
    assert ids(first) == ['task-0-r1']


@pytest.mark.parametrize('revision', [1, 2])
def test_feedback_mount_is_initial_author_only_and_rewrite_stays_isolated(tmp_path, revision):
    from test_data_pipeline import rewriting_pipeline, role_output, STATEMENT
    from taskpilot.generation.environments import write
    pipeline, environment, inventory = rewriting_pipeline()
    pipeline.config['refinement'] = {'enabled': revision == 2}
    p = pool(tmp_path/'pool')
    add(p, 0, statement='FEEDBACK_SENTINEL public requirement')
    packet = p.snapshot()
    views, edits = {}, []
    async def episode(folder, role, env, inv, tid, rev, documents, **kwargs):
        views[role] = deepcopy(documents)
        if role == 'issue':
            # Exercise the real immutable input writer (transport is replaced).
            from taskpilot.generation.data_pipeline import snapshot
            snapshot(folder/'data-pipeline/issue/input', documents)
            return {'problem_statement.md': STATEMENT,
                    'issue.json': encoded(dict(category='bug_fix', rationale='private'))}
        write(folder/'data-pipeline'/role, 'receipt.json', encoded({'role': role}))
        return role_output(role)
    async def editor(settings, body, request_id):
        edits.append(body)
        return {'choices': [{'finish_reason': 'stop', 'message': {'content': STATEMENT.decode()}}]}
    pipeline.episode, pipeline.rewrite_transport = episode, editor
    asyncio.run(pipeline.compose(tmp_path/'episode', environment, inventory, 'task', revision,
        parent_statement=STATEMENT.decode() if revision == 2 else None, solver_feedback=packet))
    assert ('solver_feedback.json' in views['issue']) is (revision == 1)
    for role in ('tests', 'gold'):
        assert 'solver_feedback.json' not in views[role]
        assert 'FEEDBACK_SENTINEL' not in repr(views[role])
    assert 'FEEDBACK_SENTINEL' not in repr(edits)
    if revision == 1:
        mounted = tmp_path/'episode/data-pipeline/issue/input/solver_feedback.json'
        before = mounted.read_bytes()
        add(p, 1);p.snapshot()
        assert mounted.read_bytes() == before == encoded(packet)


def test_real_issue_request_binds_feedback_and_appended_instruction(round_setup, tmp_path):
    from taskpilot.generation import data_pipeline
    from taskpilot.generation.config import generation_from_run
    from taskpilot.generation.admission import TeacherAdmission
    from round_inputs import issue_pipeline
    x = round_setup
    c = deepcopy(x['config'])
    c['data_pipeline'] = issue_pipeline(tmp_path)
    c['refinement']['enabled'] = False
    author_config = generation_from_run(c)
    async def measure(stage, tid, revision, call):return await call()
    requests = []
    async def transport(author, body, episode):
        requests.append(body)
        raise RuntimeError('stop-after-request-inspection')
    pipeline = data_pipeline.IssueFirstPipeline(c, author_config, TeacherAdmission(1, [], started=0), transport, measure)
    p = pool(tmp_path/'pool');add(p, 0)
    packet = p.snapshot()
    docs = {'base.json': pipeline.base(x['environment'], {'tests': ['private/test']}),
            'solver_feedback.json': packet}
    with pytest.raises(data_pipeline.StageFailure, match='stop-after-request-inspection'):
        asyncio.run(pipeline.episode(tmp_path/'episode', 'issue', x['environment'], {'tests': ['private/test']},
            'task', 1, docs))
    root = tmp_path/'episode/data-pipeline/issue'
    rendered = json.loads((root/'prompt.json').read_text())
    assert rendered['system'].endswith(sf.AUTHOR_INSTRUCTION)
    assert rendered['prompt_version'] == pipeline.prompts['issue']['prompt_version']
    assert 'solver_feedback.json' in rendered['user']
    assert requests[0]['tasks'][0]['docker_volumes'] == [str(root/'input') + ':/taskpilot-input:ro']
    manifest = json.loads((root/'input/input-manifest.json').read_text())
    assert manifest['files']['solver_feedback.json'] == hashlib.sha256(encoded(packet)).hexdigest()
    assert pipeline.prompts['issue']['system'] != rendered['system']  # no shared prompt mutation


def test_local_teacher_tokenizer_counts_serialized_feedback(tmp_path):
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import PreTrainedTokenizerFast
    backend = Tokenizer(WordLevel({'[UNK]': 0, 'Public': 1, 'task': 2}, unk_token='[UNK]'))
    backend.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token='[UNK]')
    path = tmp_path/'tokenizer'
    tokenizer.save_pretrained(path)
    count = sf.teacher_counter(str(path))
    p = pool(tmp_path, count_tokens=count)
    add(p, 0, statement='Public task café, complete requirement.\n')
    document = p.snapshot()
    text = encoded(document).decode()
    assert count(text) == len(tokenizer.encode(text, add_special_tokens=False))
    event = json.loads((p.root/'events.jsonl').read_text().splitlines()[-2])
    assert event['event'] == 'published' and event['tokens'] == count(text)
