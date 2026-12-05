"""One global author-only context; existing calibration remains real and fresh."""

import asyncio
from copy import deepcopy
from dataclasses import asdict
import json
from pathlib import Path

import pytest

from test_analysis import evidence, context_for
from test_generation import author, offline_task_images
from test_refinement import round_setup, run_stopped
from test_runtime_protocols import example
from test_seeds import seed
from test_runner import cli_args
from taskpilot import runner
from taskpilot.adapters.teacher_hermes import render_prompt
from taskpilot.analysis.context import json_bytes, sha256
from taskpilot.config import quality_reviewer
from taskpilot.contracts import ContractError
from taskpilot.generation import guidance
from taskpilot.generation.environments import encoded
from taskpilot.generation.round import prepare
from taskpilot.model_config import matching_teacher


@pytest.fixture(params=['json', 'markdown'])
def context_ref(tmp_path, evidence, request):
    data = context_for(evidence)
    data['objectives'][0]['goal'] = 'PRIVATE_GLOBAL_DIAGNOSIS: practice path boundaries'
    path = tmp_path / ('analysis.md' if request.param == 'markdown' else 'context.json')
    raw = (b'# Solver analysis\n\nPRIVATE_GLOBAL_DIAGNOSIS: practice path boundaries\n'
           b'UNPROVEN: repository boundary handling needs practice.\n'
           if request.param == 'markdown' else json_bytes(data))
    path.write_bytes(raw)
    ref = dict(path=str(path), sha256=sha256(raw))
    if request.param == 'markdown':
        ref.update(format='markdown', solver=deepcopy(data['binding']['solver']))
    return ref


def bind(round_setup, context_ref):
    x = round_setup
    config = json.loads(x['run_path'].read_bytes())
    path = Path(context_ref['path'])
    ref = deepcopy(context_ref)
    if ref.get('format') == 'markdown':
        ref['solver']['checkpoint'] = config['inputs']['checkpoint']
    else:
        context = json.loads(path.read_bytes())
        context['binding']['solver']['checkpoint'] = config['inputs']['checkpoint']
        path.write_bytes(json_bytes(context))
        ref['sha256'] = sha256(path.read_bytes())
    for name in ('run_path', 'gen_path'):
        settings = json.loads(x[name].read_bytes())
        settings['generation']['proposer_context'] = deepcopy(ref)
        x[name].write_bytes(encoded(settings))
    return ref


def test_seed_reference_and_global_guidance_coexist(evidence):
    environment = dict(repository='repo', base_commit='abc', cwd='/testbed', initialization=[],
        test_runner=dict(framework='pytest', default_command='pytest', result_parser='pytest'))
    author_settings = dict(allowed_implementation_roots=['*'],
        allowed_new_hidden_test_pattern='tests/test_taskpilot_*.py', allowed_categories=['bug_fix'])
    prompt = dict(prompt_version='fixture', system='system',
        user_template='{{ENVIRONMENT_JSON}}\n{{CREATION_REQUEST}}')
    rendered = render_prompt(prompt, environment, dict(tests=['test_old']), author_settings,
        seed=seed(), proposer_context=context_for(evidence))
    assert 'SEED_TASK_JSON' in rendered['user'] and 'PROPOSER_CONTEXT_JSON' in rendered['user']
    assert 'SEED TASK REFERENCE' in rendered['system'] and 'VALIDATION-INFORMED' in rendered['system']


def test_absent_context_is_a_noop(tmp_path):
    assert guidance.freeze({}, tmp_path / 'no-output') is None
    assert not (tmp_path / 'no-output').exists()


def test_context_freezes_exclusively_and_rejects_changed_copy(context_ref, tmp_path):
    settings = dict(proposer_context=context_ref)
    root = tmp_path / 'prepared'
    original = guidance.freeze(settings, root)
    assert guidance.freeze(settings, root) == original
    name = 'analysis.md' if context_ref.get('format') == 'markdown' else 'context.json'
    (root / 'proposer-context' / name).write_text('{}')
    with pytest.raises(ContractError, match='Frozen proposer context changed'):
        guidance.freeze(settings, root)


def test_context_binding_and_hash_checked_before_runtime(round_setup, context_ref):
    x = round_setup
    for name in ('gen_path', 'run_path'):
        settings = json.loads(x[name].read_bytes())
        settings['generation']['proposer_context'] = context_ref
        x[name].write_bytes(encoded(settings))
    with pytest.raises(ContractError, match='checkpoint does not match'):
        prepare(x['gen_path'], x['run_path'], x['output'], selection_seed=17)
    assert not x['runtime_instances'] and not x['calls']


def test_split_config_context_must_match():
    with pytest.raises(ContractError, match='proposer_context'):
        matching_teacher(dict(proposer_context=dict(path='/a', sha256='a' * 64)), {})


def test_context_only_reaches_initial_author_and_fresh_N_solver_isolated(round_setup, context_ref):
    x = round_setup
    bind(x, context_ref)
    result = x['execute']()
    assert result['target_met'] and result['rollouts_dispatched'] == 16
    initial = [body for _, body in x['calls'] if 'docker_volumes' not in body['tasks'][0]]
    refined = [body for _, body in x['calls'] if 'docker_volumes' in body['tasks'][0]]
    assert len(initial) == 1 and len(refined) == 1
    assert 'PRIVATE_GLOBAL_DIAGNOSIS' in initial[0]['tasks'][0]['prompt']
    assert 'unproven hypotheses' in initial[0]['system_prompt']
    assert 'PROPOSER_CONTEXT_' not in refined[0]['tasks'][0]['prompt']
    if context_ref.get('format') == 'markdown':
        text = Path(context_ref['path']).read_text()
        assert initial[0]['tasks'][0]['prompt'].endswith(text)
        assert 'PROPOSER_CONTEXT_MARKDOWN\n# Solver analysis' in initial[0]['tasks'][0]['prompt']
    requests = x['runtime_instances'][0].requests
    assert len(requests) == 16
    for request in requests:
        raw = json.dumps(asdict(request), default=str)
        assert 'PRIVATE_GLOBAL_DIAGNOSIS' not in raw and 'PROPOSER_CONTEXT_JSON' not in raw
        assert 'proposer-context' not in raw
    name = 'analysis.md' if context_ref.get('format') == 'markdown' else 'context.json'
    assert (x['output'] / 'proposer-context' / name).is_file()


def test_global_context_not_reloaded_between_initial_chains(round_setup, context_ref, monkeypatch):
    x = round_setup
    ref = bind(x, context_ref)
    # Run two initial chains with one immutable context, even if the external
    # analysis artifact is changed after dispatch. Only a NEW run may load it.
    for name in ('gen_path', 'run_path'):
        settings = json.loads(x[name].read_bytes())
        settings['execution']['max_inflight_tasks'] = 1
        x[name].write_bytes(encoded(settings))
    x['controls']['successes'] = {1: 8, 2: 8, 3: 8, 4: 8}
    calls = []
    original = guidance.load
    def counted(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)
    prepare(x['gen_path'], x['run_path'], x['output'], selection_seed=17)
    monkeypatch.setattr(guidance, 'load', counted)
    dispatch_load_counts = []
    async def transport(config, body, identity):
        dispatch_load_counts.append(len(calls))
        response = await x['transport'](config, body, identity)
        if 'docker_volumes' not in body['tasks'][0]:
            Path(ref['path']).write_text('{"external":"changed after dispatch"}')
        return response
    result = asyncio.run(run_stopped(x['gen_path'], x['run_path'], x['output'], after=2,
        transport=transport, validator=x['validator']))
    initial = [body for _, body in x['calls'] if 'docker_volumes' not in body['tasks'][0]]
    assert result['initial_tasks'] == 2
    assert len(initial) == 2
    assert all('PRIVATE_GLOBAL_DIAGNOSIS' in b['tasks'][0]['prompt'] for b in initial)
    # Startup input validation can read again, but no chain may load guidance.
    assert dispatch_load_counts and set(dispatch_load_counts) == {len(calls)}


@pytest.mark.parametrize('explicit_reviewer', [False, True])
def test_typed_cli_context_is_hashed_and_not_reviewer_input(example, tmp_path, evidence, explicit_reviewer):
    context = context_for(evidence)
    context['binding']['solver']['checkpoint'] = str(example / 'model')
    path = tmp_path / 'cli-context.json'
    path.write_bytes(json_bytes(context))
    args = cli_args(example, tmp_path / 'new-run') + ['--generation.proposer_context', str(path)]
    if explicit_reviewer:
        args += ['--quality.reviewer_model', 'independent-reviewer']
    config = runner.build_config(runner.parser().parse_args(args))[1]
    assert config['generation']['proposer_context'] == dict(path=str(path), sha256=sha256(path.read_bytes()))
    assert 'proposer_context' not in quality_reviewer(config)
    assert not (tmp_path / 'new-run').exists()


def markdown_ref(tmp_path, raw=b'# Analysis\n\nUNPROVEN: practice boundary handling.\n'):
    path = tmp_path / 'analysis.md'
    path.write_bytes(raw)
    return dict(path=str(path), sha256=sha256(raw), format='markdown',
        solver=dict(checkpoint='/models/fixed-solver', revision='export-r1',
                    identity_basis='operator_attested'))


@pytest.mark.parametrize('raw', [b'', b' \n\t', b'\xff', b'# Report\x00',
    b'# Report\x1b[31m', b'\xef\xbb\xbf# Report', b'x' * (256 * 1024 + 1)])
def test_malformed_or_oversized_markdown_rejected(tmp_path, raw):
    ref = markdown_ref(tmp_path, raw)
    with pytest.raises(ContractError):
        guidance.freeze(dict(proposer_context=ref), tmp_path / 'run')
    assert not (tmp_path / 'run').exists()


def test_markdown_sha_and_boundaries(tmp_path):
    ref = markdown_ref(tmp_path, ('# 分析\n' + 'x' * (256 * 1024 - 9)).encode('utf-8'))
    assert guidance.load(dict(proposer_context=ref))['text'].startswith('# 分析\n')
    Path(ref['path']).write_text('# Changed report')
    with pytest.raises(ContractError, match='SHA256 mismatch'):
        guidance.freeze(dict(proposer_context=ref), tmp_path / 'run')
    assert not (tmp_path / 'run').exists()


@pytest.mark.parametrize('change', ['missing_solver', 'missing_revision', 'relative_checkpoint',
    'wrong_format', 'extra_binding', 'blank_revision', 'long_revision'])
def test_markdown_metadata_fails_closed(tmp_path, change):
    ref = markdown_ref(tmp_path)
    if change == 'missing_solver':
        ref.pop('solver')
    elif change == 'missing_revision':
        ref['solver'].pop('revision')
    elif change == 'relative_checkpoint':
        ref['solver']['checkpoint'] = 'relative/model'
    elif change == 'wrong_format':
        ref['format'] = 'md'
    elif change == 'extra_binding':
        ref['binding'] = {}
    elif change == 'blank_revision':
        ref['solver']['revision'] = '  '
    else:
        ref['solver']['revision'] = 'x' * 2001
    with pytest.raises(ContractError):
        guidance.load(dict(proposer_context=ref))


def test_markdown_binding_format_and_archive_conflicts(tmp_path):
    ref = markdown_ref(tmp_path)
    root = tmp_path / 'run'
    frozen = guidance.freeze(dict(proposer_context=ref), root, checkpoint='/models/fixed-solver')
    assert (root / 'proposer-context/analysis.md').read_bytes() == Path(ref['path']).read_bytes()
    assert json.loads((root / 'proposer-context/source-ref.json').read_bytes()) == ref
    ref['solver']['revision'] = 'export-r2'
    with pytest.raises(ContractError, match='Frozen proposer context changed'):
        guidance.freeze(dict(proposer_context=ref), root)
    assert frozen['solver']['revision'] == 'export-r1'
    ref['solver']['revision'] = 'export-r1'
    (root / 'proposer-context/context.json').write_text('{}')
    with pytest.raises(ContractError, match='Frozen proposer context changed'):
        guidance.freeze(dict(proposer_context=ref), root)
    with pytest.raises(ContractError, match='checkpoint does not match'):
        guidance.load(dict(proposer_context=ref), checkpoint='/models/other')


def test_markdown_changed_source_new_hash_still_conflicts(tmp_path):
    ref = markdown_ref(tmp_path)
    root = tmp_path / 'run'
    guidance.freeze(dict(proposer_context=ref), root)
    raw = b'# Updated analysis\n'
    Path(ref['path']).write_bytes(raw)
    ref['sha256'] = sha256(raw)
    with pytest.raises(ContractError, match='Frozen proposer context changed'):
        guidance.freeze(dict(proposer_context=ref), root)
    assert (root / 'proposer-context/analysis.md').read_bytes() != raw


@pytest.mark.parametrize('target', ['root', 'analysis.md', 'source-ref.json'])
def test_archive_symlinks_not_accepted(tmp_path, target):
    ref = markdown_ref(tmp_path)
    root = tmp_path / 'run'
    guidance.freeze(dict(proposer_context=ref), root)
    archive = root / 'proposer-context'
    path = archive if target == 'root' else archive / target
    moved = tmp_path / 'moved'
    path.rename(moved)
    path.symlink_to(moved)
    with pytest.raises(ContractError, match='Frozen proposer context changed'):
        guidance.freeze(dict(proposer_context=ref), root)


@pytest.mark.parametrize('flags', [
    ['--generation.proposer_context_format', 'markdown'],
    ['--generation.proposer_context_checkpoint', '/models/a'],
    ['--generation.proposer_context_revision', 'r1'],
])
def test_cli_metadata_without_report_is_rejected(example, tmp_path, flags):
    args = cli_args(example, tmp_path / 'new-run') + flags
    with pytest.raises(ContractError, match='requires a report path'):
        runner.build_config(runner.parser().parse_args(args))


def test_markdown_no_autodetection_and_special_files(tmp_path):
    import os
    ref = markdown_ref(tmp_path)
    with pytest.raises(ContractError):
        guidance.load(dict(proposer_context={k: ref[k] for k in ('path', 'sha256')}))
    Path(ref['path']).unlink()
    os.mkfifo(ref['path'])
    with pytest.raises(ContractError, match='bounded regular file'):
        guidance.load(dict(proposer_context=ref))


@pytest.mark.parametrize('explicit_reviewer', [False, True])
def test_markdown_cli_and_schema(example, tmp_path, explicit_reviewer):
    from taskpilot.contracts import validate_document
    from taskpilot.generation.config import generation_from_run
    ref = markdown_ref(tmp_path)
    ref['solver']['checkpoint'] = str(example / 'model')
    args = cli_args(example, tmp_path / 'new-run') + [
        '--generation.proposer_context', ref['path'],
        '--generation.proposer_context_format', 'markdown',
        '--generation.proposer_context_checkpoint', ref['solver']['checkpoint'],
        '--generation.proposer_context_revision', ref['solver']['revision']]
    if explicit_reviewer:
        args += ['--quality.reviewer_model', 'independent-reviewer']
    config = runner.build_config(runner.parser().parse_args(args))[1]
    assert config['generation']['proposer_context'] == ref
    assert 'proposer_context' not in quality_reviewer(config)
    validate_document('run-config', config)
    validate_document('generation-config', generation_from_run(config))
    assert not (tmp_path / 'new-run').exists()


@pytest.mark.parametrize('flags', [
    ['--generation.proposer_context_format', 'markdown'],
    ['--generation.proposer_context_format', 'json', '--generation.proposer_context_revision', 'r1'],
    ['--generation.proposer_context_format', 'markdown', '--generation.proposer_context_revision', 'r1'],
])
def test_cli_rejects_incomplete_or_conflicting_metadata(example, tmp_path, flags):
    ref = markdown_ref(tmp_path)
    args = cli_args(example, tmp_path / 'new-run') + ['--generation.proposer_context', ref['path']] + flags
    with pytest.raises(ContractError):
        runner.build_config(runner.parser().parse_args(args))


def test_explicit_json_format_is_backward_compatible(context_ref):
    if context_ref.get('format') == 'markdown':
        return
    plain = guidance.load(dict(proposer_context=context_ref))
    assert guidance.load(dict(proposer_context=dict(context_ref, format='json'))) == plain
