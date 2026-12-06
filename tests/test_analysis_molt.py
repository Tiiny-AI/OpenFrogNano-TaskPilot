"""JSON-only native archive adapter, entirely synthetic evidence."""

from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys

import pytest

from taskpilot.analysis.context import json_bytes, load_evidence, sha256
from taskpilot.analysis.molt import export_molt
from taskpilot.contracts import ContractError


def put(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(json_bytes(data))
    return dict(path=str(path), sha256=sha256(path.read_bytes()))


@pytest.fixture
def native(tmp_path):
    root = tmp_path / 'run'
    root.mkdir()
    manifest = put(tmp_path / 'manifest.json', dict(tasks=[dict(instance_id='project-1', official=dict(
        problem_statement='Preserve empty path components.', repo='org/project', base_commit='abc123',
        test_patch='HIDDEN_TEST_MUST_NOT_BE_PROJECTED'))]))
    archives = []
    for seed in (42, 43):
        identity = f'project-1--session-{seed}'
        folder = root / 'patches' / f'adapter-{seed}'
        put(folder / 'task.json', dict(task_id=identity, base_commit='abc123',
            docker_init_command='PRIVATE_BOOTSTRAP'))
        patch = folder / 'patch.diff'
        patch.write_text('diff --git a/path.py b/path.py\n')
        put(folder / 'grade.json', dict(instance_id='project-1', rollout_id=identity,
            patch_sha256=sha256(patch.read_bytes()), status='ok', reward=seed - 42,
            report=dict(resolved=bool(seed - 42), other='PRIVATE_REPORT')))
        put(folder / 'reward.json', dict(score=seed - 42, raw_score=seed - 42,
            score_policy='verified_budget_failure_v1', truncated=False, end_reason='natural_finish'))
        data = dict(schema_version=1, rollout_id=f'archive-{seed}', session_id=f'session-{seed}',
            logical_task_id='project-1', hermes_task_id=identity, eval_seed=seed,
            sampling=dict(temperature=0.6), outcome=dict(status='returned', score=seed - 42,
                end_reason='natural_finish', truncated=False), error=None,
            archive=dict(capture_complete=True), hermes_response=dict(results=[dict(task_id=identity,
                conversations=[dict(from_='ignored')])]), artifacts=dict(
                adapter_dir=str(folder.relative_to(root)), patch=str(patch.relative_to(root)),
                grading=str((folder / 'grade.json').relative_to(root)),
                reward=str((folder / 'reward.json').relative_to(root))))
        archives.append(put(root / 'trajectories' / f'archive-{seed}' / 'result.json', data))
    selection = dict(schema_version=1, evaluation_id='baseline-solver-v1', run_root=str(root),
        solver=dict(checkpoint='/models/solver-v1', revision='export-v1', identity_basis='operator_attested'),
        dataset=dict(dataset_id='verified', revision='v1', manifest_ref=manifest), seeds=[42, 43],
        budget=dict(max_context_tokens=131072, max_turns=150, temperature=0.6),
        scoring_policy='verified_budget_failure_v1', archive_refs=archives)
    path = tmp_path / 'selection.json'
    put(path, selection)
    return root, path, selection


def modify(native, *, archive=None, reward=None, grade=None):
    root, path, selection = native
    ref = selection['archive_refs'][0]
    data = json.loads(Path(ref['path']).read_bytes())
    if archive:
        archive(data)
    for name, callback in [('reward', reward), ('grading', grade)]:
        if callback:
            target = root / data['artifacts'][name]
            doc = json.loads(target.read_bytes())
            callback(doc)
            put(target, doc)
    ref.update(put(Path(ref['path']), data))
    put(path, selection)


def test_native_complete_sweep_whitelist_and_cli(native, tmp_path):
    _, selection, _ = native
    target = tmp_path / 'evidence.json'
    # Exercise the public CLI rather than only the internal adapter API.
    result = subprocess.run([sys.executable, '-m', 'taskpilot', 'export-molt-validation',
        str(selection), str(target)], cwd=Path(__file__).parents[1], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    ref = json.loads(result.stdout)
    evidence, raw = load_evidence(ref)
    assert [a['outcome'] for a in evidence['tasks'][0]['attempts']] == ['failure', 'pass']
    assert evidence['solver']['identity_basis'] == 'operator_attested'
    for private in (b'HIDDEN_TEST', b'PRIVATE_BOOTSTRAP', b'PRIVATE_REPORT'):
        assert private not in raw
    assert target.stat().st_mode & 0o777 == 0o600
    with pytest.raises(FileExistsError):
        export_molt(selection, target)


def test_analyst_excerpt_preserves_behavior_before_provenance(native, tmp_path):
    from taskpilot.analysis.analyzer import _task_excerpt
    def archive(d):
        d['hermes_response']['results'][0]['conversations'] = [
            {'from': 'gpt', 'value': 'SOLVER_BOUNDARY_REASONING: treated an empty segment as absent.'}]
    modify(native, archive=archive,
        grade=lambda d: d['report'].update(f2p_failure='FAILED_BOUNDARY_TEST: empty segment not preserved'))
    data, _ = load_evidence(export_molt(native[1], tmp_path / 'out.json'))
    excerpt = _task_excerpt(data['tasks'][0])['attempts'][0]['evidence']
    assert 'FAILED_BOUNDARY_TEST' in excerpt[:500]
    assert 'SOLVER_BOUNDARY_REASONING' in excerpt


@pytest.mark.parametrize('reason', ['turn_limit', 'time_limit', 'context_limit'])
def test_raw_pass_truncation_is_budget_failure(native, tmp_path, reason):
    modify(native, archive=lambda d: d['outcome'].update(truncated=True, score=0, end_reason=reason),
        reward=lambda d: d.update(truncated=True, score=0, raw_score=1, end_reason=reason))
    data, _ = load_evidence(export_molt(native[1], tmp_path / 'out.json'))
    attempt = data['tasks'][0]['attempts'][0]
    assert attempt['outcome'] == 'budget_failure' and attempt['raw_score'] == 1


def test_wait_timeout_does_not_require_complete_token_capture(native, tmp_path):
    def archive(d):
        d['outcome'].update(truncated=True, score=0, end_reason='time_limit')
        d['archive']['capture_complete'] = False
        d['artifacts'].pop('grading')
    modify(native, archive=archive,
        reward=lambda d: d.update(truncated=True, score=0, raw_score=None, end_reason='time_limit'))
    data, _ = load_evidence(export_molt(native[1], tmp_path / 'out.json'))
    assert data['tasks'][0]['attempts'][0]['outcome'] == 'budget_failure'
    assert '"capture_complete": false' in data['tasks'][0]['attempts'][0]['evidence']


def test_protocol_failure_without_official_grade(native, tmp_path):
    def archive(d):
        d['outcome'].update(score=0, end_reason='protocol_failure')
        d['artifacts'].pop('grading')
    modify(native, archive=archive, reward=lambda d: d.update(score=0, raw_score=0, end_reason='protocol_failure'))
    data, _ = load_evidence(export_molt(native[1], tmp_path / 'out.json'))
    assert data['tasks'][0]['attempts'][0]['outcome'] == 'protocol_failure'


def test_infra_is_terminal_but_excluded_even_with_non_utf8_patch(native, tmp_path):
    def archive(d):
        d['outcome'].update(status='error', score=None, end_reason=None, truncated=None)
        d['error'] = dict(type='UnicodeDecodeError', message='original retained upstream')
        d['archive']['capture_complete'] = False
        d['artifacts'].pop('grading')
        d['artifacts'].pop('reward')
        (native[0] / d['artifacts']['patch']).write_bytes(b'\xff')
    modify(native, archive=archive)
    data, _ = load_evidence(export_molt(native[1], tmp_path / 'out.json'))
    assert data['tasks'][0]['attempts'][0]['outcome'] == 'infra_error'


@pytest.mark.parametrize('change', [
    lambda d: d.update(hermes_task_id='wrong'),
    lambda d: d.update(rollout_id='wrong'),
    lambda d: d.update(eval_seed=99),
    lambda d: d.update(logical_task_id='other-task'),
    lambda d: d.update(outcome=[]),
    lambda d: d.update(artifacts=[]),
    lambda d: d.update(hermes_response=[]),
    lambda d: d.update(logical_task_id=[]),
    lambda d: d.update(session_id=None),
    lambda d: d['outcome'].update(end_reason=[]),
    lambda d: d['sampling'].update(temperature=1),
    lambda d: d['artifacts'].update(patch='../outside'),
    lambda d: d['outcome'].update(truncated=True, score=1),
])
def test_native_rejects_invalid_archive(native, tmp_path, change):
    modify(native, archive=change)
    with pytest.raises((ContractError, FileNotFoundError)):
        export_molt(native[1], tmp_path / 'out.json')
    assert not (tmp_path / 'out.json').exists()


@pytest.mark.parametrize('change', [
    lambda d: d.update(patch_sha256='f' * 64),
    lambda d: d.update(rollout_id='wrong'),
    lambda d: d.update(instance_id='wrong'),
    lambda d: d.update(reward=1),
])
def test_native_rejects_grading_mismatch(native, tmp_path, change):
    modify(native, grade=change)
    with pytest.raises(ContractError):
        export_molt(native[1], tmp_path / 'out.json')


@pytest.mark.parametrize('fault', ['missing', 'duplicate', 'sha', 'base', 'policy', 'symlink', 'list'])
def test_native_rejects_selection_or_link_mismatch(native, tmp_path, fault):
    root, path, selection = native
    if fault == 'missing':
        selection['archive_refs'].pop()
    elif fault == 'duplicate':
        selection['archive_refs'][1] = deepcopy(selection['archive_refs'][0])
    elif fault == 'sha':
        selection['archive_refs'][0]['sha256'] = 'f' * 64
    elif fault == 'base':
        task = root / 'patches/adapter-42/task.json'
        doc = json.loads(task.read_bytes())
        doc['base_commit'] = 'other'
        put(task, doc)
    elif fault == 'policy':
        modify(native, reward=lambda d: d.update(score_policy='raw_task_score_v1'))
    elif fault == 'symlink':
        target = root / 'patches/adapter-42/patch.diff'
        outside = tmp_path / 'outside.diff'
        outside.write_bytes(target.read_bytes())
        target.unlink()
        target.symlink_to(outside)
    else:
        selection['archive_refs'][0] = put(Path(selection['archive_refs'][0]['path']), [])
    put(path, selection)
    with pytest.raises(ContractError):
        export_molt(path, tmp_path / 'out.json')
