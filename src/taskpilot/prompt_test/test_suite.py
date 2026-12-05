"""Freeze approved issues and evaluator-only answers without copying old role inputs."""
import json
from pathlib import Path
import random
import re
import shutil

from taskpilot.contracts.bundle import _artifact, load_task_package
from .environments import digest
from .resources import save


def read(path):
    return json.loads(Path(path).read_text())


def safe_id(value):
    if not isinstance(value, str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,159}', value):
        raise ValueError('Invalid ID: ' + str(value))
    return value


def reference(root, path):
    path = Path(path)
    return dict(path=path.relative_to(root).as_posix(), sha256=digest(path.read_bytes()))


def seal(root):
    """All prepared inputs, including evaluator-only patches, are immutable."""
    manifest = {p.relative_to(root).as_posix(): digest(p.read_bytes())
                for p in sorted(root.rglob('*')) if p.is_file()
                and p.name not in {'execution.lock', 'lifecycle.json', 'prepared-inputs.json', 'report.html', 'summary.json'}}
    save(root / 'prepared-inputs.json', manifest)
    save(root / 'lifecycle.json', dict(status='prepared',
        inputs_sha256=digest((root / 'prepared-inputs.json').read_bytes())))


def verify(root, *, prepared=False):
    state = read(root / 'lifecycle.json')
    if prepared and state['status'] != 'prepared':
        raise ValueError('Only a never-launched experiment can start; use a new output')
    if digest((root / 'prepared-inputs.json').read_bytes()) != state['inputs_sha256']:
        raise ValueError('Prepared input manifest changed')
    for name, sha in read(root / 'prepared-inputs.json').items():
        path = (root / name).resolve(strict=True)
        if not path.is_relative_to(root) or digest(path.read_bytes()) != sha:
            raise ValueError('Frozen input changed: ' + name)
    if read(root / 'config.json')['output'] != str(root):
        raise ValueError('Experiment moved; frozen mount and grader paths would change')


def import_suite(root, source_run, count, seed, task_ids=None):
    source = Path(source_run).resolve(strict=True)
    choices = sorted((source / 'pipeline/selected').glob('*.json'))
    if task_ids:
        wanted = set(task_ids)
        choices = [p for p in choices if p.stem in wanted]
        if {p.stem for p in choices} != wanted:
            raise ValueError('Some requested task IDs are not selected in source-run')
    if count is not None:
        if count < 1 or count > len(choices):
            raise ValueError(f'task-count must be in 1..{len(choices)}')
        choices = random.Random(seed).sample(choices, count)
    if not choices:
        raise ValueError('No selected tasks in source-run')
    entries = []
    for i, selection in enumerate(choices, 1):
        selected = read(selection)
        bundle = Path(selected['bundle_root']).resolve(strict=True)
        package = load_task_package(bundle, selected['task_path'])
        task, env = package.task, dict(package.environment)
        if (selected['task_id'], selected['revision']) != (task['task_id'], task['revision']):
            raise ValueError('Selected task identity mismatch')
        if env['test_runner']['result_parser'] != 'pytest-junit-v1':
            raise ValueError('Test-author experiments currently require pytest-junit-v1')
        eid = f'env-{i:03d}'
        folder = root / 'environments' / eid
        inventory = read(_artifact(bundle, env['existing_tests']))
        save(folder / 'existing-tests.json', inventory)
        env['existing_tests'] = reference(root, folder / 'existing-tests.json')
        save(folder / 'environment.json', env)
        statement = task['problem_statement'].encode('utf-8')
        (folder / 'problem_statement.md').write_bytes(statement)
        # Only public identity is sent to the writer; no rationale or old tests.
        binding = dict(task_id=task['task_id'], revision=task['revision'],
            base_commit=env['base_commit'], statement_sha256=digest(statement))
        save(folder / 'issue.json', binding)
        answers = root / 'evaluation-inputs' / eid
        answers.mkdir(parents=True)
        (answers / 'gold.patch').write_bytes(_artifact(bundle, package.gold['patch']).read_bytes())
        entries.append(dict(id=eid, task_id=safe_id(task['task_id']), revision=task['revision'],
            repository=env['repository'], image_ref=env['image_ref'], base_commit=env['base_commit'],
            statement_sha256=digest(statement), gold_sha256=digest((answers / 'gold.patch').read_bytes()),
            source_selection=str(selection), source_selection_sha256=digest(selection.read_bytes()),
            source_task_sha256=digest((bundle / selected['task_path']).read_bytes())))
    manifest = dict(source_run=str(source), sampling_seed=seed, tasks=entries)
    save(root / 'suite.json', manifest)
    return manifest


def reuse_suite(root, source):
    source = Path(source).resolve(strict=True)
    verify(source)
    suite = read(source / 'suite.json')
    for name in ('environments', 'evaluation-inputs'):
        shutil.copytree(source / name, root / name)
    suite['reused_from'] = str(source)
    save(root / 'suite.json', suite)
    return suite


def freeze_candidates(root, suite, path=None):
    """Labels are supplied judgments, never inferred from old grader success."""
    if path is None:
        old = root / 'evaluation-inputs/candidates.json'
        if not old.exists():
            save(old, [])
        return
    path = Path(path).resolve(strict=True)
    rows = read(path)
    if not isinstance(rows, list):
        raise ValueError('Candidate manifest must be a JSON array')
    tasks = {t['task_id'] for t in suite['tasks']}
    seen, frozen = set(), []
    for row in rows:
        if set(row) != {'task_id', 'id', 'label', 'path', 'sha256', 'reason'}:
            raise ValueError('Candidate requires task_id, id, label, path, sha256, reason')
        tid, pid = safe_id(row['task_id']), safe_id(row['id'])
        if tid not in tasks:
            raise ValueError('Candidate task is outside the frozen suite: ' + tid)
        if pid in {'baseline', 'gold'} or (tid, pid) in seen:
            raise ValueError('Duplicate or reserved candidate ID')
        if row['label'] not in {'known_bad', 'known_good', 'unreviewed'} or not row['reason'].strip():
            raise ValueError('Candidate needs a label and review reason')
        seen.add((tid, pid))
        raw = (path.parent / row['path']).read_bytes()
        if not raw.strip() or digest(raw) != row['sha256']:
            raise ValueError('Candidate patch is empty or SHA mismatched')
        target = root / 'evaluation-inputs/candidates' / tid / (pid + '.patch')
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(raw)
        frozen.append(dict(row, path=target.relative_to(root).as_posix()))
    save(root / 'evaluation-inputs/candidates.json', frozen)
