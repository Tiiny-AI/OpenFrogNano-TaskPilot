"""Minimal published tasks, independent of TaskPilot run files and controllers."""

from copy import deepcopy
from pathlib import Path
import re
import shlex

from swe_grader.protocol import (ABS, ID, TEXT, ProtocolError, check_request, decode,
                                 is_dataset_request, sha, shape)


TASK_KEYS = {'task_id', 'environment_id', 'base_commit', 'docker_image', 'cwd', 'docker_init_command'}
GRADING_KEYS = {'f2p_tests', 'p2p_tests', 'commands', 'result_parser'}


def dataset_file(root, relative):
    """Published files are actual files under the configured root, never links."""
    path = root / relative
    for entry in (path, *path.parents):
        if entry == root:
            break
        if entry.is_symlink():
            raise ProtocolError('dataset_path', 'Dataset files cannot be symbolic links', 403)
    try:
        resolved = path.resolve(strict=True)
        if not resolved.is_relative_to(root) or not resolved.is_file():
            raise ProtocolError('dataset_path', 'File outside dataset root', 403)
        return resolved
    except OSError as exc:
        raise ProtocolError('dataset_unavailable', str(exc), 503) from exc


def unwrap_initialization(command):
    """Run init in the shell whose environment Hermes/the grader captures."""
    if command.startswith('bash -lc '):
        args = shlex.split(command)
        if len(args) != 3 or args[:2] != ['bash', '-lc']:
            raise ProtocolError('dataset_initialization', 'Invalid bash -lc initialization')
        return args[2]
    return command


def load_rows(root):
    """Read only the solver-visible JSONL. No grading materials enter an agent."""
    root = Path(root).resolve(strict=True)
    rows = {}
    with dataset_file(root, 'train.jsonl').open(encoding='utf-8') as stream:
        for number, line in enumerate(stream, 1):
            row = decode(line)
            if not isinstance(row, dict) or set(row) != {'prompt', 'task'}:
                raise ProtocolError('dataset_row', f'Invalid row {number}')
            shape(row['prompt'], TEXT, 'prompt')
            task = row['task']
            if not isinstance(task, dict) or set(task) != TASK_KEYS:
                raise ProtocolError('dataset_task', f'Invalid task fields in row {number}')
            for key in ('task_id', 'environment_id'):
                shape(task[key], ID, key)
            for key in ('cwd',):
                shape(task[key], ABS, key)
            shape(task['docker_init_command'], TEXT, 'docker_init_command')
            unwrap_initialization(task['docker_init_command'])
            if (not isinstance(task['base_commit'], str)
                    or not re.fullmatch(r'[0-9a-f]{40}', task['base_commit'])
                    or not isinstance(task['docker_image'], str)
                    or not re.fullmatch(r'[^\s@]+@sha256:[0-9a-f]{64}', task['docker_image'])):
                raise ProtocolError('dataset_environment', 'Require pinned commit and image digest')
            if task['task_id'] in rows:
                raise ProtocolError('dataset_duplicate', 'Duplicate published task_id')
            rows[task['task_id']] = row
    if not rows:
        raise ProtocolError('dataset_empty', 'No training rows')
    return rows


def load_grading(root, task_id):
    directory = f'grading/{task_id}'
    grading = decode(dataset_file(root, directory + '/grading.json').read_bytes())
    if not isinstance(grading, dict) or not GRADING_KEYS <= set(grading) <= GRADING_KEYS | {'authored_tests', 'hidden_test_files'}:
        raise ProtocolError('dataset_grading', 'Invalid grading fields')
    for key in ('f2p_tests', 'p2p_tests'):
        tests = grading[key]
        if not isinstance(tests, list) or not tests:
            raise ProtocolError('test_selection', 'Require nonempty F2P/P2P')
        for test in tests:
            shape(test, TEXT, key)
        if len(set(tests)) != len(tests):
            raise ProtocolError('test_selection', 'Duplicate test')
    if set(grading['f2p_tests']) & set(grading['p2p_tests']):
        raise ProtocolError('test_selection', 'F2P and P2P overlap')
    commands = grading['commands']
    if not isinstance(commands, dict) or set(commands) != {'f2p', 'p2p'}:
        raise ProtocolError('dataset_grading', 'Require F2P/P2P commands')
    for command in commands.values():
        shape(command, TEXT, 'test command')
    if grading['result_parser'] not in {'pytest-junit-v1', 'pytest-harness-v1'}:
        raise ProtocolError('result_parser', 'Unsupported result parser')
    from swe_grader.authored_tests import check_selection
    check_selection(grading)
    hidden = dataset_file(root, directory + '/hidden-tests.patch').read_bytes()
    return grading, hidden


class DatasetResourceLoader:
    """Freeze dataset resources at startup; authorize each new solver patch."""

    def __init__(self, datasets, patch_roots):
        if not isinstance(datasets, dict) or not datasets:
            raise ValueError('datasets must map aliases to dataset directories')
        self.patch_roots = tuple(Path(root).resolve(strict=True) for root in patch_roots)
        if not self.patch_roots or any(not root.is_dir() for root in self.patch_roots):
            raise ValueError('Configure existing patch_roots for submitted solver patches')
        self.tasks = {}
        for alias, configured in datasets.items():
            shape(alias, ID, 'dataset alias')
            root = Path(configured).resolve(strict=True)
            for task_id, row in load_rows(root).items():
                task = row['task']
                environment = dict(image_ref=task['docker_image'], base_commit=task['base_commit'],
                                   cwd=task['cwd'], initialization=[dict(shell='bash', command=
                                       unwrap_initialization(task['docker_init_command']))])
                grading, hidden = load_grading(root, task_id)
                self.tasks[alias, task_id] = environment, grading, hidden

    def load(self, request):
        from swe_grader.resources import Snapshot
        check_request(request)
        if not is_dataset_request(request):
            raise ProtocolError('request_route', 'Dataset request required')
        try:
            environment, grading, hidden = self.tasks[request['dataset'], request['task_id']]
        except KeyError as exc:
            raise ProtocolError('dataset_task', 'Unknown dataset/task_id', 404) from exc
        patch = None
        if request['patch_ref'] is not None:
            ref = request['patch_ref']
            try:
                path = Path(ref['path']).resolve(strict=True)
                if not any(path.is_relative_to(root) for root in self.patch_roots) or not path.is_file():
                    raise ProtocolError('resource_path', 'Patch outside configured patch_roots', 403)
                patch = path.read_bytes()
            except OSError as exc:
                raise ProtocolError('resource_unavailable', str(exc), 503) from exc
            if sha(patch) != ref['sha256']:
                raise ProtocolError('resource_hash', 'Patch digest mismatch', 422)
        return Snapshot(deepcopy(environment), deepcopy(grading), None, hidden, patch)
