"""Verify revision paths and recover exact hidden-test bytes from Git patches."""

import fnmatch
import os
from pathlib import Path
import subprocess
import tempfile


OUTPUT_FILES = {'problem_statement.md', 'candidate.json', 'implementation.patch', 'hidden-tests.patch'}


def _root(value):
    path = Path(value).absolute()
    for current in (path,) + tuple(path.parents):
        if current.is_symlink():
            raise ValueError('Symlink in directory path')
    path = path.resolve(strict=True)
    if not path.is_dir():
        raise ValueError('Expected a directory')
    return path


def _git(repository, *args, **kwargs):
    env = kwargs.pop('env', None)
    return subprocess.check_output(['git', '-c', 'core.hooksPath=/dev/null', *args],
        cwd=repository, timeout=30, env=env or _git_env(), **kwargs)


def _git_env():
    return dict(os.environ, GIT_CONFIG_NOSYSTEM='1', GIT_CONFIG_GLOBAL='/dev/null', GIT_OPTIONAL_LOCKS='0')


def hidden_contents(repository, base_commit, patch, names):
    """Apply a complete hidden patch to a private index; require new regular files."""
    with tempfile.TemporaryDirectory(prefix='taskpilot-repair-index-') as directory:
        env = dict(_git_env(), GIT_INDEX_FILE=str(Path(directory) / 'index'))
        _git(repository, 'read-tree', base_commit, env=env)
        try:
            _git(repository, 'apply', '--cached', '--binary', '-', input=patch, env=env)
        except subprocess.CalledProcessError as exc:
            raise ValueError('Invalid hidden-test patch') from exc
        entries = _git(repository, 'diff', '--cached', '--name-status', '-z', '--no-renames', base_commit, env=env).split(b'\0')
        changed = {}
        for index in range(0, len(entries) - 1, 2):
            status, name = entries[index:index + 2]
            if status != b'A':
                raise ValueError('Hidden patch must only add new files')
            changed[name.decode('utf-8')] = None
        if set(changed) != set(names):
            raise ValueError('Hidden patch differs from declared hidden files')
        contents = {}
        for name in names:
            entry = _git(repository, 'ls-files', '--stage', '-z', '--', name, env=env)
            if not entry.startswith(b'100644 '):
                raise ValueError('Hidden tests must be regular nonexecutable files')
            contents[name] = _git(repository, 'show', ':' + name, env=env)
        return contents


def validate_hidden_pattern(names, regression, pattern):
    """Only the exact independently reviewed regression bypasses the pattern."""
    filename_pattern = Path(pattern).name
    if any(name != regression and not fnmatch.fnmatchcase(Path(name).name, filename_pattern)
           for name in names):
        raise ValueError('Hidden test filename does not match allowed pattern')
