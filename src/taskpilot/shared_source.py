"""Shared, pinned program snapshots; rsync metadata comparison, no file hashes."""

import fcntl
import json
import os
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory
from datetime import datetime, timezone
import uuid

from taskpilot.contracts import ContractError


EXCLUDES = ('.git', '__pycache__', '.venv', 'venv', 'node_modules', '.pytest_cache',
            '.pytest-cache', '.ruff_cache', '.mypy_cache', '.cache', '.env*', '*.pem',
            '*.key', 'auth.json', '.hermes', '.hermes-runtime', 'logs', 'wheels',
            'apps', 'website', 'ui-tui', 'tests', 'data/trajectory_lab', '.claude', '.plans')


def _write(path, value):
    with path.open('x') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write('\n')


def _origins(origins):
    if not isinstance(origins, dict) or not origins:
        raise ContractError('Source origins must be a nonempty component/path mapping')
    result = {}
    for name, path in origins.items():
        if (not isinstance(name, str) or name == 'source-build.json'
                or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', name)):
            raise ContractError('Invalid source component name')
        resolved = Path(path).resolve(strict=True)
        if not resolved.is_dir():
            raise ContractError('Source component is not a directory: ' + name)
        result[name] = str(resolved)
    return result


def _rsync(origin, destination, *, compare=False):
    command = ['rsync', '-rlt', *['--exclude=' + pattern for pattern in EXCLUDES]]
    if compare:
        command += ['--dry-run', '--delete', '--itemize-changes', '--out-format=%i']
    result = subprocess.run([*command, str(origin) + '/', str(destination) + '/'],
                            capture_output=True, text=True)
    if result.returncode:
        raise ContractError('Source rsync failed: ' + result.stderr.strip())
    return not result.stdout.strip() if compare else None


def _snapshot_id():
    return datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ-') + uuid.uuid4().hex[:8]


def _publish(output, tree, snapshot_id, origins):
    destination = output / snapshot_id
    _write(tree / 'source-build.json', dict(snapshot_id=snapshot_id, origins=origins,
           components=sorted(origins), comparison='rsync-size-mtime', per_file_hashes=False))
    tree.rename(destination)
    reference = dict(path=str(destination), snapshot_id=snapshot_id)
    temporary = output / ('.current-' + uuid.uuid4().hex + '.json')
    _write(temporary, reference)
    temporary.replace(output / 'current.json')
    return reference


def prepare_sources(origins, output):
    """Reuse unchanged components, copy changed ones, then atomically publish.

    Comparison walks filenames/size/mtime only; it does not open source contents
    or read native libraries. Deliberately preserving both size and mtime after
    editing a file is outside this cache's change-detection guarantee.
    """
    origins, output = _origins(origins), Path(output).resolve()
    if any(output.is_relative_to(Path(origin)) for origin in origins.values()):
        raise ContractError('Shared cache cannot be inside a source component')
    output.mkdir(parents=True, exist_ok=True)
    with (output / '.prepare.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        current = output / 'current.json'
        previous = json.loads(current.read_text()) if current.exists() else None
        previous_root = Path(previous['path']) if previous else None
        if previous_root is not None and previous_root.parent != output:
            raise ContractError('Current source snapshot must be inside the shared cache')
        unchanged = {name: previous_root is not None and (previous_root / name).is_dir()
                     and (Path(origin) == (previous_root / name).resolve()
                          or _rsync(origin, previous_root / name, compare=True))
                     for name, origin in origins.items()}
        if previous and all(unchanged.values()):
            metadata = json.loads((previous_root / 'source-build.json').read_text())
            if metadata['components'] == sorted(origins):
                return previous
        with TemporaryDirectory(prefix='.building-', dir=output) as staging:
            tree = Path(staging) / 'source'
            tree.mkdir()
            for name, origin in origins.items():
                if unchanged[name]:
                    (tree / name).symlink_to((previous_root / name).resolve(), target_is_directory=True)
                else:
                    _rsync(origin, tree / name)
            return _publish(output, tree, _snapshot_id(), origins)


def adopt_sources(source, output, origins):
    """Move an existing, stopped run's snapshot once; no copying or hashing."""
    source, output = Path(source).absolute(), Path(output).resolve()
    origins = _origins(origins)
    if source.is_symlink() or not source.is_dir() or output.is_relative_to(source):
        raise ContractError('Adoption requires a physical source directory outside the shared cache')
    if any(not (source / name).is_dir() for name in origins):
        raise ContractError('Adopted source is missing a component')
    output.mkdir(parents=True, exist_ok=True)
    with (output / '.prepare.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if (output / 'current.json').exists():
            raise ContractError('Shared source already exists; do not adopt over it')
        return _publish(output, source, _snapshot_id(), origins)


def bind_sources(run_root, reference):
    """Pin a new run's source symlink; never overwrite a prior run's binding."""
    run_root, source = Path(run_root).resolve(), Path(reference['path']).resolve(strict=True)
    metadata = json.loads((source / 'source-build.json').read_text())
    if metadata['snapshot_id'] != reference['snapshot_id']:
        raise ContractError('Source snapshot identity mismatch')
    run_root.mkdir(parents=True, exist_ok=True)
    record, link = run_root / 'source-ref.json', run_root / 'source'
    if record.exists() and json.loads(record.read_text()) != reference:
        raise ContractError('Run already binds a different source snapshot')
    if link.exists() or link.is_symlink():
        if not link.is_symlink() or link.resolve() != source:
            raise ContractError('Run source already exists; refusing to overwrite')
    else:
        link.symlink_to(os.path.relpath(source, run_root), target_is_directory=True)
    if not record.exists():
        _write(record, reference)
    return reference
