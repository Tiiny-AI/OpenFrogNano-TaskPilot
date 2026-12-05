"""Standalone review collector; reviewer claims are not execution receipts."""

import base64
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys


PREPARATION_JOURNAL = Path('/tmp/taskpilot-environment-preparation.json')


def directory(value):
    path = Path(value).absolute()
    for current in (path,) + tuple(path.parents):
        if current.is_symlink():
            raise ValueError('Symlink in review directory path')
    path = path.resolve(strict=True)
    if not path.is_dir():
        raise ValueError('Review root must be a directory')
    return path


def artifact(root, name):
    if (not isinstance(name, str) or name.startswith('/') or '\\' in name
            or any(ord(c) < 32 or ord(c) == 127 for c in name)
            or any(p in {'', '.', '..', '.git'} for p in name.split('/'))):
        raise ValueError('Invalid artifact path')
    current = root
    for part in name.split('/'):
        current = current / part
        if current.is_symlink():
            raise ValueError('Symlink in review input/output')
    if not current.is_file():
        raise ValueError('Missing regular artifact: ' + name)
    return current


def read(root, name):
    return artifact(root, name).read_bytes()


def _unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError('Duplicate JSON key: ' + key)
        result[key] = value
    return result


def decode(raw):
    return json.loads(raw, object_pairs_hook=_unique,
        parse_constant=lambda value: (_ for _ in ()).throw(ValueError('Nonfinite JSON')))


def _preparation(repository, base_commit, git):
    """Allow only intact installation outputs from a completed preparation.

    The preparation program records before/after source state and fingerprints
    each generated untracked file. This is an exclusion list, never permission
    to change tracked files, the index, HEAD, or any other untracked file.
    """
    journal = PREPARATION_JOURNAL
    if not journal.exists() and not journal.is_symlink():
        return set()
    preparation = decode(read(directory(journal.parent), journal.name))
    if not isinstance(preparation, dict):
        raise ValueError('Invalid environment preparation journal')
    before, after = preparation.get('before'), preparation.get('after')
    empty = hashlib.sha256(b'').hexdigest()
    if (preparation.get('status') != 'complete' or not isinstance(before, dict) or not isinstance(after, dict)
            or any(state.get('head') != base_commit or state.get('tracked') != empty or state.get('staged') != empty
                   for state in (before, after))):
        raise ValueError('Incomplete, modified or mismatched environment preparation')
    generated = preparation.get('generated_untracked')
    if not isinstance(generated, dict) or not isinstance(after.get('untracked'), dict):
        raise ValueError('Invalid preparation artifact inventory')
    tracked = {name.decode('utf-8') for name in git('ls-files', '-z').split(b'\0') if name}
    for name, expected in generated.items():
        path = artifact(repository, name)
        if (name in tracked or not isinstance(expected, dict) or set(expected) != {'sha256', 'mode'}
                or after['untracked'].get(name) != expected or type(expected['mode']) is not int
                or hashlib.sha256(path.read_bytes()).hexdigest() != expected['sha256']
                or path.stat().st_mode & 0o7777 != expected['mode']):
            raise ValueError('Preparation artifact changed: ' + name)
    return set(generated)


def protocol(parameters):
    if parameters.get('artifact_submission') is None:
        return None
    namespace = {'__name__': 'taskpilot_embedded_next_protocol'}
    exec(compile(parameters['next_protocol_source'], '<trusted-next-protocol>', 'exec'), namespace)
    spec = parameters['artifact_submission']
    namespace['_spec'](spec)
    if spec['input_digest'] != parameters['input_manifest_sha256']:
        raise namespace['ProtocolError']('Submission input manifest mismatch', 'integrity_error', False)
    return namespace


def collect(parameters):
    wire = protocol(parameters)
    repository = directory(parameters['cwd'])
    inputs = directory(parameters['input_directory'])
    output = directory(parameters['artifact_directory'])
    roots = (repository, inputs, output)
    if any(left == right or left in right.parents or right in left.parents
           for index, left in enumerate(roots) for right in roots[index + 1:]):
        raise ValueError('Review directories must be separate and outside repository')
    readonly = False
    if parameters.get('require_readonly_mount'):
        for line in Path('/proc/self/mountinfo').read_text().splitlines():
            fields = line.split()
            if len(fields) > 5:
                mount = re.sub(r'\\([0-7]{3})', lambda match: chr(int(match.group(1), 8)), fields[4])
                if mount == str(inputs) and 'ro' in fields[5].split(','):
                    readonly = True
        if not readonly:
            raise ValueError('Review input must be an actual read-only mount')
    command_env = dict(os.environ, GIT_CONFIG_NOSYSTEM='1', GIT_CONFIG_GLOBAL='/dev/null',
                       GIT_OPTIONAL_LOCKS='0', GIT_LITERAL_PATHSPECS='1')
    def git(*args):
        return subprocess.check_output(['git', '-c', 'core.hooksPath=/dev/null', *args],
                                       cwd=repository, env=command_env, timeout=30)
    if git('rev-parse', 'HEAD').decode().strip() != parameters['base_commit']:
        raise ValueError('Repository HEAD changed')
    # Assume-unchanged/skip-worktree flags could otherwise hide tracked edits.
    if any(entry and entry[:1] != b'H' for entry in git('ls-files', '-v', '-z').split(b'\0')):
        raise ValueError('Reviewer modified repository index flags')
    generated = _preparation(repository, parameters['base_commit'], git)
    for entry in git('status', '--porcelain=v1', '-z', '--untracked-files=all', '--ignore-submodules=none').split(b'\0'):
        if entry and (entry[:3] != b'?? ' or entry[3:].decode('utf-8') not in generated):
            raise ValueError('Reviewer modified repository; use a disposable checkout outside it')
    manifest_raw = read(inputs, 'input-manifest.json')
    if hashlib.sha256(manifest_raw).hexdigest() != parameters['input_manifest_sha256']:
        raise ValueError('Input manifest changed')
    manifest = decode(manifest_raw)
    if not isinstance(manifest, dict) or not isinstance(manifest.get('files'), dict):
        raise ValueError('Invalid snapshot manifest')
    actual = set()
    for path in inputs.rglob('*'):
        if path.is_symlink() or not (path.is_dir() or path.is_file()):
            raise ValueError('Symlink or nonregular entry in snapshot')
        if path.is_file():
            actual.add(path.relative_to(inputs).as_posix())
    if actual != set(manifest['files']) | {'input-manifest.json'}:
        raise ValueError('Snapshot inventory changed')
    for name, digest in manifest['files'].items():
        if hashlib.sha256(read(inputs, name)).hexdigest() != digest:
            raise ValueError('Snapshot digest changed')
    names = {p.name for p in output.iterdir()}
    if wire is not None:
        required, allowed = wire['ROLE_FILES'][parameters['artifact_submission']['role']]
    else:
        required, allowed = output_files(parameters.get('output_kind'))
        if not required <= names or not names <= allowed:
            raise ValueError('Review output whitelist violated')
    if not required <= names:
        error = 'missing_required_artifacts: ' + repr(sorted(required - names))
        if wire is not None:
            raise wire['ProtocolError'](error, 'missing_required_artifacts')
        raise ValueError(error)
    if not names <= allowed:
        error = 'unexpected_artifacts: ' + repr(sorted(names - allowed))
        if wire is not None:
            raise wire['ProtocolError'](error, 'unexpected_artifacts')
        raise ValueError(error)
    files = []
    for name in sorted(names):
        try:
            raw = read(output, name)
            if not raw.decode('utf-8').strip() or b'\x00' in raw:
                raise ValueError('Review artifact must be nonempty text')
        except (ValueError, FileNotFoundError, UnicodeError) as exc:
            if wire is not None:
                raise wire['ProtocolError'](str(exc), 'invalid_schema') from exc
            raise
        files.append(dict(name=name, content_b64=base64.b64encode(raw).decode('ascii'),
                          sha256=hashlib.sha256(raw).hexdigest()))
    result = dict(export_version=1, status='exported', files=files,
                  input_access=dict(readonly_mount=readonly, verified_files=len(manifest['files'])))
    if wire is not None:
        result = wire['normalize_export'](result, parameters['artifact_submission'])
    return result


def output_files(kind=None):
    if kind is None:
        return {'review.json'}, {'review.json', 'counterexample.py'}
    raise ValueError('Unsupported review output kind')


def diagnostics(parameters):
    """Retain safe semantic wire bytes on failure, never as accepted artifacts."""
    result = []
    try:
        root = directory(parameters['artifact_directory'])
        for name in ('review.json',):
            if (root / name).exists() and not (root / name).is_symlink():
                raw = read(root, name)
                result.append(dict(name=name, content_b64=base64.b64encode(raw).decode('ascii'),
                                   sha256=hashlib.sha256(raw).hexdigest()))
    except (OSError, ValueError, KeyError):
        pass
    return result


def main():
    parameters = {}
    try:
        parameters = decode(sys.argv[1])
        result = collect(parameters)
    except (ValueError, FileNotFoundError, UnicodeError) as exc:
        v2 = parameters.get('artifact_submission') is not None
        result = dict(export_version=1, status='invalid_candidate', error=str(exc),
                      error_code=getattr(exc, 'code', 'integrity_error' if v2 else 'invalid_schema'),
                      recoverable=getattr(exc, 'recoverable', not v2), diagnostic_files=diagnostics(parameters))
    except Exception as exc:
        result = dict(export_version=1, status='infra_error', error=f'{type(exc).__name__}: {exc}')
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))


if __name__ == '__main__':
    main()
