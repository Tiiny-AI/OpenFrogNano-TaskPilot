"""Standalone complete-revision bootstrap/collector; only trusted embedded sources are used.

The parent snapshot is read-only. Original hidden files are reconstructed with
Git, not decoded as text: binary patches and arbitrary file bytes stay intact.
"""

import fnmatch
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


OUTPUT_FILES = {'problem_statement.md', 'candidate.json', 'implementation.patch', 'hidden-tests.patch'}


def _source(source):
    namespace = {'__name__': 'taskpilot_embedded_exporter'}
    exec(compile(source, '<trusted-taskpilot-exporter>', 'exec'), namespace)
    return namespace


def _root(value):
    path = Path(value).absolute()
    for current in (path,) + tuple(path.parents):
        if current.is_symlink():
            raise ValueError('Symlink in directory path')
    path = path.resolve(strict=True)
    if not path.is_dir():
        raise ValueError('Expected a directory')
    return path


def verify_inputs(parameters):
    """Verify the actual mount, complete inventory and all snapshot digests."""
    support = _source(parameters['exporter_source'])
    inputs = _root(parameters['input_directory'])
    readonly = False
    if parameters.get('require_readonly_mount'):
        for line in Path('/proc/self/mountinfo').read_text().splitlines():
            fields = line.split()
            if len(fields) > 5 and fields[4] == str(inputs) and 'ro' in fields[5].split(','):
                readonly = True
        if not readonly:
            raise ValueError('Teacher input must be an actual read-only mount')
    raw = support['regular_file'](inputs, 'input-manifest.json').read_bytes()
    if hashlib.sha256(raw).hexdigest() != parameters['input_manifest_sha256']:
        raise ValueError('Input manifest changed')
    manifest = support['decode'](raw)
    if not isinstance(manifest, dict) or not isinstance(manifest.get('files'), dict):
        raise ValueError('Invalid input manifest')
    actual = set()
    for path in inputs.rglob('*'):
        if path.is_symlink() or not (path.is_dir() or path.is_file()):
            raise ValueError('Nonregular input snapshot entry')
        if path.is_file():
            actual.add(path.relative_to(inputs).as_posix())
    if actual != set(manifest['files']) | {'input-manifest.json'}:
        raise ValueError('Input snapshot file inventory changed')
    for name, digest in manifest['files'].items():
        raw = support['regular_file'](inputs, name).read_bytes()
        if hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError('Read-only resource changed: ' + name)
    return inputs, support, dict(readonly_mount=readonly, verified_files=len(manifest['files']))


def _parent(inputs, support, parameters):
    def read(name):
        return support['regular_file'](inputs, 'parent/' + support['relative'](name)).read_bytes()
    task = support['decode'](read('task.json'))
    if (task['task_id'], task['revision']) != (parameters['parent_task_id'], parameters['parent_revision']):
        raise ValueError('Parent task identity changed')
    environment_raw = read(task['environment_ref']['path'])
    if hashlib.sha256(environment_raw).hexdigest() != task['environment_ref']['sha256']:
        raise ValueError('Parent environment digest mismatch')
    environment = support['decode'](environment_raw)
    if environment['base_commit'] != parameters['base_commit']:
        raise ValueError('Parent base commit changed')
    inventory_raw = read(environment['existing_tests']['path'])
    if hashlib.sha256(inventory_raw).hexdigest() != environment['existing_tests']['sha256']:
        raise ValueError('Parent inventory digest mismatch')
    if support['decode'](inventory_raw)['tests'] != parameters['existing_test_ids']:
        raise ValueError('Original environment P2P inventory changed')
    patches = []
    for field, patch_field in (('gold_patch_ref', 'patch'), ('grading_ref', 'hidden_test_patch')):
        resource = support['decode'](read(task[field]['path']))
        if (resource['resource_id'], resource['revision']) != (task[field]['resource_id'], task[field]['revision']):
            raise ValueError('Parent resource identity changed')
        patch = read(resource[patch_field]['path'])
        if hashlib.sha256(patch).hexdigest() != resource[patch_field]['sha256']:
            raise ValueError('Parent patch digest mismatch')
        patches.append(patch)
    statement = read('problem_statement.md')
    if statement != task['problem_statement'].encode('utf-8'):
        raise ValueError('Parent statement mismatch')
    candidate = support['decode'](read('generation/candidate.json'))
    return statement, candidate, patches


def _regression(inputs, support, original_names):
    review = support['decode'](support['regular_file'](inputs, 'review.json').read_bytes())
    name = support['relative'](review['counterexample']['test_file'])
    if name in original_names:
        raise ValueError('Counterexample regression must be a new hidden file')
    return name, support['regular_file'](inputs, 'counterexample.py').read_bytes()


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


def prepare(parameters):
    """Bootstrap the complete parent gold and hidden tests before authoring."""
    inputs, support, _ = verify_inputs(parameters)
    repository, output = _root(parameters['cwd']), _root(parameters['artifact_directory'])
    if support['is_within'](inputs, repository) or support['is_within'](output, repository):
        raise ValueError('Repair directories must be outside repository')
    if _git(repository, 'rev-parse', 'HEAD').decode().strip() != parameters['base_commit']:
        raise ValueError('Repository HEAD changed')
    statement, candidate, patches = _parent(inputs, support, parameters)
    for patch in patches:
        _git(repository, 'apply', '--binary', '-', input=patch)
    candidate = dict(candidate)
    for field in ('f2p_tests', 'p2p_tests', 'authored_tests'):
        candidate.pop(field, None)
    if parameters.get('operation', 'quality_repair') == 'quality_repair':
        regression, raw = _regression(inputs, support, candidate['hidden_test_files'])
        target = repository / regression
        if target.exists() or target.is_symlink():
            raise ValueError('Counterexample regression already exists')
        for parent in target.parents:
            if parent == repository:
                break
            if parent.is_symlink():
                raise ValueError('Symlink in counterexample path')
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open('xb') as stream:
            stream.write(raw)
        candidate['hidden_test_files'] = list(candidate['hidden_test_files']) + [regression]
    for name, raw in (('problem_statement.md', statement), ('candidate.json',
                      (json.dumps(candidate, ensure_ascii=False, indent=2) + '\n').encode())):
        with (output / name).open('xb') as stream:
            stream.write(raw)


def validate_hidden_pattern(names, regression, pattern):
    """Only the exact independently reviewed regression bypasses the pattern."""
    filename_pattern = Path(pattern).name
    if any(name != regression and not fnmatch.fnmatchcase(Path(name).name, filename_pattern)
           for name in names):
        raise ValueError('Hidden test filename does not match allowed pattern')


def collect(parameters):
    inputs, support, access = verify_inputs(parameters)
    repository, output = _root(parameters['cwd']), _root(parameters['artifact_directory'])
    if (support['is_within'](inputs, repository) or support['is_within'](output, repository)
            or support['is_within'](output, inputs) or support['is_within'](inputs, output)):
        raise ValueError('Repair directories must be separate and outside repository')
    statement, parent_candidate, patches = _parent(inputs, support, parameters)
    if {path.name for path in output.iterdir()} - OUTPUT_FILES:
        raise ValueError('Only standard repair output files may be produced')
    for path in output.iterdir():
        support['regular_file'](output, path.name)
    repair = parameters.get('operation', 'quality_repair') == 'quality_repair'
    if repair and support['regular_file'](output, 'problem_statement.md').read_bytes() != statement:
        raise ValueError('Quality repair must preserve the statement byte-for-byte')
    candidate = support['decode'](support['regular_file'](output, 'candidate.json').read_bytes())
    original = [support['relative'](name) for name in support['strings'](parent_candidate['hidden_test_files'])]
    current = [support['relative'](name) for name in support['strings'](candidate['hidden_test_files'])]
    if repair:
        if not set(original) <= set(current):
            raise ValueError('Cannot remove original hidden files')
        regression, regression_raw = _regression(inputs, support, original)
        if (regression not in current or
                support['regular_file'](repository, regression).read_bytes() != regression_raw):
            raise ValueError('Repair must append the exact independent counterexample regression')
        contents = hidden_contents(repository, parameters['base_commit'], patches[1], original)
        for name, raw in contents.items():
            if support['regular_file'](repository, name).read_bytes() != raw:
                raise ValueError('Original hidden file changed: ' + name)
        validate_hidden_pattern(current, regression, parameters['allowed_new_hidden_test_pattern'])
    else:
        # Current generated tests may change; existing repository tests remain
        # protected by the standard base-relative exporter.
        old_quality = [name for name in original if Path(name).name.startswith('test_taskpilot_quality_')]
        validate_hidden_pattern([name for name in current if name not in old_quality], None,
                                parameters['allowed_new_hidden_test_pattern'])
    # The standard exporter accepts a single glob, not a union with one exact
    # reviewed path. Broaden it only after every other name passed the original
    # pattern; all remaining standard path, inventory and Git checks still run.
    result = support['collect'](dict(parameters, collect_all_hidden_tests=True,
                                    allowed_new_hidden_test_pattern='*'))
    result['input_access'] = access
    return result


def main():
    try:
        result = collect(json.loads(sys.argv[1]))
    except (ValueError, FileNotFoundError, UnicodeError) as exc:
        result = dict(export_version=1, status='invalid_candidate', error=str(exc),
                      error_code=getattr(exc, 'code', 'invalid_schema'),
                      recoverable=getattr(exc, 'recoverable', True))
    except Exception as exc:
        result = dict(export_version=1, status='infra_error', error='%s: %s' % (type(exc).__name__, exc))
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))


if __name__ == '__main__':
    main()
