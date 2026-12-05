"""Standalone container-side collector. Uses only the Python standard library.

The adapter embeds this exact source in its export command. Never import local
repository modules or ask the model to implement the collector.
"""

import base64
import fnmatch
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile


FIELDS = {"draft_version", "problem_statement_file", "implementation_files", "hidden_test_files",
          "f2p_tests", "p2p_tests", "category", "rationale", "requirements_coverage", "design_evidence"}

PROTECTED_NAMES = {"conftest.py", "pytest.ini", "setup.cfg", "setup.py", "tox.ini",
                   "pyproject.toml", "Pipfile", "Pipfile.lock", "poetry.lock"}
PREPARATION_JOURNAL = Path('/tmp/taskpilot-environment-preparation.json')


def protected(path, existing_tests):
    parts = Path(path).parts
    return (path in {t.split("::")[0] for t in existing_tests}
            or any(p in {"test", "tests", "testing", ".git"} for p in parts)
            or Path(path).name in PROTECTED_NAMES
            or fnmatch.fnmatchcase(Path(path).name, "test_*.py")
            or fnmatch.fnmatchcase(Path(path).name, "requirements*.txt")
            or fnmatch.fnmatchcase(Path(path).name, "environment*.yml"))


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON key: " + key)
        result[key] = value
    return result


def decode(raw):
    return json.loads(raw, object_pairs_hook=unique_object,
                      parse_constant=lambda value: (_ for _ in ()).throw(ValueError("Nonfinite JSON")))


def strings(value):
    if not isinstance(value, list) or not value or any(not isinstance(s, str) or not s.strip() for s in value):
        raise ValueError("Expected a nonempty string list")
    if len(set(value)) != len(value):
        raise ValueError("Duplicate list entry")
    return value


def validate_design_evidence(value, *, protocol_version=1):
    """Check evidence using the trusted caller's protocol, never model selection."""
    def fields(item, required, optional=()):
        if not isinstance(item, dict) or not set(required) <= set(item) <= set(required) | set(optional):
            raise ValueError('Invalid design_evidence fields')

    def text(item):
        if not isinstance(item, str) or not item.strip():
            raise ValueError('Invalid design_evidence text')

    fields(value, {'schema_version', 'public', 'private'}, {'refinement'})
    if type(value['schema_version']) is not int or value['schema_version'] != protocol_version:
        raise ValueError('Invalid design_evidence schema_version')
    public = value['public']
    fields(public, {'observations', 'reproduction', 'expected_behavior', 'contract_sources'})
    for key in ('observations', 'expected_behavior', 'contract_sources'):
        strings(public[key])
    text(public['reproduction'])
    private = value['private']
    skill_key = 'proposed_skills' if protocol_version == 2 else 'learning_targets'
    fields(private, {'root_cause', 'repair_mechanism', skill_key})
    text(private['root_cause'])
    text(private['repair_mechanism'])
    targets = strings(private[skill_key])
    if len(targets) > (4 if protocol_version == 2 else 2) or any(target not in {'localization', 'semantic_diagnosis', 'integration', 'regression'}
                               for target in targets):
        raise ValueError('Invalid design_evidence learning_targets')
    if 'refinement' in value:
        refinement = value['refinement']
        fields(refinement, {'cause', 'evidence', 'adjustment'})
        if refinement['cause'] not in ('ambiguity', 'unfair_contract', 'localization', 'semantic_diagnosis',
                                       'integration', 'regression', 'budget_uncertain'):
            raise ValueError('Invalid design_evidence refinement cause')
        strings(refinement['evidence'])
        text(refinement['adjustment'])


def relative(value):
    if not isinstance(value, str) or value.startswith("/") or "\\" in value or any(ord(c) < 32 or ord(c) == 127 for c in value):
        raise ValueError("Invalid file path")
    if any(p in {"", ".", "..", ".git"} for p in value.split("/")):
        raise ValueError("Invalid path component")
    return value


def is_within(path, root):
    # This collector also runs in benchmark images with Python < 3.9.
    try:
        path.relative_to(root)
    except ValueError:
        return False
    return True


def regular_file(root, name):
    relative(name)
    path = root / name
    current = root
    for part in Path(name).parts:
        current = current / part
        if current.is_symlink():
            raise ValueError("Symlink in artifact path")
    if not path.is_file() or not is_within(path.resolve(), root.resolve()):
        raise ValueError("Missing regular artifact: " + name)
    return path


def coverage_warnings(candidate, p2p):
    """Diagnostic references never change the tests selected for grading."""
    selected = set(candidate["f2p_tests"]) | set(p2p)
    warnings = []
    for index, item in enumerate(candidate["requirements_coverage"], 1):
        unselected = [test for test in item["tests"] if test not in selected
                      and not any(actual.startswith(test + '[') for actual in selected)]
        if unselected:
            warnings.append(dict(level="warning", code="undeclared_requirement_tests",
                                 message="Requirement coverage references tests outside selected F2P/P2P",
                                 requirement_index=index, requirement=item["requirement"],
                                 test_ids=unselected))
    return warnings


def protocol(parameters):
    """Load only helper source delivered by the host's export_request."""
    spec = parameters.get('artifact_submission')
    if spec is None:
        return None
    namespace = {'__name__': 'taskpilot_embedded_next_protocol'}
    exec(compile(parameters['next_protocol_source'], '<trusted-next-protocol>', 'exec'), namespace)
    namespace['_spec'](spec)
    if parameters.get('input_manifest_sha256') is not None and spec['input_digest'] != parameters['input_manifest_sha256']:
        raise namespace['ProtocolError']('Submission input manifest mismatch', 'integrity_error', False)
    return namespace


def directory(value):
    path = Path(value).absolute()
    if any(current.is_symlink() for current in (path,) + tuple(path.parents)):
        raise ValueError('Symlink in collector directory path')
    path = path.resolve(strict=True)
    if not path.is_dir():
        raise ValueError('Collector root must be a directory')
    return path


def verify_inputs(parameters, repository, output):
    """Verify the host snapshot, not merely the digest claimed in a request."""
    if 'input_directory' not in parameters:
        if parameters.get('require_readonly_mount') or parameters.get('input_manifest_sha256'):
            raise ValueError('Missing input directory')
        return
    inputs = directory(parameters['input_directory'])
    if any(left == right or is_within(left, right) or is_within(right, left)
           for left, right in ((inputs, repository), (inputs, output))):
        raise ValueError('Collector directories must be separate')
    if parameters.get('require_readonly_mount'):
        readonly = False
        for line in Path('/proc/self/mountinfo').read_text().splitlines():
            row = line.split()
            if len(row) > 5:
                mount = re.sub(r'\\([0-7]{3})', lambda match: chr(int(match.group(1), 8)), row[4])
                if mount == str(inputs) and 'ro' in row[5].split(','):
                    readonly = True
        if not readonly:
            raise ValueError('Input must be an actual read-only mount')
    manifest_raw = regular_file(inputs, 'input-manifest.json').read_bytes()
    if hashlib.sha256(manifest_raw).hexdigest() != parameters.get('input_manifest_sha256'):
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
        if hashlib.sha256(regular_file(inputs, name).read_bytes()).hexdigest() != digest:
            raise ValueError('Snapshot digest changed')
    context = parameters['artifact_submission']['context']
    if 'problem_statement' in context:
        statement = regular_file(inputs, 'problem_statement.md').read_bytes()
        if statement != context['problem_statement'].encode('utf-8'):
            raise ValueError('Frozen input statement changed')
        if ('statement_sha256' in context
                and hashlib.sha256(statement).hexdigest() != context['statement_sha256']):
            raise ValueError('Frozen input statement SHA mismatch')


def native_changes(repository, parameters, git):
    """Only exact, intact preparation outputs can be excluded from changes."""
    if any(entry and entry[:1] != b'H' for entry in git('ls-files', '-v', '-z').split(b'\0')):
        raise ValueError('Repository index flags changed')
    changed = set()
    for entry in git('status', '--porcelain=v1', '-z', '--untracked-files=all',
                     '--ignore-submodules=none').split(b'\0'):
        if not entry:
            continue
        if any(c in entry[:2] for c in b'RCUD'):
            raise ValueError('Rename, deletion or conflict is unsupported')
        changed.add(relative(entry[3:].decode('utf-8')))
    journal = PREPARATION_JOURNAL
    if journal.exists() or journal.is_symlink():
        preparation = decode(regular_file(directory(journal.parent), journal.name).read_bytes())
        if not isinstance(preparation, dict):
            raise ValueError('Invalid environment preparation journal')
        before, after = preparation.get('before'), preparation.get('after')
        empty = hashlib.sha256(b'').hexdigest()
        if (preparation.get('status') != 'complete' or not isinstance(before, dict) or not isinstance(after, dict)
                or any(state.get('head') != parameters['base_commit'] or state.get('tracked') != empty
                       or state.get('staged') != empty for state in (before, after))):
            raise ValueError('Incomplete, modified or mismatched environment preparation')
        generated = preparation.get('generated_untracked')
        if not isinstance(generated, dict) or not isinstance(after.get('untracked'), dict):
            raise ValueError('Invalid preparation artifact inventory')
        tracked = {name.decode('utf-8') for name in git('ls-files', '-z').split(b'\0') if name}
        for name, expected in generated.items():
            path = regular_file(repository, name)
            if (name in tracked or not isinstance(expected, dict) or set(expected) != {'sha256', 'mode'}
                    or after['untracked'].get(name) != expected or type(expected['mode']) is not int
                    or hashlib.sha256(path.read_bytes()).hexdigest() != expected['sha256']
                    or path.stat().st_mode & 0o7777 != expected['mode']):
                raise ValueError('Preparation artifact changed: ' + name)
            changed.discard(name)
    return changed


def native_patch(repository, base, names, git, command_env):
    # An empty pathspec means the whole repository to Git. Never invoke it.
    if not names:
        return b''
    with tempfile.TemporaryDirectory(prefix='taskpilot-export-') as temp:
        env = dict(command_env, GIT_INDEX_FILE=str(Path(temp) / 'index'), GIT_LITERAL_PATHSPECS='1')
        git('read-tree', base, env=env)
        git('add', '--', *names, env=env)
        summary = git('diff', '--cached', '--summary', base, env=env).decode()
        if 'mode change' in summary or re.search(r'create mode (?!100644)', summary):
            raise ValueError('Unsupported file mode change')
        def diff():
            return git('-c', 'core.quotePath=true', 'diff', '--cached', '--binary', '--no-ext-diff',
                       '--no-textconv', '--no-renames', base, '--', *names, env=env)
        patch = diff()
        try:
            patch.decode('utf-8')
        except UnicodeDecodeError:
            # Git can classify non-UTF8 blobs without NUL as text. Force binary
            # only for these exact paths, then restore local attributes in finally.
            binary = []
            for name in names:
                contents = [regular_file(repository, name).read_bytes()]
                if git('ls-tree', base, '--', name):
                    contents.append(git('show', base + ':' + name))
                for content in contents:
                    try:
                        content.decode('utf-8')
                    except UnicodeDecodeError:
                        binary.append(name)
                        break
            if not binary:
                raise ValueError('Non-UTF8 patch has no identifiable binary file')
            attributes = Path(os.fsdecode(git('rev-parse', '--git-path', 'info/attributes').rstrip(b'\n')))
            if not attributes.is_absolute():
                attributes = repository / attributes
            if attributes.is_symlink() or (attributes.exists() and not attributes.is_file()):
                raise ValueError('Git attributes must be a regular file')
            original = attributes.read_bytes() if attributes.exists() else None
            attributes.parent.mkdir(parents=True, exist_ok=True)
            lines = []
            for name in binary:
                pattern = '/' + ''.join('\\' + c if c in '\\*?[' else c for c in name)
                lines.append(json.dumps(pattern, ensure_ascii=False) + ' -diff\n')
            try:
                attributes.write_bytes((original or b'') + b'\n' + ''.join(lines).encode('utf-8'))
                patch = diff()
                patch.decode('utf-8')
            finally:
                if original is None:
                    attributes.unlink()
                else:
                    attributes.write_bytes(original)
    if not patch:
        raise ValueError('Empty patch')
    return patch


def collect_role(parameters, wire, repository, output, git, command_env):
    spec = parameters['artifact_submission']
    role, context = spec['role'], spec['context']
    if role not in {'issue', 'tests', 'gold'}:
        raise wire['ProtocolError']('Unsupported generation role', 'invalid_context', False)
    try:
        directory(parameters['cwd'])
        directory(parameters['artifact_directory'])
        verify_inputs(parameters, repository, output)
        if context.get('binding', {}).get('base_commit', parameters['base_commit']) != parameters['base_commit']:
            raise ValueError('Submission binding differs from repository base')
        if context.get('input_manifest_sha256', spec['input_digest']) != spec['input_digest']:
            raise ValueError('Submission input manifest mismatch')
        changed = native_changes(repository, parameters, git)
    except (ValueError, OSError, KeyError, TypeError) as exc:
        raise wire['ProtocolError'](str(exc), 'integrity_error', False) from exc
    name = role + '.json'
    required, allowed = wire['ROLE_FILES'][role]
    names = {p.name for p in output.iterdir()}
    if not required - {'implementation.patch'} <= names:
        raise wire['ProtocolError']('Missing required artifacts', 'missing_required_artifacts')
    if not names <= allowed:
        raise wire['ProtocolError']('Unexpected artifacts', 'unexpected_artifacts')
    raw = regular_file(output, name).read_bytes()
    value = wire['role_document'](role, raw, context, [])
    impl = value['implementation_files'] if role == 'gold' else []
    tests = value['hidden_test_files'] if role == 'tests' else []
    for path in impl + tests:
        relative(path)
    existing = parameters['existing_test_ids']
    if 'existing_test_ids' in context and context['existing_test_ids'] != existing:
        raise wire['ProtocolError']('Conflicting trusted P2P inventory', 'integrity_error', False)
    pattern = Path(parameters['allowed_new_hidden_test_pattern']).name
    roots = parameters['allowed_implementation_roots']
    if any(protected(path, existing) or fnmatch.fnmatchcase(Path(path).name, pattern)
           or not any(root == '*' or path.startswith(root.rstrip('/') + '/') for root in roots) for path in impl):
        raise wire['ProtocolError']('Implementation outside allowed roots or modifies protected tests/config',
                                    'integrity_error', False)
    witness = context.get('counterexample_file') if role == 'tests' else None
    if witness is not None and value['issue_assessment']['decision'] == 'accept' and witness not in tests:
        raise wire['ProtocolError']('Repair must append the independent counterexample', 'missing_required_artifacts')
    for path in tests:
        if ((not fnmatch.fnmatchcase(Path(path).name, pattern) and path != witness)
                or Path(path).name in PROTECTED_NAMES or path in {test.split('::')[0] for test in existing}):
            raise ValueError('Hidden test filename does not match allowed pattern or is protected')
        if git('ls-tree', parameters['base_commit'], '--', path).strip():
            raise ValueError('Hidden test already exists at base')
        if path == witness and hashlib.sha256(regular_file(repository, path).read_bytes()).hexdigest() != context.get('counterexample_sha256'):
            raise wire['ProtocolError']('Independent counterexample bytes changed', 'metadata_conflict')
    if changed != set(impl + tests):
        raise wire['ProtocolError']('Declared files differ from working-tree changes: ' + repr(sorted(changed)),
                                    'integrity_error', False)
    try:
        for path in impl + tests:
            regular_file(repository, path)
    except (ValueError, OSError) as exc:
        raise wire['ProtocolError'](str(exc), 'integrity_error', False) from exc
    files = {name: raw}
    if role == 'issue':
        files['problem_statement.md'] = regular_file(output, 'problem_statement.md').read_bytes()
        categories = parameters['allowed_categories']
        if value['category'] not in categories:
            raise ValueError('Invalid category or rationale')
    for patch_name, paths in (('implementation.patch', impl), ('hidden-tests.patch', tests)):
        if paths:
            files[patch_name] = native_patch(repository, parameters['base_commit'], paths, git, command_env)
    # Model-supplied patch bytes are deliberately never read.
    result = dict(export_version=1, status='exported', files=[dict(name=key,
        content_b64=base64.b64encode(data).decode('ascii'), sha256=hashlib.sha256(data).hexdigest())
        for key, data in sorted(files.items())])
    return wire['normalize_export'](result, spec)


def collect(parameters):
    wire = protocol(parameters)
    repository = Path(parameters["cwd"]).resolve(strict=True)
    output = Path(parameters["artifact_directory"]).resolve(strict=True)
    if is_within(output, repository):
        raise ValueError("Artifact directory must be outside repository")
    command_env = dict(os.environ, GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL="/dev/null",
                       GIT_OPTIONAL_LOCKS="0")

    def git(*args, env=None):
        return subprocess.check_output(["git", "-c", "core.hooksPath=/dev/null", *args],
                                       cwd=repository, env=env or command_env, timeout=30)

    if wire is not None:
        command_env['GIT_LITERAL_PATHSPECS'] = '1'
    if git("rev-parse", "HEAD").decode().strip() != parameters["base_commit"]:
        if wire is not None:
            raise wire['ProtocolError']('Repository HEAD changed', 'integrity_error', False)
        raise ValueError("Repository HEAD changed")
    if wire is not None:
        return collect_role(parameters, wire, repository, output, git, command_env)
    problem = regular_file(output, "problem_statement.md").read_bytes()
    candidate_raw = regular_file(output, "candidate.json").read_bytes()
    candidate = decode(candidate_raw)
    required = FIELDS - {'p2p_tests', 'design_evidence'}
    if parameters.get('collect_all_hidden_tests'):
        required -= {'f2p_tests'}
    if not isinstance(candidate, dict) or not required <= set(candidate) <= FIELDS or type(candidate["draft_version"]) is not int or candidate["draft_version"] != 1:
        raise ValueError("Invalid candidate fields/version")
    if 'design_evidence' in candidate:
        validate_design_evidence(candidate['design_evidence'], protocol_version=2 if wire else 1)
    if candidate["problem_statement_file"] != "problem_statement.md" or not problem.decode().strip() or b"\x00" in problem:
        raise ValueError("Invalid problem statement")
    impl = [relative(s) for s in strings(candidate["implementation_files"])]
    tests = [relative(s) for s in strings(candidate["hidden_test_files"])]
    if set(impl) & set(tests):
        raise ValueError("Implementation and tests overlap")
    roots = parameters["allowed_implementation_roots"]
    if any(protected(s, parameters["existing_test_ids"]) or
           not any(r == "*" or s.startswith(r.rstrip("/") + "/") for r in roots) for s in impl):
        raise ValueError("Implementation outside allowed roots")
    # Legacy patterns may contain a directory prefix. Only their filename
    # component applies: projects can place new tests in their own layout.
    filename_pattern = Path(parameters["allowed_new_hidden_test_pattern"]).name
    if any(not fnmatch.fnmatchcase(Path(s).name, filename_pattern) for s in tests):
        raise ValueError("Hidden test filename does not match allowed pattern")
    for name in tests:
        if git("ls-tree", parameters["base_commit"], "--", name).strip():
            raise ValueError("Hidden test already exists at base")
    for name in impl + tests:
        regular_file(repository, name)
    # P2P selection belongs to the caller. Legacy author declarations never
    # determine coverage or grading; the exported copy receives the fixed IDs.
    f2p, p2p = (strings(candidate["f2p_tests"]) if not parameters.get('collect_all_hidden_tests') else []), strings(parameters["existing_test_ids"])
    if any(s.split("::")[0] not in tests or "::" not in s for s in f2p):
        raise ValueError("F2P does not reference declared tests")
    if set(f2p) & set(p2p):
        raise ValueError("F2P overlaps fixed P2P inventory")
    if candidate["category"] not in parameters["allowed_categories"] or not isinstance(candidate["rationale"], str) or not candidate["rationale"].strip():
        raise ValueError("Invalid category or rationale")
    coverage = candidate["requirements_coverage"]
    if not isinstance(coverage, list) or not coverage:
        raise ValueError("Missing requirement coverage")
    for item in coverage:
        if not isinstance(item, dict) or set(item) != {"requirement", "tests"} or not isinstance(item["requirement"], str) or not item["requirement"].strip():
            raise ValueError("Invalid requirement mapping")
        strings(item["tests"])
    warnings = []
    changed = set()
    for entry in git("status", "--porcelain=v1", "-z", "--untracked-files=all").split(b"\x00"):
        if not entry:
            continue
        if any(c in entry[:2] for c in b"RCUD"):
            raise ValueError("Rename, deletion or conflict is unsupported")
        changed.add(relative(entry[3:].decode("utf-8")))
    # Installation output belongs to the prepared baseline, not the author.
    journal = PREPARATION_JOURNAL
    if journal.exists():
        preparation = decode(journal.read_bytes())
        if preparation.get('status') != 'complete' or preparation['after']['head'] != parameters['base_commit']:
            if wire is not None:
                raise wire['ProtocolError']('Incomplete or mismatched environment preparation', 'integrity_error', False)
            raise ValueError('Incomplete or mismatched environment preparation')
        for name, expected in preparation.get('generated_untracked', {}).items():
            path = repository / relative(name)
            if (path.is_symlink() or not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected['sha256']
                    or path.stat().st_mode & 0o7777 != expected['mode']):
                raise ValueError('Preparation artifact changed: ' + name)
            changed.discard(name)
    if changed != set(impl + tests):
        raise ValueError("Declared files differ from working-tree changes: " + repr(sorted(changed)))

    # A temporary index includes untracked files without altering the real index.
    with tempfile.TemporaryDirectory(prefix="taskpilot-export-") as temp:
        env = dict(command_env, GIT_INDEX_FILE=str(Path(temp) / "index"))
        git("read-tree", parameters["base_commit"], env=env)
        git("add", "--", *impl, *tests, env=env)
        summary = git("diff", "--cached", "--summary", parameters["base_commit"], env=env).decode()
        if "mode change" in summary or re.search(r"create mode (?!100644)", summary):
            raise ValueError("Unsupported file mode change")
        patches = [git("diff", "--cached", "--binary", "--no-ext-diff", "--no-textconv", "--no-renames",
                       parameters["base_commit"], "--", *names, env=env) for names in (impl, tests)]
    if any(not patch for patch in patches):
        raise ValueError("Empty patch")
    if parameters.get('collect_all_hidden_tests'):
        # Classification belongs to independent validation. Export only bytes
        # and file declarations; never execute pytest or switch source states.
        candidate.pop('f2p_tests', None)
        warnings = []
    else:
        warnings = coverage_warnings(candidate, p2p)
    candidate["p2p_tests"] = list(p2p)
    candidate_raw = (json.dumps(candidate, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
    files = [("problem_statement.md", problem), ("candidate.json", candidate_raw),
             ("implementation.patch", patches[0]), ("hidden-tests.patch", patches[1])]
    result = dict(export_version=1, status="exported", files=[dict(name=name,
                content_b64=base64.b64encode(raw).decode("ascii"), sha256=hashlib.sha256(raw).hexdigest()) for name, raw in files])
    if warnings:
        result["warnings"] = warnings
    if wire is not None:
        result = wire['normalize_export'](result, parameters['artifact_submission'])
    return result


def main():
    try:
        result = collect(decode(sys.argv[1]))
    except (ValueError, FileNotFoundError, UnicodeError) as exc:
        result = dict(export_version=1, status="invalid_candidate", error=str(exc),
                      error_code=getattr(exc, 'code', 'invalid_schema'),
                      recoverable=getattr(exc, 'recoverable', True))
    except Exception as exc:
        result = dict(export_version=1, status="infra_error", error=f"{type(exc).__name__}: {exc}")
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
