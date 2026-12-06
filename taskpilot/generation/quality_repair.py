"""Quality repair from pre/post-review, exporting a complete immutable revision."""

from pathlib import Path
import subprocess
import tempfile

from taskpilot.contracts import ContractError, load_task_package, validate_document
from taskpilot.contracts.bundle import _artifact, read_json_file
from taskpilot.generation import exporter, revision_files
from taskpilot.generation.environments import encoded


def _hidden(patch, names):
    # Hidden files are additions relative to base. An empty private Git tree is
    # enough to reconstruct their bytes, without the remote source checkout.
    with tempfile.TemporaryDirectory(prefix='taskpilot-repair-hidden-') as directory:
        root = Path(directory)
        subprocess.check_output(['git', 'init', '-q', str(root)], env=revision_files._git_env(), timeout=30)
        tree = revision_files._git(root, 'hash-object', '-t', 'tree', '-w', '--stdin', input=b'').decode().strip()
        return revision_files.hidden_contents(root, tree, patch, names)


def build_revision(parent_root, parent_path, destination, files, records, generator, run_id):
    """Build a fresh, pending-classification bundle; never mutate the parent.

    Repair records must include config.json, prompt.json, review.json and
    counterexample.py (the latter two may be under input/). The repaired gold
    and all original/new hidden files are revalidated before calibration.
    """
    try:
        parent_root = revision_files._root(parent_root)
        exporter.regular_file(parent_root, parent_path)
    except ValueError as exc:
        raise ContractError(str(exc)) from exc
    parent = load_task_package(parent_root, parent_path)
    source_paths = [parent.task['environment_ref']['path'], parent.environment['existing_tests']['path'],
                    parent.task['gold_patch_ref']['path'], parent.gold['patch']['path'],
                    parent.task['grading_ref']['path'], parent.grading['hidden_test_patch']['path'],
                    parent.task['provenance_ref']['path']]
    source_paths.extend(ref['path'] for ref in parent.provenance['records'])
    try:
        for name in source_paths:
            exporter.regular_file(parent_root, name)
    except ValueError as exc:
        raise ContractError(str(exc)) from exc
    destination = Path(destination).absolute()
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(destination)
    # Refuse symlinked ancestors even when they point to a currently valid path.
    for ancestor in destination.parents:
        if ancestor.is_symlink():
            raise ContractError('Symlink in repair destination path')
    if destination == parent_root or parent_root in destination.parents:
        raise ContractError('Repair destination must be separate from parent bundle')
    if set(files) != revision_files.OUTPUT_FILES:
        raise ContractError('Repair requires the four standard exported files')
    if files['problem_statement.md'] != parent.task['problem_statement'].encode('utf-8'):
        raise ContractError('Quality repair must preserve the statement byte-for-byte')
    candidate = exporter.decode(files['candidate.json'])
    if not isinstance(candidate, dict):
        raise ContractError('Invalid repaired candidate')
    candidate = dict(candidate)
    for field in ('f2p_tests', 'p2p_tests', 'authored_tests'):
        candidate.pop(field, None)
    validate_document('candidate-work', candidate)
    old_candidate = exporter.decode(exporter.regular_file(parent_root, 'generation/candidate.json').read_bytes())
    originals = exporter.strings(old_candidate['hidden_test_files'])
    hidden = exporter.strings(candidate['hidden_test_files'])
    if not set(originals) <= set(hidden):
        raise ContractError('Cannot remove original hidden files')
    try:
        old_contents = _hidden(_artifact(parent_root, parent.grading['hidden_test_patch']).read_bytes(), originals)
        new_contents = _hidden(files['hidden-tests.patch'], hidden)
    except ValueError as exc:
        raise ContractError(str(exc)) from exc
    if any(new_contents[name] != raw for name, raw in old_contents.items()):
        raise ContractError('Original hidden files must remain byte-identical')
    review = exporter.decode(records['review.json'])
    counterexample = records['counterexample.py']
    regression = exporter.relative(review['counterexample']['test_file'])
    if regression in originals or regression not in hidden or new_contents[regression] != counterexample:
        raise ContractError('Repair must append the exact independent counterexample regression')
    config = exporter.decode(records['config.json'])
    try:
        revision_files.validate_hidden_pattern(hidden, regression,
            config['author_environment']['allowed_new_hidden_test_pattern'])
    except ValueError as exc:
        raise ContractError(str(exc)) from exc
    inventory, _ = read_json_file(_artifact(parent_root, parent.environment['existing_tests']))
    candidate['p2p_tests'] = list(inventory['tests'])
    files = dict(files, **{'candidate.json': encoded(candidate)})
    from taskpilot.generation.task_revision import build_revision as build_complete_revision
    # Later repairs archive their evidence separately
    # under the same namespace so difficulty refinements preserve all of it.
    prefix = 'quality-repair'
    if any(ref['path'].startswith(prefix + '/') for ref in parent.provenance['records']):
        prefix += '/r' + str(parent.task['revision'] + 1)
    return build_complete_revision(parent_root, parent_path, destination, files, records, generator, run_id,
                                   kind_prefix=prefix)
