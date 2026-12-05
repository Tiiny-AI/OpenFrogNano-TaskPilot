"""Quality repair from pre/post-review, exporting a complete immutable revision."""

import base64
import json
from pathlib import Path
import subprocess
import tempfile

from taskpilot.contracts import ContractError, load_task_package, validate_document
from taskpilot.contracts.bundle import _artifact, read_json_file
from taskpilot.generation import exporter, quality_repair_exporter
from taskpilot.generation.bundle import decode_export
from taskpilot.generation.environments import encoded


def _bootstrap(parameters):
    # Inventories can exceed Linux's single-argument limit. Keep them in the
    # read-only snapshot, not the Docker initialization shell's argv. The full
    # collector parameters still travel over its existing standard-input path.
    parameters = dict(parameters)
    parameters.pop('existing_test_ids')
    parameters.pop('artifact_submission', None)
    return (
        "import base64,json\n"
        "ns={'__name__':'taskpilot_repair_bootstrap'}\n"
        "exec(compile(base64.b64decode(%r),'<trusted-repair-bootstrap>','exec'),ns)\n"
        "parameters=json.loads(%r)\n"
        "inputs,support,_=ns['verify_inputs'](parameters)\n"
        "def read(name):\n"
        "    return support['decode'](support['regular_file'](inputs,'parent/'+support['relative'](name)).read_bytes())\n"
        "task=read('task.json')\n"
        "environment=read(task['environment_ref']['path'])\n"
        "parameters['existing_test_ids']=read(environment['existing_tests']['path'])['tests']\n"
        "ns['prepare'](parameters)\n" % (
            base64.b64encode(Path(quality_repair_exporter.__file__).read_bytes()).decode('ascii'),
            json.dumps(parameters, allow_nan=False)))


def payload(config, package, rendered, inputs, manifest_ref, *, operation='quality_repair', artifact_submission=None):
    """Create a normal teacher episode with a verified read-only parent mount."""
    from taskpilot.adapters.teacher_hermes import author_parameters, export_request, payload as initial_payload
    inputs = quality_repair_exporter._root(inputs)
    inventory, _ = read_json_file(_artifact(inputs / 'parent', package.environment['existing_tests']))
    suffix = 'quality-repair' if operation == 'quality_repair' else 'teacher'
    episode_id = '%s-r%d-%s' % (package.task['task_id'], package.task['revision'] + 1, suffix)
    submission = {'artifact_submission': artifact_submission} if artifact_submission is not None else {}
    body = initial_payload(config, package.environment, inventory, rendered, episode_id, **submission)
    parameters = dict(author_parameters(package.environment, inventory, config['author_environment'], **submission),
        input_directory='/taskpilot-input', input_manifest_sha256=manifest_ref['sha256'],
        require_readonly_mount=True, operation=operation, parent_task_id=package.task['task_id'],
        parent_revision=package.task['revision'], exporter_source=Path(exporter.__file__).read_text())
    # Check binding locally as well; the container separately checks the actual
    # read-only mount and complete snapshot before applying any parent bytes.
    checked, support, _ = quality_repair_exporter.verify_inputs(dict(parameters,
        input_directory=str(inputs), require_readonly_mount=False))
    if support['decode'](support['regular_file'](checked, 'parent/task.json').read_bytes()) != package.task:
        raise ContractError('Repair snapshot does not match parent task')
    quality_repair_exporter._parent(checked, support, parameters)
    bootstrap = _bootstrap(parameters)
    task = body['tasks'][0]
    task['docker_init_command'] += '\npython - <<\'TASKPILOT_QUALITY_REPAIR\'\n' + bootstrap + 'TASKPILOT_QUALITY_REPAIR\n'
    task.update(docker_volumes=[str(inputs) + ':/taskpilot-input:ro'],
                patch_export=export_request(parameters, source_path=quality_repair_exporter.__file__))
    return body, episode_id


def decode(metadata, limits=None):
    return decode_export(metadata, limits)


def _record(records, name):
    for key in (name, 'input/' + name):
        if key in records:
            return records[key]
    raise ContractError('Repair requires archived ' + name)


def _hidden(patch, names):
    # Hidden files are additions relative to base. An empty private Git tree is
    # enough to reconstruct their bytes, without the remote source checkout.
    with tempfile.TemporaryDirectory(prefix='taskpilot-repair-hidden-') as directory:
        root = Path(directory)
        subprocess.check_output(['git', 'init', '-q', str(root)], env=quality_repair_exporter._git_env(), timeout=30)
        tree = quality_repair_exporter._git(root, 'hash-object', '-t', 'tree', '-w', '--stdin', input=b'').decode().strip()
        return quality_repair_exporter.hidden_contents(root, tree, patch, names)


def build_revision(parent_root, parent_path, destination, files, records, generator, run_id):
    """Build a fresh, pending-classification bundle; never mutate the parent.

    Repair records must include config.json, prompt.json, review.json and
    counterexample.py (the latter two may be under input/). The repaired gold
    and all original/new hidden files are revalidated before calibration.
    """
    try:
        parent_root = quality_repair_exporter._root(parent_root)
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
    if set(files) != quality_repair_exporter.OUTPUT_FILES:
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
    original_path = parent_root / 'generation/candidate.json'
    if original_path.is_file():
        old_candidate = exporter.decode(exporter.regular_file(parent_root, 'generation/candidate.json').read_bytes())
    else:
        old_candidate = exporter.decode(_record(records, 'parent/generation/candidate.json'))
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
    review = exporter.decode(_record(records, 'review.json'))
    counterexample = _record(records, 'counterexample.py')
    regression = exporter.relative(review['counterexample']['test_file'])
    if regression in originals or regression not in hidden or new_contents[regression] != counterexample:
        raise ContractError('Repair must append the exact independent counterexample regression')
    config = exporter.decode(records['config.json'])
    try:
        quality_repair_exporter.validate_hidden_pattern(hidden, regression,
            config['author_environment']['allowed_new_hidden_test_pattern'])
    except ValueError as exc:
        raise ContractError(str(exc)) from exc
    inventory, _ = read_json_file(_artifact(parent_root, parent.environment['existing_tests']))
    candidate['p2p_tests'] = list(inventory['tests'])
    files = dict(files, **{'candidate.json': encoded(candidate)})
    from taskpilot.generation.task_revision import build_revision as build_complete_revision
    # Keep legacy first-repair paths; later repairs archive separate evidence
    # under the same namespace so difficulty refinements preserve all of it.
    prefix = 'quality-repair'
    if any(ref['path'].startswith(prefix + '/') for ref in parent.provenance['records']):
        prefix += '/r' + str(parent.task['revision'] + 1)
    return build_complete_revision(parent_root, parent_path, destination, files, records, generator, run_id,
                                   kind_prefix=prefix)
