"""Build complete immutable task revisions with fresh test discovery."""

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import tempfile

from taskpilot.contracts import ContractError, load_task_package, solver_row, validate_document
from taskpilot.contracts.bundle import _artifact
from taskpilot.generation import exporter, quality_repair_exporter
from taskpilot.generation.bundle import build_bundle
from taskpilot.generation.environments import encoded, write


def build_revision(parent_root, parent_path, destination, files, records, generator, run_id, *, kind_prefix):
    try:
        parent_root = quality_repair_exporter._root(parent_root)
        exporter.regular_file(parent_root, parent_path)
    except ValueError as exc:
        raise ContractError(str(exc)) from exc
    parent = load_task_package(parent_root, parent_path)
    destination = Path(destination).absolute()
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(destination)
    if any(p.is_symlink() for p in destination.parents):
        raise ContractError('Symlink in revision destination path')
    if destination == parent_root or parent_root in destination.parents:
        raise ContractError('Revision destination must be separate from parent bundle')
    if set(files) != quality_repair_exporter.OUTPUT_FILES:
        raise ContractError('Revision requires the four standard exported files')
    candidate = exporter.decode(files['candidate.json'])
    if not isinstance(candidate, dict):
        raise ContractError('Invalid revision candidate')
    candidate = dict(candidate)
    for field in ('f2p_tests', 'p2p_tests', 'authored_tests'):
        candidate.pop(field, None)
    validate_document('candidate-work', candidate)
    inventory = exporter.decode(_artifact(parent_root, parent.environment['existing_tests']).read_bytes())
    candidate['p2p_tests'] = list(inventory['tests'])
    files = dict(files, **{'candidate.json': encoded(candidate)})
    config = exporter.decode(records['config.json'])
    prompt = exporter.decode(records['prompt.json'])
    # Reuse the initial bundle builder, then rebind identities before anything is
    # published at destination. This discards old authored selection/classified
    # P2P and requests independent discovery of every hidden test again.
    with tempfile.TemporaryDirectory(prefix='taskpilot-revision-') as directory:
        staging = Path(directory) / 'bundle'
        initial_path = build_bundle(staging, parent.task['task_id'], parent.environment, inventory,
                                    config, prompt, files, {})
        built = load_task_package(staging, initial_path)
        task = deepcopy(parent.task)
        task.update(revision=parent.task['revision'] + 1, parent_revision=parent.task['revision'],
                    problem_statement=files['problem_statement.md'].decode('utf-8'))
        updates = {}
        # Preserve the environment document/ref and its original inventory path,
        # even for older layouts which the initial builder normalizes.
        updates[task['environment_ref']['path']] = _artifact(parent_root, task['environment_ref']).read_bytes()
        updates[parent.environment['existing_tests']['path']] = _artifact(parent_root, parent.environment['existing_tests']).read_bytes()
        for kind, field, resource in (('gold', 'gold_patch_ref', built.gold),
                                      ('grading', 'grading_ref', built.grading),
                                      ('provenance', 'provenance_ref', built.provenance)):
            resource = deepcopy(resource)
            previous = getattr(parent, kind)
            resource.update(resource_id=previous['resource_id'], revision=previous['revision'] + 1)
            if kind != 'gold':
                resource['task_revision'] = task['revision']
            if kind == 'provenance':
                resource.update(parent_revision=parent.task['revision'], run_id=run_id, generator=deepcopy(generator),
                                prompt_ref=kind_prefix + '/prompt.json', records=[])
                resource['generator']['config_ref'] = kind_prefix + '/config.json'
                for ref in parent.provenance['records']:
                    if (ref['path'].startswith('quality-repair/') or
                            kind_prefix.startswith('quality-repair') and (
                                ref['path'].startswith('refinement/') or
                                ref['path'] == 'generation/data-pipeline/reporter-provenance.json')):
                        resource['records'].append(write(staging, ref['path'], _artifact(parent_root, ref).read_bytes()))
                for name, raw in records.items():
                    exporter.relative(name)
                    resource['records'].append(write(staging, kind_prefix + '/' + name, raw))
                # Bind the parent task and exported repaired candidate as evidence.
                resource['records'].append(write(staging, kind_prefix + '/parent-task.json',
                    exporter.regular_file(parent_root, parent_path).read_bytes()))
                resource['records'].append(dict(path='generation/candidate.json',
                    sha256=hashlib.sha256(files['candidate.json']).hexdigest()))
            path = 'resources/' + kind + '/manifest.json'
            updates[path] = encoded(resource)
            task[field] = dict(resource_id=resource['resource_id'], revision=resource['revision'], path=path)
        task_path = 'tasks/%s/r%d.json' % (task['task_id'], task['revision'])
        updates[task_path] = encoded(task)
        destination.mkdir(parents=True, exist_ok=False)
        skip = {initial_path, 'solver/tasks.jsonl', 'environment/manifest.json', 'environment/existing-tests.json'}
        for path in staging.rglob('*'):
            if path.is_file():
                name = path.relative_to(staging).as_posix()
                if name not in skip and name not in updates:
                    write(destination, name, path.read_bytes())
        for name, raw in updates.items():
            write(destination, name, raw)
    package = load_task_package(destination, task_path)
    if package.environment != parent.environment or package.grading['p2p_tests'] != inventory['tests']:
        raise ContractError('Revision changed fixed environment or original P2P')
    write(destination, 'solver/tasks.jsonl', (json.dumps(solver_row(package), ensure_ascii=False) + '\n').encode())
    return task_path
