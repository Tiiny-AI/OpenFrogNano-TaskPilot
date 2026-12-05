"""Training-only prepared catalog: prefer existing images, fall back on absence.

Lookup never prepares images. Corrupt catalogs, moved tags and Docker failures
remain errors. The original initializer is bound independently from the build
recipe so two datasets cannot accidentally share different initialization.
"""
import asyncio
from functools import lru_cache
import json
import os
from pathlib import Path
import re

from .docker import Docker
from .offline_eval import docker_for_target, image_tag, validate_catalog
from .spec import PreparationError, resolve_spec, session_script
from .training_preparation import environment_binding

CATALOG_ENV = 'SWE_SANDBOX_TRAIN_CATALOG'
DEFAULT_CATALOG = os.environ.get('SWE_SANDBOX_CATALOG', '')
DEFAULT_REPOSITORY = 'frognano/train-prepared'


class TrainingImageMissing(PreparationError):
    pass


def catalog_path():
    return Path(os.environ.get(CATALOG_ENV, DEFAULT_CATALOG)).expanduser()


def make_catalog(rows, repository=DEFAULT_REPOSITORY):
    entries, bindings = {}, {}
    for spec, initialization in rows:
        resolved = resolve_spec(spec)
        spec, key = resolved['spec'], resolved['key']
        binding = environment_binding(spec['source_image_ref'], spec['base_commit'], spec['cwd'], initialization)
        row = dict(key=key, initialization=initialization)
        if binding in bindings and bindings[binding] != row:
            raise PreparationError('Conflicting recipes for the same training environment')
        bindings[binding] = row
        entries[key] = dict(key=key, spec=spec, tag=image_tag(key, repository))
    return dict(schema_version=1, kind='offline_training', bindings=bindings,
                catalog=dict(schema_version=1, repository=repository, environments=list(entries.values())))


def load_catalog(path=None):
    if path is None:
        raw = os.environ.get(CATALOG_ENV, DEFAULT_CATALOG)
        if not raw:
            return None
        path = Path(raw).expanduser()
    else:
        path = Path(path)
    try:
        stat = path.stat()
    except FileNotFoundError:
        return None
    return _load_catalog(str(path.resolve()), stat.st_mtime_ns, stat.st_size)


@lru_cache(maxsize=8)
def _load_catalog(path, mtime_ns, size):
    document = json.loads(Path(path).read_bytes())
    if (set(document) != {'schema_version', 'kind', 'catalog', 'bindings'}
            or document['schema_version'] != 1 or document['kind'] != 'offline_training'
            or not isinstance(document['bindings'], dict)):
        raise PreparationError('Invalid offline training catalog')
    _, entries = validate_catalog(document['catalog'])
    for binding, row in document['bindings'].items():
        if (not re.fullmatch('[0-9a-f]{64}', binding) or not isinstance(row, dict)
                or set(row) != {'key', 'initialization'} or row['key'] not in entries
                or not isinstance(row['initialization'], str)):
            raise PreparationError('Invalid training catalog binding')
        spec = entries[row['key']]['spec']
        if environment_binding(spec['source_image_ref'], spec['base_commit'], spec['cwd'], row['initialization']) != binding:
            raise PreparationError('Training catalog binding differs from environment identity')
    return document, entries


def lookup(image_ref, base, cwd, initialization):
    loaded = load_catalog()
    if loaded is None:
        return None, 'training_catalog_missing'
    document, entries = loaded
    binding = environment_binding(image_ref, base, cwd, initialization)
    row = document['bindings'].get(binding)
    if row is None:
        return None, 'training_environment_not_prepared'
    return entries[row['key']], None


def inspect_entry(entry, docker=None, *, expected_id=None):
    docker = docker or Docker()
    # One exact-tag lookup; do not enumerate hundreds of images per trajectory.
    try:
        image = docker.inspect(entry['tag'])
    except PreparationError as exc:
        if 'No such image:' in str(exc) or 'No such object:' in str(exc):
            raise TrainingImageMissing('prepared_training_image_missing: ' + entry['tag']) from exc
        raise
    image_id = image.get('Id')
    labels = image.get('Config', {}).get('Labels') or {}
    if not image_id or labels.get('frognano.prepared-key') != entry['key']:
        raise PreparationError('Prepared training image identity mismatch')
    if expected_id is not None and image_id != expected_id:
        raise PreparationError('Prepared training tag moved during rollout')
    return dict(status='READY', key=entry['key'], image_id=image_id, tag=entry['tag'])


async def attach(task, initialization, *, target=None):
    from .consumer import _attach_commands
    entry, reason = lookup(task['docker_image'], task['base_commit'], task.get('cwd', '/testbed'), initialization)
    if entry is not None:
        docker = docker_for_target(target or os.environ.get('SWE_SANDBOX_TRAIN_TARGET', 'h20-5'))
        try:
            receipt = await asyncio.to_thread(inspect_entry, entry, docker)
        except TrainingImageMissing:
            reason = 'prepared_training_image_missing'
    result = dict(task, metadata=dict(task.get('metadata') or {}))
    if reason:
        result['metadata']['prepared_environment'] = dict(mode='original', fallback_reason=reason)
        return result
    result['prepared_environment'] = dict(mode='offline_train', key=entry['key'], image_id=receipt['image_id'])
    result['prepared_fallback'] = dict(docker_init_command=task['docker_init_command'],
                                       patch_export=task.get('patch_export'))
    result['metadata']['prepared_environment'] = dict(mode='offline_train', key=entry['key'],
        source_image_ref=task['docker_image'], execution_image_id=receipt['image_id'],
        tag=entry['tag'], wait_seconds=0.0, ready_on_arrival=True)
    return _attach_commands(result, entry['spec'])


def ready_environment(description, image_ref, base, cwd):
    if set(description) != {'mode', 'key', 'image_id'} or description.get('mode') != 'offline_train':
        raise PreparationError('Invalid offline training descriptor')
    loaded = load_catalog()
    if loaded is None:
        raise TrainingImageMissing('training_catalog_missing')
    _, entries = loaded
    entry = entries.get(description['key'])
    if entry is None:
        raise PreparationError('Unknown offline training key')
    spec = entry['spec']
    if (image_ref.rsplit('@', 1)[-1] != spec['source_image_ref'].rsplit('@', 1)[-1]
            or base != spec['base_commit'] or cwd != spec['cwd']):
        raise PreparationError('Prepared training environment differs from authoritative task')
    receipt = inspect_entry(entry, expected_id=description['image_id'])
    return receipt, session_script(spec), spec


def for_grader(environment):
    initialization = '\n'.join(step['command'] for step in environment['initialization'])
    entry, reason = lookup(environment['image_ref'], environment['base_commit'], environment['cwd'], initialization)
    if entry is None:
        return None, reason
    try:
        receipt = inspect_entry(entry)
    except TrainingImageMissing:
        return None, 'prepared_training_image_missing'
    return (receipt, session_script(entry['spec']), entry['spec']), None


def for_benchmark(image_ref, base):
    """Benchmark scripts require an explicit, qualified installation mapping."""
    loaded = load_catalog()
    if loaded is None:
        return None
    _, entries = loaded
    matches = [entry for entry in entries.values()
               if entry['spec']['source_image_ref'].rsplit('@', 1)[-1] == image_ref.rsplit('@', 1)[-1]
               and entry['spec']['base_commit'] == base]
    if not matches:
        return None
    if len(matches) != 1:
        raise PreparationError('Ambiguous prepared training benchmark environment')
    entry = matches[0]
    try:
        receipt = inspect_entry(entry)
    except TrainingImageMissing:
        # Absence selects the complete original eval script. A prepared-only
        # install mapping is irrelevant until the prepared image is present.
        return None
    if entry['spec']['post_patch_steps'] and not entry['spec'].get('eval_install_steps'):
        raise PreparationError('Training benchmark recipe must map official eval install steps')
    return receipt, session_script(entry['spec']), entry['spec']
