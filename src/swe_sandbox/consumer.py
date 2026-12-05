"""Read-only RPC consumers, entered before solve/score execution budgets."""

import os
from pathlib import Path
import shlex
import time

from .docker import inspect_prepared, cache_directory
from .spec import PreparationError, session_script
from .workflow import find_item, inspect_item, wait_prepared, read_record


def descriptor(directory, item):
    return dict(workflow=str(Path(directory).resolve()), item_id=item["item_id"])


def ready_environment(description, image_ref, base_commit, cwd):
    if isinstance(description, dict) and description.get('mode') == 'offline_train':
        from .offline_train import ready_environment as ready_training
        return ready_training(description, image_ref, base_commit, cwd)
    if isinstance(description, dict) and description.get('mode') == 'offline_eval':
        from .offline_eval import ready_offline_environment
        return ready_offline_environment(description, image_ref, base_commit, cwd)
    if not isinstance(description, dict) or set(description) != {"workflow", "item_id"}:
        raise PreparationError("Invalid prepared environment descriptor")
    directory, item_id = description["workflow"], description["item_id"]
    configured = os.environ.get('SWE_SANDBOX_WORKFLOW')
    if configured and Path(directory).resolve() != Path(configured).resolve():
        raise PreparationError('Prepared descriptor belongs to another workflow')
    import json
    item = read_record(Path(directory) / 'plan.json')["items"].get(item_id)
    if item is None:
        raise PreparationError("Unknown prepared environment")
    spec = item["spec"]
    if (spec["source_image_ref"].rsplit("@", 1)[-1] != image_ref.rsplit("@", 1)[-1]
            or spec["base_commit"] != base_commit or spec["cwd"] != cwd):
        raise PreparationError("Prepared environment differs from authoritative task")
    receipt = inspect_item(directory, item_id)
    if receipt is None:
        raise PreparationError("Prepared environment is not READY; wait before submitting execution")
    local = inspect_prepared(cache_directory(), item)
    if local is None or local["image_id"] != receipt["image_id"]:
        raise PreparationError("READY environment is absent on this Docker host")
    startup = session_script(spec)
    return receipt, startup, spec


async def attach_prepared(task, *, evaluation=False, target=None, source_initialization=None):
    """Opt-in at run scope; original immutable task identity is checked by caller first."""
    if evaluation and os.environ.get('SWE_SANDBOX_EVAL_CATALOG'):
        return await _attach_offline_eval(task, target=target)
    directory = os.environ.get("SWE_SANDBOX_WORKFLOW")
    if not directory:
        if not evaluation:
            from .offline_train import attach
            from .training_preparation import source_initialization as original_init
            return await attach(task, source_initialization if source_initialization is not None else original_init(task), target=target)
        return dict(task)
    started = time.monotonic()
    requested_at = time.time()
    target = target or os.environ.get("SWE_SANDBOX_EVAL_TARGET" if evaluation else "SWE_SANDBOX_TRAIN_TARGET")
    item = find_item(directory, task["docker_image"], task["base_commit"], target=target)
    receipt = await wait_prepared(directory, item["item_id"])
    result = dict(task)
    result["prepared_environment"] = descriptor(directory, item)
    result['metadata'] = dict(task.get('metadata') or {})
    result['metadata']['prepared_environment'] = dict(key=item['key'], source_image_ref=task['docker_image'],
        execution_image_id=receipt['image_id'], wait_seconds=time.monotonic() - started,
        requested_at=requested_at, prepared_at=receipt['completed_at'],
        ready_on_arrival=receipt['completed_at'] <= requested_at,
        workflow=str(Path(directory).resolve()), item_id=item['item_id'])
    return _attach_commands(result, item['spec'])


async def _attach_offline_eval(task, *, target=None):
    from .offline_eval import (load_catalog, find_environment, available_images,
                              docker_for_target, offline_descriptor, OfflineImageMissing)
    document, entries = load_catalog()
    entry = find_environment(entries, task['docker_image'], task['base_commit'], task['cwd'])
    description = task.get('prepared_environment')
    if description is None:
        # Direct agent callers get the same missing-image rule as the eval scheduler.
        import asyncio
        docker = docker_for_target(target or os.environ.get('SWE_SANDBOX_EVAL_TARGET'))
        present = await asyncio.to_thread(available_images, document, {entry['key']: entry}, docker)
        if entry['key'] not in present:
            raise OfflineImageMissing('prepared_eval_image_missing: ' + entry['tag'])
        description = offline_descriptor(entry, present[entry['key']])
    if (set(description) != {'mode', 'key', 'image_id'} or description.get('mode') != 'offline_eval'
            or description.get('key') != entry['key']):
        raise PreparationError('Invalid offline eval attachment')
    result = dict(task, prepared_environment=description, metadata=dict(task.get('metadata') or {}))
    result['metadata']['prepared_environment'] = dict(mode='offline_eval', key=entry['key'],
        tag=entry['tag'], source_image_ref=task['docker_image'], execution_image_id=description['image_id'],
        # Availability was queried in bulk before dispatch; no construction wait here.
        wait_seconds=0.0, ready_on_arrival=True)
    return _attach_commands(result, entry['spec'])


def _attach_commands(result, spec):
    if 'docker_episode_init_command' in result:
        raise PreparationError('Prepared RL environments do not accept episode initialization')
    # No legacy reset/clean/install after a prepared image has been selected.
    result["docker_init_command"] = session_script(spec)
    # The original task's exporter can activate a Python-2 benchmark environment.
    # Use the trusted journal-aware exporter with Python 3 for prepared sessions.
    # Install/test commands continue to use the benchmark's original interpreter.
    from swe_grader.patches import export_command
    result['patch_export'] = dict(command='cd -- ' + shlex.quote(spec['cwd']) +
        ' && source /opt/frognano-prepared/environment.sh && ' + export_command(
            result['base_commit'], interpreter='python3',
            exclude_issue=result.get('source') in ('SWE-bench_Verified', 'SWE-rebench')))
    return result


def ready_for_grader(environment):
    directory = os.environ.get("SWE_SANDBOX_WORKFLOW")
    if not directory:
        return None
    target = os.environ.get("SWE_SANDBOX_TRAIN_TARGET")
    item = find_item(directory, environment["image_ref"], environment["base_commit"], target=target)
    return ready_environment(descriptor(directory, item), environment["image_ref"], environment["base_commit"], environment["cwd"])
