"""Import environment metadata only; never import old task answers or issues."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import random
import re


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def read_reference(root, ref):
    root = Path(root).resolve()
    path = (root / ref['path']).resolve()
    if not path.is_relative_to(root):
        raise ValueError('Environment reference escapes its root: ' + str(path))
    raw = path.read_bytes()
    if digest(raw) != ref['sha256']:
        raise ValueError('Environment reference SHA mismatch: ' + str(path))
    return json.loads(raw), raw


def select(source_run, count, seed, *, unique_repositories=False):
    source_run = Path(source_run).resolve(strict=True)
    config = json.loads((source_run / 'config.json').read_text())
    ref = config['inputs']['environment_index']
    index_path = Path(ref['path']).resolve(strict=True)
    # Check frozen metadata, not Docker, dependency installation or public tests.
    read_reference(index_path.parent, dict(path=index_path.name, sha256=ref['sha256']))
    choices, omitted = {}, []
    for path in sorted((source_run / 'pipeline/candidates').glob('*/selection.json')):
        selection = json.loads(path.read_text())
        env_ref = selection.get('environment_ref')
        if not env_ref:
            omitted.append(dict(selection=str(path), reason=selection.get('preparation_error')))
            continue
        key = (env_ref['environment_id'], env_ref['revision'], env_ref['sha256'])
        choices.setdefault(key, (env_ref, path))
    if not choices:
        raise ValueError('No previously sampled environments in source run')
    rows = []
    for key, (env_ref, selection_path) in sorted(choices.items()):
        environment, _ = read_reference(index_path.parent, env_ref)
        inventory, _ = read_reference(index_path.parent, environment['existing_tests'])
        rows.append(dict(environment=environment, inventory=inventory,
            source_selection=str(selection_path), source_environment_ref=env_ref))
    rng = random.Random(seed)
    if unique_repositories:
        # Pick repositories uniformly, then one of their observed environments.
        groups = {}
        for row in rows:
            groups.setdefault(row['environment']['repository'], []).append(row)
        if count > len(groups):
            raise ValueError(f'Requested {count} repositories, only {len(groups)} available')
        rows = [rng.choice(groups[repo]) for repo in rng.sample(sorted(groups), count)]
    else:
        if count > len(rows):
            raise ValueError(f'Requested {count} environments, only {len(rows)} available')
        rows = rng.sample(rows, count)
    manifest = dict(source_run=str(source_run), source_index=ref, sampling_seed=seed,
        unique_repositories=unique_repositories, available_environments=len(choices), omitted=omitted, environments=[])
    for i, row in enumerate(rows, 1):
        row['id'] = f'env-{i:03d}'
        # Rebase the reference into the experiment's own environment directory.
        row['environment'] = deepcopy(row['environment'])
        inventory_raw = (json.dumps(row['inventory'], ensure_ascii=False, indent=2) + '\n').encode()
        row['environment']['existing_tests'] = dict(path='existing-tests.json', sha256=digest(inventory_raw))
        manifest['environments'].append(dict(id=row['id'], environment_id=row['environment']['environment_id'],
            repository=row['environment']['repository'], base_commit=row['environment']['base_commit'],
            image_ref=row['environment']['image_ref'], source_selection=row['source_selection'],
            source_environment_ref=row['source_environment_ref']))
    return rows, manifest


def reuse(experiment):
    """Copy a previous experiment's fixed suite without reopening its source run."""
    root = Path(experiment).resolve(strict=True)
    config_raw = (root / 'config.json').read_bytes()
    config = json.loads(config_raw)
    manifest, manifest_raw = read_reference(root, dict(path='environments/manifest.json',
        sha256=config['environment_manifest_sha256']))
    rows, ids = [], set()
    for entry in manifest['environments']:
        eid = entry['id']
        if not re.fullmatch(r'env-[0-9]+', eid) or eid in ids:
            raise ValueError('Invalid or duplicate frozen environment ID')
        ids.add(eid)
        env_root = root / 'environments' / eid
        environment, _ = read_reference(env_root, dict(path='environment.json',
            sha256=entry['frozen_environment_sha256']))
        inventory, raw = read_reference(env_root, environment['existing_tests'])
        if digest(raw) != entry['frozen_inventory_sha256']:
            raise ValueError('Frozen inventory SHA mismatch')
        if any(environment[key] != entry[key] for key in
               ('environment_id', 'repository', 'base_commit', 'image_ref')):
            raise ValueError('Frozen environment differs from manifest')
        rows.append(dict(id=eid, environment=environment, inventory=inventory))
    if not rows:
        raise ValueError('Frozen environment suite is empty')
    manifest['reused_from'] = dict(experiment=str(root), manifest_sha256=digest(manifest_raw),
        config_sha256=digest(config_raw))
    return rows, manifest
