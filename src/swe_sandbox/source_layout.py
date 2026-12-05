"""Explicit source-layer normalization for qualified snapshotter incompatibilities.

This is never a retry or a fallback after a failed commit. The pinned original
image remains the identity; only recipes that opt in get a fresh flat parent.
"""

import hashlib
import json
from pathlib import Path
import re
import tempfile

from .spec import PreparationError


def flatten_source(source, container, run, inspect, root, platform):
    config = source['Config']
    changes = []
    for variable in config.get('Env') or []:
        key, separator, value = variable.partition('=')
        if not separator or not re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]*', key) or any(c in value for c in '\x00\r\n'):
            raise PreparationError('Unsupported source environment for flattening')
        changes += ['--change', 'ENV ' + key + '=' + json.dumps(value, ensure_ascii=False)]
    for field, instruction in [('WorkingDir', 'WORKDIR'), ('User', 'USER'), ('StopSignal', 'STOPSIGNAL')]:
        value = config.get(field)
        if value:
            if any(c.isspace() for c in value) or '\x00' in value:
                raise PreparationError('Unsupported source config for flattening: ' + field)
            changes += ['--change', instruction + ' ' + value]
    # Shell is Dockerfile build metadata; all preparation and consumer commands
    # use explicit argv. Docker import does not accept a SHELL change.
    with tempfile.TemporaryDirectory(prefix='source-layout-', dir=root) as temporary:
        archive = Path(temporary) / 'rootfs.tar'
        run('export', '--output', str(archive), container)
        digest = hashlib.sha256()
        with archive.open('rb') as stream:
            for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
                digest.update(chunk)
        image_id = run('import', '--platform', platform, *changes, str(archive)).decode().strip()
    actual = inspect(image_id)
    if actual.get('Os') + '/' + actual.get('Architecture') != platform:
        raise PreparationError('Flattened source platform mismatch')
    for field in ('Env', 'WorkingDir', 'User', 'StopSignal'):
        if (actual['Config'].get(field) or None) != (config.get(field) or None):
            raise PreparationError('Flattened source config mismatch: ' + field)
    return image_id, dict(method='docker-export-import-v1', source_image_id=source['Id'],
                          image_id=image_id, rootfs_tar_sha256=digest.hexdigest(), source_build_shell=config.get('Shell'))
