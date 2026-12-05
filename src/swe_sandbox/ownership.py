"""Admission guard for the single writer of a node's prepared-image cache.

This is acquired once per workflow, never by an image consumer. A stale owner
requires explicit operator recovery; it is not silently stolen by a new run.
"""

import json
from pathlib import Path

from .docker import cache_directory
from .spec import PreparationError, encode


def acquire(token, workflow, root=None):
    root = cache_directory(root)
    root.mkdir(parents=True, exist_ok=True)
    try:
        with (root / 'producer.json').open('xb') as stream:
            stream.write(encode(dict(token=token, workflow=str(workflow))))
    except FileExistsError as exc:
        raise PreparationError('Prepared cache already has a producer; do not start a second workflow') from exc


def release(token, root=None):
    path = cache_directory(root) / 'producer.json'
    value = json.loads(path.read_bytes())
    if value['token'] != token:
        raise PreparationError('Refuse to release another workflow producer')
    path.unlink()
