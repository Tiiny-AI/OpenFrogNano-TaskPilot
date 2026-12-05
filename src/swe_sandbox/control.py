"""Shared workflow records for controller processes with different Unix UIDs.

PFS does not reliably inherit a parent's setgid ownership on mkdir/create.
Use the containing run directory's group explicitly; sandbox containers never
receive this host directory.
"""

import os
from pathlib import Path
import uuid

from .spec import encode


def shared_directory(path):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    os.chown(path, -1, path.parent.stat().st_gid)
    path.chmod(0o2775)
    return path


def atomic_control_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    try:
        with temporary.open('xb') as stream:
            os.fchown(stream.fileno(), -1, path.parent.stat().st_gid)
            os.fchmod(stream.fileno(), 0o664)
            stream.write(encode(value))
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
