"""Reuse a projected pool by data/implementation content, never by run identity."""

import fcntl
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

from taskpilot.contracts import ContractError
from taskpilot.contracts.bundle import read_json_file
from taskpilot.contracts.runtime import check_environment_index
from taskpilot.generation.environments import _prepare_pool, encoded, write


def projection_fingerprint():
    # Hash only these small implementation files, not the run's frozen source tree.
    from taskpilot.contracts import bundle, shapes
    from taskpilot.generation import environments
    from swe_grader import preparation
    return {module.__name__: hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest()
            for module in (environments, preparation, shapes, bundle)}


def ensure_pool(dataset, output):
    """Return an ordinary index ref. Only an unpublished build is ever modified.

    A new run calls this once while being prepared, not on each driver startup.
    Cache hits read the source manifest and a few small metadata/code files only.
    Different keys coexist, so publishing cannot mutate a running run's pool.
    """
    dataset, output = Path(dataset).resolve(strict=True), Path(output).resolve()
    raw = (dataset / 'selected/manifest.json').read_bytes()
    inputs = dict(pool_format=1, dataset=str(dataset),
                  selected_manifest_sha256=hashlib.sha256(raw).hexdigest(),
                  projection=projection_fingerprint())
    key = hashlib.sha256(encoded(inputs)).hexdigest()
    output.mkdir(parents=True, exist_ok=True)
    destination = output / key
    with (output / '.prepare.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if destination.exists():
            metadata, _ = read_json_file(destination / 'pool-build.json')
            if metadata.get('inputs') != inputs:
                raise ContractError('Shared pool build identity mismatch')
            index, digest = read_json_file(destination / 'environment-index.json')
            if digest != metadata['index_sha256']:
                raise ContractError('Shared pool index changed; do not modify published pools')
            from taskpilot.contracts import validate_document
            validate_document('environment-index', index)
            return dict(path=str(destination / 'environment-index.json'), sha256=digest)
        with TemporaryDirectory(prefix='.building-', dir=output) as staging:
            staged = Path(staging) / 'pool'
            ref = _prepare_pool(dataset, staged, 'pool-' + key, raw)
            # Complete content checks run once at publication, never on reuse/startup.
            index = check_environment_index(Path(ref['path']))
            write(staged, 'pool-build.json', encoded(dict(inputs=inputs, pool_id='pool-' + key,
                  index_sha256=ref['sha256'], environment_count=len(index['environments']))))
            staged.rename(destination)
    return dict(path=str(destination / 'environment-index.json'), sha256=ref['sha256'])
