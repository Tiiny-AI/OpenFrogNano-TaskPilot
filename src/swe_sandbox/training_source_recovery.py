"""One bounded source-layout recovery, exclusively for offline training prepare.

The shared preparer stays fail-closed. Only a completed native attempt reporting
the known containerd diff/ENOENT failure can select a new flattened recipe. Its
key, READY and logs remain distinct; no image is published under the native key.
"""
import hashlib
import json
from pathlib import Path
import re
import time

from .docker import atomic_json
from .offline_eval import image_tag
from .spec import PreparationError, resolve_spec


class SourceRecoveryFailed(PreparationError):
    def __init__(self, entry, error):
        self.entry = entry
        super().__init__('Flattened training preparation failed: ' + str(error))


def is_source_diff_error(error):
    message = str(error)
    return (isinstance(error, PreparationError)
            and message.startswith('Docker commit failed: ')
            and 'CreateDiff:' in message
            and 'failed to create diff tar stream:' in message
            and re.search(r'\blstat /[^\r\n]+/tmpmounts/containerd-mount[0-9]+/'
                          r'[^\r\n]+: no such file or directory\s*$', message) is not None)


def recovery_entry(entry, repository):
    """An actual flat identity, including this training-only policy's fingerprint."""
    fingerprint = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    spec = dict(entry['spec'], source_layout='flatten-v1', prepare_steps=[
        *entry['spec']['prepare_steps'], '# offline-training-source-recovery-v1 ' + fingerprint])
    resolved = resolve_spec(spec)
    return dict(key=resolved['key'], spec=resolved['spec'], tag=image_tag(resolved['key'], repository))


def recovery_path(root, entry):
    return Path(root) / 'source-layout-recoveries' / (entry['key'] + '.json')


def read_recovery(root, entry, flattened):
    path = recovery_path(root, entry)
    try:
        record = json.loads(path.read_bytes())
    except FileNotFoundError:
        return None
    except (ValueError, UnicodeError) as exc:
        raise PreparationError('Invalid training source-layout recovery record: ' + str(path)) from exc
    if (not isinstance(record, dict)
            or set(record) != {'schema_version', 'requested_key', 'effective_key', 'error', 'created_at'}
            or record['schema_version'] != 1 or record['requested_key'] != entry['key']
            or record['effective_key'] != flattened['key']
            or not isinstance(record['error'], str)
            or not is_source_diff_error(PreparationError(record['error']))):
        raise PreparationError('Training source-layout recovery identity mismatch: ' + str(path))
    return record


def prepare_with_recovery(entry, root, repository, attempt, *, stop):
    """Return the effective entry and receipt; attempt owns cleanup/qualification.

    A failed flat retry remains FAILED and requires --retry-failed. The native
    failure is retained verbatim even after recovery; cached decisions are
    validated and never retried as native on later invocations.
    """
    if stop.is_set():
        raise InterruptedError('Offline training preparation interrupted')
    if entry['spec']['source_layout'] != 'native':
        return entry, attempt(entry)
    flattened = recovery_entry(entry, repository)

    def retry_flat():
        if stop.is_set():
            raise InterruptedError('Offline training preparation interrupted')
        try:
            return flattened, attempt(flattened)
        except Exception as exc:
            raise SourceRecoveryFailed(flattened, exc) from exc

    if read_recovery(root, entry, flattened) is not None:
        return retry_flat()
    try:
        return entry, attempt(entry)
    except PreparationError as exc:
        if stop.is_set() or not is_source_diff_error(exc):
            raise
        # prepare_one has already removed its owned containers. Persist the
        # decision before retry so interruption/failure cannot lose its identity.
        atomic_json(recovery_path(root, entry), dict(schema_version=1, requested_key=entry['key'],
                    effective_key=flattened['key'], error=str(exc), created_at=time.time()))
    return retry_flat()
