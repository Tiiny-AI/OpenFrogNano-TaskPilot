"""Offline Verified image catalog and read-only tag lookup; never prepare on lookup."""

import json
from functools import lru_cache
import logging
import os
from pathlib import Path
import re
import shlex
import time

from .docker import Docker
from .spec import PreparationError, resolve_spec, session_script

CATALOG_ENV = 'SWE_SANDBOX_EVAL_CATALOG'
DEFAULT_REPOSITORY = 'frognano/verified-prepared'
logger = logging.getLogger(__name__)
_SSH_QUERY_RETRY_DELAYS = (1, 2, 4)


def _transient_ssh_failure(stderr):
    """Recognize SSH transport diagnostics, never a generic Docker failure."""
    text = stderr.decode(errors='replace')
    if any(marker in text.lower() for marker in (
            'permission denied', 'host key verification failed',
            'remote host identification has changed', 'bad configuration option')):
        return False
    return bool(re.search(
        r'^(?:(?:kex_exchange_identification|ssh_exchange_identification):[^\n]*'
        r'(?:connection reset|connection closed|connection timed out|operation timed out)[^\n]*'
        r'|ssh: connect to host \S+ port \d+: '
        r'(?:connection refused|connection timed out|no route to host|network is unreachable)'
        r'|connection (?:reset|closed) by \S+ port \d+'
        r'|connection to \S+ closed by remote host\.'
        r'|client_loop: send disconnect: broken pipe)\r?$',
        text, re.MULTILINE | re.IGNORECASE))


class OfflineImageMissing(PreparationError):
    pass


def image_tag(key, repository=DEFAULT_REPOSITORY):
    if not re.fullmatch(r'[a-z0-9]+(?:[._/-][a-z0-9]+)*', repository):
        raise PreparationError('Invalid local prepared-image repository')
    if not re.fullmatch(r'[0-9a-f]{64}', key):
        raise PreparationError('Invalid prepared-image key')
    return repository + ':' + key


def make_catalog(specs, repository=DEFAULT_REPOSITORY):
    entries = {}
    for spec in specs:
        item = resolve_spec(spec)
        entries[item['key']] = dict(key=item['key'], spec=item['spec'], tag=image_tag(item['key'], repository))
    return dict(schema_version=1, repository=repository, environments=list(entries.values()))


def load_catalog(path=None):
    path = path or os.environ.get(CATALOG_ENV)
    if not path:
        raise PreparationError('Offline eval requires ' + CATALOG_ENV)
    path = Path(path).resolve()
    stat = path.stat()
    return _load_catalog(str(path), stat.st_mtime_ns, stat.st_size)


@lru_cache(maxsize=8)
def _load_catalog(path, mtime_ns, size):
    document = json.loads(Path(path).read_bytes())
    return validate_catalog(document)


def validate_catalog(document):
    """Validate an already decoded catalog without touching Docker."""
    if set(document) != {'schema_version', 'repository', 'environments'} or document['schema_version'] != 1:
        raise PreparationError('Invalid offline eval catalog')
    entries = {}
    for entry in document['environments']:
        if set(entry) != {'key', 'spec', 'tag'}:
            raise PreparationError('Invalid offline eval entry')
        resolved = resolve_spec(entry['spec'])
        if entry['key'] != resolved['key'] or entry['tag'] != image_tag(entry['key'], document['repository']):
            raise PreparationError('Offline catalog differs from this preparer version')
        if entry['key'] in entries:
            raise PreparationError('Duplicate offline eval key')
        entries[entry['key']] = entry
    return document, entries


def find_environment(entries, image_ref, base, cwd):
    matches = [entry for entry in entries.values()
               if entry['spec']['source_image_ref'].rsplit('@', 1)[-1] == image_ref.rsplit('@', 1)[-1]
               and entry['spec']['base_commit'] == base and entry['spec']['cwd'] == cwd]
    if len(matches) != 1:
        raise PreparationError('Environment absent or ambiguous in offline eval catalog')
    return matches[0]


def docker_for_target(target, *, retry_read_only=False):
    if target == 'local':
        return Docker()
    if not target or not re.fullmatch(r'[A-Za-z0-9_][A-Za-z0-9_.@-]*', target):
        raise PreparationError('Offline eval requires an explicit Docker target')

    class RemoteDocker(Docker):
        def run(self, *args, **kwargs):
            command = shlex.join(['docker', *args])
            if (not retry_read_only or args[:2] not in (('image', 'ls'), ('image', 'inspect'))
                    or kwargs.get('data') is not None):
                return super().run(command, **kwargs)
            # Three retries after the initial attempt, within the original
            # per-query timeout. Only the pre-dispatch eval inventory opts in.
            deadline = time.monotonic() + kwargs.pop('timeout', 60)
            for retry in range(len(_SSH_QUERY_RETRY_DELAYS) + 1):
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise PreparationError('Docker operation execution timeout')
                # Timeout/cancellation must not reuse an earlier SSH diagnostic.
                self.last_stdout = self.last_stderr = b''
                try:
                    return super().run(command, timeout=remaining, **kwargs)
                except PreparationError:
                    if (not _transient_ssh_failure(self.last_stderr)
                            or (self.stop is not None and self.stop.is_set())):
                        raise
                    if retry == len(_SSH_QUERY_RETRY_DELAYS):
                        logger.warning('SSH image query to %s exhausted %d retries', target, retry)
                        raise
                    delay = _SSH_QUERY_RETRY_DELAYS[retry]
                    if deadline - time.monotonic() <= delay:
                        logger.warning('SSH image query to %s has no remaining retry time', target)
                        raise
                    logger.warning('SSH image query to %s failed; retry %d/%d in %ss: %s',
                                   target, retry + 1, len(_SSH_QUERY_RETRY_DELAYS), delay,
                                   self.last_stderr.decode(errors='replace').strip()[-500:])
                    if self.stop is not None:
                        if self.stop.wait(delay):
                            raise PreparationError('Docker operation cancelled by workflow')
                    else:
                        time.sleep(delay)

    return RemoteDocker(['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=10', target])


def available_images(document, entries, docker=None):
    """Two bulk Docker queries. Missing tags are skipped; daemon/identity errors fail."""
    docker = docker or Docker()
    raw = docker.run('image', 'ls', '--no-trunc', '--filter',
                     'reference=' + document['repository'] + ':*',
                     '--format', '{{.Repository}}:{{.Tag}} {{.ID}}')
    tags = dict(line.split() for line in raw.decode().splitlines() if line.strip())
    present = {key: tags[entry['tag']] for key, entry in entries.items() if entry['tag'] in tags}
    if not present:
        return {}
    # Inspect immutable IDs, not tags that could move between these two queries.
    raw = docker.run('image', 'inspect', '--format',
                     '{{json .Id}} {{json .Config.Labels}}', *sorted(set(present.values())))
    labels = {}
    for line in raw.decode().splitlines():
        image_id, encoded = line.split(' ', 1)
        labels[json.loads(image_id)] = json.loads(encoded) or {}
    for key, image_id in present.items():
        if labels.get(image_id, {}).get('frognano.prepared-key') != key:
            raise PreparationError('Offline prepared image identity mismatch: ' + entries[key]['tag'])
    return present


def offline_descriptor(entry, image_id):
    return dict(mode='offline_eval', key=entry['key'], image_id=image_id)


def ready_offline_environment(description, image_ref, base, cwd):
    if set(description) != {'mode', 'key', 'image_id'} or description['mode'] != 'offline_eval':
        raise PreparationError('Invalid offline eval descriptor')
    document, entries = load_catalog()
    entry = find_environment(entries, image_ref, base, cwd)
    if description['key'] != entry['key']:
        raise PreparationError('Offline descriptor differs from authoritative task')
    # One exact-tag lookup per trajectory: listing the full repository in every
    # concurrent request overwhelms the Docker daemon. Never cache tag identity.
    try:
        image = Docker().inspect(entry['tag'])
    except PreparationError as exc:
        if 'No such image:' in str(exc) or 'No such object:' in str(exc):
            raise OfflineImageMissing('prepared_eval_image_missing: ' + entry['tag']) from exc
        raise
    image_id = image.get('Id')
    labels = image.get('Config', {}).get('Labels') or {}
    if labels.get('frognano.prepared-key') != entry['key']:
        raise PreparationError('Offline prepared image identity mismatch: ' + entry['tag'])
    if image_id != description['image_id']:
        raise PreparationError('Offline prepared tag moved during evaluation')
    receipt = dict(status='READY', key=entry['key'], image_id=image_id, tag=entry['tag'])
    return receipt, session_script(entry['spec']), entry['spec']


def select_eval_batches(batches, *, docker=None):
    """Snapshot availability once per eval, before fast-eval cutoff or seed dispatch."""
    started = time.monotonic()
    document, entries = load_catalog()
    docker = docker or docker_for_target(os.environ.get('SWE_SANDBOX_EVAL_TARGET'),
                                        retry_read_only=True)
    requested = []
    for batch in batches:
        # Molt's evaluation loader has batch_size=1; preserve all five columns.
        datasources, prompts, labels, images, tools = batch
        if len(labels) != 1:
            raise PreparationError('Offline eval expects one prompt per loader batch')
        task = dict(labels[0])
        if task.get('source') != 'SWE-bench_Verified':
            raise PreparationError('Offline eval catalog is only for SWE-bench Verified')
        entry = find_environment(entries, task['docker_image'], task['base_commit'], task['cwd'])
        requested.append((batch, task, entry))
    present = available_images(document, {e['key']: e for _, _, e in requested}, docker)
    selected, skipped = [], []
    for batch, task, entry in requested:
        image_id = present.get(entry['key'])
        if image_id is None:
            skipped.append(dict(task_id=task['task_id'], tag=entry['tag'], reason='prepared_eval_image_missing'))
            continue
        task['prepared_environment'] = offline_descriptor(entry, image_id)
        datasources, prompts, _, images, tools = batch
        selected.append((datasources, prompts, [task], images, tools))
    report = dict(requested_prompts=len(batches), available_prompts=len(selected),
                  skipped_prompts=len(skipped), skipped=skipped, query_seconds=time.monotonic()-started,
                  queried_at=time.time(), catalog=str(Path(os.environ[CATALOG_ENV]).resolve()),
                  images=present)
    return selected, report
