import os
"""Task-owned images on one execution host. In-memory state; no LRU or SQLite.

Only short dictionary updates take the lock. Docker operations and waiting for
the same pull/delete always happen outside it. Restart requires an explicit
residual-image audit; this is not a task-resumption protocol.
"""
from concurrent.futures import Future
from contextlib import contextmanager, asynccontextmanager
from dataclasses import dataclass, field
import json
import logging
import re
import shutil
import subprocess
import threading
import urllib.error
import urllib.request
from urllib.parse import urlparse

from taskpilot.async_io import run_blocking

logger = logging.getLogger(__name__)


class ImageError(RuntimeError):
    pass


class Docker:
    def run(self, *args, timeout=600):
        result = subprocess.run(['docker', *args], capture_output=True, text=True,
                                stdin=subprocess.DEVNULL, timeout=timeout)
        if result.returncode:
            raise ImageError(f'docker {args[0]} failed: {result.stderr[-1500:]}')
        return result.stdout

    def inspect(self, ref):
        result = subprocess.run(['docker', 'image', 'inspect', ref], capture_output=True,
                                text=True, stdin=subprocess.DEVNULL, timeout=60)
        if result.returncode:
            if 'No such image' in result.stderr or 'No such object' in result.stderr:
                return None
            raise ImageError(result.stderr[-1500:])
        return json.loads(result.stdout)[0]['Id']

    def pull(self, ref):
        self.run('pull', '--platform=linux/amd64', ref, timeout=7200)

    def remove(self, ref, image_id):
        if self.run('ps', '-aq', '--filter', 'ancestor='+image_id, timeout=60).strip():
            raise ImageError('Image still has containers; retain its task owner')
        self.run('image', 'rm', ref, timeout=600)  # Never force/prune.


@dataclass
class Entry:
    owners: set = field(default_factory=set)
    ready: Future = field(default_factory=Future)
    deleting: Future | None = None
    image_id: str | None = None
    owned: bool = False
    busy: int = 0
    pending_release: set = field(default_factory=set)
    cleanup_error: str | None = None


class TaskImages:
    def __init__(self, *, docker=None, prefix=os.environ.get('TASKPILOT_IMAGE_PREFIX', 'swerebench/'),
                 free=None, floor=128 << 30):
        self.docker = docker or Docker()
        self.prefix, self.floor = prefix, floor
        self.free = free or (lambda: shutil.disk_usage('/var/lib/docker').free)
        self.entries = {}
        self.lock = threading.Lock()

    def validate(self, ref, owner):
        if (not isinstance(ref, str) or not ref.startswith(self.prefix)
                or not re.fullmatch(r'.+@sha256:[0-9a-f]{64}', ref)
                or not isinstance(owner, str) or not owner):
            raise ValueError('Require a task owner and allowlisted pinned image digest')

    def retain(self, ref, owner):
        self.validate(ref, owner)
        while True:
            with self.lock:
                entry = self.entries.get(ref)
                deleting = entry.deleting if entry else None
                first = entry is None
                if not deleting:
                    if first:
                        entry = self.entries[ref] = Entry()
                    entry.owners.add(owner)
                    entry.pending_release.discard(owner)
            if deleting:
                deleting.result()
                continue
            break
        if first:
            try:
                entry.image_id = self.docker.inspect(ref)
                entry.owned = entry.image_id is None
                if entry.owned:
                    if self.free() < self.floor:
                        raise ImageError('Insufficient disk space for a new image')
                    self.docker.pull(ref)
                    entry.image_id = self.docker.inspect(ref)
                    if not entry.image_id:
                        raise ImageError('Successful pull did not produce an image')
                entry.ready.set_result(entry.image_id)
            except BaseException as exc:
                # A failed/ambiguous pull remains recorded until maintenance.
                entry.ready.set_exception(exc)
        return dict(image_id=entry.ready.result())

    def release(self, ref, owner):
        self.validate(ref, owner)
        with self.lock:
            entry = self.entries.get(ref)
            if entry is None or owner not in entry.owners:
                return dict(deleted=False)
            if entry.deleting:
                result = dict(deleted=False, deferred=True)
                if entry.cleanup_error:
                    result['cleanup_error'] = entry.cleanup_error
                return result
            if len(entry.owners) > 1:
                entry.owners.remove(owner)
                entry.pending_release.discard(owner)
                return dict(deleted=False)
            if entry.busy:
                entry.pending_release.add(owner)
                return dict(deleted=False, deferred=True)
            entry.pending_release.add(owner)
            entry.deleting = Future()
        return self._delete(ref, entry)

    def _delete(self, ref, entry):
        """The caller reserves deletion under the lock; Docker never holds it."""
        deletion = entry.deleting
        try:
            image_id = entry.ready.result()
            if entry.owned:
                self.docker.remove(ref, image_id)
            with self.lock:
                del self.entries[ref]
            deletion.set_result(None)
            return dict(deleted=entry.owned)
        except BaseException as exc:
            with self.lock:
                entry.cleanup_error = f'{type(exc).__name__}: {exc}'
                entry.pending_release.update(entry.owners)
            # Preserve the image, owner and failed Future without retrying.
            # New retain must not race an ambiguous late Docker removal.
            deletion.set_exception(exc)
            if not isinstance(exc, Exception):
                raise
            logger.warning('Task image cleanup deferred for %s: %s', ref, entry.cleanup_error)
            return dict(deleted=False, deferred=True, cleanup_error=entry.cleanup_error)

    def _delete_deferred(self, ref, entry):
        try:
            self._delete(ref, entry)
        except BaseException:
            # The release was acknowledged already. Preserve failed state for
            # status/maintenance, without turning the finished rollout fatal.
            logger.exception('Deferred task image cleanup failed: %s', ref)

    @contextmanager
    def using(self, refs):
        refs = list(set(refs))
        with self.lock:
            entries = [self.entries.get(ref) for ref in refs]
            if any(e is None or e.deleting or not e.owners or not e.ready.done() for e in entries):
                raise ImageError('Prepare task images before starting a backend request')
            for entry in entries:
                entry.ready.result()
                entry.busy += 1
        try:
            yield
        finally:
            cleanup = []
            with self.lock:
                for ref, entry in zip(refs, entries):
                    entry.busy -= 1
                    if entry.busy or not entry.pending_release or entry.deleting:
                        continue
                    if entry.owners - entry.pending_release:
                        entry.owners.difference_update(entry.pending_release)
                        entry.pending_release.clear()
                    else:
                        # Reserve before scheduling so retain cannot race rm.
                        entry.deleting = Future()
                        cleanup.append((ref, entry))
            for ref, entry in cleanup:
                try:
                    threading.Thread(target=self._delete_deferred, args=(ref, entry),
                                     name='taskpilot-image-cleanup', daemon=True).start()
                except Exception as exc:
                    with self.lock:
                        entry.cleanup_error = f'{type(exc).__name__}: {exc}'
                    entry.deleting.set_exception(exc)
                    logger.exception('Could not start deferred image cleanup: %s', ref)

    def status(self):
        with self.lock:
            return {ref: dict(owners=sorted(e.owners), busy=e.busy, owned=e.owned,
                             ready=e.ready.done(), deleting=e.deleting is not None,
                             pending_release=sorted(e.pending_release), cleanup_error=e.cleanup_error)
                    for ref, e in self.entries.items()}


def install(hermes, store=None):
    """TaskPilot glue on its dedicated Hermes host; Hermes stays container-only."""
    from taskpilot.sandbox import clear_rl_sandbox_environment
    clear_rl_sandbox_environment()
    store = store or TaskImages()
    handler = getattr(hermes, '_TrajectoryRequestHandler', None)
    if handler is None:
        return store
    original = handler.do_POST
    def post(self):
        path = urlparse(self.path).path
        if path != '/v1/task-images':
            return original(self)
        if not self._authorized():
            return self._send_json(401, dict(error='Unauthorized image request'))
        try:
            body = self._read_payload()
            if body == {'action': 'status'}:
                result = store.status()
            else:
                if set(body) != {'action', 'image_ref', 'task_id'} or body['action'] not in ('retain', 'release'):
                    raise ValueError('Invalid task image request')
                result = getattr(store, body['action'])(body['image_ref'], body['task_id'])
            return self._send_json(200, result)
        except (ValueError, ImageError, subprocess.TimeoutExpired) as exc:
            return self._send_json(409, dict(error=f'{type(exc).__name__}: {exc}'))
    handler.do_POST = post
    rollout = hermes._run_rollouts
    def run_rollouts(body):
        if any(isinstance(t, dict) and ('prepared_environment' in t or 'docker_episode_init_command' in t)
               for t in body.get('tasks', body.get('prompts', []))):
            raise ImageError('TaskPilot uses original images, not prepared descriptors')
        refs = [task['docker_image'] for task in body.get('tasks', body.get('prompts', []))
                if isinstance(task, dict) and task.get('docker_image')]
        with store.using(refs):
            return rollout(body)
    hermes._run_rollouts = run_rollouts
    return store


class ImageTasks:
    """Driver-side task scope. Image cleanup is best effort, never admission-fatal."""
    def __init__(self, endpoints):
        self.endpoints = tuple(dict.fromkeys(e.rstrip('/') for e in endpoints))
        self.tasks = {}

    def request(self, endpoint, action, ref, owner):
        body = dict(action=action, image_ref=ref, task_id=owner)
        request = urllib.request.Request(endpoint+'/v1/task-images', data=json.dumps(body).encode(),
            headers={'Content-Type': 'application/json', 'X-Request-ID': owner+'-'+action})
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        try:
            with opener.open(request, timeout=7500) as response:
                return json.loads(response.read())
        except urllib.error.HTTPError as exc:
            detail = exc.read(2000).decode('utf-8', errors='replace')
            exc.close()
            raise ImageError(f'{action} {endpoint} {ref}: {exc}: {detail}') from exc
        except Exception as exc:
            raise ImageError(f'{action} {endpoint} {ref}: {exc}') from exc

    async def retain(self, owner, ref):
        # Record attempted requests too: a lost response can still have retained.
        self.tasks[owner] = (ref, [])
        for endpoint in self.endpoints:
            self.tasks[owner][1].append(endpoint)
            await run_blocking(self.request, endpoint, 'retain', ref, owner)

    async def release(self, owner):
        record = self.tasks.pop(owner, None)
        if record:
            ref, endpoints = record
            errors = []
            for endpoint in reversed(endpoints):
                try:
                    result = await run_blocking(self.request, endpoint, 'release', ref, owner)
                    if result and result.get('cleanup_error'):
                        errors.append(f'{endpoint}: {result["cleanup_error"]}')
                except Exception as exc:
                    errors.append(str(exc))
            if errors:
                logger.warning('Task %s image cleanup remains pending: %s', owner, '; '.join(errors))
                return dict(deferred=True, errors=errors)

    @asynccontextmanager
    async def scope(self, owner, ref):
        try:
            await self.retain(owner, ref)
            yield
        finally:
            await release_task_images(self, owner)


async def release_task_images(images, owner):
    """Keep cleanup diagnostics without replacing business results or exceptions."""
    try:
        return await images.release(owner)
    except Exception as exc:
        logger.warning('Task %s image cleanup remains pending: %s', owner, exc)
        return dict(deferred=True, errors=[f'{type(exc).__name__}: {exc}'])
