"""Experiment-owned Docker lifecycle. No global prune, forced rm or service control."""
import json
import hashlib
from pathlib import Path
import subprocess
import threading
import urllib.error
import urllib.request


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    tmp.replace(path)


class DockerResources:
    def __init__(self, root, docker_host=None, *, execute=None, backend_endpoint=None):
        self.root = Path(root)
        self.command = ['docker'] + (['--host', docker_host] if docker_host else [])
        self.execute = execute or subprocess.run
        self.state = dict(docker_host=docker_host, before_image_ids=[], images=[], task_ids=[])
        self.lock = threading.Lock()
        self.backend_endpoint = backend_endpoint.rstrip('/') if backend_endpoint else None
        self.backend_images = False

    def backend_request(self, body):
        request = urllib.request.Request(self.backend_endpoint + '/v1/task-images',
            data=json.dumps(body).encode(), headers={'Content-Type': 'application/json'})
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(request, timeout=1800 if body['action'] == 'retain' else 30) as response:
            return json.load(response)

    def call(self, *args, timeout=120, check=True):
        result = self.execute(self.command + list(args), capture_output=True, text=True, timeout=timeout)
        if check and result.returncode:
            raise RuntimeError('Docker ' + args[0] + ' failed: ' + result.stderr.strip())
        return result

    def persist(self):
        save(self.root / 'owned.json', self.state)

    def register(self, task_ids):
        self.state['task_ids'] = list(task_ids)
        self.persist()

    def inspect_image(self, ref):
        result = self.call('image', 'inspect', ref, check=False)
        if result.returncode:
            if any(s in result.stderr.lower() for s in ('no such image', 'no such object')):
                return None
            raise RuntimeError('Cannot inspect image: ' + result.stderr.strip())
        return json.loads(result.stdout)[0]['Id']

    def begin_prepare(self, images):
        if self.backend_endpoint:
            try:
                self.backend_request(dict(action='status'))
                self.backend_images = True
            except urllib.error.HTTPError as exc:
                # A plain Hermes has no TaskPilot image registry. Other errors
                # must fail closed instead of borrowing a production owner.
                if exc.code != 404:
                    raise
                exc.close()
            self.state['backend'] = dict(endpoint=self.backend_endpoint,
                task_images=self.backend_images, retention='persistent_cache_pin')
        before = sorted(set(self.call('image', 'ls', '-aq', '--no-trunc').stdout.split()))
        self.state['before_image_ids'] = before
        self.state['images'] = [dict(ref=ref, existed=None, image_id=None, pull_status='pending')
                                for ref in dict.fromkeys(images)]
        save(self.root / 'before.json', dict(image_ids=before))
        self.persist()

    def prepare_image(self, ref, *, should_stop=lambda: False):
        """One isolated image operation; the runner bounds concurrency and dispatch."""
        row = next(row for row in self.state['images'] if row['ref'] == ref)

        def update(**fields):
            with self.lock:
                row.update(fields)
                self.persist()

        try:
            if should_stop():
                update(pull_status='not_prepared')
                return dict(ref=ref, status='not_prepared')
            image_id = self.inspect_image(ref)
            update(existed=image_id is not None, image_id=image_id,
                   pull_status='cached' if image_id else 'missing')
            if image_id is None:
                if should_stop():
                    update(pull_status='not_prepared')
                    return dict(ref=ref, status='not_prepared')
                update(pull_status='pulling')
                result = self.call('pull', ref, timeout=1800, check=False)
                image_id = self.inspect_image(ref)
                update(image_id=image_id)
                if result.returncode:
                    raise RuntimeError('Image pull failed: ' + ref + ': ' + result.stderr.strip())
                if not image_id:
                    raise RuntimeError('Pulled image is not available: ' + ref)
                update(pull_status='pulled')
            if self.backend_images:
                if should_stop():
                    return dict(ref=ref, status='not_prepared')
                # Reuse one cache owner per backend/image across experiments.
                # Do not release it: a production-owned entry could otherwise
                # delete a cached image after its last production task exits.
                owner = 'prompt-test-cache-' + hashlib.sha256(
                    (self.backend_endpoint + '\n' + ref).encode()).hexdigest()[:24]
                update(backend_owner=owner, backend_retain_status='pending')
                retained = self.backend_request(dict(action='retain', image_ref=ref, task_id=owner))
                if retained.get('image_id') != image_id:
                    raise RuntimeError('Backend and Docker image IDs differ: ' + ref)
                update(backend_retain_status='retained')
            return dict(ref=ref, status='ready')
        except Exception as exc:
            update(pull_status='failed', error=str(exc))
            return dict(ref=ref, status='failed', error=str(exc), error_type=type(exc).__name__)

    def cleanup(self, *, cleanup_images=False, uncertain_tasks=()):
        uncertain = set(uncertain_tasks)
        report = dict(containers=[], images=[], errors=[], uncertain_tasks=sorted(uncertain))
        # Recheck labels on exact IDs immediately before stopping/removing.
        for tid in self.state['task_ids']:
            if tid in uncertain:
                continue
            try:
                ids = self.call('ps', '-aq', '--filter', 'label=hermes-task-id=' + tid).stdout.split()
                for cid in ids:
                    record = json.loads(self.call('inspect', cid).stdout)[0]
                    labels = record.get('Config', {}).get('Labels') or {}
                    if labels.get('hermes-agent') != '1' or labels.get('hermes-task-id') != tid:
                        raise RuntimeError('Container ownership mismatch: ' + cid)
                    if record['State']['Running']:
                        self.call('stop', '--time', '10', cid)
                    self.call('rm', cid)
                    report['containers'].append(cid)
            except Exception as exc:
                report['errors'].append(str(exc))
        for row in self.state['images']:
            ref, image_id = row['ref'], row['image_id']
            reason = None
            if row.get('backend_owner'):
                reason = 'backend_cache_pin'
            elif not cleanup_images:
                reason = 'retained_by_configuration'
            elif uncertain or report['errors']:
                reason = 'remote_work_or_cleanup_unresolved'
            elif row['existed'] or image_id in self.state['before_image_ids']:
                reason = 'preexisting_image'
            elif not image_id:
                reason = 'no_completed_image'
            try:
                if reason is None:
                    if self.inspect_image(ref) != image_id:
                        reason = 'reference_changed'
                    elif self.call('ps', '-aq', '--filter', 'ancestor=' + image_id).stdout.strip():
                        reason = 'image_in_use'
                    else:
                        # Remove only this pulled reference, never all aliases or parents.
                        self.call('image', 'rm', '--no-prune', ref)
                report['images'].append(dict(ref=ref, status=reason or 'removed'))
            except Exception as exc:
                report['errors'].append(str(exc))
        report['complete'] = not report['errors'] and not uncertain
        save(self.root / 'cleanup.json', report)
        return report
