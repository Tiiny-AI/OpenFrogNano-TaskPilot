"""Model-free source checks on the generator's Docker host."""

import json
import shlex
import subprocess
import time
import uuid
from contextlib import nullcontext
from urllib.parse import urlparse

from taskpilot.contracts import validate_document
from taskpilot.generation.source_check import signature, unsupported_tests
from taskpilot.generation.source_probe import PROGRAM


def check(body):
    if set(body) != {'check_version', 'key', 'environment', 'inventory', 'execution'} or body['check_version'] != 1:
        raise ValueError('Invalid source-check request')
    environment, inventory, execution = body['environment'], body['inventory'], body['execution']
    validate_document('environment', environment)
    validate_document('existing-tests', inventory)
    if (set(execution) != {'timeout_s', 'cpus', 'memory_mb'}
            or any(type(v) is not int or v <= 0 for v in execution.values())):
        raise ValueError('Invalid source-check execution budget')
    if signature(environment, inventory, execution) != body['key']:
        raise ValueError('Source-check request digest mismatch')
    result = dict(check_version=1, key=body['key'], status='incomplete', code='source_environment_error')
    invalid = unsupported_tests(inventory['tests'])
    if invalid:
        return dict(result, status='rejected', code='source_p2p_unsupported_ids', unsupported_ids=invalid)
    # Load Docker and terminal configuration only for execution.
    from tools.terminal_tool import _create_environment, _get_env_config
    from swe_grader.preparation import JOURNAL, journal_command
    settings = _get_env_config()
    if settings['env_type'] != 'docker':
        raise ValueError('Source checks require the generator Docker backend')
    init = ('set -e\ncd -- ' + shlex.quote(environment['cwd']) + '\ngit reset --hard ' +
            shlex.quote(environment['base_commit']) + '\ngit clean -fd\n' +
            'rm -f -- /issue.md issue.md solution.patch gold.patch test.patch ' + JOURNAL + '\n' +
            journal_command('begin') + '\n' +
            '\n'.join(s['command'] for s in environment['initialization']) + '\n' + journal_command('finish'))
    container_config = dict(settings, container_cpu=execution['cpus'], container_memory=execution['memory_mb'],
        container_persistent=False, docker_persist_across_processes=False, docker_mount_cwd_to_workspace=False,
        preserve_image_home=True, docker_init_command=init)
    identity = 'source-check-' + uuid.uuid4().hex
    env, cid = None, None
    started = time.monotonic()
    try:
        env = _create_environment('docker', environment['image_ref'], environment['cwd'], execution['timeout_s'],
                                  container_config=container_config, task_id=identity)
        cid = env._container_id
        remaining = execution['timeout_s'] - (time.monotonic() - started)
        if remaining <= 0:
            raise TimeoutError('Source-check deadline passed during environment preparation')
        data = dict(tests=inventory['tests'], base_commit=environment['base_commit'])
        source = PROGRAM + '\nmain(' + repr(data) + ')\n'
        command = 'python -c ' + shlex.quote("import sys;exec(compile(sys.stdin.read(),'<source-check>','exec'))")
        executed = env.execute(command, cwd=environment['cwd'], timeout=remaining,
                               stdin_data=source, bounded_capture=False)
        if executed.get('returncode') != 0:
            raise RuntimeError('Source probe failed: ' + str(executed.get('output', ''))[-3000:])
        detail = json.loads(executed['output'])
        result.update(detail)
    except Exception as exc:
        result.update(status='incomplete', code='source_environment_error', error=f'{type(exc).__name__}: {exc}')
    finally:
        if env is not None:
            try:
                env.cleanup(force_remove=True)
                if not env.wait_for_cleanup(timeout=None):
                    raise RuntimeError('Source-check container cleanup is pending')
                verified = subprocess.run([env._docker_exe, 'ps', '-aq', '--filter', 'id=' + cid],
                                          capture_output=True, text=True, timeout=15)
                if verified.returncode or verified.stdout.strip():
                    raise RuntimeError('Source-check container removal could not be confirmed')
            except Exception as exc:
                result.update(status='incomplete', code='source_check_cleanup_error', error=str(exc))
        result['elapsed_seconds'] = time.monotonic() - started
    return result


def install(hermes, images=None):
    handler = getattr(hermes, '_TrajectoryRequestHandler', None)
    if handler is None:  # Offline generator fixtures have no HTTP server.
        return
    original = handler.do_POST
    def post(self):
        if urlparse(self.path).path != '/v1/source-environment-checks':
            return original(self)
        if not self._authorized():
            return self._send_json(401, dict(error='Unauthorized source check'))
        try:
            body = self._read_payload()
            with images.using([body['environment']['image_ref']]) if images is not None else nullcontext():
                result = check(body)
        except Exception as exc:
            return self._send_json(400, dict(error=f'{type(exc).__name__}: {exc}'))
        return self._send_json(200, result)
    handler.do_POST = post
