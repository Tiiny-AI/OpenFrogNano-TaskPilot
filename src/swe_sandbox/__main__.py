"""Explicit producer CLI and read-only queries. No hidden prepare in consumers."""

import argparse
import json
import os
from pathlib import Path
import shlex
import signal
import subprocess
import sys
import threading

from .docker import Docker, prepare_one
from .spec import PreparationError, encode
from .workflow import build_plan, run_prepare_workflow


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="command", required=True)
    compiler = sub.add_parser('compile')
    compiler.add_argument('--recipes', required=True)
    compiler.add_argument('--concurrency', type=int, required=True)
    compiler.add_argument('--eval-data')
    compiler.add_argument('--train-data')
    compiler.add_argument('--eval-target')
    compiler.add_argument('--train-target')
    compiler.add_argument('--out', required=True)
    from . import prepare_training_images, prepare_verified_images
    for name, module in [('prepare-training-images', prepare_training_images),
                         ('prepare-verified-images', prepare_verified_images)]:
        command = sub.add_parser(name, description=module.__doc__)
        module.add_arguments(command)
        command.set_defaults(image_producer=module.run, image_parser=command)
    single = sub.add_parser("prepare-one")
    single.add_argument("--cache-root")
    single.add_argument("--invocation")
    cancel = sub.add_parser("cancel")
    cancel.add_argument("--invocation", required=True)
    owner = sub.add_parser('owner')
    owner.add_argument('action', choices=('acquire', 'release'))
    owner.add_argument('--token', required=True)
    owner.add_argument('--workflow', default='explicit-prepare-one')
    workflow = sub.add_parser("workflow")
    workflow.add_argument("--input", type=Path, required=True)
    workflow.add_argument("--directory", type=Path, required=True)
    workflow.add_argument("--wait-start", action="store_true")
    launcher = sub.add_parser("launch")
    launcher.add_argument("--input", type=Path, required=True)
    launcher.add_argument("--directory", type=Path, required=True)
    launcher.add_argument('--start-immediately', action='store_true')
    launcher.add_argument("rl_command", nargs=argparse.REMAINDER)
    a = p.parse_args()
    if hasattr(a, "image_producer"):
        return a.image_producer(a, a.image_parser)
    if a.command == 'compile':
        from .inputs import compile_inputs, write_inputs
        config, evidence = compile_inputs(a.recipes, concurrency=a.concurrency,
            evaluation=a.eval_data, training=a.train_data,
            eval_target=a.eval_target, train_target=a.train_target)
        build_plan(config.get('eval', []), config.get('train', []), config['concurrency'])
        write_inputs(a.out, config, evidence)
        return
    if a.command == "launch":
        from .launcher import launch
        command = a.rl_command[1:] if a.rl_command[:1] == ["--"] else a.rl_command
        if not command:
            p.error("launch requires an RL command after --")
        raise SystemExit(launch(a.input, a.directory, command, start_immediately=a.start_immediately))
    from .docker import cache_directory, atomic_json
    from .workflow import _alive, process_identity
    if a.command == 'owner':
        from .ownership import acquire, release
        if a.action == 'acquire':
            acquire(a.token, a.workflow)
        else:
            release(a.token)
        return
    if a.command == "cancel":
        import re
        if not re.fullmatch('[0-9a-f]{32}', a.invocation):
            p.error("invalid invocation")
        path = cache_directory() / "active" / (a.invocation + ".json")
        atomic_json(cache_directory() / "cancelled" / (a.invocation + ".json"), dict(cancelled=True))
        if path.exists():
            active = json.loads(path.read_bytes())
            if _alive(active['pid'], active['process_start']):
                os.kill(active['pid'], signal.SIGTERM)
        return
    if a.command == "prepare-one":
        stop = threading.Event()
        for sig in (signal.SIGINT, signal.SIGTERM):
            signal.signal(sig, lambda *_: stop.set())
        active_path = None
        if a.invocation:
            import re
            if not re.fullmatch('[0-9a-f]{32}', a.invocation):
                p.error("invalid invocation")
            active_path = cache_directory(a.cache_root) / 'active' / (a.invocation + '.json')
            atomic_json(active_path, dict(pid=os.getpid(), process_start=process_identity()))
            if (cache_directory(a.cache_root) / 'cancelled' / (a.invocation + '.json')).exists():
                stop.set()
        manual_token = None
        if not a.invocation:
            import uuid
            from .ownership import acquire
            manual_token = uuid.uuid4().hex
            acquire(manual_token, 'explicit-prepare-one', a.cache_root)
        try:
            print(encode(prepare_one(json.load(sys.stdin), a.cache_root, stop=stop)).decode(), end="")
        finally:
            if active_path:
                active_path.unlink(missing_ok=True)
            if manual_token:
                from .ownership import release
                release(manual_token, a.cache_root)
        return
    config = json.loads(a.input.read_bytes())
    expected = {'concurrency', 'eval', 'train'}
    if set(config) != expected:
        raise PreparationError('Invalid frozen workflow input fields')
    plan = build_plan(config.get("eval", []), config.get("train", []), config["concurrency"])
    if os.environ.get('SWE_SANDBOX_CACHE') and any(i['target'] != 'local' for i in plan['items'].values()):
        raise PreparationError('Remote workflows currently require the default node-local cache on every participant')
    stop = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.set())
    package_root = str(Path(__file__).resolve().parents[1])
    from .transport import SSHConnections
    connections = SSHConnections(dict.fromkeys(i['target'] for i in plan['items'].values() if i['target'] != 'local'), config['concurrency'])
    # Bound unauthenticated SSH handshakes, not running Docker preparations.
    # sshd MaxStartups commonly rejects a burst of 64 independent connections.
    ssh_admission = threading.BoundedSemaphore(1)
    def remote(item, command, data=None, timeout=60):
        target = item["target"]
        argv = command if target == "local" else ["ssh", '-S', str(connections.control(target)), '-o', 'ControlMaster=no', '-o', 'ProxyCommand=false', "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", target, shlex.join(command)]
        with ssh_admission:
            result = subprocess.run(argv, input=data, capture_output=True, timeout=timeout)
        if result.returncode:
            raise PreparationError(result.stderr.decode(errors="replace")[-3000:])
        return result.stdout
    def preflight(item):
        image = json.loads(remote(item, ["docker", "image", "inspect", item["spec"]["source_image_ref"]]))[0]
        if item["spec"]["source_image_ref"] not in image.get("RepoDigests", []):
            raise PreparationError("Original source image not preloaded")
        if image.get('Os') + '/' + image.get('Architecture') != item['spec']['platform']:
            raise PreparationError('Original source image platform mismatch')
        if image['Config'].get('Volumes'):
            raise PreparationError('Source image volumes require a qualified recipe')
    def execute(item):
        if item['target'] == 'local':
            return execute_connected(item)
        with connections.job(item['target']) as control:
            return execute_connected(item, control)
    def execute_connected(item, control=None):
        if stop.is_set():
            raise PreparationError("Workflow stopped")
        if item["target"] == "local":
            return prepare_one(item["spec"], stop=stop)
        import uuid,time
        invocation = uuid.uuid4().hex
        prefix = ["env", "PYTHONPATH=" + package_root, sys.executable, "-m", "swe_sandbox"]
        command = prefix + ["prepare-one", "--invocation", invocation]
        from .transport import start_authenticated
        with ssh_admission:
            proc = start_authenticated(item['target'], command, stop=stop, control=control)
        cancelled = False
        deadline = time.monotonic() + item['spec']['prepare_timeout_s'] + 180
        first = True
        try:
            while True:
                if (stop.is_set() or time.monotonic() >= deadline) and not cancelled:
                    remote(item, prefix + ['cancel', '--invocation', invocation])
                    cancelled = True
                try:
                    out, err = proc.communicate(input=encode(item['spec']) if first else None, timeout=.2)
                    break
                except subprocess.TimeoutExpired:
                    first = False
            if proc.returncode:
                raise PreparationError(err.decode(errors='replace')[-3000:])
            return json.loads(out)
        finally:
            if proc.poll() is None:
                remote(item, prefix + ['cancel', '--invocation', invocation])
                proc.wait()
    # Reserve each daemon's writer scope once, including across distinct run dirs.
    import uuid
    token = uuid.uuid4().hex
    acquired = []
    targets = {item['target']: item for item in plan['items'].values()}
    prefix = ['env', 'PYTHONPATH=' + package_root, sys.executable, '-m', 'swe_sandbox', 'owner']
    try:
        for item in targets.values():
            remote(item, prefix + ['acquire', '--token', token, '--workflow', str(a.directory.resolve())])
            acquired.append(item)
        run_prepare_workflow(plan, a.directory, execute=execute, preflight=preflight, stop=stop,
                             start_gate=a.directory / 'initial-eval-started.json' if a.wait_start else None)
    finally:
        errors = []
        for item in reversed(acquired):
            try:
                remote(item, prefix + ['release', '--token', token])
            except Exception as exc:
                errors.append(str(exc))
        connections.close()
        if errors:
            raise PreparationError('Producer ownership cleanup failed: ' + '; '.join(errors))


if __name__ == "__main__":
    main()
