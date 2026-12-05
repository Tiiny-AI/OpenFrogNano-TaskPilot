"""Supervise one preparation workflow alongside the existing RL command."""

import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from .spec import PreparationError


def launch(config_path, directory, command, *, start_immediately=False):
    directory = Path(directory).resolve()
    if directory.exists():
        raise PreparationError("Refuse to overwrite an existing workflow directory")
    env = dict(os.environ, SWE_SANDBOX_WORKFLOW=str(directory))
    children = []
    stopping = False
    def reason(value):
        from .control import atomic_control_json as atomic_json
        atomic_json(directory / 'shutdown-request.json', dict(reason=value, requested_at=time.time()))
    def interrupt(*_):
        nonlocal stopping
        stopping = True
        reason('operator_stopped')
        for child in children:
            if child.poll() is None:
                child.send_signal(signal.SIGINT)
    old_handlers = {s: signal.signal(s, interrupt) for s in (signal.SIGINT, signal.SIGTERM)}
    workflow = None
    try:
        workflow = subprocess.Popen([sys.executable, "-u", "-m", "swe_sandbox", "workflow", "--input", str(config_path),
                                     "--directory", str(directory), "--wait-start"], env=env)
        children.append(workflow)
        status_file = directory / "status.json"
        # All original images must pass preflight before the RL process starts.
        while True:
            if stopping or workflow.poll() is not None:
                raise PreparationError("Preparation preflight stopped or failed")
            if status_file.exists():
                status = json.loads(status_file.read_bytes())
                if status["status"] == "WAITING_FOR_INITIAL_EVAL":
                    break
                if status["status"] in ("FAILED", "OPERATOR_STOPPED"):
                    raise PreparationError("Preparation preflight failed: " + str(status.get("error")))
            time.sleep(.1)
        if start_immediately:
            from .control import atomic_control_json as atomic_json
            atomic_json(directory / 'initial-eval-started.json', dict(started_at=time.time(), trigger='pipeline_start'))
        rl = subprocess.Popen(command, env=env)
        children.append(rl)
        workflow_failure_forwarded = False
        while rl.poll() is None:
            if workflow.poll() is not None and workflow.returncode and not workflow_failure_forwarded:
                rl.send_signal(signal.SIGINT)
                workflow_failure_forwarded = True
            time.sleep(.2)
        code = rl.returncode
        cancelled_on_success = False
        if workflow.poll() is None:
            if not stopping:
                reason('consumer_completed' if code == 0 else 'consumer_failed')
            cancelled_on_success = code == 0 and not stopping
            workflow.send_signal(signal.SIGINT)
        workflow.wait()
        if code:
            return code
        if workflow.returncode == 0:
            return 0
        if cancelled_on_success:
            status = json.loads(status_file.read_bytes())
            if status['status'] == 'CANCELLED':
                return 0
        return 1
    finally:
        # Graceful, owned child processes only; no shared service restart or actor kill.
        for child in children:
            if child.poll() is None:
                child.send_signal(signal.SIGINT)
        for child in reversed(children):
            child.wait()
        for sig, previous in old_handlers.items():
            signal.signal(sig, previous)
