"""One producer, eval then train, fixed global concurrency; consumers never prepare."""

import asyncio
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import threading
import time

from .docker import Docker, prepare_one
from .control import atomic_control_json as atomic_json, shared_directory
from .spec import PreparationError, digest, resolve_spec


def read_record(path, *, grace=30):
    """Control records can briefly disappear across rename on the shared FUSE mount."""
    deadline = time.monotonic() + grace
    while True:
        try:
            return json.loads(Path(path).read_bytes())
        except (FileNotFoundError, json.JSONDecodeError):
            if time.monotonic() >= deadline:
                raise PreparationError('Preparation control record unavailable: ' + str(path))
            time.sleep(.05)


def build_plan(evaluation, training, concurrency):
    if not isinstance(concurrency, int) or isinstance(concurrency, bool) or concurrency <= 0:
        raise PreparationError("Preparation concurrency must be a fixed positive integer")
    items, phases = {}, {}
    stages = tuple((phase, rows) for phase, rows in (("eval", evaluation), ("train", training)) if rows)
    for phase, rows in stages:
        phase_ids = []
        for row in rows:
            if set(row) != {"target", "spec"} or not isinstance(row["target"], str) or not row["target"]:
                raise PreparationError("Invalid target/spec work item")
            resolved = resolve_spec(row["spec"])
            item_id = digest(dict(target=row["target"], key=resolved["key"]))
            if item_id not in items:
                items[item_id] = dict(item_id=item_id, target=row["target"], **resolved)
            if item_id not in phase_ids:
                phase_ids.append(item_id)
        phases[phase] = phase_ids
    return dict(schema_version=1, concurrency=concurrency, items=items, phases=phases,
                stage_order=[phase for phase, _ in stages])


def _alive(pid, identity):
    try:
        raw = Path("/proc/{}/stat".format(pid)).read_text()
        return raw.rsplit(")", 1)[1].split()[19] == identity
    except (OSError, IndexError):
        return False


def process_identity():
    return Path("/proc/self/stat").read_text().rsplit(")", 1)[1].split()[19]


def run_prepare_workflow(plan, directory, execute=None, preflight=None, stop=None, start_gate=None):
    """The launcher owns this directory exclusively; no per-image locks or retries."""
    directory = shared_directory(directory)
    # Exclusive owner record is a startup admission guard, never a consumer/prepare mutex.
    with (directory / "owner.json").open("x") as owner:
        os.fchown(owner.fileno(), -1, directory.stat().st_gid)
        os.fchmod(owner.fileno(), 0o664)
        json.dump(dict(pid=os.getpid(), process_start=process_identity()), owner)
    atomic_json(directory / "plan.json", plan)
    shared_directory(directory / "items")
    stop = stop or threading.Event()
    status = dict(status="PREFLIGHT", pid=os.getpid(), process_start=process_identity(), owner_host=socket.gethostname(),
                  started_at=time.time(), concurrency=plan["concurrency"])
    heartbeat_stop = threading.Event()
    def heartbeat():
        while not heartbeat_stop.is_set():
            atomic_json(directory / 'owner-alive.json', dict(updated_at=time.time()))
            heartbeat_stop.wait(1)
    heartbeat_thread = threading.Thread(target=heartbeat, daemon=True)
    heartbeat_thread.start()
    def publish(state, **kw):
        status.update(status=state, **kw)
        atomic_json(directory / "status.json", status)
    def local_execute(item):
        if item["target"] != "local":
            raise PreparationError("Remote target requires a configured executor")
        return prepare_one(item["spec"], stop=stop)
    execute = execute or local_execute
    try:
        # Validate ALL source images before dispatching even the first eval item.
        for item in plan["items"].values():
            if stop.is_set():
                raise PreparationError("Workflow stopped")
            if preflight:
                preflight(item)
            else:
                if item["target"] != "local":
                    raise PreparationError("Remote target requires preflight")
                image = Docker().inspect(item["spec"]["source_image_ref"])
                if item["spec"]["source_image_ref"] not in image.get("RepoDigests", []):
                    raise PreparationError("Original image is not preloaded")
            atomic_json(directory / "items" / (item["item_id"] + ".json"), dict(status="PENDING"))
        if start_gate is not None:
            publish("WAITING_FOR_INITIAL_EVAL")
            while not Path(start_gate).exists():
                if stop.wait(.2):
                    raise PreparationError("Workflow stopped before initial evaluation")
        completed = set()
        receipts = {}
        with ThreadPoolExecutor(max_workers=plan["concurrency"]) as pool:
            for phase in plan.get('stage_order', ['eval', 'train']):
                phase_started_at = time.time()
                atomic_json(directory / (phase + '-started.json'), dict(started_at=phase_started_at))
                publish(phase.upper() + "_PREPARING", phase_started_at=phase_started_at)
                pending = iter(i for i in plan["phases"][phase] if i not in completed)
                running = {}
                exhausted = False
                while running or not exhausted:
                    if stop.is_set():
                        raise PreparationError("Workflow stopped")
                    while len(running) < plan["concurrency"] and not exhausted:
                        item_id = next(pending, None)
                        if item_id is None:
                            exhausted = True
                            break
                        atomic_json(directory / "items" / (item_id + ".json"), dict(status="PREPARING", started_at=time.time()))
                        running[pool.submit(execute, plan["items"][item_id])] = item_id
                    if not running:
                        continue
                    done, _ = wait(running, timeout=0.2, return_when=FIRST_COMPLETED)
                    # Inspect every finished result before scheduling replacement work.
                    failed = []
                    for future in done:
                        item_id = running.pop(future)
                        try:
                            receipt = future.result()
                            if receipt["key"] != plan["items"][item_id]["key"] or receipt["status"] != "READY":
                                raise PreparationError("Producer returned a mismatched receipt")
                            atomic_json(directory / "items" / (item_id + ".json"), dict(status="READY", receipt=receipt,
                                        ready_published_at=time.time()))
                            receipts[item_id] = receipt
                            completed.add(item_id)
                        except Exception as exc:
                            atomic_json(directory / "items" / (item_id + ".json"), dict(status="FAILED", error=str(exc)))
                            failed.append(str(exc))
                    if failed:
                        publish("FAILED", error=failed, completed_at=time.time())
                        stop.set()
                        raise PreparationError("; ".join(failed))
                atomic_json(directory / (phase + "-completed.json"), dict(completed_at=time.time(), items=plan["phases"][phase]))
        # Publish the final receipts in the same atomic record as COMPLETED.
        # Cross-node readers may observe status before individual item renames.
        publish("COMPLETED", completed_at=time.time(), receipts=receipts)
    except BaseException as exc:
        stopped = stop.is_set() and status["status"] != "FAILED"
        stop.set()
        terminal = 'FAILED'
        if stopped:
            shutdown = directory / 'shutdown-request.json'
            reason = read_record(shutdown)['reason'] if shutdown.exists() else 'operator_stopped'
            terminal = {'operator_stopped': 'OPERATOR_STOPPED', 'consumer_completed': 'CANCELLED',
                        'consumer_failed': 'FAILED'}[reason]
        publish(terminal, error=str(exc), completed_at=time.time())
        raise
    finally:
        heartbeat_stop.set()
        heartbeat_thread.join()


def find_item(directory, image_ref, base_commit, *, target=None):
    plan = read_record(Path(directory) / 'plan.json')
    matches = [i for i in plan["items"].values()
               if i["spec"]["source_image_ref"].rsplit("@", 1)[-1] == image_ref.rsplit("@", 1)[-1]
               and i["spec"]["base_commit"] == base_commit and (target is None or i["target"] == target)]
    if len(matches) != 1:
        raise PreparationError("Environment absent or ambiguous in frozen preparation plan")
    return matches[0]


def inspect_item(directory, item_id):
    directory = Path(directory)
    plan = read_record(directory / 'plan.json')
    if item_id not in plan["items"]:
        raise PreparationError("Unknown preparation work item")
    path = directory / "items" / (item_id + ".json")
    state = read_record(directory / 'status.json')
    if state['status'] == 'COMPLETED':
        receipt = state.get('receipts', {}).get(item_id)
        if receipt is None:
            raise PreparationError('Completed workflow is missing a final receipt')
        item = dict(status='READY', receipt=receipt)
    else:
        item = read_record(path) if path.exists() or state['status'] != 'PREFLIGHT' else dict(status="PENDING")
    if state["status"] in ("FAILED", "OPERATOR_STOPPED", "CANCELLED"):
        raise PreparationError("Preparation workflow ended: " + str(state.get("error", state["status"])))
    if item["status"] == "FAILED":
        raise PreparationError("Environment preparation failed: " + str(item.get("error")))
    if item["status"] == "READY":
        receipt = item["receipt"]
        expected = plan["items"][item_id]
        if receipt["key"] != expected["key"] or receipt["identity"] != expected["identity"]:
            raise PreparationError("Published environment identity mismatch")
        return receipt
    if state.get('owner_host') == socket.gethostname():
        alive = _alive(state["pid"], state["process_start"])
    else:
        # Do not gate reads on exists(): PFS negative dentry caching can keep
        # that probe false even after another node has published the heartbeat.
        # Allow its metadata cache to expire before declaring an ungraceful exit.
        last_seen = read_record(directory / 'owner-alive.json')['updated_at']
        alive = time.time() - last_seen < 120
    if state["status"] == "COMPLETED" or not alive:
        raise PreparationError("Preparation producer exited without READY")
    return None


async def wait_prepared(directory, item_id):
    """Wait without a solve/score deadline; cancellation never cancels the producer."""
    while True:
        receipt = await asyncio.to_thread(inspect_item, directory, item_id)
        if receipt is not None:
            return receipt
        await asyncio.sleep(0.2)


def notify_initial_evaluation():
    """Trainer phase notification; never invoked by a model or per-image consumer."""
    directory = os.environ.get("SWE_SANDBOX_WORKFLOW")
    if directory:
        path = Path(directory) / "initial-eval-started.json"
        if not path.exists():
            atomic_json(path, dict(started_at=time.time()))
