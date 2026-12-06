"""Foreground resident solver owner, independent of any task-generation batch.

Run under a dedicated tmux/user service with fixed TaskPilot/Molt/vLLM source.
SIGINT/SIGTERM close attachment admission, wait for the current batch to release
its lease, then stop only this owner's router and engines. No automatic restart.
"""

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import signal
from threading import Event
from uuid import uuid4

from taskpilot.adapters.molt_runtime import encode
from taskpilot.adapters.solver_manifest import NAMESPACE, probe_models, validate_manifest


class SolverCoordinator:
    """One active batch at a time. No lease expiry, score reuse or automatic takeover."""

    def __init__(self, manifest, router):
        self.manifest = deepcopy(manifest)
        self.router = router
        self.client = None
        self.stopping = False

    def acquire(self, deployment_id, client):
        if deployment_id != self.manifest['deployment_id'] or self.stopping:
            raise RuntimeError('Solver deployment is stale or stopping')
        if not isinstance(client, str) or not client:
            raise ValueError('A nonempty batch lease identity is required')
        if self.client is not None and self.client != client:
            raise RuntimeError('Resident solver is already leased by another batch')
        import ray
        actual_url = ray.get(self.router.ready.remote(timeout_s=3), timeout=5)
        if actual_url != self.manifest['metadata']['router_url']:
            raise RuntimeError('Resident solver router identity changed')
        self.client = client
        return deepcopy(self.manifest)

    def release(self, client):
        if self.client != client:
            return False
        self.client = None
        return True

    def status(self):
        return dict(state='draining' if self.stopping else 'ready', client=self.client)

    def begin_stop(self):
        self.stopping = True
        return self.status()


def deployment_manifest(runtime, nodes, deployment_id):
    relevant = set(runtime.solver_nodes) | {runtime.control_node}
    return validate_manifest(dict(schema_version=1, deployment_id=deployment_id,
        coordinator=dict(name='taskpilot-solver-' + deployment_id, namespace=NAMESPACE),
        checkpoint=str(Path(runtime.checkpoint).resolve()), model_id='policy',
        ray_address=runtime.ray_address, control_node=runtime.control_node,
        max_context_tokens=runtime.max_context_tokens, engine_seed=runtime.engine_seed,
        engine_options=runtime.engine_options, metadata=runtime.metadata,
        node_ids={ip: nodes[ip]['NodeID'] for ip in relevant}))


def owner_plan(config, output):
    if 'external_solver' in config.get('runtime', {}):
        raise ValueError('A resident owner needs owned solver settings, not an external manifest')
    return dict(output=str(Path(output).resolve()), checkpoint=config['inputs']['checkpoint'],
                execution={key: config['execution'][key] for key in
                           ('ray_address', 'control_node', 'solver_nodes', 'solver_endpoint', 'resources')},
                max_context_tokens=config['calibration']['budget']['max_context_tokens'],
                runtime={key: value for key, value in config.get('runtime', {}).items()
                         if key not in {'grading_cpus', 'grading_memory_mib', 'grading_wait_seconds'}},
                creates_task_sessions=False, automatic_restart=False)


def serve(config, output, stop, *, poll_seconds=1):
    """Start once. Retain this driver for the entire independent deployment lifetime."""
    from taskpilot.generation.round import make_runtime
    plan = owner_plan(config, output)
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    (output / 'plan.json').write_bytes(encode(plan))
    runtime = make_runtime(config, output / 'pipeline')
    runtime.output_root = output
    coordinator = None
    published = False
    try:
        if stop.is_set():
            return
        runtime.start_solver()
        import ray
        from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy
        nodes = {n['NodeManagerAddress']: n for n in ray.nodes() if n['Alive']}
        manifest = deployment_manifest(runtime, nodes, uuid4().hex)
        probes = probe_models(manifest)
        if stop.is_set():
            return
        placement = NodeAffinitySchedulingStrategy(nodes[runtime.control_node]['NodeID'], soft=False)
        actor = ray.remote(num_cpus=0, max_restarts=0, max_task_retries=0)(SolverCoordinator)
        coordinator = actor.options(**manifest['coordinator'], scheduling_strategy=placement).remote(manifest, runtime.router)
        ray.get(coordinator.status.remote(), timeout=15)
        raw = encode(manifest)
        with (output / 'manifest.json').open('xb') as stream:
            stream.write(raw)
        (output / 'ready.json').write_bytes(encode(dict(
            manifest=dict(path=str(output / 'manifest.json'), sha256=hashlib.sha256(raw).hexdigest()),
            models=probes, model_generations=False)))
        published = True
        print(json.dumps(dict(status='ready', manifest=str(output / 'manifest.json'),
                              sha256=hashlib.sha256(raw).hexdigest())), flush=True)
        while not stop.wait(poll_seconds):
            ray.get(coordinator.status.remote(), timeout=15)
    finally:
        try:
            if coordinator is not None:
                import ray
                status = ray.get(coordinator.begin_stop.remote(), timeout=15)
                if status['client'] is not None:
                    print('Resident solver draining: waiting for the active batch lease; no forced takeover.', flush=True)
                while status['client'] is not None:
                    # The event is already set; do not spin on Event.wait here.
                    import time
                    time.sleep(poll_seconds)
                    status = ray.get(coordinator.status.remote(), timeout=15)
                ray.kill(coordinator, no_restart=True)
        finally:
            runtime.close()
            (output / 'stopped.json').write_bytes(encode(dict(stopped=True, readiness_published=published)))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True, help='Frozen complete run-config JSON. Use only the solver layout and do not generate tasks')
    parser.add_argument('--output', type=Path, required=True, help='New solver deployment directory, separate from the run directory')
    parser.add_argument('--dry-run', action='store_true', help='Validate local configuration without creating a directory or connecting to Ray or HTTP')
    args = parser.parse_args(argv)
    try:
        from taskpilot.contracts.bundle import read_json_file
        from taskpilot.contracts import validate_document
        from taskpilot.config import check_run_inputs
        config, _ = read_json_file(args.config)
        validate_document('run-config', config)
        check_run_inputs(config)
        plan = owner_plan(config, args.output)
        if args.output.exists():
            raise ValueError('Solver deployment output already exists; no resume or ownership transfer')
        if args.dry_run:
            print(json.dumps(plan, ensure_ascii=False, indent=2))
            return 0
        stop = Event()
        previous = {}
        try:
            for sig in (signal.SIGINT, signal.SIGTERM):
                previous[sig] = signal.signal(sig, lambda *_: stop.set())
            serve(config, args.output, stop)
        finally:
            for sig, handler in previous.items():
                signal.signal(sig, handler)
        return 0
    except (OSError, ValueError) as exc:
        parser.exit(2, str(exc) + '\n')


if __name__ == '__main__':
    raise SystemExit(main())
