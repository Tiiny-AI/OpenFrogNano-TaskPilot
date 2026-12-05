"""Ownership and attachment checks use only fake Ray actors and fake HTTP."""

from copy import deepcopy
import hashlib
import json
from pathlib import Path
from threading import Event
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest

from taskpilot.adapters.molt_runtime import MoltRuntime, encode
from taskpilot.adapters import solver_manifest as manifests
from taskpilot.adapters.solver_manifest import probe_models as probe_live_models
from taskpilot.solver_service import SolverCoordinator, deployment_manifest, owner_plan
from test_molt_runtime import backend
from test_runtime_protocols import builder, example


@pytest.fixture
def resident(backend, tmp_path, monkeypatch, request):
    owner = backend.runtime
    if getattr(request, 'param', 1) == 4:
        ips = ['10.0.0.8', '10.0.0.9', '10.0.0.10', '10.0.0.7']
        owner.solver_nodes = tuple(ips)
        owner.tensor_parallel_size = 4
        owner.engines_per_node = 2
        owner.rollout_resource_name = 'taskpilot_rollout'
        nodes = [dict(NodeManagerAddress=ip, NodeID='solver' + str(i), Alive=True,
                      Resources=dict(GPU=8, taskpilot_rollout=8)) for i, ip in enumerate(ips)]
        nodes.append(dict(NodeManagerAddress=owner.control_node, NodeID='control', Alive=True, Resources={}))
        backend.ray.nodes = lambda nodes=nodes: nodes
        backend.ray.available_resources = lambda: dict(GPU=32, taskpilot_rollout=32)
        backend.urls = [f'http://{ip}:{32000+i}' for ip in ips for i in range(2)]
        backend.engines = [Mock() for _ in backend.urls]
        for actor, url in zip(backend.engines, backend.urls):
            actor.serve_openai.remote.return_value = url
        backend.create_engines.return_value = backend.engines
    owner.start_solver()
    nodes = {n['NodeManagerAddress']: n for n in backend.ray.nodes()}
    manifest = deployment_manifest(owner, nodes, 'a' * 32)
    path = tmp_path / 'manifest.json'
    raw = encode(manifest)
    path.write_bytes(raw)
    ref = dict(path=str(path), sha256=hashlib.sha256(raw).hexdigest())
    coordinator = SolverCoordinator(manifest, backend.router)
    handle = NS(**{name: NS(remote=Mock(wraps=getattr(coordinator, name)))
                   for name in ('acquire', 'release', 'status', 'begin_stop')})
    backend.ray.get_actor = Mock(return_value=handle)
    probes = Mock(return_value=[dict(url=url) for url in manifest['metadata']['engine_urls']])
    monkeypatch.setattr(manifests, 'probe_models', probes)

    def client(name='batch', **options):
        options = dict(tensor_parallel_size=owner.tensor_parallel_size, engines_per_node=owner.engines_per_node,
                       rollout_resource_name=owner.rollout_resource_name, **options)
        return MoltRuntime('/fixed/model', 'http://new-hermes:8765', tmp_path / name,
            runtime_env={}, ray_address=owner.ray_address, control_node=owner.control_node,
            solver_nodes=owner.solver_nodes, solver_endpoint=owner.solver_endpoint,
            external_solver=ref, **options)

    return NS(backend=backend, owner=owner, manifest=manifest, path=path, ref=ref,
              coordinator=coordinator, handle=handle, probes=probes, client=client)


def test_owner_starts_only_engines_and_router(resident):
    assert resident.owner.worker is None
    resident.backend.worker_type.remote.assert_not_called()
    assert not (resident.owner.output_root / 'engines.json').exists()
    assert resident.coordinator.status() == dict(state='ready', client=None)


def test_attach_uses_only_batch_cpu_worker_and_preserves_manifest(resident):
    client = resident.client()
    assert client.start() == resident.backend.urls
    assert client.engines == [] and client.router is None
    assert resident.backend.create_engines.call_count == 1  # owner only
    assert resident.backend.router_type.remote.call_count == 1
    resident.backend.ray.get_actor.assert_called_once_with(**resident.manifest['coordinator'])
    assert resident.coordinator.client == client.lease_id
    args = resident.backend.worker_type.remote.call_args.args
    assert args[0] == resident.manifest['metadata']['router_url']
    assert args[2] == 'http://new-hermes:8765' and args[3] == str(client.output_root)
    assert (client.output_root / 'solver-manifest.json').read_bytes() == resident.path.read_bytes()
    assert json.loads((client.output_root / 'solver-attachment.json').read_text())['owns_solver'] is False
    client.close()
    assert resident.coordinator.client is None
    assert [call.args[0] for call in resident.backend.ray.kill.call_args_list] == [resident.backend.worker]
    resident.backend.router.__ray_call__.remote.assert_not_called()
    resident.backend.ray.util.remove_placement_group.assert_not_called()
    client.close()  # no second release/shutdown/kill
    assert resident.backend.ray.kill.call_count == 1


def test_sequential_batches_keep_gpu_owner_but_use_fresh_workers_and_outputs(resident):
    workers = [Mock(), Mock()]
    resident.backend.worker_type.remote.side_effect = workers
    clients = [resident.client('run-one'), resident.client('run-two')]
    for client in clients:
        client.start()
        client.close()
    assert clients[0].output_root != clients[1].output_root
    receipts = [json.loads((client.output_root / 'solver-attachment.json').read_text()) for client in clients]
    assert receipts[0]['lease_id'] != receipts[1]['lease_id']
    assert resident.backend.create_engines.call_count == 1
    assert [call.args[0] for call in resident.backend.ray.kill.call_args_list] == workers
    assert resident.owner.engines == resident.backend.engines
    assert resident.owner.router == resident.backend.router


@pytest.mark.parametrize('mismatch', ['checkpoint', 'context', 'tp', 'nodes', 'router', 'seed', 'options', 'stale-node'])
def test_external_mismatch_never_starts_gpu_or_cpu_resources(resident, mismatch):
    client = resident.client()
    if mismatch == 'checkpoint': client.checkpoint = '/different/model'
    elif mismatch == 'context': client.max_context_tokens += 1
    elif mismatch == 'tp': client.tensor_parallel_size = 4
    elif mismatch == 'nodes': client.solver_nodes = ('different-node',)
    elif mismatch == 'router': client.solver_endpoint = 'http://10.0.0.3:9999'
    elif mismatch == 'seed': client.engine_seed += 1
    elif mismatch == 'options': client.engine_options['max_num_batched_tokens'] += 1
    else:
        nodes = resident.backend.ray.nodes()
        nodes[0]['NodeID'] = 'new-node-id'
        resident.backend.ray.nodes = lambda: nodes
    with pytest.raises(ValueError):
        client.start()
    client.close()
    assert resident.backend.create_engines.call_count == 1
    resident.backend.worker_type.remote.assert_not_called()
    resident.backend.ray.kill.assert_not_called()
    assert resident.coordinator.client is None


def test_modified_manifest_rejected_before_ray_connection(resident):
    resident.path.write_text('{}')
    count = resident.backend.ray.init.call_count
    client = resident.client()
    with pytest.raises(ValueError, match='digest'):
        client.start()
    client.close()
    assert resident.backend.ray.init.call_count == count
    resident.backend.ray.get_actor.assert_not_called()
    resident.backend.ray.kill.assert_not_called()


@pytest.mark.parametrize('failure', ['probe', 'tokenizer', 'coordinator-manifest', 'archive'])
def test_failed_attach_releases_only_its_lease_and_cpu_worker(resident, failure):
    client = resident.client()
    if failure == 'probe':
        resident.probes.side_effect = RuntimeError('HTTP failed')
    elif failure == 'tokenizer':
        resident.backend.worker.ready.remote.side_effect = RuntimeError('tokenizer failed')
    elif failure == 'coordinator-manifest':
        resident.coordinator.manifest['engine_seed'] += 1
    else:
        client.output_root.mkdir()
        (client.output_root / 'solver-manifest.json').touch()
    with pytest.raises((RuntimeError, FileExistsError)):
        client.start()
    client.close()
    assert resident.coordinator.client is None
    killed = [call.args[0] for call in resident.backend.ray.kill.call_args_list]
    assert killed == ([resident.backend.worker] if failure == 'tokenizer' else [])
    resident.backend.router.__ray_call__.remote.assert_not_called()
    resident.backend.ray.util.remove_placement_group.assert_not_called()


def test_busy_solver_does_not_release_other_batch_lease(resident):
    first = resident.client('first')
    first.start()
    lease = resident.coordinator.client
    second = resident.client('second')
    with pytest.raises(RuntimeError, match='already leased'):
        second.start()
    second.close()
    assert resident.coordinator.client == lease
    resident.backend.ray.kill.assert_not_called()
    first.close()
    assert resident.coordinator.client is None


def test_owner_stop_refuses_new_attach_and_waits_for_current_release(resident):
    client = resident.client()
    client.start()
    assert resident.coordinator.begin_stop() == dict(state='draining', client=client.lease_id)
    with pytest.raises(RuntimeError, match='stopping'):
        resident.coordinator.acquire(resident.manifest['deployment_id'], 'another')
    assert resident.coordinator.release('another') is False
    client.close()
    assert resident.coordinator.status() == dict(state='draining', client=None)


def test_lost_worker_kill_does_not_release_batch_lease_or_touch_gpu_owner(resident):
    client = resident.client()
    client.start()
    lease = client.lease_id
    resident.backend.ray.kill.side_effect = RuntimeError('worker kill uncertain')
    with pytest.raises(RuntimeError, match='worker kill uncertain'):
        client.close()
    assert resident.coordinator.client == lease
    resident.handle.release.remote.assert_not_called()
    resident.backend.router.__ray_call__.remote.assert_not_called()


def test_external_cannot_be_used_as_owner_and_start_is_single_use(resident):
    client = resident.client()
    with pytest.raises(RuntimeError, match='cannot own'):
        client.start_solver()
    client.start()
    with pytest.raises(RuntimeError, match='single-use'):
        client.start()
    client.close()


@pytest.mark.parametrize('change', ['unknown', 'extra-url', 'wrong-host', 'tp', 'gpu', 'backend', 'policy',
                                  'coordinator', 'node-id', 'credentials', 'empty', 'version'])
def test_manifest_strict_structure_and_topology(resident, change):
    value = deepcopy(resident.manifest)
    meta = value['metadata']
    if change == 'unknown': value['secret'] = 'forbidden'
    elif change == 'extra-url': meta['engine_urls'].append(meta['engine_urls'][0])
    elif change == 'wrong-host': meta['engine_urls'][0] = 'http://192.0.2.99:8000'
    elif change == 'tp': meta['tensor_parallel_size'] = True
    elif change == 'gpu': meta['total_gpus'] += 1
    elif change == 'backend': meta['backend'] = 'ray'
    elif change == 'policy': meta['router_policy'] = 'random'
    elif change == 'coordinator': value['coordinator']['name'] = 'some-other-owner'
    elif change == 'node-id': value['node_ids'][value['control_node']] = ''
    elif change == 'credentials': meta['engine_urls'][0] = 'http://secret@10.0.0.5:8000'
    elif change == 'empty': meta['engines_per_node'] = {}
    else: value['schema_version'] = 2
    with pytest.raises(ValueError):
        manifests.validate_manifest(value)


def test_context_can_be_smaller_than_resident_capacity(resident):
    client = resident.client(max_context_tokens=32768)
    client.start()
    client.close()
    assert resident.manifest['max_context_tokens'] == 131072


def test_coordinator_probes_router_before_granting_lease(resident):
    resident.backend.router.ready.remote.side_effect = RuntimeError('router child died')
    with pytest.raises(RuntimeError, match='router child died'):
        resident.coordinator.acquire(resident.manifest['deployment_id'], 'batch')
    assert resident.coordinator.client is None


def test_real_probe_code_uses_only_read_only_http_and_rejects_wrong_model(resident, monkeypatch):
    # Call the real helper despite the fixture's no-network replacement.
    import httpx
    calls = []
    wrong = [False]
    class Client:
        def __init__(self, **kwargs):
            assert kwargs == dict(timeout=10, trust_env=False, follow_redirects=False)
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def get(self, url):
            calls.append(url)
            return NS(status_code=200, json=lambda: dict(data=[dict(
                id='wrong' if wrong[0] else 'policy', root='/fixed/model', max_model_len=131072)]))
    monkeypatch.setattr(httpx, 'Client', Client)
    real = probe_live_models
    rows = real(resident.manifest)
    assert len(rows) == 24
    assert calls[0].endswith('/health')
    assert all(url.endswith('/v1/models') for url in calls[1:])
    wrong[0] = True
    with pytest.raises(ValueError, match='model identity'):
        real(resident.manifest)


def test_service_owner_stops_without_any_allocation_if_cancelled_before_start(tmp_path, monkeypatch):
    from taskpilot import solver_service
    runtime = Mock()
    monkeypatch.setattr('taskpilot.generation.round.make_runtime', lambda *args: runtime)
    config = dict(inputs=dict(checkpoint='/fixed/model'), execution=dict(
        ray_address='unused', control_node='control', solver_nodes=['solver'], solver_endpoint='http://control:8000',
        resources={}), calibration=dict(budget=dict(max_context_tokens=65536)), runtime={})
    stop = Event(); stop.set()
    root = tmp_path / 'owner'
    solver_service.serve(config, root, stop)
    runtime.start_solver.assert_not_called()
    runtime.close.assert_called_once()
    assert not (root / 'manifest.json').exists()
    assert json.loads((root / 'stopped.json').read_text()) == dict(stopped=True, readiness_published=False)
    with pytest.raises(FileExistsError):
        solver_service.serve(config, root, stop)


def test_owner_plan_refuses_external_configuration():
    with pytest.raises(ValueError, match='owned solver settings'):
        owner_plan(dict(runtime=dict(external_solver={})), Path('/not-created'))


def owner_config():
    return dict(inputs=dict(checkpoint='/fixed/model'), execution=dict(
        ray_address='unused', control_node='control', solver_nodes=['solver'],
        solver_endpoint='http://control:8000', resources={}),
        calibration=dict(budget=dict(max_context_tokens=65536)), runtime={})


@pytest.mark.parametrize('leased', [False, True])
def test_owner_lifecycle_publishes_manifest_then_drains_before_killing_owned_actors(backend, tmp_path, monkeypatch, leased):
    from taskpilot import solver_service
    monkeypatch.setattr('taskpilot.generation.round.make_runtime', lambda *args: backend.runtime)
    monkeypatch.setattr(solver_service, 'probe_models', Mock(return_value=[]))
    state = {}
    def create(manifest, router):
        actual = SolverCoordinator(manifest, router)
        handle = NS(**{name: NS(remote=Mock(wraps=getattr(actual, name)))
                       for name in ('acquire', 'release', 'status', 'begin_stop')})
        state.update(actual=actual, handle=handle)
        return handle
    factory = Mock()
    factory.options.return_value = factory
    factory.remote.side_effect = create
    backend.ray.remote = Mock(return_value=lambda cls: factory)
    class Stop:
        def is_set(self): return False
        def wait(self, seconds):
            if leased:
                actual = state['actual']
                actual.acquire(actual.manifest['deployment_id'], 'active-batch')
                def finish():
                    assert actual.stopping
                    backend.ray.kill.assert_not_called()
                    actual.release('active-batch')
                    return actual.status()
                state['handle'].status.remote.side_effect = finish
            return True
    root = tmp_path / 'owner-deployment'
    solver_service.serve(owner_config(), root, Stop(), poll_seconds=0)
    raw = (root / 'manifest.json').read_bytes()
    ready = json.loads((root / 'ready.json').read_text())
    assert ready['manifest']['sha256'] == hashlib.sha256(raw).hexdigest()
    assert ready['model_generations'] is False
    assert json.loads((root / 'stopped.json').read_text()) == dict(stopped=True, readiness_published=True)
    backend.ray.remote.assert_called_once_with(num_cpus=0, max_restarts=0, max_task_retries=0)
    assert factory.options.call_args.kwargs['namespace'] == 'taskpilot-solvers'
    assert state['actual'].status() == dict(state='draining', client=None)
    assert [call.args[0] for call in backend.ray.kill.call_args_list] == [
        state['handle'], backend.router, *backend.engines]
    backend.worker_type.remote.assert_not_called()
    backend.runtime.close()
    backend.ray.shutdown.assert_called_once()


def test_owner_probe_failure_never_publishes_readiness_and_cleans_owned_engines(backend, tmp_path, monkeypatch):
    from taskpilot import solver_service
    monkeypatch.setattr('taskpilot.generation.round.make_runtime', lambda *args: backend.runtime)
    monkeypatch.setattr(solver_service, 'probe_models', Mock(side_effect=RuntimeError('bad models')))
    root = tmp_path / 'failed-owner'
    with pytest.raises(RuntimeError, match='bad models'):
        solver_service.serve(owner_config(), root, Event())
    assert not (root / 'manifest.json').exists() and not (root / 'ready.json').exists()
    assert json.loads((root / 'stopped.json').read_text())['readiness_published'] is False
    assert [call.args[0] for call in backend.ray.kill.call_args_list] == [backend.router, *backend.engines]


def test_ambiguous_acquire_response_is_released_by_same_client_without_retry(resident):
    original = resident.handle.acquire.remote
    def lose_response(*args):
        original(*args)
        raise TimeoutError('acquire response lost')
    resident.handle.acquire.remote = Mock(side_effect=lose_response)
    client = resident.client()
    with pytest.raises(TimeoutError):
        client.start()
    assert resident.coordinator.client == client.lease_id
    client.close()
    assert resident.coordinator.client is None
    resident.handle.acquire.remote.assert_called_once()
    resident.backend.ray.kill.assert_not_called()


def test_owned_cleanup_continues_after_one_actor_kill_fails_and_is_not_repeated(backend):
    backend.runtime.start()
    def kill(actor, **kwargs):
        if actor is backend.worker:
            raise RuntimeError('first kill failed')
    backend.ray.kill.side_effect = kill
    with pytest.raises(RuntimeError, match='first kill failed'):
        backend.runtime.close()
    assert backend.ray.kill.call_count == 26
    backend.runtime.close()
    assert backend.ray.kill.call_count == 26
    backend.ray.shutdown.assert_called_once()


@pytest.mark.parametrize('resident', [4], indirect=True)
def test_external_eight_tp4_engines_attach_while_gpu_resources_are_already_busy(resident):
    resident.backend.ray.available_resources = Mock(side_effect=AssertionError('must not require idle GPUs'))
    client = resident.client()
    assert len(client.start()) == 8
    assert client.metadata['total_gpus'] == 32
    assert client.metadata['backend'] == 'mp'
    assert client.metadata['tensor_parallel_size'] == 4
    assert resident.backend.create_engines.call_count == 1
    client.close()
    assert [call.args[0] for call in resident.backend.ray.kill.call_args_list] == [resident.backend.worker]


def test_owner_module_cli_dry_run_validates_without_connecting(example, tmp_path, monkeypatch, capsys):
    from taskpilot import runner, solver_service
    from test_external_solver_config import cli_args
    config = runner.build_config(runner.parser().parse_args(cli_args(example, tmp_path / 'unused-run')))[1]
    path = tmp_path / 'config.json'
    path.write_bytes(encode(config))
    output = tmp_path / 'dry-owner'
    monkeypatch.setattr(solver_service, 'serve', Mock(side_effect=AssertionError('must not start')))
    assert solver_service.main(['--config', str(path), '--output', str(output), '--dry-run']) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan['creates_task_sessions'] is False and plan['automatic_restart'] is False
    assert not output.exists()
