"""Exercise routing, concurrent dispatch and cleanup without Ray or GPUs."""

import asyncio
import base64
import hashlib
import json
import subprocess
import sys
from types import ModuleType, SimpleNamespace as NS
from unittest.mock import Mock

import pytest

from taskpilot.adapters.molt_runtime import MoltRuntime, _stop_router_process


@pytest.fixture
def backend(monkeypatch, tmp_path):
    ray = ModuleType("ray")
    util = ModuleType("ray.util")
    scheduling = ModuleType("ray.util.scheduling_strategies")
    scheduling.NodeAffinitySchedulingStrategy = lambda node_id, soft: NS(node_id=node_id, soft=soft)
    util.state = NS(get_actor=lambda actor_id: None)
    util.remove_placement_group = Mock()
    ray.util = util
    ray.init = Mock()
    nodes = [("10.0.0.5", "node2"), ("10.0.0.3", "node4"), ("10.0.0.2", "node5")]
    ray.nodes = lambda: [dict(NodeManagerAddress=ip, NodeID=node, Alive=True,
                             Resources=dict(GPU=8, **({'molt_fsdp': 8} if node=='node2' else {'molt_vllm': 8})))
                        for ip, node in nodes]
    ray.available_resources = lambda: dict(GPU=24, molt_vllm=16, molt_fsdp=8)
    ray.get = lambda value, **kwargs: value
    ray.kill = Mock()
    ray.shutdown = Mock()

    urls = [f"http://{ip}:{31000+i}" for ip, _ in nodes for i in range(8)]
    engines = [Mock() for _ in urls]
    for engine, url in zip(engines, urls):
        engine.serve_openai.remote.return_value = url
    create_engines = Mock(return_value=engines)
    router = Mock()
    router.ready.remote.return_value = "http://10.0.0.3:18800"
    router.__ray_call__ = NS(remote=Mock(side_effect=lambda function: function(router)))
    router._proc.poll.return_value = None
    router_type = Mock()
    router_type.options.return_value = router_type
    router_type.remote.return_value = router
    worker = Mock()
    worker_type = Mock()
    worker_type.options.return_value = worker_type
    worker_type.remote.return_value = worker
    ray.remote = lambda **kwargs: lambda cls: worker_type

    for name in ("molt", "molt.trainer", "molt.trainer.rollout", "molt.trainer.vllm"):
        module = ModuleType(name)
        module.__path__ = []
        monkeypatch.setitem(sys.modules, name, module)
    router_module = ModuleType("molt.trainer.rollout.router")
    router_module.VllmRouterActor = router_type
    engine_module = ModuleType("molt.trainer.vllm.vllm_engine")
    engine_module.create_vllm_engines = create_engines
    for name, module in [("ray", ray), ("ray.util", util),
                         ("ray.util.scheduling_strategies", scheduling),
                         (router_module.__name__, router_module), (engine_module.__name__, engine_module)]:
        monkeypatch.setitem(sys.modules, name, module)
    runtime = MoltRuntime("/fixed/model", "http://hermes:8765", tmp_path,
                          runtime_env={}, ray_address="10.0.0.3:6379", control_node="10.0.0.3",
                          solver_nodes=["10.0.0.5", "10.0.0.3", "10.0.0.2"], solver_endpoint="http://10.0.0.3:18800/v1")
    return NS(runtime=runtime, ray=ray, engines=engines, create_engines=create_engines,
              router=router, router_type=router_type, worker=worker, worker_type=worker_type, urls=urls)


def test_shared_router_fronts_24_tp1_engines_without_new_resource_labels(backend):
    runtime = backend.runtime
    runtime.output_root = runtime.output_root / 'new-round' / 'rollouts'
    assert not runtime.output_root.exists()
    assert runtime.start() == backend.urls
    assert backend.create_engines.call_args.args[:2] == (24, 1)
    assert backend.create_engines.call_args.args[2] == '/fixed/model'
    assert backend.create_engines.call_args.kwargs['distributed_executor_backend'] == 'uni'
    assert backend.create_engines.call_args.kwargs['role_resource_name'] is None
    for engine in backend.engines:
        engine.serve_openai.remote.assert_called_once_with(port=0)
    backend.router_type.remote.assert_called_once_with(backend.urls, policy="consistent_hash", port=18800)
    assert backend.router_type.options.call_args.kwargs["scheduling_strategy"].node_id == "node4"
    backend.worker_type.remote.assert_called_once_with(
        "http://10.0.0.3:18800", "/fixed/model", "http://hermes:8765", str(runtime.output_root), 2, 4096)
    metadata = json.loads((runtime.output_root / "engines.json").read_text())
    assert metadata["router_url"] == "http://10.0.0.3:18800"
    assert metadata["router_policy"] == "consistent_hash"
    assert metadata["engine_urls"] == backend.urls
    assert metadata["tensor_parallel_size"] == 1 and metadata["total_gpus"] == 24
    assert metadata["engines_per_node"] == {'10.0.0.5': 8, '10.0.0.3': 8, '10.0.0.2': 8}


def test_actor_concurrency_is_independent_of_cpu_reservation(backend):
    backend.ray.remote = Mock(wraps=backend.ray.remote)
    backend.runtime.max_concurrency = 2400
    backend.runtime.actor_cpus = 2
    backend.runtime.start()
    backend.ray.remote.assert_called_once_with(num_cpus=2, max_concurrency=2400)


def test_configured_topology_controls_ray_and_router_placement(backend):
    runtime = backend.runtime
    runtime.ray_address = '192.0.2.100:6380'
    runtime.control_node = '192.0.2.100'
    runtime.solver_nodes = ('192.0.2.101',)
    runtime.solver_endpoint = 'http://192.0.2.100:18800/v1'
    runtime.rollout_resource_name = 'custom_rollout'
    backend.ray.nodes = lambda: [dict(NodeManagerAddress=ip, NodeID=node, Alive=True, Resources=resources)
        for ip, node, resources in [('192.0.2.100', 'control', dict(GPU=0)),
                                   ('192.0.2.101', 'solver', dict(GPU=8, custom_rollout=8))]]
    backend.ray.available_resources = lambda: dict(GPU=8, custom_rollout=8)
    engines = [Mock() for _ in range(8)]
    for i, engine in enumerate(engines):
        engine.serve_openai.remote.return_value = f'http://192.0.2.101:{31000+i}'
    backend.create_engines.return_value = engines
    backend.router.ready.remote.return_value = 'http://192.0.2.100:18800'
    runtime.start()
    assert backend.ray.init.call_args.kwargs['address'] == runtime.ray_address
    assert backend.router_type.options.call_args.kwargs['scheduling_strategy'].node_id == 'control'
    assert backend.worker_type.options.call_args.kwargs['scheduling_strategy'].node_id == 'control'
    assert backend.create_engines.call_args.args[:2] == (8, 1)
    assert backend.create_engines.call_args.kwargs['role_resource_name'] == 'custom_rollout'


@pytest.mark.parametrize('tp', [1, 4])
@pytest.mark.parametrize('failure', [None, 'missing_label', 'busy_role', 'wrong_distribution', 'missing_control', 'small_node'])
def test_taskpilot_resource_selects_four_nodes_and_32_gpus(backend, failure, tp):
    solver_ips = ['10.0.0.8', '10.0.0.9', '10.0.0.10', '10.0.0.7']
    nodes = [dict(NodeManagerAddress=ip, NodeID='solver' + str(i), Alive=True,
                  Resources=dict(GPU=8, taskpilot_rollout=8)) for i, ip in enumerate(solver_ips)]
    # The router remains on node 4, whose GPUs are owned by GLM outside Ray.
    nodes += [dict(NodeManagerAddress=ip, NodeID='node4' if ip.endswith('.3') else ip,
                   Alive=True, Resources=dict(GPU=0))
              for ip in ('10.0.0.3', '10.0.0.2', '10.0.0.5', '10.0.0.6')]
    backend.ray.nodes = lambda: nodes
    backend.ray.available_resources = lambda: dict(GPU=32, taskpilot_rollout=32)
    backend.runtime.rollout_resource_name = 'taskpilot_rollout'
    backend.runtime.solver_nodes = tuple(solver_ips)
    backend.runtime.tensor_parallel_size = tp
    backend.runtime.engines_per_node = per_node = 8 // tp
    urls = [f'http://{ip}:{32000+i}' for ip in solver_ips for i in range(per_node)]
    engines = [Mock() for _ in urls]
    for engine, url in zip(engines, urls):
        engine.serve_openai.remote.return_value = url
    backend.create_engines.return_value = engines
    if failure == 'missing_label':
        nodes[3]['Resources'].pop('taskpilot_rollout')
    elif failure == 'busy_role':
        backend.ray.available_resources = lambda: dict(GPU=32, taskpilot_rollout=31)
    elif failure == 'wrong_distribution':
        engines[-1].serve_openai.remote.return_value = 'http://10.0.0.3:32008'
    elif failure == 'missing_control':
        nodes[:] = [node for node in nodes if node['NodeManagerAddress'] != '10.0.0.3']
    elif failure == 'small_node':
        nodes[0]['Resources']['GPU'] = 4
    if failure:
        with pytest.raises(RuntimeError):
            backend.runtime.start()
        backend.router_type.remote.assert_not_called()
        if failure != 'wrong_distribution':
            backend.create_engines.assert_not_called()
        return
    assert backend.runtime.start() == urls
    assert backend.create_engines.call_args.args[:2] == (32 // tp, tp)
    assert backend.create_engines.call_args.kwargs['distributed_executor_backend'] == ('uni' if tp == 1 else 'mp')
    assert backend.create_engines.call_args.kwargs['role_resource_name'] == 'taskpilot_rollout'
    metadata = json.loads((backend.runtime.output_root / 'engines.json').read_text())
    assert metadata['total_gpus'] == 32
    assert metadata['resource_name'] == 'taskpilot_rollout'
    assert metadata['engines_per_node'] == {ip: per_node for ip in solver_ips}
    assert metadata['tensor_parallel_size'] == tp
    assert backend.router_type.options.call_args.kwargs['scheduling_strategy'].node_id == 'node4'
    assert backend.worker_type.options.call_args.kwargs['scheduling_strategy'].node_id == 'node4'


@pytest.mark.parametrize('tp', [0, -1, True, 1.5])
def test_invalid_tp_rejected_without_ray_allocation(tmp_path, tp):
    with pytest.raises(ValueError, match='positive integers'):
        MoltRuntime('/fixed/model', 'http://hermes', tmp_path, runtime_env={},
                    ray_address='unused', control_node='unused', solver_nodes=['unused'], tensor_parallel_size=tp)


@pytest.mark.parametrize('case', ['extra_gpu_node', 'missing_node', 'wrong_gpu_count', 'busy_gpu', 'old_resource'])
def test_invalid_topology_fails_before_allocating_engines(backend, case):
    nodes = backend.ray.nodes()
    if case == 'extra_gpu_node':
        nodes.append(dict(NodeManagerAddress='10.0.0.6', NodeID='node3', Alive=True, Resources=dict(GPU=8)))
    elif case == 'missing_node':
        nodes.pop(0)
    elif case == 'wrong_gpu_count':
        nodes[0]['Resources']['GPU'] = 4
    elif case == 'busy_gpu':
        backend.ray.available_resources = lambda: dict(GPU=16, molt_vllm=16)
    else:
        backend.runtime.rollout_resource_name = 'molt_vllm'
    backend.ray.nodes = lambda: nodes
    with pytest.raises(RuntimeError):
        backend.runtime.start()
    backend.create_engines.assert_not_called()


def test_actual_engine_distribution_is_checked_before_router_start(backend):
    backend.engines[0].serve_openai.remote.return_value = 'http://10.0.0.3:32000'
    with pytest.raises(RuntimeError, match='Engine placement differs'):
        backend.runtime.start()
    backend.router_type.remote.assert_not_called()
    backend.runtime.close()
    assert backend.ray.kill.call_count == 24


def test_invalid_router_endpoint_does_not_reserve_gpus(backend):
    backend.runtime.solver_endpoint = "http://10.0.0.3"
    with pytest.raises(RuntimeError, match="explicit router port"):
        backend.runtime.start()
    backend.create_engines.assert_not_called()


def test_close_stops_router_child_and_only_owned_actors(backend):
    backend.runtime.start()
    backend.runtime.close()
    backend.router._proc.terminate.assert_called_once()
    backend.router._proc.wait.assert_called_once_with(timeout=10)
    assert [call.args[0] for call in backend.ray.kill.call_args_list] == [
        backend.worker, backend.router, *backend.engines]
    backend.ray.shutdown.assert_called_once()


def test_close_still_releases_engines_if_router_cleanup_fails(backend):
    backend.runtime.start()
    backend.router.__ray_call__.remote.side_effect = RuntimeError("router actor lost")
    with pytest.raises(RuntimeError, match="router actor lost"):
        backend.runtime.close()
    assert backend.ray.kill.call_count == 26
    backend.ray.shutdown.assert_called_once()


def test_router_cleanup_kills_unresponsive_child():
    process = Mock()
    process.poll.return_value = None
    process.wait.side_effect = [subprocess.TimeoutExpired("router", 10), 0]
    _stop_router_process(NS(_proc=process))
    process.terminate.assert_called_once()
    process.kill.assert_called_once()


def test_eight_rollouts_reach_shared_worker_concurrently(tmp_path):
    async def exercise():
        runtime = MoltRuntime({}, "http://hermes", tmp_path / "rollouts", runtime_env={}, ray_address="10.0.0.3:6379", control_node="10.0.0.3", solver_nodes=["10.0.0.5"])
        all_started, release = asyncio.Event(), asyncio.Event()
        calls = []

        async def rollout(request):
            calls.append(request.attempt_id)
            if len(calls) == 8:
                all_started.set()
            await release.wait()
            directory = runtime.output_root / request.attempt_id
            directory.mkdir(parents=True)
            patch = request.attempt_id.encode()
            export = dict(patch_b64=base64.b64encode(patch).decode(), sha256=hashlib.sha256(patch).hexdigest())
            result = dict(task_id=request.attempt_id, end_reason="final",
                          conversations=[{"from": "system", "value": "fixed system"}],
                          metadata=dict(tools=[], patch_export=dict(passed=True, output=json.dumps(export))))
            trace = directory / "trace.json"
            trace.write_text(json.dumps(dict(results=[result])))
            return str(trace)

        runtime.worker = NS(rollout=NS(remote=rollout))
        tasks = [asyncio.create_task(runtime.rollout(NS(attempt_id=f"a{i}", request_id=f"r{i}",
                                                        budget=dict(max_context_tokens=8192))))
                 for i in range(8)]
        try:
            await asyncio.wait_for(all_started.wait(), timeout=1)
        finally:
            release.set()
            results = await asyncio.gather(*tasks)
        assert len(set(calls)) == 8
        assert [result.patch_path.read_text() for result in results] == [f"a{i}" for i in range(8)]
        assert all(result.end_reason == "final" for result in results)

    asyncio.run(exercise())


@pytest.fixture
def episode(tmp_path):
    runtime = MoltRuntime({}, "http://hermes", tmp_path / "rollouts", runtime_env={}, ray_address="10.0.0.3:6379", control_node="10.0.0.3", solver_nodes=["10.0.0.5"])
    request = NS(attempt_id="attempt", request_id="request", budget=dict(max_context_tokens=1024))
    patch = b"implementation patch\n"
    result = dict(task_id=request.attempt_id, end_reason="final",
                  conversations=[{"from": "system", "value": "fixed system"}],
                  metadata=dict(tools=[], patch_export=dict(passed=True, output=json.dumps(dict(
                      patch_b64=base64.b64encode(patch).decode(), sha256=hashlib.sha256(patch).hexdigest())))))
    async def rollout(_):
        directory = runtime.output_root / request.attempt_id
        directory.mkdir(parents=True, exist_ok=True)
        trace = directory / "trace.json"
        trace.write_text(json.dumps(dict(results=[result])))
        return str(trace)
    runtime.worker = NS(rollout=NS(remote=rollout))
    return runtime, request, result


@pytest.mark.parametrize("reason", ["protocol_failure", "infra_error", "final", "max_time",
                                    "max_context", "max_tokens", "max_turns"])
def test_export_failure_preserves_known_episode_failure(episode, reason):
    from taskpilot.lifecycle import attempt_outcome
    runtime, request, result = episode
    result.update(end_reason=reason, error="original episode failure")
    result["metadata"]["patch_export"] = dict(passed=False, error="export failed")
    outcome = asyncio.run(runtime.rollout(request))
    known_error = reason in {"protocol_failure", "infra_error"}
    assert outcome.end_reason == reason and outcome.patch_path is None
    assert outcome.error.kind.value == (reason if known_error else "task_failure")
    assert outcome.error.code == ("hermes_episode" if known_error else "patch_export")
    assert outcome.trace_path.is_file()
    record = dict(end_reason=outcome.end_reason, error=dict(kind=outcome.error.kind.value))
    assert attempt_outcome(record, None) == (reason != "infra_error", False)


@pytest.mark.parametrize("format", ["json", "jsonl"])
def test_normalization_reads_old_and_new_inference_logs(episode, format):
    runtime, request, result = episode
    result.update(end_reason="max_tokens", api_calls=2)
    directory = runtime.output_root / request.attempt_id
    directory.mkdir(parents=True)
    row = dict(prompt_tokens=10, sampling=dict(max_tokens=128))
    raw = json.dumps([row]) if format == "json" else json.dumps(row) + "\n"
    (directory / ("inference." + format)).write_text(raw)
    assert asyncio.run(runtime.rollout(request)).end_reason == "max_context"


@pytest.mark.parametrize('failure', [None, 'error', 'cancelled'])
def test_worker_appends_complete_inference_records(backend, monkeypatch, tmp_path, failure):
    from taskpilot.adapters.molt_runtime import _Worker
    closed = []
    class Transport:
        def __init__(self, http):
            pass
        async def generate(self, *args):
            return []
    class Runner:
        def __init__(self, agent):
            pass
        async def execute(self, prompt, unused, sampling, budget, tokenizer, transport):
            for i in range(3):
                await transport.generate([i] * (i + 1), sampling, session_id="session")
            if failure == 'error':
                raise RuntimeError('episode failed')
            if failure == 'cancelled':
                raise asyncio.CancelledError
        async def aclose(self):
            await asyncio.sleep(0)
            closed.append('runner')
    class Session:
        def __init__(self, **kwargs):
            pass
        async def __aenter__(self):
            return self
        async def __aexit__(self, *args):
            assert closed == ['runner']
            closed.append('transport')
    router = sys.modules["molt.trainer.rollout.router"]
    monkeypatch.setattr(router, "RouterGenerateClient", Transport, raising=False)
    monkeypatch.setattr(router, "_inference_sampling_params", lambda sp: dict(seed=sp.seed, max_tokens=sp.max_tokens), raising=False)
    monkeypatch.setitem(sys.modules, "molt.agents", NS(ChatAgent=object, ChatAgentRunner=Runner, Result=NS))
    monkeypatch.setitem(sys.modules, "vllm", NS(SamplingParams=lambda **kwargs: NS(**kwargs)))
    monkeypatch.setitem(sys.modules, "aiohttp", NS(ClientSession=Session, ClientTimeout=lambda **kwargs: None))
    worker = _Worker.__new__(_Worker)
    worker.url, worker.hermes_endpoint, worker.output, worker.tokenizer = "http://router", "http://hermes", tmp_path, object()
    request = NS(attempt_id="append", seed=42, solver_input=dict(prompt="task"),
                 budget=dict(max_tokens_per_turn=128, max_context_tokens=1024),
                 sampling=dict(temperature=.7, top_p=.95, top_k=0))
    if failure:
        with pytest.raises(asyncio.CancelledError if failure == 'cancelled' else RuntimeError):
            asyncio.run(worker.rollout(request))
    else:
        asyncio.run(worker.rollout(request))
    assert closed == ['runner', 'transport']
    rows = [json.loads(line) for line in (tmp_path / "append/inference.jsonl").read_text().splitlines()]
    assert [row["prompt_tokens"] for row in rows] == [1, 2, 3]
    assert all(row["seed"] == 42 and row["session_id"] == "session" and row["sampling"]["max_tokens"] == 128 for row in rows)
    assert not (tmp_path / "append/inference.json").exists()
