"""Optional fixed-checkpoint runtime. No trainer or weight-update process exists.

Heavy imports occur only in start() or the remote worker. The taskpilot_rollout
resource selects the configured engines and TP size on each solver node. The router
and CPU runner use the configured control node; topology comes from the run.
"""

import base64
import hashlib
import json
import os
import sys
from pathlib import Path
import shlex
from collections import Counter

from taskpilot.adapters.interfaces import AdapterError, RolloutResult
from taskpilot.lifecycle import ErrorKind
from urllib.parse import urlsplit

ENGINES_PER_NODE = 8


def encode(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode()


def normalized_end_reason(reason, api_calls, inference, budget):
    """Normalize Hermes aliases and distinguish per-turn/context length limits.

    The chat facade has no usage object. Use the actual clamped token request,
    or an empty context-full turn with no inference call, to distinguish them.
    """
    reason = {"natural_finish": "final", "turn_length_truncation": "max_tokens",
              "turn_limit": "max_turns", "time_limit": "max_time",
              "generation_budget": "max_tokens"}.get(reason, reason)
    if reason == "max_tokens":
        if api_calls > len(inference):
            return "max_context"
        if inference:
            last = inference[-1]
            if last["prompt_tokens"] + last["sampling"]["max_tokens"] >= budget["max_context_tokens"]:
                return "max_context"
    return reason


def export_command(base_commit):
    # Intent-to-add includes newly created source files; the grader independently
    # restores protected tests. The solver container has no resource mounts.
    args = ["git", "diff", base_commit, "--binary"]
    program = """import subprocess,base64,hashlib,json,os
from pathlib import Path
journal=Path('/tmp/taskpilot-environment-preparation.json')
excluded=[]
if journal.exists():
    preparation=json.loads(journal.read_text())
    if preparation.get('status')!='complete' or preparation['after']['head']!=BASE:
        raise RuntimeError('Incomplete or mismatched environment preparation')
    for name,expected in preparation.get('generated_untracked',{}).items():
        path=Path(name)
        if path.is_absolute() or '..' in path.parts or path.is_symlink() or not path.is_file():
            raise RuntimeError('Invalid preparation artifact')
        if hashlib.sha256(path.read_bytes()).hexdigest()!=expected['sha256'] or path.stat().st_mode & 0o7777 != expected['mode']:
            raise RuntimeError('Preparation artifact changed: '+name)
        excluded.append(':(exclude,literal)'+name)
subprocess.run(['git','add','-N','--','.']+excluded,check=True)
p=subprocess.check_output(ARGS+['--','.']+excluded)
print(json.dumps({'patch_b64':base64.b64encode(p).decode(),'sha256':hashlib.sha256(p).hexdigest()}))
""".replace('BASE', repr(base_commit)).replace('ARGS', repr(args))
    return "python -c " + shlex.quote(program)


def hermes_payload(request, base_url, model, api_key, *, cpus=2, memory_mib=4096):
    task = dict(request.solver_input["task"], prompt=request.solver_input["prompt"])
    task.pop("revision")
    task.pop("environment_revision")
    task["task_id"] = task["rollout_id"] = request.attempt_id
    # Remove untracked benchmark issue files BEFORE the first model tool call.
    init = task["docker_init_command"]
    command = shlex.split(init)
    if len(command) == 3 and command[:2] == ["bash", "-lc"]:
        # solver_row is a standalone shell command. Hermes init_session evals
        # init in the shell whose environment it captures; a nested bash would
        # discard Conda activation/exports before the capture.
        init = command[2]
    task["docker_init_command"] = "set -e\ncd -- " + shlex.quote(task["cwd"]) + "\ngit reset --hard " + shlex.quote(task["base_commit"]) + "\ngit clean -fd\n" + init
    task.update(patch_export={"command": export_command(task["base_commit"])}, preserve_image_home=True,
                container_cpu=cpus, container_memory=memory_mib)
    return dict(runner="xml_tool_call", task_contract="on_policy", reward_mode="none",
                distribution="terminal_only", terminal_env="docker", tool_call_repair_attempts=0,
                model=model, model_base_url=base_url, model_api_key=api_key, tasks=[task],
                max_turns=request.budget["max_turns"], max_tokens=request.budget["max_tokens_per_turn"],
                max_context_tokens=request.budget["max_context_tokens"], max_time_seconds=request.budget["max_time_seconds"],
                temperature=request.sampling["temperature"], top_p=request.sampling["top_p"],
                top_k=-1 if request.sampling["top_k"] == 0 else request.sampling["top_k"],
                command_timeout=60, tool_call_timeout=60, request_timeout=600,
                visible_reasoning=False, model_trust_env=False)


class _Worker:
    """Concurrent CPU runner; all sessions use the shared molt router."""

    def __init__(self, url, model_dir, hermes_endpoint, output_root, cpus=2, memory_mib=4096):
        from transformers import AutoTokenizer

        self.url, self.hermes_endpoint = url, hermes_endpoint
        self.output = Path(output_root)
        self.cpus = cpus
        self.memory_mib = memory_mib
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)

    def ready(self):
        return True

    async def rollout(self, request):
        import aiohttp
        import httpx
        from molt.agents import ChatAgent, ChatAgentRunner, Result
        from molt.trainer.rollout.router import RouterGenerateClient, _inference_sampling_params
        from vllm import SamplingParams

        attempt = self.output / request.attempt_id
        attempt.mkdir(parents=True, exist_ok=True)

        class Transport(RouterGenerateClient):
            async def _post(inner, path, payload, session_id, *, retries=1):
                # Ambiguous generation failures are never blindly resampled.
                return await super()._post(path, payload, session_id, retries=1)

            async def generate(inner, token_ids, sp, multi_modal_data=None, session_id=None):
                row = dict(seed=sp.seed, sampling=_inference_sampling_params(sp), prompt_tokens=len(token_ids),
                           router_url=self.url, session_id=session_id)
                with (attempt / "inference.jsonl").open("ab") as stream:
                    stream.write((json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n").encode())
                return await super().generate(token_ids, sp, multi_modal_data, session_id)

        class Agent(ChatAgent):
            async def run(inner, ctx):
                payload = hermes_payload(request, ctx.base_url, ctx.model_name, ctx.api_key, cpus=self.cpus,
                                         memory_mib=self.memory_mib)
                (attempt / "request.json").write_bytes(encode(dict(request_id=request.request_id, seed=request.seed,
                                                                  payload=payload)))
                timeout = request.budget["max_time_seconds"] + 300
                async with httpx.AsyncClient(timeout=timeout, trust_env=False) as client:
                    response = await client.post(self.hermes_endpoint + "/v1/trajectory_rollouts", json=payload,
                                                 headers={"X-Request-ID": request.request_id})
                    response.raise_for_status()
                    body = response.json()
                (attempt / "trace.json").write_bytes(encode(body))
                return Result(reward=0.0, score=0.0)

        sp = SamplingParams(max_tokens=request.budget["max_tokens_per_turn"], temperature=request.sampling["temperature"],
                            top_p=request.sampling["top_p"], top_k=request.sampling["top_k"] or -1,
                            seed=request.seed, skip_special_tokens=False)
        async with aiohttp.ClientSession(base_url=self.url, timeout=aiohttp.ClientTimeout(total=None), trust_env=False) as http:
            runner = ChatAgentRunner(Agent)
            try:
                await runner.execute(request.solver_input["prompt"], None, sp, request.budget["max_context_tokens"],
                                     self.tokenizer, Transport(http))
            finally:
                await runner.aclose()
        return str(attempt / "trace.json")


def _stop_router_process(actor):
    """Run inside molt's router actor before killing it, so its child cannot leak.

    The installed molt actor has no stop method; Ray's __ray_call__ executes this
    small cleanup hook in that actor without changing shared molt source.
    """
    import subprocess
    process = actor._proc
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=10)


def runtime_from_config(config, checkpoint, output_root, *, default_max_concurrency=None, inherit_cache_dirs=False):
    """Construct the solver runtime from a validated TaskPilot configuration."""
    execution = config["execution"]
    resources = execution["resources"]
    forward = ("PATH", "PYTHONPATH", "LD_LIBRARY_PATH", "CUDA_HOME", "CUDNN_HOME", "CUDNN_PATH", "MOLT_REPO")
    env = {key: os.environ[key] for key in forward if key in os.environ}
    env.update(MOLT_CHAT_SERVER_EXTERNAL="1", VLLM_WORKER_MULTIPROC_METHOD="spawn", TOKENIZERS_PARALLELISM="false")
    for key, default in (("TORCHINDUCTOR_CACHE_DIR", "/tmp/taskpilot/inductor"),
                         ("TRITON_CACHE_DIR", "/tmp/taskpilot/triton"),
                         ("FLASHINFER_WORKSPACE_BASE", "/tmp/taskpilot/flashinfer")):
        env[key] = os.environ.get(key, default) if inherit_cache_dirs else default

    grading_options = {"grading_cpus", "grading_memory_mib", "grading_wait_seconds"}
    options = {k: v for k, v in config.get("runtime", {}).items() if k not in grading_options}
    if default_max_concurrency is not None:
        options.setdefault("max_concurrency", default_max_concurrency)
    return MoltRuntime(
        checkpoint, execution["hermes_endpoint"], output_root,
        runtime_env={"py_executable": sys.executable, "env_vars": env},
        solver_endpoint=execution["solver_endpoint"], ray_address=execution["ray_address"],
        control_node=execution["control_node"], solver_nodes=execution["solver_nodes"],
        rollout_resource_name=resources["rollout_resource_name"],
        max_context_tokens=config["calibration"]["budget"]["max_context_tokens"],
        cpus_per_environment=resources["cpus_per_environment"], **options,
    )


class MoltRuntime:
    def __init__(self, checkpoint, hermes_endpoint, output_root, *, runtime_env, solver_endpoint=None,
                 ray_address, control_node, solver_nodes,
                 max_context_tokens=131072, cpus_per_environment=2,
                 rollout_resource_name="GPU", actor_cpus=1, max_concurrency=1000,
                 engines_per_node=8, tensor_parallel_size=1, gpu_memory_utilization=.9, max_num_batched_tokens=32768,
                 engine_seed=42, solver_memory_mib=4096, external_solver=None):
        self.checkpoint, self.hermes_endpoint = checkpoint, hermes_endpoint
        self.output_root, self.runtime_env = Path(output_root).resolve(), runtime_env
        from taskpilot.sandbox import clear_rl_sandbox_environment
        self.runtime_env = dict(runtime_env, env_vars=dict(runtime_env.get('env_vars', {})))
        clear_rl_sandbox_environment(self.runtime_env['env_vars'])
        self.solver_endpoint = solver_endpoint
        self.ray_address, self.control_node = ray_address, control_node
        self.solver_nodes = tuple(solver_nodes)
        if not self.solver_nodes or len(set(self.solver_nodes)) != len(self.solver_nodes):
            raise ValueError("solver_nodes must be a nonempty list of distinct nodes")
        self.max_context_tokens, self.cpus_per_environment = max_context_tokens, cpus_per_environment
        self.rollout_resource_name = rollout_resource_name
        self.actor_cpus, self.max_concurrency = actor_cpus, max_concurrency
        self.engines_per_node = engines_per_node
        if any(type(value) is not int or value < 1 for value in (engines_per_node, tensor_parallel_size)):
            raise ValueError('engines_per_node and tensor_parallel_size must be positive integers')
        self.tensor_parallel_size = tensor_parallel_size
        self.engine_options = dict(gpu_memory_utilization=gpu_memory_utilization,
                                  max_num_batched_tokens=max_num_batched_tokens)
        self.engine_seed, self.solver_memory_mib = engine_seed, solver_memory_mib
        self.engines = []
        self.worker = self.router = None
        self.external_solver = external_solver
        self.solver_service = self.lease_id = None
        self.metadata = None
        self._connected = False
        self._started = False

    def _connect(self):
        import ray
        ray.init(address=self.ray_address, runtime_env=self.runtime_env, logging_level="ERROR")
        self._connected = True
        return {n["NodeManagerAddress"]: n for n in ray.nodes() if n["Alive"]}

    def start_solver(self):
        """Create only engines/router; used by the independent resident owner."""
        if self.external_solver is not None:
            raise RuntimeError('An attached runtime cannot own solver engines')
        if self._started:
            raise RuntimeError('MoltRuntime startup is single-use')
        self._started = True
        # Validate/create the run-local sink before reserving any GPUs.
        self.output_root.mkdir(parents=True, exist_ok=True)
        import ray
        from molt.trainer.rollout.router import VllmRouterActor
        from molt.trainer.vllm.vllm_engine import create_vllm_engines
        from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy
        nodes = self._connect()
        solver_nodes = self.solver_nodes
        role_resource = None if self.rollout_resource_name == "GPU" else self.rollout_resource_name
        per_node = self.engines_per_node
        total_engines = per_node * len(solver_nodes)
        tp = self.tensor_parallel_size
        gpus_per_node = per_node * tp
        total_gpus = total_engines * tp
        backend = 'uni' if tp == 1 else 'mp'
        selected_nodes = {ip for ip, node in nodes.items()
                          if node.get("Resources", {}).get(self.rollout_resource_name, 0) > 0}
        if selected_nodes != set(solver_nodes):
            raise RuntimeError("Rollout nodes differ from the approved topology")
        for ip in solver_nodes:
            if nodes[ip]["Resources"].get("GPU", 0) < gpus_per_node:
                raise RuntimeError(f"Expected at least {gpus_per_node} GPUs on {ip}")
            if nodes[ip]["Resources"].get(self.rollout_resource_name, 0) < gpus_per_node:
                raise RuntimeError(f"Expected at least {gpus_per_node} {self.rollout_resource_name} resources on {ip}")
        available = ray.available_resources()
        if any(available.get(resource, 0) < total_gpus for resource in {"GPU", self.rollout_resource_name}):
            raise RuntimeError(f"The {total_engines} TP{tp} engines need {total_gpus} idle GPUs and rollout resources")
        endpoint = urlsplit(self.solver_endpoint) if self.solver_endpoint else None
        port = endpoint.port if endpoint else None
        # The CPU router stays on node 4 even when all solver GPUs are on 96G nodes.
        if endpoint and (port is None or endpoint.hostname != self.control_node):
            raise RuntimeError("solver_endpoint must specify the control node and an explicit router port")
        if self.control_node not in nodes:
            raise RuntimeError("The configured control plane is missing from Ray")
        router_host = endpoint.hostname if endpoint else self.control_node
        placement = NodeAffinitySchedulingStrategy(nodes[router_host]["NodeID"], soft=False)
        self.engines = create_vllm_engines(
            total_engines, tp, self.checkpoint, self.engine_seed, False, True, self.max_context_tokens,
            distributed_executor_backend=backend, role_resource_name=role_resource,
            **self.engine_options, enable_prefix_caching=True, enable_chunked_prefill=True, logprobs_mode=None)
        urls = ray.get([e.serve_openai.remote(port=0) for e in self.engines])
        distribution = Counter(urlsplit(u).hostname for u in urls)
        if len(set(urls)) != total_engines or distribution != {ip: per_node for ip in solver_nodes}:
            raise RuntimeError(f"Engine placement differs from the approved nodes: {urls}")
        self.router = VllmRouterActor.options(scheduling_strategy=placement).remote(urls, policy="consistent_hash", port=port)
        router_url = ray.get(self.router.ready.remote())
        if self.solver_endpoint and self.solver_endpoint.rstrip("/").removesuffix("/v1") != router_url:
            raise RuntimeError("The configured solver endpoint differs from the actual router")
        self.metadata = dict(tensor_parallel_size=tp, engine_urls=urls,
                             engines_per_node=dict(distribution), resource_name=self.rollout_resource_name,
                             total_gpus=total_gpus, backend=backend, router_url=router_url,
                             router_policy="consistent_hash")
        return urls

    def _attach_solver(self):
        from uuid import uuid4
        from taskpilot.adapters.solver_manifest import read_manifest, check_compatibility, probe_models
        import ray
        manifest, raw = read_manifest(self.external_solver)
        nodes = self._connect()
        check_compatibility(manifest, self, nodes)
        self.solver_service = ray.get_actor(**manifest['coordinator'])
        # Record the lease before RPC: a lost acquire response must still release
        # only this client's reservation, never start a second solve or kill it.
        self.lease_id = uuid4().hex
        actual = ray.get(self.solver_service.acquire.remote(manifest['deployment_id'], self.lease_id), timeout=15)
        if actual != manifest:
            raise RuntimeError('Live solver coordinator differs from the frozen manifest')
        models = probe_models(manifest)
        self.metadata = dict(manifest['metadata'], external_solver=self.external_solver,
                             deployment_id=manifest['deployment_id'])
        with (self.output_root / 'solver-manifest.json').open('xb') as stream:
            stream.write(raw)
        with (self.output_root / 'solver-attachment.json').open('xb') as stream:
            stream.write(encode(dict(deployment_id=manifest['deployment_id'], lease_id=self.lease_id,
                                     models=models, owns_solver=False)))

    def start(self):
        import ray
        from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy
        if self.external_solver is None:
            self.start_solver()
        else:
            if self._started:
                raise RuntimeError('MoltRuntime startup is single-use')
            self._started = True
            self.output_root.mkdir(parents=True, exist_ok=True)
            self._attach_solver()
        nodes = {n['NodeManagerAddress']: n for n in ray.nodes() if n['Alive']}
        placement = NodeAffinitySchedulingStrategy(nodes[self.control_node]['NodeID'], soft=False)
        worker = ray.remote(num_cpus=self.actor_cpus, max_concurrency=self.max_concurrency)(_Worker)
        self.worker = worker.options(scheduling_strategy=placement).remote(
            self.metadata['router_url'], self.checkpoint, self.hermes_endpoint, str(self.output_root),
            self.cpus_per_environment, self.solver_memory_mib)
        ray.get(self.worker.ready.remote())
        with (self.output_root / 'engines.json').open('xb') as stream:
            stream.write(encode(self.metadata))
        return self.metadata['engine_urls']

    def ensure_ready(self):
        if self.worker is None:
            raise RuntimeError("MoltRuntime has not started; no rollout request was sent")

    async def rollout(self, request):
        self.ensure_ready()
        # A lost Ray/HTTP response leaves an uncertain episode. The driver
        # retains its running marker and must not automatically resend it.
        try:
            trace = Path(await self.worker.rollout.remote(request))
        except Exception as exc:
            # A TCP connect failure confirms no HTTP request was accepted.
            # A read/response loss remains uncertain and retains the running marker.
            import httpx
            cause = exc.as_instanceof_cause() if hasattr(exc, "as_instanceof_cause") else exc
            if isinstance(cause, httpx.ConnectError):
                return RolloutResult(None, None, "infra_error", AdapterError(
                    ErrorKind.INFRA_ERROR, "hermes_connect", str(cause), request_id=request.request_id))
            raise
        body = json.loads(trace.read_text())
        results = body.get("results")
        if not isinstance(results, list) or len(results) != 1 or results[0].get("task_id") != request.attempt_id:
            raise RuntimeError("Hermes response identity differs from the attempt")
        result = results[0]
        reason = result.get("end_reason") or result.get("metadata", {}).get("end_reason")
        inference_path = trace.parent / "inference.jsonl"
        if inference_path.exists():
            inference = [json.loads(line) for line in inference_path.read_text().splitlines()]
        else:
            inference_path = trace.parent / "inference.json"
            inference = json.loads(inference_path.read_text()) if inference_path.exists() else []
        reason = normalized_end_reason(reason, result.get("api_calls", 0), inference, request.budget)
        if reason not in {"final", "max_time", "max_context", "max_tokens", "max_turns", "protocol_failure", "infra_error"}:
            raise RuntimeError(f"Unrecognized Hermes termination: {reason}")
        error = None
        if reason in {"infra_error", "protocol_failure"}:
            error = AdapterError(ErrorKind(reason), "hermes_episode", result.get("error") or reason, request_id=request.request_id)
        export = result.get("metadata", {}).get("patch_export", {})
        if not export.get("passed"):
            if error is None:
                error = AdapterError(ErrorKind.TASK_FAILURE, "patch_export", str(export), request_id=request.request_id)
            return RolloutResult(trace, None, reason, error)
        exported = json.loads(export["output"].strip().splitlines()[-1])
        patch = base64.b64decode(exported["patch_b64"], validate=True)
        if hashlib.sha256(patch).hexdigest() != exported["sha256"]:
            raise RuntimeError("Patch export digest differs from the response")
        # Git patches may contain non-UTF-8 source bytes; preserve the checked bytes.
        path = trace.parent / "solver.patch"
        path.write_bytes(patch)
        return RolloutResult(trace, path, reason, error)

    def close(self):
        if not self._connected:
            return
        import ray
        if self.external_solver is not None:
            # Neither the coordinator nor its engine/router/PG handles are ever
            # acquired as owned resources by an attached batch.
            try:
                if self.worker is not None:
                    ray.kill(self.worker, no_restart=True)
                    self.worker = None
                if self.solver_service is not None and self.lease_id is not None:
                    ray.get(self.solver_service.release.remote(self.lease_id), timeout=15)
                    self.lease_id = None
            finally:
                ray.shutdown()
                self._connected = False
            return
        from ray.util import remove_placement_group
        groups = set()
        for actor in self.engines:
            try:
                # Obtain only our actors' placement groups, not unrelated jobs.
                state = ray.util.state.get_actor(actor._actor_id.hex())
                if state and state.placement_group_id:
                    groups.add(state.placement_group_id)
            except Exception:
                pass
        errors = []
        try:
            if self.router is not None:
                try:
                    ray.get(self.router.__ray_call__.remote(_stop_router_process), timeout=30)
                except Exception as exc:
                    errors.append(exc)
            actors = [actor for actor in (self.worker, self.router) if actor is not None] + self.engines
            for actor in actors:
                try:
                    ray.kill(actor, no_restart=True)
                except Exception as exc:
                    errors.append(exc)
            for identifier in groups:
                try:
                    from ray.util.placement_group import PlacementGroup
                    remove_placement_group(PlacementGroup(ray.PlacementGroupID.from_hex(identifier)))
                except Exception as exc:
                    errors.append(exc)
        finally:
            try:
                ray.shutdown()
            finally:
                self._connected = False
                self.worker = self.router = None
                self.engines = []
        if errors:
            for error in errors[1:]:
                errors[0].add_note(f'Additional owned solver cleanup failure: {error}')
            raise errors[0]
