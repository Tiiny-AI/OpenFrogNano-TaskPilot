import sys
"""Shared-runtime initial -> validation -> policy target check; no refinement.

This acceptance entry records difficulty results, not production admission:
semantic review/deduplication remain required before dataset publication.
"""

from collections import Counter
import os
from pathlib import Path
import time

from taskpilot.async_io import run_blocking
from taskpilot.calibration import CalibrationRunner, freeze_context, reference
from taskpilot.config import check_run_inputs, teacher_episode_limit
from taskpilot.contracts import ContractError, validate_document
from taskpilot.contracts.bundle import read_json_file
from taskpilot.generation.config import load_config
from taskpilot.generation.environments import encoded, write
from taskpilot.generation.pipeline import run


def load_inputs(generation_path, run_path):
    config, _ = read_json_file(run_path)
    from taskpilot.config import validate_execution_mode
    validate_execution_mode(config)
    generation, *_ = load_config(generation_path)
    from taskpilot.model_config import normalize, matching_teacher
    config['generation'] = normalize(config['generation'])
    validate_document('run-config', config)
    matching_teacher(generation['generation'], config['generation'])
    check_run_inputs(config)
    if generation['run_id'] != config['run_id']:
        raise ContractError('生成与校准必须属于同一个 run_id')
    if generation['execution']['max_inflight_tasks'] != config['execution']['max_inflight_tasks']:
        raise ContractError('两份配置必须使用同一个端到端 W')
    if teacher_episode_limit(generation['execution']) != teacher_episode_limit(config['execution']):
        raise ContractError('两份配置必须使用同一个教师 episode 上限 G')
    if generation['validation']['endpoint'] != config['execution']['grading_endpoint']:
        raise ContractError('验证与 policy 评分必须使用同一个 grader')
    return config


async def run_policy_round(generation_path, run_path, output, *, runtime=None, transport=None, validator=None, images=None):
    config = load_inputs(generation_path, run_path)
    if 'planning' in config or config.get('data_pipeline') is not None:
        raise ContractError('Planning and issue-first generation require the full taskpilot round, not policy-only generation')
    output = Path(output).resolve(strict=True)
    # Bind the policy config before any allocation or candidate HTTP request.
    write(output, 'policy-config.json', encoded(config))
    context = await run_blocking(freeze_context, output, output / 'policy-config.json', checked_config=config)
    checkpoint = config['inputs']['checkpoint']
    owns_runtime = runtime is None
    if owns_runtime:
        (output / 'rollouts').mkdir()
        from taskpilot.adapters.molt_runtime import MoltRuntime
        env = {k: os.environ[k] for k in ('PATH','PYTHONPATH','LD_LIBRARY_PATH','CUDA_HOME','CUDNN_HOME','CUDNN_PATH','MOLT_REPO') if k in os.environ}
        env.update(MOLT_CHAT_SERVER_EXTERNAL='1', VLLM_WORKER_MULTIPROC_METHOD='spawn', TOKENIZERS_PARALLELISM='false',
                   TORCHINDUCTOR_CACHE_DIR='/tmp/taskpilot/inductor', TRITON_CACHE_DIR='/tmp/taskpilot/triton',
                   FLASHINFER_WORKSPACE_BASE='/tmp/taskpilot/flashinfer')
        runtime = MoltRuntime(checkpoint, config['execution']['hermes_endpoint'], output / 'rollouts',
                    runtime_env={'py_executable':sys.executable,'env_vars':env},
                    solver_endpoint=config['execution']['solver_endpoint'],
                    ray_address=config['execution']['ray_address'], control_node=config['execution']['control_node'],
                    solver_nodes=config['execution']['solver_nodes'],
                    rollout_resource_name=config['execution']['resources']['rollout_resource_name'],
                    max_context_tokens=config['calibration']['budget']['max_context_tokens'],
                    cpus_per_environment=config['execution']['resources']['cpus_per_environment'],
                    **{k:v for k,v in config.get('runtime', {}).items()
                       if k not in {'grading_cpus', 'grading_memory_mib', 'grading_wait_seconds'}})
    started = time.monotonic()
    consumed = 0
    events, active, peaks = [], Counter(), Counter()

    def on_rollout():
        nonlocal consumed
        consumed += 1

    async def measure(stage, identity, call):
        active[stage] += 1
        peaks[stage] = max(peaks[stage], active[stage])
        begin = time.monotonic()
        events.append(dict(stage=stage, identity=identity, event='started', elapsed_seconds=begin-started))
        try:
            return await call()
        finally:
            events.append(dict(stage=stage, identity=identity, event='finished', elapsed_seconds=time.monotonic()-started,
                               duration_seconds=time.monotonic()-begin))
            active[stage] -= 1

    class Solver:
        def ensure_ready(self):
            if hasattr(runtime, 'ensure_ready'): runtime.ensure_ready()
        async def rollout(self, request):
            return await measure('rollout', request.attempt_id, lambda: runtime.rollout(request))

    async def policy(folder, task_path):
        from swe_grader.client import GraderClient
        from taskpilot.adapters.http_grader import HTTPGrader
        bundle = folder / 'bundle'
        client = GraderClient(config['execution']['grading_endpoint'], wait_timeout_s=2100)
        grader = HTTPGrader(bundle, task_path, client, folder / 'policy-http',
                    dict(timeout_s=config['validation']['timeout_seconds'],
                         cpus=config['execution']['resources']['cpus_per_environment'], memory_mb=4096))
        class Grader:
            async def grade(self, request):
                return await measure('policy_grading', request.attempt_id, lambda: grader.grade(request))
        runner = CalibrationRunner(bundle, task_path, config, Solver(), Grader(),
                    context=context, on_rollout=on_rollout)
        summary = await runner.run()
        path = bundle / 'calibration' / folder.name / 'summary.json'
        return dict(admission=summary['admission'], N=summary['N'], valid_attempts=summary['valid_attempts'],
                    successes=summary['successes'],
                    **{key: summary[key] for key in
                       ('success_metric', 'graded_successes', 'final_successes', 'truncated_successes') if key in summary},
                    summary_ref=reference(path),
                    semantic_review_required=True, refinement_dispatched=False)

    try:
        if owns_runtime:
            # One allocation and tokenizer/router for the entire window.
            await run_blocking(runtime.start)
        startup_seconds = time.monotonic()-started
        kwargs = dict(policy=policy, target_task_count=config['admission']['target_task_count'])
        from taskpilot.adapters.task_images import ImageTasks
        generation = load_config(generation_path)[0]
        kwargs['images'] = images if images is not None else ImageTasks([
            generation['generation']['hermes_endpoint'], config['execution']['hermes_endpoint']])
        if transport is not None: kwargs['transport'] = transport
        if validator is not None: kwargs['validator'] = validator
        return await run(generation_path, output, **kwargs)
    finally:
        try:
            write(output, 'policy-metrics.json', encoded(dict(rollouts_dispatched=consumed,
                  observed_peaks=dict(peaks), events=events,
                  runtime_startup_seconds=locals().get('startup_seconds'), refinement_calls=0,
                  runtime_start_calls=1 if owns_runtime else 0, elapsed_seconds=time.monotonic()-started)))
        finally:
            if owns_runtime:
                await run_blocking(runtime.close)
