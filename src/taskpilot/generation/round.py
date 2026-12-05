"""One bounded task window: random initial -> validate -> calibrate -> refine."""

import asyncio
from collections import Counter
from copy import deepcopy
import hashlib
import json
import logging
import os
from pathlib import Path
import random
import sys
import time
import inspect
import urllib.request

from taskpilot.adapters.teacher_hermes import payload, render_prompt, send
from taskpilot.async_io import run_blocking
from taskpilot.calibration import CalibrationRunner, freeze_context, reference
from taskpilot.contracts import ContractError, load_task_package
from taskpilot.contracts.bundle import _artifact, read_json_file
from taskpilot.generation.bundle import build_bundle, decode_export
from taskpilot.generation.config import load_config
from taskpilot.generation.environments import encoded, write
from taskpilot.generation.final import read_status
from taskpilot.generation.policy import load_inputs
from taskpilot.generation import guidance, quality, seeds, data_pipeline
from taskpilot.generation.source_check import SourceChecks, SourceCheckFailure
from taskpilot.adapters.task_images import ImageTasks, release_task_images
from taskpilot.generation.layout import candidate, grader_scope
from taskpilot.config import teacher_episode_limit, refinement_enabled, refinement_round_limit
from taskpilot.generation.admission import TeacherAdmission
from taskpilot.planning_runtime import KindLedger, QuotaClosed


# 启动期准入 ramp：窗口不按 max_inflight_tasks 一次性打开，而是从 RAMP_INITIAL_TASKS 起步、
# 按 tick 逐步加宽，且每次填充分批发射。它限制开局准入的突发量，不改变稳态 W。
#
# 加宽规则：每个 tick 固定增加 RAMP_STEP_TASKS；有教师生成故障时增加更小的步长。
# 窗口单调加宽到 W，不回退——ramp 只削平开局并发峰值，容量上限由 W 决定。
# 教师 episode 的稳态并发另由 G 限制；ramp 不负责探测 GLM 的容量拐点。
# 信号本身有约 100~600 秒延迟（要等首个生成调用返回或超时），tick 取同一量级，故实际是
# "本 tick 观测到多少"而非严格同刻。窗口一旦到 W，等待恢复为无限期、逻辑与从前完全一致。
# 把 RAMP_INITIAL_TASKS 设为不小于 max_inflight_tasks 即可整体关闭 ramp。
RAMP_INITIAL_TASKS = 30
RAMP_TICK_SECONDS = 300.0
RAMP_BATCH_TASKS = 1
RAMP_BATCH_SECONDS = 5.0
RAMP_STEP_TASKS = 30
RAMP_SLOW_STEP_TASKS = 10


def ramp_target(target, maximum, overloads):
    """按一次 tick 的观测给出下一个准入门槛。

    每五分钟最多增加 30 条；有教师生成故障时增加 10 条。窗口单调加宽到 W、不回退，
    因为 ramp 削平的只是开局的并发峰值，容量由 W 决定。回退的代价（每次误判都真的
    损失链）高于它买到的收敛，故不做。
    """
    step = RAMP_SLOW_STEP_TASKS if overloads else RAMP_STEP_TASKS
    return min(maximum, target + step)


def teacher_overload(outcome):
    """该链是否死在教师生成调用进行之中。

    `chain()` 会把失败发生时的阶段写进 `error['phase']`。生成与质量教师共用 G，
    它们的基础设施故障都作为慢爬升信号；源检查、验证、校准不计入。
    慢爬升不包含 Docker 健康／进展门禁，不能保证持续冷镜像负载安全。
    按阶段而非错误类型判别，是为了让**没见过的**教师侧故障也照样计数——错误码白名单会
    朝不安全的方向失败：漏掉一种故障模式就再也不会减速。
    """
    error = outcome.get('error') or {}
    return error.get('kind') == 'infra_error' and error.get('phase') in {
        'generation', 'pre_review', 'post_review', 'refinement_check', 'quality_repair',
        'issue', 'rewrite', 'tests', 'gold'}


def _check_submission_capability(health):
    protocols = health.get('artifact_submission_protocols') if isinstance(health, dict) else None
    if (isinstance(health, dict) and 'ok' in health and health['ok'] is not True
            or not isinstance(protocols, list)
            or not any(type(version) is int and version == 2 for version in protocols)):
        raise ContractError('issue_first requires matching Hermes artifact_submission_protocols=[2] capability')
    workflows = health.get('generation_workflows')
    if not isinstance(workflows, dict) or type(workflows.get('issue_first')) is not int or workflows['issue_first'] != 1:
        raise ContractError('Generator does not support issue_first workflow; deploy matching TaskPilot source')


async def ensure_submission_capability(endpoint):
    """Runtime-only workflow preflight, before any teacher or model starts."""
    def fetch():
        request = urllib.request.Request(endpoint.rstrip('/') + '/taskpilot/capabilities')
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(request, timeout=10) as response:
            return json.load(response)
    _check_submission_capability(await run_blocking(fetch))


async def _preflight_submission(transport, endpoint):
    capabilities = getattr(transport, 'capabilities', None)
    if capabilities is None:
        await ensure_submission_capability(endpoint)
        return
    health = capabilities(endpoint) if callable(capabilities) else capabilities
    if inspect.isawaitable(health):
        health = await health
    _check_submission_capability(health)


def load(generation_path, run_path):
    config = load_inputs(generation_path, run_path)
    generation, *_ = load_config(generation_path)
    from taskpilot.config import validate_execution_mode
    validate_execution_mode(config)
    expected = (config['data_pipeline']['prompts']['issue'] if data_pipeline.enabled(config)
                else config['generation']['prompts']['initial'])
    if expected != generation['generation']['prompt_ref']:
        raise ContractError('Initial prompt must match the frozen run config')
    pool_path, pool = load_pool(config)
    return generation, config, pool_path, pool


def load_pool(config):
    pool_path = Path(config['inputs']['environment_index']['path'])
    pool = read_json_file(pool_path)[0]
    source_path = pool_path.parent / 'pool-source.json'
    if source_path.exists():
        source, source_sha = read_json_file(source_path)
        records = source['sampling_records']
        if (len(records) != source['source_count'] or source['sampling'] != 'uniform_with_replacement'
                or {r['source_instance_id'] for r in records} != set(source['source_instance_ids'])
                or [r['environment_ref'] for r in records if r['environment_ref'] is not None] != pool['environments']):
            raise ContractError('Full source-pool inventory mismatch')
        pool['sampling_records'] = records
        pool['source_ref'] = dict(path=str(source_path), sha256=source_sha)
    else:
        pool['sampling_records'] = [dict(source_instance_id=r['environment_id'], environment_ref=r, preparation_error=None)
                                    for r in pool['environments']]
        pool['source_ref'] = None
    return pool_path, pool


def prepare(generation_path, run_path, output, *, selection_seed):
    # A copied run config must not silently bind a stale shared pool. This is
    # preparation-only: normal driver startup never revisits the source dataset.
    raw_config = read_json_file(Path(run_path))[0]
    from taskpilot.config import validate_execution_mode
    validate_execution_mode(raw_config)
    inputs = raw_config['inputs']
    pool_path = Path(inputs['environment_index']['path'])
    build_path = pool_path.parent / 'pool-build.json'
    if build_path.is_file():
        from taskpilot.generation.shared_pool import ensure_pool
        metadata = read_json_file(build_path)[0]
        current = ensure_pool(metadata['inputs']['dataset'], pool_path.parent.parent)
        if current != inputs['environment_index']:
            raise ContractError('Shared pool inputs changed; bind the new environment_index before preparing this run: '
                                + json.dumps(current))
    generation, config, pool_path, pool = load(generation_path, run_path)
    if type(selection_seed) is not int or selection_seed < 0:
        raise ContractError('Invalid selection seed')
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    write(output, 'generation-config.json', encoded(generation))
    write(output, 'run-config.json', encoded(config))
    guidance.freeze(config['generation'], output, checkpoint=config['inputs']['checkpoint'])
    if 'planning' in config:
        from taskpilot.generation.planned import PlannedRound
        PlannedRound(config, pool, output)
    options = dict(options_version=1, selection_seed=selection_seed,
                   sampling='planned_direction_then_environment' if 'planning' in config else 'uniform_with_replacement',
                   pool_count=len(pool['sampling_records']), source_ref=pool['source_ref'],
                   environment_index=config['inputs']['environment_index'])
    write(output, 'round-options.json', encoded(options))
    scope = grader_scope(output, config['run_id'], 'taskpilot_round', quality.max_resource_revisions(config))
    prepared = dict(prepared_version=2, generation_sha256=hashlib.sha256(encoded(generation)).hexdigest(),
                    run_sha256=hashlib.sha256(encoded(config)).hexdigest(),
                    options_sha256=hashlib.sha256(encoded(options)).hexdigest(),
                    grader_resource_scopes=[scope])
    write(output, 'prepared.json', encoded(prepared))
    return prepared


def make_runtime(config, output):
    from taskpilot.adapters.molt_runtime import MoltRuntime
    checkpoint = config['inputs']['checkpoint']
    env = {k: os.environ[k] for k in ('PATH', 'PYTHONPATH', 'LD_LIBRARY_PATH', 'CUDA_HOME', 'CUDNN_HOME', 'CUDNN_PATH', 'MOLT_REPO') if k in os.environ}
    env.update(MOLT_CHAT_SERVER_EXTERNAL='1', VLLM_WORKER_MULTIPROC_METHOD='spawn', TOKENIZERS_PARALLELISM='false',
        TORCHINDUCTOR_CACHE_DIR='/tmp/taskpilot/inductor', TRITON_CACHE_DIR='/tmp/taskpilot/triton',
        FLASHINFER_WORKSPACE_BASE='/tmp/taskpilot/flashinfer')
    settings = config.get('runtime', {})
    options = {k:v for k,v in settings.items() if k not in {'grading_cpus','grading_memory_mib','grading_wait_seconds'}}
    options.setdefault('max_concurrency', config['execution']['max_inflight_tasks'] * config['calibration']['N'])
    rollout_root = output.parent / 'rollouts' if (output.parent / 'config.json').exists() else output / 'rollouts'
    return MoltRuntime(checkpoint, config['execution']['hermes_endpoint'], rollout_root,
        runtime_env={'py_executable': sys.executable, 'env_vars': env},
        solver_endpoint=config['execution']['solver_endpoint'],
        ray_address=config['execution']['ray_address'], control_node=config['execution']['control_node'],
        solver_nodes=config['execution']['solver_nodes'],
        rollout_resource_name=config['execution']['resources']['rollout_resource_name'],
        max_context_tokens=config['calibration']['budget']['max_context_tokens'],
        cpus_per_environment=config['execution']['resources']['cpus_per_environment'], **options)


def exported_result(response, identity, *, submission=None):
    from taskpilot.generation.final import exported_result as checked_result
    return checked_result(response, identity, submission=submission)


def repair_allowed_after_close(closed, stopped, config):
    """Only an explicit quality option may start a repair after admission closes.

    ``stopped`` always wins: an operator stop never starts new work.  ``closed``
    covers both a reached admission target and an admission-only close event.
    """
    if stopped:
        return False
    if not closed:
        return True
    return bool((config.get('quality') or {}).get('repair_after_admission_close', False))


async def run(generation_path, run_path=None, output=None, *, runtime=None, transport=send, validator=None, calibrator=None, images=None,
              stop_event=None, admission_event=None):
    # 整轮编排：复核冻结输入 -> 冻结公共上下文 -> 创建共享 runtime -> 按在途窗口跑链 -> 落 summary。
    direct = isinstance(generation_path, dict)
    if direct:
        from taskpilot.config import check_run_inputs
        from taskpilot.contracts import validate_document
        from taskpilot.generation.config import generation_from_run
        config = deepcopy(generation_path)
        validate_document('run-config', config)
        check_run_inputs(config)
        generation = generation_from_run(config)
        pool_path, pool = load_pool(config)
    else:
        generation, config, pool_path, pool = load(generation_path, run_path)
    from taskpilot.config import validate_execution_mode
    validate_execution_mode(config)
    if data_pipeline.enabled(config):
        await _preflight_submission(transport, generation['generation']['hermes_endpoint'])
    images = images if images is not None else ImageTasks([
        generation['generation']['hermes_endpoint'], config['execution']['hermes_endpoint']])
    output = Path(output).resolve(strict=True)
    if direct:
        config_path = output.parent / 'config.json'
        if config_path.exists():
            if read_json_file(config_path)[0] != config:
                raise ContractError('CLI configuration differs from archived config.json')
        else:
            write(output.parent, 'config.json', encoded(config))
        options = dict(selection_seed=config['selection_seed'])
    else:
        prepared = read_json_file(output / 'prepared.json')[0]
        options, options_sha = read_json_file(output / 'round-options.json')
    # prepare-only 已冻结两份配置和抽样选项；派发任何外部工作之前复核哈希，
    # 拒绝预分配之后被改动过的 run 目录。
    if not direct and (prepared.get('prepared_version') != 2
            or prepared['generation_sha256'] != hashlib.sha256(encoded(generation)).hexdigest()
            or prepared['run_sha256'] != hashlib.sha256(encoded(config)).hexdigest()
            or prepared['options_sha256'] != options_sha or options['source_ref'] != pool['source_ref']):
        raise ContractError('Prepared round inputs changed')
    # 启动标记：run.sh 之后据此拒绝同一目录重复启动（本管线没有自动恢复）。
    write(output, 'started.json', encoded(dict(started_unix=time.time())))
    # 公共校准上下文整轮只冻结一次，各 revision 只保存引用，不复制内容。
    context = await run_blocking(freeze_context, output.parent if direct else output,
        config_path if direct else output / 'run-config.json', checked_config=config, shared_config=direct)
    proposer_context = await run_blocking(guidance.freeze, config['generation'], output.parent if direct else output,
        checkpoint=config['inputs']['checkpoint'])
    feedback_pool = None
    if config.get('solver_feedback', {}).get('enabled', False):
        from taskpilot.generation.solver_feedback import create as create_feedback
        feedback_pool = await run_blocking(create_feedback, config, output/'solver-feedback')
    batch_plan = None
    if 'planning' in config:
        from taskpilot.generation.planned import PlannedRound
        batch_plan = PlannedRound(config, pool, output.parent if direct else output)
    kind_ledger = None
    if config['author_environment'].get('task_kinds'):
        if batch_plan is None:
            raise ContractError('Task kinds require a planning manifest')
        kind_ledger = KindLedger(config['author_environment']['task_kinds'],
            target_task_count=config['admission']['target_task_count'],
            candidate_multiplier=(config.get('planning_policy') or {}).get('candidate_multiplier', 1))
    initial_prompt = refine_prompt = None
    if not data_pipeline.enabled(config):
        initial_prompt = read_json_file(Path(config['generation']['prompts']['initial']['path']))[0]
        if refinement_enabled(config):
            refine_prompt = read_json_file(Path(config['generation']['prompts']['policy_refinement']['path']))[0]
    seed_bank = None
    seed_ref = config['generation'].get('seed_bank')
    if seed_ref is not None:
        bank, digest = read_json_file(Path(seed_ref['path']))
        if digest != seed_ref['sha256']:
            raise ContractError('Seed bank digest mismatch')
        seed_bank = seeds.validate_bank(bank)
    # 抽样序列由 prepare 时固定的 seed 决定，每次抽签都记入 selection.json，可复现核对。
    rng = random.Random(options['selection_seed'])
    # 测试可注入 runtime；只有本函数自己创建的才由本函数关闭。
    owns_runtime = runtime is None
    runtime = runtime if runtime is not None else make_runtime(config, output)
    selected, curriculum, surplus, outcomes, draws, events, fatal = [], [], [], [], [], [], []
    selected_fingerprints = {}
    active, active_environments, activities, peaks = {}, {}, Counter(), Counter()
    counters = dict(initial_calls=0, refinement_calls=0, quality_review_calls=0, quality_repair_calls=0, rollouts_dispatched=0)
    runtime_settings = config.get('runtime', {})
    ramp = dict(initial=RAMP_INITIAL_TASKS, tick_seconds=RAMP_TICK_SECONDS, batch=RAMP_BATCH_TASKS,
        batch_seconds=RAMP_BATCH_SECONDS, step=RAMP_STEP_TASKS, slow_step=RAMP_SLOW_STEP_TASKS)
    ramp.update(config.get('ramp', {}))
    # 整轮共享的源 P2P 检查缓存：同源并发请求合并，每个环境只真正检查一次。
    source_checks = SourceChecks(output / 'source-checks', generation['generation']['hermes_endpoint'],
        dict(timeout_s=config['validation']['timeout_seconds'], cpus=generation['author_environment']['cpus'],
             memory_mb=generation['author_environment']['memory_mib']))
    start = time.monotonic()
    teacher = TeacherAdmission(teacher_episode_limit(config['execution']), events, started=start)
    # closed 表示入口已关闭：不再取新链，但在途链要跑完当前 revision 才收尾。
    closed, window_peak = False, 0

    def on_rollout():
        counters['rollouts_dispatched'] += 1

    def ensure_direction_open(tid):
        if batch_plan is not None:
            batch_plan.ensure_open(tid)

    async def measure(stage, tid, revision, call):
        # Check queued teachers again after admission. Never cancel a dispatched
        # RPC or interrupt individual seeds in an already-started calibration.
        if stage not in {'rollout', 'grading'}:
            ensure_direction_open(tid)
        # call这个函数的wrapper，累计调用次数、记录阶段峰值和起止事件
        if stage in {'initial', 'refinement', 'quality_repair'}:
            counters[{'initial': 'initial_calls', 'refinement': 'refinement_calls', 'quality_repair': 'quality_repair_calls'}[stage]] += 1
        elif stage in {'pre_review', 'post_review', 'refinement_check'}:
            counters['quality_review_calls'] += 1
        elif stage in {'issue', 'rewrite', 'tests', 'gold'}:
            key = stage + '_calls'
            counters[key] = counters.get(key, 0) + 1
            if stage == 'issue':
                counters['initial_calls' if revision == 1 else 'refinement_calls'] += 1
        activities[stage] += 1
        peaks[stage] = max(peaks[stage], activities[stage])
        begin = time.monotonic()
        events.append(dict(stage=stage, task_id=tid, revision=revision, event='started', elapsed_seconds=begin-start))
        try:
            return await call()
        finally:
            activities[stage] -= 1
            events.append(dict(stage=stage, task_id=tid, revision=revision, event='finished', duration_seconds=time.monotonic()-begin))

    async def validate(folder, task_path):
        if validator is not None:
            return await validator(folder, task_path)
        from swe_grader.client import GraderClient
        from taskpilot.adapters.http_grader import HTTPGrader
        from taskpilot.validation.executable import ExecutableValidator
        v = generation['validation']
        client = GraderClient(v['endpoint'], wait_timeout_s=v['timeout_seconds'] * 2 + 300)
        grader = HTTPGrader(folder/'bundle', task_path, client, folder/'validation-http',
            dict(timeout_s=v['timeout_seconds'], cpus=v['cpus'], memory_mb=v['memory_mb']))
        return await run_blocking(ExecutableValidator(grader).validate_sync)

    async def calibrate(folder, task_path):
        bundle = folder / 'bundle'
        if calibrator is not None:
            return await calibrator(folder, task_path, config, on_rollout)
        from swe_grader.client import GraderClient
        from taskpilot.adapters.http_grader import HTTPGrader
        client = GraderClient(config['execution']['grading_endpoint'], wait_timeout_s=runtime_settings.get('grading_wait_seconds', 2100))
        grader = HTTPGrader(bundle, task_path, client, folder/'policy-http',
            dict(timeout_s=config['validation']['timeout_seconds'],
                 cpus=runtime_settings.get('grading_cpus', config['execution']['resources']['cpus_per_environment']),
                 memory_mb=runtime_settings.get('grading_memory_mib', 4096)))
        class Solver:
            def ensure_ready(self):
                runtime.ensure_ready()
            async def rollout(self, request):
                revision = request.solver_input['task']['revision']
                return await measure('rollout', request.attempt_id, revision, lambda: runtime.rollout(request))
        class Grader:
            async def grade(self, request):
                from taskpilot.adapters.interfaces import AdapterError
                from taskpilot.lifecycle import ErrorKind
                try:
                    return await measure('grading', request.attempt_id, request.grading['task_revision'], lambda: grader.grade(request))
                except AdapterError as exc:
                    # A grader command/parser failure is not a failed model answer.
                    # Preserve the one receipt and terminate incomplete, without retry.
                    if exc.kind == ErrorKind.PROTOCOL_FAILURE:
                        raise AdapterError(ErrorKind.INFRA_ERROR, exc.code, str(exc), request_id=exc.request_id) from exc
                    raise
        runner = CalibrationRunner(bundle, task_path, config, Solver(), Grader(),
                                   context=context, on_rollout=on_rollout)
        return await runner.run()

    async def chain(item, sampling_record, assignment=None):
        # 完成一道题目的生成、验证、校准和改进的完整流程
        tid, chain_folder = item['task_id'], Path(item['folder'])
        revisions, accepted, error = [], None, None
        design_record = None
        quota_closure = None
        state = 'discarded'
        # 失败发生时所处的阶段；只有 generation 计入 ramp，见 teacher_overload()。
        phase = 'source_check'
        try:
            ensure_direction_open(tid)
            env_ref = sampling_record['environment_ref']
            if env_ref is None:
                raise ContractError('Selected source environment is invalid: ' + sampling_record['preparation_error'])
            environment = read_json_file(_artifact(pool_path.parent, env_ref))[0]
            # 镜像整链持有：跨验证、N 条 rollout 和 refine 都不释放，链结束前才归还。
            await images.retain(tid, environment['image_ref'])
            inventory = read_json_file(_artifact(pool_path.parent, environment['existing_tests']))[0]
            check_ref = await measure('source_check', tid, 1, lambda: source_checks.ensure(environment, inventory))
            write(chain_folder, 'source-check.json', encoded(check_ref))
            author = deepcopy(generation)
            # '*' allows all source paths while the collector protects tests/config/dependencies.
            author['author_environment']['allowed_implementation_roots'] = ['*']
            # The per-task kind is the only allowed category, so the exporter enforces it.
            if assignment and assignment.get('kind'):
                author['author_environment']['allowed_categories'] = [assignment['kind']]
            pipeline = (data_pipeline.NextPipeline(config, author, teacher, transport, measure)
                        if data_pipeline.enabled(config) else None)
            folder = chain_folder / 'initial'
            seed = seeds.select_seed(seed_bank, environment['environment_id'],
                                     config.get('selection_seed')) if seed_bank else None
            if seed is not None:
                write(folder, 'seed-selection.json', encoded(dict(
                    seed_id=seed['seed_id'], source=seed.get('source'),
                    environment_id=seed['environment_id'], seed_class=seed.get('seed_class'))))
            phase = 'generation'
            if pipeline:
                feedback_input = (await run_blocking(feedback_pool.snapshot, task_id=tid)
                                  if feedback_pool is not None else None)
                files, extra_records = await pipeline.compose(folder, environment, inventory, tid, 1,
                    assignment=assignment, seed=seed, proposer_context=proposer_context,
                    **({'solver_feedback': feedback_input} if feedback_input is not None else {}))
                rendered = read_json_file(folder/'data-pipeline/issue/prompt.json')[0]
                call = dict(request_id=f'{tid}-r1-issue', workflow='issue_first')
            else:
                rendered = render_prompt(initial_prompt, environment, inventory, author['author_environment'],
                    seed=seed, proposer_context=proposer_context, assignment=assignment)
                body = payload(author, environment, inventory, rendered, tid)
                write(folder, 'request.json', encoded(body))
                response = await teacher.run('initial', tid, 1,
                    lambda: measure('initial', tid, 1, lambda: transport(author, body, tid)))
                write(folder, 'trace.json', encoded(response))
                result = exported_result(response, tid)
                files = decode_export(result.get('metadata', {}))
                for name, raw in files.items():
                    write(folder, 'export/' + name, raw)
                call = dict(request_id=tid, weave=result.get('metadata', {}).get('weave'))
                extra_records = None
            task_path = build_bundle(folder/'bundle', tid, environment, inventory, author, rendered, files,
                                     call, **({'extra_records': extra_records} if pipeline else {}))
            if seed is not None:
                package = load_task_package(folder/'bundle', task_path)
                violation = seeds.novelty_violation(seed, package.task, package.grading)
                if violation:
                    raise ContractError('Seed novelty violation: ' + violation)
            gate = None
            if quality.enabled(config):
                kwargs = dict(planning=dict(types=batch_plan.types, assignment=assignment,
                    type_check_mode=batch_plan.policy['type_check_mode'])) if batch_plan else {}
                if pipeline:
                    kwargs['data_pipeline'] = pipeline
                gate = quality.QualityGate(config, author, teacher, transport, measure, **kwargs)
            original_statement = load_task_package(folder/'bundle', task_path).task['problem_statement']
            difficulty_round, repairs_used, post_repairs_used = 1, 0, 0
            calibration_count = 0
            previous_statement, regression = None, None
            # Resource revisions count every immutable change; C counts only difficulty rounds.
            while difficulty_round <= refinement_round_limit(config):
                ensure_direction_open(tid)
                revision = load_task_package(folder/'bundle', task_path).task['revision']
                after_quality_repair = regression is not None
                post_enabled = gate is not None and config['quality'].get('post_review_enabled', True)
                final_post_repair = (post_enabled and post_repairs_used > 0
                    and post_repairs_used >= config['quality'].get('max_post_review_repairs', 1))
                revision_record = dict(revision=revision, difficulty_round=difficulty_round, quality_repairs=repairs_used,
                    post_review_repairs=post_repairs_used,
                    task_path=task_path, bundle_root=str(folder/'bundle'), validation=False)
                revisions.append(revision_record)
                phase = 'validation'
                record, detail = await measure('validation', tid, revision, lambda: validate(folder, task_path))
                write(folder/'bundle', 'validation/validation.json', encoded(record))
                write(folder, 'validation-executions.json', encoded(detail))
                revision_record['validation'] = record['valid']
                if not record['valid'] and (record.get('error') or {}).get('kind') == 'infra_error':
                    error = record['error']; state = 'incomplete'; break
                ensure_direction_open(tid)
                if pipeline:
                    if not record['valid']:
                        error = record['error'] or dict(kind='invalid_task', message='Executable validation failed')
                        break
                    key = data_pipeline.fingerprint(folder/'bundle', task_path)
                    if key in selected_fingerprints:
                        error = dict(kind='duplicate_repair', phase='pre_calibration',
                            message='Exact repository/base/gold already selected', duplicate_of=selected_fingerprints[key])
                        break
                    design_record = dict(fingerprint=list(key))
                if gate and previous_statement is not None and record['valid']:
                    if config['quality'].get('refinement_check_enabled', False):
                        phase = 'refinement_check'
                        check, _ = await gate.review(folder, task_path, 'refinement_check', original_statement,
                                                     parent_statement=previous_statement)
                        revision_record['refinement_check'] = check
                        if check['decision'] != 'clean':
                            if pipeline is not None and check['decision'] == 'incomplete':
                                state = 'incomplete'
                                error = dict(kind='quality_uncertain' if check.get('verdict') == 'uncertain' else 'infra_error',
                                    phase=phase, message='Refinement check did not establish validity')
                            else:
                                error = dict(kind='quality_rejection', phase=phase, message='Refinement quality check rejected the revised task')
                            break
                    else:
                        revision_record['refinement_check'] = dict(decision='disabled')
                    previous_statement = None
                if gate:
                    phase = regression[0]['stage'] if regression else 'pre_review'
                    if regression:
                        if not record['valid']:
                            error = record['error'] or dict(kind='invalid_task', message='Executable validation failed'); break
                        receipt = await gate.replay(folder, task_path, regression[0]['report'], regression[1]['counterexample.py'],
                                                    'repair-regression', regression=True)
                        revision_record['repair_regression'] = receipt
                        if receipt['status'] != 'complete':
                            state = 'incomplete'
                            error = dict(kind='infra_error', phase=phase, message='Repair regression replay incomplete'); break
                        if receipt['gold_failed']:
                            error = dict(kind='quality_rejection', phase=phase, message='Repair did not fix the original counterexample'); break
                        regression = None
                        ensure_direction_open(tid)
                        # Legacy repairs skip review; planned rounds need a type
                        # assessment bound to the changed current revision.
                        revision_record['pre_review'] = dict(decision='skipped_after_repair')
                    if 'pre_review' not in revision_record or batch_plan is not None or pipeline is not None:
                        phase = 'pre_review'
                        review, review_files = await gate.review(folder, task_path, 'pre_review', original_statement)
                        revision_record['pre_review'] = review
                        if review['decision'] == 'incomplete':
                            state = 'incomplete'
                            error = dict(kind='quality_uncertain' if pipeline is not None
                                and review.get('verdict') == 'uncertain' else 'infra_error',
                                phase=phase, message='Pre-review did not establish validity' if pipeline is not None
                                else 'Pre-review evidence replay incomplete'); break
                        ensure_direction_open(tid)
                        # Fit is independent of quality: a genuinely off-direction
                        # v4 task must not consume a quality-repair episode.
                        if batch_plan is not None and batch_plan.policy['type_check_mode'] == 'assigned_fit':
                            mismatch = batch_plan.check_type(review, folder/'bundle', task_path,
                                                             assignment['task_type']['type_id'])
                            if mismatch:
                                error = dict(kind='assignment_rejection', code=mismatch, phase=phase,
                                    message='Current task does not substantively cover its frozen batch direction')
                                break
                        # A repair refresh checks its new artifacts, never opens
                        # another Q cycle in v2; final R is terminal in every mode.
                        validation_only = pipeline is not None and after_quality_repair
                        if (review['decision'] == 'repairable' and not validation_only and not final_post_repair
                                and repairs_used < config['quality']['max_repairs']):
                            stopped = stop_event is not None and stop_event.is_set()
                            # The monitor may close admission while this chain is
                            # already inside a review; do not wait for the outer
                            # window loop to observe the event.
                            closed_now = closed or (admission_event is not None and admission_event.is_set())
                            if not repair_allowed_after_close(closed_now, stopped, config):
                                state = 'target_closed'; break
                            repairs_used += 1
                            phase = 'quality_repair'
                            destination = chain_folder/'revisions'/('r' + str(revision+1))
                            task_path = await gate.repair(folder, task_path, destination, original_statement, review, review_files)
                            folder, regression = destination, (review, review_files)
                            continue
                        if review['decision'] != 'clean':
                            error = dict(kind='quality_rejection', phase=phase, message='Pre-review rejected task or quality repair budget exhausted'); break
                if not record['valid']:
                    error = record['error'] or dict(kind='invalid_task', message='Executable validation failed'); break
                if batch_plan is not None and batch_plan.policy['type_check_mode'] == 'primary_id':
                    mismatch = batch_plan.check_type(revision_record['pre_review'], folder/'bundle', task_path,
                                                     assignment['task_type']['type_id'])
                    if mismatch:
                        error = dict(kind='assignment_rejection', code=mismatch, phase='pre_review',
                                     message='Current task type does not match its frozen batch assignment')
                        break
                phase = 'calibration'
                summary = await measure('calibration', tid, revision, lambda: calibrate(folder, task_path))
                calibration_count += 1
                revision_record['calibration'] = summary
                if summary['admission'] == 'incomplete':
                    state = 'incomplete'; break
                ensure_direction_open(tid)
                # After the final permitted post-review repair, fresh calibration
                # is terminal: admit directly or discard, with no more teachers.
                if gate and not post_enabled:
                    revision_record['post_review'] = dict(decision='disabled',
                        reason='Post-review disabled by run configuration; complete calibration decides admission')
                elif final_post_repair:
                    revision_record['post_review'] = dict(decision='skipped_after_final_repair',
                        reason='Post-review repair budget exhausted; final calibration decides admission')
                    if summary['admission'] != 'admitted':
                        state = 'discarded'
                        error = dict(kind='quality_rejection', phase=phase,
                            message='Final post-review repair calibration did not meet admission criteria'); break
                # Before the final repair, only admission candidates get reviewed.
                elif gate and summary['admission'] == 'admitted':
                    phase = 'post_review'
                    selected_patch = await run_blocking(quality.first_success, folder/'bundle', task_path, config['calibration']['seeds'])
                    if selected_patch is None:
                        raise ContractError('Calibration successes lack an eligible successful patch')
                    review, review_files = await gate.review(folder, task_path, 'post_review', original_statement, selected=selected_patch)
                    revision_record['post_review'] = review
                    ensure_direction_open(tid)
                    if review['decision'] == 'repairable' and post_repairs_used < config['quality'].get('max_post_review_repairs', 1):
                        stopped = stop_event is not None and stop_event.is_set()
                        closed_now = closed or (admission_event is not None and admission_event.is_set())
                        if not repair_allowed_after_close(closed_now, stopped, config):
                            state = 'target_closed'; break
                        post_repairs_used += 1
                        phase = 'quality_repair'
                        destination = chain_folder/'revisions'/('r' + str(revision+1))
                        task_path = await gate.repair(folder, task_path, destination, original_statement, review, review_files)
                        folder, regression = destination, (review, review_files)
                        continue
                    if review['decision'] != 'clean':
                        state = 'incomplete' if review['decision'] == 'incomplete' else 'discarded'
                        error = dict(kind='quality_uncertain' if pipeline is not None
                            and review.get('verdict') == 'uncertain' else 'infra_error' if state == 'incomplete'
                            else 'quality_rejection', phase=phase,
                            message='Post-review rejected task or post-review repair budget exhausted'); break
                elif gate:
                    revision_record['post_review'] = dict(decision='not_applicable', reason='Calibration does not meet admission criteria')
                if feedback_pool is not None:
                    revision_record['solver_feedback'] = await run_blocking(feedback_pool.record,
                        folder/'bundle', task_path, summary, revision_record,
                        initial_calibration=difficulty_round == 1 and calibration_count == 1,
                        statement_sha256=hashlib.sha256(original_statement.encode('utf-8')).hexdigest())
                if summary['admission'] == 'admitted':
                    accepted = dict(task_id=tid, revision=revision, bundle_root=str(folder/'bundle'), task_path=task_path,
                                    summary_ref=reference(folder/'bundle'/f'calibration/{tid}/summary.json'))
                    state = 'target_met'; break
                stopped = stop_event is not None and stop_event.is_set()
                closed_now = closed or (admission_event is not None and admission_event.is_set())
                if closed_now or stopped or difficulty_round == refinement_round_limit(config):
                    # A valid, clean task that is only too easy is still useful
                    # for SFT/curriculum. Keep it separate from RL admission.
                    if summary.get('admission') == 'refinement_required' and record.get('valid'):
                        pre = (revision_record.get('pre_review') or {}).get('decision')
                        post = (revision_record.get('post_review') or {}).get('decision')
                        replay = revision_record.get('repair_regression') or {}
                        pre_passed = pre == 'clean' or (pre == 'skipped_after_repair' and
                            replay.get('status') == 'complete' and replay.get('gold_failed') is False)
                        quality_ok = gate is None or (pre_passed and (
                            post in {'clean', 'not_applicable'} or (not post_enabled and post == 'disabled')))
                        if quality_ok:
                            item = dict(task_id=tid, revision=revision, bundle_root=str(folder/'bundle'),
                                        task_path=task_path, validation=record, calibration=summary,
                                        pre_review=revision_record.get('pre_review'),
                                        post_review=revision_record.get('post_review'),
                                        reason='valid_clean_too_easy')
                            write(output, 'curriculum/' + tid + '.json', encoded(item))
                            curriculum.append(item)
                            revision_record['tier'] = 'curriculum'
                    state = ('target_closed' if closed_now or stopped else
                             'refinement_disabled' if not refinement_enabled(config) else
                             'refinement_budget_exhausted')
                    break
                parent_folder, parent_path = folder, task_path
                from taskpilot.generation import refinement
                from taskpilot.lifecycle import admission_target
                target = admission_target(config['admission']['iteration'], config['admission'].get('success_counts'))
                package = load_task_package(parent_folder/'bundle', task_path)
                phase = 'generation'
                if pipeline:
                    feedback = await run_blocking(refinement.public_feedback, parent_folder/'bundle', task_path, target)
                    folder = chain_folder/'revisions'/('r' + str(revision+1))
                    revised, records = await pipeline.compose(folder, environment, inventory, tid, revision+1,
                        assignment=assignment, parent_statement=package.task['problem_statement'], feedback=feedback)
                    editor_config = deepcopy(author)
                    if config['refinement'].get('prompt') is not None:
                        editor_config['generation']['prompt_ref'] = deepcopy(config['refinement']['prompt'])
                    records.update({'config.json': encoded(editor_config), 'feedback.json': encoded(feedback),
                        'prompt.json': (folder/'data-pipeline/issue/prompt.json').read_bytes(),
                        'input-manifest.json': (folder/'data-pipeline/issue/input/input-manifest.json').read_bytes()})
                else:
                    inputs = chain_folder/'refinement'/('from-r' + str(revision))/'input'
                    feedback, manifest_ref = await run_blocking(refinement.snapshot, parent_folder/'bundle', task_path, inputs, target)
                    rendered = refinement.render(refine_prompt, package, feedback, author['author_environment'], assignment=assignment)
                    body, teacher_id = refinement.payload(author, package, rendered, inputs, manifest_ref)
                    folder = chain_folder/'revisions'/('r' + str(revision+1))
                    write(folder, 'request.json', encoded(body))
                    response = await teacher.run('refinement', tid, revision+1,
                        lambda: measure('refinement', tid, revision+1, lambda: transport(author, body, teacher_id)))
                    write(folder, 'trace.json', encoded(response))
                    result = exported_result(response, teacher_id)
                    revised = refinement.decode(result.get('metadata', {}))
                    for name, raw in revised.items():
                        write(folder, 'export/' + name, raw)
                    records = {'config.json': encoded(author), 'prompt.json': encoded(rendered), 'feedback.json': encoded(feedback),
                        'input-manifest.json': (inputs/'input-manifest.json').read_bytes(),
                        'call.json': encoded(dict(request_id=teacher_id, weave=result.get('metadata', {}).get('weave')))}
                generator = dict(model_name=config['generation']['model_name'], deployment_version=config['generation']['deployment_version'],
                                 request_model=config['generation']['request_model'], config_ref='refinement/config.json')
                task_path = refinement.build_revision(parent_folder/'bundle', parent_path, folder/'bundle', revised, records, generator, config['run_id'])
                if seed is not None:
                    revised_package = load_task_package(folder/'bundle', task_path)
                    violation = seeds.novelty_violation(seed, revised_package.task, revised_package.grading)
                    if violation:
                        raise ContractError('Seed novelty violation: ' + violation)
                previous_statement = package.task['problem_statement']
                difficulty_round += 1
        # 配额关闭只在阶段边界触发；已派发RPC及其归档不受取消影响。
        except QuotaClosed as exc:
            state = 'target_closed'
            quota_closure = dict(reason='direction_quota_filled', direction_id=str(exc))
        # 异常分类：源检查保留结构化原因；契约/解析类算无效题目；其余算基础设施故障。
        except SourceCheckFailure as exc:
            error = exc.error
        except data_pipeline.StageFailure as exc:
            state = exc.state
            error = dict(kind=exc.kind, phase=exc.phase, message=str(exc))
            if exc.record is not None:
                error['record'] = exc.record
        except quality.InvalidReview as exc:
            state = 'incomplete'
            error = dict(kind='invalid_review', phase=phase, message=f'{type(exc).__name__}: {exc}')
        except (ContractError, ValueError, UnicodeError) as exc:
            error = dict(kind='invalid_task', phase=phase, message=f'{type(exc).__name__}: {exc}')
        except Exception as exc:
            error = dict(kind='infra_error', phase=phase, message=f'{type(exc).__name__}: {exc}')
            if phase in {'pre_review', 'post_review', 'refinement_check', 'quality_repair',
                         'issue', 'rewrite', 'tests', 'gold'}:
                state = 'incomplete'
        except asyncio.CancelledError:
            if asyncio.current_task().cancelling():
                raise
            state = 'incomplete'
            error = dict(kind='infra_error', phase=phase, message='Task episode cancelled')
        finally:
            # Image GC must not replace the result or close global admission.
            cleanup = await release_task_images(images, tid)
        outcome = dict(task_id=tid, state=state, revisions=revisions, error=error)
        if design_record is not None:
            outcome['data_pipeline'] = design_record
        if quota_closure is not None:
            outcome['quota_closure'] = quota_closure
        if cleanup:
            outcome['image_cleanup'] = cleanup
        write(chain_folder, 'result.json', encoded(outcome))
        return outcome, accepted

    initial_used = 0
    try:
        # 共享 runtime 在这里启动：拉起引擎并逐一等就绪，是冷启动最慢的一步。
        if owns_runtime:
            await run_blocking(runtime.start)
        startup_seconds = time.monotonic() - start
        # 准入门槛 target 从窄处开、逐步加宽到 W；W 本身很小时 ramp 自动失效。
        maximum = config['execution']['max_inflight_tasks']
        target = min(ramp['initial'], maximum)
        overloads, last_adjust = 0, time.monotonic()
        while True:
            if stop_event is not None and stop_event.is_set():
                closed = True
            if admission_event is not None and admission_event.is_set():
                closed = True
            # 取名额：在发起任何生成请求或创建容器之前就分配 task_id 并写 selection.json，
            # 不允许先建 future 再在内部等信号量。
            planning_wait = False
            while (not closed and len(active) < target
                   and not (stop_event is not None and stop_event.is_set())
                   and not (admission_event is not None and admission_event.is_set())):
                # 分批填充，批间让出事件循环并留出间隔，避免把整窗请求瞬间砸向后端。
                # 单个空位立即回填；多个空位也按批间隔补入，避免完成突发引起新一轮冷准备突发。
                for _ in range(ramp['batch']):
                    if (closed or len(active) >= target
                            or stop_event is not None and stop_event.is_set()
                            or admission_event is not None and admission_event.is_set()):
                        break
                    item, assignment, kind = None, None, None
                    try:
                        if kind_ledger is not None:
                            kind = kind_ledger.choose(rng)
                            if kind is None:
                                closed = True
                                break
                        choice = batch_plan.choose(rng) if batch_plan is not None else None
                        if batch_plan is not None and choice is None:
                            planning_wait = True
                            break
                        initial_used += 1
                        item = candidate(output, config['run_id'], initial_used)
                        if kind_ledger is not None:
                            kind_ledger.reserve(item['task_id'], kind)
                        sampling_record = choice[1] if batch_plan is not None else rng.choice(pool['sampling_records'])
                        if batch_plan is not None:
                            environment_id = sampling_record['environment_ref']['environment_id']
                            kind_row = kind_ledger.kinds[kind] if kind_ledger is not None else None
                            assignment = batch_plan.reserve(item['task_id'], choice[0], Path(item['folder']), environment_id,
                                kind=kind, kind_instruction=(kind_row or {}).get('instruction'),
                                **({'selection': choice[2]} if len(choice) > 2 else {}))
                        draw = dict(draw_index=initial_used, task_id=item['task_id'], **sampling_record)
                        if assignment is not None:
                            draw['direction_id'] = assignment['direction_id']
                            if len(choice) > 2:
                                draw['sampling'] = choice[2]
                        if kind is not None:
                            draw['kind'] = kind
                        write(Path(item['folder']), 'selection.json', encoded(draw))
                        draws.append(draw)
                    except Exception as exc:
                        if batch_plan is not None and item and item['task_id'] in batch_plan.ledger.reserved:
                            batch_plan.ledger.finish(item['task_id'])
                        if kind_ledger is not None and item and item['task_id'] in kind_ledger.reserved:
                            kind_ledger.finish(item['task_id'])
                        fatal.append(f'admission: {type(exc).__name__}: {exc}')
                        closed = True
                        break
                    active[item['task_id']] = asyncio.create_task(chain(item, sampling_record, assignment))
                    if assignment is not None:
                        active_environments[item['task_id']] = assignment['environment_id']
                    window_peak = max(window_peak, len(active))
                    events.append(dict(stage='window', event='acquired', task_id=item['task_id'], inflight=len(active)))
                if closed or len(active) >= target or planning_wait:
                    break
                await asyncio.sleep(ramp['batch_seconds'])
            if not active:
                break
            # 只等最先完成的链；一条链从取得名额到写完终态独占一个名额，阶段转换不释放。
            # ramp 未完成时按时限醒来以便加宽窗口；到 W 之后恢复为无限期等待，与从前一致。
            timeout = None if target >= maximum else max(1.0, ramp['tick_seconds'] - (time.monotonic() - last_adjust))
            done, _ = await asyncio.wait(active.values(), return_when=asyncio.FIRST_COMPLETED, timeout=timeout)
            for tid, future in list(active.items()):
                if future not in done:
                    continue
                outcome, committed = None, False
                try:
                    outcome, accepted = future.result()
                    outcomes.append(outcome)
                    # 计入 ramp：只有死在教师生成调用进行之中的链才算。
                    if teacher_overload(outcome):
                        overloads += 1
                    # 录取按不同 task_id 计 T；提交第 T 个后立即关闭入口，名额之外的记为 surplus。
                    if accepted is not None:
                        key = tuple(outcome['data_pipeline']['fingerprint']) if data_pipeline.enabled(config) else None
                        duplicate = key is not None and key in selected_fingerprints
                        within_target = len(selected) < config['admission']['target_task_count']
                        final_slot = (not duplicate and within_target and (
                            batch_plan is None or batch_plan.prepare_commit(tid)) and (
                            kind_ledger is None or kind_ledger.prepare_commit(tid)))
                        # No await between the final quota claim, persistence and
                        # ledger completion below: one driver owns all counters.
                        if final_slot:
                            write(output, 'selected/' + tid + '.json', encoded(accepted))
                            selected.append(accepted)
                            if key is not None:
                                selected_fingerprints[key] = tid
                            committed = True
                            if len(selected) == config['admission']['target_task_count']:
                                closed = True
                        elif duplicate:
                            outcome.update(state='discarded', error=dict(kind='duplicate_repair',
                                phase='selection', message='Concurrent exact repository/base/gold duplicate',
                                duplicate_of=selected_fingerprints[key]))
                            write(output, 'candidates/' + tid + '/duplicate-repair.json', encoded(outcome))
                        else:
                            surplus.append(accepted)
                            if batch_plan is not None:
                                outcome['state'] = 'target_closed'
                                direction_id = batch_plan.ledger.reserved[tid]
                                reason = ('direction_quota_filled'
                                    if batch_plan.ledger.final_remaining(direction_id) <= 0
                                    else 'task_kind_quota_filled')
                                outcome['quota_closure'] = dict(reason=reason, direction_id=direction_id,
                                    task_kind=(kind_ledger.reserved.get(tid) if kind_ledger is not None else None))
                                # Preserve the immutable chain result; admission can close after it finishes.
                                write(output, 'candidates/' + tid + '/quota-closure.json', encoded(outcome))
                except Exception as exc:
                    # 终态写入失败是致命的：关闭入口、排空在途链，且不重放任何外部工作。
                    fatal.append(f'{tid}: {type(exc).__name__}: {exc}'); closed = True
                except asyncio.CancelledError:
                    fatal.append(f'{tid}: rollout chain cancelled'); closed = True
                if batch_plan is not None and tid in batch_plan.ledger.reserved:
                    try:
                        batch_plan.finish(tid, outcome or {}, accepted=committed,
                                          environment_id=active_environments.pop(tid, None))
                    except Exception as exc:
                        fatal.append(f'{tid}: planning quota completion failed: {type(exc).__name__}: {exc}')
                        closed = True
                if kind_ledger is not None and tid in kind_ledger.reserved:
                    try:
                        kind_ledger.finish(tid, accepted=committed)
                    except Exception as exc:
                        fatal.append(f'{tid}: task-kind quota completion failed: {type(exc).__name__}: {exc}')
                        closed = True
                del active[tid]
                logging.getLogger(__name__).info('task=%s selected=%d/%d active=%d closed=%s failures=%d',
                    tid, len(selected), config['admission']['target_task_count'], len(active), closed, len(fatal))
                events.append(dict(stage='window', event='released', task_id=tid, inflight=len(active)))
            # 按 tick 线性加宽窗口：无教师故障 +30，有故障 +10，均受 W 限制。
            if target < maximum and time.monotonic() - last_adjust >= ramp['tick_seconds']:
                observed, last_adjust = overloads, time.monotonic()
                overloads = 0
                target = min(maximum, target + (ramp['slow_step'] if observed else ramp['step']))
                events.append(dict(stage='ramp', event='adjust', target=target, overloads=observed,
                                   inflight=len(active), elapsed_seconds=last_adjust-start))
        # 三种结束原因：录取达到 T、初始链预算耗尽、或终态持久化失败。
        target_met = (len(selected) == config['admission']['target_task_count'] and not fatal
                      and (batch_plan is None or batch_plan.ledger.summary()['complete']))
        stop = 'target_reached' if target_met else 'terminal_persistence_failure' if fatal else 'operator_stopped'
        if batch_plan is not None and not target_met and not fatal and not closed:
            stop = 'planning_blocked'
        summary = dict(run_id=config['run_id'], scope='phase4_taskpilot_round', target_task_count=config['admission']['target_task_count'],
            target_met=target_met, selected=selected, curriculum=curriculum, curriculum_count=len(curriculum),
            surplus=surplus, admitted=bool(selected), published=False,
            initial_tasks=initial_used, generation_calls=sum(value for key, value in counters.items()
                if key.endswith('_calls')), **counters,
            results=outcomes, stop_reason=stop, target_shortfall=config['admission']['target_task_count']-len(selected),
            terminal_persistence_failures=fatal, window=dict(max_inflight_tasks=config['execution']['max_inflight_tasks'], peak=window_peak, final_inflight=len(active)),
            selection=dict(sampling='planned_direction_then_environment' if batch_plan else 'uniform_with_replacement',
                           seed=options['selection_seed'], pool_count=len(pool['sampling_records']), draws=draws),
            observed_peaks=dict(peaks), elapsed_seconds=time.monotonic()-start,
            terminal_error_counts=dict(Counter((row.get('error') or {}).get('kind')
                for row in outcomes if row.get('error'))),
            source_preflight=source_checks.summary(),
            teacher_admission=teacher.summary(),
            task_kinds=(kind_ledger.summary() if kind_ledger is not None else None),
            automatic_retries=0, automatic_fault_investigations=0)
        # summary 是本轮唯一的整轮记录（automatic_retries/fault_investigations 恒为 0 是设计约定）；
        # published=False——发布属于阶段五，不在本函数内。
        if batch_plan is not None:
            summary['planning'] = batch_plan.summary()
            summary['selection']['sampling'] = summary['planning']['sampling']
            if kind_ledger is not None:
                summary['selection']['sampling'] += '_then_task_kind'
            coverage = dict(summary['planning'], task_kinds=summary['task_kinds'])
            write(batch_plan.output, 'coverage.json', encoded(coverage))
            if target_met and not summary['planning']['complete']:
                raise ContractError('Selected count does not establish complete planned coverage')
        if data_pipeline.enabled(config):
            summary['data_pipeline'] = dict(mode='issue_first', selected_count=len(selected))
        write(output, 'summary.json', encoded(summary))
        if fatal:
            raise ContractError('Terminal persistence failed; no external work replayed')
        return summary
    finally:
        # 无论正常收尾、异常还是被中断，都先落阶段指标，再关闭本轮创建的 runtime。
        try:
            if active:
                for future in active.values():
                    future.cancel()
                await asyncio.gather(*active.values(), return_exceptions=True)
            write(output, 'round-metrics.json', encoded(dict(**counters, events=events, observed_peaks=dict(peaks),
                 teacher_admission=teacher.summary(),
                 startup_seconds=locals().get('startup_seconds'), elapsed_seconds=time.monotonic()-start)))
        except Exception:
            logging.getLogger(__name__).exception('Failed to archive round metrics')
        finally:
            if owns_runtime:
                import sys
                primary_error = sys.exception()
                try:
                    await run_blocking(runtime.close)
                except Exception:
                    # Report cleanup failures without replacing the original exception.
                    if primary_error is None:
                        raise
                    logging.getLogger(__name__).exception('Runtime shutdown failed')
