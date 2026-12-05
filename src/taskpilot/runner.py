"""Typed CLI configuration and the direct full-round entry point. No service orchestration."""
import argparse
import asyncio
from copy import deepcopy
import hashlib
import json
import logging
import os
from pathlib import Path
import re
import secrets
import signal
from urllib.parse import urlsplit

from taskpilot.contracts import ContractError, validate_document
from taskpilot.contracts.shapes import TASK_CATEGORIES
from taskpilot.config import check_run_inputs
from taskpilot.model_config import normalize


def positive(value):
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError('必须大于 0')
    return number


def nonnegative(value):
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError('不能小于 0')
    return number


def artifact(path):
    path = Path(path).resolve(strict=True)
    return dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def parse_task_kinds(raw, allowed_categories):
    """Parse and validate the optional task-kind quota list."""
    if raw is None:
        return None
    try:
        rows = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError('author.task_kinds must be a JSON array') from exc
    if not isinstance(rows, list) or not rows:
        raise ValueError('author.task_kinds must be a nonempty JSON array')
    kinds = []
    for row in rows:
        if not isinstance(row, dict) or set(row) != {'kind', 'weight', 'instruction'}:
            raise ValueError('Each task kind requires exactly kind, weight, instruction')
        kind, weight, instruction = row['kind'], row['weight'], row['instruction']
        if kind not in TASK_CATEGORIES:
            raise ValueError(f'Unknown task kind: {kind!r}')
        if type(weight) is not int or weight <= 0:
            raise ValueError(f'Task kind weight must be a positive integer: {kind!r}')
        if not isinstance(instruction, str) or not instruction.strip():
            raise ValueError(f'Task kind instruction must be nonempty: {kind!r}')
        kinds.append(dict(kind=kind, weight=weight, instruction=instruction))
    if len({row['kind'] for row in kinds}) != len(kinds):
        raise ValueError('Duplicate task kind')
    missing = {row['kind'] for row in kinds} - set(allowed_categories)
    if missing:
        raise ValueError('task kinds must be included in author.allowed_categories: ' + ', '.join(sorted(missing)))
    return kinds


def parser():
    p = argparse.ArgumentParser(description='TaskPilot 完整管线；参数决定一次新运行，不自动制作源码或环境快照。')
    def group(title, fields):
        g = p.add_argument_group(title)
        for name, kwargs in fields:
            g.add_argument('--' + name, dest=name, **kwargs)
    group('路径与日志', [
        ('run.dir', dict(type=Path, required=True, help='已创建的新 run 目录')),
        ('run.log_level', dict(choices=['DEBUG','INFO','WARNING','ERROR'], default='INFO')),
        ('inputs.checkpoint', dict(type=Path, required=True, help='固定 HF 模型目录')),
        ('inputs.environment_index', dict(type=Path, required=True, help='已发布环境索引，不自动建池')),
        ('planning.plan', dict(type=Path, help='可选已完成的动态批次规划manifest；省略保留旧随机出题')),
        ('planning.candidate_multiplier', dict(type=int, choices=[1, 2], default=None,
            help='规划候选额度倍数；新CLI规划运行默认2，最终录取配额不变')),
        ('planning.type_check_mode', dict(choices=['primary_id', 'assigned_fit'], default=None,
            help='规划方向判定；新CLI规划运行默认assigned_fit，旧配置缺省仍primary_id')),
    ])
    group('调度与录取', [
        ('pipeline.target_tasks', dict(type=positive, default=300, help='T：目标录取题数')),
        ('pipeline.max_inflight_tasks', dict(type=positive, default=300, help='W：端到端在途任务链上限')),
        ('pipeline.max_teacher_episodes', dict(type=positive, help='G：initial/refinement 共享的 episode 并发；默认 max(1, W//2)，不超过 W')),
        ('pipeline.selection_seed', dict(type=nonnegative, help='不填时随机产生并归档')),
        ('calibration.n_samples', dict(type=positive, default=8, help='N：每轮校准样本数')),
        ('calibration.seed_start', dict(type=nonnegative, default=42)),
        ('admission.iteration', dict(type=int, choices=range(1,6), default=1)),
        ('admission.success_metric', dict(choices=['non_truncated', 'graded_patch'], default=None,
            help='N=8 默认 graded_patch（截断过测计入）；non_truncated 仅计正常 final 过测')),
        ('admission.success_counts', dict(type=positive, nargs='+', default=None,
            help='按 success_metric 计分后的录取分数；N=8 默认 2 3 4 5，显式 graded_patch 历史模式沿用 iteration')),
        ('admission.min_final_successes', dict(type=nonnegative, default=None, help='至少多少条独立评分通过且正常 final 结束；省略不设此下限')),
        ('admission.require_final_majority', dict(action=argparse.BooleanOptionalAction, default=None,
            help='要求正常结束过测占补丁过测的严格多数；默认 N=8 且未指定计分口径时开启')),
        ('refinement.enabled', dict(action=argparse.BooleanOptionalAction, default=False,
            help='可选难度调整模块，默认关闭；显式开启后使用独立 R3')),
        ('refinement.max_revisions', dict(type=positive, default=3, help='C：包含 r1；refinement 关闭时有效值为1')),
        ('refinement.prompt', dict(type=Path, default=None,
            help='独立难度调整 prompt；启用时默认 issue-first-refine.json（R3）')),
    ])
    group('出题校准反馈', [
        ('solver_feedback.enabled', dict(action=argparse.BooleanOptionalAction, default=False,
            help='为初次出题提供本轮 solver 校准示例；不启用 refine')),
        ('solver_feedback.tokenizer_path', dict(type=Path, default=None,
            help='教师本地 tokenizer 目录；启用反馈时必填，不使用 solver tokenizer')),
        ('solver_feedback.pool_per_band', dict(type=positive, default=50)),
        ('solver_feedback.display_per_band', dict(type=positive, default=3)),
        ('solver_feedback.refresh_seconds', dict(type=positive, default=300)),
        ('solver_feedback.max_replacements_per_band', dict(type=positive, default=1)),
        ('solver_feedback.token_budget', dict(type=positive, default=6000)),
        ('solver_feedback.seed', dict(type=nonnegative, default=42)),
    ])
    group('教师模型', [
        ('teacher.endpoint', dict(required=True)), ('teacher.request_model', dict(default='default')),
        ('teacher.model_name', dict(help='展示名称，默认使用实际模型 ID')),
        ('teacher.api_mode', dict(choices=['chat_completions','responses'], default='chat_completions')),
        ('teacher.credential_env', dict(help='只填写远端环境变量名，不填写密钥')),
        ('teacher.thinking', dict(action=argparse.BooleanOptionalAction, default=None,
            help='显式 Chat thinking 开关及独立 reasoning_content 历史；省略保持原服务行为')),
        ('teacher.reasoning_effort', dict(choices=['none','minimal','low','medium','high','xhigh','max'])),
        ('teacher.reasoning_summary', dict(choices=['auto','concise','detailed'])),
        ('teacher.temperature', dict(type=float)), ('teacher.top_p', dict(type=float)),
        ('teacher.top_k', dict(type=nonnegative)),
        ('teacher.max_tokens', dict(type=nonnegative, default=0, help='0 表示不指定')),
        ('teacher.max_context_tokens', dict(type=positive, help='Chat Completions 教师上下文容量；设置后由 Hermes 标准组件压缩，默认不启用')),
        ('teacher.max_total_tokens', dict(type=nonnegative, default=0)),
        ('teacher.max_turns', dict(type=nonnegative, default=0)),
        ('teacher.max_time_seconds', dict(type=positive, default=5400, help='教师episode预算，默认90分钟；reviewer缺省继承')),
        ('teacher.timeout_seconds', dict(type=positive, default=1200)),
    ])
    group('教师 prompt 与容器', [
        ('generation.proposer_context', dict(type=Path,
            help='固定 proposer-context JSON 或 analysis.md；整批共用，仅供初始出题端')),
        ('generation.proposer_context_format', dict(choices=['json', 'markdown'],
            help='省略保持旧 JSON；Markdown 必须显式指定 markdown 及 solver 身份')),
        ('generation.proposer_context_checkpoint', dict(type=Path,
            help='Markdown 报告所分析的 solver checkpoint；必须与 inputs.checkpoint 一致')),
        ('generation.proposer_context_revision', dict(
            help='Markdown solver 的操作者确认 revision；不校验权重内容')),
        ('prompts.initial', dict(type=Path, default=None, help='已退休；改用 --data_pipeline.prompts.issue')),
        ('prompts.policy_refinement', dict(type=Path, default=None, help='已退休；难度调整使用 --refinement.prompt')),
        ('author.cpus', dict(type=positive, default=2)), ('author.memory_mib', dict(type=positive, default=4096)),
        ('author.command_timeout_seconds', dict(type=positive, default=60)),
        ('author.tool_timeout_seconds', dict(type=positive, default=120)),
        ('author.allowed_categories', dict(nargs='+', choices=list(TASK_CATEGORIES), default=['bug_fix','feature_request'])),
        ('author.task_kinds', dict(help='可选 JSON 数组 [{kind,weight,instruction}]；按权重分配域配额，省略则作者自选类别')),
        ('author.hidden_test_pattern', dict(default='test_taskpilot_*.py')),
    ])
    group('数据流水线', [
        ('data_pipeline.mode', dict(choices=['issue_first'], default='issue_first',
            help='默认 issue_first：先出题并独立改写，冻结最终题面后并行编写测试与 gold')),
        *[('data_pipeline.prompts.' + role, dict(type=Path, default=None))
          for role in ('issue', 'rewrite', 'tests', 'gold')],
    ])
    group('质量门禁', [
        ('quality.enabled', dict(action=argparse.BooleanOptionalAction, default=True,
            help='issue_first 要求启用；历史缺省配置的质量门禁语义不变')),
        ('quality.post_review_enabled', dict(action=argparse.BooleanOptionalAction, default=None,
            help='默认关闭；显式开关优先')),
        ('quality.refinement_check_enabled', dict(action=argparse.BooleanOptionalAction, default=False,
            help='可选 refinement-check 模块；默认关闭，启用后在 refinement 验证与 pre-review 之间审阅')),
        ('quality.max_repairs', dict(type=nonnegative, default=1,
            help='全链 pre-review 修复次数上限 Q；0 禁止该类修复，不改变难度轮数 C')),
        ('quality.max_post_review_repairs', dict(type=nonnegative, default=1,
            help='全链 post-review 修复上限 R；独立于 Q，默认1，0禁用修复；末次修复仅按新校准录取/丢弃')),
        ('quality.reviewer_model', dict(help='可选 reviewer 模型 ID；复制其余教师设置')),
        ('quality.reviewer_endpoint', dict(help='可选 reviewer endpoint；复制其余教师设置')),
        ('quality.reviewer_api_mode', dict(choices=['chat_completions','responses'])),
        ('quality.reviewer_credential_env', dict(help='reviewer 独立密钥的远端环境变量名，不填写密钥')),
        ('quality.reviewer_thinking', dict(action=argparse.BooleanOptionalAction, default=None,
            help='reviewer 显式 Chat thinking 开关；不影响 initial/refinement/quality-repair')),
        ('quality.reviewer_sampling', dict(help='独立采样 JSON 对象，或 null 清除继承的教师采样设置')),
        ('quality.reviewer_reasoning_effort', dict(choices=['none','minimal','low','medium','high','xhigh','max'],
            help='pre/post review 与 refinement-check 的强度；省略则继承教师，quality-repair 仍使用教师强度')),
        *[('quality.reviewer_' + name, dict(type=nonnegative,
            help='独立 reviewer 预算；0 清除继承的上限，省略继承教师'))
            for name in ['max_tokens','max_total_tokens','max_turns','max_context_tokens']],
        *[('quality.reviewer_' + name, dict(type=positive, help='独立 reviewer 超时秒数；省略继承教师'))
            for name in ['timeout_seconds','max_time_seconds']],
        ('prompts.quality_pre_review', dict(type=Path, default=None,
            help='覆盖默认 issue-first-quality-pre-review.json')),
        ('prompts.quality_post_review', dict(type=Path, default=None,
            help='启用 post-review 后覆盖默认 issue-first-quality-post-review.json')),
        ('prompts.quality_repair', dict(type=Path, default=None, help='已退休；修复使用 issue_first 原生角色')),
        ('prompts.quality_refinement_check', dict(type=Path, default=None,
            help='启用 refinement-check 后覆盖默认 issue-first-quality-refinement-check.json')),
    ])
    group('校准预算', [
        ('calibration.temperature', dict(type=float, default=1.0)),
        ('calibration.top_p', dict(type=float, default=1.0)), ('calibration.top_k', dict(type=nonnegative, default=0)),
        ('calibration.max_context_tokens', dict(type=positive, default=131072)),
        ('calibration.max_tokens_per_turn', dict(type=positive, default=8192)),
        ('calibration.max_turns', dict(type=positive, default=150)),
        ('calibration.max_time_seconds', dict(type=positive, default=2400)),
        ('grading.timeout_seconds', dict(type=positive, default=900)),
        ('grading.wait_seconds', dict(type=positive, default=2100)),
        ('grading.cpus', dict(type=positive, default=2)), ('grading.memory_mib', dict(type=positive, default=4096)),
    ])
    group('服务与 Ray', [
        ('solver.manifest', dict(type=Path,
            help='可选常驻 solver 的本地 JSON manifest；固定绝对路径与 SHA-256，不创建或停止外部引擎')),
        ('services.generator_url', dict(required=True)), ('services.solver_url', dict(required=True)),
        ('services.grader_url', dict(required=True)), ('ray.router_url', dict(required=True)),
        ('ray.address', dict(default='127.0.0.1:6379')),
        ('ray.control_node', dict(default='127.0.0.1')),
        ('ray.solver_nodes', dict(nargs='+', default=['127.0.0.1'])),
        ('ray.resource_name', dict(default='taskpilot_rollout')),
        ('ray.actor_cpus', dict(type=float, default=1.0)),
        ('rollout.max_concurrency', dict(type=positive, help='默认 W×N；不等于申请的 CPU 数')),
        ('rollout.cpus', dict(type=positive, default=2)), ('rollout.memory_mib', dict(type=positive, default=4096)),
        ('vllm.engines_per_node', dict(type=positive, default=8)),
        ('vllm.tensor_parallel_size', dict(type=positive, default=1,
            help='每个引擎使用的 GPU 数；TP>1 使用单机 mp 后端')),
        ('vllm.gpu_memory_utilization', dict(type=float, default=.9)),
        ('vllm.max_num_batched_tokens', dict(type=positive, default=32768)),
        ('vllm.seed', dict(type=nonnegative, default=42)),
    ])
    group('启动慢爬升', [
        ('ramp.initial', dict(type=positive, default=30)), ('ramp.tick_seconds', dict(type=positive, default=300)),
        ('ramp.batch', dict(type=positive, default=1)), ('ramp.batch_seconds', dict(type=float, default=5)),
        ('ramp.step', dict(type=positive, default=30)), ('ramp.slow_step', dict(type=positive, default=10)),
    ])
    p.add_argument('--dry-run', action='store_true', help='只检查本地参数并打印最终配置；不写目录、不操作服务或 Ray')
    return p


def build_config(args):
    a = vars(args)
    get = a.__getitem__
    if get('data_pipeline.mode') != 'issue_first':
        raise ValueError('新运行仅支持 data_pipeline.mode=issue_first')
    prompt_root = Path(__file__).resolve().parents[2] / 'prompts'
    refine_enabled = get('refinement.enabled')
    if any(get(key) is not None for key in (
            'prompts.initial', 'prompts.policy_refinement', 'prompts.quality_repair')):
        raise ValueError('issue_first 不接受废弃 combined initial/refinement/quality_repair prompts；'
                         '使用 --data_pipeline.prompts.issue/rewrite/tests/gold 或 --refinement.prompt')
    post_review = get('quality.post_review_enabled')
    if post_review is None:
        post_review = False
    for stage, enabled in (('post_review', post_review), ('refinement_check',
            get('quality.enabled') and get('quality.refinement_check_enabled'))):
        if stage == 'refinement_check' and not refine_enabled:
            continue
        if not enabled and get('prompts.quality_' + stage) is not None:
            raise ValueError('显式 quality prompt override requires enabling ' + stage)
    root = get('run.dir').expanduser().absolute()
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', root.name) or root.name in {'shared','source'}:
        raise ValueError('run 目录名必须是有效且非保留的实验名称')
    if get('teacher.reasoning_summary') and not get('teacher.reasoning_effort'):
        raise ValueError('reasoning_summary 需要 reasoning_effort')
    sampling = {k:get('teacher.'+k) for k in ['temperature','top_p','top_k'] if get('teacher.'+k) is not None}
    reasoning = (dict(effort=get('teacher.reasoning_effort'), summary=get('teacher.reasoning_summary'))
                 if get('teacher.reasoning_effort') else None)
    teacher = normalize(dict(endpoint=get('teacher.endpoint'), request_model=get('teacher.request_model'),
        model_name=get('teacher.model_name') or get('teacher.request_model'), api_mode=get('teacher.api_mode'),
        credential_env=get('teacher.credential_env'), reasoning=reasoning, sampling=sampling or None,
        max_context_tokens=get('teacher.max_context_tokens'),
        **{k:get('teacher.'+k) or None for k in ['max_tokens','max_total_tokens','max_turns']},
        **{k:get('teacher.'+k) for k in ['timeout_seconds','max_time_seconds']}))
    if get('teacher.thinking') is not None:
        teacher['thinking'] = get('teacher.thinking')
    reviewer = None
    reviewer_fields = ['model','endpoint','api_mode','credential_env','thinking','sampling',
        'reasoning_effort','max_tokens','max_total_tokens','max_turns','max_context_tokens',
        'timeout_seconds','max_time_seconds']
    if any(get('quality.reviewer_' + key) is not None for key in reviewer_fields):
        reviewer = {key: deepcopy(value) for key, value in teacher.items() if key != 'prompts'}
        if get('quality.reviewer_model') is not None:
            reviewer['request_model'] = reviewer['model_name'] = get('quality.reviewer_model')
            reviewer['deployment_version'] = None
        if get('quality.reviewer_endpoint') is not None:
            reviewer['endpoint'] = get('quality.reviewer_endpoint')
        for key in ['api_mode','credential_env','thinking','timeout_seconds','max_time_seconds']:
            if get('quality.reviewer_' + key) is not None:
                reviewer[key] = get('quality.reviewer_' + key)
        for key in ['max_tokens','max_total_tokens','max_turns','max_context_tokens']:
            if get('quality.reviewer_' + key) is not None:
                reviewer[key] = get('quality.reviewer_' + key) or None
        if get('quality.reviewer_sampling') is not None:
            reviewer['sampling'] = json.loads(get('quality.reviewer_sampling'))
        if get('quality.reviewer_reasoning_effort') is not None:
            reviewer['reasoning'] = dict(
                effort=get('quality.reviewer_reasoning_effort'),
                summary=(teacher['reasoning'] or {}).get('summary'))
        reviewer = normalize(reviewer)
    quality = dict(enabled=get('quality.enabled'), max_repairs=get('quality.max_repairs'),
        post_review_enabled=post_review,
        refinement_check_enabled=refine_enabled and get('quality.refinement_check_enabled'),
        max_post_review_repairs=get('quality.max_post_review_repairs'), reviewer=reviewer,
        prompts={key: artifact(get('prompts.quality_' + key) or prompt_root / (
                    'issue-first-quality-' + key.replace('_', '-') + '.json'))
                 for key in ['pre_review'] + (
                     ['post_review'] if post_review else []) + (
                     ['refinement_check'] if refine_enabled and get('quality.enabled')
                     and get('quality.refinement_check_enabled') else [])})
    context_path = get('generation.proposer_context')
    context_format = get('generation.proposer_context_format')
    context_checkpoint = get('generation.proposer_context_checkpoint')
    context_revision = get('generation.proposer_context_revision')
    if context_path is None and any(value is not None for value in (
            context_format, context_checkpoint, context_revision)):
        raise ContractError('proposer_context metadata requires a report path')
    if context_format != 'markdown' and any(value is not None for value in (
            context_checkpoint, context_revision)):
        raise ContractError('proposer_context solver metadata requires format markdown')
    if context_path is not None:
        from taskpilot.analysis.context import CONTEXT_BYTES, read_bytes, sha256
        path = context_path.resolve(strict=True)
        ref = dict(path=str(path), sha256=sha256(read_bytes(path, CONTEXT_BYTES)))
        if context_format is not None:
            ref['format'] = context_format
        if context_format == 'markdown':
            if context_checkpoint is None or context_revision is None:
                raise ContractError('Markdown proposer_context requires checkpoint and revision')
            ref['solver'] = dict(checkpoint=str(context_checkpoint.resolve(strict=True)),
                revision=context_revision, identity_basis='operator_attested')
        teacher['proposer_context'] = ref
    kinds = parse_task_kinds(get('author.task_kinds'), get('author.allowed_categories'))
    n, w = get('calibration.n_samples'), get('pipeline.max_inflight_tasks')
    success_metric = get('admission.success_metric')
    require_final_majority = get('admission.require_final_majority')
    if require_final_majority is None:
        require_final_majority = n == 8 and success_metric is None
    success_metric = success_metric or ('graded_patch' if require_final_majority else 'non_truncated')
    success_counts = get('admission.success_counts')
    if success_counts is None and n == 8 and (require_final_majority or success_metric == 'non_truncated'):
        success_counts = [2, 3, 4, 5]
    config = dict(config_version=2, run_id=root.name,
        inputs=dict(checkpoint=str(get('inputs.checkpoint').resolve(strict=True)),
                    environment_index=artifact(get('inputs.environment_index'))), generation=teacher, quality=quality,
        author_environment=dict(allowed_categories=get('author.allowed_categories'),
            allowed_new_hidden_test_pattern=get('author.hidden_test_pattern'),
            **({} if kinds is None else {'task_kinds': kinds}),
            **{k:get('author.'+k) for k in ['cpus','memory_mib','command_timeout_seconds','tool_timeout_seconds']}),
        calibration=dict(N=n, seeds=list(range(get('calibration.seed_start'), get('calibration.seed_start')+n)),
            sampling={k:get('calibration.'+k) for k in ['temperature','top_p','top_k']},
            budget={k:get('calibration.'+k) for k in ['max_context_tokens','max_tokens_per_turn','max_turns','max_time_seconds']}),
        validation=dict(timeout_seconds=get('grading.timeout_seconds')),
        admission=dict(iteration=get('admission.iteration'), target_task_count=get('pipeline.target_tasks'),
            success_metric=success_metric,
            **({'success_counts': sorted(success_counts)} if success_counts is not None else {}),
            **({'require_final_majority': True} if require_final_majority else {}),
            **({'min_final_successes': get('admission.min_final_successes')} if get('admission.min_final_successes') is not None else {})),
        refinement=dict(enabled=refine_enabled, max_revisions=get('refinement.max_revisions'),
            **({'prompt': artifact(get('refinement.prompt') or prompt_root/'issue-first-refine.json')}
               if refine_enabled else {})),
        execution=dict(max_inflight_tasks=w,
            max_teacher_episodes=get('pipeline.max_teacher_episodes') or max(1, w//2),
            generator_endpoint=get('services.generator_url').rstrip('/'),
            hermes_endpoint=get('services.solver_url').rstrip('/'), grading_endpoint=get('services.grader_url').rstrip('/'),
            solver_endpoint=get('ray.router_url').rstrip('/'), ray_address=get('ray.address'),
            control_node=get('ray.control_node'), solver_nodes=get('ray.solver_nodes'),
            resources=dict(cpus_per_environment=get('rollout.cpus'), rollout_resource_name=get('ray.resource_name'))),
        selection_seed=get('pipeline.selection_seed') if get('pipeline.selection_seed') is not None else secrets.randbits(63),
        ramp={k:get('ramp.'+k) for k in ['initial','tick_seconds','batch','batch_seconds','step','slow_step']},
        runtime=dict(actor_cpus=get('ray.actor_cpus'), max_concurrency=get('rollout.max_concurrency') or w*n,
            engines_per_node=get('vllm.engines_per_node'), tensor_parallel_size=get('vllm.tensor_parallel_size'),
            gpu_memory_utilization=get('vllm.gpu_memory_utilization'),
            max_num_batched_tokens=get('vllm.max_num_batched_tokens'), engine_seed=get('vllm.seed'),
            solver_memory_mib=get('rollout.memory_mib'), grading_cpus=get('grading.cpus'),
            grading_memory_mib=get('grading.memory_mib'), grading_wait_seconds=get('grading.wait_seconds')))
    if kinds is not None and a.get('planning.plan') is None:
        raise ValueError('author.task_kinds requires planning.plan; task kinds are a planned-round curriculum')
    config['data_pipeline'] = dict(schema_version=1, mode='issue_first',
        prompts={role: artifact(get('data_pipeline.prompts.' + role) or
            prompt_root / ('issue-rewrite.json' if role == 'rewrite' else 'issue-first-' + role + '.json'))
            for role in ('issue', 'rewrite', 'tests', 'gold')})
    if get('solver_feedback.enabled'):
        tokenizer = get('solver_feedback.tokenizer_path')
        if tokenizer is None:
            raise ValueError('启用 solver_feedback 必须指定教师的 --solver_feedback.tokenizer_path')
        config['solver_feedback'] = dict(enabled=True, tokenizer_path=str(tokenizer.resolve()),
            **{name: get('solver_feedback.' + name) for name in ('pool_per_band', 'display_per_band',
                'refresh_seconds', 'max_replacements_per_band', 'token_budget', 'seed')})
    if a.get('planning.plan') is not None:
        config['planning'] = artifact(a['planning.plan'])
        config['planning_policy'] = dict(
            candidate_multiplier=a.get('planning.candidate_multiplier') or 2,
            type_check_mode=a.get('planning.type_check_mode') or 'assigned_fit')
    elif any(a.get(key) is not None for key in ('planning.candidate_multiplier', 'planning.type_check_mode')):
        raise ValueError('planning策略参数需要planning.plan；不能应用于无规划运行')
    if get('solver.manifest') is not None:
        if not get('solver.manifest').is_file():
            raise ValueError('solver.manifest 必须为本地普通 JSON 文件')
        config['runtime']['external_solver'] = artifact(get('solver.manifest'))
    # 单一路径绑定整个源码包；不扫描文件、不检查开发目录是否变化。
    if os.environ.get('SOURCE_ROOT'):
        source = Path(os.environ['SOURCE_ROOT']).resolve(strict=True)
        metadata = json.loads((source/'snapshot.json').read_text())
        if metadata.get('id') != source.name or (source/'taskpilot').resolve() != Path(__file__).resolve().parents[2]:
            raise ValueError('SOURCE_ROOT 与当前 TaskPilot 实现或版本名不一致')
        for name in ('molt-rl/molt/__init__.py', 'hermes-agent/trajectory_server.py',
                     'swe-grader/src/swe_grader/__init__.py', 'swe-harness/swebench/__init__.py',
                     'weave-harness/hermes_weave.py', 'entry/run.sh',
                     'entry/shared/serve.py', 'entry/shared/prepare_directory.py'):
            if not (source/name).is_file():
                raise ValueError('源码快照缺少入口: '+name)
        config['source_ref'] = dict(path=str(source), snapshot_id=metadata['id'])
    validate_document('run-config', config)
    router = urlsplit(config['execution']['solver_endpoint'])
    if router.scheme != 'http' or router.hostname != get('ray.control_node') or router.port is None or router.path not in ('','/','/v1','/v1/'):
        raise ValueError('router_url 需要控制节点 HTTP 地址、显式端口和可选 /v1')
    if not get('ray.control_node').strip():
        raise ValueError('控制节点不能为空')
    if not get('ray.address').strip() or not get('ray.resource_name').strip():
        raise ValueError('Ray 地址与资源名不能为空')
    check_run_inputs(config)
    return root, config


async def execute(config, root):
    from taskpilot.generation.round import run
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    def request_stop():
        logging.getLogger(__name__).warning('收到停止信号，关闭新准入并等待在途链收尾')
        stop.set()
    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, request_stop)
    try:
        return await run(config, output=root/'pipeline', stop_event=stop)
    finally:
        for sig in (signal.SIGINT, signal.SIGTERM):
            loop.remove_signal_handler(sig)


def main(argv=None):
    p = parser()
    args = p.parse_args(argv)
    try:
        root, config = build_config(args)
        if args.dry_run:
            print(json.dumps(config, ensure_ascii=False, indent=2, allow_nan=False))
            return 0
        if not root.is_dir() or not (root/'logs').is_dir() or not (root/'pipeline/candidates').is_dir():
            raise ValueError('先通过 prepare_directory.py 创建新的运行目录')
        from taskpilot.calibration import save
        save(root/'config.json', config, exclusive=True)
        logging.basicConfig(level=vars(args)['run.log_level'], format='%(asctime)s %(levelname)s %(name)s %(message)s',
            handlers=[logging.StreamHandler(), logging.FileHandler(root/'logs/driver.log')], force=True)
        result = asyncio.run(execute(config, root))
        logging.info('运行结束 target_met=%s selected=%s', result['target_met'], len(result['selected']))
        return 0 if result['target_met'] else 3
    except (OSError, ValueError) as exc:
        p.exit(2, str(exc)+'\n')


if __name__ == '__main__':
    raise SystemExit(main())
