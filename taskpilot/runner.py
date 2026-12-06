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

from taskpilot import PROMPT_ROOT
from taskpilot.contracts import ContractError, validate_document
from taskpilot.contracts.shapes import TASK_CATEGORIES
from taskpilot.config import check_run_inputs
from taskpilot.model_config import normalize


def positive(value):
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError('Must be greater than zero')
    return number


def nonnegative(value):
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError('Must be nonnegative')
    return number


def artifact(path):
    path = Path(path).resolve(strict=True)
    return dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def parser():
    p = argparse.ArgumentParser(description='Run a new TaskPilot round with the supplied settings. Source and environment snapshots are prepared separately.')
    def group(title, fields):
        g = p.add_argument_group(title)
        for name, kwargs in fields:
            g.add_argument('--' + name, dest=name, **kwargs)
    group('Paths and logging', [
        ('run.source_snapshot', dict(type=Path, help='Optional published source snapshot to bind to this run')),
        ('run.dir', dict(type=Path, required=True, help='New run directory created for this round')),
        ('run.log_level', dict(choices=['DEBUG','INFO','WARNING','ERROR'], default='INFO')),
        ('inputs.checkpoint', dict(type=Path, required=True, help='Pinned Hugging Face model directory')),
        ('inputs.environment_index', dict(type=Path, required=True, help='Published environment index from a previously prepared pool')),
    ])
    group('Scheduling and admission', [
        ('pipeline.target_tasks', dict(type=positive, default=300, help='T: target number of admitted tasks')),
        ('pipeline.max_inflight_tasks', dict(type=positive, default=300, help='Maximum number of concurrent end-to-end chains (W)')),
        ('pipeline.max_teacher_episodes', dict(type=positive, help='Shared episode limit G for initial generation and refinement. Defaults to max(1, W//2), up to W')),
        ('pipeline.selection_seed', dict(type=nonnegative, help='Generate and archive a random seed when omitted')),
        ('calibration.n_samples', dict(type=positive, default=8, help='Number of attempts per calibration (N)')),
        ('calibration.seed_start', dict(type=nonnegative, default=42)),
        ('admission.iteration', dict(type=int, choices=range(1,6), default=1)),
        ('admission.success_metric', dict(choices=['non_truncated', 'graded_patch'], default=None,
            help='N=8 defaults to graded_patch, including passing truncated attempts. Use non_truncated to count only normally completed passes')),
        ('admission.success_counts', dict(type=positive, nargs='+', default=None,
            help='Eligible success counts under success_metric. N=8 defaults to 2, 3, 4 and 5. Legacy explicit graded_patch settings derive the target from iteration')),
        ('admission.min_final_successes', dict(type=nonnegative, default=None, help='Minimum number of independently graded passes with a normal final response. Omit for no minimum')),
        ('admission.require_final_majority', dict(action=argparse.BooleanOptionalAction, default=None,
            help='Require a strict majority of passing patches to finish normally. Enabled by default for N=8 when no scoring metric is given')),
        ('refinement.enabled', dict(action=argparse.BooleanOptionalAction, default=False,
            help='Enable difficulty refinement using the separate R3 editor. Disabled by default')),
        ('refinement.max_revisions', dict(type=positive, default=3, help='Maximum revisions including r1 (C). The effective limit is 1 when refinement is disabled')),
        ('refinement.prompt', dict(type=Path, default=None,
            help='Difficulty editor prompt, defaulting to issue-first-refine.json (R3) when refinement is enabled')),
    ])
    group('Solver calibration feedback for issue authors', [
        ('solver_feedback.enabled', dict(action=argparse.BooleanOptionalAction, default=True,
            help='Provide calibrated examples from the current round to initial issue authors by default, independently of refinement')),
        ('solver_feedback.tokenizer_path', dict(type=Path, default=None,
            help='Local teacher tokenizer directory. Omit to measure feedback size in UTF-8 bytes')),
        ('solver_feedback.pool_per_band', dict(type=positive, default=50)),
        ('solver_feedback.display_per_band', dict(type=positive, default=3)),
        ('solver_feedback.refresh_seconds', dict(type=positive, default=300)),
        ('solver_feedback.max_replacements_per_band', dict(type=positive, default=1)),
        ('solver_feedback.token_budget', dict(type=positive, default=6000,
            help='Maximum feedback file size in teacher tokens when a tokenizer is supplied, or UTF-8 bytes otherwise')),
        ('solver_feedback.seed', dict(type=nonnegative, default=42)),
    ])
    group('Teacher model', [
        ('teacher.endpoint', dict(required=True)), ('teacher.request_model', dict(default='default')),
        ('teacher.model_name', dict(help='Display name, defaulting to the served model ID')),
        ('teacher.api_mode', dict(choices=['chat_completions','responses'], default='chat_completions')),
        ('teacher.credential_env', dict(help='Remote environment variable name that holds the credential')),
        ('teacher.thinking', dict(action=argparse.BooleanOptionalAction, default=None,
            help='Explicit Chat thinking mode with separate reasoning_content history. Omit to use the service default')),
        ('teacher.reasoning_effort', dict(choices=['none','minimal','low','medium','high','xhigh','max'])),
        ('teacher.reasoning_summary', dict(choices=['auto','concise','detailed'])),
        ('teacher.temperature', dict(type=float)), ('teacher.top_p', dict(type=float)),
        ('teacher.top_k', dict(type=nonnegative)),
        ('teacher.max_tokens', dict(type=nonnegative, default=0, help='Use 0 to leave the limit unspecified')),
        ('teacher.max_context_tokens', dict(type=positive, help='Teacher context length for Chat Completions. Setting it enables Hermes context compression')),
        ('teacher.max_total_tokens', dict(type=nonnegative, default=0)),
        ('teacher.max_turns', dict(type=nonnegative, default=0)),
        ('teacher.max_time_seconds', dict(type=positive, default=5400, help='Teacher episode time limit in seconds, inherited by the reviewer. Defaults to 90 minutes')),
        ('teacher.timeout_seconds', dict(type=positive, default=1200)),
    ])
    group('Teacher prompts and containers', [
        ('generation.proposer_context', dict(type=Path,
            help='Pinned proposer-context JSON or analysis.md shared by initial issue authors throughout the round')),
        ('generation.proposer_context_format', dict(choices=['json', 'markdown'],
            help='Omit for legacy JSON. Markdown requires an explicit format and solver identity')),
        ('generation.proposer_context_checkpoint', dict(type=Path,
            help='Solver checkpoint analyzed in the Markdown report. Must match inputs.checkpoint')),
        ('generation.proposer_context_revision', dict(
            help='Operator-attested solver revision for the Markdown report, accepted without verifying weights')),
        ('author.cpus', dict(type=positive, default=2)), ('author.memory_mib', dict(type=positive, default=4096)),
        ('author.command_timeout_seconds', dict(type=positive, default=60)),
        ('author.tool_timeout_seconds', dict(type=positive, default=120)),
        ('author.allowed_categories', dict(nargs='+', choices=list(TASK_CATEGORIES), default=['bug_fix','feature_request'])),
        ('author.hidden_test_pattern', dict(default='test_taskpilot_*.py')),
    ])
    group('Data pipeline', [
        ('data_pipeline.mode', dict(choices=['issue_first'], default='issue_first',
            help='issue_first generates and independently rewrites the issue, freezes the statement, then authors tests and the gold patch in parallel')),
        *[('data_pipeline.prompts.' + role, dict(type=Path, default=None))
          for role in ('issue', 'rewrite', 'tests', 'gold')],
    ])
    group('Quality checks', [
        ('quality.enabled', dict(action=argparse.BooleanOptionalAction, default=True,
            help='issue_first requires quality review')),
        ('quality.post_review_enabled', dict(action=argparse.BooleanOptionalAction, default=None,
            help='Disabled by default unless explicitly enabled')),
        ('quality.refinement_check_enabled', dict(action=argparse.BooleanOptionalAction, default=False,
            help='Enable refinement review between revision validation and pre-review. Disabled by default')),
        ('quality.max_repairs', dict(type=nonnegative, default=1,
            help='Maximum pre-review repairs per chain (Q). Zero disables these repairs while preserving C')),
        ('quality.max_post_review_repairs', dict(type=nonnegative, default=1,
            help='Maximum post-review repairs per chain (R), independent of Q. Defaults to 1. Zero disables repairs. The final repair uses the new calibration decision')),
        ('quality.reviewer_model', dict(help='Optional reviewer model ID. Inherit other teacher settings')),
        ('quality.reviewer_endpoint', dict(help='Optional reviewer endpoint. Inherit other teacher settings')),
        ('quality.reviewer_api_mode', dict(choices=['chat_completions','responses'])),
        ('quality.reviewer_credential_env', dict(help='Remote environment variable name holding the reviewer credential')),
        ('quality.reviewer_thinking', dict(action=argparse.BooleanOptionalAction, default=None,
            help='Explicit reviewer Chat thinking setting, applied only to review episodes')),
        ('quality.reviewer_sampling', dict(help='Independent JSON sampling options, or null to clear the inherited teacher settings')),
        ('quality.reviewer_reasoning_effort', dict(choices=['none','minimal','low','medium','high','xhigh','max'],
            help='Reasoning effort for pre-review, post-review and refinement checks. Defaults to teacher effort. Quality repair uses the teacher setting')),
        *[('quality.reviewer_' + name, dict(type=nonnegative,
            help='Independent reviewer budget. Use 0 to remove the inherited limit or omit to inherit the teacher limit'))
            for name in ['max_tokens','max_total_tokens','max_turns','max_context_tokens']],
        *[('quality.reviewer_' + name, dict(type=positive, help='Reviewer timeout in seconds, defaulting to the teacher timeout'))
            for name in ['timeout_seconds','max_time_seconds']],
        ('prompts.quality_pre_review', dict(type=Path, default=None,
            help='Override issue-first-quality-pre-review.json')),
        ('prompts.quality_post_review', dict(type=Path, default=None,
            help='Override issue-first-quality-post-review.json when post-review is enabled')),
        ('prompts.quality_refinement_check', dict(type=Path, default=None,
            help='Override issue-first-quality-refinement-check.json when refinement checking is enabled')),
    ])
    group('Calibration budgets', [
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
    group('Services and Ray', [
        ('solver.manifest', dict(type=Path,
            help='Local JSON manifest for an optional resident solver. Pin its absolute path and SHA-256; the batch leaves external engines running')),
        ('services.generator_url', dict(required=True)), ('services.solver_url', dict(required=True)),
        ('services.grader_url', dict(required=True)), ('ray.router_url', dict(required=True)),
        ('ray.address', dict(default='127.0.0.1:6379')),
        ('ray.control_node', dict(default='127.0.0.1')),
        ('ray.solver_nodes', dict(nargs='+', default=['127.0.0.1'])),
        ('ray.resource_name', dict(default='taskpilot_rollout')),
        ('ray.actor_cpus', dict(type=float, default=1.0)),
        ('rollout.max_concurrency', dict(type=positive, help='Maximum concurrency, defaulting to W times N. CPU reservations are configured separately')),
        ('rollout.cpus', dict(type=positive, default=2)), ('rollout.memory_mib', dict(type=positive, default=4096)),
        ('vllm.engines_per_node', dict(type=positive, default=8)),
        ('vllm.tensor_parallel_size', dict(type=positive, default=1,
            help='GPUs per engine. TP greater than 1 uses single-node multiprocessing')),
        ('vllm.gpu_memory_utilization', dict(type=float, default=.9)),
        ('vllm.max_num_batched_tokens', dict(type=positive, default=32768)),
        ('vllm.seed', dict(type=nonnegative, default=42)),
    ])
    group('Startup ramp', [
        ('ramp.initial', dict(type=positive, default=30)), ('ramp.tick_seconds', dict(type=positive, default=300)),
        ('ramp.batch', dict(type=positive, default=1)), ('ramp.batch_seconds', dict(type=float, default=5)),
        ('ramp.step', dict(type=positive, default=30)), ('ramp.slow_step', dict(type=positive, default=10)),
    ])
    p.add_argument('--dry-run', action='store_true', help='Validate local arguments and print the effective config without writing directories or contacting services or Ray')
    return p


def build_config(args):
    a = vars(args)
    get = a.__getitem__
    if get('data_pipeline.mode') != 'issue_first':
        raise ValueError('New runs require data_pipeline.mode=issue_first')
    refine_enabled = get('refinement.enabled')
    post_review = get('quality.post_review_enabled')
    if post_review is None:
        post_review = False
    for stage, enabled in (('post_review', post_review), ('refinement_check',
            get('quality.enabled') and get('quality.refinement_check_enabled'))):
        if stage == 'refinement_check' and not refine_enabled:
            continue
        if not enabled and get('prompts.quality_' + stage) is not None:
            raise ValueError('Explicit quality prompt override requires enabling ' + stage)
    root = get('run.dir').expanduser().absolute()
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', root.name) or root.name in {'shared','source'}:
        raise ValueError('Run directory must have a valid, nonreserved experiment name')
    if get('teacher.reasoning_summary') and not get('teacher.reasoning_effort'):
        raise ValueError('reasoning_summary requires reasoning_effort')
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
        prompts={key: artifact(get('prompts.quality_' + key) or PROMPT_ROOT / (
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
            **({'prompt': artifact(get('refinement.prompt') or PROMPT_ROOT/'issue-first-refine.json')}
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
    config['data_pipeline'] = dict(schema_version=1, mode='issue_first',
        prompts={role: artifact(get('data_pipeline.prompts.' + role) or
            PROMPT_ROOT / ('issue-rewrite.json' if role == 'rewrite' else 'issue-first-' + role + '.json'))
            for role in ('issue', 'rewrite', 'tests', 'gold')})
    if get('solver_feedback.enabled'):
        tokenizer = get('solver_feedback.tokenizer_path')
        config['solver_feedback'] = dict(enabled=True,
            **{name: get('solver_feedback.' + name) for name in ('pool_per_band', 'display_per_band',
                'refresh_seconds', 'max_replacements_per_band', 'token_budget', 'seed')})
        if tokenizer is not None:
            config['solver_feedback']['tokenizer_path'] = str(tokenizer.resolve())
    else:
        config['solver_feedback'] = dict(enabled=False)
    if get('solver.manifest') is not None:
        if not get('solver.manifest').is_file():
            raise ValueError('solver.manifest must be a local regular JSON file')
        config['runtime']['external_solver'] = artifact(get('solver.manifest'))
    # Bind the complete source snapshot by path without scanning files or checking the development checkout.
    if get('run.source_snapshot') is not None:
        source = get('run.source_snapshot').resolve(strict=True)
        metadata = json.loads((source / 'source-build.json').read_text())
        components = metadata['components']
        if metadata['snapshot_id'] != source.name or not isinstance(components, list):
            raise ValueError('Invalid source snapshot identity')
        for name in components:
            if not isinstance(name, str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', name) or not (source / name).is_dir():
                raise ValueError(f'Invalid source snapshot component: {name}')
        if Path(__file__).resolve().parents[1] not in [(source / name).resolve() for name in components]:
            raise ValueError('TaskPilot must run from the specified source snapshot')
        config['source_ref'] = dict(path=str(source), snapshot_id=source.name)
    validate_document('run-config', config)
    router = urlsplit(config['execution']['solver_endpoint'])
    if router.scheme != 'http' or router.hostname != get('ray.control_node') or router.port is None or router.path not in ('','/','/v1','/v1/'):
        raise ValueError('router_url requires the control node HTTP address, an explicit port and an optional /v1 path')
    if not get('ray.control_node').strip():
        raise ValueError('Control node must not be empty')
    if not get('ray.address').strip() or not get('ray.resource_name').strip():
        raise ValueError('Ray address and resource name must not be empty')
    check_run_inputs(config)
    return root, config


async def execute(config, root):
    from taskpilot.generation.round import run
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    def request_stop():
        logging.getLogger(__name__).warning('Stop requested. Closing admission and draining active chains')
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
            raise ValueError('Create logs/ and pipeline/candidates/ in the run directory before launch')
        from taskpilot.calibration import save
        save(root/'config.json', config, exclusive=True)
        logging.basicConfig(level=vars(args)['run.log_level'], format='%(asctime)s %(levelname)s %(name)s %(message)s',
            handlers=[logging.StreamHandler(), logging.FileHandler(root/'logs/driver.log')], force=True)
        result = asyncio.run(execute(config, root))
        logging.info('Round finished: target_met=%s selected=%s', result['target_met'], len(result['selected']))
        return 0 if result['target_met'] else 3
    except (OSError, ValueError) as exc:
        p.exit(2, str(exc)+'\n')


if __name__ == '__main__':
    raise SystemExit(main())
