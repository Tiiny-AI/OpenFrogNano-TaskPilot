"""Tests-only prompt matrix with independently bounded generation and grading."""
import argparse
import asyncio
import hashlib
import json
import random
from pathlib import Path
import shutil
import signal
import time
import uuid

from taskpilot.adapters.teacher_hermes import send
from taskpilot.async_io import run_blocking
from taskpilot.generation.data_pipeline import archive_submission, exported_files
from taskpilot.generation.final import exported_result
from . import runner
from .environments import digest
from .resources import DockerResources, save
from .test_suite import (freeze_candidates, import_suite, read, reference, reuse_suite,
                         seal, verify)
from . import test_evaluation as evaluation
from .test_report import render


def config_file(path, generate_only=False):
    data = read(path)
    dispatch_seed = data.pop('dispatch_seed', None)
    if dispatch_seed is not None and (type(dispatch_seed) is not int or dispatch_seed < 0):
        raise ValueError('dispatch_seed must be a nonnegative integer or null')
    grading = data.pop('evaluation', {})
    if set(grading) - {'endpoint', 'concurrency', 'execution', 'wait_timeout_seconds', 'resource_root'}:
        raise ValueError('Unknown evaluation setting')
    grading = dict(endpoint=None, concurrency=64, execution=dict(timeout_s=300, cpus=2, memory_mb=4096),
        wait_timeout_seconds=1800, resource_root=None) | grading
    if set(grading['execution']) != {'timeout_s', 'cpus', 'memory_mb'}:
        raise ValueError('evaluation.execution needs timeout_s, cpus, memory_mb')
    for value in [grading['concurrency'], grading['wait_timeout_seconds'], *grading['execution'].values()]:
        if type(value) is not int or value <= 0:
            raise ValueError('Evaluation budgets and concurrency must be positive integers')
    if not generate_only and (not isinstance(grading['endpoint'], str)
            or not grading['endpoint'].startswith(('http://', 'https://'))):
        raise ValueError('Provide evaluation.endpoint or use --generate-only')
    data.setdefault('max_concurrency', 32)
    data.setdefault('image_prepare_concurrency', 32)
    cfg = runner.service_config(data)
    cfg.update(evaluation=grading, generate_only=generate_only, dispatch_seed=dispatch_seed)
    return cfg


def prepare(args):
    cfg = config_file(args.config, args.generate_only)
    source = args.evaluate_from or args.suite_from
    if args.evaluate_from and (args.prompts or args.generate_only):
        raise ValueError('evaluate-from cannot generate tests or take prompts')
    if source and (args.task_count is not None or args.task_ids or args.sampling_seed is not None):
        raise ValueError('Frozen suites cannot be combined with sampling options')
    paths, ids = runner.load_prompts(args.prompts) if not args.evaluate_from else ([], [])
    root = Path(args.output).resolve()
    if ':' in str(root):
        raise ValueError('Output mount path cannot contain a colon')
    root.mkdir(parents=True, exist_ok=False)
    anchor = Path(cfg['evaluation']['resource_root'] or root).resolve(strict=True)
    if not root.is_relative_to(anchor) or not anchor.is_dir():
        raise ValueError('evaluation.resource_root must contain the experiment output')
    cfg['evaluation']['resource_root'] = str(anchor)
    suite = (reuse_suite(root, source) if source else import_suite(root, args.source_run,
        args.task_count if args.task_count is not None else (None if args.task_ids else 20),
        args.sampling_seed if args.sampling_seed is not None else 42, args.task_ids))
    freeze_candidates(root, suite, args.candidates)
    cfg.update(experiment_id='tt-' + uuid.uuid4().hex[:20], output=str(root), mode='test_prompts',
        evaluate_from=str(Path(args.evaluate_from).resolve()) if args.evaluate_from else None,
        prompts=[], samples=[], implementation={p.name: digest(p.read_bytes())
            for p in sorted(Path(__file__).parent.glob('*.py'))})
    if args.evaluate_from:
        previous = Path(args.evaluate_from).resolve(strict=True)
        old = read(previous / 'config.json')
        if read(previous / 'lifecycle.json')['status'] in {'running', 'prepared'}:
            raise ValueError('evaluate-from requires a finished generation experiment')
        cfg['prompts'] = old['prompts']
        shutil.copytree(previous / 'prompts', root / 'prompts')
        cfg['samples'] = old['samples']
        for sample in cfg['samples']:
            src = previous / 'samples' / sample['sample_id']
            dest = root / 'samples' / sample['sample_id']
            result = read(src / 'result.json')
            save(dest / 'result.json', dict(result, reused_from=str(src)))
            if result['status'] == 'success':
                for name, sha in result['artifact_sha256'].items():
                    raw = (src / name).read_bytes()
                    if digest(raw) != sha:
                        raise ValueError('Generated artifact changed: ' + str(src / name))
                    (dest / name).write_bytes(raw)
    else:
        cfg['prompts'] = runner.freeze_prompts(root, 'prompts', paths, ids)
        order = list(ids)
        if cfg['dispatch_seed'] is not None:
            random.Random(cfg['dispatch_seed']).shuffle(order)
        for index, task in enumerate(suite['tasks']):
            offset = index % len(order) if cfg['dispatch_seed'] is not None else 0
            task_order = order[offset:] + order[:offset]
            for repeat in range(1, cfg['repeats'] + 1):
                for pid in task_order:
                    sid = f'{task["id"]}/{pid}/r{repeat:02d}'
                    sample = dict(sample_id=sid, environment_id=task['id'], source_task_id=task['task_id'],
                        prompt_id=pid, repeat=repeat,
                        task_id=cfg['experiment_id'] + '-' + hashlib.sha256(sid.encode()).hexdigest()[:16])
                    cfg['samples'].append(sample)
                    folder = root / 'environments' / task['id']
                    statement = (folder / 'problem_statement.md').read_bytes()
                    binding = read(folder / 'issue.json')
                    runner.build_request(root, cfg, sample, role='tests',
                        documents={'issue.json': binding, 'problem_statement.md': statement},
                        context=dict(binding=binding, problem_statement=statement.decode('utf-8'),
                                     statement_sha256=digest(statement)))
    save(root / 'config.json', cfg)
    # A dedicated parent root lets one experimental grader serve many iterations.
    save(root / 'grader-resource-root.json', dict(resource_roots=[str(anchor)],
        note='Configure this root on the evaluation service; all references are relative to it.'))
    seal(root)
    render(root)
    return root, cfg


async def generate(root, cfg, sample, transport):
    folder = root / 'samples' / sample['sample_id']
    row = dict(sample, status='failed', elapsed_seconds=0)
    started = time.monotonic()
    spec = read(folder / 'submission-spec.json')
    save(folder / 'dispatched.json', dict(task_id=sample['task_id'], started_at=time.time()))
    try:
        response = await transport(cfg, read(folder / 'request.json'), sample['task_id'])
        save(folder / 'trace.json', response)
        entries = response.get('results') or []
        if len(entries) == 1 and entries[0].get('task_id') == sample['task_id']:
            archive_submission(folder, entries[0].get('metadata') or {}, spec)
        result = exported_result(response, sample['task_id'], submission=spec)
        files = exported_files(result['metadata'], submission=spec)
        save(folder / 'receipt.json', result['metadata']['artifact_submission'])
        for name, raw in files.items():
            (folder / name).write_bytes(raw)
        metadata = json.loads(files['tests.json'])
        decision = metadata['issue_assessment']['decision']
        if decision == 'accept' and (not metadata['hidden_test_files'] or not files.get('hidden-tests.patch')):
            raise ValueError('Accepted issue requires nonempty test patch and hidden files')
        row.update(status='success' if decision == 'accept' else 'issue_rejected',
            issue_assessment=metadata['issue_assessment'], hidden_test_files=metadata['hidden_test_files'],
            artifact_sha256={n: digest(v) for n, v in files.items()},
            model_calls=result.get('api_calls', (result.get('metadata') or {}).get('api_calls')))
    except Exception as exc:
        row.update(error=str(exc), error_type=type(exc).__name__)
        if not (folder / 'trace.json').exists():
            row['status'] = 'remote_state_unknown'
    row['elapsed_seconds'] = time.monotonic() - started
    save(folder / 'result.json', row)
    return row


def variants(root, sample):
    gold = root / 'evaluation-inputs' / sample['environment_id'] / 'gold.patch'
    return [dict(id='baseline', label='baseline', reason='Unmodified BASE'),
            dict(id='gold', label='reference', reason='Frozen reference, subject to review', **reference(root, gold))] + [
        row for row in read(root / 'evaluation-inputs/candidates.json') if row['task_id'] == sample['source_task_id']]


async def run(root, cfg, *, transport=send, resources=None, evaluator=evaluation.execute, stop_event=None):
    resources = resources or DockerResources(root / 'resources', cfg['docker_host'],
        backend_endpoint=cfg['generation']['hermes_endpoint'])
    resources.register([] if cfg['evaluate_from'] else [s['task_id'] for s in cfg['samples']])
    state = read(root / 'lifecycle.json')
    state.update(status='running', started_at=time.time())
    save(root / 'lifecycle.json', state)
    stop = stop_event or asyncio.Event()
    signals = []
    if stop_event is None:
        for sig in (signal.SIGINT, signal.SIGTERM):
            asyncio.get_running_loop().add_signal_handler(sig, stop.set)
            signals.append(sig)
    gen_queue, eval_queue = asyncio.Queue(), asyncio.Queue()
    uncertain, uncertain_evaluations, errors = [], [], []
    results, eval_results = {}, {}
    eval_items = {s['sample_id']: variants(root, s) for s in cfg['samples']}
    last_report = time.monotonic()

    def record(row, phase):
        nonlocal last_report
        sid = row['sample_id']
        if phase == 'generation':
            results[sid] = row
            save(root / 'samples' / sid / 'result.json', row)
        else:
            eval_results[(sid, row['id'])] = row
            save(root / 'evaluations' / sid / row['id'] / 'result.json', row)
        with (root / (phase + '-results.jsonl')).open('a') as stream:
            stream.write(json.dumps(row, ensure_ascii=False) + '\n')
        # Rebuilding a 500-sample HTML matrix on every result stalls admission.
        # Raw results remain immediate; the derived report is refreshed in batches.
        if time.monotonic() - last_report >= 10:
            render(root)
            last_report = time.monotonic()
        print(f'{phase} {sid}' + (f'/{row["id"]}' if phase != 'generation' else '') + f': {row["status"]}', flush=True)

    async def gen_worker():
        while (sample := await gen_queue.get()) is not None:
            if stop.is_set():
                continue
            row = (read(root / 'samples' / sample['sample_id'] / 'result.json') if cfg['evaluate_from']
                   else await generate(root, cfg, sample, transport))
            record(row, 'generation')
            if row['status'] == 'remote_state_unknown':
                uncertain.append(sample['task_id'])
                stop.set()
            if row['status'] == 'success' and not cfg['generate_only'] and not stop.is_set():
                for variant in eval_items[sample['sample_id']]:
                    eval_queue.put_nowait((sample, variant))

    async def eval_worker():
        while (item := await eval_queue.get()) is not None:
            if stop.is_set():
                continue
            sample, variant = item
            row = await run_blocking(evaluator, root, cfg, sample, variant)
            record(row, 'evaluation')
            if row['status'] == 'remote_state_unknown':
                uncertain_evaluations.append(dict(sample_id=sample['sample_id'], variant=variant['id']))
                stop.set()

    groups = {}
    images = {t['id']: t['image_ref'] for t in read(root / 'suite.json')['tasks']}
    for sample in cfg['samples']:
        groups.setdefault(images[sample['environment_id']], []).append(sample)
    pending = iter(groups)

    async def prepare_worker():
        while not stop.is_set():
            ref = next(pending, None)
            if ref is None:
                return
            outcome = await run_blocking(resources.prepare_image, ref, should_stop=stop.is_set)
            if outcome['status'] == 'ready':
                for sample in groups[ref]:
                    gen_queue.put_nowait(sample)
            elif outcome['status'] == 'failed':
                for sample in groups[ref]:
                    record(dict(sample, status='environment_failed', error=outcome.get('error')), 'generation')

    generators = [asyncio.create_task(gen_worker()) for _ in range(min(cfg['max_concurrency'], len(cfg['samples'])))]
    graders = [asyncio.create_task(eval_worker()) for _ in range(
        0 if cfg['generate_only'] else min(cfg['evaluation']['concurrency'], sum(map(len, eval_items.values()))))]
    try:
        # Replay uses grader-side images; no model-side Docker operations needed.
        if cfg['evaluate_from']:
            for sample in cfg['samples']:
                gen_queue.put_nowait(sample)
        else:
            await run_blocking(resources.begin_prepare, list(groups))
            prepared = await asyncio.gather(*(prepare_worker() for _ in range(
                min(cfg['image_prepare_concurrency'], len(groups)))), return_exceptions=True)
            errors.extend(str(e) for e in prepared if isinstance(e, BaseException))
    except Exception as exc:
        errors.append(str(exc))
    finally:
        for _ in generators:
            gen_queue.put_nowait(None)
        finished = await asyncio.gather(*generators, return_exceptions=True)
        errors.extend(str(e) for e in finished if isinstance(e, BaseException))
        for _ in graders:
            eval_queue.put_nowait(None)
        finished = await asyncio.gather(*graders, return_exceptions=True)
        errors.extend(str(e) for e in finished if isinstance(e, BaseException))
        for sample in cfg['samples']:
            sid = sample['sample_id']
            if sid not in results:
                dispatched = (root / 'samples' / sid / 'dispatched.json').exists()
                if dispatched:
                    uncertain.append(sample['task_id'])
                record(dict(sample, status='remote_state_unknown' if dispatched else 'not_dispatched'), 'generation')
            if not cfg['generate_only']:
                for variant in eval_items[sid]:
                    if (sid, variant['id']) not in eval_results:
                        dispatched = (root / 'evaluations' / sid / variant['id'] / 'dispatched.json').exists()
                        if dispatched:
                            uncertain_evaluations.append(dict(sample_id=sid, variant=variant['id']))
                        record(dict(variant, sample_id=sid, tests=[],
                            status='remote_state_unknown' if dispatched else 'not_dispatched'), 'evaluation')
        try:
            cleanup = (dict(complete=True) if cfg['evaluate_from'] else await run_blocking(resources.cleanup,
                cleanup_images=False, uncertain_tasks=uncertain))
        except Exception as exc:
            cleanup = dict(complete=False, error=str(exc))
        for sig in signals:
            asyncio.get_running_loop().remove_signal_handler(sig)
        status = ('interrupted' if stop.is_set() and not (uncertain or uncertain_evaluations) else
            'failed' if errors or uncertain or uncertain_evaluations else
            'complete_with_failures' if any(r['status'] != 'success' for r in results.values()) or
            any(r['status'] != 'complete' for r in eval_results.values()) else 'complete')
        if not cleanup['complete'] and status == 'complete':
            status = 'cleanup_incomplete'
        state.update(status=status, finished_at=time.time(), errors=errors, cleanup=cleanup,
            uncertain_tasks=uncertain, uncertain_evaluations=uncertain_evaluations)
        save(root / 'lifecycle.json', state)
        render(root)
    return 0 if status == 'complete' else 1


def main(argv=None):
    parser = argparse.ArgumentParser(description='Fixed issues × test-author prompts; BASE/gold and optional patch replay.')
    source = parser.add_mutually_exclusive_group()
    source.add_argument('--source-run', help='TaskPilot run with pipeline/selected pointers')
    source.add_argument('--suite-from', help='Reuse an entire frozen tests-prompt suite')
    source.add_argument('--evaluate-from', help='Reuse generated tests; no model requests')
    parser.add_argument('--task-count', type=int)
    parser.add_argument('--task-ids', nargs='+')
    parser.add_argument('--sampling-seed', type=int)
    parser.add_argument('--prompts', '--tests-prompts', nargs='+', help='NAME=PATH variants')
    parser.add_argument('--candidates', help='JSON array of labeled implementation patch references')
    parser.add_argument('--config')
    parser.add_argument('--output')
    parser.add_argument('--generate-only', action='store_true')
    parser.add_argument('--prepare-only', action='store_true')
    action = parser.add_mutually_exclusive_group()
    action.add_argument('--run-prepared')
    action.add_argument('--report')
    args = parser.parse_args(argv)
    try:
        if args.run_prepared or args.report:
            if any((args.source_run, args.suite_from, args.evaluate_from, args.task_count is not None,
                    args.task_ids, args.sampling_seed is not None, args.prompts, args.candidates, args.config,
                    args.output, args.generate_only, args.prepare_only)):
                parser.error('Existing-output actions cannot be combined with new-experiment settings')
            root = Path(args.run_prepared or args.report).resolve(strict=True)
            if args.report:
                verify(root)
                render(root)
                return 0
            cfg = read(root / 'config.json')
        else:
            if not (args.config and args.output and (args.source_run or args.suite_from or args.evaluate_from)
                    and (args.prompts or args.evaluate_from)):
                parser.error('Require source-run/suite-from, prompts, config, output; or evaluate-from, config, output')
            root, cfg = prepare(args)
            print('Prepared ' + str(root), flush=True)
            if args.prepare_only:
                return 0
        with runner.experiment_lock(root):
            verify(root, prepared=True)
            return asyncio.run(run(root, cfg))
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        print('tests-prompt-test: ' + str(exc), flush=True)
        return 1
