"""Author each draft once, then fan out fresh-context rewrites across a prompt matrix."""
import argparse
from contextlib import contextmanager
import asyncio
import hashlib
import fcntl
import json
from pathlib import Path
import random
import re
import signal
import sys
import time
import uuid

from taskpilot.adapters.teacher_hermes import author_parameters, export_request, payload, send
from taskpilot.async_io import run_blocking
from taskpilot.generation.data_pipeline import archive_submission, exported_files, snapshot, submission_spec
from taskpilot.generation.final import exported_result
from taskpilot.model_config import normalize, validate
from .environments import digest, reuse, select
from .report import render
from .resources import DockerResources, save
from taskpilot.generation import issue_rewrite as rewrite


def prompt_file(path, *, rewriting=False):
    path = Path(path).resolve(strict=True)
    raw = path.read_bytes()
    if path.suffix == '.txt':
        text = raw.decode('utf-8')
        version, text = text.split('SYSTEM PROMPT\n\n', 1)
        system, user = text.split('\n\nUSER TEMPLATE\n\n', 1)
        prompt = dict(prompt_version=version.split('PROMPT VERSION\n', 1)[1].strip(),
            system=system.strip(), user_template=user.strip())
    else:
        prompt = json.loads(raw)
    if (not isinstance(prompt, dict) or set(prompt) != {'prompt_version', 'system', 'user_template'}
            or any(not isinstance(x, str) or not x.strip() for x in prompt.values())
            or prompt['user_template'] != ('{{PROBLEM_STATEMENT}}' if rewriting else '{{PIPELINE_CONTEXT_JSON}}')):
        raise ValueError('Invalid rewrite prompt' if rewriting else 'Expected issue-first prompt JSON or matching TXT: ' + str(path))
    return path, raw, prompt


def load_prompts(items, *, rewriting=False):
    paths, ids = [], []
    for item in items:
        label, separator, path = item.partition('=')
        loaded = prompt_file(path if separator else item, rewriting=rewriting)
        paths.append(loaded)
        ids.append(label if separator else loaded[0].stem)
    if len(set(ids)) != len(ids) or any(not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,79}', p) for p in ids):
        raise ValueError('Prompts need unique safe IDs; use NAME=PATH for files with the same name')
    return paths, ids


def freeze_prompts(root, directory, paths, ids):
    entries = []
    for pid, (path, raw, prompt) in zip(ids, paths):
        dest = root / directory
        dest.mkdir(exist_ok=True)
        (dest / (pid + '.source' + path.suffix)).write_bytes(raw)
        save(dest / (pid + '.json'), prompt)
        entries.append(dict(id=pid, source=str(path), source_sha256=digest(raw),
            sha256=digest((dest / (pid + '.json')).read_bytes())))
    return entries


def service_config(path):
    data = dict(path) if isinstance(path, dict) else json.loads(Path(path).read_text())
    unknown = set(data) - {'generation', 'author_environment', 'docker_host', 'repeats',
        'max_concurrency', 'image_prepare_concurrency', 'cleanup_new_images', 'environment_check',
        'rewrite', 'rewrite_concurrency'}
    if unknown:
        raise ValueError('Unknown service config keys: ' + ', '.join(sorted(unknown)))
    if data.get('environment_check', False) is not False:
        raise ValueError('Issue-only tests do not run environment checks')
    allowed_generation = {'endpoint', 'request_model', 'model_name', 'deployment_version', 'api_mode',
        'credential_env', 'hermes_endpoint', 'reasoning', 'sampling', 'thinking', 'max_turns',
        'max_tokens', 'max_total_tokens', 'max_context_tokens', 'max_time_seconds', 'timeout_seconds'}
    if set(data['generation']) - allowed_generation:
        raise ValueError('Unknown generation fields; credentials must use credential_env')
    gen = dict(max_turns=None, max_tokens=None, max_total_tokens=None,
        max_context_tokens=200000, max_time_seconds=1800, timeout_seconds=1200)
    gen.update(data['generation'])
    gen = normalize(gen)
    validate(gen)
    from taskpilot.model_config import base_url
    base_url(gen['hermes_endpoint'], 'chat_completions')
    gen['hermes_endpoint'] = gen['hermes_endpoint'].rstrip('/')
    author = dict(allowed_implementation_roots=['*'], allowed_categories=['bug_fix', 'feature_request'],
        allowed_new_hidden_test_pattern='test_taskpilot_*.py', cpus=2, memory_mib=4096,
        command_timeout_seconds=60, tool_timeout_seconds=120)
    if set(data.get('author_environment', {})) - set(author):
        raise ValueError('Unknown author_environment fields')
    author.update(data.get('author_environment', {}))
    for label, value in [('cpus', author['cpus']), ('memory_mib', author['memory_mib']),
                         ('command_timeout_seconds', author['command_timeout_seconds']),
                         ('tool_timeout_seconds', author['tool_timeout_seconds']), ('repeats', data.get('repeats', 1)),
                         ('max_concurrency', data.get('max_concurrency', 10)),
                         ('rewrite_concurrency', data.get('rewrite_concurrency', data.get('max_concurrency', 10))),
                         ('image_prepare_concurrency', data.get('image_prepare_concurrency', 16)),
                         ('max_time_seconds', gen['max_time_seconds']),
                         ('timeout_seconds', gen['timeout_seconds'])]:
        if type(value) is not int or value <= 0:
            raise ValueError(label + ' must be a positive integer')
    if type(data.get('cleanup_new_images', False)) is not bool:
        raise ValueError('cleanup_new_images must be boolean')
    return dict(generation=gen, author_environment=author,
        docker_host=data.get('docker_host'), repeats=data.get('repeats', 1),
        max_concurrency=data.get('max_concurrency', 10), environment_check=False,
        image_prepare_concurrency=data.get('image_prepare_concurrency', 16),
        cleanup_new_images=data.get('cleanup_new_images', False),
        rewrite=rewrite.settings(gen, data.get('rewrite', {})),
        rewrite_concurrency=data.get('rewrite_concurrency', data.get('max_concurrency', 10)))


def prepare(args):
    cfg = service_config(args.config)
    paths, ids = load_prompts(args.prompts)
    rewrite_items = getattr(args, 'rewrite_prompts', None)
    if getattr(args, 'author_only', False):
        if rewrite_items:
            raise ValueError('author-only cannot be combined with rewrite-prompts')
        rewrite_paths, rewrite_ids = [], []
    else:
        default = Path(__file__).resolve().parents[3] / 'prompts/issue-rewrite.json'
        rewrite_paths, rewrite_ids = load_prompts(rewrite_items or [str(default)], rewriting=True)
    if getattr(args, 'environments_from', None):
        if args.source_run or args.environment_count is not None or args.sampling_seed is not None or args.unique_repositories:
            raise ValueError('environments-from cannot be combined with source-run or sampling options')
        rows, manifest = reuse(args.environments_from)
        seed = manifest['sampling_seed']
    else:
        if not args.source_run:
            raise ValueError('Specify source-run or environments-from')
        count = args.environment_count if args.environment_count is not None else 10
        if count <= 0:
            raise ValueError('environment-count must be positive')
        seed = args.sampling_seed if args.sampling_seed is not None else random.SystemRandom().randrange(2**63)
        rows, manifest = select(args.source_run, count, seed, unique_repositories=args.unique_repositories)
    root = Path(args.output).resolve()
    if ':' in str(root):
        raise ValueError('Output mount path cannot contain a colon')
    # No overwrite, resume or implicit launch of an existing experiment.
    root.mkdir(parents=True, exist_ok=False)
    cfg.update(experiment_id='pt-' + uuid.uuid4().hex[:20], source_run=manifest['source_run'],
        sampling_seed=seed, prompts=[], samples=[], rewrite_prompts=[], rewrite_samples=[], output=str(root),
        implementation={str(p.relative_to(Path(__file__).parents[1])): digest(p.read_bytes())
            for p in sorted(Path(__file__).parent.glob('*.py')) + [Path(rewrite.__file__)]})
    for row in rows:
        dest = root / 'environments' / row['id']
        save(dest / 'environment.json', row['environment'])
        save(dest / 'existing-tests.json', row['inventory'])
        entry = next(x for x in manifest['environments'] if x['id'] == row['id'])
        entry['frozen_environment_sha256'] = digest((dest / 'environment.json').read_bytes())
        entry['frozen_inventory_sha256'] = digest((dest / 'existing-tests.json').read_bytes())
    save(root / 'environments/manifest.json', manifest)
    cfg['prompts'] = freeze_prompts(root, 'prompts', paths, ids)
    cfg['rewrite_prompts'] = freeze_prompts(root, 'rewrite-prompts', rewrite_paths, rewrite_ids)
    # For each environment/repeat interleave all prompts; never exhaust one version first.
    for row in rows:
        for repeat in range(1, cfg['repeats'] + 1):
            for pid in ids:
                sid = f'{row["id"]}/{pid}/r{repeat:02d}'
                cfg['samples'].append(dict(sample_id=sid, environment_id=row['id'], prompt_id=pid,
                    repeat=repeat, task_id=cfg['experiment_id'] + '-' + hashlib.sha256(sid.encode()).hexdigest()[:16]))
                for rid in rewrite_ids:
                    rsid = f'{sid}/rewrites/{rid}'
                    cfg['rewrite_samples'].append(dict(sample_id=rsid, author_sample_id=sid,
                        environment_id=row['id'], prompt_id=pid, author_prompt_id=pid,
                        rewrite_prompt_id=rid, repeat=repeat,
                        task_id=cfg['experiment_id'] + '-' + hashlib.sha256(rsid.encode()).hexdigest()[:16]))
    save(root / 'config.json', cfg)
    (root / 'results.jsonl').touch()
    if rewrite_ids:
        (root / 'rewrite-results.jsonl').touch()
    # Freeze actual requests without dispatch; --prepare-only is entirely offline.
    for sample in cfg['samples']:
        build_request(root, cfg, sample)
        folder = root / 'samples' / sample['sample_id']
        sample['request_sha256'] = digest((folder / 'request.json').read_bytes())
        sample['submission_spec_sha256'] = digest((folder / 'submission-spec.json').read_bytes())
    cfg['environment_manifest_sha256'] = digest((root / 'environments/manifest.json').read_bytes())
    save(root / 'config.json', cfg)
    render(root)
    save(root / 'lifecycle.json', dict(status='prepared', prepared_at=time.time(),
        config_sha256=digest((root / 'config.json').read_bytes())))
    return root, cfg


def build_request(root, cfg, sample, *, role='issue', documents=None, context=None):
    folder = root / 'samples' / sample['sample_id']
    env_root = root / 'environments' / sample['environment_id']
    env = json.loads((env_root / 'environment.json').read_text())
    inventory = json.loads((env_root / 'existing-tests.json').read_text())
    prompt = json.loads((root / 'prompts' / (sample['prompt_id'] + '.json')).read_text())
    author = cfg['author_environment']
    base = dict(repository=env['repository'], base_commit=env['base_commit'], cwd=env['cwd'],
        test_runner=env['test_runner'],
        allowed_categories=author['allowed_categories'],
        allowed_new_hidden_test_pattern=Path(author['allowed_new_hidden_test_pattern']).name)
    # Match production issue/refine inputs; tests/gold still see the regressions.
    if role != 'issue':
        base['existing_test_ids'] = inventory['tests']
    documents = dict(documents or {}, **{'base.json': base})
    frozen = snapshot(folder / 'input', documents)
    spec = submission_spec(role, dict(existing_test_ids=inventory['tests'], collect_all_hidden_tests=True,
        allowed_categories=author['allowed_categories'], **(context or {})), input_manifest_sha256=frozen['sha256'])
    visible = dict(role=role, input_directory='/taskpilot-input', output_directory='/taskpilot-output',
        input_files=sorted(documents), base_commit=env['base_commit'])
    rendered = dict(prompt_version=prompt['prompt_version'], system=prompt['system'],
        user=prompt['user_template'].replace('{{PIPELINE_CONTEXT_JSON}}', json.dumps(visible)))
    body = payload(cfg, env, inventory, rendered, sample['task_id'], artifact_submission=spec)
    parameters = author_parameters(env, inventory, author, artifact_submission=spec)
    parameters.update(input_directory='/taskpilot-input', input_manifest_sha256=frozen['sha256'], require_readonly_mount=True)
    body['tasks'][0].update(docker_volumes=[str((folder / 'input').resolve()) + ':/taskpilot-input:ro'],
        patch_export=export_request(parameters))
    save(folder / 'prompt.json', rendered)
    save(folder / 'request.json', body)
    save(folder / 'submission-spec.json', spec)


async def run(root, cfg, *, transport=send, rewrite_transport=rewrite.send, resources=None, stop_event=None):
    resources = resources or DockerResources(root / 'resources', cfg['docker_host'],
        backend_endpoint=cfg['generation']['hermes_endpoint'])
    resources.register(s['task_id'] for s in cfg['samples'])
    stop = stop_event or asyncio.Event()
    loop = asyncio.get_running_loop()
    installed = []
    active = dict(images=0, episodes=0, rewrites=0)

    def request_stop():
        stop.set()
        print(f'Stopping new work; draining {active["images"]} image operations and '
              f'{active["episodes"]} author requests and {active["rewrites"]} rewrites.', flush=True)

    if stop_event is None:
        for sig in (signal.SIGINT, signal.SIGTERM):
            loop.add_signal_handler(sig, request_stop)
            installed.append(sig)
    results, uncertain = [], []
    errors, interrupted = [], False
    backend_failure = None
    queue = asyncio.Queue()
    rewrite_queue = asyncio.Queue()
    rewrite_results, rewrite_uncertain = [], []
    rewrite_workers = []
    children = {}
    for sample in cfg.get('rewrite_samples', []):
        children.setdefault(sample['author_sample_id'], []).append(sample)
    save(root / 'lifecycle.json', dict(status='preparing_images', started_at=time.time()))

    def record(row):
        is_rewrite = 'rewrite_prompt_id' in row
        save(root / 'samples' / row['sample_id'] / 'result.json', row)
        with (root / ('rewrite-results.jsonl' if is_rewrite else 'results.jsonl')).open('a') as stream:
            stream.write(json.dumps(row, ensure_ascii=False) + '\n')
            stream.flush()
        target = rewrite_results if is_rewrite else results
        target.append(row)
        render(root)
        expected = len(cfg.get('rewrite_samples', [])) if is_rewrite else len(cfg['samples'])
        print(f'[{len(target)}/{expected}] {row["sample_id"]}: {row["status"]}', flush=True)

    async def rewrite_worker():
        nonlocal backend_failure
        while True:
            sample = await rewrite_queue.get()
            if sample is None:
                return
            if stop.is_set():
                continue
            folder = root / 'samples' / sample['sample_id']
            row = dict(sample, status='failed', phase='rewrite', word_count=0, elapsed_seconds=0)
            started = time.monotonic()
            dispatched = False
            active['rewrites'] += 1
            try:
                original = (root / 'samples' / sample['author_sample_id'] / 'problem_statement.md').read_bytes().decode('utf-8')
                prompt = json.loads((root / 'rewrite-prompts' / (sample['rewrite_prompt_id'] + '.json')).read_text())
                body = rewrite.request(cfg['rewrite'], prompt, original)
                row.update(original_word_count=len(original.split()), source_statement_sha256=digest(original.encode()))
                save(folder / 'input.json', dict(problem_statement=original))
                save(folder / 'prompt.json', prompt)
                save(folder / 'request.json', body)
                row['request_sha256'] = digest((folder / 'request.json').read_bytes())
                save(folder / 'dispatched.json', dict(task_id=sample['task_id'], started_at=time.time()))
                dispatched = True
                response = await rewrite_transport(cfg['rewrite'], body, sample['task_id'])
                save(folder / 'response.json', response)
                statement = rewrite.statement_from(response, cfg['rewrite']['api_mode'])
                (folder / 'problem_statement.md').write_text(statement)
                row.update(status='success', word_count=len(statement.split()), model_calls=1,
                    statement_sha256=digest(statement.encode()), usage=response.get('usage'))
            except Exception as exc:
                row.update(error_type=type(exc).__name__, error=str(exc))
                if isinstance(exc, rewrite.ResponseError):
                    save(folder / 'response.json', exc.response)
                if dispatched and isinstance(exc, OSError) and not (folder / 'response.json').exists():
                    row['status'] = 'remote_state_unknown'
                    rewrite_uncertain.append(sample['task_id'])
                    if backend_failure is None:
                        backend_failure = dict(task_id=sample['task_id'], phase='rewrite', error=str(exc),
                            error_type=type(exc).__name__, observed_at=time.time())
                        errors.append('Rewrite response unavailable; admission closed: ' + str(exc))
                        save(root / 'backend-unavailable.json', backend_failure)
                    stop.set()
            finally:
                active['rewrites'] -= 1
            row['elapsed_seconds'] = time.monotonic() - started
            record(row)

    async def worker():
        nonlocal backend_failure
        while True:
            sample = await queue.get()
            if sample is None:
                return
            if stop.is_set():
                continue
            folder = root / 'samples' / sample['sample_id']
            body = json.loads((folder / 'request.json').read_text())
            spec = json.loads((folder / 'submission-spec.json').read_text())
            row = dict(sample, status='failed', word_count=0, elapsed_seconds=0)
            started = time.monotonic()
            save(folder / 'dispatched.json', dict(task_id=sample['task_id'], started_at=time.time()))
            active['episodes'] += 1
            try:
                response = await transport(cfg, body, sample['task_id'])
                save(folder / 'trace.json', response)
                entries = response.get('results') or []
                if len(entries) == 1 and entries[0].get('task_id') == sample['task_id']:
                    archive_submission(folder, entries[0].get('metadata') or {}, spec)
                result = exported_result(response, sample['task_id'], submission=spec)
                files = exported_files(result['metadata'], submission=spec)
                save(folder / 'receipt.json', result['metadata']['artifact_submission'])
                for name, raw in files.items():
                    (folder / name).write_bytes(raw)
                statement = files['problem_statement.md'].decode('utf-8')
                metadata = json.loads(files['issue.json'])
                if not statement.strip() or metadata['category'] not in cfg['author_environment']['allowed_categories']:
                    raise ValueError('Empty issue or disallowed category')
                row.update(status='success', word_count=len(statement.split()),
                    model_calls=result.get('api_calls', (result.get('metadata') or {}).get('api_calls')))
            except Exception as exc:
                row.update(error_type=type(exc).__name__, error=str(exc))
                # No response means the backend may still be active; never infer cancellation.
                if not (folder / 'trace.json').exists():
                    uncertain.append(sample['task_id'])
                    row['status'] = 'remote_state_unknown'
                    # Close admission immediately; never spend the remaining
                    # matrix on a missing backend or replay uncertain requests.
                    if backend_failure is None:
                        backend_failure = dict(task_id=sample['task_id'],
                            error_type=type(exc).__name__, error=str(exc), observed_at=time.time())
                        errors.append('Backend response unavailable; admission closed: ' + str(exc))
                        save(root / 'backend-unavailable.json', backend_failure)
                        print('Backend response unavailable; stopping new work and draining in-flight requests.', flush=True)
                    stop.set()
            finally:
                active['episodes'] -= 1
            row['elapsed_seconds'] = time.monotonic() - started
            record(row)
            if row['status'] == 'success' and not stop.is_set():
                for child in children.get(sample['sample_id'], []):
                    rewrite_queue.put_nowait(child)

    try:
        environments = json.loads((root / 'environments/manifest.json').read_text())['environments']
        env_images = {env['id']: env['image_ref'] for env in environments}
        grouped = {}
        for sample in cfg['samples']:
            grouped.setdefault(env_images[sample['environment_id']], []).append(sample)
        # Same image is prepared once. Cached/fast environments can start authoring
        # while other images are still being pulled; failures stay environment-local.
        await run_blocking(resources.begin_prepare, list(grouped))
        pending_images = iter(grouped)

        async def prepare_worker():
            while not stop.is_set():
                ref = next(pending_images, None)
                if ref is None:
                    return
                active['images'] += 1
                try:
                    outcome = await run_blocking(resources.prepare_image, ref, should_stop=stop.is_set)
                except Exception as exc:
                    outcome = dict(status='failed', error=str(exc), error_type=type(exc).__name__)
                finally:
                    active['images'] -= 1
                print(f'Image {outcome["status"]}: {ref}', flush=True)
                if outcome['status'] == 'ready':
                    if not stop.is_set():
                        for sample in grouped[ref]:
                            queue.put_nowait(sample)
                elif outcome['status'] == 'failed':
                    for sample in grouped[ref]:
                        record(dict(sample, status='environment_failed', word_count=0, elapsed_seconds=0,
                            error=outcome['error'], error_type=outcome.get('error_type'), phase='image_preparation'))

        save(root / 'lifecycle.json', dict(status='running', started_at=time.time()))
        rewrite_workers = [asyncio.create_task(rewrite_worker()) for _ in range(
            min(cfg.get('rewrite_concurrency', cfg['max_concurrency']), len(cfg.get('rewrite_samples', []))))]
        workers = [asyncio.create_task(worker()) for _ in range(min(cfg['max_concurrency'], len(cfg['samples'])))]
        try:
            outcomes = await asyncio.gather(*(prepare_worker() for _ in range(
                min(cfg.get('image_prepare_concurrency', 16), len(grouped)))), return_exceptions=True)
            errors.extend(str(x) for x in outcomes if isinstance(x, BaseException))
        finally:
            # Already-dispatched image/model operations finish before cleanup.
            for _ in workers:
                queue.put_nowait(None)
            outcomes = await asyncio.gather(*workers, return_exceptions=True)
        errors.extend(str(x) for x in outcomes if isinstance(x, BaseException))
    except Exception as exc:
        errors.append(str(exc))
    finally:
        # Authors finish before closing the fan-out queue. Rewrites may already
        # be running while other repositories are still being investigated.
        for _ in rewrite_workers:
            rewrite_queue.put_nowait(None)
        outcomes = await asyncio.gather(*rewrite_workers, return_exceptions=True)
        errors.extend(str(x) for x in outcomes if isinstance(x, BaseException))
        interrupted = stop.is_set() and backend_failure is None
        completed = {r['sample_id'] for r in results}
        for sample in cfg['samples']:
            if sample['sample_id'] not in completed:
                dispatched = (root / 'samples' / sample['sample_id'] / 'dispatched.json').exists()
                if dispatched:
                    uncertain.append(sample['task_id'])
                record(dict(sample, status='remote_state_unknown' if dispatched else 'not_dispatched',
                    elapsed_seconds=0, word_count=0, error='Worker failed after dispatch' if dispatched else
                    'Backend unavailable; admission closed' if backend_failure else
                    'Interrupted before dispatch' if interrupted else 'Preparation or worker failed before dispatch'))
        authors = {r['sample_id']: r for r in results}
        completed_rewrites = {r['sample_id'] for r in rewrite_results}
        for sample in cfg.get('rewrite_samples', []):
            if sample['sample_id'] in completed_rewrites:
                continue
            folder = root / 'samples' / sample['sample_id']
            dispatched = (folder / 'dispatched.json').exists()
            author_status = authors[sample['author_sample_id']]['status']
            if dispatched:
                rewrite_uncertain.append(sample['task_id'])
            status = ('remote_state_unknown' if dispatched else
                'author_failed' if author_status not in {'success', 'not_dispatched'} else 'not_dispatched')
            record(dict(sample, status=status, phase='rewrite', author_status=author_status,
                word_count=0, elapsed_seconds=0,
                error='Rewrite worker failed after dispatch' if dispatched else
                'Author did not produce a valid issue' if author_status != 'success' else
                'Rewrite admission closed before dispatch'))
        try:
            cleanup = await run_blocking(resources.cleanup, cleanup_images=cfg['cleanup_new_images'], uncertain_tasks=uncertain)
        except Exception as exc:
            cleanup = dict(complete=False, errors=[str(exc)], uncertain_tasks=uncertain)
            save(root / 'resources/cleanup.json', cleanup)
        for sig in installed:
            loop.remove_signal_handler(sig)
        status = 'interrupted' if interrupted else ('failed' if errors or
            any(r['status'] != 'success' for r in results + rewrite_results) else 'complete')
        if not cleanup['complete'] and status == 'complete':
            status = 'cleanup_incomplete'
        save(root / 'lifecycle.json', dict(status=status, finished_at=time.time(), errors=errors,
            cleanup_complete=cleanup['complete'], uncertain_tasks=uncertain,
            uncertain_rewrite_requests=rewrite_uncertain))
        render(root)
    return 0 if status == 'complete' else (130 if interrupted else 1)


@contextmanager
def experiment_lock(root):
    with (root / 'execution.lock').open('a') as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError('Experiment is already running') from exc
        yield


def verify_prepared(root, cfg):
    lifecycle = json.loads((root / 'lifecycle.json').read_text())
    if lifecycle['status'] != 'prepared':
        raise ValueError('Only a never-launched prepared experiment can start; create a new output')
    if lifecycle['config_sha256'] != digest((root / 'config.json').read_bytes()):
        raise ValueError('Prepared config has changed')
    if cfg['output'] != str(root):
        raise ValueError('Prepared experiment moved; Docker bind paths would change')
    for prompt in cfg['prompts']:
        if digest((root / 'prompts' / (prompt['id'] + '.json')).read_bytes()) != prompt['sha256']:
            raise ValueError('Prepared prompt has changed')
    for prompt in cfg.get('rewrite_prompts', []):
        if digest((root / 'rewrite-prompts' / (prompt['id'] + '.json')).read_bytes()) != prompt['sha256']:
            raise ValueError('Prepared rewrite prompt has changed')
    if digest((root / 'environments/manifest.json').read_bytes()) != cfg['environment_manifest_sha256']:
        raise ValueError('Prepared environment manifest has changed')
    manifest = json.loads((root / 'environments/manifest.json').read_text())
    for env in manifest['environments']:
        for file, key in [('environment.json', 'frozen_environment_sha256'), ('existing-tests.json', 'frozen_inventory_sha256')]:
            if digest((root / 'environments' / env['id'] / file).read_bytes()) != env[key]:
                raise ValueError('Prepared environment has changed')
    for sample in cfg['samples']:
        folder = root / 'samples' / sample['sample_id']
        for file, key in [('request.json', 'request_sha256'), ('submission-spec.json', 'submission_spec_sha256')]:
            if digest((folder / file).read_bytes()) != sample[key]:
                raise ValueError('Prepared request has changed')
        spec = json.loads((folder / 'submission-spec.json').read_text())
        if digest((folder / 'input/input-manifest.json').read_bytes()) != spec['input_digest']:
            raise ValueError('Prepared role manifest has changed')
        inputs = json.loads((folder / 'input/input-manifest.json').read_text())
        for file, sha in inputs['files'].items():
            if digest((folder / 'input' / file).read_bytes()) != sha:
                raise ValueError('Prepared role input has changed')


def main(argv=None):
    parser = argparse.ArgumentParser(description='Author + rewrite prompt matrix; no solver/grader/environment test calls.')
    parser.add_argument('--source-run')
    parser.add_argument('--environments-from', metavar='EXPERIMENT', help='Reuse the exact frozen environment suite of an earlier experiment')
    parser.add_argument('--environment-count', type=int, help='Number to sample from source-run (default: 10)')
    parser.add_argument('--sampling-seed', type=int)
    parser.add_argument('--unique-repositories', action='store_true')
    parser.add_argument('--prompts', '--author-prompts', dest='prompts', nargs='+', help='NAME=PATH author variants')
    parser.add_argument('--rewrite-prompts', nargs='+', help='NAME=PATH rewrite variants; defaults to prompts/issue-rewrite.json')
    parser.add_argument('--author-only', action='store_true', help='Run the original author-only control without rewriting')
    parser.add_argument('--config', help='JSON: generation, optional author_environment/docker_host/concurrency')
    parser.add_argument('--output')
    parser.add_argument('--run-prepared', metavar='OUTPUT', help='Explicitly launch a previously prepared experiment once')
    parser.add_argument('--cleanup', metavar='OUTPUT', help='Retry exact owned-container cleanup; retain images by default')
    parser.add_argument('--report', metavar='OUTPUT', help='Regenerate local HTML/summary without network or Docker')
    parser.add_argument('--prepare-only', action='store_true', help='Freeze inputs and requests; no network or Docker')
    args = parser.parse_args(argv)
    try:
        modes = sum(bool(x) for x in (args.run_prepared, args.cleanup, args.report))
        if modes > 1 or modes and any((args.source_run, args.environments_from, args.environment_count is not None,
                args.sampling_seed is not None, args.unique_repositories, args.prompts, args.rewrite_prompts,
                args.author_only, args.config, args.output, args.prepare_only)):
            raise ValueError('Choose either a new experiment or one existing-output action')
        if args.report:
            render(Path(args.report).resolve(strict=True))
            return 0
        if args.cleanup:
            root = Path(args.cleanup).resolve(strict=True)
            with experiment_lock(root):
                cfg = json.loads((root / 'config.json').read_text())
                state = json.loads((root / 'resources/owned.json').read_text())
                resources = DockerResources(root / 'resources', state['docker_host'])
                resources.state = state
                lifecycle = json.loads((root / 'lifecycle.json').read_text())
                if lifecycle['status'] in {'running', 'preparing_images'}:
                    # A crashed client cannot prove remote episodes have stopped.
                    raise ValueError('Unfinished run: remote state must be resolved before cleanup')
                result = resources.cleanup(cleanup_images=cfg['cleanup_new_images'],
                    uncertain_tasks=lifecycle.get('uncertain_tasks', []))
                return 0 if result['complete'] else 1
        if args.run_prepared:
            root = Path(args.run_prepared).resolve(strict=True)
            cfg = json.loads((root / 'config.json').read_text())
        else:
            if not all((args.source_run or args.environments_from, args.prompts, args.config, args.output)):
                parser.error('New experiments require --source-run or --environments-from, --prompts, --config and --output')
            root, cfg = prepare(args)
            print('Prepared ' + str(root), flush=True)
            if args.prepare_only:
                return 0
        with experiment_lock(root):
            verify_prepared(root, cfg)
            return asyncio.run(run(root, cfg))
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        print('prompt-test: ' + str(exc), file=sys.stderr)
        return 1
