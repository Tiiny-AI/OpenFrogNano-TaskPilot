#!/usr/bin/env python3
"""Prepare training images on the training Docker host before RL (no LLM/Ray).

Published synthetic data can generate conservative local-pip recipes. Other or
special environments use an explicit --recipes registry. Missing runtime images
fall back to the original initializer; preparation errors do not publish a new
catalog. Prepared images and READY cache records are reused on subsequent runs.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import inspect
import json
from pathlib import Path
import signal
import threading
import time
import uuid

from swe_grader.preparation import JOURNAL, journal_command
from swe_sandbox.docker import Docker, atomic_json, prepare_one
from swe_sandbox.inputs import compile_inputs
from swe_sandbox.offline_train import DEFAULT_REPOSITORY, make_catalog
from swe_sandbox.ownership import acquire, release
from swe_sandbox.spec import PreparationError, resolve_spec
from swe_sandbox.training_preparation import DEFAULT_INDEX, recipe, source_initialization, validate_index
from swe_sandbox.training_source_recovery import SourceRecoveryFailed, prepare_with_recovery, recovery_entry


class QualifiedDocker(Docker):
    """Check post-patch builds in the prepare container, before its final stop/commit."""
    def __init__(self, spec, evidence, *, stop=None):
        super().__init__(stop=stop)
        self.spec, self.evidence = spec, Path(evidence)
        self.sanitized = False
        self.qualified = False

    def run(self, *args, data=None, timeout=60):
        started = time.monotonic()
        if args[0] == 'stop' and self.sanitized and not self.qualified:
            command = ('set -e\ncd -- ' + __import__('shlex').quote(self.spec['cwd']) +
                       '\nsource /opt/frognano-prepared/environment.sh\n' +
                       'cp /opt/frognano-prepared/preparation.json ' + JOURNAL + '\n' +
                       journal_command('begin', interpreter='python3') + '\n' +
                       '\n'.join(self.spec['post_patch_steps']) + '\n' +
                       journal_command('finish', interpreter='python3') + '\n' +
                       'cp ' + JOURNAL + ' /opt/frognano-prepared/preparation.json\n')
            self.last_stdout = self.last_stderr = b''
            try:
                super().run('exec', '-i', '-w', self.spec['cwd'], args[1], 'bash', '-s',
                            data=command.encode(), timeout=timeout)
            finally:
                self.evidence.mkdir(parents=True, exist_ok=True)
                (self.evidence / 'offline-build-qualification.log').write_bytes(
                    getattr(self, 'last_stdout', b'') + getattr(self, 'last_stderr', b''))
            self.qualified = True
        result = super().run(*args, data=data, timeout=max(.01, timeout - (time.monotonic() - started)))
        if data and b'<git-sanitizer>' in data:
            self.sanitized = True
        return result


def build_catalog(args):
    tasks = [json.loads(line)['task'] for line in args.data.read_text().splitlines() if line.strip()]
    if not tasks or any(t.get('source') not in (None, 'SWE-rebench') for t in tasks):
        raise PreparationError('--data must contain training tasks, not Verified evaluation tasks')
    if args.recipes:
        config, _ = compile_inputs(args.recipes, concurrency=args.workers,
                                   training=args.data, train_target='local')
        specs = [row['spec'] for row in config['train']]
        # Explicit qualified recipes still perform post-patch work without an index.
        specs = [dict(spec, post_patch_steps=['(\nexport PIP_NO_INDEX=1 PIP_RETRIES=0\n' +
                    '\n'.join(spec['post_patch_steps']) + '\n)']) for spec in specs]
        if args.pip_index_url:
            import shlex
            prefix = 'export PIP_CONFIG_FILE=/dev/null\nexport PIP_INDEX_URL=' + shlex.quote(args.pip_index_url) + '\nunset PIP_EXTRA_INDEX_URL\n'
            specs = [dict(spec, prepare_steps=[prefix, *spec['prepare_steps']]) for spec in specs]
    else:
        specs = [recipe(t, index_url=args.pip_index_url, pip_timeout=args.pip_timeout,
                        pip_retries=args.pip_retries, prepare_timeout=args.prepare_timeout,
                        cpus=args.cpus, memory_mb=args.memory_mb, source_layout=args.source_layout)
                 for t in tasks]
    # Qualification behavior is part of the recipe identity, without changing
    # the shared preparer's fingerprint or invalidating existing Verified images.
    qualifier = hashlib.sha256(inspect.getsource(QualifiedDocker).encode()).hexdigest()
    specs = [dict(s, prepare_steps=[*s['prepare_steps'], '# offline-training-qualification-v1 ' + qualifier]) for s in specs]
    return tasks, make_catalog([(spec, source_initialization(task)) for spec, task in zip(specs, tasks)],
                              args.tag_repository)


def add_arguments(parser):
    parser.add_argument('--data', type=Path, required=True, help='Published training solver JSONL')
    parser.add_argument('--recipes', type=Path, help='Explicit qualified recipe registry for special environments')
    parser.add_argument('--catalog', type=Path, required=True)
    parser.add_argument('--cache-root', type=Path, default=Path.home()/'.local/state/frognano-training-offline')
    parser.add_argument('--tag-repository', default=DEFAULT_REPOSITORY)
    parser.add_argument('--workers', type=int, default=64)
    parser.add_argument('--cpus', type=int, default=3)
    parser.add_argument('--memory-mb', type=int, default=16384)
    parser.add_argument('--prepare-timeout', type=int, default=1200)
    parser.add_argument('--source-layout', choices=['native', 'flatten-v1'], default='native')
    mirror = parser.add_mutually_exclusive_group()
    mirror.add_argument('--pip-index-url', default=DEFAULT_INDEX, help='HTTPS mirror used inside prepare containers')
    mirror.add_argument('--no-pip-mirror', dest='pip_index_url', action='store_const', const=None)
    parser.add_argument('--pip-timeout', type=int, default=60)
    parser.add_argument('--pip-retries', type=int, default=2)
    parser.add_argument('--retry-failed', action='store_true', help='Archive failed evidence before explicit retry')
    parser.add_argument('--dry-run', action='store_true', help='Validate and describe recipes without Docker or writes')


def run(args, parser):
    if min(args.workers, args.cpus, args.memory_mb, args.prepare_timeout, args.pip_timeout) <= 0 or args.pip_retries < 0:
        parser.error('workers/resources/timeouts must be positive; retries must be nonnegative')
    args.pip_index_url = validate_index(args.pip_index_url)
    tasks, catalog = build_catalog(args)
    if args.dry_run:
        print(json.dumps(dict(tasks=len(tasks), environments=len(catalog['catalog']['environments']),
                              catalog=str(args.catalog), cache_root=str(args.cache_root),
                              pip_index_url=args.pip_index_url, docker_called=False), indent=2))
        return
    stop = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.set())
    token = uuid.uuid4().hex
    acquire(token, 'offline-training:' + str(args.catalog.resolve()), args.cache_root)
    directory = args.cache_root / 'runs' / token
    results, started = [], time.time()
    try:
        directory.mkdir(parents=True)
        atomic_json(directory / 'plan.json', catalog)
        atomic_json(directory / 'inputs.json', dict(data=str(args.data.resolve()),
            data_sha256=hashlib.sha256(args.data.read_bytes()).hexdigest(), pip_index_url=args.pip_index_url))
        if args.retry_failed:
            retry_entries = {entry['key']: entry for entry in catalog['catalog']['environments']}
            for entry in list(retry_entries.values()):
                if entry['spec']['source_layout'] == 'native':
                    flat = recovery_entry(entry, args.tag_repository)
                    retry_entries[flat['key']] = flat
            for entry in retry_entries.values():
                key = entry['key']
                failed = args.cache_root / 'failed' / (key + '.json')
                if not failed.exists():
                    continue
                archive = directory / 'retried' / key
                archive.mkdir(parents=True)
                for source, name in ((args.cache_root/'logs'/key, 'logs'),
                                     (args.cache_root/'specs'/(key+'.json'), 'spec.json'), (failed, 'failed.json')):
                    if source.exists():
                        source.rename(archive/name)

        def attempt(entry):
            if stop.is_set():
                raise InterruptedError('Offline training preparation interrupted')
            resolved = resolve_spec(entry['spec'])
            docker = QualifiedDocker(resolved['spec'], args.cache_root/'logs'/entry['key'], stop=stop)
            receipt = prepare_one(entry['spec'], args.cache_root, docker=docker, stop=stop)
            if not receipt['cache_hit'] and not docker.qualified:
                raise PreparationError('Offline build qualification did not run')
            return receipt

        def prepare(entry):
            effective, receipt = prepare_with_recovery(entry, args.cache_root, args.tag_repository,
                                                       attempt, stop=stop)
            docker = Docker(stop=stop)
            try:
                docker.run('tag', receipt['image_id'], effective['tag'])
                actual = docker.inspect(effective['tag'])
                if actual['Id'] != receipt['image_id']:
                    raise PreparationError('Prepared training tag identity mismatch')
            except Exception as exc:
                if effective['key'] != entry['key']:
                    raise SourceRecoveryFailed(effective, exc) from exc
                raise
            return effective, dict(key=effective['key'], requested_key=entry['key'], tag=effective['tag'],
                        source_layout=effective['spec']['source_layout'],
                        source_layout_recovered=effective['key'] != entry['key'],
                        image_id=receipt['image_id'], cache_hit=receipt['cache_hit'], status='READY')

        effective_entries = {}
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            pending = {pool.submit(prepare, e): e for e in catalog['catalog']['environments']}
            for future in as_completed(pending):
                entry = pending[future]
                try:
                    effective, result = future.result()
                    effective_entries[entry['key']] = effective
                except Exception as exc:
                    effective = getattr(exc, 'entry', entry)
                    result = dict(key=effective['key'], requested_key=entry['key'], tag=effective['tag'],
                                  source_layout=effective['spec']['source_layout'],
                                  source_layout_recovered=effective['key'] != entry['key'],
                                  status='CANCELLED' if stop.is_set() else 'FAILED', error=str(exc))
                results.append(result)
                print(json.dumps(dict(result, completed=len(results), total=len(pending))), flush=True)
                if stop.is_set():
                    for future in pending:
                        future.cancel()
        failed = [r for r in results if r['status'] != 'READY']
        summary = dict(started_at=started, completed_at=time.time(), interrupted=stop.is_set(),
                       total=len(results), succeeded=len(results)-len(failed), failed=len(failed),
                       catalog_published=False, results=results)
        atomic_json(directory/'summary.json', summary)
        if stop.is_set():
            raise RuntimeError('Offline training preparation interrupted; catalog not published')
        if failed:
            raise RuntimeError(f'{len(failed)}/{len(results)} environments failed; other items completed. '
                               f'See {directory / "summary.json"}; use --retry-failed after diagnosis')
        # Publish only actual recipes/keys; bindings still describe the original
        # source environment, while native and recovered READY stay disjoint.
        published = dict(catalog, bindings={binding: dict(row, key=effective_entries[row['key']]['key'])
                                           for binding, row in catalog['bindings'].items()},
                         catalog=dict(catalog['catalog'], environments=list(
                             {effective_entries[entry['key']]['key']: effective_entries[entry['key']]
                              for entry in catalog['catalog']['environments']}.values())))
        atomic_json(directory/'resolved-catalog.json', published)
        atomic_json(args.catalog, published)
        atomic_json(directory/'summary.json', dict(summary, catalog_published=True))
        print(f'Ready: {len(tasks)} tasks, {len(results)} prepared images; catalog={args.catalog}')
    finally:
        release(token, args.cache_root)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_arguments(parser)
    run(parser.parse_args(), parser)


if __name__ == '__main__':
    main()
