#!/usr/bin/env python3
"""Run on the eval Docker host before RL; prepare and tag the fixed Verified pool."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import signal
import threading
import time
import uuid

from swe_sandbox.docker import Docker, atomic_json, prepare_one
from swe_sandbox.inputs import compile_inputs
from swe_sandbox.offline_eval import DEFAULT_REPOSITORY, make_catalog
from swe_sandbox.ownership import acquire, release


def add_arguments(parser):
    parser.add_argument('--recipes', type=Path, required=True, help='Qualified recipe registry')
    parser.add_argument('--data', type=Path, required=True, help='Verified task JSONL')
    parser.add_argument('--catalog', type=Path, required=True, help='Destination prepared catalog')
    parser.add_argument('--workers', type=int, default=64)
    parser.add_argument('--cpus', type=int, default=3)
    parser.add_argument('--memory-mb', type=int, default=16384)
    parser.add_argument('--git-pack-threads', type=int, default=3)
    parser.add_argument('--git-pack-memory-mb', type=int, default=512)
    parser.add_argument('--tag-repository', default=DEFAULT_REPOSITORY)
    parser.add_argument('--cache-root', type=Path,
                        default=Path.home()/'.local/state/frognano-verified-offline',
                        help='Persistent local preparation cache (default: %(default)s)')
    parser.add_argument('--dry-run', action='store_true', help='Validate and describe recipes without Docker or writes')
    parser.add_argument('--retry-failed', action='store_true',
                        help='Archive previous failure records/logs and retry those environments')


def run(args, parser):
    if args.workers <= 0:
        parser.error('--workers must be positive')
    tasks = [json.loads(line)['task'] for line in args.data.read_text().splitlines() if line.strip()]
    if not tasks or any(t.get('source') != 'SWE-bench_Verified' for t in tasks):
        parser.error('--data must contain SWE-bench Verified tasks')
    config, _ = compile_inputs(args.recipes, concurrency=args.workers, evaluation=args.data, eval_target='local')
    specs = [dict(row['spec'], cpus=args.cpus, memory_mb=args.memory_mb,
                  git_pack_threads=args.git_pack_threads, git_pack_memory_mb=args.git_pack_memory_mb)
             for row in config['eval']]
    catalog = make_catalog(specs, args.tag_repository)
    if args.dry_run:
        print(json.dumps(dict(tasks=len(tasks), environments=len(catalog['environments']),
                              catalog=str(args.catalog), docker_called=False), indent=2))
        return
    stop = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.set())

    def prepare(entry):
        if stop.is_set():
            raise InterruptedError('Offline preparation interrupted')
        receipt = prepare_one(entry['spec'], args.cache_root, stop=stop)
        docker = Docker(stop=stop)
        docker.run('tag', receipt['image_id'], entry['tag'])
        actual = docker.inspect(entry['tag'])
        if actual['Id'] != receipt['image_id']:
            raise RuntimeError('Prepared Verified tag identity mismatch')
        return dict(key=entry['key'], tag=entry['tag'], image_id=receipt['image_id'],
                    cache_hit=receipt['cache_hit'], status='READY')

    token = uuid.uuid4().hex
    acquire(token, 'offline-verified:' + str(args.catalog.resolve()), args.cache_root)
    run_dir = args.cache_root / 'runs' / token
    results = []
    started = time.time()
    try:
        run_dir.mkdir(parents=True)
        if args.retry_failed:
            for entry in catalog['environments']:
                key = entry['key']
                failed = args.cache_root / 'failed' / (key + '.json')
                if not failed.exists():
                    continue
                archive = run_dir / 'retried' / key
                archive.mkdir(parents=True)
                # Keep evidence before allowing a new attempt to write these paths.
                for source, name in ((args.cache_root / 'logs' / key, 'logs'),
                                     (args.cache_root / 'specs' / (key + '.json'), 'spec.json'),
                                     (failed, 'failed.json')):
                    if source.exists():
                        source.rename(archive / name)
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = {pool.submit(prepare, entry): entry for entry in catalog['environments']}
            for future in as_completed(futures):
                entry = futures[future]
                try:
                    result = future.result()
                except Exception as exc:
                    result = dict(key=entry['key'], tag=entry['tag'],
                                  status='CANCELLED' if stop.is_set() else 'FAILED', error=str(exc))
                results.append(result)
                print(json.dumps(dict(result, completed=len(results), total=len(futures))), flush=True)
                if stop.is_set():
                    for pending in futures:
                        pending.cancel()
        failures = [r for r in results if r['status'] != 'READY']
        summary = dict(started_at=started, completed_at=time.time(), total=len(results),
                       succeeded=len(results)-len(failures), failed=len(failures),
                       interrupted=stop.is_set(), catalog_published=False, results=results)
        atomic_json(run_dir / 'summary.json', summary)
        if stop.is_set():
            raise RuntimeError('Offline preparation interrupted; catalog not published')
        if failures:
            raise RuntimeError(f"{len(failures)}/{len(results)} environments failed; other environments completed. "
                               f"See {run_dir / 'summary.json'}; rerun with --retry-failed")
        atomic_json(args.catalog, catalog)
        atomic_json(run_dir / 'summary.json', dict(summary, catalog_published=True))
        print(f"Ready: {len(tasks)} tasks, {len(catalog['environments'])} tagged images; catalog={args.catalog}")
    finally:
        release(token, args.cache_root)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_arguments(parser)
    run(parser.parse_args(), parser)


if __name__ == '__main__':
    main()
