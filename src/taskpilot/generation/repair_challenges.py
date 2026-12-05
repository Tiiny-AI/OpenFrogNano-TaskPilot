"""Bounded repair variants against the unchanged, classified whole task suite.

This is synchronous (call through run_blocking from async orchestration). The
caller owns semantic classification/applicability and CID binding. No proposed
counterexample tests, new manifests, solver failure-to-zero policy, or retries
are used here. Executable disagreement is evidence, not a correctness proof.
"""

from copy import deepcopy
import hashlib
import os
from pathlib import Path
import subprocess
import tempfile
import uuid

from taskpilot.adapters.http_grader import HTTPGrader
from taskpilot.contracts import ContractError, load_task_package
from taskpilot.contracts.bundle import _artifact, read_json_file
from taskpilot.generation.environments import encoded, write
from taskpilot.generation.exporter import protected, relative


def _patch_paths(raw):
    """Ask Git, not a hand-written diff parser, about both ends of renames.

    numstat never applies the patch. A new empty cwd and scrubbed Git settings
    keep the parser independent of both the bundle and the developer checkout.
    """
    env = {key: value for key, value in os.environ.items() if not key.startswith('GIT_')}
    env.update(GIT_CONFIG_NOSYSTEM='1', GIT_CONFIG_GLOBAL='/dev/null')
    paths = set()
    with tempfile.TemporaryDirectory(prefix='taskpilot-variant-paths-') as directory:
        for direction in ([], ['--reverse']):
            process = subprocess.run(
                ['git', '-c', 'core.hooksPath=/dev/null', 'apply', '--numstat', '-z', *direction, '-'],
                input=raw, cwd=directory, env=env, capture_output=True, timeout=30, check=True)
            for row in process.stdout.split(b'\0'):
                if row:
                    columns = row.split(b'\t', 2)
                    if len(columns) != 3:
                        raise ContractError('Uninterpretable Git patch path inventory')
                    paths.add(relative(columns[2].decode('utf-8')))
    if not paths:
        raise ContractError('Repair patch changes no files')
    return sorted(paths)


def _prepare(bundle, task_path, challenges, files, destination):
    from swe_grader.executor import test_protection_paths, within_path

    root, target = Path(bundle).absolute(), Path(destination).absolute()
    if any(path.is_symlink() for path in (root, *root.parents, target, *target.parents)):
        raise ContractError('Symlink in repair replay path')
    root = root.resolve(strict=True)
    target = target.resolve()
    if target == root or not target.is_relative_to(root):
        raise ContractError('Repair replay destination must be inside its bundle')
    package = load_task_package(root, task_path)
    task_sha = read_json_file(root / task_path)[1]
    grading = package.grading
    if 'hidden_test_files' in grading and 'authored_tests' not in grading:
        raise ContractError('Repair replay requires a classified current test selection')
    expected = grading['f2p_tests'] + grading['p2p_tests']
    if not expected or len(set(expected)) != len(expected):
        raise ContractError('Invalid authoritative F2P/P2P inventory')
    if not isinstance(files, dict):
        raise ContractError('Repair files must be decoded bytes')
    files = dict(files)
    for name, raw in files.items():
        relative(name)
        if not isinstance(raw, bytes):
            raise ContractError('Repair files must be decoded bytes')
    if not isinstance(challenges, list) or not 1 <= len(challenges) <= 3:
        raise ContractError('Repair replay requires one to three challenges')
    inventory = read_json_file(_artifact(root, package.environment['existing_tests']))[0]['tests']
    gold_sha = package.gold['patch']['sha256']
    seen_ids, seen_patches, variants = set(), {gold_sha}, {}
    for challenge in challenges:
        name, kind = challenge['id'], challenge['kind']
        if (name not in {'wrong-1', 'wrong-2', 'correct-1'} or name in seen_ids
                or kind != ('correct' if name == 'correct-1' else 'incorrect')
                or challenge['patch_file'] != name + '.patch'):
            raise ContractError('Invalid or duplicate repair variant identity/filename')
        tests = challenge['test_ids']
        if (not isinstance(tests, list) or not tests or any(not isinstance(t, str) for t in tests)
                or len(set(tests)) != len(tests) or not set(tests) <= set(expected)):
            raise ContractError('Repair witnesses must be unique current selected test IDs')
        raw = files[challenge['patch_file']]
        digest = hashlib.sha256(raw).hexdigest()
        if not raw.strip() or digest in seen_patches:
            raise ContractError('Repair patches must be nonempty, distinct, and different from gold')
        paths = _patch_paths(raw)
        # Reuse the author and grader protection contracts, including unusual
        # selected files, ancestor fixtures and packaging/dependency controls.
        protection = test_protection_paths(grading, (), paths)
        if any(protected(path, inventory + expected)
               or any(within_path(path, p) for p in protection) for path in paths):
            raise ContractError('Repair patch changes protected tests or configuration')
        seen_ids.add(name)
        seen_patches.add(digest)
        variants[name] = dict(challenge=deepcopy(challenge), patch_sha256=digest,
                              changed_paths=paths, status='incomplete', decision='incomplete')
    if not any(v['challenge']['kind'] == 'incorrect' for v in variants.values()):
        raise ContractError('At least one incorrect repair is required')
    target.mkdir(parents=True, exist_ok=False)
    for name, variant in variants.items():
        ref = write(root, (target / 'quality-variants' / (name + '.patch')).relative_to(root).as_posix(),
                    files[variant['challenge']['patch_file']])
        variant['patch_ref'] = dict(ref, path=str(_artifact(root, ref)))
    return root, target, package, task_sha, variants


def _observe(job, expected, variant):
    report = job.get('report') or {}
    variant['tests'] = report.get('tests', [])
    if (job.get('state') != 'completed' or report.get('outcome') != 'tests_complete'
            or report.get('error') is not None or report.get('cleanup_error')
            or report.get('failure') is not None):
        variant['reason'] = 'execution_not_tests_complete'
        variant['error'] = report.get('error') or report.get('failure')
        return
    tests = variant['tests']
    # The wire validator rejects failure_type and other invented test fields.
    # Keep the explicit inventory/outcome check too: normalized `fail` is the
    # only supported behavioral observation, never a timeout/collection/crash.
    if (not isinstance(tests, list)
            or any(not isinstance(t, dict) or set(t) != {'test_id', 'outcome'} for t in tests)
            or len({t['test_id'] for t in tests}) != len(tests)
            or {t['test_id'] for t in tests} != set(expected)
            or any(t['outcome'] not in {'pass', 'fail'} for t in tests)):
        variant['reason'] = 'invalid_test_inventory_or_outcome'
        return
    failed = [t['test_id'] for t in tests if t['outcome'] == 'fail']
    witnessed = [t for t in failed if t in variant['challenge']['test_ids']]
    variant.update(status='complete', failed_test_ids=failed, behavioral_failed_test_ids=failed,
                   witnessed_failed_test_ids=witnessed)
    if variant['challenge']['kind'] == 'incorrect':
        supported = bool(witnessed)
        reason = 'incorrect_repair_killed' if supported else (
            'wrong_patch_passes' if not failed else 'no_declared_behavioral_failure')
    else:
        supported = not failed
        reason = 'correct_repair_passes' if supported else 'correct_patch_fails'
    variant.update(decision='supported' if supported else 'rejected', reason=reason)


def replay(bundle, task_path, challenges, files, destination, endpoint, execution, *, client=None):
    """Grade at most two incorrect repairs and one optional legal alternative.

    All submissions use HTTPGrader.execute on the *original* task_path and
    grading identity. Each invocation gets a UUID, even after failed attempts.
    Input/execution/transport failures return incomplete rather than becoming
    quality failures; per-variant jobs and persisted HTTP receipts retain all
    available counterevidence. The caller decides when omissions are authorized.
    """
    from swe_grader.client import GraderClient
    from swe_grader.protocol import check_job

    result = dict(status='incomplete', decision='incomplete', jobs={}, variants={})
    try:
        root, target, package, task_sha, variants = _prepare(bundle, task_path, challenges, files, destination)
        result['variants'] = variants
        result['binding'] = dict(task_id=package.task['task_id'], task_revision=package.task['revision'],
            task_sha256=task_sha, grading_sha256=next(s for k, _, _, s in package.identities if k == 'grading'),
            gold_patch_sha256=package.gold['patch']['sha256'],
            hidden_test_patch_sha256=package.grading['hidden_test_patch']['sha256'])
        grader = HTTPGrader(root, task_path,
            client if client is not None else GraderClient(endpoint, wait_timeout_s=execution['timeout_s'] * 2 + 300),
            target / 'http', execution)

        def unchanged():
            if (load_task_package(root, task_path) != package
                    or read_json_file(root / task_path)[1] != task_sha):
                raise ContractError('Current task/gold/hidden/grading identity changed during repair replay')

        unchanged()
        replay_id = uuid.uuid4().hex
        for name, variant in variants.items():
            variant['attempt_id'] = f"{package.task['task_id']}-r{package.task['revision']}-repair-{replay_id}-{name}"
            try:
                unchanged()
                # Recheck persisted bytes immediately before submitting.
                stored_patch = dict(variant['patch_ref'],
                    path=Path(variant['patch_ref']['path']).relative_to(root).as_posix())
                _artifact(root, stored_patch)
                job = grader.execute(variant['attempt_id'], variant['patch_ref'])
                result['jobs'][name] = job
                variant['job_ref'] = write(root, (target / 'receipts' / (name + '.json')).relative_to(root).as_posix(), encoded(job))
                check_job(job, grader.request(variant['attempt_id'], variant['patch_ref']))
                unchanged()
                _artifact(root, stored_patch)
                _observe(job, package.grading['f2p_tests'] + package.grading['p2p_tests'], variant)
            except Exception as exc:
                # This boundary must never map infrastructure or malformed
                # evidence to a behavioral kill (BaseException still propagates).
                variant.update(status='incomplete', decision='incomplete', reason='variant_execution_error',
                               error=dict(code=getattr(exc, 'code', 'variant_replay_error'), message=str(exc)))
        unchanged()
        if any(v['status'] != 'complete' for v in variants.values()):
            result['reason'] = 'variant_incomplete'
        else:
            rejected = any(v['decision'] == 'rejected' for v in variants.values())
            result.update(status='complete', decision='rejected' if rejected else 'supported',
                          reason='variant_rejected' if rejected else 'all_variants_supported')
    except Exception as exc:
        result.update(status='incomplete', decision='incomplete', reason='repair_replay_error',
                      error=dict(code=getattr(exc, 'code', 'variant_replay_error'), message=str(exc)))
    return result
