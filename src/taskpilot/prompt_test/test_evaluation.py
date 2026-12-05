"""Execute frozen tests through swe-grader; keep failures and judgments separate."""
import shlex
import time
import uuid
from pathlib import Path

from .resources import save
from .test_suite import read, reference


def grading_request(root, cfg, sample, folder, variant):
    anchor = Path(cfg['evaluation']['resource_root'])
    env = read(root / 'environments' / sample['environment_id'] / 'environment.json')
    inventory_path = root / env['existing_tests']['path']
    inventory = read(inventory_path)['tests']
    env['existing_tests'] = reference(anchor, inventory_path)
    env_path = folder / 'environment.json'
    save(env_path, env)
    generated = root / 'samples' / sample['sample_id']
    metadata = read(generated / 'tests.json')
    files = metadata['hidden_test_files']
    grading = dict(schema_version=1, resource_id=sample['task_id'] + '.grading', revision=1,
        task_id=sample['task_id'], task_revision=1, environment_id=env['environment_id'],
        environment_revision=env['revision'],
        hidden_test_patch=reference(anchor, generated / 'hidden-tests.patch'),
        hidden_test_files=files, f2p_tests=[], p2p_tests=inventory,
        commands={name: 'python -m pytest -rA --tb=short ' + ' '.join(map(shlex.quote, tests)) +
            ' --junitxml=/tmp/' + name + '.xml' for name, tests in (('f2p', files), ('p2p', inventory))},
        result_parser='pytest-junit-v1', result_policy=dict(skip='reject', xfail='reject', zero_tests='error'))
    from swe_grader.authored_tests import check_selection
    from swe_grader.protocol import check_request, resource_shapes, shape
    shape(grading, resource_shapes()['grading'])
    check_selection(grading, inventory)
    save(folder / 'grading.json', grading)
    request = dict(schema_version=1, attempt_id='test-eval-' + uuid.uuid4().hex,
        mode='baseline' if variant['id'] == 'baseline' else 'patch', task_id=sample['task_id'], task_revision=1,
        environment_ref=dict(environment_id=env['environment_id'], revision=env['revision'],
            path=str(env_path), sha256=reference(root, env_path)['sha256']),
        grading_ref=dict(resource_id=grading['resource_id'], revision=1, path=str(folder / 'grading.json'),
            sha256=reference(root, folder / 'grading.json')['sha256']),
        patch_ref=None if variant['id'] == 'baseline' else dict(path=str(root / variant['path']),
            sha256=variant['sha256']), execution=cfg['evaluation']['execution'])
    check_request(request)
    save(folder / 'request.json', request)
    return request


def execute(root, cfg, sample, variant, *, client_factory=None):
    from swe_grader.client import GraderClient
    client_factory = client_factory or GraderClient
    folder = root / 'evaluations' / sample['sample_id'] / variant['id']
    row = dict(variant, sample_id=sample['sample_id'], status='failed', tests=[],
        logs=[], elapsed_seconds=0)
    started = time.monotonic()
    client = None
    dispatched = False
    try:
        request = grading_request(root, cfg, sample, folder, variant)
        client = client_factory(cfg['evaluation']['endpoint'],
            wait_timeout_s=cfg['evaluation']['wait_timeout_seconds'])
        save(folder / 'dispatched.json', dict(attempt_id=request['attempt_id'], started_at=time.time()))
        dispatched = True
        job = client.evaluate(request)
        save(folder / 'job.json', job)
        report = job['report']
        row.update(status='complete' if job['state'] == 'completed' and report['outcome'] == 'tests_complete'
                   else report['outcome'], tests=report['tests'], logs=report['logs'], error=report.get('error'))
    except Exception as exc:
        row.update(error=str(exc), error_type=type(exc).__name__)
        # A lost reply is not proof that the remote job stopped. Never retry it.
        if dispatched and not (folder / 'job.json').exists():
            row['status'] = 'remote_state_unknown'
    finally:
        if client is not None:
            save(folder / 'transport.json', client.calls)
        row['elapsed_seconds'] = time.monotonic() - started
        save(folder / 'result.json', row)
    return row


def outcomes(row):
    if row is None or row['status'] != 'complete':
        return None
    tests = row['tests']
    if len({t['test_id'] for t in tests}) != len(tests):
        return None
    return {t['test_id']: t['outcome'] for t in tests}


def analyze(fixed, hidden_files, rows):
    """Count only comparable executions; gold disagreement requires review."""
    by_id = {r['id']: r for r in rows}
    base, gold = outcomes(by_id.get('baseline')), outcomes(by_id.get('gold'))
    result = dict(validation='incomplete', valid=False, f2p=[], new_p2p=[], fixed_p2p=list(fixed),
        gold_disagreements=[], baseline_fixed_failures=[], candidates=[])
    authored = set(base or {}) - set(fixed)
    comparable = (base is not None and gold is not None and set(base) == set(gold)
        and set(fixed) <= set(base) and bool(authored)
        and {t.split('::')[0] for t in authored} == set(hidden_files))
    if comparable:
        result.update(f2p=sorted(t for t in authored if base[t] == 'fail' and gold[t] == 'pass'),
            new_p2p=sorted(t for t in authored if base[t] == gold[t] == 'pass'),
            gold_disagreements=sorted(t for t in gold if gold[t] != 'pass'),
            baseline_fixed_failures=sorted(t for t in fixed if base[t] != 'pass'))
        result['valid'] = (bool(result['f2p']) and not result['gold_disagreements']
            and not result['baseline_fixed_failures'] and all(base[t] in {'pass', 'fail'} for t in authored))
        result['validation'] = ('valid' if result['valid'] else 'gold_disagreement' if result['gold_disagreements']
            else 'baseline_fixed_failure' if result['baseline_fixed_failures'] else 'no_f2p_or_nonbinary')
    elif base is not None and gold is not None:
        result['validation'] = 'inventory_mismatch'
    for row in rows:
        if row['id'] in {'baseline', 'gold'}:
            continue
        observed = outcomes(row)
        usable = (result['valid'] and observed is not None and set(observed) == set(base)
            and all(v in {'pass', 'fail'} for v in observed.values()))
        old = sorted(t for t in fixed if observed is not None and observed.get(t) == 'fail')
        new = sorted(t for t in authored if observed is not None and observed.get(t) == 'fail')
        result['candidates'].append(dict(id=row['id'], label=row['label'], reason=row['reason'],
            status=row['status'], comparable=bool(usable), fixed_failures=old, new_failures=new,
            new_p2p_failures=sorted(set(new) & set(result['new_p2p'])),
            new_f2p_failures=sorted(set(new) & set(result['f2p'])),
            incremental_detection=bool(usable and row['label'] == 'known_bad' and not old and new),
            false_rejection=bool(usable and row['label'] == 'known_good' and not old and new)))
    return result
