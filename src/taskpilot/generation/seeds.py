"""Teacher-only seed tasks and deterministic novelty checks.

A seed gives the author a concrete prior behavior in the same environment.  It
must never reach the solver: only the initial teacher prompt consumes it.  The
generated task is rejected if it copies the seed statement or reuses the seed's
hidden test files; original seed tests remain P2P/regression material.
"""

import hashlib
import json
import re

from taskpilot.contracts import ContractError

BANK_VERSION = 1
SEED_SYSTEM = (
    "\nSEED TASK REFERENCE\n"
    "The user message includes SEED_TASK_JSON: a prior task in the same environment. "
    "Treat it as reference material, NOT as the task to copy. Produce a NEW behavior task "
    "with different requirements and new hidden tests. Do not copy its problem statement, "
    "gold patch, hidden tests, test file names, or test IDs. Its original tests are only "
    "P2P/regression references, never new F2P evidence. The seed is supplied to the author "
    "only and must not be quoted back as the final task.\n"
)


def _require_text(value, name):
    if not isinstance(value, str) or not value.strip():
        raise ContractError(f'Seed bank {name} must be nonempty text')


def validate_bank(data):
    if not isinstance(data, dict) or data.get('version') != BANK_VERSION:
        raise ContractError('Unsupported seed bank version')
    seeds = data.get('seeds')
    if not isinstance(seeds, list) or not seeds:
        raise ContractError('Seed bank must contain a nonempty seeds list')
    seen = set()
    for seed in seeds:
        if not isinstance(seed, dict):
            raise ContractError('Seed entry must be an object')
        for field in ('seed_id', 'environment_id'):
            _require_text(seed.get(field), field)
        if seed['seed_id'] in seen:
            raise ContractError('Duplicate seed_id: ' + seed['seed_id'])
        seen.add(seed['seed_id'])
        _require_text(seed.get('problem_statement'), 'problem_statement')
        for field in ('p2p_tests', 'hidden_test_files'):
            value = seed.get(field, [])
            if not isinstance(value, list) or any(not isinstance(item, str) or not item for item in value):
                raise ContractError(f'Seed bank {field} must be a list of nonempty strings')
        for field in ('gold_patch', 'hidden_tests_patch'):
            value = seed.get(field)
            if value is not None and not isinstance(value, str):
                raise ContractError(f'Seed bank {field} must be text or null')
    return data


def select_seed(bank, environment_id, selection_seed):
    """Choose one seed deterministically for an environment."""
    if bank is None:
        return None
    candidates = sorted((seed for seed in bank['seeds'] if seed['environment_id'] == environment_id),
                        key=lambda seed: seed['seed_id'])
    if not candidates:
        return None
    key = f'{selection_seed}:{environment_id}'.encode()
    index = int.from_bytes(hashlib.sha256(key).digest()[:8], 'big') % len(candidates)
    return candidates[index]


def prompt_context(seed):
    """Small, explicit seed view used in the teacher prompt."""
    return {key: seed.get(key) for key in (
        'seed_id', 'source', 'environment_id', 'seed_class', 'problem_statement',
        'p2p_tests', 'hidden_test_files', 'gold_patch', 'hidden_tests_patch') if key in seed}


def _normalize(text):
    return ' '.join(re.findall(r'[a-z0-9_]+', str(text).lower()))


def _tokens(text):
    return set(re.findall(r'[a-z0-9_]+', str(text).lower()))


def novelty_violation(seed, task, grading):
    """Return a concise reason when a generated task copies its seed."""
    statement = _normalize(task.get('problem_statement'))
    reference = _normalize(seed.get('problem_statement'))
    if statement and statement == reference:
        return 'problem_statement_copied'
    seed_tokens, new_tokens = _tokens(seed.get('problem_statement')), _tokens(task.get('problem_statement'))
    if len(seed_tokens) >= 20:
        overlap = len(seed_tokens & new_tokens) / len(seed_tokens | new_tokens)
        if overlap >= 0.90:
            return f'problem_statement_overlap={overlap:.2f}'
    new_files = set(grading.get('hidden_test_files') or [])
    seed_files = set(seed.get('hidden_test_files') or [])
    if new_files & seed_files:
        return 'hidden_test_file_reused'
    seed_tests = set(seed.get('p2p_tests') or [])
    if any(test.split('::')[0] in new_files for test in seed_tests):
        return 'hidden_test_overwrites_seed_test'
    return None


def dumps(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True)
