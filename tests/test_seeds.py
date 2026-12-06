"""Offline tests for teacher-only seed tasks and novelty checks."""

import pytest

from taskpilot.contracts import ContractError
from taskpilot.generation import seeds


def seed(**overrides):
    data = dict(
        seed_id='seed-1', source='round3', environment_id='env-1',
        problem_statement='The old task adds a cache invalidation hook.',
        p2p_tests=['tests/test_old.py::test_old'],
        hidden_test_files=['tests/test_taskpilot_old.py'],
        gold_patch='diff --git a/old.py b/old.py\n',
        hidden_tests_patch='diff --git a/tests/test_taskpilot_old.py b/tests/test_taskpilot_old.py\n',
    )
    data.update(overrides)
    return data


def bank(*items):
    return dict(version=1, seeds=list(items or [seed()]))


def test_validate_and_select_seed_by_environment():
    selection = seeds.select_seed(bank(seed()), 'env-1', 42)
    assert selection['seed_id'] == 'seed-1'
    assert seeds.select_seed(bank(seed()), 'missing', 42) is None
    assert seeds.validate_bank(bank())['version'] == 1


def test_validate_rejects_duplicate_or_missing_fields():
    with pytest.raises(ContractError):
        seeds.validate_bank(dict(version=1, seeds=[seed(), seed()]))
    with pytest.raises(ContractError):
        seeds.validate_bank(dict(version=1, seeds=[dict(seed_id='x')]))


def test_novelty_rejects_copied_statement_and_reused_test_files():
    reference = seed()
    task = dict(problem_statement='A completely different behavior for the parser.')
    grading = dict(hidden_test_files=['tests/test_taskpilot_new.py'])
    assert seeds.novelty_violation(reference, task, grading) is None

    copied = dict(problem_statement=reference['problem_statement'])
    assert seeds.novelty_violation(reference, copied, grading) == 'problem_statement_copied'

    reused = dict(problem_statement='Another behavior.')
    assert seeds.novelty_violation(
        reference, reused, dict(hidden_test_files=['tests/test_taskpilot_old.py'])) == 'hidden_test_file_reused'
    assert seeds.novelty_violation(
        reference, reused, dict(hidden_test_files=['tests/test_old.py'])) == 'hidden_test_overwrites_seed_test'
