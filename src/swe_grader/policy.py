"""Strict completion semantics from the approved task/grading contracts.

This module consumes normalized results, not raw harness `resolved` flags.
Candidate validation and infrastructure classification belong to other layers.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass


class SelectionError(ValueError):
    """The authoritative test selection is invalid."""


class ResultError(ValueError):
    """Execution did not yield a complete, interpretable result set."""


@dataclass(frozen=True)
class Completion:
    success: bool
    tests: tuple[tuple[str, str], ...]


def _selection(values: Sequence[str], name: str) -> tuple[str, ...]:
    if isinstance(values, (str, bytes)):
        raise SelectionError(f"{name} must be a sequence of test IDs")
    selected = tuple(values)
    if not selected or any(not isinstance(value, str) or not value.strip() for value in selected):
        raise SelectionError(f"{name} must contain nonempty test IDs")
    if len(set(selected)) != len(selected):
        raise SelectionError(f"{name} contains duplicate test IDs")
    return selected


def judge_completion(*, f2p_tests: Sequence[str], p2p_tests: Sequence[str],
                     results: Mapping[str, str]) -> Completion:
    """Require every selected F2P and P2P to be explicitly `pass`.

    Extra, unselected tests do not affect completion. The parser must reject
    conflicting duplicate observations and collection errors before this call.
    """
    f2p = _selection(f2p_tests, "f2p_tests")
    p2p = _selection(p2p_tests, "p2p_tests")
    if set(f2p) & set(p2p):
        raise SelectionError("F2P and P2P selections overlap")
    if not results:
        raise ResultError("Execution returned zero test results")
    selected = f2p + p2p
    missing = [test_id for test_id in selected if test_id not in results]
    if missing:
        raise ResultError(f"Missing selected test results: {missing}")
    tests = tuple((test_id, results[test_id]) for test_id in selected)
    allowed = {"pass", "fail", "skip", "xfail", "error"}
    for test_id, outcome in tests:
        if not isinstance(outcome, str) or outcome not in allowed:
            raise ResultError(f"Unrecognized result for {test_id}: {outcome!r}")
    return Completion(success=all(outcome == "pass" for _, outcome in tests), tests=tests)
