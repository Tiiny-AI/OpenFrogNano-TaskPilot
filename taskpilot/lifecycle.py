"""States, error taxonomy and pure calibration rules; no scheduling or services."""

from dataclasses import dataclass
from enum import StrEnum

from taskpilot.contracts.shapes import ContractError


class ErrorKind(StrEnum):
    TASK_FAILURE = "task_failure"
    PROTOCOL_FAILURE = "protocol_failure"
    INFRA_ERROR = "infra_error"
    INVALID_TASK = "invalid_task"
    QUALITY_REJECTION = "quality_rejection"
    BUDGET_EXHAUSTED = "budget_exhausted"


class TaskState(StrEnum):
    GENERATED = "generated"
    VALIDATED = "validated"
    CALIBRATED = "calibrated"
    ADMITTED = "admitted"
    PUBLISHED = "published"
    REFINEMENT_REQUIRED = "refinement_required"
    INVALID = "invalid"
    DISCARDED = "discarded"
    INFRA_ERROR = "infra_error"


class RunState(StrEnum):
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


@dataclass(frozen=True)
class StageRecord:
    task_id: str
    task_revision: int
    phase: str
    input_sha256: tuple[str, ...]
    state: TaskState
    result_paths: tuple[str, ...]
    error_kind: ErrorKind | None
    started_at: str
    ended_at: str | None


@dataclass(frozen=True)
class RunRecord:
    run_id: str
    state: RunState
    config_sha256: str
    started_at: str
    ended_at: str | None
    error_kind: ErrorKind | None


def check_transition(before: TaskState, after: TaskState) -> None:
    allowed = {
        TaskState.GENERATED: {TaskState.VALIDATED, TaskState.INVALID, TaskState.INFRA_ERROR},
        TaskState.VALIDATED: {TaskState.CALIBRATED, TaskState.INFRA_ERROR},
        TaskState.CALIBRATED: {TaskState.ADMITTED, TaskState.REFINEMENT_REQUIRED, TaskState.DISCARDED},
        TaskState.ADMITTED: {TaskState.PUBLISHED, TaskState.INFRA_ERROR},
        TaskState.REFINEMENT_REQUIRED: {TaskState.DISCARDED},
        TaskState.INVALID: {TaskState.DISCARDED},
        TaskState.INFRA_ERROR: {TaskState.GENERATED, TaskState.VALIDATED, TaskState.ADMITTED, TaskState.DISCARDED},
    }
    if after not in allowed.get(before, set()):
        raise ContractError(f"Invalid task state transition: {before} → {after}. A revision requires a new revision record")


def admission_target(iteration: int, success_counts=None) -> str | tuple[int, ...]:
    """Resolve a frozen explicit success-count policy or the historical round rule."""
    if type(iteration) is not int or not 1 <= iteration <= 5:
        raise ContractError("iteration must be between 1 and 5")
    if success_counts is not None:
        if (not isinstance(success_counts, (list, tuple)) or not success_counts
                or any(type(value) is not int or value <= 0 for value in success_counts)
                or len(set(success_counts)) != len(success_counts)):
            raise ContractError("admission.success_counts must be a nonempty list of distinct positive integers")
        return tuple(sorted(success_counts))
    return "exact_half" if iteration <= 4 else "positive_up_to_half"


def admission_success_counts(n: int, target) -> list[int]:
    """Single source for calibration, refinement feedback and publication checks."""
    if type(n) is not int or n <= 0:
        raise ContractError("Invalid calibration N")
    if isinstance(target, tuple):
        counts = admission_target(1, target)
        if any(value > n for value in counts):
            raise ContractError("admission.success_counts cannot exceed calibration N")
        return list(counts)
    if target == "exact_half" and not n % 2:
        return [n // 2]
    if target == "positive_up_to_half":
        return list(range(1, n // 2 + 1))
    raise ContractError("Invalid admission target or N")


def admission_minimum(n: int, target, minimum: int | None) -> int | None:
    accepted = admission_success_counts(n, target)
    if minimum is not None:
        if type(minimum) is not int or not 0 <= minimum <= n:
            raise ContractError("admission.min_final_successes must be an integer from 0 through N")
        if not any(count >= minimum for count in accepted):
            raise ContractError("admission.min_final_successes and the total success target cannot both be satisfied")
    return minimum


def required_final_successes(successes: int, minimum: int | None, require_final_majority: bool) -> int | None:
    if require_final_majority:
        return max(minimum or 0, successes // 2 + 1)
    return minimum


def admission_decision(n: int, valid: int, successes: int, target, *,
                       final_successes: int | None = None, min_final_successes: int | None = None,
                       require_final_majority: bool = False) -> str:
    if any(type(value) is not int for value in (n, valid, successes)) or not 0 <= successes <= valid <= n or n <= 0:
        raise ContractError("Invalid calibration counts")
    accepted = admission_success_counts(n, target)
    minimum = required_final_successes(successes, admission_minimum(n, target, min_final_successes),
                                       require_final_majority)
    if final_successes is not None and (type(final_successes) is not int or not 0 <= final_successes <= successes):
        raise ContractError("Invalid final_successes count")
    if minimum is not None and final_successes is None:
        raise ContractError("min_final_successes and require_final_majority policies require final_successes")
    if valid < n:
        return "incomplete"
    return ("admitted" if successes in accepted and (minimum is None or final_successes >= minimum)
            else "refinement_required")


PATCH_SUCCESS_METRIC = 'graded_patch'
RL_SUCCESS_METRIC = 'non_truncated'


def calibration_metric(admission: dict) -> str:
    """Missing policy fields retain the meaning of frozen historical runs."""
    metric = admission.get('success_metric', PATCH_SUCCESS_METRIC)
    if metric not in (PATCH_SUCCESS_METRIC, RL_SUCCESS_METRIC):
        raise ContractError('admission.success_metric must be non_truncated or graded_patch')
    if admission.get('require_final_majority') and metric != PATCH_SUCCESS_METRIC:
        raise ContractError('admission.require_final_majority requires graded_patch')
    return metric


def attempt_outcome(attempt: dict, grade: dict | None) -> tuple[bool, bool]:
    """Return validity and raw patch correctness, before budget scoring.

    Preserve grading evidence for diagnostics and historical runs; new difficulty
    scoring is applied by attempt_counts using the frozen admission metric.
    """
    error = attempt["error"]
    if attempt["end_reason"] == "infra_error" or (error and error["kind"] == "infra_error"):
        return False, False
    if attempt["end_reason"] == "protocol_failure" or (error and error["kind"] == "protocol_failure"):
        return True, False
    if error and error["kind"] == "task_failure":
        return True, False
    return True, bool(attempt["patch_ref"] is not None and grade and grade["success"])


def attempt_counts(attempt: dict, grade: dict | None, *,
                   metric: str = PATCH_SUCCESS_METRIC) -> tuple[bool, bool, bool, bool]:
    """Return validity, scored success, normal pass and truncated patch pass.

    Under non_truncated, only a passing normal final earns one; all four budget
    exits earn zero. The last field is raw diagnostic evidence, not reward.
    """
    calibration_metric({'success_metric': metric})
    valid, passed = attempt_outcome(attempt, grade)
    final = passed and attempt['end_reason'] == 'final'
    truncated = passed and attempt['end_reason'] in {'max_context', 'max_tokens', 'max_turns', 'max_time'}
    return valid, final if metric == RL_SUCCESS_METRIC else passed, final, truncated
