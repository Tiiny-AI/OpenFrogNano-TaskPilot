"""Deterministic quotas for arbitrary planner-defined directions; no execution backend."""
from collections import Counter

from taskpilot.contracts import ContractError

AUTHOR_SYSTEM = '''
HOST-ASSIGNED TRAINING OBJECTIVE
AUTHOR_ASSIGNMENT_JSON fixes this task's direction and, when present, its task kind
(category). Inspect the supplied environment and create one original useful task
within that direction and kind; do not silently choose another direction or kind,
or copy a target evaluation task. Global context is background, not permission to
override this assignment. The assignment is author-only, not a hidden requirement
for the solver: state the actual public behavior in the issue. Preserve this
direction and kind during repair/refinement. If it is inapplicable, explain
inability using the existing status contract rather than inventing a different task.
'''

REVIEW_SYSTEM = '''
PLANNED TASK TYPE ASSESSMENT
For this pre-review use model review schema_version=3. This replaces the base
prompt's schema_version=2 field whitelist only: retain all existing quality
fields/rules and require one additional field task_type_id, either one ID from batch_task_types or
null when its actual main type is uncertain. Infer the type from the COMPLETE CURRENT
statement and actual behavior/mechanism, not an author's label or repository name.
Explain the evidence in existing requirements[].explanation. Classification cannot
create requirements absent from the public task. Quality verdict and type uncertainty
are independent; do not manufacture a gold_error/test_gap for an off-plan task.
All existing file, counterexample and semantic review rules remain unchanged.
'''


class QuotaClosed(Exception):
    """A direction filled at a stage boundary, not a task or infrastructure failure."""


class QuotaLedger:
    def __init__(self, directions, *, candidate_multiplier=1):
        self.directions = {row['direction_id']: dict(row) for row in directions}
        if len(self.directions) != len(directions) or not self.directions:
            raise ContractError('Planning directions must be nonempty and unique')
        if any(type(row['quota']) is not int or row['quota'] <= 0 for row in directions):
            raise ContractError('Planning quotas must be positive integers')
        if type(candidate_multiplier) is not int or candidate_multiplier not in (1, 2):
            raise ContractError('Planning candidate multiplier must be 1 or 2')
        self.candidate_multiplier = candidate_multiplier
        self.selected = Counter()
        self.inflight = Counter()
        self.committing = Counter()
        self.reserved = {}
        self.pending_commits = {}
        self.committed = {}

    def final_remaining(self, direction_id):
        return (self.directions[direction_id]['quota'] - self.selected[direction_id]
                - self.committing[direction_id])

    def remaining(self, direction_id):
        # Admission capacity only. Existing candidates may temporarily exceed
        # the recomputed limit as successes arrive; never preempt them for that.
        return max(0, self.candidate_multiplier * self.final_remaining(direction_id)
                   - self.inflight[direction_id])

    def reserve(self, task_id, direction_id):
        if task_id in self.reserved or task_id in self.committed:
            raise ContractError('Task already has a planning reservation')
        if direction_id not in self.directions or self.remaining(direction_id) <= 0:
            raise ContractError('Planning direction has no remaining candidate capacity')
        self.reserved[task_id] = direction_id
        self.inflight[direction_id] += 1

    def prepare_commit(self, task_id):
        """Claim a final slot before persistence; caller must not yield until finish."""
        if task_id not in self.reserved or task_id in self.pending_commits:
            raise ContractError('Unknown or already pending planning commit')
        direction_id = self.reserved[task_id]
        if self.final_remaining(direction_id) <= 0:
            return False
        self.pending_commits[task_id] = direction_id
        self.committing[direction_id] += 1
        return True

    def finish(self, task_id, *, accepted=False):
        if task_id not in self.reserved:
            raise ContractError('Unknown or already completed planning reservation')
        # Preserve the direct ledger API, while still enforcing final quotas.
        if accepted and task_id not in self.pending_commits and not self.prepare_commit(task_id):
            raise ContractError('Planning direction final quota is full')
        direction_id = self.reserved.pop(task_id)
        self.inflight[direction_id] -= 1
        if task_id in self.pending_commits:
            del self.pending_commits[task_id]
            self.committing[direction_id] -= 1
        if accepted:
            self.selected[direction_id] += 1
            self.committed[task_id] = direction_id

    def summary(self):
        rows = [dict(direction_id=key, type_id=row['type_id'], quota=row['quota'],
                     selected=self.selected[key], inflight=self.inflight[key],
                     committing=self.committing[key], final_remaining=self.final_remaining(key),
                     remaining=self.remaining(key), candidate_slots=self.remaining(key))
                for key, row in self.directions.items()]
        return dict(complete=all(row['selected'] == row['quota'] for row in rows),
                    candidate_multiplier=self.candidate_multiplier,
                    directions=rows, selected_task_directions=dict(self.committed))


def kind_quotas(kinds, target):
    """Largest-remainder integer quotas for the orthogonal task-kind dimension."""
    total = sum(row['weight'] for row in kinds)
    raw = [row['weight'] * target / total for row in kinds]
    quotas = [int(value) for value in raw]
    remainder = target - sum(quotas)
    order = sorted(range(len(kinds)), key=lambda index: (raw[index] - quotas[index], kinds[index]['weight']),
                   reverse=True)
    for index in order[:remainder]:
        quotas[index] += 1
    if any(quota <= 0 for quota in quotas):
        raise ContractError('Target cannot give every task kind a positive quota')
    return quotas


class KindLedger:
    """Quota accounting for task kinds, independent of planning directions."""

    def __init__(self, kinds, *, target_task_count, candidate_multiplier=1):
        rows = [dict(row) for row in kinds]
        if not rows or len({row['kind'] for row in rows}) != len(rows):
            raise ContractError('Task kinds must be nonempty and unique')
        if any(type(row['weight']) is not int or row['weight'] <= 0 for row in rows):
            raise ContractError('Task-kind weights must be positive integers')
        if target_task_count < len(rows):
            raise ContractError('Target is smaller than the number of task kinds')
        if type(candidate_multiplier) is not int or candidate_multiplier not in (1, 2):
            raise ContractError('Planning candidate multiplier must be 1 or 2')
        quotas = kind_quotas(rows, target_task_count)
        self.kinds = {row['kind']: dict(row, quota=quota) for row, quota in zip(rows, quotas)}
        self.order = [row['kind'] for row in rows]
        self.candidate_multiplier = candidate_multiplier
        self.selected = Counter()
        self.inflight = Counter()
        self.committing = Counter()
        self.reserved = {}
        self.pending_commits = {}
        self.committed = {}

    def final_remaining(self, kind):
        return self.kinds[kind]['quota'] - self.selected[kind] - self.committing[kind]

    def remaining(self, kind):
        return max(0, self.candidate_multiplier * self.final_remaining(kind) - self.inflight[kind])

    def choose(self, rng):
        available = [(kind, self.remaining(kind)) for kind in self.order if self.remaining(kind) > 0]
        if not available:
            return None
        kinds, weights = zip(*available)
        return rng.choices(kinds, weights=weights, k=1)[0]

    def reserve(self, task_id, kind):
        if task_id in self.reserved or task_id in self.committed:
            raise ContractError('Task already has a task-kind reservation')
        if kind not in self.kinds or self.remaining(kind) <= 0:
            raise ContractError('Task kind has no remaining candidate capacity')
        self.reserved[task_id] = kind
        self.inflight[kind] += 1

    def prepare_commit(self, task_id):
        if task_id not in self.reserved or task_id in self.pending_commits:
            raise ContractError('Unknown or already pending task-kind commit')
        kind = self.reserved[task_id]
        if self.final_remaining(kind) <= 0:
            return False
        self.pending_commits[task_id] = kind
        self.committing[kind] += 1
        return True

    def finish(self, task_id, *, accepted=False):
        if task_id not in self.reserved:
            raise ContractError('Unknown or already completed task-kind reservation')
        if accepted and task_id not in self.pending_commits and not self.prepare_commit(task_id):
            raise ContractError('Task-kind final quota is full')
        kind = self.reserved.pop(task_id)
        self.inflight[kind] -= 1
        if task_id in self.pending_commits:
            del self.pending_commits[task_id]
            self.committing[kind] -= 1
        if accepted:
            self.selected[kind] += 1
            self.committed[task_id] = kind

    def summary(self):
        rows = [dict(kind=kind, quota=row['quota'], weight=row['weight'],
                     selected=self.selected[kind], inflight=self.inflight[kind],
                     committing=self.committing[kind], final_remaining=self.final_remaining(kind),
                     remaining=self.remaining(kind))
                for kind, row in self.kinds.items()]
        return dict(complete=all(row['selected'] == row['quota'] for row in rows),
                    candidate_multiplier=self.candidate_multiplier,
                    kinds=rows, selected_task_kinds=dict(self.committed))
