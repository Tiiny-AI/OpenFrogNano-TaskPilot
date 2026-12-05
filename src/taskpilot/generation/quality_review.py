"""Thin model review protocol; identity, exact quotations and test paths are host-owned."""

import hashlib
import re

from taskpilot.contracts import ContractError, validate_document
from taskpilot.generation.environments import encoded


# Static SYSTEM adaptation, never interpolated with per-task assignment data.
# Appended once by render; each request in the conversation keeps the same system.
ASSIGNED_FIT_SYSTEM = '''
PLANNED ASSIGNED-DIRECTION FIT — MODEL REVIEW V4
For this pre-review, this adaptation explicitly replaces EVERY base prompt
schema-v2/schema-v3 output field whitelist, version/example and any instruction
that forbids the additional review fields listed here (including the v8 "no new
report fields" wording). All other quality, evidence, counterexample replay,
file whitelist, final status and read-only input rules remain in force.

review.json is one model-only JSON object. Its exact required top-level fields
are schema_version, verdict, requirements, findings, assigned_type_fit,
type_fit_reason, type_fit_statement_ids. Its ONLY optional top-level fields are
task_type_id and counterexample; counterexample must still be explicit for every
non-clean quality verdict. No other fields are allowed. schema_version is the
integer 4, not 2 or 3. verdict, requirements, findings and counterexample retain
all base field shapes and quality/proof rules: requirements is nonempty, each
row contains ONLY statement_id and explanation; findings rows contain ONLY kind,
statement_id, explanation, expected, actual. Requirements and findings refer to
actual CURRENT C-prefixed IDs in statement_index_path. Never supply host binding,
hashes, literal quotations, file paths, test IDs or witness inventories.

AUTHOR_ASSIGNMENT_JSON provides the assigned direction, including direction_id,
task_type (type_id, name, definition, includes, excludes), and author_brief.
batch_task_types contains this batch's dynamic taxonomy definitions, not a fixed
universal vocabulary. Read the COMPLETE CURRENT public statement and inspect the
actual gold and hidden-test behavior against the assigned definition, inclusions,
exclusions and brief. Decide whether this task substantively covers the assigned
training direction. The assignment is author-only context, NOT an additional
hidden solver requirement and not a substitute for evidence from this task.

assigned_type_fit is exactly match, mismatch, or uncertain:
- match: the assigned direction is substantively exercised by the task's actual
  required behavior/mechanism; another reasonable PRIMARY label does not make it
  a mismatch. Overlapping types need not be mutually exclusive.
- mismatch: the task does not substantively cover the assigned direction. An
  author's self-description, matching keywords, repository name, incidental
  symptom or superficial secondary connection does not establish a match.
- uncertain: available evidence does not resolve substantive coverage. Never
  invent completed checks or force a match to fill a quota. Neither mismatch nor
  uncertain permits direction acceptance, relabeling or transfer to another bin.

Provide type_fit_reason as a nonblank explanation of the fit evidence and any
material uncertainty, distinguishing inspected/run checks from assumptions.
type_fit_statement_ids is a NONEMPTY, duplicate-free array of actual CURRENT
C-prefixed paragraph IDs from statement_index_path anchoring that explanation;
it must not cite original/previous/stale/unknown IDs. Existence of these references
is checked by the host, but does NOT automatically prove their semantic relevance
or prove the fit judgment. Discuss actual gold/test behavior in the reason rather
than treating an author's claim or a paragraph citation as proof.

task_type_id is ONLY an optional primary-type diagnostic: one type_id from
batch_task_types, or null/omitted when uncertain. It is not the fit decision or
an exclusive acceptance criterion. Do not enumerate all matching types.
Quality verdict and assigned-direction fit are INDEPENDENT: clean may coexist
with mismatch/uncertain, and defect/uncertain quality may coexist with match.
Do not manufacture gold_error/test_gap or any quality finding just for being
off-plan, and do not hide a real quality defect to satisfy the assignment.
The host supplies identity and canonical quality-report v1 separately; these fit
fields belong only to the model review and independent review result record.
'''


def model_review_kind(*, planned=False, type_check_mode='primary_id'):
    """Select explicitly; a report's self-declared version cannot upgrade policy."""
    if type_check_mode == 'assigned_fit':
        if not planned:
            raise ContractError('Assigned-direction fit requires planning')
        return 'quality-review-planned-v4'
    return 'quality-review-planned' if planned else 'quality-review'


def type_assessment(report, index, *, task_type_ids, type_check_mode='primary_id'):
    """Validate/extract model-only diagnostics, never a semantic fit certificate.

    This validates the entire model review, including quality/proof rules. The
    caller must separately bind it to the current task revision/snapshot. In v4,
    only assigned_type_fit=match can satisfy direction acceptance; a primary ID
    difference is diagnostic, not a reason to override that fit decision.
    """
    validate_document(model_review_kind(planned=True, type_check_mode=type_check_mode), report)
    primary = report.get('task_type_id')
    if primary is not None and primary not in task_type_ids:
        raise ContractError('Review task type is absent from the frozen batch taxonomy')
    assessment = dict(task_type_id=primary)
    if type_check_mode == 'assigned_fit':
        current_ids = {part['statement_id'] for item in index['statements']
                       if item['source'] == 'current' for part in item['paragraphs']}
        if any(ref not in current_ids for ref in report['type_fit_statement_ids']):
            raise ContractError('Unknown, stale or non-current type-fit statement ID')
        assessment.update(assigned_type_fit=report['assigned_type_fit'],
                          type_fit_reason=report['type_fit_reason'],
                          type_fit_statement_ids=list(report['type_fit_statement_ids']))
    return assessment


def statement_index(statement, original_statement, *, parent_statement=None, stage='pre_review'):
    """Stable IDs scoped to exact statement bytes, not fuzzy quotation matching."""
    sources = [('current', statement)]
    if stage == 'refinement_check':
        sources.append(('original', original_statement))
        if parent_statement is not None:
            sources.append(('previous', parent_statement))
    statements = []
    for source, text in sources:
        prefix = source[0].upper() + hashlib.sha256(text.encode()).hexdigest()[:12]
        paragraphs = [part for part in re.split(r'\n[ \t]*\n', text) if part.strip()]
        statements.append(dict(source=source, paragraphs=[
            dict(statement_id=f'{prefix}-{index:03d}', text=part)
            for index, part in enumerate(paragraphs, 1)]))
    return dict(index_version=1, statements=statements)


def counterexample_file(identity, *, directory=None):
    # The caller chooses an existing P2P test directory, never the model. This
    # preserves repository collection hooks when the witness joins the suite.
    name = 'test_taskpilot_quality_' + hashlib.sha256(encoded(identity)).hexdigest() + '.py'
    if directory is None or directory == '.':
        return name
    if directory.startswith('/') or '\\' in directory or any(part in {'', '.', '..', '.git'} for part in directory.split('/')):
        raise ContractError('Invalid counterexample test directory')
    return directory + '/' + name


def normalize(report, identity, index, *, task_type_ids=None, type_check_mode='primary_id',
              counterexample_directory=None):
    """Build a canonical-report draft. Empty test IDs require independent replay.

    The draft is never persisted as a valid quality-report. The gate fills actual
    discovered IDs and validates the final v1 audit, or archives an incomplete
    result with no canonical report when discovery/execution cannot complete.
    """
    if task_type_ids is not None:
        type_assessment(report, index, task_type_ids=task_type_ids, type_check_mode=type_check_mode)
    else:
        validate_document(model_review_kind(type_check_mode=type_check_mode), report)
    paragraphs = {part['statement_id']: part['text']
                  for item in index['statements'] for part in item['paragraphs']}

    def quote(statement_id):
        if statement_id not in paragraphs:
            raise ContractError('Unknown, stale or out-of-scope review statement ID')
        return paragraphs[statement_id]

    requirements = [dict(quote=quote(row['statement_id']), explanation=row['explanation'])
                    for row in report['requirements']]
    findings = [dict(kind=row['kind'], requirement_quote=quote(row['statement_id']),
                     **{key: row[key] for key in ('explanation', 'expected', 'actual')})
                for row in report['findings']]
    counter = (dict(test_file=counterexample_file(identity, directory=counterexample_directory), test_ids=[])
               if report.get('counterexample', False) else None)
    return dict(schema_version=1, binding=dict(identity), verdict=report['verdict'],
                requirements=requirements, findings=findings, counterexample=counter)
