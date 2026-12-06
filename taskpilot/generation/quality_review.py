"""Thin model review protocol; identity, exact quotations and test paths are host-owned."""

import hashlib
import re

from taskpilot.contracts import ContractError, validate_document
from taskpilot.generation.environments import encoded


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


def normalize(report, identity, index, *, counterexample_directory=None):
    """Build a canonical-report draft. Empty test IDs require independent replay.

    The draft is never persisted as a valid quality-report. The gate fills actual
    discovered IDs and validates the final v1 audit, or archives an incomplete
    result with no canonical report when discovery/execution cannot complete.
    """
    validate_document('quality-review', report)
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
