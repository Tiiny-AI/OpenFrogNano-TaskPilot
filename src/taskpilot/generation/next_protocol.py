"""Trusted, stdlib-only protocol 2 normalization, shared with collectors.

Protocol selection and identity come exclusively from the caller. This module
never imports candidate repository code or turns a model claim into evidence.
"""

import base64
from copy import deepcopy
import hashlib
import json
import re


ROLE_FILES = {
    'issue': ({'problem_statement.md', 'issue.json'}, {'problem_statement.md', 'issue.json'}),
    'tests': ({'tests.json'}, {'tests.json', 'hidden-tests.patch'}),
    'gold': ({'gold.json', 'implementation.patch'}, {'gold.json', 'implementation.patch'}),
    'quality': ({'review.json'}, {'review.json', 'counterexample.py'}),
    'post_review': ({'review.json'}, {'review.json', 'counterexample.py'}),
    'refinement_check': ({'review.json'}, {'review.json', 'counterexample.py'}),
}


class ProtocolError(ValueError):
    def __init__(self, message, code='invalid_schema', recoverable=True):
        super().__init__(message)
        self.code, self.recoverable = code, recoverable


def _fail(message, code='invalid_schema', recoverable=True):
    raise ProtocolError(message, code, recoverable)


def _object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            _fail('Duplicate JSON key: ' + key)
        result[key] = value
    return result


def decode(raw):
    try:
        return json.loads(raw, object_pairs_hook=_object,
            parse_constant=lambda value: _fail('Nonfinite JSON'))
    except (UnicodeError, ValueError) as exc:
        if isinstance(exc, ProtocolError):
            raise
        _fail('Invalid JSON: ' + str(exc))


def encoded(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + '\n').encode('utf-8')


def fields(value, required, optional=()):
    if not isinstance(value, dict) or not set(required) <= set(value) <= set(required) | set(optional):
        _fail('Missing or unknown fields; required=' + repr(sorted(required)))


def text(value):
    if not isinstance(value, str) or not value.strip() or '\x00' in value:
        _fail('Expected nonempty text')
    return value


def strings(value, empty=False, *, unique=True):
    if not isinstance(value, list) or not empty and not value:
        _fail('Expected string list')
    for item in value:
        text(item)
    if unique and len(set(value)) != len(value):
        _fail('Duplicate list entry')
    return value


def _metadata(value, key, expected, audit):
    if key in value:
        # bool is not a schema version, even though bool is an int in Python.
        if type(value[key]) is not type(expected) or encoded(value[key]) != encoded(expected):
            _fail('Conflicting ' + key, 'metadata_conflict')
    else:
        value[key] = deepcopy(expected)
        audit.append(key)


def _binding(value, context, audit):
    if 'binding' in context:
        _metadata(value, 'binding', context['binding'], audit)
    elif 'binding' in value:
        _fail('Binding supplied without trusted identity', 'metadata_conflict')


def _current(context):
    if 'current_statement_ids' in context:
        return set(strings(context['current_statement_ids']))
    return {row['statement_id'] for source in context.get('statement_index', {}).get('statements', [])
            if source['source'] == 'current' for row in source['paragraphs']}


def _references(refs, allowed):
    if not set(strings(refs)) <= set(allowed):
        _fail('Unknown or stale reference', 'unknown_reference')


def role_document(role, raw, context, audit):
    """Validate declarations separately from patches, which the collector creates."""
    value = decode(raw)
    required = {'issue': {'category', 'rationale'},
                'tests': {'hidden_test_files', 'requirements_coverage', 'issue_assessment'},
                'gold': {'implementation_files'}}[role]
    optional = {'schema_version', 'binding'} | ({'repair_explanation'} if role == 'gold' else set())
    fields(value, required, optional)
    _metadata(value, 'schema_version', 1, audit)
    _binding(value, context, audit)
    if role == 'issue':
        text(value['category'])
        text(value['rationale'])
        if 'allowed_categories' in context and value['category'] not in context['allowed_categories']:
            _fail('Invalid category')
    elif role == 'gold':
        strings(value['implementation_files'])
        if 'repair_explanation' in value:
            text(value['repair_explanation'])
    else:
        assessment = value['issue_assessment']
        fields(assessment, {'decision', 'reason'}, {'quotes'})
        if assessment['decision'] not in {'accept', 'solution_disclosure', 'underspecified', 'uncertain'}:
            _fail('Invalid issue assessment decision')
        text(assessment['reason'])
        quotes = strings(assessment.get('quotes', []), empty=True)
        if quotes:
            statement = context.get('problem_statement')
            if not isinstance(statement, str):
                _fail('Missing trusted problem statement', 'invalid_context', False)
            if any(quote not in statement for quote in quotes):
                _fail('Issue assessment quote is not in the frozen statement', 'unknown_reference')
        if assessment['decision'] == 'solution_disclosure' and not quotes:
            _fail('Solution disclosure requires a literal statement quote')
        accept = assessment['decision'] == 'accept'
        strings(value['hidden_test_files'], empty=not accept)
        coverage = value['requirements_coverage']
        if not isinstance(coverage, list) or accept and not coverage:
            _fail('Missing requirement coverage')
        for row in coverage:
            fields(row, {'requirement', 'tests'})
            text(row['requirement'])
            strings(row['tests'])
    return value


def _generation(role, files, context, audit):
    name = role + '.json'
    value = role_document(role, files[name], context, audit)
    if role == 'issue':
        text(files['problem_statement.md'].decode('utf-8'))
        expected = context.get('statement_sha256')
        if expected is not None and hashlib.sha256(files['problem_statement.md']).hexdigest() != expected:
            _fail('Frozen statement SHA mismatch', 'integrity_error', False)
    elif role == 'gold':
        text(files['implementation.patch'].decode('utf-8'))
    else:
        required = value['issue_assessment']['decision'] == 'accept' or bool(value['hidden_test_files'])
        if required and 'hidden-tests.patch' not in files:
            _fail('Missing hidden test patch', 'missing_required_artifacts')
        if 'hidden-tests.patch' in files:
            if not value['hidden_test_files']:
                _fail('Undeclared hidden test patch', 'unexpected_artifacts')
            text(files['hidden-tests.patch'].decode('utf-8'))
    files[name] = encoded(value)


def _review(files, context, audit):
    versions = {'quality-review': 2, 'quality-review-planned': 3, 'quality-review-planned-v4': 4}
    kind = context.get('quality_review_kind', 'quality-review')
    if kind not in versions:
        _fail('Unknown trusted quality review kind', 'invalid_context', False)
    value = decode(files['review.json'])
    extra = {'task_type_id'} if versions[kind] >= 3 else set()
    fit = {'assigned_type_fit', 'type_fit_reason', 'type_fit_statement_ids'} if versions[kind] == 4 else set()
    required = {'verdict', 'requirements', 'findings'} | fit
    if versions[kind] == 3:
        required.add('task_type_id')
    fields(value, required, {'schema_version', 'counterexample'} | extra)
    _metadata(value, 'schema_version', versions[kind], audit)
    if value['verdict'] not in {'clean', 'defect', 'uncertain'}:
        _fail('Unknown quality verdict')
    if not isinstance(value['requirements'], list) or not value['requirements'] or not isinstance(value['findings'], list):
        _fail('Invalid quality requirements/findings')
    current = _current(context)
    for row in value['requirements']:
        fields(row, {'statement_id', 'explanation'})
        _references([row['statement_id']], current)
        text(row['explanation'])
    for row in value['findings']:
        fields(row, {'kind', 'statement_id', 'explanation', 'expected', 'actual'})
        if row['kind'] not in {'gold_error', 'test_gap', 'contradiction', 'requirement_drift'}:
            _fail('Unknown finding kind')
        _references([row['statement_id']], current)
        for key in ('explanation', 'expected', 'actual'):
            text(row[key])
    counter = value.get('counterexample', False)
    if type(counter) is not bool:
        _fail('Counterexample flag must be boolean')
    proof = any(row['kind'] in {'gold_error', 'test_gap'} for row in value['findings'])
    if (value['verdict'] == 'clean' and (value['findings'] or counter)
            or value['verdict'] != 'clean' and 'counterexample' not in value
            or value['verdict'] == 'defect' and not value['findings']
            or proof and (not counter or value['verdict'] != 'defect')
            or counter and (not proof or value['verdict'] != 'defect')):
        _fail('Quality verdict/proof conflict')
    if counter != ('counterexample.py' in files):
        _fail('Missing or undeclared counterexample')
    if 'task_type_id' in value and value['task_type_id'] is not None:
        if value['task_type_id'] not in context.get('task_type_ids', []):
            _fail('Unknown task type', 'unknown_reference')
    if fit:
        if value['assigned_type_fit'] not in {'match', 'mismatch', 'uncertain'}:
            _fail('Invalid assigned type fit')
        text(value['type_fit_reason'])
        _references(value['type_fit_statement_ids'], current)
    files['review.json'] = encoded(value)


def canonicalize_files(role, files, context):
    """Normalize only host-owned metadata; never fix missing semantic fields."""
    try:
        return _canonicalize_files(role, files, context)
    except ProtocolError:
        raise
    except (KeyError, TypeError, AttributeError, ValueError) as exc:
        _fail('Invalid wire fields: ' + str(exc))


def _canonicalize_files(role, files, context):
    if role not in ROLE_FILES or not isinstance(context, dict):
        _fail('Unsupported role or context', 'invalid_context', False)
    if not isinstance(files, dict) or any(not isinstance(name, str) or not isinstance(raw, bytes)
                                          for name, raw in files.items()):
        _fail('Invalid file map', 'integrity_error', False)
    required, allowed = ROLE_FILES[role]
    if not required <= set(files):
        _fail('Missing required artifacts: ' + repr(sorted(required - set(files))), 'missing_required_artifacts')
    if not set(files) <= allowed:
        _fail('Unexpected artifacts: ' + repr(sorted(set(files) - allowed)), 'unexpected_artifacts')
    result, minted = dict(files), []
    if role in {'issue', 'tests', 'gold'}:
        _generation(role, result, context, minted)
    else:
        _review(result, context, minted)
    return result, dict(protocol_version=2, role=role, minted_metadata=minted,
        raw_digests={name: hashlib.sha256(raw).hexdigest() for name, raw in files.items()},
        canonical_digests={name: hashlib.sha256(raw).hexdigest() for name, raw in result.items()})


def normalize_export(result, spec):
    """Collector hook: preserve wire bytes in the envelope, not standard files."""
    _spec(spec)
    raw = _export_files(result)
    canonical, audit = canonicalize_files(spec['role'], raw, spec['context'])
    output = dict(result, files=[dict(name=name, content_b64=base64.b64encode(data).decode('ascii'),
                                    sha256=hashlib.sha256(data).hexdigest())
                                for name, data in sorted(canonical.items())],
        raw_files=deepcopy(result['files']), normalization_audit=audit,
        artifact_submission=dict(version=2, role=spec['role'], input_digest=spec['input_digest']))
    return output


def _spec(spec):
    if not isinstance(spec, dict) or set(spec) != {'version', 'role', 'input_digest', 'context'}:
        _fail('Invalid trusted submission spec fields', 'invalid_context', False)
    if (type(spec['version']) is not int or spec['version'] != 2
            or not isinstance(spec['role'], str) or spec['role'] not in ROLE_FILES):
        _fail('Invalid trusted submission spec', 'invalid_context', False)
    if not isinstance(spec['input_digest'], str) or not re.fullmatch('[0-9a-f]{64}', spec['input_digest']) or not isinstance(spec['context'], dict):
        _fail('Invalid trusted submission identity', 'invalid_context', False)


def _export_files(result):
    if not isinstance(result, dict) or type(result.get('export_version')) is not int or result['export_version'] != 1:
        _fail('Invalid export version', 'integrity_error', False)
    if result.get('status') != 'exported':
        recoverable = result.get('recoverable', result.get('status') == 'invalid_candidate')
        _fail(result.get('error', 'Collector failed'), result.get('error_code', result.get('status', 'integrity_error')), recoverable)
    if not isinstance(result.get('files'), list):
        _fail('Invalid export files', 'integrity_error', False)
    files = {}
    for row in result['files']:
        if not isinstance(row, dict) or set(row) != {'name', 'content_b64', 'sha256'}:
            _fail('Invalid export file envelope', 'integrity_error', False)
        name = row['name']
        if not isinstance(name, str) or name in files:
            _fail('Invalid/duplicate export name', 'integrity_error', False)
        try:
            raw = base64.b64decode(row['content_b64'], validate=True)
        except (ValueError, TypeError) as exc:
            _fail('Invalid base64: ' + str(exc), 'integrity_error', False)
        if hashlib.sha256(raw).hexdigest() != row['sha256']:
            _fail('Export SHA mismatch', 'integrity_error', False)
        files[name] = raw
    return files


def validate_export(export, spec):
    """Hermes callback. Canonical output must equal normalization of retained wire."""
    try:
        _spec(spec)
        # Hermes passes the terminal export wrapper; direct inner calls remain
        # useful for host tests and archival validation. Wrapper success alone
        # is never acceptance of its inner export.
        if isinstance(export, dict) and 'output' in export:
            if (export.get('passed') is not True or type(export.get('exit_code')) is not int
                    or export['exit_code'] != 0 or export.get('status') != 'passed'):
                _fail('Outer export failed', 'integrity_error', False)
            export = export['output']
        if isinstance(export, str):
            try:
                export = decode(export)
            except ProtocolError as exc:
                _fail('Invalid export envelope JSON: ' + str(exc), 'integrity_error', False)
        canonical = _export_files(export)
        marker = dict(version=2, role=spec['role'], input_digest=spec['input_digest'])
        if export.get('artifact_submission') != marker:
            _fail('Submission context mismatch', 'integrity_error', False)
        raw = _export_files(dict(export_version=1, status='exported', files=export.get('raw_files')))
        context = spec['context']
        try:
            expected, audit = canonicalize_files(spec['role'], raw, context)
        except (ValueError, KeyError, TypeError, UnicodeError) as exc:
            _fail('Export normalization failed: ' + str(exc), 'integrity_error', False)
        if canonical != expected or export.get('normalization_audit') != audit:
            _fail('Canonical export differs from trusted normalization', 'integrity_error', False)
        return dict(accepted=True, artifact_digests=audit['canonical_digests'])
    except (ProtocolError, UnicodeError, KeyError, TypeError, ValueError) as exc:
        return dict(accepted=False, recoverable=getattr(exc, 'recoverable', True),
                    error=str(exc), error_code=getattr(exc, 'code', 'invalid_schema'))
