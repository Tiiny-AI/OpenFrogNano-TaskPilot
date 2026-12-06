"""Strict bounded JSON protocols and immutable artifact bindings (no backend imports)."""

import hashlib
import json
import os
from pathlib import Path
import stat
from urllib.parse import urlsplit

from taskpilot.contracts.shapes import ABS_ARTIFACT, ContractError, SHAPES, _shape

CONTEXT_BYTES = 256 * 1024
EVIDENCE_BYTES = 32 * 1024 * 1024
SOURCE_BYTES = 32 * 1024 * 1024
SOURCE_TOTAL_BYTES = 512 * 1024 * 1024
CONFIG_BYTES = 32 * 1024


def sha256(raw):
    return hashlib.sha256(raw).hexdigest()


def json_bytes(data):
    return (json.dumps(data, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + '\n').encode('utf-8')


def _pairs(items):
    result = {}
    for key, value in items:
        if key in result:
            raise ContractError('JSON contains duplicate keys')
        result[key] = value
    return result


def _constant(_):
    raise ContractError('JSON nonfinite constants are forbidden')


def strict_json(raw, limit):
    if len(raw) > limit:
        raise ContractError('JSON exceeds byte limit')
    try:
        value = json.loads(raw, object_pairs_hook=_pairs, parse_constant=_constant)
    except (ValueError, UnicodeError, RecursionError):
        raise ContractError('Invalid strict JSON document') from None
    # Reject finite-looking JSON literals that overflow Python's float parser.
    def walk(item, depth=0):
        import math
        if depth > 32:
            raise ContractError('JSON nesting exceeds limit')
        if isinstance(item, float) and not math.isfinite(item):
            raise ContractError('JSON numbers must be finite')
        if isinstance(item, dict):
            for child in item.values():
                walk(child, depth + 1)
        elif isinstance(item, list):
            for child in item:
                walk(child, depth + 1)
    walk(value)
    return value


def read_bytes(path, limit):
    """Bound reads and reject special files without blocking on a FIFO."""
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK)
        with os.fdopen(fd, 'rb') as stream:
            info = os.fstat(stream.fileno())
            if not stat.S_ISREG(info.st_mode) or info.st_size > limit:
                raise ContractError('Artifact must be a bounded regular file')
            raw = stream.read(limit + 1)
    except OSError:
        raise ContractError('Cannot read analysis artifact') from None
    if len(raw) > limit:
        raise ContractError('Artifact exceeds byte limit')
    return raw


def read_document(path, limit):
    raw = read_bytes(path, limit)
    return strict_json(raw, limit), raw


def artifact_bytes(ref, limit):
    _shape(ref, ABS_ARTIFACT, 'artifact')
    raw = read_bytes(ref['path'], limit)
    if sha256(raw) != ref['sha256']:
        raise ContractError('Analysis artifact SHA256 mismatch')
    return raw


def _limits(value, spec):
    if isinstance(value, str) and len(value) > spec.get('maxLength', 4096):
        raise ContractError('Analysis string exceeds length limit')
    if isinstance(value, list):
        if len(value) > spec.get('maxItems', 2000):
            raise ContractError('Analysis array exceeds item limit')
        for item in value:
            _limits(item, spec['items'])
    elif isinstance(value, dict):
        for key, child in value.items():
            _limits(child, spec['properties'][key])


def check_analysis_document(kind, data):
    """Called lazily by the canonical contract checker; does not resolve files."""
    _shape(data, SHAPES[kind], kind)
    _limits(data, SHAPES[kind])
    cap = {'validation-evidence': EVIDENCE_BYTES, 'proposer-context': CONTEXT_BYTES,
           'analysis-config': CONFIG_BYTES}[kind]
    if len(json_bytes(data)) > cap:
        raise ContractError('Analysis document exceeds size limit')
    if kind == 'validation-evidence':
        _check_evidence(data)
    elif kind == 'proposer-context':
        _check_context(data)
    else:
        _check_config(data)


def _check_evidence(data):
    ids = [task['task_id'] for task in data['tasks']]
    if len(set(ids)) != len(ids) or set(ids) != set(data['expected_task_ids']):
        raise ContractError('Evidence task membership differs from expected_task_ids')
    for task in data['tasks']:
        seeds = [attempt['seed'] for attempt in task['attempts']]
        if len(set(seeds)) != len(seeds) or set(seeds) != set(data['seeds']):
            raise ContractError('Evidence requires exactly one terminal attempt per configured seed and task')
        for attempt in task['attempts']:
            score, outcome = attempt['raw_score'], attempt['outcome']
            if outcome == 'pass' and score != 1:
                raise ContractError('Pass requires raw_score=1')
            if outcome == 'failure' and score != 0:
                raise ContractError('Failure requires raw_score=0')
            if outcome in {'budget_failure', 'protocol_failure'} and score not in (None, 0, 1):
                raise ContractError('Budget/protocol diagnostic score must be binary or null')
            # infra_error may retain any diagnostic [0,1] score; it never contributes to pass@1.


def check_evidence(data):
    check_analysis_document('validation-evidence', data)
    return data


def _check_context(data):
    types = data['task_types']
    by_type = {item['type_id']: set(item['task_ids']) for item in types}
    if len(by_type) != len(types):
        raise ContractError('Context contains duplicate task types')
    all_ids = [task_id for item in types for task_id in item['task_ids']]
    if len(set(all_ids)) != len(all_ids):
        raise ContractError('Context task types must form a disjoint classification')
    total = 0
    for objective in data['objectives']:
        type_id = objective['type_id']
        if type_id not in by_type or not set(objective['evidence_task_ids']) <= by_type[type_id]:
            raise ContractError('Objective cites an unknown task or incompatible task type')
        if not objective['failure_hypothesis'].startswith('UNPROVEN: '):
            raise ContractError('Failure hypotheses must be explicitly marked UNPROVEN')
        total += sum(len(objective[key]) for key in ('goal', 'failure_hypothesis', 'example'))
    if total > 48000:
        raise ContractError('Context objective text exceeds total length limit')


def check_context(data):
    check_analysis_document('proposer-context', data)
    return data


def _check_config(data):
    endpoint = data['analyst']['endpoint']
    try:
        url = urlsplit(endpoint)
        url.port  # Force validation of malformed or out-of-range ports.
        valid = (url.scheme in {'http', 'https'} and url.hostname and url.username is None
                 and url.password is None and '?' not in endpoint and '#' not in endpoint
                 and not any(character.isspace() or ord(character) < 32 or ord(character) == 127
                             for character in endpoint))
    except ValueError:
        valid = False
    if not valid:
        raise ContractError('Analyst endpoint must be explicit HTTP(S), without credentials, query or fragment')
    if any('\r' in data['analyst'][key] or '\n' in data['analyst'][key]
           for key in ('endpoint', 'request_model')):
        raise ContractError('Invalid analyst endpoint/model')


def load_config(path):
    data, raw = read_document(path, CONFIG_BYTES)
    check_analysis_document('analysis-config', data)
    return data, raw


def load_evidence(ref):
    raw = artifact_bytes(ref, EVIDENCE_BYTES)
    data = strict_json(raw, EVIDENCE_BYTES)
    check_evidence(data)
    # A source is explicitly supplied by the normalizer, never inferred/imported.
    seen, total = set(), 0
    for task in data['tasks']:
        for attempt in task['attempts']:
            source = attempt['source_ref']
            identity = (source['path'], source['sha256'])
            if identity not in seen:
                source_raw = artifact_bytes(source, SOURCE_BYTES)
                total += len(source_raw)
                if total > SOURCE_TOTAL_BYTES:
                    raise ContractError('Evidence source artifacts exceed total byte limit')
                seen.add(identity)
    return data, raw


def load_context(ref, checkpoint=None):
    """Validate a frozen ABS_ARTIFACT context, optionally binding the solver path.

    A revision is an operator attestation, not a verified hash of model weights.
    No model directory/weight is opened, and no inference is performed.
    """
    raw = artifact_bytes(ref, CONTEXT_BYTES)
    data = strict_json(raw, CONTEXT_BYTES)
    check_context(data)
    check_solver_checkpoint(data['binding']['solver'], checkpoint)
    return data


def check_solver_checkpoint(solver, checkpoint):
    """Compare declared paths only; revision remains an operator attestation."""
    if checkpoint is not None:
        if not Path(checkpoint).is_absolute():
            raise ContractError('Expected solver checkpoint must be absolute')
        if Path(solver['checkpoint']).resolve() != Path(checkpoint).resolve():
            raise ContractError('Proposer context solver checkpoint does not match the run')
