"""Portable batch-planning JSON schemas; deliberately no contracts imports."""


def _object(properties, required=None, *, additional=False):
    return dict(type='object', properties=properties,
                required=list(properties) if required is None else required,
                additionalProperties=additional)


def _array(items, *, minimum=0, maximum=2000, unique=False):
    return dict(type='array', items=items, minItems=minimum, maxItems=maximum,
                uniqueItems=unique)


VERSION = dict(type='integer', const=1)
ID = dict(type='string', minLength=1, maxLength=128,
          pattern=r'^[A-Za-z0-9][A-Za-z0-9_.:-]*$')
TEXT = dict(type='string', minLength=1, maxLength=16000, pattern=r'\S')
ABSOLUTE = dict(type='string', minLength=1, maxLength=4096,
                pattern=r'^/[^\x00]*$')
REF = _object(dict(path=ABSOLUTE,
                   sha256=dict(type='string', pattern=r'^[a-f0-9]{64}$')))
POSITIVE = dict(type='integer', minimum=1, maximum=1000000)
BINDINGS = _object({key: REF for key in
                    ('profile_ref', 'targets_ref', 'catalog_ref', 'context_ref')})

DOCUMENTS = {
    'batch-planning-config': _object(dict(
        schema_version=VERSION, **BINDINGS['properties'], target_selected=POSITIVE,
        planner=_object(dict(
            endpoint=dict(type='string', minLength=1, maxLength=4096),
            request_model=dict(type='string', minLength=1, maxLength=256, pattern=r'\S'),
            credential_env=dict(oneOf=[dict(type='null'), dict(type='string',
                pattern=r'^[A-Za-z_][A-Za-z0-9_]*$', maxLength=128)]),
            max_tokens=dict(type='integer', minimum=1, maximum=131072),
            timeout_seconds=dict(type='number', exclusiveMinimum=0, maximum=3600),
            temperature=dict(type='number', const=0),
            reasoning_effort=dict(type='string', minLength=1, maxLength=64,
                                  pattern=r'^[A-Za-z0-9_-]+$')),
            required=['endpoint', 'request_model', 'credential_env', 'max_tokens',
                      'timeout_seconds', 'temperature']))),
    'planning-profile': _object(dict(schema_version=VERSION, profile_id=ID,
        adapter_id=ID, solver_id=ID, settings=_object({}, [], additional=True))),
    'planning-targets': _object(dict(schema_version=VERSION,
        tasks=_array(_object(dict(task_id=ID, statement={**TEXT, 'maxLength': 262144}, evidence=TEXT),
                             ['task_id', 'statement']), minimum=1))),
    'planning-catalog': _object(dict(schema_version=VERSION,
        environments=_array(_object(dict(environment_id=ID, adapter_id=ID,
            description=TEXT, capabilities=_array(TEXT, minimum=1, unique=True),
            readiness=dict(type='string', enum=['passed', 'unknown', 'blocked']),
            source_ref=REF)), maximum=20000))),
    'batch-taxonomy': _object(dict(schema_version=VERSION,
        types=_array(_object(dict(type_id=ID, name=TEXT, definition=TEXT,
            includes=_array(TEXT, minimum=1, maximum=64, unique=True),
            excludes=_array(TEXT, maximum=64, unique=True),
            evidence_task_ids=_array(ID, minimum=1, unique=True))), minimum=1, maximum=128),
        task_assignments=_array(_object(dict(task_id=ID, type_id=ID)), minimum=1),
        unknown_task_ids=_array(ID, unique=True),
        limitations=_array(TEXT, minimum=1, maximum=64, unique=True))),
    'batch-plan': _object(dict(schema_version=VERSION,
        directions=_array(_object(dict(direction_id=ID, type_id=ID, quota=POSITIVE,
            environment_ids=_array(ID, minimum=1, unique=True),
            author_brief=TEXT, rationale=TEXT)), minimum=1, maximum=128),
        coverage_gaps=_array(_object(dict(type_id=ID, reason=TEXT)), maximum=128),
        limitations=_array(TEXT, minimum=1, maximum=64, unique=True))),
    'batch-plan-manifest': _object(dict(schema_version=VERSION,
        bindings=BINDINGS, target_selected=POSITIVE, taxonomy_ref=REF, plan_ref=REF)),
}

DOCUMENTS['batch-planning-config']['properties']['candidates_per_type'] = dict(
    type='integer', minimum=1, maximum=100)
DOCUMENTS['batch-plan-manifest']['properties']['retrieval_ref'] = REF

# Full standalone schemas, also accepted by the host's document registry.
for _name, _schema in DOCUMENTS.items():
    _schema.update({'$schema': 'https://json-schema.org/draft/2020-12/schema',
                    'title': _name})

# Version 2 is opt-in by document version; v1 shapes and semantics stay frozen.
from copy import deepcopy

V2 = dict(type='integer', const=2)
PROBABILITY = dict(type='number', exclusiveMinimum=0, maximum=1)
SAMPLING = _object(dict(priority_mass=PROBABILITY, priority_min=PROBABILITY,
                        priority_max=PROBABILITY))
config2 = deepcopy(DOCUMENTS['batch-planning-config'])
config2['properties'].update(schema_version=V2,
    candidates_per_type=dict(type='integer', minimum=1, maximum=300),
    direction_concurrency=dict(type='integer', minimum=1, maximum=128),
    sampling=SAMPLING,
    token_budget=_object(dict(tokenizer_path=ABSOLUTE, context_tokens=POSITIVE)),
    taxonomy_reuse=_object(dict(taxonomy_ref=REF, targets_ref=REF)))
config2['required'] += ['token_budget']
DOCUMENTS['batch-planning-config-v2'] = config2
allocation2 = deepcopy(DOCUMENTS['batch-plan'])
allocation2['properties']['schema_version'] = V2
row = allocation2['properties']['directions']['items']
row['properties'].pop('environment_ids')
row['required'].remove('environment_ids')
DOCUMENTS['batch-plan-v2'] = allocation2
DOCUMENTS['direction-environment-review'] = _object(dict(schema_version=VERSION,
    type_id=ID, assessments=_array(_object(dict(environment_id=ID,
        decision=dict(type='string', enum=['recommended', 'uncertain', 'incompatible']),
        reason=TEXT)), maximum=300),
    capability_summary=_array(TEXT, maximum=64), limitations=_array(TEXT, minimum=1, maximum=64)))
DOCUMENTS['batch-environment-reviews'] = _object(dict(schema_version=VERSION,
    reviews=_array(DOCUMENTS['direction-environment-review'], minimum=1, maximum=128)))
DOCUMENTS['batch-environment-pools'] = _object(dict(schema_version=VERSION, sampling=SAMPLING,
    eligible_environment_ids=_array(ID, maximum=20000, unique=True),
    directions=_array(_object(dict(type_id=ID,
        priority=_array(ID, maximum=300, unique=True),
        exploration=_array(ID, maximum=20000, unique=True),
        excluded=_array(ID, maximum=20000, unique=True))), minimum=1, maximum=128)))
DOCUMENTS['batch-plan-manifest-v2'] = _object(dict(schema_version=V2,
    bindings=BINDINGS, target_selected=POSITIVE, implementation=dict(type='string', const='offline-planner-v2'),
    **{key: REF for key in ('config_ref', 'taxonomy_ref', 'retrieval_ref', 'reviews_ref',
                            'pools_ref', 'plan_ref', 'summary_ref', 'metrics_ref', 'report_ref')}))
for _name in ('batch-planning-config-v2', 'batch-plan-v2', 'direction-environment-review',
              'batch-environment-reviews', 'batch-environment-pools', 'batch-plan-manifest-v2'):
    DOCUMENTS[_name].update({'$schema': 'https://json-schema.org/draft/2020-12/schema', 'title': _name})
