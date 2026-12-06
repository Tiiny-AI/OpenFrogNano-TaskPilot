"""Canonical exchange v1/config v2 shapes and a standard-library checker for this fixed vocabulary.

These definitions can be exported as JSON Schema. This is deliberately not a
general JSON Schema implementation; semantic and file checks live in bundle.py.
"""

from copy import deepcopy
import math
import re


class ContractError(ValueError):
    """Invalid protocol data, identity, or referenced file."""


def obj(**properties):
    return {
        "type": "object", "properties": properties,
        "required": list(properties), "additionalProperties": False,
    }


TEXT = {"type": "string", "minLength": 1, "pattern": r"\S"}
ID = {"type": "string", "pattern": r"^[A-Za-z0-9][A-Za-z0-9_.-]*(?![\s\S])"}
REV = {"type": "integer", "minimum": 1}
PARENT = {"type": ["integer", "null"], "minimum": 1}
VERSION = {"type": "integer", "const": 1}
CONFIG_VERSION = {"type": "integer", "const": 2}
SHA = {"type": "string", "pattern": r"^[0-9a-f]{64}(?![\s\S])"}
COMMIT = {"type": "string", "pattern": r"^[0-9a-f]{40}(?![\s\S])"}
RELATIVE = {
    "type": "string",
    "pattern": r"^(?!/)(?!.*(?:^|/)\.\.?(?:/|$))(?!.*//)(?!.*\\)[^\x00-\x1f\x7f]+(?<!/)(?![\s\S])",
}
ABSOLUTE = {
    "type": "string",
    "pattern": r"^(?!.*(?:^|/)\.\.?(?:/|$))(?!.*//)(?!.*\\)/(?:[^\x00-\x1f\x7f/]+(?:/[^\x00-\x1f\x7f/]+)*)?(?![\s\S])",
}
IMAGE = {
    "type": "string",
    "pattern": r"^[^\s@]+@sha256:[0-9a-f]{64}(?![\s\S])",
}
ARTIFACT = obj(path=RELATIVE, sha256=SHA)
CONTEXT_REF = obj(path=RELATIVE, sha256=SHA, scope={"type": "string", "enum": ["bundle", "run"]})
RESOURCE_REF = obj(resource_id=ID, revision=REV, path=RELATIVE)
ENV_REF = obj(environment_id=ID, revision=REV, path=RELATIVE, sha256=SHA)
TEST_IDS = {"type": "array", "items": TEXT, "minItems": 1, "uniqueItems": True}
COUNT = {"type": "integer", "minimum": 0}
BOOL = {"type": "boolean"}
ABS_ARTIFACT = obj(path=ABSOLUTE, sha256=SHA)


def array(items, *, nonempty=False, unique=False):
    return {"type": "array", "items": items, **({"minItems": 1} if nonempty else {}),
            **({"uniqueItems": True} if unique else {})}


def nullable(spec):
    return {**spec, "type": [spec["type"], "null"]}


def choices(*values):
    return {"type": "string", "enum": list(values)}


TASK_CATEGORIES = ("bug_fix", "feature_request", "refactor", "dependency_migration", "performance_optimization")


SAMPLING = obj(
    temperature={"type": "number", "minimum": 0, "maximum": 2},
    top_p={"type": "number", "exclusiveMinimum": 0, "maximum": 1}, top_k=COUNT,
)
BUDGET = obj(max_context_tokens=REV, max_tokens_per_turn=REV, max_turns=REV, max_time_seconds=REV)
CREDENTIAL_ENV = nullable({"type": "string", "pattern": r"^[A-Za-z_][A-Za-z0-9_]*(?![\s\S])"})
TEACHER_SAMPLING = obj(**{key: nullable(value) for key, value in SAMPLING['properties'].items()})
TEACHER_SAMPLING['required'] = []
REASONING = obj(effort=choices('none', 'minimal', 'low', 'medium', 'high', 'xhigh', 'max'),
                summary=nullable(choices('auto', 'concise', 'detailed', None)))
REASONING['required'] = ['effort']
END_REASON = choices("final", "max_context", "max_tokens", "max_turns", "max_time", "protocol_failure", "infra_error")
ERROR = obj(kind=choices("task_failure", "protocol_failure", "infra_error", "invalid_task", "quality_rejection", "budget_exhausted"), code=ID, message=TEXT)
FILE_LIST = array(ARTIFACT, nonempty=True)
TASK_IDENTITY = dict(task_id=ID, task_revision=REV, task_sha256=SHA)
RUN_SHAPE = obj(
    config_version=CONFIG_VERSION, run_id=ID,
    source_ref=obj(path=ABSOLUTE, snapshot_id=ID),
    inputs=obj(checkpoint=ABSOLUTE, environment_index=ABS_ARTIFACT),
    generation=obj(
        model_name=TEXT,
        deployment_version=nullable(TEXT),
        endpoint=TEXT, request_model=TEXT,
        api_mode=choices('chat_completions', 'responses'),
        credential_env=CREDENTIAL_ENV, reasoning=nullable(REASONING),
        sampling=nullable(TEACHER_SAMPLING), max_tokens=nullable(REV),
        max_context_tokens=nullable(REV), seed_bank=nullable(ABS_ARTIFACT), timeout_seconds=REV,
        max_total_tokens=nullable(REV), max_turns=nullable(REV), max_time_seconds=REV,
    ),
    author_environment=obj(
        allowed_categories=array(choices(*TASK_CATEGORIES), nonempty=True, unique=True),
        allowed_new_hidden_test_pattern=TEXT, cpus=REV, memory_mib=REV,
        command_timeout_seconds=REV, tool_timeout_seconds=REV,
    ),
    validation=obj(timeout_seconds=REV),
    calibration=obj(N=REV, sampling=SAMPLING, seeds=array(COUNT, nonempty=True, unique=True), budget=BUDGET),
    admission=obj(iteration={"type": "integer", "minimum": 1, "maximum": 5}, target_task_count=REV),
    # Schema omission describes archived JSON; new run preparation writes False explicitly.
    refinement=obj(enabled={"type": "boolean", "default": False}, max_revisions=REV,
                   prompt=ABS_ARTIFACT),
    execution=obj(
        generator_endpoint=TEXT, hermes_endpoint=TEXT, solver_endpoint=TEXT, grading_endpoint=TEXT,
        max_inflight_tasks=REV,
        ray_address=TEXT, control_node=TEXT, solver_nodes=array(TEXT, nonempty=True, unique=True),
        resources=obj(rollout_resource_name=TEXT, cpus_per_environment=REV),
    ),
)

SOLVER_FEEDBACK = obj(enabled=BOOL, tokenizer_path=ABSOLUTE,
    pool_per_band=REV, display_per_band=REV, refresh_seconds=REV,
    max_replacements_per_band=REV, token_budget=REV, seed=COUNT)
SOLVER_FEEDBACK['required'] = ['enabled']
RUN_SHAPE['properties']['solver_feedback'] = SOLVER_FEEDBACK

RUN_SHAPE['properties']['admission']['properties']['success_counts'] = array(REV, nonempty=True, unique=True)
RUN_SHAPE['properties']['admission']['properties']['min_final_successes'] = COUNT
RUN_SHAPE['properties']['admission']['properties']['require_final_majority'] = BOOL
RUN_SHAPE['properties']['admission']['properties']['success_metric'] = choices('non_truncated', 'graded_patch')
# Explicit thinking is an opt-in Chat Completions wire protocol. Omission keeps
# the existing local GLM/SGLang request and history representation unchanged.
RUN_SHAPE['properties']['generation']['properties']['thinking'] = nullable(BOOL)

# A reviewer override supplies a complete model configuration.
QUALITY_REVIEWER = deepcopy(RUN_SHAPE['properties']['generation'])
QUALITY_REVIEWER['required'].remove('max_context_tokens')
QUALITY_REVIEWER['required'].remove('seed_bank')
QUALITY = obj(
    enabled=BOOL, max_repairs={"type": "integer", "minimum": 0, "default": 1},
    max_post_review_repairs={"type": "integer", "minimum": 0, "default": 1},
    post_review_enabled={"type": "boolean", "default": False},
    refinement_check_enabled={"type": "boolean", "default": False},
    repair_after_admission_close=BOOL,
    prompts=obj(pre_review=ABS_ARTIFACT, post_review=ABS_ARTIFACT,
                refinement_check=ABS_ARTIFACT),
    reviewer=nullable(QUALITY_REVIEWER),
)
QUALITY['required'].remove('repair_after_admission_close')
QUALITY['required'].remove('max_post_review_repairs')
QUALITY['required'].remove('post_review_enabled')
QUALITY['required'].remove('refinement_check_enabled')
QUALITY['properties']['prompts']['required'].remove('post_review')
QUALITY['properties']['prompts']['required'].remove('refinement_check')
# An enabled post-review requires its prompt.
QUALITY['allOf'] = [{
    'if': dict(required=['post_review_enabled'], properties=dict(post_review_enabled=dict(const=True))),
    'then': dict(properties=dict(prompts=dict(required=['post_review']))),
}]
# The refinement-check requirement is conditional on the parent module below.
RUN_SHAPE['properties']['quality'] = QUALITY

DATA_PIPELINE_CONFIG = obj(schema_version=VERSION, mode=choices('issue_first'),
    prompts=obj(issue=ABS_ARTIFACT, rewrite=ABS_ARTIFACT, tests=ABS_ARTIFACT, gold=ABS_ARTIFACT))
RUN_SHAPE['properties']['data_pipeline'] = DATA_PIPELINE_CONFIG
RUN_SHAPE['required'].extend(['data_pipeline', 'quality'])
QUALITY['properties']['enabled'] = {'type': 'boolean', 'const': True}


QUALITY_BINDING = obj(
    **TASK_IDENTITY, grading_sha256=SHA, gold_patch_sha256=SHA,
    solver_patch_sha256=nullable(SHA), input_manifest_sha256=SHA,
)
QUALITY_FINDING = obj(
    kind=choices('gold_error', 'test_gap', 'contradiction', 'requirement_drift'),
    requirement_quote=TEXT, explanation=TEXT, expected=TEXT, actual=TEXT,
)
QUALITY_TEST_FILE = {**RELATIVE, 'pattern': (
    r"^(?!/)(?!.*(?:^|/)\.\.?(?:/|$))(?!.*(?:^|/)\.git(?:/|$))(?!.*//)(?!.*\\)"
    # The current grader compares non-NUL Git numstat paths literally. Keep
    # dedicated counterexample paths ASCII and quote-free until it supports -z.
    r"(?:[A-Za-z0-9_. -]+/)*test_taskpilot_quality_[A-Za-z0-9_. -]*\.py(?![\s\S])"
)}
QUALITY_COUNTEREXAMPLE = obj(test_file=QUALITY_TEST_FILE, test_ids=TEST_IDS)
QUALITY_REPORT = obj(
    schema_version=VERSION, binding=QUALITY_BINDING,
    verdict=choices('clean', 'defect', 'uncertain'),
    requirements=array(obj(quote=TEXT, explanation=TEXT), nonempty=True),
    findings=array(QUALITY_FINDING), counterexample=nullable(QUALITY_COUNTEREXAMPLE),
)
# Export the same verdict/proof conditions checked by validate_document below.
QUALITY_REPORT['allOf'] = [
    {'if': {'properties': {'verdict': {'const': 'clean'}}},
     'then': {'properties': {'findings': {'maxItems': 0}, 'counterexample': {'type': 'null'}}}},
    {'if': {'properties': {'verdict': {'const': 'defect'}}},
     'then': {'properties': {'findings': {'minItems': 1}}}},
    {'if': {'properties': {'findings': {'contains': {
        'properties': {'kind': {'enum': ['gold_error', 'test_gap']}}, 'required': ['kind']}}}},
     'then': {'properties': {'counterexample': QUALITY_COUNTEREXAMPLE}}},
]

# Model-facing v2 has no host identity, literal quotations or pytest inventory.
STATEMENT_ID = {'type': 'string', 'pattern': r'^[COP][0-9a-f]{12}-[0-9]{3,}(?![\s\S])'}
QUALITY_REVIEW = obj(
    schema_version={'type': 'integer', 'const': 2}, verdict=choices('clean', 'defect', 'uncertain'),
    requirements=array(obj(statement_id=STATEMENT_ID, explanation=TEXT), nonempty=True),
    findings=array(obj(kind=QUALITY_FINDING['properties']['kind'], statement_id=STATEMENT_ID,
                       explanation=TEXT, expected=TEXT, actual=TEXT)),
    counterexample=BOOL,
)
QUALITY_REVIEW['required'].remove('counterexample')
QUALITY_REVIEW['allOf'] = [
    {'if': {'properties': {'verdict': {'const': 'clean'}}},
     'then': {'properties': {'findings': {'maxItems': 0}, 'counterexample': {'const': False}}},
     'else': {'required': ['counterexample']}},
    {'if': {'properties': {'verdict': {'const': 'defect'}}},
     'then': {'properties': {'findings': {'minItems': 1}}}},
    {'if': {'properties': {'findings': {'contains': {
        'properties': {'kind': {'enum': ['gold_error', 'test_gap']}}, 'required': ['kind']}}}},
     'then': {'required': ['counterexample'],
              'properties': {'verdict': {'const': 'defect'}, 'counterexample': {'const': True}}}},
    {'if': {'properties': {'counterexample': {'const': True}}, 'required': ['counterexample']},
     'then': {'properties': {'verdict': {'const': 'defect'}, 'findings': {'contains': {
         'properties': {'kind': {'enum': ['gold_error', 'test_gap']}}, 'required': ['kind']}}}}},
]

GENERATOR = obj(
    model_name=TEXT,
    deployment_version={"type": ["string", "null"], "minLength": 1, "pattern": r"\S"},
    request_model=TEXT, config_ref=RELATIVE,
)
GENERATOR["type"] = ["object", "null"]

SHAPES = {
    "data-pipeline-config": DATA_PIPELINE_CONFIG,
    "quality-report": QUALITY_REPORT,
    "quality-review": QUALITY_REVIEW,
    "generation-config": obj(
        config_version=CONFIG_VERSION, run_id=ID, environment_ref=ABS_ARTIFACT,
        generation=obj(
            model_name=TEXT, deployment_version=nullable(TEXT), endpoint=TEXT,
            request_model=TEXT, hermes_endpoint=TEXT,
            api_mode=choices('chat_completions', 'responses'),
            credential_env=CREDENTIAL_ENV, reasoning=nullable(REASONING),
            prompt_ref=ABS_ARTIFACT, sampling=nullable(TEACHER_SAMPLING), max_tokens=nullable(REV),
            max_context_tokens=nullable(REV), seed_bank=nullable(ABS_ARTIFACT),
            max_total_tokens=nullable(REV), max_turns=nullable(REV), max_time_seconds=REV, timeout_seconds=REV,
        ),
        author_environment=obj(allowed_categories=array(choices("bug_fix", "feature_request"), nonempty=True, unique=True),
            allowed_implementation_roots=array(RELATIVE, nonempty=True, unique=True),
            allowed_new_hidden_test_pattern=TEXT, cpus=REV, memory_mib=REV,
            command_timeout_seconds=REV, tool_timeout_seconds=REV),
        validation=obj(endpoint=TEXT, timeout_seconds=REV, cpus=REV, memory_mb=REV),
        execution=obj(max_inflight_tasks=REV),
        target_validated_tasks=REV,
    ),
    "candidate-work": obj(draft_version=VERSION,
        problem_statement_file={"type": "string", "const": "problem_statement.md"},
        implementation_files=array(RELATIVE, nonempty=True, unique=True),
        hidden_test_files=array(RELATIVE, nonempty=True, unique=True), f2p_tests=TEST_IDS, p2p_tests=TEST_IDS,
        category=choices("bug_fix", "feature_request", "refactor", "dependency_migration", "performance_optimization"),
        rationale=TEXT, requirements_coverage=array(obj(requirement=TEXT, tests=TEST_IDS), nonempty=True)),
    "task": obj(
        schema_version=VERSION, task_id=ID, revision=REV, parent_revision=PARENT,
        environment_ref=ENV_REF, problem_statement=TEXT,
        gold_patch_ref=RESOURCE_REF, grading_ref=RESOURCE_REF, provenance_ref=RESOURCE_REF,
    ),
    "environment": obj(
        schema_version=VERSION, environment_id=ID, revision=REV, repository=TEXT,
        base_commit=COMMIT, image_ref=IMAGE, cwd=ABSOLUTE,
        initialization={
            "type": "array", "items": obj(shell={"type": "string", "const": "bash"}, command=TEXT),
        },
        test_runner=obj(framework=TEXT, default_command=TEXT, result_parser=ID),
        existing_tests=ARTIFACT,
        provenance=obj(source_dataset=TEXT, source_instance_id=ID, preparation_run_id=ID),
    ),
    "existing-tests": obj(schema_version=VERSION, tests=TEST_IDS),
    "gold": obj(
        schema_version=VERSION, resource_id=ID, revision=REV,
        environment_id=ID, environment_revision=REV, patch=ARTIFACT,
    ),
    "grading": obj(
        schema_version=VERSION, resource_id=ID, revision=REV, task_id=ID, task_revision=REV,
        environment_id=ID, environment_revision=REV, hidden_test_patch=ARTIFACT,
        f2p_tests=TEST_IDS, p2p_tests=TEST_IDS, commands=obj(f2p=TEXT, p2p=TEXT),
        result_parser=ID,
        result_policy=obj(
            skip={"type": "string", "const": "reject"},
            xfail={"type": "string", "const": "reject"},
            zero_tests={"type": "string", "const": "error"},
        ),
    ),
    "provenance": obj(
        schema_version=VERSION, resource_id=ID, revision=REV, task_id=ID, task_revision=REV,
        creation_kind={"type": "string", "enum": ["manual", "generated"]},
        source=obj(dataset=TEXT, instance_id=ID), run_id=ID, parent_revision=PARENT,
        generator=GENERATOR,
        prompt_ref={**RELATIVE, "type": ["string", "null"]},
        records={"type": "array", "items": ARTIFACT},
    ),
    "solver-row": obj(
        prompt=TEXT,
        task=obj(
            task_id=ID, revision=REV, environment_id=ID, environment_revision=REV,
            base_commit=COMMIT, docker_image=IMAGE, cwd=ABSOLUTE, docker_init_command=TEXT,
        ),
    ),
    "checkpoint": ABSOLUTE,
    "environment-index": obj(schema_version=VERSION, environments=array(ENV_REF, nonempty=True)),
    "run-config": RUN_SHAPE,
    "calibration-context": obj(
        schema_version=VERSION, run_config_ref=ARTIFACT,
    ),
    "validation-record": obj(
        schema_version=VERSION, **TASK_IDENTITY, environment_sha256=SHA, gold_sha256=SHA, grading_sha256=SHA,
        valid=BOOL, baseline=obj(f2p_failed=array(TEXT, unique=True), p2p_passed=array(TEXT, unique=True)),
        gold=obj(f2p_passed=array(TEXT, unique=True), p2p_passed=array(TEXT, unique=True)),
        logs=array(ABS_ARTIFACT), error=nullable(ERROR),
    ),
    "grade-record": obj(
        schema_version=VERSION, request_id=ID, attempt_id=ID, task_id=ID, task_revision=REV,
        grading_id=ID, grading_revision=REV, patch_sha256=SHA, success=BOOL,
        tests=array(obj(test_id=TEXT, outcome=choices("pass", "fail", "skip", "xfail", "error")), nonempty=True),
        logs=array(ABS_ARTIFACT),
    ),
    "solver-failure-record": obj(
        schema_version=VERSION, request_id=ID, attempt_id=ID, task_id=ID, task_revision=REV,
        grading_id=ID, grading_revision=REV, patch_sha256=SHA,
        code=choices("solver_patch_collection", "solver_patch_prepare", "solver_test_timeout",
                     "solver_test_killed", "solver_test_crashed"), message=TEXT,
        attribution={"oneOf": [obj(
            method=choices("unpatched_collection_succeeded"),
            exception=choices("SyntaxError", "IndentationError", "TabError", "NameError", "AttributeError",
                              "ImportError", "ModuleNotFoundError", "TypeError", "CollectionError"),
            test_group=choices("f2p", "p2p"),
            patched_exit_code={"type": "integer", "enum": [2, 3, 4, 5]},
            unpatched_exit_code={"type": "integer", "const": 0},
            patched_log_ref=ABS_ARTIFACT, unpatched_log_ref=ABS_ARTIFACT,
        ), obj(
            method=choices("validated_task_test_timeout", "validated_task_test_killed", "validated_task_test_crashed"),
            test_group=choices("f2p", "p2p"),
            validation_ref=ABS_ARTIFACT, report_ref=ABS_ARTIFACT, test_log_ref=ABS_ARTIFACT,
        ), obj(
            method=choices("validated_task_prepare_failed"),
            exception=choices("SyntaxError", "IndentationError", "TabError"),
            validation_ref=ABS_ARTIFACT, report_ref=ABS_ARTIFACT, prepare_log_ref=ABS_ARTIFACT,
        )]},
        logs=array(ABS_ARTIFACT, nonempty=True),
    ),
    "attempt-record": obj(
        schema_version=VERSION, **TASK_IDENTITY, attempt_id=ID, request_id=ID,
        run_config_sha256=SHA, grading_sha256=SHA,
        seed=COUNT, end_reason=END_REASON, trace_ref=nullable(ABS_ARTIFACT),
        patch_ref=nullable(ARTIFACT), grade_ref=nullable(ARTIFACT), error=nullable(ERROR),
    ),
    "calibration-summary": obj(
        schema_version=VERSION, **TASK_IDENTITY, grading_sha256=SHA,
        context_ref=CONTEXT_REF, validation_ref=ARTIFACT, attempts=array(ARTIFACT),
        N=REV, valid_attempts=COUNT, successes=COUNT,
        admission=choices("admitted", "refinement_required", "incomplete"), reason=TEXT,
    ),
    "dataset": obj(
        schema_version=VERSION, dataset_id=ID, version=ID, status={"type": "string", "const": "completed"},
        task_count=REV, train_file={"type": "string", "const": "train.jsonl"},
        tasks=array(obj(task_id=ID, revision=REV, path=RELATIVE), nonempty=True),
        calibration_context_ref=CONTEXT_REF, files=FILE_LIST,
    ),
}


# New admission policies expose both success classes; old summaries stay readable.
SHAPES['calibration-summary']['properties'].update(final_successes=COUNT, truncated_successes=COUNT)
SHAPES['calibration-summary']['properties'].update(
    success_metric=choices('non_truncated', 'graded_patch'), graded_successes=COUNT)


RUN_SHAPE['properties']['refinement']['required'] = ['enabled', 'max_revisions']
REFINEMENT_ENABLED = {'properties': {'refinement': {'properties': {'enabled': {'const': True}}}}}
RUN_SHAPE['allOf'] = [
    {'if': REFINEMENT_ENABLED, 'then': {'properties': {'refinement': {'required': ['prompt']}}}},
    {'if': {'allOf': [REFINEMENT_ENABLED, {'properties': {'quality': {
        'required': ['refinement_check_enabled'], 'properties': {'refinement_check_enabled': {'const': True}}}}}]},
     'then': {'properties': {'quality': {'properties': {'prompts': {'required': ['refinement_check']}}}}}},
]
_SCHEMA_IDENTITIES = {
    'quality-review': ('quality-review', 2),
}


def schema_filename(kind: str) -> str:
    # Preserve all historical schema filenames (including config v2 in v1 files).
    name, version = _SCHEMA_IDENTITIES.get(kind, (kind, 1))
    return f'{name}-v{version}.schema.json'


def schema_document(kind: str) -> dict:
    if kind not in SHAPES:
        raise ContractError(f"Unknown contract type: {kind}")
    name, version = _SCHEMA_IDENTITIES.get(kind, (kind, 1))
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": f"TaskPilot {name} v{version}", **deepcopy(SHAPES[kind]),
    }


# Additive evidence field: old attempts remain readable; attributed failures
# must carry this reference (enforced by the semantic checker below).
SHAPES["attempt-record"]["properties"]["grading_failure_ref"] = ARTIFACT

# Authors no longer repeat caller-owned P2P IDs. Keep the legacy field readable;
# generation always selects the environment inventory instead of this value.
SHAPES["candidate-work"]["required"].remove("p2p_tests")
SHAPES["candidate-work"]["properties"]["p2p_tests"] = dict(
    TEST_IDS, description="Legacy author declaration; overridden by the caller's fixed P2P inventory.")
SHAPES['candidate-work']['properties']['authored_tests'] = TEST_IDS
SHAPES['grading']['properties']['authored_tests'] = TEST_IDS
SHAPES['candidate-work']['required'].remove('f2p_tests')
SHAPES['grading']['properties']['hidden_test_files'] = array(RELATIVE, nonempty=True, unique=True)
SHAPES['grading']['properties']['f2p_tests'] = array(TEXT, unique=True)

# The complete pipeline uses its environment pool instead of a fixed environment.
SHAPES['generation-config']['required'].remove('environment_ref')

# CLI rounds do not select/build source snapshots. Existing snapshot references
# remain readable; source selection is an independent workspace concern.
RUN_SHAPE['required'].remove('source_ref')
RUN_SHAPE['properties']['selection_seed'] = COUNT
RUN_SHAPE['properties']['ramp'] = obj(initial=REV, tick_seconds=REV, batch=REV,
    batch_seconds={'type':'number', 'minimum':0}, step=REV, slow_step=REV)
RUN_SHAPE['properties']['runtime'] = obj(actor_cpus={'type':'number', 'exclusiveMinimum':0},
    max_concurrency=REV, engines_per_node=REV, gpu_memory_utilization={'type':'number','exclusiveMinimum':0,'maximum':1},
    max_num_batched_tokens=REV, engine_seed=COUNT, solver_memory_mib=REV,
    grading_cpus=REV, grading_memory_mib=REV, grading_wait_seconds=REV)
# Old frozen configs omit TP and retain the TP1 adapter default.
RUN_SHAPE['properties']['runtime']['properties']['tensor_parallel_size'] = REV
# Resident solver attachment is opt-in; omission preserves legacy ownership and bytes.
RUN_SHAPE['properties']['runtime']['properties']['external_solver'] = ABS_ARTIFACT

# Retain old generation configs without imposing their removed artifact caps.
for _kind in ('generation-config', 'run-config'):
    SHAPES[_kind]['properties']['execution']['properties']['max_teacher_episodes'] = REV
    _teacher = SHAPES[_kind]['properties']['generation']
    _teacher['properties']['thinking'] = nullable(BOOL)
    for _optional in ('api_mode', 'credential_env', 'reasoning', 'sampling', 'max_context_tokens', 'seed_bank'):
        _teacher['required'].remove(_optional)
_author_shape = SHAPES["generation-config"]["properties"]["author_environment"]


# Standalone, explicitly normalized solver validation -> one frozen global context.
# These exchange formats do not import Molt or execute validation.
ANALYSIS_TEXT = {**TEXT, 'maxLength': 2000}
ANALYSIS_ID = {**ID, 'maxLength': 128}
ANALYSIS_SOLVER = obj(checkpoint=ABSOLUTE, revision=ANALYSIS_TEXT,
                      identity_basis=choices('operator_attested'))
# One author-only batch input. Legacy path/SHA references remain JSON; Markdown
# carries an explicit operator-attested solver identity instead of an embedded binding.
PROPOSER_CONTEXT_REF = {'oneOf': [ABS_ARTIFACT,
    obj(path=ABSOLUTE, sha256=SHA, format=choices('json')),
    obj(path=ABSOLUTE, sha256=SHA, format=choices('markdown'), solver=ANALYSIS_SOLVER)]}
for _kind in ('generation-config', 'run-config'):
    SHAPES[_kind]['properties']['generation']['properties']['proposer_context'] = {
        'oneOf': [{'type': 'null'}, *PROPOSER_CONTEXT_REF['oneOf']]}

ANALYSIS_DATASET = obj(dataset_id=ANALYSIS_TEXT, revision=ANALYSIS_TEXT, manifest_sha256=SHA)
ANALYSIS_SEEDS = {**array(COUNT, nonempty=True, unique=True), 'maxItems': 16}
ANALYSIS_BUDGET = obj(max_context_tokens=REV, max_turns=REV,
                      temperature={'type': 'number', 'minimum': 0})
ANALYSIS_BINDING = dict(evaluation_id=ANALYSIS_ID, solver=ANALYSIS_SOLVER,
    dataset=ANALYSIS_DATASET, seeds=ANALYSIS_SEEDS, scoring_policy=ANALYSIS_TEXT,
    budget=ANALYSIS_BUDGET)
SHAPES['validation-evidence'] = obj(schema_version=VERSION, **ANALYSIS_BINDING,
    expected_task_ids={**array(ANALYSIS_ID, nonempty=True, unique=True), 'maxItems': 2000},
    tasks={**array(obj(task_id=ANALYSIS_ID, statement={**TEXT, 'maxLength': 16000},
        repository=ANALYSIS_TEXT,
        attempts={**array(obj(seed=COUNT,
            outcome=choices('pass', 'failure', 'budget_failure', 'protocol_failure', 'infra_error'),
            raw_score=nullable({'type': 'number', 'minimum': 0, 'maximum': 1}),
            end_reason=ANALYSIS_TEXT, evidence={**TEXT, 'maxLength': 8000},
            source_ref=ABS_ARTIFACT), nonempty=True), 'maxItems': 16}), nonempty=True), 'maxItems': 2000})
SHAPES['proposer-context'] = obj(schema_version=VERSION, context_id=ANALYSIS_ID,
    binding=obj(**ANALYSIS_BINDING, evidence_sha256=SHA),
    task_types={**array(obj(type_id=ANALYSIS_ID, description=ANALYSIS_TEXT,
        task_ids={**array(ANALYSIS_ID, nonempty=True, unique=True), 'maxItems': 2000}), nonempty=True), 'maxItems': 64},
    objectives={**array(obj(type_id=ANALYSIS_ID, goal=ANALYSIS_TEXT,
        failure_hypothesis=ANALYSIS_TEXT,
        evidence_task_ids={**array(ANALYSIS_ID, nonempty=True, unique=True), 'maxItems': 16},
        example=ANALYSIS_TEXT), nonempty=True), 'maxItems': 32},
    limitations={**array(ANALYSIS_TEXT, nonempty=True), 'maxItems': 16})
SHAPES['analysis-config'] = obj(schema_version=VERSION, evidence_ref=ABS_ARTIFACT,
    analyst=obj(endpoint={**TEXT, 'maxLength': 2048}, request_model=ANALYSIS_TEXT,
        credential_env=CREDENTIAL_ENV, temperature={'type': 'number', 'const': 0},
        max_tokens={**REV, 'maximum': 16384}, timeout_seconds={**REV, 'maximum': 3600},
        max_concurrency={**REV, 'maximum': 400}))
SHAPES['analysis-config']['properties']['analyst']['required'].remove('max_concurrency')


# Membership/stage/checkpoint are explicitly attested, never guessed from a mixed run.
SHAPES['molt-validation-selection'] = obj(schema_version=VERSION,
    evaluation_id=ANALYSIS_ID, run_root=ABSOLUTE, solver=ANALYSIS_SOLVER,
    dataset=obj(dataset_id=ANALYSIS_TEXT, revision=ANALYSIS_TEXT, manifest_ref=ABS_ARTIFACT),
    seeds=ANALYSIS_SEEDS, budget=ANALYSIS_BUDGET,
    scoring_policy=choices('verified_budget_failure_v1'),
    archive_refs={**array(ABS_ARTIFACT, nonempty=True, unique=True), 'maxItems': 32000})


def _shape(value, spec: dict, location: str) -> None:
    if "oneOf" in spec:
        matches = 0
        for branch in spec["oneOf"]:
            try:
                _shape(value, branch, location)
                matches += 1
            except ContractError:
                pass
        if matches != 1:
            raise ContractError(f"{location} must match exactly one evidence format")
        return
    types = spec["type"] if isinstance(spec["type"], list) else [spec["type"]]
    actual = {dict: "object", list: "array", str: "string", int: "integer", float: "number", bool: "boolean", type(None): "null"}.get(type(value))
    if actual not in types and not (actual == "integer" and "number" in types):
        raise ContractError(f"{location} must have type {'/'.join(types)}")
    if "const" in spec and value != spec["const"]:
        raise ContractError(f"{location} has an unsupported constant or version")
    if "enum" in spec and value not in spec["enum"]:
        raise ContractError(f"{location} has an unsupported value")
    if actual == "object":
        properties = spec.get("properties", {})
        missing = set(spec.get("required", [])) - value.keys()
        unknown = value.keys() - properties.keys()
        additional = spec.get("additionalProperties", False)
        if missing:
            raise ContractError(f"{location} is missing fields: {', '.join(sorted(missing))}")
        if unknown and additional is False:
            raise ContractError(f"{location} contains unknown fields: {', '.join(sorted(unknown))}")
        for key, child in properties.items():
            if key in value:
                _shape(value[key], child, f"{location}.{key}")
        if isinstance(additional, dict):
            for key in unknown:
                _shape(value[key], additional, f"{location}.{key}")
    elif actual == "array":
        if len(value) < spec.get("minItems", 0):
            raise ContractError(f"{location} must not be empty")
        if len(value) > spec.get("maxItems", len(value)):
            raise ContractError(f"{location} exceeds the item limit")
        for index, item in enumerate(value):
            _shape(item, spec["items"], f"{location}[{index}]")
        if spec.get("uniqueItems") and any(item in value[:i] for i, item in enumerate(value)):
            raise ContractError(f"{location} contains duplicate items")
    elif actual == "string":
        if len(value) < spec.get("minLength", 0) or len(value) > spec.get("maxLength", len(value)) or ("pattern" in spec and not re.search(spec["pattern"], value)):
            raise ContractError(f"Invalid format at {location}")
    elif actual in {"integer", "number"}:
        if actual == "number" and not math.isfinite(value):
            raise ContractError(f"{location} must be a finite number")
        if value < spec.get("minimum", value) or value > spec.get("maximum", value):
            raise ContractError(f"{location} is outside the allowed range")
        if "exclusiveMinimum" in spec and value <= spec["exclusiveMinimum"]:
            raise ContractError(f"{location} must exceed {spec['exclusiveMinimum']}")


def _parent(revision: int, parent: int | None, location: str) -> None:
    if (revision == 1 and parent is not None) or (revision > 1 and (parent is None or parent >= revision)):
        raise ContractError(f"{location}: parent_revision does not match revision")


def validate_document(kind: str, data: dict | str) -> None:
    """Validate local fields only; bundle loading additionally resolves references."""
    if kind not in SHAPES:
        raise ContractError(f"Unknown contract type: {kind}")
    _shape(data, SHAPES[kind], kind)
    if kind in {'validation-evidence', 'proposer-context', 'analysis-config'}:
        from taskpilot.analysis.context import check_analysis_document
        check_analysis_document(kind, data)
    if kind == "dataset":
        paths = [entry["path"] for entry in data["files"]]
        if len(paths) != len(set(paths)):
            raise ContractError(f"{kind}.files contains duplicate paths")
    if kind == "checkpoint":
        if "latest" in data.split("/"):
            raise ContractError("Checkpoint must not refer to a mutable latest path")
    elif kind == "environment-index":
        identities = [(ref["environment_id"], ref["revision"]) for ref in data["environments"]]
        if len(identities) != len(set(identities)):
            raise ContractError("environment-index contains duplicate environment revisions")
    elif kind == "dataset":
        if data["task_count"] != len(data["tasks"]):
            raise ContractError("dataset.task_count does not match the number of indexed tasks")
        if len({entry["task_id"] for entry in data["tasks"]}) != len(data["tasks"]):
            raise ContractError("A dataset can publish only one revision per task_id")
        if len({entry["path"] for entry in data["tasks"]}) != len(data["tasks"]):
            raise ContractError("Dataset contains duplicate task paths")
        if "manifest.json" in paths:
            raise ContractError("dataset.files must not include manifest.json itself")
    elif kind == "run-config":
        from taskpilot.config import validate_run_semantics
        validate_run_semantics(data)
    elif kind == "generation-config":
        from taskpilot.model_config import validate
        from taskpilot.config import teacher_episode_limit
        validate(data['generation'])
        teacher_episode_limit(data['execution'])
    elif kind == 'quality-review':
        counter = data.get('counterexample', False)
        executable = any(f['kind'] in {'gold_error', 'test_gap'} for f in data['findings'])
        if data['verdict'] == 'clean' and (data['findings'] or counter):
            raise ContractError('quality-review clean cannot contain findings or a counterexample')
        if data['verdict'] != 'clean' and 'counterexample' not in data:
            raise ContractError('quality-review non-clean requires explicit counterexample boolean')
        if data['verdict'] == 'defect' and not data['findings']:
            raise ContractError('quality-review defect requires findings')
        if executable and (data['verdict'] != 'defect' or not counter):
            raise ContractError('quality-review gold_error/test_gap requires defect and counterexample=true')
        if counter and (data['verdict'] != 'defect' or not executable):
            raise ContractError('quality-review counterexample requires an executable defect')
    elif kind == "quality-report":
        if data['verdict'] == 'clean' and (data['findings'] or data['counterexample'] is not None):
            raise ContractError('A clean quality-report must have no findings or counterexample')
        if data['verdict'] == 'defect' and not data['findings']:
            raise ContractError('A defect quality-report requires findings')
        if any(finding['kind'] in {'gold_error', 'test_gap'} for finding in data['findings']):
            if data['counterexample'] is None:
                raise ContractError('A gold_error or test_gap quality-report requires a counterexample')
    elif kind == "grade-record":
        tests = data["tests"]
        if len({t["test_id"] for t in tests}) != len(tests):
            raise ContractError("grade-record contains duplicate tests")
        if data["success"] != all(t["outcome"] == "pass" for t in tests):
            raise ContractError("grade-record.success does not match the individual test outcomes")
    elif kind == "solver-failure-record":
        proof = data["attribution"]
        collection = data["code"] == "solver_patch_collection"
        method = {"solver_patch_collection": "unpatched_collection_succeeded",
                  "solver_patch_prepare": "validated_task_prepare_failed",
                  "solver_test_timeout": "validated_task_test_timeout",
                  "solver_test_killed": "validated_task_test_killed",
                  "solver_test_crashed": "validated_task_test_crashed"}[data["code"]]
        if proof["method"] != method:
            raise ContractError("solver-failure error code does not match the evidence method")
        keys = (("patched_log_ref", "unpatched_log_ref") if collection else
                (("validation_ref", "report_ref", "prepare_log_ref") if data["code"] == "solver_patch_prepare"
                 else ("validation_ref", "report_ref", "test_log_ref")))
        for key in keys:
            if proof[key] not in data["logs"]:
                raise ContractError("solver-failure must include its attribution log in logs")
        if collection and proof["patched_log_ref"] == proof["unpatched_log_ref"]:
            raise ContractError("solver-failure requires two distinct execution observations")
    elif kind == "attempt-record":
        if data["grade_ref"] is not None and data["patch_ref"] is None:
            raise ContractError("An attempt-record with a grade requires a patch")
        error = data["error"]
        reason = data["end_reason"]
        if reason in {"infra_error", "protocol_failure"} and (error is None or error["kind"] != reason):
            raise ContractError("attempt-record error kind does not match the end reason")
        if error is not None and error["kind"] not in {"infra_error", "protocol_failure", "task_failure"}:
            raise ContractError("attempt-record.error accepts only infrastructure, protocol or attributed solver failures")
        failure = error is not None and error["kind"] == "task_failure"
        if failure:
            if error["code"] == "patch_export":
                if (data["patch_ref"] is not None or data["grade_ref"] is not None or data["trace_ref"] is None
                        or reason in {"infra_error", "protocol_failure"} or "grading_failure_ref" in data):
                    raise ContractError("Patch export failure must preserve the trace and original end reason and must not include a patch or grade")
            elif (error["code"] not in {"solver_patch_collection", "solver_patch_prepare", "solver_test_timeout",
                                         "solver_test_killed", "solver_test_crashed"} or data["patch_ref"] is None
                    or data["grade_ref"] is not None or data["trace_ref"] is None
                    or reason in {"infra_error", "protocol_failure"} or "grading_failure_ref" not in data):
                raise ContractError("An attributed solver failure requires a patch, a trace and independent grading failure evidence")
        elif "grading_failure_ref" in data:
            raise ContractError("grading_failure_ref is reserved for attributed solver failures")
    elif kind == "calibration-summary":
        if not 0 <= data["successes"] <= data["valid_attempts"] <= data["N"]:
            raise ContractError("Invalid valid-attempt or success counts in calibration-summary")
        if (data["valid_attempts"] < data["N"]) != (data["admission"] == "incomplete"):
            raise ContractError("calibration-summary completion status does not match N")
        if 'success_metric' in data:
            if not {'final_successes', 'truncated_successes', 'graded_successes'} <= data.keys():
                raise ContractError('calibration-summary is missing diagnostic counts for its success metric')
        raw = data.get('graded_successes', data['successes'])
        if raw > data['valid_attempts']:
            raise ContractError('Invalid passing patch count in calibration-summary')
        for name in ('final_successes', 'truncated_successes'):
            if name in data and data[name] > raw:
                raise ContractError('Invalid success category counts in calibration-summary')
        if {'final_successes', 'truncated_successes'} <= data.keys():
            if data['final_successes'] + data['truncated_successes'] != raw:
                raise ContractError('calibration-summary success categories do not add up to total passing patches')
        expected = data['final_successes'] if data.get('success_metric') == 'non_truncated' else raw
        if data['successes'] != expected:
            raise ContractError('calibration-summary success count does not match success_metric')
    if kind == "task":
        _parent(data["revision"], data["parent_revision"], kind)
    elif kind == "grading":
        if not data['f2p_tests'] and not ('hidden_test_files' in data and 'authored_tests' not in data):
            raise ContractError('Only a full hidden suite awaiting classification may have no F2P tests')
        if set(data["f2p_tests"]) & set(data["p2p_tests"]):
            raise ContractError("Grading F2P and P2P tests must be disjoint")
    elif kind == "provenance":
        _parent(data["task_revision"], data["parent_revision"], kind)
        paths = [record["path"] for record in data["records"]]
        if len(set(paths)) != len(paths):
            raise ContractError("provenance.records contains duplicate file references")
        if data["creation_kind"] == "manual":
            if data["generator"] is not None or data["prompt_ref"] is not None:
                raise ContractError("Manual provenance requires null generator and prompt_ref fields")
        else:
            generator = data["generator"]
            if generator is None or data["prompt_ref"] is None:
                raise ContractError("Generated provenance requires generator and prompt_ref")
            if generator["config_ref"] not in paths or data["prompt_ref"] not in paths:
                raise ContractError("Generated provenance must include the configuration and prompt in records with digests")
