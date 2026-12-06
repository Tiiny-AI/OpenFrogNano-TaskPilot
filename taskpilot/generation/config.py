"""Generation-only configuration, independent of checkpoint and publication."""

import hashlib
import json
from pathlib import Path
import tomllib

from taskpilot.contracts import ContractError, validate_document
from taskpilot.contracts.bundle import read_json_file


def generation_from_run(config):
    """Project the full pipeline's single maintained configuration for author APIs.

    A full round samples its environment pool; it has no dummy first environment.
    """
    from copy import deepcopy
    teacher = deepcopy(config['generation'])
    teacher['prompt_ref'] = config['data_pipeline']['prompts']['issue']
    teacher['hermes_endpoint'] = config['execution']['generator_endpoint']
    author = dict(deepcopy(config['author_environment']), allowed_implementation_roots=['*'])
    return dict(config_version=2, run_id=config['run_id'], generation=teacher,
        author_environment=author,
        validation=dict(endpoint=config['execution']['grading_endpoint'],
            timeout_seconds=config['validation']['timeout_seconds'],
            cpus=author['cpus'], memory_mb=author['memory_mib']),
        execution={key: value for key, value in config['execution'].items()
                   if key in {'max_inflight_tasks', 'max_teacher_episodes'}},
        target_validated_tasks=config['admission']['target_task_count'])


def load_config(path):
    path = Path(path).resolve(strict=True)
    if path.suffix == ".json":
        config = read_json_file(path)[0]
    else:
        with path.open("rb") as stream:
            config = tomllib.load(stream)
    if isinstance(config, dict) and isinstance(config.get("generation"), dict):
        from taskpilot.model_config import normalize
        config['generation'] = normalize(config['generation'])
        for field in ('max_total_tokens', 'max_turns'):
            config['generation'].setdefault(field, None)
    validate_document("generation-config", config)
    from taskpilot.generation.guidance import load as load_guidance
    load_guidance(config['generation'])
    refs = [config['generation']['prompt_ref']]
    if 'environment_ref' in config:
        refs.append(config['environment_ref'])
    for ref in refs:
        if hashlib.sha256(Path(ref["path"]).read_bytes()).hexdigest() != ref["sha256"]:
            raise ContractError("Generation input digest mismatch")
    environment = inventory = None
    if 'environment_ref' in config:
        environment = read_json_file(Path(config['environment_ref']['path']))[0]
        validate_document('environment', environment)
        inventory_path = Path(config['environment_ref']['path']).parent.parent / environment['existing_tests']['path']
        if hashlib.sha256(inventory_path.read_bytes()).hexdigest() != environment['existing_tests']['sha256']:
            raise ContractError('P2P inventory digest mismatch')
        inventory = read_json_file(inventory_path)[0]
        validate_document('existing-tests', inventory)
    prompt = read_json_file(Path(config["generation"]["prompt_ref"]["path"]))[0]
    if set(prompt) != {"prompt_version", "system", "user_template"} or any(not isinstance(v, str) or not v.strip() for v in prompt.values()):
        raise ContractError("Invalid initial prompt package")
    return config, environment, inventory, prompt


def load_round_inputs(generation_path, run_path):
    from taskpilot.config import check_run_inputs, teacher_episode_limit
    config, _ = read_json_file(run_path)
    from taskpilot.config import validate_execution_mode
    validate_execution_mode(config)
    generation, *_ = load_config(generation_path)
    from taskpilot.model_config import normalize, matching_teacher
    config['generation'] = normalize(config['generation'])
    validate_document('run-config', config)
    matching_teacher(generation['generation'], config['generation'])
    check_run_inputs(config)
    if generation['run_id'] != config['run_id']:
        raise ContractError('Generation and calibration must use the same run_id')
    if generation['execution']['max_inflight_tasks'] != config['execution']['max_inflight_tasks']:
        raise ContractError('Both configurations must specify the same end-to-end window W')
    if teacher_episode_limit(generation['execution']) != teacher_episode_limit(config['execution']):
        raise ContractError('Both configurations must specify the same teacher episode limit G')
    if generation['validation']['endpoint'] != config['execution']['grading_endpoint']:
        raise ContractError('Validation and policy grading must use the same grader')
    return generation, config
