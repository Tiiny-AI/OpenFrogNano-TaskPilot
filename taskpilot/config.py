"""Offline run configuration; no backend imports or secret reads."""

from copy import deepcopy
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import tomllib
from urllib.parse import urlsplit

from taskpilot import PROMPT_ROOT


class ConfigError(ValueError):
    """A user-facing configuration read or validation error."""


def teacher_episode_limit(execution: dict) -> int:
    """Resolve G without changing an archived configuration or its digest."""
    from taskpilot.contracts.shapes import ContractError
    window = execution['max_inflight_tasks']
    limit = execution.get('max_teacher_episodes', max(1, window // 2))
    if type(limit) is not int or not 1 <= limit <= window:
        raise ContractError('execution.max_teacher_episodes must be an integer between 1 and W')
    return limit


def refinement_enabled(config: dict) -> bool:
    """Return the explicit revision policy for this round."""
    return config.get('refinement', {}).get('enabled', False)


def refinement_round_limit(config: dict) -> int:
    """C includes initial calibration; quality-repair budgets are independent."""
    return config['refinement']['max_revisions'] if refinement_enabled(config) else 1


def validate_execution_mode(config: dict) -> None:
    """Every executable round must provide the issue-first role bindings."""
    pipeline = config.get('data_pipeline')
    if not isinstance(pipeline, dict) or pipeline.get('mode') != 'issue_first':
        raise ConfigError('A round requires data_pipeline.mode=issue_first')
    from taskpilot.contracts.shapes import validate_document
    validate_document('data-pipeline-config', pipeline)


def normalize_quality(data: dict) -> dict:
    """Apply the review budget and model defaults for an issue-first run.

    Reviewer maps are complete model configurations (apart from normal model
    defaults), not partial overrides. Only null inherits the current teacher.
    """
    result = deepcopy(data)
    quality = result.get('quality')
    if isinstance(quality, dict):
        quality.setdefault('max_repairs', 1)
        quality.setdefault('max_post_review_repairs', 1)
        quality.setdefault('post_review_enabled', False)
        quality.setdefault('refinement_check_enabled', False)
        quality.setdefault('reviewer', None)
        if isinstance(quality['reviewer'], dict):
            from taskpilot.model_config import normalize
            quality['reviewer'] = normalize(quality['reviewer'])
    return result


def normalize_refinement(data: dict) -> dict:
    """Bind defaults while preparing a new TOML config, never on frozen JSON."""
    result = deepcopy(data)
    settings = result.get('refinement')
    if isinstance(settings, dict):
        settings.setdefault('enabled', False)
        if settings['enabled'] is True and 'prompt' not in settings:
            path = PROMPT_ROOT / 'issue-first-refine.json'
            settings['prompt'] = dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    return result


def quality_reviewer(data: dict) -> dict:
    """Return an independent, normalized teacher/reviewer model without prompts."""
    from taskpilot.model_config import normalize
    reviewer = data.get('quality', {}).get('reviewer')
    if reviewer is None:
        reviewer = {key: value for key, value in data['generation'].items()
                    if key not in {'prompts', 'proposer_context'}}
    else:
        reviewer = deepcopy(reviewer)
        # A partial reviewer override should not silently disable the teacher's
        # context budget; inherit it unless the override supplies its own.
        reviewer.setdefault('max_context_tokens', data['generation'].get('max_context_tokens'))
    return normalize(reviewer)


def validate_run_semantics(data: dict) -> None:
    """Cross-field rules for a structurally complete effective configuration."""
    from taskpilot.contracts.shapes import ContractError
    from taskpilot.model_config import validate
    validate(data['generation'])
    validate_execution_mode(data)
    feedback = data.get('solver_feedback', {})
    if feedback.get('enabled'):
        if feedback.get('display_per_band', 3) > feedback.get('pool_per_band', 50):
            raise ContractError('solver_feedback.display_per_band cannot exceed pool_per_band')
    from taskpilot.generation.issue_rewrite import settings as rewrite_settings
    rewrite_settings(data['generation'], {})
    if refinement_enabled(data) and 'prompt' not in data['refinement']:
        raise ContractError('Enabled refinement requires a frozen editor prompt')
    quality = data.get('quality', {})
    if not quality.get('enabled'):
        raise ContractError('data_pipeline requires quality.enabled')
    if (quality and quality.get('post_review_enabled', False)
            and 'post_review' not in quality['prompts']):
        raise ContractError('Post-review requires quality.prompts.post_review')
    if (refinement_enabled(data) and quality.get('enabled') and quality.get('refinement_check_enabled', False)
            and 'refinement_check' not in quality['prompts']):
        raise ContractError('Refinement checking requires quality.prompts.refinement_check')
    if data.get('quality', {}).get('reviewer') is not None:
        validate(data['quality']['reviewer'])
    teacher_episode_limit(data['execution'])
    calibration, admission = data["calibration"], data["admission"]
    n = calibration["N"]
    if len(calibration["seeds"]) != n:
        raise ContractError("calibration.seeds must contain exactly N distinct seeds")
    from taskpilot.lifecycle import admission_target, admission_success_counts, admission_minimum, calibration_metric
    calibration_metric(admission)
    expected = admission_target(admission["iteration"], admission.get("success_counts"))
    if expected == "exact_half" and n % 2:
        raise ContractError("exact_half requires an even N for the first four iterations")
    admission_success_counts(n, expected)
    admission_minimum(n, expected, admission.get('min_final_successes'))
    if calibration["sampling"]["temperature"] <= 0:
        raise ContractError("Calibration requires random sampling with a positive temperature")
    budget = calibration["budget"]
    if budget["max_tokens_per_turn"] > budget["max_context_tokens"]:
        raise ContractError("Per-turn token limit cannot exceed the context limit")
    for name in ("generator_endpoint", "hermes_endpoint", "solver_endpoint", "grading_endpoint"):
        value = data["execution"][name]
        if any(char.isspace() or ord(char) < 32 for char in value):
            raise ContractError(f"execution.{name} URL contains whitespace or control characters")
        try:
            endpoint = urlsplit(value)
            endpoint.port
        except ValueError as exc:
            raise ContractError(f"Invalid execution.{name} URL") from exc
        if endpoint.scheme not in {"http", "https"} or not endpoint.hostname or endpoint.username is not None or endpoint.password is not None or endpoint.query or endpoint.fragment:
            raise ContractError(f"execution.{name} must be an HTTP(S) URL without credentials or query parameters")


@dataclass(frozen=True)
class RunConfig:
    data: dict
    pending: tuple[str, ...]

    @property
    def ready(self) -> bool:
        return not self.pending

    def encoded(self) -> bytes:
        if not self.ready:
            raise ConfigError("Cannot freeze an incomplete run configuration")
        from taskpilot.contracts.shapes import validate_document
        validate_document("run-config", self.data)
        return (json.dumps(self.data, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.encoded()).hexdigest()


def _draft(data, spec, location, pending):
    from taskpilot.contracts.shapes import ContractError, _shape
    if 'oneOf' in spec or (spec["type"] != "object" and "object" not in spec["type"]) or data is None:
        _shape(data, spec, location)
        return
    if type(data) is not dict:
        raise ContractError(f"{location} must be a TOML table")
    unknown = data.keys() - spec["properties"].keys()
    if unknown:
        raise ContractError(f"{location} contains unknown fields: {', '.join(sorted(unknown))}")
    for key, child in spec["properties"].items():
        name = f"{location}.{key}" if location else key
        if key not in data:
            if key not in spec['required']:
                continue
            if "null" in child["type"]:
                data[key] = None
            elif child["type"] == "object":
                data[key] = {}
            elif key not in spec['required']:
                continue
            else:
                pending.append(name)
                continue
        _draft(data[key], child, name, pending)


def apply_overrides(data: dict, overrides: list[str]) -> dict:
    """Apply dotted-path JSON values to known fields, preserving typed values."""
    from taskpilot.contracts.shapes import SHAPES
    result = deepcopy(data)
    for override in overrides:
        field, sep, value = override.partition("=")
        if not sep:
            raise ConfigError("--set expects dotted.field=JSON")
        parts = field.split(".")
        spec, target = SHAPES["run-config"], result
        for index, part in enumerate(parts):
            if (spec["type"] != "object" and "object" not in spec["type"]) or part not in spec["properties"]:
                raise ConfigError(f"Unknown field in --set: {field}")
            spec = spec["properties"][part]
            if index == len(parts) - 1:
                try:
                    from taskpilot.contracts.bundle import parse_json
                    target[part] = parse_json(value)
                except ValueError as exc:
                    raise ConfigError(f"--set {field} requires a valid JSON value") from exc
            else:
                if target.get(part) is None:
                    target[part] = {}
                target = target.setdefault(part, {})
                if type(target) is not dict:
                    raise ConfigError(f"Parent of --set {field} is not a table")
    return result


def load_run_config(path: Path, *, ready=False, overrides: list[str] | None = None, check_inputs=True) -> RunConfig:
    from taskpilot.contracts.shapes import ContractError, SHAPES, validate_document
    try:
        with path.open("rb") as stream:
            data = tomllib.load(stream)
        if type(data.get("config_version")) is not int or data["config_version"] != 2:
            raise ConfigError("Run configuration requires integer config_version=2. Use the original frozen source for v1 runs")
        data = apply_overrides(data, overrides or [])
        feedback = data.setdefault('solver_feedback', {})
        if isinstance(feedback, dict):
            feedback.setdefault('enabled', True)
        if isinstance(data.get('generation'), dict):
            from taskpilot.model_config import normalize
            data['generation'] = normalize(data['generation'])
        data = normalize_refinement(normalize_quality(data))
        pending = []
        _draft(data, SHAPES["run-config"], "", pending)
        if not pending:
            validate_document("run-config", data)
        if ready and pending:
            raise ConfigError("Run configuration is incomplete. Missing fields:" + ", ".join(pending))
        result = RunConfig(data, tuple(pending))
        if ready and check_inputs:
            check_run_inputs(result.data)
        return result
    except (OSError, ValueError) as exc:
        if isinstance(exc, ConfigError):
            raise
        raise ConfigError(f"Cannot check run configuration {path}: {exc}") from exc


def load_data_pipeline_prompts(data_pipeline: dict) -> dict:
    """Load only the explicitly selected mode's roles and frozen SHA bindings."""
    validate_execution_mode({'data_pipeline': data_pipeline})
    return {role: _load_pipeline_prompt(role, ref) for role, ref in data_pipeline['prompts'].items()}


def load_refinement_prompt(config: dict) -> dict | None:
    """Load the frozen editor when difficulty refinement is enabled."""
    if not refinement_enabled(config):
        return None
    ref = config['refinement'].get('prompt')
    if ref is None:
        raise ConfigError('Enabled refinement requires a frozen editor prompt')
    return _load_pipeline_prompt('refinement', ref)


def _load_pipeline_prompt(role: str, ref: dict) -> dict:
    from taskpilot.contracts.bundle import _artifact, read_json_file
    path = Path(ref['path'])
    path = _artifact(path.parent.resolve(), {'path': path.name, 'sha256': ref['sha256']})
    prompt, digest = read_json_file(path)
    if digest != ref['sha256']:
        raise ConfigError(f'SHA-256 mismatch for the data_pipeline {role} prompt')
    template = '{{PROBLEM_STATEMENT}}' if role == 'rewrite' else '{{PIPELINE_CONTEXT_JSON}}'
    if (not isinstance(prompt, dict) or set(prompt) != {'prompt_version', 'system', 'user_template'}
            or any(not isinstance(value, str) or not value.strip() for value in prompt.values())
            or prompt['user_template'] != template or '{{' in prompt['system']):
        raise ConfigError(f'data_pipeline {role} prompt requires prompt_version, a system string without placeholders and a user_template containing only {template}')
    return prompt


def check_run_inputs(data: dict, *, check_environment_contents=False) -> None:
    """Check the HF directory and input references, not pool contents or weights.

    Skipping pool contents still checks the index file's SHA and schema.
    Pool contents are validated when built and when a selected environment is used.
    """
    validate_execution_mode(data)
    from taskpilot.contracts.bundle import _artifact, read_json_file
    from taskpilot.contracts.runtime import check_checkpoint, check_environment_index
    from taskpilot.contracts.shapes import validate_document
    for name, ref in data["inputs"].items():
        if name == "checkpoint":
            check_checkpoint(Path(ref))
            continue
        path = Path(ref["path"])
        _artifact(path.parent.resolve(), {"path": path.name, "sha256": ref["sha256"]})
        manifest, _ = read_json_file(path)
        validate_document("environment-index", manifest)
        if check_environment_contents:
            check_environment_index(path)
    if 'external_solver' in data.get('runtime', {}):
        ref = data['runtime']['external_solver']
        path = Path(ref['path'])
        path = _artifact(path.parent.resolve(), {'path': path.name, 'sha256': ref['sha256']})
        _, digest = read_json_file(path)
        if digest != ref['sha256']:
            raise ConfigError('SHA-256 mismatch for external_solver manifest')
    from taskpilot.generation.guidance import load as load_guidance
    load_guidance(data['generation'], checkpoint=data['inputs']['checkpoint'])
    seed_ref = data['generation'].get('seed_bank')
    if seed_ref is not None:
        from taskpilot.generation import seeds
        path = Path(seed_ref['path'])
        _artifact(path.parent.resolve(), {'path': path.name, 'sha256': seed_ref['sha256']})
        bank, _ = read_json_file(path)
        seeds.validate_bank(bank)
    if 'quality' in data:
        for stage, ref in data['quality']['prompts'].items():
            if stage == 'post_review' and not data['quality'].get('post_review_enabled', False):
                continue
            if stage == 'refinement_check' and not (
                    refinement_enabled(data) and data['quality']['enabled']
                    and data['quality'].get('refinement_check_enabled', False)):
                continue
            path = Path(ref['path'])
            _artifact(path.parent.resolve(), {'path': path.name, 'sha256': ref['sha256']})
            prompt, _ = read_json_file(path)
            if (not isinstance(prompt, dict) or set(prompt) != {'prompt_version', 'system', 'user_template'}
                    or any(not isinstance(value, str) or not value.strip() for value in prompt.values())
                    or prompt['user_template'] != '{{QUALITY_CONTEXT_JSON}}'):
                raise ConfigError('Quality prompt requires prompt_version, system and a user_template containing only {{QUALITY_CONTEXT_JSON}}')
    if 'data_pipeline' in data:
        load_data_pipeline_prompts(data['data_pipeline'])
        load_refinement_prompt(data)


def freeze_run_config(config: RunConfig, destination: Path) -> str:
    """Exclusively create a complete effective JSON config; never overwrite it."""
    encoded = config.encoded()
    try:
        with destination.open("xb") as stream:
            stream.write(encoded)
    except OSError as exc:
        raise ConfigError(f"Cannot write frozen configuration {destination}: {exc}") from exc
    return config.sha256
