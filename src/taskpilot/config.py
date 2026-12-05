"""Offline workspace and run configuration; no backend imports or secret reads."""

from copy import deepcopy
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import tomllib
from urllib.parse import urlsplit


class ConfigError(ValueError):
    """A user-facing configuration read or validation error."""


@dataclass(frozen=True)
class WorkspaceConfig:
    config_version: int
    run_root: Path
    dataset_root: Path


def _check_keys(data: dict, expected: set[str], location: str) -> None:
    missing = expected - data.keys()
    unknown = data.keys() - expected
    if missing:
        raise ConfigError(f"{location} 缺少字段：{', '.join(sorted(missing))}")
    if unknown:
        raise ConfigError(f"{location} 包含未知字段：{', '.join(sorted(unknown))}")


def _absolute_path(value: object, field: str) -> Path:
    if not isinstance(value, str) or not value.strip() or "\x00" in value:
        raise ConfigError(f"{field} 必须为非空路径字符串")
    path = Path(value)
    if not path.is_absolute() or ".." in path.parts:
        raise ConfigError(f"{field} 必须为不含 '..' 的绝对路径")
    return path


def load_workspace_config(path: Path) -> WorkspaceConfig:
    """Read structure only: do not create roots or inspect remote runtime resources."""
    try:
        with path.open("rb") as stream:
            data = tomllib.load(stream)
    except (OSError, ValueError) as exc:
        raise ConfigError(f"无法读取 TOML 配置 {path}：{exc}") from exc

    _check_keys(data, {"config_version", "paths"}, "配置")
    version = data["config_version"]
    if type(version) is not int or version != 1:
        raise ConfigError("不支持的 config_version；工程骨架仅支持整数 1")
    paths = data["paths"]
    if not isinstance(paths, dict):
        raise ConfigError("paths 必须为 TOML 表")
    _check_keys(paths, {"run_root", "dataset_root"}, "paths")
    run_root = _absolute_path(paths["run_root"], "paths.run_root")
    dataset_root = _absolute_path(paths["dataset_root"], "paths.dataset_root")
    if run_root == dataset_root or run_root in dataset_root.parents or dataset_root in run_root.parents:
        raise ConfigError("run_root 与 dataset_root 必须分离，不能相同或互相包含")
    return WorkspaceConfig(version, run_root, dataset_root)


def teacher_episode_limit(execution: dict) -> int:
    """Resolve G without changing an archived configuration or its digest."""
    from taskpilot.contracts.shapes import ContractError
    window = execution['max_inflight_tasks']
    limit = execution.get('max_teacher_episodes', max(1, window // 2))
    if type(limit) is not int or not 1 <= limit <= window:
        raise ContractError('execution.max_teacher_episodes 必须为 1 到 W 之间的整数')
    return limit


def refinement_enabled(config: dict) -> bool:
    """Omission preserves archived runs; disabling removes difficulty revisions."""
    return config.get('refinement', {}).get('enabled', True)


def refinement_round_limit(config: dict) -> int:
    """C includes initial calibration; quality-repair budgets are independent."""
    return config['refinement']['max_revisions'] if refinement_enabled(config) else 1


def validate_execution_mode(config: dict) -> None:
    """Execution policy only; archived next_v1/v2 documents remain readable."""
    if 'data_pipeline' not in config:
        return
    pipeline = config['data_pipeline']
    if not isinstance(pipeline, dict):
        raise ConfigError('data_pipeline 必须为配置对象；省略该字段才是稳定 off 模式')
    if pipeline.get('mode') != 'issue_first':
        raise ConfigError('Retired data_pipeline mode; migrate to issue_first with schema_version=1 '
                          'and exactly issue/rewrite/tests/gold prompt references. Archived next_v1/next_v2 '
                          'configs are read-only; use their frozen source for historical inspection.')
    from taskpilot.contracts.shapes import validate_document
    validate_document('data-pipeline-config', pipeline)


def normalize_quality(data: dict) -> dict:
    """Normalize explicit quality settings without enabling legacy configurations.

    Reviewer maps are complete model configurations (apart from normal model
    defaults), not partial overrides. Only null inherits the current teacher.
    """
    result = deepcopy(data)
    quality = result.get('quality')
    if isinstance(quality, dict):
        quality.setdefault('max_repairs', 1)
        quality.setdefault('max_post_review_repairs', 1)
        quality.setdefault('post_review_enabled', result.get('data_pipeline', {}).get('mode') != 'issue_first')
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
    if result.get('data_pipeline', {}).get('mode') == 'issue_first' and isinstance(settings, dict):
        settings.setdefault('enabled', False)
        if settings['enabled'] is True and 'prompt' not in settings:
            path = Path(__file__).resolve().parents[2]/'prompts/issue-first-refine.json'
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
    issue_first = data.get('data_pipeline', {}).get('mode') == 'issue_first'
    feedback = data.get('solver_feedback', {})
    if feedback.get('enabled'):
        if not issue_first:
            raise ContractError('solver_feedback 仅支持 issue_first')
        if not feedback.get('tokenizer_path'):
            raise ContractError('solver_feedback 必须指定教师的本地 tokenizer_path')
        if feedback.get('display_per_band', 3) > feedback.get('pool_per_band', 50):
            raise ContractError('solver_feedback.display_per_band 不能超过 pool_per_band')
    if issue_first:
        from taskpilot.generation.issue_rewrite import settings as rewrite_settings
        rewrite_settings(data['generation'], {})
        if 'prompts' in data['generation'] or 'repair' in data.get('quality', {}).get('prompts', {}):
            raise ContractError('issue_first 不接受废弃 generation.prompts 或 quality.prompts.repair')
        if data['refinement'].get('enabled') is True and 'prompt' not in data['refinement']:
            raise ContractError('显式启用 refinement 必须冻结 refinement.prompt；新配置默认使用 R3')
    elif 'prompts' not in data['generation']:
        raise ContractError('稳定／历史流程必须提供 generation.prompts')
    if not issue_first and refinement_enabled(data):
        if 'policy_refinement' not in data['generation']['prompts']:
            raise ContractError('启用 legacy refinement 时必须提供 generation.prompts.policy_refinement')
        if 'prompt' in data['refinement']:
            raise ContractError('refinement.prompt 仅用于 issue_first；legacy 使用 generation.prompts.policy_refinement')
    quality = data.get('quality', {})
    if quality and not issue_first and 'repair' not in quality['prompts']:
        raise ContractError('稳定／历史流程必须提供 quality.prompts.repair')
    if 'data_pipeline' in data and not quality.get('enabled'):
        raise ContractError('data_pipeline 必须启用 quality.enabled')
    if (quality and quality.get('post_review_enabled', True)
            and 'post_review' not in quality['prompts']):
        raise ContractError('启用 post-review 时必须提供 quality.prompts.post_review')
    if (refinement_enabled(data) and quality.get('enabled') and quality.get('refinement_check_enabled', False)
            and 'refinement_check' not in quality['prompts']):
        raise ContractError('启用 refinement-check 时必须提供 quality.prompts.refinement_check')
    if data.get('quality', {}).get('reviewer') is not None:
        validate(data['quality']['reviewer'])
    teacher_episode_limit(data['execution'])
    if 'planning' in data and not quality.get('enabled'):
        raise ContractError('规划模式必须启用pre-review以验证真实任务类型')
    if 'planning' in data or 'planning_policy' in data:
        from taskpilot.generation.planned import policy
        policy(data)
    calibration, admission = data["calibration"], data["admission"]
    n = calibration["N"]
    if len(calibration["seeds"]) != n:
        raise ContractError("calibration.seeds 必须提供恰好 N 个不同种子")
    from taskpilot.lifecycle import admission_target, admission_success_counts, admission_minimum, calibration_metric
    calibration_metric(admission)
    expected = admission_target(admission["iteration"], admission.get("success_counts"))
    if expected == "exact_half" and n % 2:
        raise ContractError("前四轮 exact_half 要求偶数 N")
    admission_success_counts(n, expected)
    admission_minimum(n, expected, admission.get('min_final_successes'))
    if calibration["sampling"]["temperature"] <= 0:
        raise ContractError("校准必须使用随机采样，temperature 应大于 0")
    budget = calibration["budget"]
    if budget["max_tokens_per_turn"] > budget["max_context_tokens"]:
        raise ContractError("单轮生成 token 上限不能大于上下文上限")
    for name in ("generator_endpoint", "hermes_endpoint", "solver_endpoint", "grading_endpoint"):
        value = data["execution"][name]
        if any(char.isspace() or ord(char) < 32 for char in value):
            raise ContractError(f"execution.{name} 地址不能含空白／控制字符")
        try:
            endpoint = urlsplit(value)
            endpoint.port
        except ValueError as exc:
            raise ContractError(f"execution.{name} 地址无效") from exc
        if endpoint.scheme not in {"http", "https"} or not endpoint.hostname or endpoint.username is not None or endpoint.password is not None or endpoint.query or endpoint.fragment:
            raise ContractError(f"execution.{name} 必须为不含凭据／查询参数的 HTTP(S) 地址")


@dataclass(frozen=True)
class RunConfig:
    data: dict
    pending: tuple[str, ...]

    @property
    def ready(self) -> bool:
        return not self.pending

    def encoded(self) -> bytes:
        if not self.ready:
            raise ConfigError("不能冻结未就绪的运行配置")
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
        raise ContractError(f"{location} 必须为 TOML 表")
    unknown = data.keys() - spec["properties"].keys()
    if unknown:
        raise ContractError(f"{location} 包含未知字段：{', '.join(sorted(unknown))}")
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
            raise ConfigError("--set 格式应为 dotted.field=JSON")
        parts = field.split(".")
        spec, target = SHAPES["run-config"], result
        for index, part in enumerate(parts):
            if (spec["type"] != "object" and "object" not in spec["type"]) or part not in spec["properties"]:
                raise ConfigError(f"--set 包含未知字段：{field}")
            spec = spec["properties"][part]
            if index == len(parts) - 1:
                try:
                    from taskpilot.contracts.bundle import parse_json
                    target[part] = parse_json(value)
                except ValueError as exc:
                    raise ConfigError(f"--set {field} 需要有效 JSON 值") from exc
            else:
                if target.get(part) is None:
                    target[part] = {}
                target = target.setdefault(part, {})
                if type(target) is not dict:
                    raise ConfigError(f"--set {field} 的父字段不是表")
    return result


def load_run_config(path: Path, *, ready=False, overrides: list[str] | None = None, check_inputs=True) -> RunConfig:
    from taskpilot.contracts.shapes import ContractError, SHAPES, validate_document
    try:
        with path.open("rb") as stream:
            data = tomllib.load(stream)
        if type(data.get("config_version")) is not int or data["config_version"] != 2:
            raise ConfigError("run 配置要求整数 config_version=2；历史 v1 请使用原 run 的冻结源码")
        data = apply_overrides(data, overrides or [])
        if isinstance(data.get('generation'), dict):
            from taskpilot.model_config import normalize
            data['generation'] = normalize(data['generation'])
        data = normalize_refinement(normalize_quality(data))
        pending = []
        _draft(data, SHAPES["run-config"], "", pending)
        if not pending:
            validate_document("run-config", data)
        if ready and pending:
            raise ConfigError("运行配置尚未就绪，待定字段：" + ", ".join(pending))
        result = RunConfig(data, tuple(pending))
        if ready and check_inputs:
            check_run_inputs(result.data)
        return result
    except (OSError, ValueError) as exc:
        if isinstance(exc, ConfigError):
            raise
        raise ConfigError(f"无法检查运行配置 {path}：{exc}") from exc


def load_data_pipeline_prompts(data_pipeline: dict) -> dict:
    """Load only the explicitly selected mode's roles and frozen SHA bindings."""
    validate_execution_mode({'data_pipeline': data_pipeline})
    return {role: _load_pipeline_prompt(role, ref) for role, ref in data_pipeline['prompts'].items()}


def load_refinement_prompt(config: dict) -> dict | None:
    """Load the separate issue editor only when enabled and explicitly frozen.

    New runner configs bind R3. Missing refs retain the shared-issue behavior of
    old four-role configs; reading archived documents never injects a new SHA.
    """
    ref = config.get('refinement', {}).get('prompt')
    if not refinement_enabled(config):
        return None
    if ref is None:
        if config.get('refinement', {}).get('enabled') is True and config.get('data_pipeline', {}).get('mode') == 'issue_first':
            raise ConfigError('显式启用 refinement 必须冻结 refinement.prompt；新配置默认使用 R3')
        return None
    return _load_pipeline_prompt('refinement', ref)


def _load_pipeline_prompt(role: str, ref: dict) -> dict:
    from taskpilot.contracts.bundle import _artifact, read_json_file
    path = Path(ref['path'])
    path = _artifact(path.parent.resolve(), {'path': path.name, 'sha256': ref['sha256']})
    prompt, digest = read_json_file(path)
    if digest != ref['sha256']:
        raise ConfigError(f'data_pipeline {role} prompt SHA-256 不匹配')
    template = '{{PROBLEM_STATEMENT}}' if role == 'rewrite' else '{{PIPELINE_CONTEXT_JSON}}'
    if (not isinstance(prompt, dict) or set(prompt) != {'prompt_version', 'system', 'user_template'}
            or any(not isinstance(value, str) or not value.strip() for value in prompt.values())
            or prompt['user_template'] != template or '{{' in prompt['system']):
        raise ConfigError(f'data_pipeline {role} prompt 需要 prompt_version、无占位符的 system '
                          f'和仅含 {template} 的 user_template')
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
            raise ConfigError('external_solver manifest SHA-256 不匹配')
    for role, ref in data["generation"].get("prompts", {}).items():
        if role == 'policy_refinement' and not refinement_enabled(data):
            continue
        path = Path(ref["path"])
        _artifact(path.parent.resolve(), {"path": path.name, "sha256": ref["sha256"]})
        if not path.read_text(encoding="utf-8").strip():
            raise ConfigError("生成／修订 prompt 不能为空")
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
            if stage == 'post_review' and not data['quality'].get('post_review_enabled', True):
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
                raise ConfigError('quality prompt 需要 prompt_version、system 和仅含 {{QUALITY_CONTEXT_JSON}} 的 user_template')
    if 'data_pipeline' in data:
        load_data_pipeline_prompts(data['data_pipeline'])
        load_refinement_prompt(data)
    if 'planning' in data:
        from taskpilot.generation.planned import load as load_plan
        load_plan(data)


def freeze_run_config(config: RunConfig, destination: Path) -> str:
    """Exclusively create a complete effective JSON config; never overwrite it."""
    encoded = config.encoded()
    try:
        with destination.open("xb") as stream:
            stream.write(encoded)
    except OSError as exc:
        raise ConfigError(f"无法写入固定配置 {destination}：{exc}") from exc
    return config.sha256
