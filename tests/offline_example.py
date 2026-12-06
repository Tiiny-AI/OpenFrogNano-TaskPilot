"""Create a linked protocol fixture outside the repository, never a real RL dataset.

All model, validation and calibration results here are synthetic. The tiny text
file named model.safetensors is deliberately NOT loadable model weights.
"""

import hashlib
import json
from pathlib import Path
import shutil

from taskpilot.config import RunConfig, freeze_run_config
from taskpilot.contracts import load_task_package, solver_row


REPO = Path(__file__).resolve().parents[1]


def write(path: Path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def artifact(path: Path, root: Path | None = None):
    return {"path": path.relative_to(root).as_posix() if root else str(path),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def toml_text(data: dict) -> str:
    """Fixture writer for primitive leaves/tables only; not a general TOML emitter."""
    lines = []
    def table(value, prefix):
        if prefix:
            lines.append("[" + ".".join(prefix) + "]")
        for key, child in value.items():
            if child is not None and not isinstance(child, dict):
                lines.append(f"{key} = {json.dumps(child, ensure_ascii=False)}")
        lines.append("")
        for key, child in value.items():
            if isinstance(child, dict):
                table(child, [*prefix, key])
    table(data, [])
    return "\n".join(lines)


def build(destination: Path) -> Path:
    destination = destination.resolve()
    if destination.is_relative_to(REPO) or destination.exists():
        raise ValueError("Create the example in a new directory outside the repository. The destination must not already exist")
    destination.mkdir(parents=True)
    (destination / "README.txt").write_text("Synthetic phase-0 fixture only. No inference, testing, training or real model weights.\n")
    model = destination / "model"
    write(model / "config.json", {"model_type": "fixture-only"})
    write(model / "tokenizer_config.json", {"chat_template": "fixture only {{ messages }}"})
    write(model / "tokenizer.json", {"fixture": True})
    (model / "model.safetensors").write_text("NOT MODEL WEIGHTS: offline digest fixture only.\n")
    bundle = destination / "dataset"
    shutil.copytree(REPO / "tests/fixtures/bundle", bundle)
    for path in (
        "tasks/task-001/r2.json", "resources/grading-001/r2/manifest.json",
        "resources/provenance-001/r2/manifest.json", "solver/tasks.jsonl",
    ):
        (bundle / path).unlink()
    env_path = bundle / "environments/env-001/r1.json"
    env = json.loads(env_path.read_text())
    write(bundle / "environment-index.json", {"schema_version": 1, "environments": [{
        "environment_id": env["environment_id"], "revision": env["revision"], **artifact(env_path, bundle),
    }]})
    prompts = destination / "prompts"
    prompts.mkdir()
    from taskpilot import PROMPT_ROOT
    filenames = dict(issue='issue-first-issue', tests='issue-first-tests', gold='issue-first-gold', rewrite='issue-rewrite',
                     pre_review='issue-first-quality-pre-review', refinement='issue-first-refine')
    for role, filename in filenames.items():
        shutil.copyfile(PROMPT_ROOT / (filename + '.json'), prompts / (role + '.json'))
    role_refs = {role: artifact(prompts / (role + '.json')) for role in filenames}
    config = {
        "config_version": 2, "run_id": "fixture-stage0",
        "source_ref": {"path": "/fixed/source", "snapshot_id": "fixture-only"},
        "inputs": {"checkpoint": str(model),
                   "environment_index": artifact(bundle / "environment-index.json")},
        "generation": {"model_name": "glm5.3 flash", "deployment_version": None,
                       "endpoint": "http://10.0.0.6:8000/v1/chat/completions", "request_model": "default", "credential_env": None,
                       "sampling": {"temperature": 0.7, "top_p": 0.95, "top_k": 0}, "max_tokens": 128, "timeout_seconds": 10,
                       "max_time_seconds": 60, "max_turns": 3, "max_total_tokens": 1024},
        "validation": {"timeout_seconds": 10},
        "calibration": {"N": 2, "sampling": {"temperature": 0.7, "top_p": 0.95, "top_k": 0}, "seeds": [101, 102],
                        "budget": {"max_context_tokens": 1024, "max_tokens_per_turn": 128, "max_turns": 3, "max_time_seconds": 10}},
        "admission": {"iteration": 1, "target_task_count": 1},
        "data_pipeline": {"mode": "issue_first", "schema_version": 1,
                          "prompts": {role: role_refs[role] for role in ("issue","rewrite","tests","gold")}},
        "quality": {"enabled": True, "max_repairs": 1, "reviewer": None, "prompts": {"pre_review": role_refs["pre_review"]}},
        "refinement": {"enabled": False, "max_revisions": 1},
        "execution": {"generator_endpoint": "http://example.invalid:8765",
                      "ray_address": "10.0.0.3:6379", "control_node": "10.0.0.3",
                      "solver_nodes": ["10.0.0.5", "10.0.0.3", "10.0.0.2"],
                      "hermes_endpoint": "http://example.invalid:8765/v1/trajectory_rollouts", "solver_endpoint": "http://example.invalid:30000/v1",
                      "grading_endpoint": "http://example.invalid:8000", "max_inflight_tasks": 1,
                      "resources": {"rollout_resource_name": "fixture-only", "cpus_per_environment": 1}},
    }
    gen_environment = destination / "generation-environment"
    inventory = json.loads((bundle / env["existing_tests"]["path"]).read_text())
    write(gen_environment / "environment/existing-tests.json", inventory)
    write(gen_environment / "environment/manifest.json", dict(env, existing_tests=artifact(
        gen_environment / "environment/existing-tests.json", gen_environment)))
    generation_config = dict(config_version=2, run_id="fixture-stage3", target_validated_tasks=1,
        environment_ref=artifact(gen_environment / "environment/manifest.json"),
        generation=dict(model_name="glm5.3 flash", deployment_version=None, request_model="default",
        endpoint="http://10.0.0.6:8000/v1/chat/completions", hermes_endpoint="http://example.invalid:8765",
        prompt_ref=role_refs["issue"], sampling=config["generation"]["sampling"], max_tokens=128,
        max_total_tokens=1024, max_turns=3, max_time_seconds=60, timeout_seconds=10),
        author_environment=dict(allowed_categories=["feature_request"], allowed_implementation_roots=["src"],
        allowed_new_hidden_test_pattern="tests/test_taskpilot_*.py", cpus=1, memory_mib=4096,
        command_timeout_seconds=30, tool_timeout_seconds=30),
        validation=dict(endpoint="http://example.invalid:8000", timeout_seconds=60, cpus=1, memory_mb=4096),
        execution=dict(max_inflight_tasks=1))
    config["author_environment"] = {k:v for k,v in generation_config["author_environment"].items()
                                    if k != "allowed_implementation_roots"}
    write(destination / "generation-config.json", generation_config)
    write(destination / "candidate-work.json", dict(draft_version=1, problem_statement_file="problem_statement.md",
        implementation_files=["src/fixture.py"], hidden_test_files=["tests/test_taskpilot_fixture.py"],
        f2p_tests=["tests/test_taskpilot_fixture.py::test_new"],
        category="feature_request", rationale="Synthetic schema fixture only.", requirements_coverage=[dict(
        requirement="Synthetic requirement", tests=["tests/test_taskpilot_fixture.py::test_new"])]))
    (destination / "run.toml").write_text(toml_text(config), encoding="utf-8")
    calibration = bundle / "calibration"
    calibration.mkdir()
    freeze_run_config(RunConfig(config, ()), calibration / "effective-config.json")
    context = {"schema_version": 1,
               "run_config_ref": artifact(calibration / "effective-config.json", bundle)}
    write(calibration / "context.json", context)
    task_path = "tasks/task-001/r1.json"
    package = load_task_package(bundle, task_path)
    (bundle / "train.jsonl").write_text(json.dumps(solver_row(package), ensure_ascii=False) + "\n", encoding="utf-8")
    identities = {kind: digest for kind, _, _, digest in package.identities}
    identity = {"task_id": "task-001", "task_revision": 1, "task_sha256": artifact(bundle / task_path)["sha256"]}
    validation = {
        "schema_version": 1, **identity, "environment_sha256": identities["environment"], "gold_sha256": identities["gold"], "grading_sha256": identities["grading"],
        "valid": True, "baseline": {"f2p_failed": package.grading["f2p_tests"], "p2p_passed": package.grading["p2p_tests"]},
        "gold": {"f2p_passed": package.grading["f2p_tests"], "p2p_passed": package.grading["p2p_tests"]}, "logs": [], "error": None,
    }
    records = calibration / "task-001/r1"
    write(records / "validation.json", validation)
    attempt_refs = []
    for index, seed in enumerate(config["calibration"]["seeds"], 1):
        trace = destination / f"trace-{index}.json"
        write(trace, {"fixture": True, "not_an_actual_rollout": True})
        patch = records / f"attempt-{index}.patch"
        patch.write_text("Synthetic patch fixture only.\n")
        grade = {"schema_version": 1, "request_id": f"grade-{index}", "attempt_id": f"attempt-{index}",
                 "task_id": "task-001", "task_revision": 1, "grading_id": package.grading["resource_id"], "grading_revision": 1,
                 "patch_sha256": artifact(patch)["sha256"], "success": index == 1,
                 "tests": [{"test_id": test, "outcome": "fail" if index == 2 and test in package.grading["f2p_tests"] else "pass"}
                           for test in package.grading["f2p_tests"] + package.grading["p2p_tests"]], "logs": []}
        grade_path = records / f"grade-{index}.json"
        write(grade_path, grade)
        attempt = {"schema_version": 1, **identity, "attempt_id": f"attempt-{index}", "request_id": f"rollout-{index}",
                   "run_config_sha256": context["run_config_ref"]["sha256"], "grading_sha256": identities["grading"],
                   "seed": seed, "end_reason": "final" if index == 1 else "max_turns", "trace_ref": artifact(trace),
                   "patch_ref": artifact(patch, bundle), "grade_ref": artifact(grade_path, bundle), "error": None}
        attempt_path = records / f"attempt-{index}.json"
        write(attempt_path, attempt)
        attempt_refs.append(artifact(attempt_path, bundle))
    write(records / "summary.json", {"schema_version": 1, **identity, "grading_sha256": identities["grading"],
                                    "context_ref": dict(artifact(calibration / "context.json", bundle), scope="bundle"), "validation_ref": artifact(records / "validation.json", bundle),
                                    "attempts": attempt_refs, "N": 2, "valid_attempts": 2, "successes": 1, "admission": "admitted",
                                    "reason": "Synthetic fixture: one success in two attempts; not empirical evidence."})
    manifest = {"schema_version": 1, "dataset_id": "fixture-taskpilot", "version": "v1", "status": "completed", "task_count": 1,
                "train_file": "train.jsonl", "tasks": [{"task_id": "task-001", "revision": 1, "path": task_path}],
                "calibration_context_ref": dict(artifact(calibration / "context.json", bundle), scope="bundle"),
                "files": [artifact(p, bundle) for p in sorted(bundle.rglob("*")) if p.is_file()]}
    write(bundle / "manifest.json", manifest)
    return destination
