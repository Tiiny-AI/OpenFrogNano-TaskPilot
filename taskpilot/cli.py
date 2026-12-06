"""CLI for offline checks, executable validation and fixed-checkpoint calibration."""

import argparse
import json
from pathlib import Path
import sys

from taskpilot import __version__
from taskpilot.config import ConfigError, freeze_run_config, load_run_config
from taskpilot.contracts import (
    ContractError, check_bundle, check_checkpoint, check_environment_index,
    load_task_package, solver_row, validate_document,
)
from taskpilot.contracts.bundle import read_json_file
from taskpilot.contracts.dataset import check_calibration_summary, check_dataset
from taskpilot.contracts.shapes import SHAPES


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="taskpilot", description="Validate TaskPilot configurations and task contracts, execute tests and calibrate with a fixed checkpoint."
    )
    parser.add_argument("--version", action="version", version=f"taskpilot {__version__}")
    commands = parser.add_subparsers(dest="command", required=True)
    contract = commands.add_parser("check-contract", help="Check the structure of one manifest without following references")
    contract.add_argument("kind", choices=sorted(SHAPES))
    contract.add_argument("file", type=Path)
    bundle = commands.add_parser("check-bundle", help="Check a task bundle, its resource references and their digests")
    bundle.add_argument("bundle_root", type=Path)
    visible = commands.add_parser("show-solver-input", help="Print one solver JSON row containing the approved fields")
    visible.add_argument("bundle_root", type=Path)
    visible.add_argument("task_path", help="Task manifest path relative to the bundle")
    run = commands.add_parser("check-run-config", help="Check a draft or complete run configuration offline")
    run.add_argument("config", type=Path)
    run.add_argument("--ready", action="store_true", help="Require all parameters and check local input references without loading the model")
    run.add_argument("--set", action="append", default=[], metavar="FIELD=JSON")
    freeze = commands.add_parser("freeze-run-config", help="Validate the effective configuration and save it in a new JSON file")
    freeze.add_argument("config", type=Path)
    freeze.add_argument("output", type=Path)
    freeze.add_argument("--set", action="append", default=[], metavar="FIELD=JSON")
    for name, help_text in (
        ("check-checkpoint", "Check the HF export structure and file presence without reading or hashing weights"),
        ("check-environment-index", "Validate an environment index and its references"),
    ):
        command = commands.add_parser(name, help=help_text)
        command.add_argument("file", type=Path)
    dataset = commands.add_parser("check-dataset", help="Validate a published dataset, its training rows and complete admission records")
    dataset.add_argument("bundle_root", type=Path)
    calibration = commands.add_parser("check-calibration", help="Check the links between validation, grading and calibration evidence for a task")
    calibration.add_argument("bundle_root", type=Path)
    calibration.add_argument("summary_path")
    validation = commands.add_parser("validate-task", help="Run baseline and gold validation through the shared grader")
    validation.add_argument("bundle_root", type=Path)
    validation.add_argument("task_path")
    validation.add_argument("--endpoint", required=True)
    validation.add_argument("--image-endpoint", required=True, help="TaskPilot Hermes image management endpoint on the same node")
    validation.add_argument("--output", type=Path, required=True, help="New acceptance directory for the validation results")
    validation.add_argument("--timeout-seconds", type=int, default=600)
    validation.add_argument("--cpus", type=int, default=2)
    validation.add_argument("--memory-mb", type=int, default=4096)
    calibrate = commands.add_parser("calibrate-task", help="Calibrate once using the pinned Molt and Hermes setup")
    calibrate.add_argument("bundle_root", type=Path)
    calibrate.add_argument("task_path")
    calibrate.add_argument("--config", type=Path, required=True, help="Frozen run-config JSON for a bundle that has passed validation")
    calibrate.add_argument("--image-endpoint", required=True, help="TaskPilot Hermes image management endpoint on the grader node")
    environment = commands.add_parser("prepare-generation-environment", help="Project pinned repository environments from the selected set without using task statements as prompts")
    environment.add_argument("dataset", type=Path)
    environment.add_argument("instance_id")
    environment.add_argument("output", type=Path)
    environment.add_argument("--run-id", required=True)
    generation_check = commands.add_parser("check-generation-config", help="Check generation configuration offline without requiring a checkpoint or publication configuration")
    generation_check.add_argument("config", type=Path)
    pool = commands.add_parser('prepare-generation-pool', help='Project the full selected pool offline, excluding original issues and answers from model input')
    pool.add_argument('dataset', type=Path)
    pool.add_argument('output', type=Path)
    pool.add_argument('--run-id', required=True)
    shared_pool = commands.add_parser('prepare-shared-generation-pool', help='Reuse the shared environment pool until its data or projection logic changes')
    shared_pool.add_argument('dataset', type=Path)
    shared_pool.add_argument('output', type=Path, help='Shared pool cache directory, e.g. runs/taskpilot/shared/environment-pool')
    shared_source = commands.add_parser('prepare-shared-source', help='Prepare or reuse a source snapshot without generating a per-file digest manifest')
    shared_source.add_argument('origins', type=Path, help='JSON mapping from component names to source directories')
    shared_source.add_argument('output', type=Path, help='Shared source directory, e.g. runs/taskpilot/shared/source')
    shared_source.add_argument('--run-root', type=Path, help='Optionally create a pinned source link and source-ref.json for a new run')
    full = commands.add_parser('run-taskpilot-round', help='Sample with replacement, generate, validate, calibrate, refine and select tasks without publishing')
    full.add_argument('generation_config', type=Path)
    full.add_argument('run_config', type=Path)
    full.add_argument('output', type=Path)
    full.add_argument('--prepare-only', action='store_true')
    full.add_argument('--selection-seed', type=int)
    evidence_check = commands.add_parser('check-validation-evidence', help='Check canonical JSON, task and seed coverage and reference digests for a completed validation offline')
    evidence_check.add_argument('file', type=Path)
    context_check = commands.add_parser('check-proposer-context', help='Check the fixed global proposer context offline without calling a model')
    context_check.add_argument('file', type=Path)
    analysis = commands.add_parser('analyze-validation', help='Analyze each completed validation once, then aggregate the results without rerunning the solver or retrying')
    analysis.add_argument('config', type=Path)
    analysis.add_argument('output', type=Path, help='Create a new private output directory and fail if it already exists')
    molt_export = commands.add_parser('export-molt-validation', help='Export an explicitly selected completed Molt validation archive offline')
    molt_export.add_argument('selection', type=Path)
    molt_export.add_argument('output', type=Path, help='New canonical evidence JSON file, created exclusively')
    args = parser.parse_args(argv)

    try:
        if args.command == 'check-validation-evidence':
            from taskpilot.analysis.context import EVIDENCE_BYTES, load_evidence, read_bytes, sha256
            raw = read_bytes(args.file, EVIDENCE_BYTES)
            evidence, _ = load_evidence(dict(path=str(args.file.resolve()), sha256=sha256(raw)))
            print(f"Validation evidence verified for {len(evidence['tasks'])} tasks and {len(evidence['seeds'])} seeds. Completed infrastructure failures are excluded.")
        elif args.command == 'check-proposer-context':
            from taskpilot.analysis.context import CONTEXT_BYTES, load_context, read_bytes, sha256
            raw = read_bytes(args.file, CONTEXT_BYTES)
            load_context(dict(path=str(args.file.resolve()), sha256=sha256(raw)))
            print('Global proposer context passed offline checks. Hypotheses and model weight identity remain unverified.')
        elif args.command == 'analyze-validation':
            from taskpilot.analysis.analyzer import analyze
            print(json.dumps(analyze(args.config, args.output), ensure_ascii=False))
        elif args.command == 'export-molt-validation':
            from taskpilot.analysis.molt import export_molt
            print(json.dumps(export_molt(args.selection, args.output), ensure_ascii=False))
        elif args.command == 'prepare-shared-source':
            from taskpilot.shared_source import bind_sources, prepare_sources
            source_ref = prepare_sources(read_json_file(args.origins)[0], args.output)
            if args.run_root is not None:
                bind_sources(args.run_root, source_ref)
            print(json.dumps(source_ref, ensure_ascii=False))
        elif args.command == 'prepare-shared-generation-pool':
            from taskpilot.generation.shared_pool import ensure_pool
            print(json.dumps(ensure_pool(args.dataset, args.output), ensure_ascii=False))
        elif args.command == 'prepare-generation-pool':
            from taskpilot.generation.environments import prepare_pool
            print(json.dumps(prepare_pool(args.dataset, args.output, args.run_id), ensure_ascii=False))
        elif args.command == 'run-taskpilot-round':
            from taskpilot.generation.round import prepare, run
            if args.prepare_only:
                if args.selection_seed is None:
                    raise ContractError('--prepare-only requires explicit --selection-seed')
                print(json.dumps(prepare(args.generation_config, args.run_config, args.output,
                    selection_seed=args.selection_seed), ensure_ascii=False, indent=2))
            else:
                if args.selection_seed is not None:
                    raise ContractError('Sampling options are frozen by prepare-only; execution accepts no overrides')
                import asyncio
                result = asyncio.run(run(args.generation_config, args.run_config, args.output))
                print(f"Selected {len(result['selected'])}/{result['target_task_count']} tasks after {result['refinement_calls']} refinement calls. Results remain unpublished.")
                return 0 if result['target_met'] else 3
        elif args.command == "prepare-generation-environment":
            from taskpilot.generation.environments import prepare_environment
            ref = prepare_environment(args.dataset, args.instance_id, args.output, args.run_id)
            print(json.dumps(ref, ensure_ascii=False))
        elif args.command == "check-generation-config":
            from taskpilot.generation.config import load_config
            load_config(args.config)
            print("Generation configuration and local inputs passed offline checks.")
        elif args.command == "calibrate-task":
            import asyncio
            from swe_grader.client import GraderClient
            from taskpilot.adapters.http_grader import HTTPGrader
            from taskpilot.adapters.molt_runtime import runtime_from_config
            from taskpilot.calibration import CalibrationRunner, freeze_context
            root = args.bundle_root.resolve()
            run_root = root.parent
            context = freeze_context(run_root, args.config)
            config, checkpoint = context.config, context.checkpoint
            grader = HTTPGrader(root, args.task_path, GraderClient(config["execution"]["grading_endpoint"], wait_timeout_s=1200),
                                run_root / "http", dict(timeout_s=config["validation"]["timeout_seconds"],
                                cpus=config["execution"]["resources"]["cpus_per_environment"], memory_mb=4096))
            runtime = runtime_from_config(config, checkpoint, run_root / "rollouts", inherit_cache_dirs=True)
            runner = CalibrationRunner(root, args.task_path, config, runtime, grader, context=context)
            started = False
            try:
                import httpx
                import uuid
                with httpx.Client(timeout=10, trust_env=False) as probe:
                    probe.get(config["execution"]["hermes_endpoint"].rstrip("/") + "/health").raise_for_status()
                    probe.get(config["execution"]["grading_endpoint"].rstrip("/") + "/healthz",
                              headers={"X-Request-ID": "preflight-" + uuid.uuid4().hex}).raise_for_status()
                check_checkpoint(Path(config["inputs"]["checkpoint"]))
                started = True
                runtime.output_root.mkdir(exist_ok=True)
                runtime.start()
                from taskpilot.adapters.task_images import ImageTasks
                images = ImageTasks([args.image_endpoint, config['execution']['hermes_endpoint']])
                package = load_task_package(root, args.task_path)
                async def calibrate():
                    async with images.scope(package.task['task_id'], package.environment['image_ref']):
                        return await runner.run()
                summary = asyncio.run(calibrate())
            finally:
                if started:
                    runtime.close()
            print(f"Calibration: {summary['successes']}/{summary['N']} successes, {summary['valid_attempts']} valid, {summary['admission']}")
            return 0 if summary["valid_attempts"] == summary["N"] else 3
        elif args.command == "validate-task":
            from swe_grader.client import GraderClient
            from taskpilot.adapters.http_grader import HTTPGrader
            from taskpilot.validation.executable import ExecutableValidator
            if min(args.timeout_seconds, args.cpus, args.memory_mb) <= 0:
                raise ContractError("Execution budgets must be positive")
            args.output.mkdir(parents=True, exist_ok=False)
            budget = dict(timeout_s=args.timeout_seconds, cpus=args.cpus, memory_mb=args.memory_mb)
            client = GraderClient(args.endpoint, wait_timeout_s=args.timeout_seconds + 300)
            grader = HTTPGrader(args.bundle_root, args.task_path, client, args.output / "http", budget)
            import asyncio
            from taskpilot.adapters.task_images import ImageTasks
            from taskpilot.async_io import run_blocking
            package = load_task_package(args.bundle_root, args.task_path)
            images = ImageTasks([args.image_endpoint])
            async def validate():
                async with images.scope(package.task['task_id'], package.environment['image_ref']):
                    return await run_blocking(ExecutableValidator(grader).validate_sync)
            record, detail = asyncio.run(validate())
            (args.output / "validation.json").write_text(json.dumps(record, ensure_ascii=False, indent=2)+"\n")
            (args.output / "executions.json").write_text(json.dumps(detail, ensure_ascii=False, indent=2)+"\n")
            print(f"Execution validation {'passed' if record['valid'] else 'failed'}. Report: {args.output / 'validation.json'}")
            return 0 if record["valid"] else 3
        elif args.command == "check-contract":
            data, _ = read_json_file(args.file)
            validate_document(args.kind, data)
            print(f"{args.kind} structure is valid. References and execution were not checked.")
        elif args.command == "check-bundle":
            packages = check_bundle(args.bundle_root)
            print(f"Bundle passed offline structure and reference checks for {len(packages)} task revisions.")
        elif args.command == "show-solver-input":
            package = load_task_package(args.bundle_root, args.task_path)
            print(json.dumps(solver_row(package), ensure_ascii=False))
        elif args.command in {"check-run-config", "freeze-run-config"}:
            config = load_run_config(args.config, ready=args.command == "freeze-run-config" or args.ready, overrides=args.set)
            if args.command == "freeze-run-config":
                digest = freeze_run_config(config, args.output)
                print(f"Saved effective configuration to {args.output}\nsha256: {digest}")
            elif config.pending:
                print("Draft configuration structure is valid. Missing fields:")
                for field in config.pending:
                    print(f"  {field}")
            else:
                print("Run configuration and local references are ready." if args.ready else "Run configuration structure is valid. Input references were not resolved.")
        elif args.command == "check-checkpoint":
            model_dir = check_checkpoint(args.file)
            print(f"Checkpoint structure and files verified at {model_dir}. Weights were not hashed or loaded.")
        elif args.command == "check-environment-index":
            index = check_environment_index(args.file)
            print(f"Environment index verified: {len(index['environments'])} environment revisions.")
        elif args.command == "check-dataset":
            package = check_dataset(args.bundle_root)
            print(f"Dataset passed offline checks: {package.manifest['dataset_id']} {package.manifest['version']}, {len(package.tasks)} admitted tasks.")
        elif args.command == "check-calibration":
            summary = check_calibration_summary(args.bundle_root, args.summary_path)
            print(f"Calibration record verified: {summary['task_id']} r{summary['task_revision']}, {summary['successes']}/{summary['N']}, {summary['admission']}.")
    except (ConfigError, ContractError, OSError, UnicodeError) as exc:
        prefix = "Configuration check failed" if args.command in {"check-run-config", "freeze-run-config"} else "Contract check failed"
        print(f"{prefix}: {exc}", file=sys.stderr)
        return 2
    return 0
