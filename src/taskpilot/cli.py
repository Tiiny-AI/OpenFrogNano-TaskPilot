"""CLI for offline checks, executable validation and fixed-checkpoint calibration."""

import argparse
import json
from pathlib import Path
import sys

from taskpilot import __version__
from taskpilot.config import ConfigError, freeze_run_config, load_run_config, load_workspace_config
from taskpilot.contracts import (
    ContractError, check_bundle, check_checkpoint, check_environment_index,
    load_task_package, solver_row, validate_document,
)
from taskpilot.contracts.bundle import read_json_file
from taskpilot.contracts.dataset import check_calibration_summary, check_dataset
from taskpilot.contracts.shapes import SHAPES


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="taskpilot", description="TaskPilot 配置与任务协议检查、可执行验证和固定 checkpoint 校准。"
    )
    parser.add_argument("--version", action="version", version=f"taskpilot {__version__}")
    commands = parser.add_subparsers(dest="command", required=True)
    check = commands.add_parser("check-config", help="仅读取并检查工程配置，不调用后端")
    check.add_argument("config", type=Path, help="TOML 工程配置路径")
    contract = commands.add_parser("check-contract", help="只检查单份清单结构，不解析引用")
    contract.add_argument("kind", choices=sorted(SHAPES))
    contract.add_argument("file", type=Path)
    bundle = commands.add_parser("check-bundle", help="检查任务集合、资源引用与校验值")
    bundle.add_argument("bundle_root", type=Path)
    visible = commands.add_parser("show-solver-input", help="向 stdout 输出白名单 solver JSON 行")
    visible.add_argument("bundle_root", type=Path)
    visible.add_argument("task_path", help="任务清单的 bundle 相对路径")
    run = commands.add_parser("check-run-config", help="离线检查运行配置草稿或就绪状态")
    run.add_argument("config", type=Path)
    run.add_argument("--ready", action="store_true", help="要求完整参数并校验本地输入引用；不加载模型")
    run.add_argument("--set", action="append", default=[], metavar="FIELD=JSON")
    freeze = commands.add_parser("freeze-run-config", help="校验并保存覆盖后的最终 JSON 配置；不覆盖已有文件")
    freeze.add_argument("config", type=Path)
    freeze.add_argument("output", type=Path)
    freeze.add_argument("--set", action="append", default=[], metavar="FIELD=JSON")
    for name, help_text in (
        ("check-checkpoint", "检查 HF 导出结构及文件存在，不读取或哈希权重"),
        ("check-environment-index", "校验环境索引及引用"),
    ):
        command = commands.add_parser(name, help=help_text)
        command.add_argument("file", type=Path)
    dataset = commands.add_parser("check-dataset", help="校验完成发布、训练行和完整录取记录")
    dataset.add_argument("bundle_root", type=Path)
    calibration = commands.add_parser("check-calibration", help="校验任务的验证／评分／校准证据关联")
    calibration.add_argument("bundle_root", type=Path)
    calibration.add_argument("summary_path")
    validation = commands.add_parser("validate-task", help="通过共享 grader 执行真实 baseline/gold 验证")
    validation.add_argument("bundle_root", type=Path)
    validation.add_argument("task_path")
    validation.add_argument("--endpoint", required=True)
    validation.add_argument("--image-endpoint", required=True, help="同节点 TaskPilot Hermes 的镜像生命周期端点")
    validation.add_argument("--output", type=Path, required=True, help="新建验收目录，不覆盖已有结果")
    validation.add_argument("--timeout-seconds", type=int, default=600)
    validation.add_argument("--cpus", type=int, default=2)
    validation.add_argument("--memory-mb", type=int, default=4096)
    calibrate = commands.add_parser("calibrate-task", help="通过固定 molt/Hermes 单次执行校准")
    calibrate.add_argument("bundle_root", type=Path)
    calibrate.add_argument("task_path")
    calibrate.add_argument("--config", type=Path, required=True, help="已冻结的 run-config JSON；bundle 已通过 validation")
    calibrate.add_argument("--image-endpoint", required=True, help="grader 同节点 TaskPilot Hermes 的镜像生命周期端点")
    environment = commands.add_parser("prepare-generation-environment", help="从筛选集 selected 投影固定仓库环境，不读取题目作为 prompt")
    environment.add_argument("dataset", type=Path)
    environment.add_argument("instance_id")
    environment.add_argument("output", type=Path)
    environment.add_argument("--run-id", required=True)
    generation_check = commands.add_parser("check-generation-config", help="离线检查生成专用配置，无需 checkpoint 或发布配置")
    generation_check.add_argument("config", type=Path)
    generation = commands.add_parser("generate-tasks", help="生成、导出、封装与独立验证；失败记录后丢弃")
    generation.add_argument("config", type=Path)
    generation.add_argument("output", type=Path)
    generation.add_argument("--prepare-only", action="store_true", help="离线准备目录及 grader bundle roots，不发送模型请求")
    policy_round = commands.add_parser("run-policy-round", help="生成、验证、共享 runtime 校准与难度判断；不 refine、不发布")
    policy_round.add_argument("generation_config", type=Path)
    policy_round.add_argument("run_config", type=Path)
    policy_round.add_argument("output", type=Path)
    policy_round.add_argument("--prepare-only", action="store_true")
    pool = commands.add_parser('prepare-generation-pool', help='离线投影 selected 全池，不向模型提供原题／答案')
    pool.add_argument('dataset', type=Path)
    pool.add_argument('output', type=Path)
    pool.add_argument('--run-id', required=True)
    shared_pool = commands.add_parser('prepare-shared-generation-pool', help='复用共享环境池；仅数据或投影逻辑变化时构建')
    shared_pool.add_argument('dataset', type=Path)
    shared_pool.add_argument('output', type=Path, help='共享池缓存目录，例如 runs/taskpilot/shared/environment-pool')
    shared_source = commands.add_parser('prepare-shared-source', help='准备／复用程序源码快照，不生成逐文件哈希清单')
    shared_source.add_argument('origins', type=Path, help='组件名称到源码目录的 JSON 映射')
    shared_source.add_argument('output', type=Path, help='共享源码目录，例如 runs/taskpilot/shared/source')
    shared_source.add_argument('--run-root', type=Path, help='可选：给新 run 创建固定 source 链接及 source-ref.json')
    full = commands.add_parser('run-taskpilot-round', help='全池有放回随机生成、验证、校准、refine 与录取；不发布')
    full.add_argument('generation_config', type=Path)
    full.add_argument('run_config', type=Path)
    full.add_argument('output', type=Path)
    full.add_argument('--prepare-only', action='store_true')
    full.add_argument('--selection-seed', type=int)
    evidence_check = commands.add_parser('check-validation-evidence', help='离线检查已完成验证的规范 JSON、全任务/seed 覆盖及引用 SHA；不执行验证')
    evidence_check.add_argument('file', type=Path)
    context_check = commands.add_parser('check-proposer-context', help='离线检查固定全局 proposer context；不调用模型')
    context_check.add_argument('file', type=Path)
    analysis = commands.add_parser('analyze-validation', help='独立分析已完成的验证；每题一次分析后一次全局综合，不执行 solver 验证、不重试')
    analysis.add_argument('config', type=Path)
    analysis.add_argument('output', type=Path, help='新建私密目录，拒绝覆盖或恢复')
    molt_export = commands.add_parser('export-molt-validation', help='离线导出明确选择的已完成 Molt 验证归档；不重新验证')
    molt_export.add_argument('selection', type=Path)
    molt_export.add_argument('output', type=Path, help='独占新建的规范证据 JSON 文件')
    plan_inputs = commands.add_parser('prepare-swe-planning', help='离线投影SWE运行配置、目标证据和环境能力线索；不请求模型')
    plan_inputs.add_argument('run_config', type=Path)
    plan_inputs.add_argument('targets', type=Path)
    plan_inputs.add_argument('output', type=Path)
    plan_inputs.add_argument('--targets-format', choices=['planning-targets', 'validation-evidence'], default='planning-targets')
    plan_inputs.add_argument('--environment-ids', nargs='+', help='可选显式环境子集；省略使用固定池全部条目')
    plan_inputs.add_argument('--planner-version', type=int, choices=[1, 2], default=1, help='2启用离线A/B/C与双池；1保留旧准备协议')
    plan_inputs.add_argument('--tokenizer-path', type=Path, help='v2规划模型的本地tokenizer目录，用于精确请求计数')
    plan_inputs.add_argument('--context-tokens', type=int, default=131072)
    plan_inputs.add_argument('--candidates-per-type', type=int, default=300)
    plan_inputs.add_argument('--planner-max-tokens', type=int, help='单请求输出预算；v2默认32768，v1继承教师')
    plan_inputs.add_argument('--direction-concurrency', type=int, help='v2缺省全部方向并发')
    planning = commands.add_parser('plan-batch', help='从目标证据动态归纳类型并规划批次；不启动solver或生产')
    planning.add_argument('config', type=Path)
    planning.add_argument('output', type=Path)
    planning.add_argument('--dry-run', action='store_true', help='只检查规划输入，不写目录或请求模型')
    plan_check = commands.add_parser('check-batch-plan', help='离线核验动态类型、配额及完整引用图')
    plan_check.add_argument('manifest', type=Path)
    args = parser.parse_args(argv)

    try:
        if args.command == 'prepare-swe-planning':
            from taskpilot.generation.planned import prepare_inputs
            print(json.dumps(prepare_inputs(args.run_config, args.targets, args.output,
                target_format=args.targets_format, environment_ids=args.environment_ids,
                planner_version=args.planner_version, tokenizer_path=args.tokenizer_path,
                context_tokens=args.context_tokens, candidates_per_type=args.candidates_per_type,
                direction_concurrency=args.direction_concurrency, planner_max_tokens=args.planner_max_tokens), ensure_ascii=False))
        elif args.command == 'plan-batch':
            from taskpilot.planning import main as planning_main
            return planning_main(['--config', str(args.config), '--output', str(args.output)] +
                                 (['--dry-run'] if args.dry_run else []))
        elif args.command == 'check-batch-plan':
            from taskpilot.planning import load_manifest
            from taskpilot.runner import artifact
            plan = load_manifest(artifact(args.manifest))
            print(f"批次规划检查通过：{len(plan['taxonomy']['types'])} 类，目标录取 {plan['manifest']['target_selected']}；未执行模型或环境。")
        elif args.command == 'check-validation-evidence':
            from taskpilot.analysis.context import EVIDENCE_BYTES, load_evidence, read_bytes, sha256
            raw = read_bytes(args.file, EVIDENCE_BYTES)
            evidence, _ = load_evidence(dict(path=str(args.file.resolve()), sha256=sha256(raw)))
            print(f"完整验证证据检查通过：{len(evidence['tasks'])} 题、{len(evidence['seeds'])} seeds；infra 为已结束的排除记录。")
        elif args.command == 'check-proposer-context':
            from taskpilot.analysis.context import CONTEXT_BYTES, load_context, read_bytes, sha256
            raw = read_bytes(args.file, CONTEXT_BYTES)
            load_context(dict(path=str(args.file.resolve()), sha256=sha256(raw)))
            print('全局 proposer context 检查通过（离线；假设未证实，不验证模型权重身份）。')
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
                print(f"录取 {len(result['selected'])}/{result['target_task_count']}；refine {result['refinement_calls']}；不发布。")
                return 0 if result['target_met'] else 3
        elif args.command == "run-policy-round":
            from taskpilot.generation.policy import load_inputs, run_policy_round
            policy_config = load_inputs(args.generation_config, args.run_config)
            if 'planning' in policy_config:
                raise ContractError('Batch planning requires run-taskpilot-round, not run-policy-round')
            if args.prepare_only:
                from taskpilot.generation.pipeline import prepare
                print(json.dumps(prepare(args.generation_config, args.output), ensure_ascii=False, indent=2))
            else:
                import asyncio
                summary = asyncio.run(run_policy_round(args.generation_config, args.run_config, args.output))
                print(f"生成 {summary['generation_calls']}；验证通过 {len(summary['validated'])}；难度达标 {len(summary['meets_target'])}；不 refine、不发布。")
                return 0 if summary["target_met"] else 3
        elif args.command == "prepare-generation-environment":
            from taskpilot.generation.environments import prepare_environment
            ref = prepare_environment(args.dataset, args.instance_id, args.output, args.run_id)
            print(json.dumps(ref, ensure_ascii=False))
        elif args.command == "check-generation-config":
            from taskpilot.generation.config import load_config
            load_config(args.config)
            print("阶段三生成配置及本地输入检查通过（离线）。")
        elif args.command == "generate-tasks":
            from taskpilot.generation.pipeline import prepare, run
            if args.prepare_only:
                prepared = prepare(args.config, args.output)
                print(json.dumps(prepared, ensure_ascii=False, indent=2))
            else:
                import asyncio
                summary = asyncio.run(run(args.config, args.output))
                print(f"生成调用 {summary['generation_calls']}；合法 {len(summary['validated'])}；target_met={summary['target_met']}；不重试、不核查。")
                return 0 if summary["target_met"] else 3
        elif args.command == "calibrate-task":
            import asyncio
            import os
            from swe_grader.client import GraderClient
            from taskpilot.adapters.http_grader import HTTPGrader
            from taskpilot.adapters.molt_runtime import MoltRuntime
            from taskpilot.calibration import CalibrationRunner, freeze_context
            root = args.bundle_root.resolve()
            run_root = root.parent
            context = freeze_context(run_root, args.config)
            config, checkpoint = context.config, context.checkpoint
            grader = HTTPGrader(root, args.task_path, GraderClient(config["execution"]["grading_endpoint"], wait_timeout_s=1200),
                                run_root / "http", dict(timeout_s=config["validation"]["timeout_seconds"],
                                cpus=config["execution"]["resources"]["cpus_per_environment"], memory_mb=4096))
            env = {k: os.environ[k] for k in ("PATH", "PYTHONPATH", "LD_LIBRARY_PATH", "CUDA_HOME", "CUDNN_HOME", "CUDNN_PATH", "MOLT_REPO") if k in os.environ}
            env.update(MOLT_CHAT_SERVER_EXTERNAL="1", VLLM_WORKER_MULTIPROC_METHOD="spawn", TOKENIZERS_PARALLELISM="false",
                       TORCHINDUCTOR_CACHE_DIR=os.environ.get("TORCHINDUCTOR_CACHE_DIR", "/tmp/taskpilot/inductor"),
                       TRITON_CACHE_DIR=os.environ.get("TRITON_CACHE_DIR", "/tmp/taskpilot/triton"),
                       FLASHINFER_WORKSPACE_BASE=os.environ.get("FLASHINFER_WORKSPACE_BASE", "/tmp/taskpilot/flashinfer"))
            runtime = MoltRuntime(checkpoint, config["execution"]["hermes_endpoint"], run_root / "rollouts",
                                  runtime_env={"py_executable": sys.executable, "env_vars": env},
                                  solver_endpoint=config["execution"]["solver_endpoint"],
                                  ray_address=config["execution"]["ray_address"],
                                  control_node=config["execution"]["control_node"], solver_nodes=config["execution"]["solver_nodes"],
                                  rollout_resource_name=config["execution"]["resources"]["rollout_resource_name"],
                                  max_context_tokens=config["calibration"]["budget"]["max_context_tokens"],
                                  cpus_per_environment=config["execution"]["resources"]["cpus_per_environment"],
                                  **{k:v for k,v in config.get('runtime', {}).items()
                                     if k not in {'grading_cpus', 'grading_memory_mib', 'grading_wait_seconds'}})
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
            print(f"校准：{summary['successes']}/{summary['N']}；有效 {summary['valid_attempts']}；{summary['admission']}")
            return 0 if summary["valid_attempts"] == summary["N"] else 3
        elif args.command == "validate-task":
            from swe_grader.client import GraderClient
            from taskpilot.adapters.http_grader import HTTPGrader
            from taskpilot.validation.executable import ExecutableValidator
            if min(args.timeout_seconds, args.cpus, args.memory_mb) <= 0:
                raise ContractError("执行预算必须为正")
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
            print(f"可执行验证：{'通过' if record['valid'] else '未通过'}；报告：{args.output / 'validation.json'}")
            return 0 if record["valid"] else 3
        elif args.command == "check-config":
            config = load_workspace_config(args.config)
            print("工程配置检查通过（仅工作区字段；运行参数由 check-run-config 检查）。")
            print(f"run_root: {config.run_root}")
            print(f"dataset_root: {config.dataset_root}")
        elif args.command == "check-contract":
            data, _ = read_json_file(args.file)
            validate_document(args.kind, data)
            print(f"{args.kind} 结构检查通过（未解析引用；未验证执行有效性）。")
        elif args.command == "check-bundle":
            packages = check_bundle(args.bundle_root)
            print(f"任务包检查通过：{len(packages)} 个任务版本（离线结构与引用检查）。")
        elif args.command == "show-solver-input":
            package = load_task_package(args.bundle_root, args.task_path)
            print(json.dumps(solver_row(package), ensure_ascii=False))
        elif args.command in {"check-run-config", "freeze-run-config"}:
            config = load_run_config(args.config, ready=args.command == "freeze-run-config" or args.ready, overrides=args.set)
            if args.command == "freeze-run-config":
                digest = freeze_run_config(config, args.output)
                print(f"最终生效配置已保存：{args.output}\nsha256: {digest}")
            elif config.pending:
                print("运行配置草稿结构检查通过，尚未就绪。待定字段：")
                for field in config.pending:
                    print(f"  {field}")
            else:
                print("运行配置就绪检查通过（含本地引用）。" if args.ready else "运行配置结构检查通过（未解析输入引用）。")
        elif args.command == "check-checkpoint":
            model_dir = check_checkpoint(args.file)
            print(f"Checkpoint 检查通过：{model_dir}（仅结构与文件存在；不哈希权重，未加载模型）。")
        elif args.command == "check-environment-index":
            index = check_environment_index(args.file)
            print(f"环境索引检查通过：{len(index['environments'])} 个环境版本。")
        elif args.command == "check-dataset":
            package = check_dataset(args.bundle_root)
            print(f"数据集离线检查通过：{package.manifest['dataset_id']} {package.manifest['version']}，{len(package.tasks)} 个已录取任务。")
        elif args.command == "check-calibration":
            summary = check_calibration_summary(args.bundle_root, args.summary_path)
            print(f"校准记录检查通过：{summary['task_id']} r{summary['task_revision']}，{summary['successes']}/{summary['N']}，{summary['admission']}。")
    except (ConfigError, ContractError, OSError, UnicodeError) as exc:
        prefix = "配置检查失败" if args.command in {"check-config", "check-run-config", "freeze-run-config"} else "协议检查失败"
        print(f"{prefix}：{exc}", file=sys.stderr)
        return 2
    return 0
