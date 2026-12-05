"""CLI for the shared HTTP grader; execution dependencies load only for serve."""

import argparse
import os
from pathlib import Path
import signal
import sys
import threading
import time
import tomllib

from swe_grader import __version__


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="swe-grader", description="Shared SWE grading service.")
    parser.add_argument("--version", action="version", version=f"swe-grader {__version__}")
    commands = parser.add_subparsers(dest="command")
    serve = commands.add_parser("serve", help="Start the shared HTTP grader")
    serve.add_argument("config", type=Path)
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return 0
    from swe_grader.executor import DockerExecutor
    from swe_grader.resources import ResourceLoader
    from swe_grader.service import JobManager, Server
    config = tomllib.loads(args.config.read_text())
    expected = {"config_version", "host", "port", "state_dir", "instance_lock", "output_root",
                "local_root", "harness_root", "workers", "queue_timeout_s", "report_retention_s", "max_timeout_s",
                "max_cpus", "max_memory_mb", "protected_paths"}
    optional = {"container_network", "resource_roots", "resource_scopes", "datasets", "patch_roots",
                "dataset_queue_timeout_s", "cleanup_timeout_s"}
    if not expected <= set(config) <= expected | optional or type(config["config_version"]) is not int or config["config_version"] != 1:
        parser.error("Unsupported or incomplete service configuration")
    container_network = config.get("container_network", "bridge")
    if container_network not in ("bridge", "none"):
        parser.error("container_network must be bridge or none")
    for field in ("workers", "queue_timeout_s", "report_retention_s", "max_timeout_s", "max_cpus", "max_memory_mb", "port"):
        if type(config[field]) is not int or config[field] <= 0:
            parser.error(f"{field} must be a positive integer")
    for field in ('dataset_queue_timeout_s', 'cleanup_timeout_s'):
        if field in config and (type(config[field]) is not int or config[field] <= 0):
            parser.error(f"{field} must be a positive integer")
    state_dir = Path(config["state_dir"])
    state_dir.mkdir(parents=True, exist_ok=True)
    loader = ResourceLoader(config.get('resource_roots', ()), scopes=config.get('resource_scopes', ()),
                            datasets=config.get('datasets'), patch_roots=config.get('patch_roots', ()))
    executor = DockerExecutor(config["output_root"], config["local_root"], config["harness_root"],
                              protected_paths=config["protected_paths"], container_network=container_network,
                              cleanup_timeout_s=config.get('cleanup_timeout_s', 120))
    try:
        manager = JobManager(loader, executor, instance_lock=config["instance_lock"],
                             dataset_queue_timeout_s=config.get('dataset_queue_timeout_s', 60),
                             **{key: config[key] for key in ("workers", "queue_timeout_s", "report_retention_s",
                                                             "max_timeout_s", "max_cpus", "max_memory_mb")})
    except RuntimeError as exc:
        parser.error(str(exc))
    server = None
    monitor_stop = threading.Event()
    readiness_path = state_dir / "readiness.json"

    def write_readiness():
        from swe_grader.protocol import encode
        value = dict(observed_at=time.time(), pid=os.getpid(), **manager.readiness(),
                     **(server.stats() if server is not None else {}))
        temporary = readiness_path.with_suffix('.tmp')
        temporary.write_bytes(encode(value))
        temporary.replace(readiness_path)

    def readiness_monitor():
        while not monitor_stop.is_set():
            try:
                write_readiness()
            except Exception as exc:
                print(f"Grader readiness write failed: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
            monitor_stop.wait(5)

    monitor = threading.Thread(target=readiness_monitor, daemon=True, name='grader-readiness')
    monitor.start()

    def stop(*_):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, stop)
    try:
        # Binding can fail after the manager has started non-daemon workers.
        # Include server construction in the same cleanup path as serving.
        server = Server((config["host"], config["port"]), manager)
        print(f"swe-grader listening on {config['host']}:{server.server_port}", flush=True)
        server.serve_forever(poll_interval=0.2)
    except KeyboardInterrupt:
        pass
    finally:
        # Finish cooperative cancellation even if another stop signal arrives.
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        manager.request_stop()
        if server is not None:
            server.server_close()
        while True:
            try:
                manager.close()
                break
            except Exception as exc:
                print(f"Grader shutdown incomplete; process and service lock retained: {exc}", file=sys.stderr, flush=True)
                time.sleep(5)
        monitor_stop.set()
        monitor.join()
        write_readiness()
    return 0
