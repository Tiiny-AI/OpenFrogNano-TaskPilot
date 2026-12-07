"""Dedicated generator entry point using Hermes and existing Weave instrumentation.

Use an isolated source snapshot. Disable model SDK retries and bound each model
request by the remaining episode time; tools retain their explicit timeouts.
"""

import argparse
from pathlib import Path
import signal
import sys
import time


def install(server):
    service = server.service
    from taskpilot.generation import next_protocol

    def validate_submission(export, spec):
        verdict = next_protocol.validate_export(export, spec)
        if verdict.get('accepted'):
            return verdict
        error = verdict.get('error')
        return dict(accepted=False, recoverable=bool(verdict.get('recoverable')),
            error=error if isinstance(error, dict) else dict(
                code=verdict.get('error_code', 'invalid_model_output'), message=str(error)))

    service.submission_validator = validate_submission
    handler = getattr(service, 'request_handler', None)
    if handler is not None:
        original_get = handler.do_GET
        def get(request):
            if request.path.split('?', 1)[0] == '/taskpilot/capabilities':
                ready = (2 in getattr(service, 'submission_protocols', ())
                    and service.submission_validator is validate_submission)
                request._send_json(200, dict(ok=ready, artifact_submission_protocols=[2] if ready else [],
                    generation_workflows={'issue_first': 1} if ready else {}))
                return
            return original_get(request)
        handler.do_GET = get
    original_config, original_client = service.build_config, service.open_client
    original_export = service.export_patch

    def export(*args, **kwargs):
        from sandbox.processes import process_registry
        if process_registry.has_active_processes(args[1]):
            import json
            return dict(passed=True, status="passed", exit_code=0, output=json.dumps(dict(
                export_version=1, status="invalid_candidate", error_code="background_processes_active",
                error="Background tools still running at export")))
        return original_export(*args, **kwargs)

    def build(payload):
        if payload.get('artifact_submission') is not None and 2 not in getattr(service, 'submission_protocols', ()):
            raise ValueError('issue_first requires matching Hermes artifact submission support')
        config = original_config(payload)
        seconds = payload.get("max_time_seconds")
        if type(seconds) is not int or seconds <= 0:
            raise ValueError("Generator requires explicit max_time_seconds")
        if config["runner"] != "openai_tool_call" or config["reward_mode"] != "none":
            raise ValueError("Generator uses native tools and external validation")
        config["max_time_seconds"] = seconds
        return config

    def client(config):
        api = original_client(config)
        api.max_retries = 0
        deadline = time.monotonic() + config["max_time_seconds"]
        # Share the same start time with the native loop, including registration.
        api._trajectory_deadline = deadline

        def bound(resource):
            create = resource.create
            def bounded(**kwargs):
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("TaskPilot generator episode deadline exceeded")
                timeout = kwargs.get('timeout')
                requested = timeout if isinstance(timeout, (int, float)) else config['request_timeout']
                return create(**dict(kwargs, timeout=min(config['request_timeout'], requested, remaining)))
            resource.create = bounded
        bound(api.chat.completions)
        if getattr(api, 'responses', None) is not None:
            bound(api.responses)
        return api

    service.build_config, service.open_client = build, client
    service.export_patch = export
    from taskpilot.adapters.task_images import install as install_images
    store = install_images(service)
    from taskpilot.adapters.source_check_server import install as install_source_checks
    install_source_checks(service, images=store)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hermes-path", type=Path, help="Hermes checkout override for a source deployment")
    parser.add_argument("--weave-harness-path")
    parser.add_argument("--weave-project")
    parser.add_argument("--host", required=True)
    parser.add_argument("--port", type=int, required=True)
    args = parser.parse_args()
    if bool(args.weave_project) != bool(args.weave_harness_path):
        parser.error("Weave tracing requires both --weave-project and --weave-harness-path")
    if args.hermes_path is not None:
        if not (args.hermes_path / "trajectory_server.py").is_file():
            parser.error("--hermes-path must contain trajectory_server.py")
        sys.path.insert(0, str(args.hermes_path.resolve()))
    import trajectory_server
    install(trajectory_server)
    client = None
    if args.weave_project:
        sys.path.insert(0, args.weave_harness_path)
        import weave
        from hermes_weave import Tracer
        client = weave.init(args.weave_project, settings={"implicitly_patch_integrations": False})
        Tracer(client).install(trajectory_server)

    def stop(signum, frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, stop)
    try:
        trajectory_server.serve(host=args.host, port=args.port)
    finally:
        if client is not None:
            client.flush()


if __name__ == "__main__":
    main()
