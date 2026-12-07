"""Install the strict SWE solver policy in a dedicated Hermes service."""

import os


def install(server):
    """Install once in a dedicated process; expose no termination-policy switches."""
    service = server.service
    original = service.build_config

    def resolve(payload):
        config = original(payload)
        for name in ("max_time_seconds", "max_context_tokens"):
            value = payload.get(name)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be an explicit positive integer")
            config[name] = value
        if config["runner"] != "xml_tool_call" or config["reward_mode"] != "none":
            raise ValueError("TaskPilot uses the fixed xml_tool_call loop and external grading")
        return config

    service.build_config = resolve
    service.run_xml = service.run_solver
    from taskpilot.adapters.task_images import install as install_images
    install_images(service)


def serve():
    # The native Hermes reaper uses this env override. Set it before importing
    # Hermes and loading tools; model API waits do not refresh tool activity.
    os.environ.setdefault("TERMINAL_LIFETIME_SECONDS", "7200")
    import trajectory_server
    install(trajectory_server)
    trajectory_server.main()


if __name__ == "__main__":
    serve()
