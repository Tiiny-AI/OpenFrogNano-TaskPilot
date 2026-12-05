"""Keep TaskPilot processes on original images when sharing hosts with RL."""

import os


def clear_rl_sandbox_environment(environ=None):
    """Drop RL-only sandbox settings, including inherited service environments."""
    environ = os.environ if environ is None else environ
    for key in tuple(environ):
        if key.startswith('SWE_SANDBOX_'):
            del environ[key]
