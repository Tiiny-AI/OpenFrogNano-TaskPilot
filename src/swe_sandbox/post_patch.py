"""Apply the offline pip policy when consuming prepared post-patch recipes.

This execution policy deliberately lives outside the preparation fingerprint:
existing catalog/image identities remain valid. Original-image initialization
and TaskPilot requests do not use this transformation.
"""
import re

# Qualified recipes contain standalone shell commands, not arbitrary generated
# Python/heredoc bodies. Match command positions only; never rewrite filenames
# or quoted test data containing "pip install".
_INSTALL = re.compile(
    r'(?m)^([ \t]*(?:\([ \t]*)?)'
    r'((?:python[0-9.]*[ \t]+-m[ \t]+)?pip[0-9.]*[ \t]+install)'
    r'(?=[ \t]|$)([^\n]*)$')


def offline_post_patch_steps(steps):
    """Return new steps; keep build wrappers, options and source specs intact."""
    def rewrite(match):
        leading, command, arguments = match.groups()
        flag = '' if re.search(r'(?:^|\s)--no-index(?:\s|$)', arguments) else ' --no-index'
        # Command-scoped variables reach build subprocesses without changing
        # the environment in which the project's tests subsequently execute.
        return (leading + 'PIP_NO_INDEX=1 PIP_DISABLE_PIP_VERSION_CHECK=1 ' +
                command + flag + arguments)
    return [_INSTALL.sub(rewrite, step) for step in steps]
