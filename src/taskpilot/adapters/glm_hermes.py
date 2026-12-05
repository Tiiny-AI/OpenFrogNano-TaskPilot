"""Compatibility imports; new code uses the provider-neutral teacher adapter."""
from taskpilot.adapters.teacher_hermes import (
    author_parameters, export_request, payload, render_prompt, send,
)

__all__ = ['author_parameters', 'export_request', 'payload', 'render_prompt', 'send']
