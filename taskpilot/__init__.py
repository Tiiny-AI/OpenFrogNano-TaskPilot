"""TaskPilot's lightweight package entry point."""

from pathlib import Path

PROMPT_ROOT = Path(__file__).resolve().with_name("prompts")
__version__ = "0.1.0.dev0"

