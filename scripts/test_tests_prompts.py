#!/usr/bin/env python3
"""Compare test-author prompts against frozen issues and implementation patches."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'harness/swe-grader/src'))
from taskpilot.prompt_test.tests_runner import main

if __name__ == '__main__':
    raise SystemExit(main())
