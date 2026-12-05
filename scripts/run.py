#!/usr/bin/env python3
"""TaskPilot CLI；模型、Ray 与网络仅在参数检查完成后进入管线时使用。"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from taskpilot.runner import main

if __name__ == '__main__':
    raise SystemExit(main())
