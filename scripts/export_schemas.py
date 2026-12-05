"""Export the canonical protocol shapes, or check committed copies for drift."""

import argparse
import json
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from taskpilot.contracts.shapes import SHAPES, schema_document, schema_filename


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="只检查，不写文件")
    args = parser.parse_args()
    for kind in sorted(SHAPES):
        path = REPO / "schemas" / schema_filename(kind)
        expected = json.dumps(schema_document(kind), ensure_ascii=False, indent=2) + "\n"
        if args.check:
            if not path.exists() or path.read_text(encoding="utf-8") != expected:
                print(f"Schema 需要更新：{path}", file=sys.stderr)
                return 1
        else:
            path.write_text(expected, encoding="utf-8")
    print("Schema 副本一致。" if args.check else "Schema 已导出。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
