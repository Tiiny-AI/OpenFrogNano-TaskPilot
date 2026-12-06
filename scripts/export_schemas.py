"""Export the TaskPilot JSON Schemas to a directory."""

import argparse
import json
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from taskpilot.contracts.shapes import SHAPES, schema_document, schema_filename


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="Directory for the generated JSON files")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for kind in sorted(SHAPES):
        path = args.output / schema_filename(kind)
        path.write_text(json.dumps(schema_document(kind), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Exported {len(SHAPES)} schemas to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
