#!/usr/bin/env python3
"""Regenerate visualizations and preserve the original numerical run manifest."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.visualize import visualize


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT)
    parser.add_argument("--reason", required=True)
    args = parser.parse_args()
    logs = args.output / "results/logs"
    manifest = json.loads((logs / "run.json").read_text())
    if "duration_seconds" not in manifest:
        raise RuntimeError("Wait for the original run to finish")
    source = "src/visualize.py"
    new = hashlib.sha256((ROOT / source).read_bytes()).hexdigest()
    new_record = {
        "reason": args.reason,
        "previous_sha256": manifest["source_sha256"][source],
        "source_sha256": new,
    }
    visualize(args.output, manifest["config"])
    (logs / "figure_revision.json").write_text(json.dumps(new_record, indent=2) + "\n")
