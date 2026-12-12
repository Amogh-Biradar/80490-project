#!/usr/bin/env python3
"""Serve a local animated replay and live progress for a run's saved artifacts."""

import argparse
import csv
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SPLITS = ("id", "mass", "friction", "combined", "composition")


def snapshot(output, split, index):
    result = {"ready": False, "log": "Waiting for trajectory generation…", "trained": 0}
    log = output / "console.log"
    if log.exists():
        result["log"] = "\n".join(log.read_text(errors="replace").splitlines()[-18:])
    result["trained"] = len(list((output / "checkpoints").glob("*.pt")))
    manifest = output / "results/logs/run.json"
    if not manifest.exists():
        return result
    run = json.loads(manifest.read_text())
    result.update(done="duration_seconds" in run, duration=run.get("duration_seconds"),
                  dt=run["config"]["dt"], seeds=run["config"]["seeds"],
                  simulator=run["simulator"])
    data_path = output / "data" / f"{split}.npz"
    if not data_path.exists():
        return result
    with np.load(data_path) as data:
        index = min(max(index, 0), len(data["mass"]) - 1)
        result.update(ready=True, count=len(data["mass"]), index=index,
                      trajectory=str(data["trajectory"][index]), mass=float(data["mass"][index]),
                      friction=float(data["friction"][index]), force=data["force"][index].tolist(),
                      position=data["position"][index].tolist(),
                      velocity=data["velocity"][index].tolist(), predictions={})
    # Show one explicitly labelled seed; aggregate outcome table uses every seed.
    seed = run["config"]["seeds"][0]
    for model in ("mlp", "feature", "structured", "analytical"):
        path = output / "results/predictions" / f"{model}_{-1 if model == 'analytical' else seed}" / f"{split}.npz"
        if path.exists():
            with np.load(path) as prediction:
                result["predictions"][model] = prediction["rollout_position"][index].tolist()
    summary = output / "results/metrics/summary.csv"
    if summary.exists():
        with summary.open() as stream:
            result["metrics"] = [dict(model=row["model"], mean=1000 * float(row["mean"]),
                                      low=1000 * float(row["ci_low"]), high=1000 * float(row["ci_high"]))
                                 for row in csv.DictReader(stream)
                                 if row["split"] == split and row["metric"] == "rollout_position_rmse"]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--port", type=int, default=8049)
    args = parser.parse_args()
    output = args.output.resolve()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            url = urlparse(self.path)
            if url.path == "/":
                content = Path(__file__).with_name("experiment_viewer.html").read_bytes()
                mime = "text/html; charset=utf-8"
            elif url.path == "/api":
                query = parse_qs(url.query)
                split = query.get("split", ["combined"])[0]
                if split not in SPLITS:
                    self.send_error(400)
                    return
                try:
                    payload = snapshot(output, split, int(query.get("index", ["0"])[0]))
                except (OSError, ValueError, EOFError):
                    payload = {"ready": False, "log": "Artifacts are being written; refreshing…"}
                content = json.dumps(payload, allow_nan=False).encode()
                mime = "application/json"
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", mime)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()
            self.wfile.write(content)

        def log_message(self, *_):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"Experiment viewer: http://127.0.0.1:{args.port} (artifacts: {output})", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
