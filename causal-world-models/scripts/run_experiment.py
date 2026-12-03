#!/usr/bin/env python3
"""Generate, train, evaluate and render the full experiment with one command."""

import argparse
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from src.dataset import generate, write_data
from src.evaluate import evaluate
from src.train import fit_models
from src.visualize import visualize


def configuration(smoke=False):
    cfg = json.loads((ROOT / "configs/full.json").read_text())
    if smoke:
        cfg.update(json.loads((ROOT / "configs/smoke.json").read_text()))
    return cfg


def run(args):
    start = perf_counter()
    cfg = configuration(args.smoke)
    output = Path(args.output or (ROOT / "run_smoke" if args.smoke else ROOT))
    for name in ("data", "checkpoints", "results/logs", "results/figures", "results/metrics"):
        (output / name).mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    device = torch.device(args.device)
    if device.type == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS is unavailable. Use --device cpu.")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Use --device cpu.")
    print(f"Generating trajectories with {args.simulator} and training on {device}", flush=True)
    data = generate(cfg, args.simulator)
    write_data(data, output / "data")
    code = sorted([*ROOT.glob("src/*.py"), Path(__file__).resolve(),
                   *ROOT.glob("configs/*.json")])
    log = {"config": cfg, "simulator": args.simulator, "device": str(device), "smoke": args.smoke,
           "platform": platform.platform(), "python": platform.python_version(),
           "dependencies": {name: version(name) for name in ("numpy", "pandas", "matplotlib", "torch")},
           "source_sha256": {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
                             for path in code},
           "splits": {name: {"trajectories": len(values["force"]),
                             "transitions": values["force"].size,
                             "min_velocity_m_s": float(np.min(values["velocity"])),
                             "max_velocity_m_s": float(np.max(values["velocity"]))}
                      for name, values in data.items()}}
    if args.simulator == "pybullet":
        log["dependencies"]["pybullet"] = version("pybullet")
    manifest = output / "results/logs/run.json"
    manifest.write_text(json.dumps(log, indent=2) + "\n")
    checkpoints = fit_models(data["train"], data["val"], cfg, output, device)
    evaluate(data, cfg, output, device, checkpoints)
    visualize(output, cfg)
    log["duration_seconds"] = perf_counter() - start
    manifest.write_text(json.dumps(log, indent=2) + "\n")
    print(f'Completed in {log["duration_seconds"]:.1f} s. Artifacts at {output.resolve()}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--output", help="Artifact directory, default is the project root for a full run.")
    parser.add_argument("--device", choices=("cpu", "cuda", "mps"), default="cpu")
    parser.add_argument("--simulator", choices=("numerical", "pybullet"), default="numerical")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
