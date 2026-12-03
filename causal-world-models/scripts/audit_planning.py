#!/usr/bin/env python3
"""Independently check the action grid, executed outcomes, aggregates and figure."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import torch

from audit_experiment import (MODELS, PAIRS, ROOT, TESTS, arrays, load,
                              network_from_checkpoint, same)


def terminal_position(data, force, cfg):
    v = data["velocity0"].copy()
    x = data["position0"].copy()
    for _ in range(cfg["steps"]):
        coefficient = data["friction"] * (1 + cfg["strength"] / (1 + cfg["speed_scale"] / v))
        v += cfg["dt"] * (force / data["mass"] - cfg["gravity"] * coefficient)
        x += cfg["dt"] * v
        assert np.all(v > 0)
    return x


def replay_grid(data, force, model, cfg):
    n = len(data["mass"])
    controls = np.broadcast_to(force, (n, len(force)))
    features = np.stack((np.broadcast_to(data["velocity0"][:, None], controls.shape),
                         controls, np.broadcast_to(data["mass"][:, None], controls.shape),
                         np.broadcast_to(data["friction"][:, None], controls.shape)), -1).astype("float32")
    position = np.broadcast_to(data["position0"][:, None], controls.shape).astype("float32")
    dt = np.float32(cfg["dt"])
    for _ in range(cfg["steps"]):
        features[..., 0] += model(torch.from_numpy(features)).numpy()
        position += dt * features[..., 0]
    return position


@torch.inference_mode()
def audit(root, check_render=False):
    torch.set_num_threads(1)
    run = json.loads((root / "results/logs/run.json").read_text())
    cfg = run["config"]
    log = json.loads((root / "results/logs/planning.json").read_text())
    assert log["simulator"] == run["simulator"]
    for relative, expected in log["source_sha256"].items():
        assert sha256((ROOT / relative).read_bytes()).hexdigest() == expected, relative
    grid = np.linspace(*cfg["force"], 31)
    same(grid, log["candidate_forces_n"])
    assert log["success_tolerance_m"] == 0.01
    raw = pd.read_csv(root / "results/metrics/planning_episodes.csv")
    summary = pd.read_csv(root / "results/metrics/planning_summary.csv").set_index(
        ["model", "split", "metric"])
    training = pd.read_csv(root / "results/logs/training_runs.csv")
    datasets = {key: load(root / "data" / f"{key}.npz") for key in ("train", "val", *TESTS)}
    assert len(raw) == (3 * len(cfg["seeds"]) + 1) * len(TESTS) * cfg["test_count"]
    assert not raw.duplicated(["model", "split", "seed", "trajectory"]).any()
    assert len(summary) == len(MODELS) * len(TESTS) * 2 and summary.index.is_unique
    target_rng = np.random.default_rng(cfg["dataset_seed"] + 2)
    n, b, nseed = cfg["test_count"], cfg["bootstrap"], len(cfg["seeds"])
    interventions = target_rng.uniform(*cfg["force"], n)
    draw_rng = np.random.default_rng(cfg["dataset_seed"] + 3)
    matched = draw_rng.integers(n, size=(b, n))
    draw_seed = draw_rng.integers(nseed, size=(b, nseed))
    for split in TESTS:
        data = datasets[split]
        target_force = interventions if split in PAIRS else target_rng.uniform(*cfg["force"], n)
        target = terminal_position(data, target_force, cfg)
        draw_rows = matched if split in PAIRS else draw_rng.integers(n, size=(b, n))
        for kind in MODELS:
            model_rows = raw[(raw.model == kind) & (raw.split == split)]
            output = []
            for seed in ([-1] if kind == "analytical" else sorted(cfg["seeds"])):
                model = network_from_checkpoint(root, kind, seed, cfg, arrays(datasets["train"]),
                                                arrays(datasets["val"]), training)
                rows = model_rows[model_rows.seed == seed].set_index("trajectory").loc[data["trajectory"]]
                predictions = replay_grid(data, grid, model, cfg)
                index = np.abs(predictions - target[:, None]).argmin(axis=1)
                action = grid[index]
                same(rows.target_m, target)
                same(rows.target_generating_force_n, target_force)
                same(rows.selected_force_n, action)
                same(rows.predicted_position_m, predictions[np.arange(n), index], 2e-7)
                executed = terminal_position(data, action, cfg)
                error = np.abs(executed - target)
                success = error <= 0.01
                same(rows.executed_position_m, executed)
                same(rows.absolute_error_m, error)
                same(rows.success, success)
                output.append(np.stack((error, success)))
            for i, metric in enumerate(("absolute_error_m", "success")):
                values = np.stack(output)[:, i]
                per_seed = values.mean(axis=1)
                by_draw = values[:, draw_rows].mean(axis=2).T
                if kind != "analytical":
                    by_draw = by_draw[np.arange(b)[:, None], draw_seed]
                low, high = np.percentile(by_draw.mean(axis=1), [2.5, 97.5])
                row = summary.loc[(kind, split, metric)]
                sd = np.std(per_seed, ddof=1) if len(per_seed) > 1 else np.nan
                same([row["mean"], row.seed_sd, row.ci_low, row.ci_high],
                     [per_seed.mean(), sd, low, high])
                same([row.n_trajectories, row.n_seeds], [n, len(per_seed)])
    if check_render:
        from run_planning import figure

        with TemporaryDirectory() as scratch:
            figure(summary.reset_index(), Path(scratch))
            assert ((Path(scratch) / "11_planning.png").read_bytes() ==
                    (root / "results/figures/11_planning.png").read_bytes())
        print("Planning PNG reproduced byte for byte from the audited summary.")
    for filename, signature in (("11_planning.png", b"\x89PNG"), ("11_planning.pdf", b"%PDF")):
        assert (root / "results/figures" / filename).read_bytes()[:4] == signature
    print(f"Planning audit passed: {len(raw):,} executed episodes, selected actions, "
          "all planning metrics and intervals, and the PNG/PDF figure pair.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT)
    parser.add_argument("--check-render", action="store_true")
    args = parser.parse_args()
    audit(args.output, args.check_render)
