#!/usr/bin/env python3
"""Run the optional planning extension with frozen core checkpoints."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import torch

from src.dataset import TESTS, read_split
from src.models import LEARNED, MODELS, CoulombReference
from src.planning import select_action
from src.simulation import simulate
from src.train import load_checkpoint
from src.visualize import COLOR, MARKER, SPLIT, model_legend, plt, save


def execute(data, forces, cfg, engine):
    schedule = np.repeat(forces[:, None], cfg["steps"], axis=1)
    position, _ = simulate(data["position0"], data["velocity0"], schedule,
                           data["mass"], data["friction"], cfg, engine)
    return position[:, -1]


def summaries(episodes, cfg):
    random = np.random.default_rng(cfg["dataset_seed"] + 3)
    count = cfg["test_count"]
    draws = cfg["bootstrap"]
    shared = random.integers(count, size=(draws, count))
    seed_idx = random.integers(len(cfg["seeds"]), size=(draws, len(cfg["seeds"])))
    summary = []
    for split in TESTS:
        cluster = shared if split in ("mass", "friction", "combined") else random.integers(
            count, size=(draws, count))
        for name in MODELS:
            subset = episodes[(episodes.split == split) & (episodes.model == name)]
            for metric in ("absolute_error_m", "success"):
                values = subset.pivot(index="seed", columns="trajectory", values=metric).to_numpy()
                per_seed = values.mean(axis=1)
                sample = values[:, cluster].mean(axis=-1).T
                if len(values) > 1:
                    sample = np.take_along_axis(sample, seed_idx, axis=1)
                low, high = np.quantile(sample.mean(axis=1), [0.025, 0.975])
                summary.append({"model": name, "split": split, "metric": metric,
                                "mean": per_seed.mean(),
                                "seed_sd": per_seed.std(ddof=1) if len(values) > 1 else np.nan,
                                "ci_low": low, "ci_high": high, "n_trajectories": count,
                                "n_seeds": len(values)})
    return pd.DataFrame(summary)


def figure(summary, destination):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.9), layout="constrained")
    for ax, metric, label, factor in zip(
        axes, ("absolute_error_m", "success"), ("Mean target error (cm)", "Success within 1 cm (%)"),
        (100, 100),
    ):
        for index, model in enumerate(MODELS):
            rows = summary[(summary.model == model) & (summary.metric == metric)]
            rows = rows.set_index("split").loc[list(TESTS)]
            x = np.arange(len(TESTS)) + (index - 1.5) * 0.17
            ax.vlines(x, rows.ci_low * factor, rows.ci_high * factor, color=COLOR[model])
            ax.scatter(x, rows["mean"] * factor, marker=MARKER[model], color=COLOR[model], s=23)
        ax.set(ylabel=label, xticks=np.arange(len(TESTS)), xticklabels=[SPLIT[s] for s in TESTS])
        ax.tick_params(axis="x", labelrotation=24)
        if metric == "success":
            ax.set_ylim(-4, 104)
    model_legend(fig, points=True)
    save(fig, destination, "11_planning")


def planning(root):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    log = json.loads((root / "results/logs/run.json").read_text())
    cfg, engine = log["config"], log["simulator"]
    candidates = np.linspace(*cfg["force"], 31)
    tolerance = 0.01
    rng = np.random.default_rng(cfg["dataset_seed"] + 2)
    shared_forces = rng.uniform(*cfg["force"], cfg["test_count"])
    models = [(kind, seed, load_checkpoint(root / "checkpoints" / f"{kind}_{seed}.pt")[0])
              for kind in LEARNED for seed in sorted(cfg["seeds"])]
    models.append(("analytical", -1, CoulombReference(cfg["dt"], cfg["gravity"])))
    records = []
    for split in TESTS:
        data = read_split(root / "data", split)
        # Continuous hidden generating force makes the target reachable without guaranteeing it is on the grid.
        target_force = (shared_forces if split in ("mass", "friction", "combined")
                        else rng.uniform(*cfg["force"], len(data["mass"])))
        target = execute(data, target_force, cfg, engine)
        for kind, seed, model in models:
            action, predicted = select_action(model, data, target, candidates, cfg)
            actual = execute(data, action, cfg, engine)
            error = np.abs(actual - target)
            records.append(pd.DataFrame({"model": kind, "seed": seed, "split": split,
                                         "trajectory": data["trajectory"], "target_m": target,
                                         "target_generating_force_n": target_force,
                                         "selected_force_n": action, "predicted_position_m": predicted,
                                         "executed_position_m": actual, "absolute_error_m": error,
                                         "success": (error <= tolerance).astype(int)}))
    episodes = pd.concat(records, ignore_index=True)
    summary = summaries(episodes, cfg)
    episodes.to_csv(root / "results/metrics/planning_episodes.csv", index=False)
    summary.to_csv(root / "results/metrics/planning_summary.csv", index=False)
    inputs = {"simulator": engine, "target_seed": cfg["dataset_seed"] + 2,
              "bootstrap_seed": cfg["dataset_seed"] + 3, "candidate_forces_n": candidates.tolist(),
              "success_tolerance_m": tolerance,
              "source_sha256": {str(file.relative_to(ROOT)): sha256(file.read_bytes()).hexdigest()
                                for file in (Path(__file__).resolve(), ROOT / "src/planning.py")}}
    (root / "results/logs/planning.json").write_text(json.dumps(inputs, indent=2) + "\n")
    figure(summary, root / "results/figures")
    print(f"Planning completed with {len(episodes):,} executed episodes.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT)
    planning(parser.parse_args().output)
