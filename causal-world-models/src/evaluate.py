"""Teacher-forced, free-running, and paired intervention evaluation."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .dataset import PAIRED, TESTS
from .models import MODELS, CoulombReference
from .simulation import integrate
from .train import load_checkpoint

METRICS = {
    "velocity_mae": ("velocity_ae", False),
    "velocity_rmse": ("velocity_se", True),
    "rollout_position_rmse": ("rollout_position_se", True),
    "rollout_terminal_position_rmse": ("terminal_position_se", True),
    "rollout_invalid_rate": ("invalid_rollout", False),
}
EFFECT_METRICS = {
    "effect_velocity_mae": "effect_velocity_ae",
    "effect_position_mae": "effect_position_ae",
    "effect_velocity_direction_accuracy": "effect_velocity_correct",
    "effect_position_direction_accuracy": "effect_position_correct",
    "actual_velocity_effect_mean": "actual_velocity_effect",
    "predicted_velocity_effect_mean": "predicted_velocity_effect",
    "actual_position_effect_mean": "actual_position_effect",
    "predicted_position_effect_mean": "predicted_position_effect",
}
DIRECTION_TOL = 1e-8


@torch.inference_mode()
def predict(model, data, dt, device):
    force, mass, friction, x, v = (torch.as_tensor(data[key], dtype=torch.float32, device=device)
                                   for key in ("force", "mass", "friction", "position", "velocity"))
    inputs = torch.stack([v[:, :-1], force, mass[:, None].expand_as(force),
                          friction[:, None].expand_as(force)], dim=-1)
    teacher_velocity = v[:, :-1] + model(inputs)
    xs, vs = [x[:, 0]], [v[:, 0]]
    for command in force.T:
        features = torch.stack([vs[-1], command, mass, friction], dim=-1)
        next_x, next_v = integrate(xs[-1], vs[-1], model(features), dt)
        xs.append(next_x)
        vs.append(next_v)
    return {
        "trajectory": data["trajectory"],
        "teacher_velocity": teacher_velocity.cpu().numpy(),
        "rollout_position": torch.stack(xs, dim=1).cpu().numpy(),
        "rollout_velocity": torch.stack(vs, dim=1).cpu().numpy(),
    }


def trajectory_scores(data, predictions):
    velocity_error = predictions["teacher_velocity"] - data["velocity"][:, 1:]
    position_error = predictions["rollout_position"][:, 1:] - data["position"][:, 1:]
    return pd.DataFrame({
        "trajectory": data["trajectory"],
        "mass": data["mass"],
        "friction": data["friction"],
        "velocity_ae": np.abs(velocity_error).mean(axis=1),
        "velocity_se": np.square(velocity_error).mean(axis=1),
        "rollout_position_se": np.square(position_error).mean(axis=1),
        "terminal_position_se": np.square(position_error[:, -1]),
        "invalid_rollout": (predictions["rollout_velocity"][:, 1:] <= 0).any(axis=1).astype(int),
    })


def direction(values):
    return (values > DIRECTION_TOL).astype(int) - (values < -DIRECTION_TOL).astype(int)


def intervention_scores(anchor, changed, anchor_prediction, changed_prediction):
    frame = pd.DataFrame({"trajectory": changed["trajectory"]})
    for state in ("velocity", "position"):
        actual = changed[state][:, -1] - anchor[state][:, -1]
        key = f"rollout_{state}"
        predicted = (changed_prediction[key][:, -1].astype(np.float64) -
                     anchor_prediction[key][:, -1])
        frame[f"actual_{state}_effect"] = actual
        frame[f"predicted_{state}_effect"] = predicted
        frame[f"effect_{state}_ae"] = np.abs(actual - predicted)
        frame[f"effect_{state}_correct"] = (direction(actual) == direction(predicted)).astype(int)
    return frame


def bootstrap_estimates(matrix, root, draws, seed_idx, trajectory_idx):
    """Estimate seed means on original and crossed resamples of seeds/trajectories."""
    transform = np.sqrt if root else np.asarray
    values = transform(matrix.mean(axis=1))
    boot = transform(matrix[seed_idx[:, :, None], trajectory_idx[:, None, :]].mean(axis=2))
    return values, boot.mean(axis=1)


def uncertainty_row(values, bootstrap, **labels):
    low, high = np.quantile(bootstrap, [0.025, 0.975])
    return {**labels, "mean": values.mean(),
            "seed_sd": values.std(ddof=1) if len(values) > 1 else np.nan,
            "ci_low": low, "ci_high": high, "n_seeds": len(values)}


def matrix_for(frame, model, split, column):
    rows = frame[(frame.model == model) & (frame.split == split)]
    return rows.pivot(index="seed", columns="trajectory", values=column).to_numpy()


def summarize(scores, effects, cfg):
    rng = np.random.default_rng(cfg["dataset_seed"] + 1)
    draws = cfg["bootstrap"]
    count = cfg["test_count"]
    # Matched rows for the three intervention variants and matched model evaluations.
    shared = rng.integers(count, size=(draws, count))
    cluster_indices = {split: shared if split in PAIRED else rng.integers(count, size=(draws, count))
                       for split in TESTS}
    seed_indices = rng.integers(len(cfg["seeds"]), size=(draws, len(cfg["seeds"])))
    deterministic = np.zeros((draws, 1), dtype=int)
    estimates, interventions, gaps, contrasts = [], [], [], []
    for metric, (column, root) in METRICS.items():
        stored = {}
        for model in MODELS:
            seeds = deterministic if model == "analytical" else seed_indices
            for split in TESTS:
                matrix = matrix_for(scores, model, split, column)
                values, boot = bootstrap_estimates(matrix, root, draws, seeds, cluster_indices[split])
                estimates.append(uncertainty_row(values, boot, model=model, split=split,
                                                 metric=metric, n_trajectories=count))
                stored[model, split] = values, boot
            id_values, id_boot = stored[model, "id"]
            for split in TESTS[1:]:
                values, boot = stored[model, split]
                gaps.append(uncertainty_row(values - id_values, boot - id_boot, model=model,
                                            split=split, metric=metric, n_trajectories=count))
        if metric in ("velocity_rmse", "rollout_position_rmse"):
            for split in TESTS:
                values, boot = stored["structured", split]
                for comparator in ("mlp", "feature"):
                    other, other_boot = stored[comparator, split]
                    contrasts.append(uncertainty_row(values - other, boot - other_boot,
                                                     comparator=comparator, split=split,
                                                     metric=metric, n_trajectories=count))
    for model in MODELS:
        seeds = deterministic if model == "analytical" else seed_indices
        for split in PAIRED:
            for metric, column in EFFECT_METRICS.items():
                matrix = matrix_for(effects, model, split, column)
                values, boot = bootstrap_estimates(matrix, False, draws, seeds, shared)
                interventions.append(uncertainty_row(values, boot, model=model, split=split,
                                                     metric=metric, n_trajectories=count))
    return tuple(pd.DataFrame(rows) for rows in (estimates, interventions, gaps, contrasts))


def evaluate(data, cfg, root, device, paths):
    root = Path(root)
    scores, effects = [], []
    models = [load_checkpoint(path, device) for path in paths]
    models.append((CoulombReference(cfg["dt"], cfg["gravity"]).to(device), -1))
    for model, seed in models:
        kind = model.kind if hasattr(model, "kind") else "analytical"
        destination = root / "results/predictions" / f"{kind}_{seed}"
        destination.mkdir(parents=True, exist_ok=True)
        saved = {}
        for split in (*TESTS, "anchor", "sweep_mass", "sweep_friction"):
            prediction = predict(model, data[split], cfg["dt"], device)
            saved[split] = prediction
            np.savez_compressed(destination / f"{split}.npz", **prediction)
            scores.append(trajectory_scores(data[split], prediction).assign(
                model=kind, seed=seed, split=split))
        for split in PAIRED:
            effects.append(intervention_scores(data["anchor"], data[split], saved["anchor"],
                                               saved[split]).assign(model=kind, seed=seed, split=split))
    trajectory = pd.concat(scores, ignore_index=True)
    effect = pd.concat(effects, ignore_index=True)
    output = root / "results/metrics"
    trajectory.to_csv(output / "trajectory_scores.csv", index=False)
    effect.to_csv(output / "paired_effects.csv", index=False)
    for name, table in zip(("summary", "intervention_summary", "generalization_gaps", "contrasts"),
                           summarize(trajectory, effect, cfg)):
        table.to_csv(output / f"{name}.csv", index=False)
