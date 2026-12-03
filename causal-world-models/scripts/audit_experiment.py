#!/usr/bin/env python3
"""Recompute physical trajectories, predictions, and all metric tables independently."""

import argparse
from importlib.metadata import version
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.models import WorldModel

TESTS = ["id", "mass", "friction", "combined", "composition"]
PAIRS = ["mass", "friction", "combined"]
MODELS = ["mlp", "feature", "structured", "analytical"]


def same(actual, expected, atol=1e-12):
    np.testing.assert_allclose(actual, expected, rtol=1e-9, atol=atol, equal_nan=True)


def load(path):
    with np.load(path) as file:
        return dict(file)


def physics(data, cfg):
    signatures = set()
    identifiers = set()
    for name, d in data.items():
        assert len(set(d["trajectory"])) == len(d["trajectory"])
        assert identifiers.isdisjoint(d["trajectory"])
        identifiers.update(d["trajectory"])
        for initial in zip(d["position0"], d["velocity0"], d["mass"], d["friction"], map(tuple, d["force"])):
            assert initial not in signatures
            signatures.add(initial)
        x, v = d["position0"].copy(), d["velocity0"].copy()
        same(d["position"][:, 0], x)
        same(d["velocity"][:, 0], v)
        # Compute in force units before dividing by mass.
        normal_load = d["mass"] * cfg["gravity"]
        for t in range(cfg["steps"]):
            coefficient = d["friction"] * (
                1 + cfg["strength"] / (1 + cfg["speed_scale"] / v))
            v += (d["force"][:, t] - normal_load * coefficient) * cfg["dt"] / d["mass"]
            x += v * cfg["dt"]
            assert np.all(v > 0)
            same(d["position"][:, t + 1], x)
            same(d["velocity"][:, t + 1], v)
        cutoff_m, cutoff_mu = cfg["composition_cut"]
        high = (d["mass"] >= cutoff_m) & (d["friction"] >= cutoff_mu)
        if name in ("train", "val", "id", "anchor"):
            assert not high.any()
        if name == "composition":
            assert high.all()
    for name in PAIRS:
        for key in ("position0", "velocity0", "force", "mass", "friction"):
            if key == name or (name == "combined" and key in ("mass", "friction")):
                assert (data[name][key] > data["anchor"][key]).all()
            else:
                same(data[name][key], data["anchor"][key])
    for key in ("mass", "friction"):
        same(data["combined"][key], data[key][key])


def network_from_checkpoint(root, kind, seed, cfg, train, val, training):
    if kind == "analytical":
        def coulomb(z):
            return (z[..., 1] / z[..., 2] - cfg["gravity"] * z[..., 3]) * cfg["dt"]
        return coulomb
    checkpoint = torch.load(root / "checkpoints" / f"{kind}_{seed}.pt",
                            weights_only=True, map_location="cpu")
    model = WorldModel(kind, cfg["dt"], cfg["gravity"]).eval()
    model.load_state_dict(checkpoint["state_dict"])
    assert checkpoint["seed"] == seed and checkpoint["model"] == kind
    assert checkpoint["parameters"] == sum(p.numel() for p in model.parameters())
    inputs, target = train
    features = inputs
    if kind == "feature":
        features = np.column_stack((inputs, inputs[:, 1] / inputs[:, 2]))
    if kind == "structured":
        features = inputs[:, :1]
    same(model.input_mean.numpy(), features.mean(axis=0, dtype=np.float64), 2e-6)
    same(model.input_std.numpy(), features.std(axis=0, dtype=np.float64), 2e-6)
    same(model.target_mean.item(), target.mean(dtype=np.float64), 2e-7)
    same(model.target_std.item(), target.std(dtype=np.float64), 2e-7)
    actual = torch.mean((model(torch.from_numpy(val[0])) - torch.from_numpy(val[1])) ** 2).item()
    same(actual, checkpoint["best_val_mse"], 1e-10)
    candidates = training[(training.model == kind) & (training.seed == seed)]
    assert len(candidates) == len(cfg["learning_rates"])
    chosen = candidates.loc[candidates.best_val_mse.idxmin()]
    same(chosen.learning_rate, checkpoint["learning_rate"])
    assert chosen.best_epoch == checkpoint["best_epoch"] and chosen.selected
    return model


def arrays(data):
    v = data["velocity"][:, :-1]
    force = data["force"]
    mass = np.broadcast_to(data["mass"][:, None], force.shape)
    friction = np.broadcast_to(data["friction"][:, None], force.shape)
    x = np.stack((v, force, mass, friction), -1).astype("float32")
    y = np.diff(data["velocity"], axis=1).astype("float32")
    return x.reshape(-1, 4), y.ravel()


def replay(data, model, pred, dt):
    z, _ = arrays(data)
    x = data["position"].astype("float32")
    v = data["velocity"].astype("float32")
    n, h = data["force"].shape
    z = z.reshape(n, h, 4)
    direct = v[:, :-1] + model(torch.from_numpy(z)).numpy()
    np.testing.assert_array_equal(data["trajectory"], pred["trajectory"])
    same(direct, pred["teacher_velocity"], 1e-7)
    rollout_x = np.empty_like(x)
    rollout_v = np.empty_like(v)
    rollout_x[:, 0], rollout_v[:, 0] = x[:, 0], v[:, 0]
    for t in range(h):
        step = z[:, t].copy()
        step[:, 0] = rollout_v[:, t]
        rollout_v[:, t + 1] = rollout_v[:, t] + model(torch.from_numpy(step)).numpy()
        rollout_x[:, t + 1] = rollout_x[:, t] + np.float32(dt) * rollout_v[:, t + 1]
    same(rollout_x, pred["rollout_position"], 2e-7)
    same(rollout_v, pred["rollout_velocity"], 5e-7)
    residual_v = pred["teacher_velocity"] - data["velocity"][:, 1:]
    residual_x = pred["rollout_position"] - data["position"]
    return dict(zip(("velocity_ae", "velocity_se", "rollout_position_se", "terminal_position_se",
                     "invalid_rollout"),
                    (np.mean(abs(residual_v), 1), np.sum(residual_v ** 2, 1) / h,
                     np.sum(residual_x[:, 1:] ** 2, 1) / h, residual_x[:, -1] ** 2,
                     np.min(pred["rollout_velocity"][:, 1:], 1) <= 0)))


def table_index(path, cols):
    result = pd.read_csv(path).set_index(cols)
    assert result.index.is_unique
    return result.sort_index()


def checks_for_aggregates(output, cfg, metrics, effects):
    summary = table_index(output / "summary.csv", ["model", "split", "metric"])
    gaps = table_index(output / "generalization_gaps.csv", ["model", "split", "metric"])
    contrasts = table_index(output / "contrasts.csv", ["comparator", "split", "metric"])
    interventions = table_index(output / "intervention_summary.csv", ["model", "split", "metric"])
    rng = np.random.default_rng(cfg["dataset_seed"] + 1)
    n, b, nseed = cfg["test_count"], cfg["bootstrap"], len(cfg["seeds"])
    pairs = rng.integers(n, size=(b, n))
    indices = {"id": rng.integers(n, size=(b, n)), "mass": pairs, "friction": pairs,
               "combined": pairs, "composition": rng.integers(n, size=(b, n))}
    seed_index = rng.integers(nseed, size=(b, nseed))

    def distribution(source, m, s, column, rmse=False):
        matrix = np.stack(source[m, s, column])
        sample = np.take(matrix, indices[s], axis=1).mean(axis=-1).T
        raw = matrix.mean(axis=-1)
        if rmse:
            raw = raw ** 0.5
            sample = sample ** 0.5
        if m != "analytical":
            sample = np.take_along_axis(sample, seed_index, axis=1)
        return raw, sample.mean(axis=1)

    def verify(table, key, values, bootstrap):
        row = table.loc[key]
        sd = np.std(values, ddof=1) if len(values) > 1 else np.nan
        same([values.mean(), sd, *np.percentile(bootstrap, [2.5, 97.5]), len(values), n],
             [row["mean"], row.seed_sd, row.ci_low, row.ci_high, row.n_seeds, row.n_trajectories])
        table.drop(index=key, inplace=True)

    definitions = [
        ("velocity_mae", "velocity_ae"), ("velocity_rmse", "velocity_se"),
        ("rollout_position_rmse", "rollout_position_se"),
        ("rollout_terminal_position_rmse", "terminal_position_se"),
        ("rollout_invalid_rate", "invalid_rollout"),
    ]
    for name, column in definitions:
        cache = {(m, s): distribution(metrics, m, s, column, name.endswith("rmse"))
                 for m in MODELS for s in TESTS}
        for m in MODELS:
            for s in TESTS:
                values, boot = cache[m, s]
                verify(summary, (m, s, name), values, boot)
                if s != "id":
                    control, boot_control = cache[m, "id"]
                    verify(gaps, (m, s, name), values - control, boot - boot_control)
        if name in ("velocity_rmse", "rollout_position_rmse"):
            for s in TESTS:
                for m in ("mlp", "feature"):
                    first, first_boot = cache["structured", s]
                    second, second_boot = cache[m, s]
                    verify(contrasts, (m, s, name), first - second, first_boot - second_boot)
    for m in MODELS:
        for s in PAIRS:
            for state in ("velocity", "position"):
                for suffix, metric in (
                    (f"actual_{state}_effect", f"actual_{state}_effect_mean"),
                    (f"predicted_{state}_effect", f"predicted_{state}_effect_mean"),
                    (f"effect_{state}_ae", f"effect_{state}_mae"),
                    (f"effect_{state}_correct", f"effect_{state}_direction_accuracy"),
                ):
                    verify(interventions, (m, s, metric), *distribution(effects, m, s, suffix))
    assert all(frame.empty for frame in (summary, gaps, contrasts, interventions))


@torch.inference_mode()
def audit(root, check_render=False):
    torch.set_num_threads(1)
    log = json.loads((root / "results/logs/run.json").read_text())
    cfg = log["config"]
    expected_hashes = log["source_sha256"].copy()
    revision_path = root / "results/logs/figure_revision.json"
    if revision_path.exists():
        revision = json.loads(revision_path.read_text())
        source = "src/visualize.py"
        if revision["previous_sha256"] == expected_hashes[source]:
            expected_hashes[source] = revision["source_sha256"]
        else:
            assert revision["source_sha256"] == expected_hashes[source]
    for relative, expected in expected_hashes.items():
        assert hashlib.sha256((ROOT / relative).read_bytes()).hexdigest() == expected, relative
    data = {key: load(root / "data" / f"{key}.npz") for key in log["splits"]}
    physics(data, cfg)
    training = pd.read_csv(root / "results/logs/training_runs.csv")
    histories = pd.read_csv(root / "results/logs/loss_history.csv")
    for row in training.itertuples():
        listed = histories[(histories.model == row.model) & (histories.seed == row.seed)
                           & (histories.learning_rate == row.learning_rate)]
        assert len(listed) == row.epochs_run
        assert list(listed.epoch) == list(range(1, row.epochs_run + 1))
        assert listed.loc[listed.val_mse.idxmin()].epoch == row.best_epoch
        same(listed.val_mse.min(), row.best_val_mse)
    output = root / "results/metrics"
    trajectory = table_index(output / "trajectory_scores.csv", ["model", "seed", "split", "trajectory"])
    paired = table_index(output / "paired_effects.csv", ["model", "seed", "split", "trajectory"])
    training_arrays = arrays(data["train"]), arrays(data["val"])
    metrics, effects = {}, {}
    count = 0
    for kind in MODELS:
        seeds = [-1] if kind == "analytical" else sorted(cfg["seeds"])
        for seed in seeds:
            model = network_from_checkpoint(root, kind, seed, cfg, *training_arrays, training)
            predictions = {}
            for split in (*TESTS, "anchor", "sweep_mass", "sweep_friction"):
                pred = load(root / "results/predictions" / f"{kind}_{seed}" / f"{split}.npz")
                predictions[split] = pred
                calculated = replay(data[split], model, pred, cfg["dt"])
                key = kind, seed, split
                rows = trajectory.loc[key].reindex(data[split]["trajectory"])
                same(rows.mass, data[split]["mass"])
                same(rows.friction, data[split]["friction"])
                for name, values in calculated.items():
                    same(rows[name], values)
                    metrics.setdefault((kind, split, name), []).append(values)
                count += len(rows)
            for split in PAIRS:
                pair_rows = paired.loc[(kind, seed, split)].reindex(data[split]["trajectory"])
                for state in ("velocity", "position"):
                    p = predictions[split][f"rollout_{state}"][:, -1].astype(float)
                    control_p = predictions["anchor"][f"rollout_{state}"][:, -1].astype(float)
                    y = data[split][state][:, -1] - data["anchor"][state][:, -1]
                    p -= control_p
                    sign = np.sign(np.where(np.abs(y) <= 1e-8, 0, y))
                    predicted_sign = np.sign(np.where(np.abs(p) <= 1e-8, 0, p))
                    for name, values in ((f"actual_{state}_effect", y), (f"predicted_{state}_effect", p),
                                         (f"effect_{state}_ae", abs(y - p)),
                                         (f"effect_{state}_correct", sign == predicted_sign)):
                        same(pair_rows[name], values)
                        effects.setdefault((kind, split, name), []).append(values)
    assert count == len(trajectory)
    assert len(paired) == (3 * len(cfg["seeds"]) + 1) * 3 * cfg["test_count"]
    checks_for_aggregates(output, cfg, metrics, effects)
    figure_path = root / "results/figures"
    for number in range(1, 11):
        png, = figure_path.glob(f"{number:02}_*.png")
        pdf, = figure_path.glob(f"{number:02}_*.pdf")
        assert png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
        assert pdf.read_bytes()[:4] == b"%PDF"
    if check_render:
        from src.visualize import visualize

        with TemporaryDirectory() as scratch:
            mirror = Path(scratch)
            (mirror / "data").symlink_to(root.resolve() / "data", target_is_directory=True)
            (mirror / "results").mkdir()
            for directory in ("metrics", "logs", "predictions"):
                (mirror / "results" / directory).symlink_to(
                    root.resolve() / "results" / directory, target_is_directory=True)
            visualize(mirror, cfg)
            for original in sorted(figure_path.glob("*.png"))[:10]:
                regenerated = mirror / "results/figures" / original.name
                assert original.read_bytes() == regenerated.read_bytes(), original.name
        print("Core PNG figures reproduced byte for byte from audited data.")
    print(f"Audit passed: {len(data)} data splits, {count:,} prediction trajectories, "
          f"{len(paired):,} paired predictions, all aggregates and intervals, ten PNG/PDF pairs "
          f"(PyTorch {version('torch')}).")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT)
    parser.add_argument("--check-render", action="store_true",
                        help="Require identical PNGs with the same Matplotlib and fonts.")
    args = parser.parse_args()
    audit(args.output, args.check_render)
