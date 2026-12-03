"""Trajectory-level sampling with independent random streams by split."""

from pathlib import Path

import numpy as np

TESTS = ("id", "mass", "friction", "combined", "composition")
PAIRED = ("mass", "friction", "combined")


def properties(rng, count, cfg, composition=False):
    mass_cut, friction_cut = cfg["composition_cut"]
    if composition:
        return (rng.uniform(mass_cut, cfg["mass"][1], count),
                rng.uniform(friction_cut, cfg["friction"][1], count))
    # Rejection sampling preserves the uniform density on the retained region.
    mass = rng.uniform(*cfg["mass"], count)
    friction = rng.uniform(*cfg["friction"], count)
    excluded = (mass >= mass_cut) & (friction >= friction_cut)
    while excluded.any():
        mass[excluded] = rng.uniform(*cfg["mass"], excluded.sum())
        friction[excluded] = rng.uniform(*cfg["friction"], excluded.sum())
        excluded = (mass >= mass_cut) & (friction >= friction_cut)
    return mass, friction


def sampled_inputs(rng, count, cfg, prefix, composition=False):
    mass, friction = properties(rng, count, cfg, composition)
    blocks = (cfg["steps"] + cfg["force_block"] - 1) // cfg["force_block"]
    force = rng.uniform(*cfg["force"], (count, blocks))
    return {
        "trajectory": np.array([f"{prefix}-{index:04}" for index in range(count)]),
        "position0": rng.uniform(*cfg["position"], count),
        "velocity0": rng.uniform(*cfg["velocity"], count),
        "force": np.repeat(force, cfg["force_block"], axis=1)[:, :cfg["steps"]],
        "mass": mass,
        "friction": friction,
    }


def generate(cfg, engine="numerical"):
    from .simulation import simulate

    names = ("train", "val", "id", "anchor", "composition", "sweep_mass", "sweep_friction")
    streams = dict(zip(names, map(np.random.default_rng,
                       np.random.SeedSequence(cfg["dataset_seed"]).spawn(len(names)))))
    inputs = {}
    for name in names[:5]:
        count = cfg.get(f"{name}_count", cfg["test_count"])
        inputs[name] = sampled_inputs(streams[name], count, cfg, name, name == "composition")
    anchor = inputs["anchor"]
    mass_ood = streams["anchor"].uniform(*cfg["mass_ood"], len(anchor["mass"]))
    friction_ood = streams["anchor"].uniform(*cfg["friction_ood"], len(anchor["mass"]))
    for name in PAIRED:
        inputs[name] = {
            **anchor,
            "trajectory": np.char.replace(anchor["trajectory"], "anchor", name),
            "mass": mass_ood if name in ("mass", "combined") else anchor["mass"],
            "friction": friction_ood if name in ("friction", "combined") else anchor["friction"],
        }
    for name, variable in (("sweep_mass", "mass"), ("sweep_friction", "friction")):
        base = sampled_inputs(streams[name], cfg["sweep_count"], cfg, name)
        grid = np.unique(np.r_[np.linspace(*cfg[variable], 9),
                               np.linspace(*cfg[f"{variable}_ood"], 6)])
        sweep = {key: np.concatenate([values] * len(grid)) for key, values in base.items()}
        sweep[variable] = np.repeat(grid, cfg["sweep_count"])
        other = "friction" if variable == "mass" else "mass"
        # Fix the other property below the compositional cutoff.
        sweep[other] = np.full(len(sweep[variable]), np.mean(cfg[other]) -
                               np.ptp(cfg[other]) / 4)
        sweep["trajectory"] = np.array([f"{name}-{i:05}" for i in range(len(sweep[variable]))])
        inputs[name] = sweep
    result = {}
    for name, values in inputs.items():
        position, velocity = simulate(values["position0"], values["velocity0"], values["force"],
                                      values["mass"], values["friction"], cfg, engine)
        result[name] = {**values, "position": position, "velocity": velocity}
    return result


def transitions(data):
    force = data["force"]
    inputs = np.stack([data["velocity"][:, :-1], force,
                       np.broadcast_to(data["mass"][:, None], force.shape),
                       np.broadcast_to(data["friction"][:, None], force.shape)], axis=-1)
    return inputs.reshape(-1, 4), np.diff(data["velocity"], axis=1).reshape(-1)


def write_data(data, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    for name, values in data.items():
        np.savez_compressed(output / f"{name}.npz", **values)


def read_split(output, name):
    with np.load(Path(output) / f"{name}.npz") as split:
        return dict(split)
