"""Rebuild scientific figures from saved trajectory predictions and summaries."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
import numpy as np
import pandas as pd

from .dataset import PAIRED, TESTS, read_split
from .models import LEARNED, MODELS

LABEL = {"mlp": "MLP", "feature": "Feature MLP", "structured": "Structured",
         "analytical": "Coulomb reference"}
SPLIT = {"id": "In-distribution", "mass": "Mass", "friction": "Friction",
         "combined": "Combined", "composition": "Composition"}
COLOR = dict(zip(MODELS, ("#ad491b", "#3665a8", "#087a65", "#62616c")))
STYLE = dict(zip(MODELS, ("--", "-.", "-", ":")))
MARKER = dict(zip(MODELS, ("o", "^", "s", "x")))


def save(fig, path, name):
    for extension in ("png", "pdf"):
        fig.savefig(path / f"{name}.{extension}", dpi=300, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


def model_legend(fig, truth=False, points=False):
    handles = [Line2D([], [], color=COLOR[name], ls="none" if points else STYLE[name],
                      marker=MARKER[name] if points else None, label=LABEL[name])
               for name in MODELS]
    if truth:
        handles.insert(0, Line2D([], [], color="#171717", lw=2, label="Simulator"))
    fig.legend(handles=handles, loc="outside lower center", ncol=len(handles), frameon=False)


def arrow(ax, start, end, color="#3a4650", shrink=0):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", color=color,
                                 lw=1.2, mutation_scale=12, shrinkA=shrink, shrinkB=shrink))


def environment(path):
    fig, ax = plt.subplots(figsize=(7, 2.8), layout="constrained")
    ax.set(xlim=(0, 10), ylim=(-0.35, 3.35))
    ax.axis("off")
    ax.add_patch(Rectangle((0.55, 0.20), 8.9, 0.37, facecolor="#e3e8ec", edgecolor="#657079"))
    ax.add_patch(Rectangle((0.95, 1.0), 2.2, 0.6, facecolor="#e2ebf8", edgecolor=COLOR["feature"]))
    ax.add_patch(Rectangle((4.7, 0.57), 1.65, 1.1, facecolor="#ddf1e8", edgecolor=COLOR["structured"]))
    ax.text(2.05, 1.3, "Ideal actuator", ha="center", va="center")
    ax.text(5.52, 1.12, "Object\n$m$ (kg)", ha="center", va="center")
    ax.text(6.7, 0.38, r"Surface, coefficient $\mu$", ha="center", va="center")
    arrow(ax, (3.15, 1.3), (4.65, 1.3), COLOR["feature"])
    ax.text(3.9, 1.45, "$F_t$ (N)", ha="center", color=COLOR["feature"])
    arrow(ax, (5.5, 0.75), (3.7, 0.75), COLOR["mlp"])
    ax.text(3.6, 0.75, "Friction", ha="right", va="center", color=COLOR["mlp"])
    arrow(ax, (5.5, 2.02), (7, 2.02), COLOR["structured"])
    ax.text(6.25, 2.17, "$v_t>0$ (m/s)", ha="center", color=COLOR["structured"])
    arrow(ax, (7.5, 1.05), (9.35, 1.05))
    ax.text(8.42, 1.18, "$+x$ (m)", ha="center")
    ax.set_title("Horizontal pushing during forward sliding", loc="left", fontweight="bold")
    save(fig, path, "01_environment")


def graph(path):
    fig, ax = plt.subplots(figsize=(9, 3.3), layout="constrained")
    ax.axis("off")
    ax.set(xlim=(-0.6, 9.5), ylim=(-0.5, 3.35))
    nodes = {
        "$F_t$": (0, 2.9), "$m$": (0, 2.25), r"$\mu$": (0, 1.1),
        "$v_t$": (0, 0.1), "$x_t$": (7.1, 2.6),
        "Drive\n$a_d$": (2.3, 2.55), "Opposition\n$a_f$": (2.3, 0.95),
        "Net\n$a_d-a_f$": (4.6, 1.75),
        "$v_{t+1}$": (7.1, 1.1), "$x_{t+1}$": (9, 1.7),
    }
    edges = [("$F_t$", "Drive\n$a_d$"), ("$m$", "Drive\n$a_d$"),
             (r"$\mu$", "Opposition\n$a_f$"), ("$v_t$", "Opposition\n$a_f$"),
             ("Drive\n$a_d$", "Net\n$a_d-a_f$"), ("Opposition\n$a_f$", "Net\n$a_d-a_f$"),
             ("Net\n$a_d-a_f$", "$v_{t+1}$"), ("$v_t$", "$v_{t+1}$"),
             ("$v_{t+1}$", "$x_{t+1}$"), ("$x_t$", "$x_{t+1}$")]
    widths = (0.34, 0.34, 0.34, 0.34, 0.34, 0.78, 1.18, 0.93, 0.58, 0.58)
    boxes = dict(zip(nodes, widths))
    for label, (x, y) in nodes.items():
        width = boxes[label]
        height = 0.48 if "\n" in label else 0.31
        ax.add_patch(FancyBboxPatch((x - width / 2, y - height / 2), width, height,
                                   boxstyle="round,pad=0.01,rounding_size=0.05",
                                   facecolor="#eff5f7", edgecolor="#627581"))
        ax.text(x, y, label, ha="center", va="center")
    for source, target in edges:
        x, y = nodes[source]
        next_x, next_y = nodes[target]
        landing_y = next_y + (0.09 if y > next_y else -0.09)
        arrow(ax, (x + boxes[source] / 2 + 0.03, y),
              (next_x - boxes[target] / 2 - 0.04, landing_y))
    ax.set_title("Causal graph for one simulation step", loc="left", fontweight="bold")
    save(fig, path, "02_causal_graph")


def architectures(path):
    fig, ax = plt.subplots(figsize=(9.5, 3.4), layout="constrained")
    ax.axis("off")
    ax.set(xlim=(-0.55, 10.0), ylim=(-0.48, 3.25))
    rows = [("mlp", 2.6, r"$v_t, F_t, m, \mu$", "Dense network", "691 parameters"),
            ("feature", 1.5, r"$v_t, F_t, m, \mu, F_t/m$", "Dense network", "714 parameters"),
            ("structured", 0.4, r"$v_t, F_t, m, \mu$", "Learned drive gain × F/m\n− μg × learned contact(v)", "674 parameters")]
    for key, y, inputs, network, parameters in rows:
        ax.text(-0.5, y, f"{LABEL[key]}\n{parameters}", ha="left", va="center",
                color=COLOR[key], fontweight="bold")
        for x, label in ((2.8, inputs), (5.25, network), (7.2, r"$\Delta v_t$")):
            ax.text(x, y, label, ha="center", va="center",
                    bbox={"boxstyle": "round,pad=0.35", "facecolor": "#f3f7fa", "edgecolor": COLOR[key]})
        arrow(ax, (3.63, y), (4.1, y), COLOR[key])
        arrow(ax, (6.25, y), (6.8, y), COLOR[key])
        if key == "structured":
            ax.text(6.51, y + 0.16, r"$\times \Delta t$", ha="center", color=COLOR[key])
        arrow(ax, (7.55, y), (8.38, 1.5), COLOR[key])
    ax.text(9.05, 1.5, "Shared Euler\nupdate", ha="center", va="center",
            bbox={"boxstyle": "round,pad=0.35", "facecolor": "#f3f7fa", "edgecolor": "#627581"})
    ax.set_title("World-model architectures", loc="left", fontweight="bold")
    save(fig, path, "03_model_architectures")


def losses(root, path):
    history = pd.read_csv(root / "results/logs/loss_history.csv")
    selected = pd.read_csv(root / "results/logs/training_runs.csv").query("selected")
    history = history.merge(selected[["model", "seed", "learning_rate", "best_epoch"]],
                            on=["model", "seed", "learning_rate"])
    fig, axes = plt.subplots(1, 3, figsize=(9, 3.5), sharey=True, layout="constrained")
    for ax, model in zip(axes, LEARNED):
        for _, rows in history[history.model == model].groupby("seed"):
            ax.plot(rows.epoch, rows.train_mse, ls="--", color="#62616c", alpha=0.58)
            ax.plot(rows.epoch, rows.val_mse, color=COLOR[model], alpha=0.75)
            best = rows[rows.epoch == rows.best_epoch]
            ax.scatter(best.epoch, best.val_mse, s=12, color=COLOR[model])
        ax.set(title=LABEL[model], xlabel="Epoch", yscale="log")
    axes[0].set_ylabel("Velocity-change MSE [(m/s)²]")
    fig.legend(handles=[Line2D([], [], ls="--", color="#62616c", label="Train"),
                        Line2D([], [], color=COLOR["structured"], label="Validation"),
                        Line2D([], [], ls="none", marker="o", color=COLOR["structured"],
                               label="Selected epoch")], loc="outside lower center", ncol=3, frameon=False)
    save(fig, path, "04_learning_curves")


def errors(root, path):
    results = pd.read_csv(root / "results/metrics/summary.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.9), layout="constrained")
    for ax, (metric, unit) in zip(axes, (("velocity_rmse", "One-step velocity RMSE (m/s)"),
                                    ("rollout_position_rmse", "Rollout position RMSE (m)"))):
        for number, model in enumerate(MODELS):
            rows = results[(results.model == model) & (results.metric == metric)].set_index("split").loc[list(TESTS)]
            x = np.arange(len(TESTS)) + (number - 1.5) * 0.17
            ax.vlines(x, rows.ci_low, rows.ci_high, color=COLOR[model], linewidth=1.5)
            ax.scatter(x, rows["mean"], color=COLOR[model], marker=MARKER[model], s=23)
        ax.set(yscale="log", ylabel=unit, xticks=np.arange(len(TESTS)),
               xticklabels=[SPLIT[test] for test in TESTS])
        ax.tick_params(axis="x", labelrotation=24)
    model_legend(fig, points=True)
    save(fig, path, "05_prediction_error")


def sweeps(root, path, cfg):
    scores = pd.read_csv(root / "results/metrics/trajectory_scores.csv")
    for index, property_name, label in ((6, "mass", "Mass (kg)"),
                                         (7, "friction", "Friction coefficient (dimensionless)")):
        rows = scores[scores.split == f"sweep_{property_name}"]
        curves = (rows.groupby(["model", "seed", property_name]).rollout_position_se
                  .mean().pow(0.5).rename("rmse").reset_index())
        fig, ax = plt.subplots(figsize=(6.8, 3.55), layout="constrained")
        ax.axvspan(*cfg[property_name], color="#dfe7eb", alpha=0.6, label="Training range")
        for model in MODELS:
            values = curves[curves.model == model].groupby(property_name).rmse.agg(["mean", "min", "max"])
            ax.plot(values.index, values["mean"], marker="o", ms=3, ls=STYLE[model],
                    color=COLOR[model])
            ax.fill_between(values.index.to_numpy(), values["min"], values["max"],
                            color=COLOR[model], alpha=0.17)
        ax.set(xlabel=label, ylabel="Rollout position RMSE (m)", yscale="log")
        ax.set_title("Bands show the full range across training seeds", loc="left", fontsize=9)
        ax.legend(frameon=False, loc="upper left")
        model_legend(fig)
        save(fig, path, f"{index:02}_{property_name}_sweep")


def state_curves(root, path, cfg, failure=False):
    scores = pd.read_csv(root / "results/metrics/trajectory_scores.csv")
    seed = sorted(cfg["seeds"])[len(cfg["seeds"]) // 2]
    times = np.arange(cfg["steps"] + 1) * cfg["dt"]
    cases = [("id", 0, "First ID trajectory"), ("combined", 0, "First combined trajectory")]
    if failure:
        cases, shown = [], set()
        for model in ("mlp", "structured"):
            rows = scores[(scores.model == model) & scores.split.isin(TESTS)]
            ranked = (rows.groupby(["split", "trajectory"]).terminal_position_se.mean()
                      .sort_values(ascending=False, kind="stable"))
            rank, (split, trajectory) = next((rank, key) for rank, key in enumerate(ranked.index, 1)
                                             if key not in shown)
            shown.add((split, trajectory))
            ids = read_split(root / "data", split)["trajectory"]
            label = ("Largest" if rank == 1 else f"Rank {rank} by")
            cases.append((split, int(np.flatnonzero(ids == trajectory)[0]),
                          f"{label} {LABEL[model]} terminal squared error"))
    fig, axes = plt.subplots(2, 2, figsize=(9.1, 5.8), sharex=True, layout="constrained")
    for column, (split, index, title) in enumerate(cases):
        data = read_split(root / "data", split)
        suffix = f'{data["trajectory"][index]}, {data["mass"][index]:.2f} kg, μ={data["friction"][index]:.2f}'
        axes[0, column].set_title(f"{title}\n{suffix}")
        for row, (state, unit) in enumerate((("position", "Position (m)"), ("velocity", "Velocity (m/s)"))):
            ax = axes[row, column]
            truth = data[state][index]
            ax.plot(times, np.zeros_like(truth) if failure else truth, color="#171717", lw=2, zorder=2)
            for model in MODELS:
                run_seed = -1 if model == "analytical" else seed
                with np.load(root / "results/predictions" / f"{model}_{run_seed}/{split}.npz") as archive:
                    values = archive[f"rollout_{state}"][index].copy()
                ax.plot(times, values - truth if failure else values, color=COLOR[model], ls=STYLE[model])
            if column == 0:
                ax.set_ylabel(unit if not failure else unit.replace(" (", " error ("))
        axes[1, column].set_xlabel("Time (s)")
    model_legend(fig, truth=True)
    save(fig, path, "10_failure_cases" if failure else "08_rollout_trajectories")


def interventions(root, path, cfg):
    pairs = pd.read_csv(root / "results/metrics/paired_effects.csv")
    seed = sorted(cfg["seeds"])[len(cfg["seeds"]) // 2]
    fig, axes = plt.subplots(1, 3, figsize=(9.2, 3.9), layout="constrained")
    for ax, split in zip(axes, PAIRED):
        finite = pairs[pairs.split == split]
        values = finite[["actual_velocity_effect", "predicted_velocity_effect"]].to_numpy()
        bounds = [values.min(), values.max()]
        ax.plot(bounds, bounds, color="#171717", alpha=0.65, linewidth=1)
        for model in MODELS:
            rows = finite[(finite.model == model) & (finite.seed == (-1 if model == "analytical" else seed))]
            ax.scatter(rows.actual_velocity_effect, rows.predicted_velocity_effect, s=12,
                       color=COLOR[model], marker=MARKER[model], alpha=0.52)
        ax.set(title=SPLIT[split], xlabel="Actual effect (m/s)", aspect="equal")
    axes[0].set_ylabel("Predicted effect (m/s)")
    fig.suptitle("Paired effects on final velocity")
    model_legend(fig, points=True)
    save(fig, path, "09_intervention_effects")


def visualize(root, cfg):
    root = Path(root)
    path = root / "results/figures"
    path.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.grid": True,
                         "axes.axisbelow": True, "grid.alpha": 0.24, "axes.spines.top": False,
                         "axes.spines.right": False, "pdf.fonttype": 42})
    environment(path)
    graph(path)
    architectures(path)
    losses(root, path)
    errors(root, path)
    sweeps(root, path, cfg)
    state_curves(root, path, cfg)
    interventions(root, path, cfg)
    state_curves(root, path, cfg, failure=True)
