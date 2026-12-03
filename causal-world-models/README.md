# Causal World Models for Robotic Manipulation

A CPU-only experiment for Carnegie Mellon University 80-490, *Philosophical and Practical Aspects of AI*. It asks whether supplying plausible causal structure to a learned dynamics model improves prediction when the object or contact surface changes.

A simulated actuator pushes a sliding object along one axis. Three PyTorch models learn from the same transitions. A conventional MLP sees all raw variables, a feature MLP also receives force divided by mass, and a structured model estimates drive and contact separately. A Coulomb equation serves as an analytical reference. The test conditions cover familiar trajectories, unfamiliar mass, unfamiliar friction, a joint shift, and a withheld combination of individually familiar parameters. Matched reruns test whether the models predict intervention effects.

## Install and run

Use Python 3.11 or 3.12 in a virtual environment on macOS or Linux. Runtime uses CPU by default. No robot, GPU, account, API key, or external model is required.

```bash
cd causal-world-models
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/run_experiment.py --smoke
python -m unittest discover -s tests -v
python -m pip install pybullet==3.2.7
sh scripts/reproduce_all.sh runs/reproduction pybullet
```

The archived run used PyBullet DIRECT 3.2.7 on Linux, with CPU training. The shell command runs the core experiment, optional planning extension, and independent audits. If PyBullet cannot be installed on your Mac, skip its install and pass `numerical` as the second argument. The numerical simulator uses the same equations. The independent numerical full run reproduced every saved prediction array exactly in this environment. For the core experiment alone, run `python scripts/run_experiment.py --simulator pybullet --output runs/reproduction`. The script generates trajectories, trains and selects checkpoints using validation, evaluates held-out data, and writes plots. Omit `--output` to write the full artifacts into the project. For the archived protocol, check the simulator flag and dependency versions in [the run manifest](results/logs/run.json). The fully portable default is the NumPy numerical backend. The alternative `--simulator pybullet` requires a working optional PyBullet 3.2.7 install. PyBullet runs in DIRECT mode and integrates explicit forces from the same one-dimensional contact model. Use `--device mps` or `--device cuda` to opt into available acceleration. CPU on Linux is the verified execution path. macOS and accelerator execution have not been exercised here. The manifest records platform and dependency versions since low-order floating-point differences can occur across devices and versions.

## Models and evaluation

| Model | Inputs and mechanism | Parameters |
| --- | --- | ---: |
| MLP | v, F, m, μ → dense network → Δv | 691 |
| Feature MLP | v, F, m, μ, F/m → dense network → Δv | 714 |
| Structured | Δv = Δt × [learned gain × F/m − μg × learned contact response(v)] | 674 |
| Coulomb reference | Δv = Δt × (F/m − μg) | 0 |

Each model uses the same semi-implicit Euler position update. Learned models minimize MSE with Adam. Normalization comes from training only, and validation selects the best epoch and learning rate from identical budgets. There are 14,400 training transitions and five training seeds per architecture.

One-step velocity MAE and RMSE use true current states; rollout position RMSE starts once from the true state and runs 24 predicted updates. Intervention errors compare the predicted and actual changes in final position or velocity across a matched pair. The [methodology](docs/methodology.md) specifies equations, units, splits and uncertainty. See [results](docs/results_summary.md) for numerical findings, [causal framework](docs/causal_framework.md) for the interpretation and verified literature, and [limitations](docs/limitations.md) for the boundaries of the evidence.

## Results

Under the combined mass–friction shift, mean rollout position RMSE was **0.450 mm** for the structured model, **15.551 mm** for the MLP, **14.252 mm** for the Feature MLP, and **64.370 mm** for the Coulomb reference. The structured-minus-MLP difference was −15.10 mm with a 95% crossed bootstrap interval of [−24.98, −7.32] mm. In the optional planning task on that shift, the structured model reached the 1 cm target in all evaluated runs, compared with 26.1% for the MLP. Results for all five conditions and the failure analysis are in the [results summary](docs/results_summary.md).

## Verification

The automated suite checks physics, positive sliding, partitioning and matched interventions, train-only normalization, model shapes, checkpoint replay, metric formulas, planning, and a smoke run. The independent core audit reconstructs the simulator trajectories and checkpoint outputs, then recalculates the trajectory and paired scores, seed summaries, gaps, contrasts and bootstrap intervals. The planning audit independently reconstructs the grid, validates the selected actions and recomputes the executed scores. On the recorded environment, use `python scripts/audit_experiment.py --check-render` to re-render and compare the ten core PNG files byte for byte. See the [test log](results/logs/tests.txt) and [backend comparison](results/logs/backend_equivalence.txt).

## Repository

| Path | Contents |
| --- | --- |
| `configs/` | Full protocol and smoke overrides |
| `src/` | Simulator, dataset, models, training, evaluation and plotting |
| `scripts/` | End-to-end reproduction and independent reconstruction audit |
| `tests/` | Physics and data checks, model and metric tests, smoke pipeline |
| `data/` | Compressed trajectories and metadata by split |
| `checkpoints/` | One selected checkpoint per architecture and seed |
| `results/predictions/` | Per-model, per-seed prediction arrays matching dataset row IDs |
| `results/metrics/` | Per-trajectory and per-pair scores, summaries, contrasts OOD gaps, and planning episodes |
| `results/figures/` | Numbered 300 DPI PNGs and vector PDFs |
| `results/logs/` | Resolved configuration, code hashes, candidate runs, learning histories and verification |
| `docs/` | Research documentation and report and presentation outlines |

The experiment provides causal structure and physics through model design. The controlled evidence concerns short forward-sliding interactions under one synthetic contact law with known physical variables. The code and results can be used directly when writing the [eight-page report](docs/report_outline.md) and preparing the [15-minute presentation](docs/presentation_outline.md).
