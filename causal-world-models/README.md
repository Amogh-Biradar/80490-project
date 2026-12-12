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

The smoke run checks the pipeline with a small dataset and three training epochs. For a full run, the shell script trains the models, evaluates them, runs the planning extension, and audits the results. The command above uses PyBullet 3.2.7 in DIRECT mode, matching the archived Linux run.

For the NumPy simulator, skip the PyBullet install and run:

```bash
sh scripts/reproduce_all.sh runs/reproduction numerical
```

Both simulators implement the same one-dimensional equations. To run only training, evaluation, and plotting, use `python scripts/run_experiment.py --output runs/reproduction`. Keep `--output` to save new results separately; without it, a full run overwrites the archived artifacts in the project directory.

The archived results come from CPU training on Linux. A later full numerical run also completed on macOS and passed the core audit, with slightly different learned-model scores. The archived Linux backend comparison is in [the comparison log](results/logs/independent_backend_run.txt). Check each run's manifest for its platform and dependency versions. The runner accepts `--device mps` and `--device cuda`, but those execution paths have not been validated here.

## Watch a run

To watch a fresh run locally, save its artifacts separately and open the viewer in a second terminal:

```bash
mkdir -p runs/live
python -u scripts/run_experiment.py --output runs/live 2>&1 | tee runs/live/console.log
# In a second terminal with the same virtual environment activated:
python scripts/view_experiment.py --output runs/live
```

Open http://127.0.0.1:8049. The viewer animates the run's saved simulator trajectories while training progresses, then adds model rollout predictions and aggregate evaluation results. Playback is a replay of the generated states; the progress and log refresh during the actual run. Choose the condition, trajectory, playback speed, or timeline position. The animated model predictions use seed 11; the error table includes all five seeds. The viewer binds only to localhost.

## Models and training

| Model | Inputs and mechanism | Parameters |
| --- | --- | ---: |
| MLP | v, F, m, μ → dense network → Δv | 691 |
| Feature MLP | v, F, m, μ, F/m → dense network → Δv | 714 |
| Structured | Δv = Δt × [learned gain × F/m − μg × learned contact response(v)] | 674 |
| Coulomb reference | Δv = Δt × (F/m − μg) | 0 |

All three networks are trained from scratch in PyTorch. The MLP and Feature MLP have two hidden layers of 23 units; the structured model has two hidden layers of 24 units. All use SiLU activations. Each training example pairs [velocity, force, mass, friction] with the observed change in velocity over 0.02 seconds. The 600 training trajectories provide 14,400 such examples.

The structured network receives only velocity. Its output is transformed with softplus to give a positive contact multiplier. The rest of the calculation is fixed: multiply that factor by μg, subtract it from a learned positive gain times F/m, and multiply by Δt. Training adjusts the network weights and drive gain together using the final Δv error; it gets no separate friction labels. The model is supplied with a causal structure rather than discovering one.

Training uses Adam with batches of 256 and up to 160 epochs. Each architecture is trained with five random seeds and two learning rates (0.001 and 0.003). Validation error selects the epoch and learning rate for each seed, leaving 15 saved checkpoints from 30 candidates. Input and target normalization use only the training data. All models use the same velocity and position update equations during rollouts.

The Coulomb reference needs no training. It assumes opposing acceleration is μg, while the simulator adds a synthetic speed-dependent multiplier. This deliberately leaves an effect for the learned models to estimate. The structured model's assumptions match the simulator's design, so its advantage does not establish that the same structure would work on a real surface. Using the full simulator equation as a predictor would reproduce the simulated motion up to numerical precision.

One-step velocity MAE and RMSE use true current states; rollout position RMSE starts once from the true state and runs 24 predicted updates. Intervention errors compare the predicted and actual changes in final position or velocity across a matched pair. The [methodology](docs/methodology.md) specifies equations, units, splits and uncertainty. See [results](docs/results_summary.md) for numerical findings, [causal framework](docs/causal_framework.md) for the interpretation and verified literature, and [limitations](docs/limitations.md) for the boundaries of the evidence.

## Results

In the archived Linux run, under the combined mass–friction shift, mean rollout position RMSE was **0.450 mm** for the structured model, **15.551 mm** for the MLP, **14.252 mm** for the Feature MLP, and **64.370 mm** for the Coulomb reference. The structured-minus-MLP difference was −15.10 mm with a 95% crossed bootstrap interval of [−24.98, −7.32] mm. In the optional planning task on that shift, the structured model reached the 1 cm target in all evaluated runs, compared with 26.1% for the MLP. Results for all five conditions and the failure analysis are in the [results summary](docs/results_summary.md).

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
