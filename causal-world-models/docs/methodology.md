# Experimental methodology

## Design fixed before the full evaluation

The directional hypothesis is that the structured model will have lower one-step velocity RMSE and 0.48 s rollout position RMSE than the conventional MLP in the mass, friction and joint shifts. Report composition separately because it holds out joint support while preserving both marginal ranges. Report the feature MLP to assess how much of the gain can be obtained by exposing the acceleration feature. Each model sees the same ground-truth training transitions and is evaluated on the same realizations. Report every condition and seed. All comparisons use absolute errors and gaps in physical units. No formal multiplicity-adjusted hypothesis test is planned.

## Data and simulator

A commanded horizontal force accelerates an object already sliding forward on a rigid level surface. Its state is position x in metres and velocity v in m/s. Each trajectory draws mass m (kg), friction coefficient μ (dimensionless), and the initial state. The force F (N) is independently sampled four times and held for six steps (0.12 s) each. A numerical implementation and a PyBullet DIRECT implementation share this physical law:

```text
a_drive = F / m
a_contact = μ g [1 + 0.35 v / (0.60 m/s + v)]
a_net = a_drive − a_contact
v_next = v + Δt a_net
x_next = x + Δt v_next
```

Normal load mg cancels the inverse-mass term in contact acceleration. The speed-strengthening term is a synthetic constitutive law chosen to give the surface mechanism something to learn beyond textbook Coulomb friction. The values 0.35 and 0.60 m/s are simulator settings. Semi-implicit Euler uses g = 9.81 m/s² and Δt = 0.02 s for 24 steps. Ground truth rejects any trajectory that reaches v ≤ 0, including at the final step. Even the conservative lower bound 1.8 + 0.48 × [6.2/2.15 − 0.48 × 9.81 × 1.35] is positive. Predicted velocities are left unclipped and invalid predicted trajectories are counted separately.

| Quantity | Sampling interval |
| --- | --- |
| Initial position | Uniform, −0.15 to 0.15 m |
| Initial velocity | Uniform, 1.8 to 2.4 m/s |
| Commanded force | Uniform, 6.2 to 8.2 N per block |
| Familiar mass | 0.75 to 1.50 kg |
| Familiar friction | 0.15 to 0.35 |
| High-mass intervention | Uniform, 1.70 to 2.15 kg |
| High-friction intervention | Uniform, 0.39 to 0.48 |

Train, validation and ID sample uniformly on the familiar rectangle with its upper-right quadrant excluded (m ≥ 1.125 kg and μ ≥ 0.25). Composition samples uniformly inside that quadrant. Intervention anchors sample the familiar retained region. In each anchor, mass and friction are replaced individually and jointly using matching high values. The initial position, initial velocity, complete force schedule, simulator, and fixed constants are identical across the anchor and its variants. Dataset seed 80490 spawns separate streams. Train has 600 trajectories (14,400 transitions), validation 150 (3,600), and each of the five test conditions 180 (4,320). There are 180 additional anchors and 600 trajectories per sweep (40 matched starts per 15 settings). Sweeps fix the other property at 0.20 or 0.9375 kg.

## Models and training

- **MLP** predicts Δv directly from standardized [v, F, m, μ]. There are two 23-unit SiLU layers and a linear output rescaled by training-target mean and SD.
- **Feature MLP** adds standardized F/m to the same inputs and uses the same architecture.
- **Structured** uses Δv = Δt [exp(θ) F/m − μg softplus(h(v))]. The trainable drive module is one positive scalar gain, and the contact module h is a two-layer, 24-unit SiLU MLP operating on standardized velocity. Given priors include F/m scaling, linear μ scaling, nonnegative contact magnitude, separability, contact-mass cancellation, and subtraction. The gain and entire velocity response are learned solely from net Δv targets using no component labels. The velocity-strengthening equation and constants are withheld.
- **Coulomb reference** uses Δv = Δt(F/m − μg), omitting the synthetic velocity dependence. This is an untuned reference. The full simulator equation would provide exact ground truth up to numerical precision and is used for audit only.

Every model updates position and velocity using the same integrator. All learned models minimize Δv MSE divided by the fixed training target variance, which rescales the objective without changing its optimum. Fit normalization on training transitions only. Use Adam, batch size 256, two learning rates (0.001, 0.003) for every seed/model, and a maximum of 160 epochs. Early stop after 24 epochs without a validation improvement of 10⁻⁷ in scaled MSE. Retain the absolute minimum validation checkpoint per candidate and choose the candidate with the lower validation MSE. Seeds 11, 29, 47, 71, and 101 independently determine initialization and shuffle. All seeds share a dataset; the runs capture training variability conditional on that training set.

## Evaluation

- One-step velocity MAE and RMSE use the true state at every step. Rollout position RMSE uses steps 1–24 after a single true initialization, and terminal position RMSE uses step 24 only.
- For interventions subtract anchor from changed outcomes at step 24. Report actual and predicted mean effects, mean absolute effect error, and fraction with matching sign for position and velocity. Treat magnitudes ≤ 10⁻⁸ as zero. Average effects describe the experiment's specified distribution of paired replacements, not a common fixed dose.
- Compute each seed's metric on the same trajectories, then report the seed mean and sample SD. Form pointwise 95% percentile intervals from 1,500 crossed resamples of seeds and whole trajectories. Model contrasts share seed-index and trajectory draws, and intervention variants share anchor indices. ID and shifted trajectories are resampled independently for gaps (shifted minus ID). The deterministic reference resamples only trajectories. Bootstrap intervals are descriptive, use one training dataset, and should be read with caution given five seeds and multiple comparisons.
- Plot the first ID and combined cases for the middle sorted seed. Diagnostic extremes are the largest mean-squared terminal position errors across seeds over all five test conditions, selected separately for the conventional and structured models. Curves for the middle seed visualize those cases. The archived evaluation gave both models the same worst trajectory. After evaluation, the plot was revised to show that shared worst case once and the structured model's next-worst trajectory in the second column. The visual revision also labels the timestep multiplier in the architecture diagram and shows the observed seed range on the property sweeps instead of clipping a mean-plus-or-minus-SD band to fit a log scale. Neither change affected any design, model, prediction, ranking or metric. The figure revision record preserves both plot-source hashes.

## Model-based planning extension

Freeze the core checkpoints. For every test environment, draw a continuous target-generating constant force from [6.2, 8.2] N and obtain its terminal position from the same simulator. The planner sees only that position as the target, the initial state, mass and friction. It predicts terminal position under 31 equally spaced constant forces and executes the force with the smallest predicted absolute distance. Ties choose the first, lowest force in the grid. Measure executed absolute position error and success within 1 cm. All models face the same targets, grid and simulator. Matched mass, friction and combined environments also share target-generating force values. The procedure uses an open-loop 0.48 s command with the given physical parameters, so it evaluates a simple decision problem without state feedback or online system identification. Planning outputs include per-episode target, selected force, prediction, execution and score. Use the same bootstrap approach with an independent random stream.
