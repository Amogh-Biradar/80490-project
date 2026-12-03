# Fifteen-minute presentation

| Time | Slide and visual | Talking point |
| --- | --- | --- |
| 0:00–1:15 | Question and environment diagram | Ask what happens when a familiar push meets an unfamiliar mass or surface. |
| 1:15–3:00 | Causal graph | Walk through drive, contact and integration. Contrast conditioning on heavy objects with setting mass while preserving the other conditions. |
| 3:00–5:10 | Model architecture diagram | Identify supplied equations and learned terms. State what the feature MLP controls for and why the Coulomb reference has limited scope. |
| 5:10–6:50 | Split diagram or a two-row table | Explain trajectory-level splits, the withheld quadrant, and one-factor paired interventions. Mention five training seeds and untouched test sets. |
| 6:50–9:30 | Prediction error figure | Interpret one-step versus rollout error and the crossed bootstrap. Cover composition and any exception or weak comparison. |
| 9:30–11:30 | Intervention scatter | Track an anchor and shifted trajectory. Describe sign and effect magnitude and why sign alone is easy here. |
| 11:30–13:30 | Failure-case figure | Explain the shared worst case at low speed. If time permits, show the right panel of the planning figure for the combined shift and note that all learned models reached the target in ID. |
| 13:30–15:00 | Conclusion and discussion | Give the result in one sentence, state what the project establishes, and propose one design that might overturn it. |

Be ready to derive why mass cancels from contact acceleration, explain how the chosen position update differs from explicit Euler, and identify which quantity changes in each paired experiment. Be able to explain why counterfactual interpretation requires an individual and a shared factual setup, and why a learned model can fit an effect without identifying the causal graph.
