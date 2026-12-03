# Eight-page report outline

Budget assumes figures and references count toward the limit. Use the exact results and uncertainty from the archived CSV files.

| Section | Approx. pages | Content |
| --- | ---: | --- |
| Introduction | 0.55 | Motivate predicting outcomes of pushes when objects and surfaces change. Define what a world model predicts. |
| Background and related work | 0.75 | Define conditioning, intervention, mechanisms and model-based planning. Cite Pearl, Schölkopf et al., and one learned-dynamics paper from the verified references. |
| Research question and hypothesis | 0.35 | State the expected shift advantage, the two primary metrics, and what would count against the hypothesis. |
| Experimental methodology | 1.70 | Include the compact causal graph. Give the simulator and structured model equations, priors, composition region, matched controls, validation policy and five seeds. |
| Results | 2.05 | Include prediction-error figure and one compact table. Report all conditions, intervention-effect MAE and descriptive uncertainty. Include one diagnostic failure or paired-effect panel. |
| Discussion | 0.90 | Explain what the feature MLP and Coulomb reference reveal. Distinguish speed prediction from effect prediction and discuss the planning extension if included. |
| Limitations | 0.65 | Discuss aligned priors, one deterministic simulator, shift direction, and scope of inference and uncertainty. |
| Conclusion and references | 1.05 | State the empirical conclusion in this setting and a falsifying next experiment. Bibliography takes the remaining space. |
| **Total** | **8.00** | |

Use the [methodology](methodology.md), [causal framework and references](causal_framework.md), and [results summary](results_summary.md) to verify claims while writing.
