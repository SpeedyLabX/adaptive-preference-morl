# Figures

Figures shown in the repository README. The paper is the authority for every number.

| File | What it shows | Source |
|---|---|---|
| `fig_sampling_laws.png` | The three sampling laws on the three-objective simplex, and the share of training episodes in each evaluation region as the number of objectives grows | Figure 1 of the paper |
| `fig_evidence_map.png` | Every sampling-law contrast in the paper as a paired standardized effect $d_z$ on boundary regret, with approximate 95% intervals $d \pm 1.96\sqrt{1/n + d^2/(2n)}$ | Effect sizes from the paper's generated numbers; the exploratory Stage 1A Dirichlet-minus-Uniform rows from the development evidence in `research/evidence/` |
| `fig_minecart_map.png` | Mean greedy gap of each law's policy to the approximate Minecart reference, across the preference triangle | Illustration (below) |
| `fig_lunar_paths.png` | One MO-Lunar-Lander flight per training seed at the four vertex preferences and at equal weights | Illustration (below) |

**Illustrations are not evidence.** They are new evaluations of the Stage 1A development
checkpoints (10 seeds per law and benchmark), made for exposition after all analyses were
frozen, with episode seeds (from 20279001 and 20279501) that no registered evaluation uses.
They use no final-test preference and feed no claim or test. The Minecart map evaluates a
120-point grid of preferences (step 1/14) with three episodes each and shows the signed gap
used by the frozen Minecart metric, against the same approximate reference as the frozen
evaluation (the frozen vertex anchors and
`research/calibration/minecart_v0_gamma099_reference_front.json`); because that reference is
approximate, the gap is negative where a policy beats it; the Lunar
panel counts a flight as a landing when its discounted landing objective is positive. The
scripts are in `source/`, with their outputs, so the plots can be redrawn without the
checkpoints, which are not published because of their size. `fig_evidence_map.py` redraws from
`evidence_map_rows.json` when the paper's sources are absent.
