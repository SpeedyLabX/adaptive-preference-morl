# Adaptive Preference MORL

**When Does Boundary Preference Sampling Help On-Policy Multi-Objective Reinforcement Learning? Controlled Comparisons with Frozen Analysis Plans**

SpeedyLabX · Controlled reinforcement-learning comparison · Manuscript in preparation

Does showing a preference-conditioned policy more corner and edge trade-offs during training lower its regret there, and does that need an elaborate sampling rule?

**It depends on the benchmark.** On Fruit Tree with six objectives, a boundary mixture roughly halved boundary regret; on Minecart and MO-Lunar-Lander the comparisons were inconclusive. Across the paper the mixture was never shown to beat a simpler sparse Dirichlet prior.

<p align="center">
  <img src="docs/figures/fig_sampling_laws.png" width="92%" alt="Top: the three preference sampling laws drawn on the three-objective simplex. Bottom: the share of training episodes that land at exact vertices, in vertex caps and in edge caps as the number of objectives grows.">
</p>

[Key findings](#key-findings) · [Replay the frozen analysis](#quick-start) · [Inspect the development evidence](research/evidence/stage1a_blind_analysis_v1.json) · [Reproduction scope](docs/REPRODUCIBILITY.md)

## Research and publication status

| Field | Status |
| --- | --- |
| Research stage | Stage 1A and the follow-up studies are complete; the manuscript is being finished |
| Publication status | In preparation; not submitted, last verified 2026-12-29 |
| Artifact scope | Code, frozen protocol and development evidence for Stage 1A. The final-test record and the follow-up studies are not in this repository. |

## Research question and scope

A preference-conditioned policy learns one behaviour for every trade-off
`w` between objectives, but it only practises the trade-offs it is shown during training.
Uniform sampling almost never shows it the edges and corners of the preference simplex, and
the gap widens with the number of objectives (bottom row of the figure above). Several methods therefore add
explicit boundary mass. Inside one on-policy PPO learner, at matched budgets and paired seeds,
the paper asks whether that helps, and whether an elaborate construction is needed. It compares
three static sampling laws:

- **Uniform**: Dirichlet(1);
- **Dirichlet(0.25)**: a sparse prior that puts most draws near the boundary;
- **Face-Balanced**: a mixture with 50% uniform, 25% exact-vertex and 25% sparse-face episodes.

The primary endpoint is greedy-action regret in vertex and edge caps (excluding the exact
vertices), with a margin of 1.5% on lost average utility. Every analysis plan was frozen
before the outcomes it governs, and each freeze records what had already been seen.

### What this repository covers

This repository holds the first comparison, which the paper calls **Stage 1A** (the name
used in file names throughout): Fruit Tree (`fruit-tree-v0`, d = 6, primary, with an exact
oracle), Minecart (d = 3) and MO-Lunar-Lander (d = 4), with Fruit Tree at d = 3 to 6 for the
dimension analysis. The executable protocol (v1.4) was fixed before the GPU arms were
trained, and the reporting rules were frozen after the two GPU pilots and before scaling up.
The follow-up studies and the final-test record accompany the paper as supplementary
material (see below).

## Key findings

<p align="center">
  <img src="docs/figures/fig_evidence_map.png" width="92%" alt="Forest plot of standardized paired effects on boundary regret for each sampling-law contrast in every study.">
</p>

Every comparison in the paper on one standardized scale (paired effect size over seeds or
tasks; below zero means less boundary regret than the second law; filled markers are
registered contrasts whose frozen benefit criteria were met).

- **Fruit Tree (six objectives).** The mixture roughly halved boundary regret, on development
  preferences, on locked final-test preferences evaluated once, and in two fresh-seed
  follow-ups (Studies 2 and 3).
- **Minecart and MO-Lunar-Lander.** Inconclusive, in the first comparison (10 seeds per
  benchmark) and again in a replication with 36 fresh seeds per benchmark (Study 5), where
  neither law was shown to lower boundary regret. On MO-Lunar-Lander both boundary laws
  lowered average utility by about 1%, within the margin.
- **60 random stochastic MDPs with exact optima** (three to eight objectives, sparse and
  dense rewards; Study 4). Both boundary laws lowered boundary regret and kept average
  utility: by 44% (mixture) and 49% (Dirichlet) with sparse rewards, and by 23% and 29% with
  dense, overlapping rewards. There was no consistent evidence that the gain grows with the
  number of objectives.
- **No elaborate construction needed.** At equal boundary probability the mixture showed no
  advantage over vertices alone or sparse faces alone, and it was never shown to beat the
  simpler Dirichlet prior, whose mean boundary regret was lower in every study.

<p align="center">
  <img src="docs/figures/fig_minecart_map.png" width="92%" alt="Three Minecart preference triangles, one per sampling law, coloured by how far the policy falls short of the reference at each preference.">
</p>

*Where the policies fall short (illustration, not evidence).* For each Minecart preference on a
grid over the triangle, the gap between the reference and the greedy policy's utility,
averaged over the 10 Stage 1A development seeds (red: falls short; blue: beats the
approximate reference). The uniform-trained policy falls short most at the ore 2 and fuel corners
and near the ore 1 to fuel edge; the registered Minecart comparisons, including the
36-seed replication, were nonetheless inconclusive.

<p align="center">
  <img src="docs/figures/fig_lunar_paths.png" width="92%" alt="Lander flight paths of the three trained policies at four single-objective preferences and at equal weights.">
</p>

*What the trained policies do (illustration, not evidence).* One MO-Lunar-Lander flight per
training seed for each law, at the four single-objective preferences and at equal weights.
The count is the number of seeds whose flight ended in a landing. At "main fuel only" and
"side fuel only" nothing rewards landing and the best policy never fires the penalised
engine, so the lander falls: all three laws learned that boundary behaviour. Both illustrations evaluate the Stage 1A development
checkpoints with episode seeds that no registered evaluation uses; see
[docs/figures/](docs/figures/README.md).

The paper is the authority for every number above.

## Repository layout

```text
src/          Library: environments and oracles, models (PPO, PCQN), evaluation metrics, research harness
scripts/      Training, evaluation, audit and analysis command-line tools
configs/      Frozen protocols, run recipes and experiment plans
research/     Evidence JSON, blind analysis, claims and experiment registries
tests/        Unit, invariant and provenance tests
docs/         Reproducibility guide, figures, research reports and dated history
demo/, monitor/, paper/, notebooks/   Course-project history (see below)
```

Earlier work in this repository, from the course project it grew out of, is kept as dated
history: PCQN and PPO studies on Minecart and MO-Lunar-Lander (including negative results), an
interactive inference demo (`demo/`), a terminal training monitor (`monitor/`) and a course
report (`paper/`; the research paper itself is not in this repository). See
[docs/README.md](docs/README.md) for the full documentation map. The demo's Windows launchers
are in `demo/launchers/`. Archived working notes are in
[`docs/archive/working-notes/`](docs/archive/working-notes/).

### Where to find the evidence

| What | Where |
|---|---|
| Frozen protocol (v1.4, SHA-256 `9be331de…`) | [`configs/protocols/stage1_simplex_face_exposure_v1.json`](configs/protocols/stage1_simplex_face_exposure_v1.json) |
| Reporting rules, frozen after the GPU pilots and before scaling | [`docs/research/STAGE1A_POST_PILOT_ANALYSIS_ADDENDUM.md`](docs/research/STAGE1A_POST_PILOT_ANALYSIS_ADDENDUM.md) |
| Cap-regret and retention metrics | [`src/evaluation/simplex_metrics.py`](src/evaluation/simplex_metrics.py) |
| Exact Fruit Tree oracle and PPO learner | [`src/envs/fruit_tree_oracle.py`](src/envs/fruit_tree_oracle.py), [`src/models/face_exposure_ppo.py`](src/models/face_exposure_ppo.py) |
| Run recipes (one per arm and seed) | [`configs/recipes/stage1a/`](configs/recipes/stage1a/) |
| CPU suite (Fruit Tree, Deep Sea Treasure) | [`scripts/run_stage1a_cpu_suite.py`](scripts/run_stage1a_cpu_suite.py) |
| GPU runs (Minecart, MO-Lunar-Lander) and evaluation | [`scripts/run_stage1a_gpu_job.py`](scripts/run_stage1a_gpu_job.py), [`scripts/run_stage1a_gpu_queue.py`](scripts/run_stage1a_gpu_queue.py), [`scripts/run_stage1a_minecart_kaggle.py`](scripts/run_stage1a_minecart_kaggle.py), [`scripts/evaluate_stage1a_gpu_dev.py`](scripts/evaluate_stage1a_gpu_dev.py) |
| Blind analysis, written before the full GPU evaluation was read (the CPU suite and the two GPU pilots were already known) | [`research/analysis/stage1a_blind/`](research/analysis/stage1a_blind/) |
| Development evidence | [`stage1a_cpu_exact_oracle_dev_v1.json`](research/evidence/stage1a_cpu_exact_oracle_dev_v1.json), [`stage1a_gpu_dev_v1.json`](research/evidence/stage1a_gpu_dev_v1.json), [`stage1a_blind_analysis_v1.json`](research/evidence/stage1a_blind_analysis_v1.json), [`stage1a_vertex_anchors_frozen_v1.json`](research/evidence/stage1a_vertex_anchors_frozen_v1.json) (in `research/evidence/`) |

## Quick start

Needs Python 3.11 on Linux or WSL and no checkpoints; it takes a few minutes on a CPU.

```bash
git clone https://github.com/SpeedyLabX/adaptive-preference-morl.git
cd adaptive-preference-morl
sudo apt-get install build-essential swig libcdd-dev   # Box2D and pycddlib headers
python3.11 -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements.txt              # or requirements-stage1a-lock.txt

python -m pytest -q tests/test_simplex_metrics.py tests/test_fruit_tree_oracle.py \
  tests/test_stage1_protocol.py tests/test_stage1a_gpu_pipeline.py \
  research/analysis/stage1a_blind/test_blind_analysis.py

python research/analysis/stage1a_blind/run_blind_analysis.py \
  --gpu research/evidence/stage1a_gpu_dev_v1.json \
  --gpu-sha256 f8449b7f1495035f3a9f228ff5a5ccb45985dfb2e8f378e32fc86d01fa323502 \
  --out stage1a_blind_analysis_replay.json
cmp stage1a_blind_analysis_replay.json research/evidence/stage1a_blind_analysis_v1.json
```

The 61 tests pass, and the replay matches the recorded analysis byte for byte; both were
verified from a fresh clone on 7 December 2026 with the environment in
`requirements-stage1a-lock.txt` (Python 3.11.18).

## Reproduction

Re-training an arm with the direct runners needs only
compute (the original queue also checks the frozen anchor checkpoints). Re-evaluating the original GPU arms needs their trained checkpoints,
which are not published because of their size; see
[docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md) for what each level of reproduction needs.

### Versions and final test

The paper cites commit `28471af`, the state of this repository when the development evidence
and blind analysis were recorded. Later commits add documentation and a clone-portable runner
for the frozen analysis; no frozen file, result or number has changed. All evidence here uses
development splits only (`final_test_steps = 0`). The final test was run once, with a locked
script, after every analysis decision was frozen. That script and its output, and the
frozen plans, code and outputs of the follow-up studies (two Fruit Tree replications, the
60 random MDPs and a fresh-seed Minecart and MO-Lunar-Lander replication), accompany the
paper as supplementary material and will be archived with a DOI on acceptance.

### Quality checks

```bash
python -m ruff format --check .
python -m ruff check .
python -m mypy src scripts
python -m pytest -q
python scripts/research_harness.py doctor
```

## Data and rights

The code is released under the [MIT License](LICENSE). The benchmarks come from their upstream
packages and keep their own licenses. Checkpoints, raw logs and local caches are excluded from
Git; the research paper itself is not in this repository.

## Citation and maintenance

Developed under **[SpeedyLabX](https://github.com/SpeedyLabX)**, FPT University, Ho Chi Minh City.

- **Gia-Hung Nguyen Le** ([@hei1sme](https://github.com/hei1sme)) — lead and corresponding author
- **Quoc Viet Huynh** ([@Am2uocVi3t](https://github.com/Am2uocVi3t))
- **Hoai Nam Ngo** ([@justHman](https://github.com/justHman))

Please cite the paper once it is published. Until then, cite this repository with
[CITATION.cff](CITATION.cff) or:

```bibtex
@software{nguyenle2026boundary_sampling,
  author    = {Nguyen Le, Gia-Hung and Huynh, Quoc Viet and Ngo, Hoai Nam},
  title     = {When Does Boundary Preference Sampling Help On-Policy Multi-Objective
               Reinforcement Learning? Code and Evidence},
  year      = {2026},
  publisher = {SpeedyLabX},
  url       = {https://github.com/SpeedyLabX/adaptive-preference-morl}
}
```

### How this repository was built

The authors designed the studies, froze the protocols and decision rules before the outcomes
they govern (each freeze records what had already been seen), and verified every reported
result. AI coding and writing assistants were
used as tools under the authors' direction: they helped write and test experiment and
analysis code, review code and documents, and independently re-check statistical analyses.
The root files `AGENTS.md`, `CLAUDE.md` and `orca.yaml` hold the instructions these
assistants work under, including the scientific guardrails: separate training and evaluation
budgets, provenance hashes, paired seeds, and a final-test firewall. Some records, such as the
post-pilot analysis addendum, note where an assistant review took place. Frozen artifacts are
identified by SHA-256 hashes, so their integrity can be checked whoever drafted them.
