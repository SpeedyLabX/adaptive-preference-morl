# When Does Boundary Preference Sampling Help On-Policy MORL?

[![Organization](https://img.shields.io/badge/Lab-SpeedyLabX-blue)](https://github.com/SpeedyLabX)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB.svg)](pyproject.toml)

Code, frozen protocol and development evidence for the paper

> **When Does Boundary Preference Sampling Help On-Policy Multi-Objective Reinforcement
> Learning? A Controlled Comparison with a Frozen Analysis Plan**
> Gia-Hung Nguyen Le (lead and corresponding author), Quoc Viet Huynh, Hoai Nam Ngo.
> FPT University, Ho Chi Minh City. Under submission.

Preference-conditioned policies are trained on preferences `w` drawn from a sampling law, and
several methods add explicit mass on simplex vertices to improve boundary behavior. The paper
compares three static laws inside one PPO learner, at matched budgets with paired seeds:

- **Uniform** Dirichlet(1) sampling;
- a sparse **Dirichlet(0.25)** prior;
- a **Face-Balanced** mixture with 25% exact-vertex and 25% sparse-face episodes.

The primary endpoint is greedy-action regret on vertex and edge caps, excluding exact vertices.
It is measured on **Fruit Tree** (`fruit-tree-v0`, d = 6, primary, with an exact oracle),
**Minecart** (d = 3) and **MO-Lunar-Lander** (d = 4). Fruit Tree at d = 3, 4, 5 and 6 forms
the dimension analysis. The executable protocol (v1.4) was fixed before the GPU arms were trained, and
the reporting rules were frozen after the two GPU pilots and before scaling up. The paper calls this three-benchmark
comparison **Stage 1A**, the name used in file names throughout this repository.

## What is where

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

The paper cites commit `28471af`, the state of this repository when the development evidence
and blind analysis were recorded. Later commits add documentation and a clone-portable runner
for the frozen analysis; no frozen file, result or number has changed. All evidence here uses
development splits only (`final_test_steps = 0`). The final test was run once, with a locked
script, after every analysis decision was frozen. That script and its output, and the
preregistered Fruit Tree follow-up (Study 2), accompany the paper as supplementary material
and will be archived with a DOI on acceptance.

## Quick start: tests and analysis replay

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
`requirements-stage1a-lock.txt` (Python 3.11.18). Re-training an arm with the direct runners needs only
compute (the original queue also checks the frozen anchor checkpoints). Re-evaluating the original GPU arms needs their trained checkpoints,
which are not published because of their size; see
[docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md) for what each level of reproduction needs.

## Repository layout

```text
src/          Library: environments and oracles, models (PPO, PCQN), evaluation metrics, research harness
scripts/      Training, evaluation, audit and analysis command-line tools
configs/      Frozen protocols, run recipes and experiment plans
research/     Evidence JSON, blind analysis, claims and experiment registries
tests/        Unit, invariant and provenance tests
docs/         Reproducibility guide, research reports and dated history
```

Earlier work in this repository, from the course project it grew out of, is kept as dated
history: PCQN and PPO studies on Minecart and MO-Lunar-Lander (including negative results), an
interactive inference demo (`demo/`), a terminal training monitor (`monitor/`) and a course
report (`paper/`). See [docs/README.md](docs/README.md) for the full documentation map. The
`START_*.bat` files and `DESIGN.md` belong to that demo. Archived working notes are in
[`docs/archive/working-notes/`](docs/archive/working-notes/). Checkpoints, raw logs and local
caches are excluded from Git.

## Quality checks

```bash
python -m ruff format --check .
python -m ruff check .
python -m mypy src scripts
python -m pytest -q
python scripts/research_harness.py doctor
```

## How this repository was built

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

## Authors

Developed under **[SpeedyLabX](https://github.com/SpeedyLabX)**, FPT University, Ho Chi Minh City.

- **Gia-Hung Nguyen Le** ([@hei1sme](https://github.com/hei1sme)) — lead and corresponding author
- **Quoc Viet Huynh** ([@Am2uocVi3t](https://github.com/Am2uocVi3t))
- **Hoai Nam Ngo** ([@justHman](https://github.com/justHman))

## Citation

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

## License

Released under the [MIT License](LICENSE).
