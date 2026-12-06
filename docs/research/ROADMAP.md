# Evidence-Gated Research Roadmap

The machine-readable source is `research/roadmap.json`; this document explains how to use it. Phase completion is an evidence claim. The harness requires exactly one active phase, verifies phase/blocker references, and rejects a completed phase without existing evidence paths.

## Phase sequence

| Phase | Purpose | Gate to advance |
|---|---|---|
| 0 — Foundation and scientific repair | Make the intended study executable and distinguish code validation from empirical evidence. | Architecture, protocol, harness, and invariant tests are versioned. |
| 1 — Claim and antecedent mapping | Map each claim to primary-source antecedents and bound novelty. | Essential sources are read or explicitly blocked; each claim has a falsifier and verdict. |
| 2 — Pilot calibration and protocol freeze | Choose analysis-sensitive quantities using pilot evidence only. | Normalization, hypervolume reference points, budgets, seeds, checkpoints, and analysis are frozen without final-test feedback. |
| 3 — Mechanism diagnostics | Establish that signals are measurable, baselines execute, and shifts alter intended dynamics. | Predictive diagnostics, baseline/runtime, and behavioral shift tests pass or limitations are predeclared. |
| 4 — Paired-seed course experiment matrix | Run paired controls and signal/target ablations. | The frozen matrix completes with raw vector returns, provenance, uncertainty, and negative results retained. |
| 5 — Course paper | Produce an evidence-bounded manuscript and reproducible package. | Every claim links to executed evidence and reproduction instructions are tested. |
| 6 — Workshop and journal extension | Add external validity and mechanism evidence, not only more runs. | Broader domains/seeds and predictive or causal signal tests support an audited contribution. |
| 7 — Submission and artifact freeze | Submit and preserve the exact artifact. | Venue, licensing, privacy, provenance, and reproducibility requirements pass. |

## Current gate

**Stage 1A complete; paper under submission (2026-12-07).** The development
sweep, frozen blind analysis and a one-shot final test are done, and the paper is
under submission to *Machine Learning* (ECML PKDD 2027 Journal Track) in place of
the RLJ/RLC plan below. The phase table above records the earlier course-project
plan; Stage 1A is tracked in `research/experiments/registry.json` and
`research/claims.json`. The previous gate text is kept below as history.

**Previous gate (superseded):** **Active Q1 / RLC 2027 Stage-1A Track (2026-11-29):** Authoritative executable
spec is `configs/protocols/stage1_simplex_face_exposure_v1.json` (`v1.4`,
`gate1b_verdict: PASS`) under `docs/research/Q1_RESEARCH_BLUEPRINT.md`.
Completed and frozen with `final_test_steps = 0`: (1) Week-1 full-text
literature gate (`2605.10585`, `2609.26918`, `2208.07914`), (2) Gate 1 &
Gate 1B PASS (intervention-only novelty), (3) 146-run Stage-1A CPU exact-oracle
dev suite (`research/evidence/stage1a_cpu_exact_oracle_dev_v1.json`), and (4)
21/21 Stage-1A GPU vertex anchors (`research/evidence/stage1a_vertex_anchors_frozen_v1.json`,
audited by Claude Opus 5.5, pre-Phase-2 fixes committed at `124a690`). Next:
Stage-1A Phase-2 paired GPU arms (60 runs: 30 Lunar local RTX 4060 + 30
Minecart Kaggle T4, starting with 1 pilot triplet per env), dev evaluation, and
Gate 2 audit before unlocking `final_test`.

**Historical Course-Matrix Phase 4 Record (preserved):** Phases 0–3 are complete and Phase 4 is active. Calibration v1 failed closed on sparse Minecart returns and exposed an unmatched uniform-sampling bug, which was repaired. Source-aware calibration v2 then froze both course protocols from non-test evidence. The course matrix subsequently froze 150 planned jobs across two environments, five paired seeds, 13 PCQN arms, and two gated comparators, along with checkpoint and estimation-first analysis rules. Its manifest explicitly forbids execution.

Envelope and GPI-LS behavior passed bounded Python 3.11 training smokes on both course environments. All three enabled LunarLander dynamics shifts changed controlled transition/reward traces over three seeds; Minecart retains no enabled non-nominal shift. These artifacts qualified plumbing and allowed Phase 4 to begin. The 30-job primary PCQN block completed with zero executor failures and verified final-checkpoint hashes.

The subsequent source audit passed for all 30 jobs and 300 saved checkpoints. Deterministic nominal-validation re-evaluation preserved raw and discounted return tensors and reproduced the logged hypervolume and expected utility at every checkpoint. The aggregation then failed closed: both Minecart ore objectives were constant zero across all validation episodes, saved checkpoints, arms, and seeds. LunarLander was non-degenerate, but the primary lock is atomic across the audited block, so zero checkpoints were locked. The user chose to retain Minecart rather than exclude it.

The completed non-test diagnosis shows that all 15 selected Minecart training archives contain positive ore while all 14,400 greedy validation episodes return zero ore; 92.42% reach the time limit, and representative ensemble/head probes never choose `Mine`. This supports a shared sparse delayed-credit backbone failure rather than a reward-path failure or treatment effect. Remediation v1 then completed three fresh, validation-only Uniform-PCQN seeds and independently audited all 30 checkpoints. Its all-seeds gate failed: two selected checkpoints had zero ore, while the third passed with 28/160 positive episodes per ore objective.

A predeclared behavior probe traced seven v1 checkpoints over 1,120 validation episodes and selected rare-transition retention. V2 predeclared proportional PER with fresh seeds and unchanged budgets, selection, pass rule and Huber loss; its amendment and implementation review preceded execution. After explicit user authorization, all three seeds completed 1M interactions each; source audit passed 30 checkpoints. Independent validation evaluated 4,800 episodes; raw/discounted ore returns were zero at all 30 checkpoints. Every selected step-1M checkpoint had 0/160 positive episodes and zero distinct positive values per ore objective, so v2 failed.

On 2026-10-17 the user authorized the separately reviewed F1 successful-episode replay amendment, implementation, deterministic qualification, and six paired local training/nominal-validation runs. This is a new versioned scope path, not remediation-v3-by-implication and not permission to restart v1/v2. F2 remains conditional on an all-seeds F1 retention pass plus source audit. Matrix v1 and final test remain blocked until an explicit evidence-producing unlock gate passes, with no comparative claim. The 19 October initial progress report is a preparatory deliverable, not completion of Phase 4 or entry to Phase 5.

## Operating rules

F1 has now completed and failed its frozen retention screen (2026-10-18 local).
The source audit passed six jobs / 60 checkpoints, but all three A1R1 seeds
were `never_expressed`. This is a negative replay-sufficiency result, not a
completed course comparison. F2, matrix v1, checkpoint locking and final test
remain locked. Do not add seeds/budget or tune toward a positive outcome.
Evidence reviews and analysis continue; manuscript/TeX/PDF updates are held
by the user. Phase 4 remains the only active phase.

The separate F1 replay screen completed on PR #6 after implementation
qualification (214 tests, same-family provisional code review and completed-
episode sanity). Phase 4 remains active; F1 empirical evidence now records
failure. Completed execution status resides under
`artifacts/minecart-pcqn-replay-f1/`; do not relaunch it.

- Inspect the live state with `python scripts/research_harness.py roadmap list` and `status`.
- Change phase/deliverable status only when the registered evidence exists.
- Keep future phase evidence empty until it is generated; planned work is not evidence.
- Preserve separate gates for pilot calibration, training/update budgets, final evaluation, and publication claims.
- Update both the JSON roadmap and this explanation when phase logic changes.
