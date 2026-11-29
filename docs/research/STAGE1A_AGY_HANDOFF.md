# Antigravity handoff for Stage-1A GPU pilots

Antigravity reached its quota on November 29, 2026, after receiving the Codex review and drafting the queue and evaluator fixes. Orca session `c02cd250-c35d-43ca-a52b-e4b61820d489` maps to Antigravity session `fd820e12-58f2-44f8-a764-34e678380001`. The local transcript is under `~/.gemini/antigravity-cli/brain/<session-id>/.system_generated/logs/transcript.jsonl`. Steps 1124, 1212, 1257 and 1259–1266 capture approval, review, and edits at the interruption.

## State and verification

- The strategy is in [Q1 research blueprint](Q1_RESEARCH_BLUEPRINT.md). The frozen [v1.4 executable protocol](../../configs/protocols/stage1_simplex_face_exposure_v1.json) governs the runs. The [project status](PROJECT_STATUS.md) records the approved phase and evidence.
- Codex finished Antigravity’s edits. Active reattach checks backend and recipe identity, local and Kaggle receipts travel with verified checkpoint hashes, queue seed selection is explicit, and reference anchors use the matching arm vertex episode seeds in both inference modes. Pilot evaluation verifies triplet provenance and writes descriptive output separately from the full matrix.
- In WSL, use `conda run -n morl-py311 python` or activate `morl-py311` (Python 3.11.18). Dependencies are pinned in `requirements.txt`. The frozen manifest and all 21 anchor checkpoints verified and loaded for CPU development rollouts. Both 16-interaction CPU runner smokes passed the installed `hei-research` schema-1 verifier for the receipt and checkpoint. Dry runs each selected exactly three arms. Full pytest reported 306 passed, 3 skipped, and 4 ARIS failures caused by missing legacy installation paths. Ruff and mypy passed in the research code. Whole-repository Ruff flagged an existing line in `demo/interactive/launch.py`.
- Scope approved in the Antigravity conversation is one triplet per environment at 4M training interactions per arm. Lunar uses local RTX 4060 at seed `20269301`. Minecart uses Kaggle T4 at seed `20269201`. Each triplet runs Uniform, Dirichlet-sparse, and Fixed Face-Balanced. Check the live job registry before rerunning. The pilot starts no final-test evaluation.

## Live state and resume

```bash
git status --short --branch
python3 scripts/research_harness.py doctor
python3 scripts/research_harness.py status
hei-research --json jobs --compatibility stage1a-simplex-ppo-v1 --limit 15
```

Pilot queue logs and development JSON are under `artifacts/stage1a-gpu/pilots/`. The running queues invoke CPU development evaluation after their three arms verify. To resume a stopped queue, activate `morl-py311`, check `hei-research --json doctor` and `hei-research --json quota`, and repeat only the interrupted environment's seed-pinned command from the same clean commit. Check any active run's status first.

```bash
python scripts/run_stage1a_gpu_queue.py --phase arms --env mo-lunar-lander-v3 --backend local --seed 20269301 --max-runs 3
python scripts/run_stage1a_gpu_queue.py --phase arms --env minecart-v0 --backend kaggle --allow-remote --seed 20269201 --max-runs 3
python scripts/evaluate_stage1a_gpu_dev.py --env mo-lunar-lander-v3 --seeds 20269301 --device cpu
python scripts/evaluate_stage1a_gpu_dev.py --env minecart-v0 --seeds 20269201 --device cpu
```

## Prompt to paste into Antigravity

```text
Resume Stage-1A from docs/research/STAGE1A_AGY_HANDOFF.md. Read AGENTS.md,
the Q1 blueprint, project status, and the v1.4 protocol. Check Git, the
research harness, hei-research job IDs, and the pilot logs before doing
anything that can launch a job. Codex picked up after the quota hit and
committed the post-review pilot fixes. Reconcile the existing Lunar 20269301
local RTX 4060 and Minecart 20269201 Kaggle T4 triplets. Resume only missing
work at the same code revision and backend. Verify all six receipts,
matched runtimes, hashes, 4M steps each, pilot wall times including
development evaluation overhead, and final_test_steps=0. Report the
pilot findings descriptively and check the 2 GPU-hours/run budget gate
before expanding to the 60-run matrix. Keep v1.4, frozen anchors, and the
final-test firewall in force. Gate 2 follows full development evidence.
```
