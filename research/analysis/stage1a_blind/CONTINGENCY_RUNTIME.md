# Contingency: runtime change during the sweep (DRAFT, nothing to do unless it happens)
Trigger: the queue raises "mixed runtimes detected", or a receipt shows a new OS kernel, Python, Torch or CUDA string. Baseline on 2026-12-01: Minecart Linux-6.18.55+ / Python 3.13.16 / Torch 2.11.0+cu130 / Tesla T4 (17 arms). Lunar Linux-6.18.58.1 WSL2 / Python 3.11.18 / Torch 2.14.1+cu130 / RTX 4060 (16 arms).
Why: the queue requires one signature per environment (run_stage1a_gpu_queue.py:175,192). The protocol requires it only within a seed triplet (compute_budget_and_routing.matched_hardware_pairing_rule).
1. Stop. Do not relaunch, edit the queue, delete a receipt or restart WSL. Keep every receipt and log.
2. Record the old and new signature and which arms carry each. Check whether any triplet is mixed.
3. Mixed triplet: that seed violates the protocol rule. Report it as unresolved; keep all its runs. Do not rerun arms of it without a written decision by the user.
4. Whole triplets only: ask the user. Continuing needs a dated amendment, a queue-control change reviewed before use, and disclosure plus a labeled analysis by runtime in the paper. Not continuing means fewer seeds, reported as such.
5. Never choose between these using results.
Prevention: no Windows or WSL updates, no WSL shutdown. Kaggle images cannot be pinned from here.
