#!/usr/bin/env python3
"""Illustrative, exploratory evaluation of the Stage-1A checkpoints for figures (no decision, no final-test split).
minecart: greedy utility on a ternary preference grid, 3 episodes per point, regret against the frozen reference front.
lunar: lander (x, y) paths and outcomes at each vertex preference and the centre, one episode per seed.
Episode seeds come from 20279001 (grid) and 20279501 (paths), unused by any registered evaluation."""

from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np
import torch

REPO = Path(__file__).resolve().parents[3]  # repository root (docs/figures/source/..)
sys.path.insert(0, str(REPO))
from src.envs.wrapper import make_mo_env  # noqa: E402
from src.models.onpolicy import ActorCritic  # noqa: E402

HERE = Path(__file__).resolve().parent
PROTO = json.loads((REPO / "configs/protocols/stage1_simplex_face_exposure_v1.json").read_text())
B = {b["env_id"]: b for b in PROTO["benchmarks"]}
ARMS = ("uniform", "dirichlet_sparse", "fixed_face_balanced")


def load(env: str, arm: str, seed: int) -> ActorCritic:
    p = REPO / f"artifacts/stage1a-gpu/arms/{env}/{env}_arm_{arm}_seed{seed}.pt"
    rec = json.loads(p.with_name(p.stem + "_receipt.json").read_text())
    assert hashlib.sha256(p.read_bytes()).hexdigest() == rec["checkpoint_sha256"], p
    sd, d = (7, 6) if env == "minecart-v0" else (8, 4)
    m = ActorCritic(state_dim=sd, action_dim=d, reward_dim=B[env]["reward_dim"], width=B[env]["width"])
    m.load_state_dict(torch.load(p, map_location="cpu", weights_only=False)["model"])
    return m.eval()


@torch.no_grad()
def episode(m, env, w, seed, gamma, scale, track=False):
    torch.manual_seed(seed)
    np.random.seed(seed)
    obs, _ = env.reset(seed=seed)
    wt, disc, g, path = torch.tensor(w, dtype=torch.float32)[None], 1.0, np.zeros(len(w)), []
    for _ in range(1000):
        if track:
            path.append([float(obs[0]), float(obs[1])])
        a = int(m.distribution(torch.tensor(obs, dtype=torch.float32)[None], wt).logits.argmax())
        obs, r, tm, tr, _ = env.step(a)
        g += disc * np.asarray(r, float) * scale
        disc *= gamma
        if tm or tr:
            break
    return g, path


def minecart(seeds):
    env_id, k = "minecart-v0", 14
    grid = np.array([[i, j, k - i - j] for i in range(k + 1) for j in range(k + 1 - i)], float) / k
    scale = np.asarray(B[env_id]["reward_scale"], float)
    env, out = make_mo_env(env_id), {"grid": grid.tolist(), "utility": {}}
    for arm in ARMS:
        out["utility"][arm] = {}
        for s in seeds:
            m = load(env_id, arm, s)
            out["utility"][arm][s] = [
                float(np.mean([episode(m, env, w, 20279001 + 17 * i + r, 0.99, scale)[0] @ w for r in range(3)]))
                for i, w in enumerate(grid)
            ]
            print(arm, s, flush=True)
    out["reference_utility"] = reference(env_id, grid).tolist()
    return out


def reference(env_id, grid):
    """Approximate reference as in the frozen evaluation (scripts/evaluate_stage1a_gpu_dev.py, build_reference_fronts):
    the frozen vertex-anchor returns (argmax mode) together with the scaled Minecart reference front."""
    scale = np.asarray(B[env_id]["reward_scale"], float)
    anchors = json.loads((REPO / "research/evidence/stage1a_vertex_anchors_frozen_v1.json").read_text())
    pts = [
        p
        for v in anchors["per_environment"][env_id]["vertices"].values()
        for p in v["argmax_scaled_discounted_returns"]
    ]
    front = np.asarray(json.loads((REPO / B[env_id]["reference_front_artifact"]).read_text())["points"], float) * scale
    return (grid @ np.vstack([np.asarray(pts, float), front]).T).max(1)


def lunar(seeds):
    env_id = "mo-lunar-lander-v3"
    prefs = np.vstack([np.eye(4), np.full((1, 4), 0.25)])
    scale = np.asarray(B[env_id]["reward_scale"], float)
    env, out = make_mo_env(env_id), {"prefs": prefs.tolist(), "paths": {}, "returns": {}}
    for arm in ARMS:
        out["paths"][arm], out["returns"][arm] = {}, {}
        for s in seeds:
            m = load(env_id, arm, s)
            res = [episode(m, env, w, 20279501 + i, 0.99, scale, track=True) for i, w in enumerate(prefs)]
            out["paths"][arm][s] = [p for _, p in res]
            out["returns"][arm][s] = [g.tolist() for g, _ in res]
    return out


if __name__ == "__main__":
    torch.set_num_threads(1)
    which = sys.argv[1]
    if which == "reference-only":  # refresh the reference field of an existing Minecart output
        f = HERE / "minecart_illustration.json"
        d = json.loads(f.read_text())
        d["reference_utility"] = reference("minecart-v0", np.asarray(d["grid"])).tolist()
        f.write_text(json.dumps(d))
        sys.exit(0)
    seeds = B[{"minecart": "minecart-v0", "lunar": "mo-lunar-lander-v3"}[which]]["paired_seeds"]
    res = {"minecart": minecart, "lunar": lunar}[which](seeds)
    (HERE / f"{which}_illustration.json").write_text(json.dumps(res))
    print("written")
