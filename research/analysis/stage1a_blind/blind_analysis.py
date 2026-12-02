"""Stage-1A confirmatory analysis on DEVELOPMENT evidence, written blind (no GPU arm outcome was read while writing it).

DRAFT outside the repo. Implements the post-pilot addendum, rules 2-5, which no script in the repo implements:
  rule 2  retention, "undemonstrated" when any seed has an invalid shifted baseline (seed stays in the regret analysis)
  rule 3  primary family: Fixed Face-Balanced minus Uniform on Fruit Tree d=6, Minecart, Lunar, exact sign-flip, Holm k=3
  rule 4  secondary family: Fixed Face-Balanced minus Dirichlet(0.25), separate Holm k=3, retention against Dirichlet
  rule 5  both families repeated with nine GPU seeds (pilot seeds dropped) and all twelve Fruit Tree seeds

Reads only the evaluator's JSON and the CPU evidence JSON. Never loads a checkpoint. Refuses pilots and incomplete data.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

REPO = Path("/home/heiisme/projects/Research/adaptive-preference-morl")
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402

from scripts.evaluate_stage1a_gpu_dev import _iqm, build_dev_splits  # noqa: E402
from src.evaluation.simplex_metrics import compute_shifted_interior_retention  # noqa: E402
from src.evaluation.stats import bootstrap_ci, holm_adjust, paired_effect_size, paired_permutation_test  # noqa: E402

PROTOCOL = REPO / "configs/protocols/stage1_simplex_face_exposure_v1.json"
PROTOCOL_SHA = "9be331de428e502b5d88ee6a7209cb13079cb43abaeedc795f5f8b26850c18d0"
CPU_EVIDENCE = REPO / "research/evidence/stage1a_cpu_exact_oracle_dev_v1.json"
GPU_ENVS = ("minecart-v0", "mo-lunar-lander-v3")
ORDER = ("fruit-tree-v0", *GPU_ENVS)
ARMS = ("uniform", "dirichlet_sparse", "fixed_face_balanced")
PILOT = {"minecart-v0": 20269201, "mo-lunar-lander-v3": 20269301}
MARGIN = -0.015
PINNED = {
    "research/evidence/stage1a_cpu_exact_oracle_dev_v1.json": "945b1287ef66589125ca561db811b5905b3e97721d11d9b0968cfc2e5bd0ae44",
    "configs/protocols/stage1_simplex_face_exposure_v1.json": "9be331de428e502b5d88ee6a7209cb13079cb43abaeedc795f5f8b26850c18d0",
    "scripts/evaluate_stage1a_gpu_dev.py": "2bc7216a405562b3021fe40d6652c51062a281fb80761dbb0cdbde129d2f4903",
    "src/evaluation/simplex_metrics.py": "b0a7ece9c463a11598ff91bf2ed29565af309ab41bbbfac7779a8b52a2900ebf",
    "src/evaluation/stats.py": "fa31416c1ebd934d78acaf684b20f8a003e724c9a8db7390983c0c1493a34c3f",
    "src/evaluation/metrics.py": "edf2b2eec1998a08fb5ea5d24597ea856199e5ae76be6d2c7d692b6dcd82be4a",
    "src/models/onpolicy.py": "f53279a91b760ea3e6c73c2f7208b4a1e711e49ca3aa4e6a1bd4692b5bc0d214",
    "src/envs/wrapper.py": "e2a8e754214e5988ebb754816e44b4d6892990e6ec4b725b785f01f83846e65e",
}
GAP_SEED, RETENTION_SEED = 101, 777  # the evaluator's own bootstrap seeds


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_pins() -> None:
    changed = [p for p, want in PINNED.items() if sha256(REPO / p) != want]
    if changed:
        raise ValueError(f"Refusing: pinned inputs changed since the blind freeze: {changed}")


def effect_size(a: np.ndarray, b: np.ndarray) -> float | None:
    value = paired_effect_size(a, b)
    return value if math.isfinite(value) else None  # zero-variance differences have no finite d_z


def load_fruit_tree(cpu: dict, bench: dict, mode: str) -> dict:
    group = cpu["groups"]["fruit_tree_d6"]
    seeds = [int(s) for s in group["seeds"]]
    if seeds != [int(s) for s in bench["paired_seeds"]]:
        raise ValueError("Fruit Tree d=6 evidence seeds differ from the twelve registered seeds")
    gap: dict[str, dict[int, float]] = {}
    for arm in ARMS:
        rows = {
            int(r["seed"]): float(r["modes"][mode]["splits"]["non_vertex_face_cap"]["deployed_regret"]["mean_regret"])
            for r in group["runs"][arm]
        }
        if sorted(rows) != sorted(seeds) or len(seeds) != 12:
            raise ValueError("Fruit Tree d=6 evidence does not contain the twelve registered seeds for every arm")
        gap[arm] = rows
    retention = {}
    for base in ("uniform", "dirichlet_sparse"):
        per_seed = group["contrasts"][f"fixed_face_balanced_vs_{base}"][f"{mode}_shifted_interior_retention"]["per_seed"]
        if len(per_seed) != len(seeds):
            raise ValueError("Fruit Tree retention list does not match the registered seeds")
        retention[base] = {s: (float(v), None) for s, v in zip(seeds, per_seed, strict=True)}
    return {"seeds": seeds, "gap": gap, "retention": retention}


def load_gpu(result: dict, bench: dict, mode: str) -> dict:
    seeds = [int(s) for s in bench["paired_seeds"]]
    records = result["per_arm_seed_records"]
    weights = build_dev_splits(bench)["interior_uniform"]
    ref = np.asarray(bench["reference_point"], dtype=np.float64)
    gap: dict[str, dict[int, float]] = {}
    interior: dict[str, dict[int, np.ndarray]] = {}
    for arm in ARMS:
        rows = {int(s): r for s, r in records[arm].items()}
        if sorted(rows) != sorted(seeds):
            raise ValueError(f"{bench['env_id']} {arm}: seeds {sorted(rows)} differ from the registered set")
        gap[arm] = {
            s: float(rows[s]["modes"][mode]["non_vertex_face_cap"]["deployed_regret"]["mean_signed_gap"]) for s in seeds
        }
        interior[arm] = {
            s: np.asarray(rows[s]["returns_by_mode"][mode]["interior_uniform"]["mean_scaled_discounted_returns"])
            for s in seeds
        }
    retention: dict[str, dict[int, tuple[float, str | None]]] = {}
    for base in ("uniform", "dirichlet_sparse"):
        retention[base] = {}
        for s in seeds:
            fb, bl = interior["fixed_face_balanced"][s], interior[base][s]
            for name, arr in (("fixed_face_balanced", fb), (base, bl)):  # data faults are fatal, never "undemonstrated"
                if arr.shape != weights.shape or not np.isfinite(arr).all():
                    raise ValueError(f"Invalid interior returns: {bench['env_id']} {name} seed {s} {mode}")
            try:
                out = compute_shifted_interior_retention(
                    fb, bl, weights, ref
                )
                retention[base][s] = (float(out["shifted_relative_change"]), None)
            except ValueError as exc:
                if "strictly positive" not in str(exc):
                    raise
                retention[base][s] = (math.nan, str(exc))
    return {"seeds": seeds, "gap": gap, "retention": retention}


def retention_verdict(changes: dict[int, tuple[float, str | None]], seeds: list[int]) -> dict:
    bad = {
        s: (changes[s][1] or "non-finite relative change")
        for s in seeds
        if changes[s][1] or not math.isfinite(changes[s][0])
    }
    if bad:
        return {"status": "undemonstrated", "failing_seeds": bad}
    values = np.asarray([changes[s][0] for s in seeds], dtype=np.float64)
    mean, low, high = bootstrap_ci(values, n_boot=10_000, seed=RETENTION_SEED)
    return {"status": "pass" if low >= MARGIN else "fail", "mean_relative_change": mean, "ci95": [low, high]}


def contrast(data: dict, base: str, seeds: list[int]) -> dict:
    a = np.asarray([data["gap"]["fixed_face_balanced"][s] for s in seeds], dtype=np.float64)
    b = np.asarray([data["gap"][base][s] for s in seeds], dtype=np.float64)
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError("Non-finite gap in a registered seed")
    test = paired_permutation_test(a, b)
    if test["mode"] != "exact":
        raise ValueError("The registered test is the exact sign-flip test")
    mean, low, high = bootstrap_ci(a - b, n_boot=10_000, seed=GAP_SEED)
    return {
        "n_seeds": len(seeds),
        "mean_fixed_face_balanced": float(a.mean()),
        f"mean_{base}": float(b.mean()),
        "iqm_fixed_face_balanced": _iqm(a),
        f"iqm_{base}": _iqm(b),
        "mean_difference": mean,
        "ci95": [low, high],
        "cohens_dz": effect_size(a, b),
        "p_exact": float(test["p_value"]),
        "retention": retention_verdict(data["retention"][base], seeds),
    }


def family(datasets: dict[str, dict], base: str, *, drop_pilot: bool, criteria: bool) -> dict:
    rows = {}
    for env in ORDER:
        seeds = [s for s in datasets[env]["seeds"] if not (drop_pilot and s == PILOT.get(env))]
        expected = 12 if env == "fruit-tree-v0" else (9 if drop_pilot else 10)
        if len(seeds) != expected:
            raise ValueError(f"{env}: {len(seeds)} seeds, expected {expected}")
        rows[env] = contrast(datasets[env], base, seeds)
    adjusted = holm_adjust(np.asarray([rows[e]["p_exact"] for e in ORDER]))
    for env, p in zip(ORDER, adjusted, strict=True):
        row = rows[env]
        row["p_holm3"] = float(p)
        if not criteria:  # sampled mode: estimates only, no decision flags
            continue
        if base == "uniform":
            row["criteria_met"] = bool(
                row["mean_difference"] < 0 and p < 0.05 and row["retention"]["status"] == "pass"
            )
        else:  # rule 4: direction and interval only; nonsignificance is inconclusive, never equivalence
            row["direction"] = (
                "inconclusive"
                if p >= 0.05
                else ("favors_fixed_face_balanced" if row["mean_difference"] < 0 else "favors_dirichlet_sparse")
            )
    out = {"benchmarks": rows}
    if base == "uniform" and criteria:
        out["all_three_criteria_met"] = all(rows[e]["criteria_met"] for e in ORDER)
    return out


def analyse(gpu: dict, cpu: dict, protocol: dict) -> dict:
    if gpu.get("artifact_id") != "stage1a_gpu_dev_v1":
        raise ValueError("Refusing: not the full development artifact (pilot or unknown)")
    if gpu.get("protocol_sha256") != PROTOCOL_SHA or gpu.get("final_test_steps") != 0:
        raise ValueError("Refusing: protocol hash or final-test firewall mismatch")
    if cpu.get("final_test_steps") != 0:
        raise ValueError("Refusing: CPU evidence reports final-test steps")
    bench = {b["env_id"]: b for b in protocol["benchmarks"]}
    report: dict = {"scope": "development splits only; authorizes no final-test evaluation", "final_test_steps": 0, "modes": {}}
    for mode in ("argmax", "sampled"):
        confirmatory = mode == "argmax"
        data = {"fruit-tree-v0": load_fruit_tree(cpu, bench["fruit-tree-v0"], mode)}
        for env in GPU_ENVS:
            data[env] = load_gpu(gpu["benchmarks"][env], bench[env], mode)

        def both(drop_pilot: bool, data: dict = data, criteria: bool = confirmatory) -> dict:
            return {
                "primary_fb_vs_uniform": family(data, "uniform", drop_pilot=drop_pilot, criteria=criteria),
                "secondary_fb_vs_dirichlet": family(data, "dirichlet_sparse", drop_pilot=drop_pilot, criteria=criteria),
            }

        report["modes"][mode] = {
            "role": "registered primary mode" if confirmatory else "secondary diagnostic, no decision flags",
            **both(False),
            "sensitivity_nine_gpu_seeds": {"role": "labeled sensitivity; never adjudicates a claim", **both(True)},
        }
    # Claims are read from one place only: argmax, all registered seeds.
    main_rows = report["modes"]["argmax"]["primary_fb_vs_uniform"]
    report["adjudicated_development_claims"] = {
        "benefit_supported": {e: main_rows["benchmarks"][e]["criteria_met"] for e in ORDER},
        "cross_benchmark_benefit_supported": main_rows["all_three_criteria_met"],
    }
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=Path, required=True)
    ap.add_argument("--gpu-sha256", required=True, help="digest recorded in the G0 evaluation receipt")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    verify_pins()
    if sha256(args.gpu) != args.gpu_sha256:
        raise ValueError("Refusing: GPU evidence does not match the digest in the G0 evaluation receipt")
    report = analyse(
        json.loads(args.gpu.read_text()), json.loads(CPU_EVIDENCE.read_text()), json.loads(PROTOCOL.read_text())
    )
    report["inputs_sha256"] = {"gpu_evidence": sha256(args.gpu), "analysis_code": sha256(Path(__file__)), **PINNED}
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False))
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
