"""Run the frozen evaluator unchanged without losing the run when one seed's shifted baseline is nonpositive.

The frozen evaluator calls compute_shifted_interior_retention inside its contrast loop and lets the ValueError abort the
process before any JSON is written. Addendum rule 2 requires "undemonstrated" for that comparison, with seed and cause,
and keeps the seed in the regret analysis. This adapter, in memory only:
  * turns exactly that denominator failure into a NaN marker; every other error stays fatal;
  * at the output boundary replaces the affected retention summaries by {"status": "undemonstrated", failing seeds}.
    If any other number is non-finite, nothing is written to the requested path: the payload is kept in a
    ".quarantine" file and the process fails, so no evaluation is lost and no invalid file can be analysed.
No repo file changes. blind_analysis.py recomputes retention from stored returns and ignores these summaries.
DRAFT, not authorized to run. Use --device cpu (the pilots' device).
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import blind_analysis as ba  # noqa: E402
import numpy as np  # noqa: E402

import scripts.evaluate_stage1a_gpu_dev as ev  # noqa: E402

_retention, _write = ev.compute_shifted_interior_retention, ev.write_json


def tolerant_retention(*args, **kwargs):
    try:
        return _retention(*args, **kwargs)
    except ValueError as exc:
        if "strictly positive" not in str(exc):
            raise
        return {"shifted_relative_change": math.nan}


def _failing_seeds(payload: dict, protocol: dict) -> dict:
    bench = {b["env_id"]: b for b in protocol["benchmarks"]}
    found: dict = {}
    for env, result in payload["benchmarks"].items():
        weights = ev.build_dev_splits(bench[env])["interior_uniform"]
        ref = np.asarray(bench[env]["reference_point"], dtype=np.float64)
        for cname in result["contrasts"]:
            arm_a, arm_b = cname.split("_vs_")
            for mode in ("argmax", "sampled"):
                for seed, rec in result["per_arm_seed_records"][arm_b].items():
                    key = "mean_scaled_discounted_returns"
                    base = np.asarray(rec["returns_by_mode"][mode]["interior_uniform"][key])
                    other = result["per_arm_seed_records"][arm_a][seed]["returns_by_mode"][mode]["interior_uniform"][key]
                    try:
                        _retention(np.asarray(other), base, weights, ref)
                    except ValueError as exc:
                        if "strictly positive" not in str(exc):
                            raise
                        found.setdefault(env, {}).setdefault(cname, {}).setdefault(mode, {})[str(seed)] = str(exc)
    return found


def strict_write(path, payload: dict) -> None:
    failures = _failing_seeds(payload, json.loads(ba.PROTOCOL.read_text()))
    for env, contrasts in failures.items():
        for cname, modes in contrasts.items():
            for mode, seeds in modes.items():
                payload["benchmarks"][env]["contrasts"][cname][mode]["shifted_interior_retention"] = {
                    "status": "undemonstrated", "failing_seeds": seeds,
                }
    payload["retention_undemonstrated"] = failures
    try:
        json.dumps(payload, allow_nan=False, default=ev_default)
    except ValueError as exc:
        kept = Path(str(path) + ".quarantine")
        _write(kept, payload)
        raise ValueError(f"Unexpected non-finite number; payload kept at {kept}, nothing written to {path}") from exc
    _write(path, payload)


def ev_default(obj):
    from src.utils.provenance import _json_default

    return _json_default(obj)


ev.compute_shifted_interior_retention = tolerant_retention
ev.write_json = strict_write

CANONICAL = ["--env", "all", "--device", "cpu", "--out"]  # plus one output path; nothing else is accepted


def check_invocation(argv: list[str]) -> None:
    if len(argv) != 6 or argv[:5] != CANONICAL or argv[5].startswith("-"):
        raise SystemExit("Only this invocation is frozen: safe_eval.py --env all --device cpu --out <path>")


if __name__ == "__main__":
    check_invocation(sys.argv[1:])
    ba.verify_pins()
    ev.main()
