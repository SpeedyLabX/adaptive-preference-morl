"""Synthetic tests. GPU numbers here are invented by a seeded generator; no arm artifact is opened."""

from __future__ import annotations

import copy
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))
import blind_analysis as ba

CPU = json.loads(ba.CPU_EVIDENCE.read_text())
PROTO = json.loads(ba.PROTOCOL.read_text())
BENCH = {b["env_id"]: b for b in PROTO["benchmarks"]}


def fake_gpu(shift=None, seed=0, noise=0.02):
    """shift[env][arm] is added to the gap. Interior returns sit well above the reference point."""
    rng = np.random.default_rng(seed)
    shift = shift or {}
    out = {"artifact_id": "stage1a_gpu_dev_v1", "protocol_sha256": ba.PROTOCOL_SHA, "final_test_steps": 0, "benchmarks": {}}
    for env in ba.GPU_ENVS:
        b = BENCH[env]
        ref = np.asarray(b["reference_point"])
        recs = {}
        for arm in ba.ARMS:
            recs[arm] = {}
            for s in b["paired_seeds"]:
                gap = 0.5 + shift.get(env, {}).get(arm, 0.0) + noise * rng.standard_normal()
                interior = (ref + 1.0)[None, :].repeat(64, 0).tolist()
                recs[arm][str(s)] = {
                    "modes": {m: {"non_vertex_face_cap": {"deployed_regret": {"mean_signed_gap": gap}}} for m in ("argmax", "sampled")},
                    "returns_by_mode": {m: {"interior_uniform": {"mean_scaled_discounted_returns": interior}} for m in ("argmax", "sampled")},
                }
        out["benchmarks"][env] = {"per_arm_seed_records": recs}
    return out


BENEFIT = {e: {"fixed_face_balanced": -0.3} for e in ba.GPU_ENVS}


def test_reproduces_published_fruit_tree_numbers():
    r = ba.analyse(fake_gpu(), CPU, PROTO)["modes"]["argmax"]
    p = r["primary_fb_vs_uniform"]["benchmarks"]["fruit-tree-v0"]
    s = r["secondary_fb_vs_dirichlet"]["benchmarks"]["fruit-tree-v0"]
    assert p["p_exact"] == pytest.approx(2 / 4096)
    assert s["p_exact"] == pytest.approx(0.0210, abs=5e-5)
    assert s["mean_difference"] == pytest.approx(0.1131, abs=5e-5)
    assert p["retention"]["status"] == "pass"
    ev = CPU["groups"]["fruit_tree_d6"]["contrasts"]["fixed_face_balanced_vs_uniform"]["argmax_shifted_interior_retention"]
    assert p["retention"]["mean_relative_change"] == pytest.approx(ev["mean_relative_change"])


def test_clear_benefit_everywhere_supports_the_cross_benchmark_claim():
    r = ba.analyse(fake_gpu(BENEFIT), CPU, PROTO)["modes"]["argmax"]["primary_fb_vs_uniform"]
    assert r["all_three_criteria_met"]


def test_null_gpu_effect_blocks_the_cross_benchmark_claim():
    r = ba.analyse(fake_gpu(), CPU, PROTO)["modes"]["argmax"]["primary_fb_vs_uniform"]
    assert not r["all_three_criteria_met"]


def test_harmful_significant_effect_is_not_called_a_benefit():
    r = ba.analyse(fake_gpu({"minecart-v0": {"fixed_face_balanced": +0.3}}), CPU, PROTO)
    row = r["modes"]["argmax"]["primary_fb_vs_uniform"]["benchmarks"]["minecart-v0"]
    assert row["p_holm3"] < 0.05 and row["mean_difference"] > 0 and not row["criteria_met"]


def test_holm_by_hand_over_exactly_three_benchmarks():
    r = ba.analyse(fake_gpu(BENEFIT), CPU, PROTO)["modes"]["argmax"]["primary_fb_vs_uniform"]["benchmarks"]
    raw = [r[e]["p_exact"] for e in ba.ORDER]
    order = np.argsort(raw)
    running, want = 0.0, [0.0] * 3
    for k, i in enumerate(order):
        running = max(running, min(1.0, (3 - k) * raw[i]))
        want[i] = running
    assert [r[e]["p_holm3"] for e in ba.ORDER] == pytest.approx(want)


def test_invalid_shifted_baseline_is_undemonstrated_and_the_seed_stays_in_regret():
    g = fake_gpu(BENEFIT)
    b = BENCH["minecart-v0"]
    s = str(b["paired_seeds"][3])
    below = (np.asarray(b["reference_point"]) - 1.0)[None, :].repeat(64, 0).tolist()
    g["benchmarks"]["minecart-v0"]["per_arm_seed_records"]["uniform"][s]["returns_by_mode"]["argmax"]["interior_uniform"]["mean_scaled_discounted_returns"] = below
    rep = ba.analyse(g, CPU, PROTO)["modes"]["argmax"]
    row = rep["primary_fb_vs_uniform"]["benchmarks"]["minecart-v0"]
    assert row["retention"]["status"] == "undemonstrated" and int(s) in row["retention"]["failing_seeds"]
    assert row["n_seeds"] == 10 and row["p_holm3"] < 0.05 and not row["criteria_met"]
    assert rep["secondary_fb_vs_dirichlet"]["benchmarks"]["minecart-v0"]["retention"]["status"] == "pass"


@pytest.fixture
def adapter():
    import scripts.evaluate_stage1a_gpu_dev as ev

    keep = ev.compute_shifted_interior_retention, ev.write_json
    import safe_eval

    yield safe_eval, keep
    ev.compute_shifted_interior_retention, ev.write_json = keep


BAD = (-np.ones((4, 3)), -np.ones((4, 3)), np.full((4, 3), 1 / 3), np.zeros(3))


def test_frozen_evaluator_aborts_on_that_case_and_the_adapter_does_not(adapter):
    safe_eval, _ = adapter
    with pytest.raises(ValueError, match="strictly positive"):
        safe_eval._retention(*BAD)
    assert math.isnan(safe_eval.tolerant_retention(*BAD)["shifted_relative_change"])
    with pytest.raises(ValueError):  # unrelated errors must still stop the run
        safe_eval.tolerant_retention(np.ones((4, 3)), np.ones((4, 2)), BAD[2], BAD[3])
    good = (np.ones((4, 3)) * 2, np.ones((4, 3)), BAD[2], BAD[3])
    assert safe_eval.tolerant_retention(*good) == safe_eval._retention(*good)  # valid outputs untouched


def payload_with_contrasts(g, value=0.0):
    for env in ba.GPU_ENVS:
        g["benchmarks"][env]["contrasts"] = {
            f"fixed_face_balanced_vs_{b}": {
                m: {"shifted_interior_retention": {"mean_relative_change": value}} for m in ("argmax", "sampled")
            }
            for b in ("uniform", "dirichlet_sparse")
        }
    return g


def test_adapter_output_is_strict_json_with_seed_identity(adapter, tmp_path):
    safe_eval, _ = adapter
    g = payload_with_contrasts(fake_gpu())
    b = BENCH["minecart-v0"]
    s = str(b["paired_seeds"][3])
    below = (np.asarray(b["reference_point"]) - 1.0)[None, :].repeat(64, 0).tolist()
    g["benchmarks"]["minecart-v0"]["per_arm_seed_records"]["uniform"][s]["returns_by_mode"]["argmax"]["interior_uniform"]["mean_scaled_discounted_returns"] = below
    slot = g["benchmarks"]["minecart-v0"]["contrasts"]["fixed_face_balanced_vs_uniform"]["argmax"]
    slot["shifted_interior_retention"] = {"mean_relative_change": math.nan, "ci95_relative_change": [math.nan, math.nan]}
    out = tmp_path / "x.json"
    safe_eval.strict_write(out, g)
    text = out.read_text()
    assert "NaN" not in text
    got = json.loads(text)
    assert list(got["retention_undemonstrated"]["minecart-v0"]["fixed_face_balanced_vs_uniform"]["argmax"]) == [s]
    assert "sampled" not in got["retention_undemonstrated"]["minecart-v0"]["fixed_face_balanced_vs_uniform"]
    ba.analyse(got, CPU, PROTO)  # adapter output is accepted downstream


def test_adapter_refuses_any_other_non_finite_number(adapter, tmp_path):
    safe_eval, _ = adapter
    g = payload_with_contrasts(fake_gpu())
    g["benchmarks"]["minecart-v0"]["contrasts"]["fixed_face_balanced_vs_uniform"]["argmax"]["other"] = math.nan
    with pytest.raises(ValueError, match="Unexpected non-finite"):
        safe_eval.strict_write(tmp_path / "x.json", g)
    assert not (tmp_path / "x.json").exists()
    assert (tmp_path / "x.json.quarantine").stat().st_size > 0  # hours of evaluation are never thrown away


@pytest.mark.parametrize("bad", ["shape", "nan"])
def test_corrupt_interior_returns_are_fatal_not_undemonstrated(bad):
    g = fake_gpu()
    s = str(BENCH["minecart-v0"]["paired_seeds"][0])
    slot = g["benchmarks"]["minecart-v0"]["per_arm_seed_records"]["uniform"][s]["returns_by_mode"]["argmax"]["interior_uniform"]
    arr = np.asarray(slot["mean_scaled_discounted_returns"])
    slot["mean_scaled_discounted_returns"] = (arr[:5] if bad == "shape" else np.where(arr > -99, np.nan, arr)).tolist()
    with pytest.raises(ValueError, match="Invalid interior returns"):
        ba.analyse(g, CPU, PROTO)


def test_zero_variance_difference_serializes():
    g = fake_gpu({"minecart-v0": {"fixed_face_balanced": -0.3}}, noise=0.0)
    row = ba.analyse(g, CPU, PROTO)
    json.dumps(row, allow_nan=False)
    e = row["modes"]["argmax"]["primary_fb_vs_uniform"]["benchmarks"]["minecart-v0"]["cohens_dz"]
    assert e is None or math.isfinite(e)


def test_unregistered_fruit_tree_seeds_are_refused():
    c = copy.deepcopy(CPU)
    g = c["groups"]["fruit_tree_d6"]
    old = g["seeds"][0]
    g["seeds"][0] = 1
    for arm in ba.ARMS:  # rename the seed consistently, so only the protocol check can notice
        for r in g["runs"][arm]:
            if r["seed"] == old:
                r["seed"] = 1
    with pytest.raises(ValueError, match="differ from the twelve registered"):
        ba.analyse(fake_gpu(), c, PROTO)


def test_pins_match_and_detect_change(monkeypatch):
    ba.verify_pins()
    monkeypatch.setitem(ba.PINNED, "src/evaluation/stats.py", "0" * 64)
    with pytest.raises(ValueError, match="pinned inputs changed"):
        ba.verify_pins()


def test_claims_come_only_from_argmax_with_all_seeds():
    r = ba.analyse(fake_gpu(BENEFIT), CPU, PROTO)
    assert r["adjudicated_development_claims"]["cross_benchmark_benefit_supported"]
    assert "criteria_met" not in json.dumps(r["modes"]["sampled"])
    assert "adjudicate" in r["modes"]["argmax"]["sensitivity_nine_gpu_seeds"]["role"]


def test_claims_follow_the_full_seed_set_when_the_sensitivity_disagrees():
    g = fake_gpu(BENEFIT, noise=0.0)
    recs = g["benchmarks"]["minecart-v0"]["per_arm_seed_records"]["fixed_face_balanced"]
    for m in ("argmax", "sampled"):  # only the pilot seed is harmful, by enough to destroy significance
        recs[str(ba.PILOT["minecart-v0"])]["modes"][m]["non_vertex_face_cap"]["deployed_regret"]["mean_signed_gap"] = 9.0
    r = ba.analyse(g, CPU, PROTO)
    sens = r["modes"]["argmax"]["sensitivity_nine_gpu_seeds"]["primary_fb_vs_uniform"]["benchmarks"]["minecart-v0"]
    assert sens["criteria_met"] and not r["adjudicated_development_claims"]["benefit_supported"]["minecart-v0"]


def test_retention_fail_blocks_benefit():
    g = fake_gpu(BENEFIT)
    b = BENCH["mo-lunar-lander-v3"]
    worse = (np.asarray(b["reference_point"]) + 0.9)[None, :].repeat(64, 0).tolist()
    for s in b["paired_seeds"]:
        g["benchmarks"]["mo-lunar-lander-v3"]["per_arm_seed_records"]["fixed_face_balanced"][str(s)]["returns_by_mode"]["argmax"]["interior_uniform"]["mean_scaled_discounted_returns"] = worse
    row = ba.analyse(g, CPU, PROTO)["modes"]["argmax"]["primary_fb_vs_uniform"]["benchmarks"]["mo-lunar-lander-v3"]
    assert row["retention"]["status"] == "fail" and not row["criteria_met"]


def test_nine_seed_sensitivity_drops_only_the_two_pilot_gpu_seeds():
    r = ba.analyse(fake_gpu(BENEFIT), CPU, PROTO)["modes"]["argmax"]["sensitivity_nine_gpu_seeds"]
    n = {e: r["primary_fb_vs_uniform"]["benchmarks"][e]["n_seeds"] for e in ba.ORDER}
    assert n == {"fruit-tree-v0": 12, "minecart-v0": 9, "mo-lunar-lander-v3": 9}


def test_secondary_never_claims_equivalence():
    rows = ba.analyse(fake_gpu(), CPU, PROTO)["modes"]["argmax"]["secondary_fb_vs_dirichlet"]["benchmarks"]
    assert all(r["direction"] in {"inconclusive", "favors_fixed_face_balanced", "favors_dirichlet_sparse"} for r in rows.values())


@pytest.mark.parametrize("key,value", [("artifact_id", "stage1a_gpu_dev_pilot_v1"), ("protocol_sha256", "0" * 64), ("final_test_steps", 1)])
def test_refuses_pilot_wrong_protocol_or_final_test(key, value):
    g = fake_gpu()
    g[key] = value
    with pytest.raises(ValueError, match="Refusing"):
        ba.analyse(g, CPU, PROTO)


@pytest.mark.parametrize("env", ba.GPU_ENVS)
def test_refuses_a_missing_seed(env):
    g = fake_gpu()
    recs = g["benchmarks"][env]["per_arm_seed_records"]["dirichlet_sparse"]
    recs.pop(next(iter(recs)))
    with pytest.raises(ValueError, match="registered set"):
        ba.analyse(g, CPU, PROTO)


def test_refuses_incomplete_fruit_tree():
    c = copy.deepcopy(CPU)
    c["groups"]["fruit_tree_d6"]["runs"]["uniform"].pop()
    with pytest.raises(ValueError, match="registered seeds"):
        ba.analyse(fake_gpu(), c, PROTO)


def test_seed_order_in_the_json_does_not_change_the_result():
    g = fake_gpu(BENEFIT, noise=0.2)
    h = copy.deepcopy(g)
    for env in ba.GPU_ENVS:
        for arm in ba.ARMS:
            r = h["benchmarks"][env]["per_arm_seed_records"]
            r[arm] = dict(reversed(list(r[arm].items())))
    assert ba.analyse(g, CPU, PROTO) == ba.analyse(h, CPU, PROTO)


def test_report_is_strict_json():
    json.dumps(ba.analyse(fake_gpu(BENEFIT), CPU, PROTO), allow_nan=False)


def test_false_positive_rate_under_the_null_is_controlled():
    hits = 0
    for k in range(60):
        r = ba.analyse(fake_gpu(seed=1000 + k, noise=0.1), CPU, PROTO)["modes"]["argmax"]["primary_fb_vs_uniform"]["benchmarks"]
        hits += any(r[e]["criteria_met"] for e in ba.GPU_ENVS)
    assert hits / 60 <= 0.13  # nominal 5% for two true nulls in either direction, half of them negative


@pytest.mark.parametrize(
    "argv",
    [
        [],
        ["--env", "all", "--device", "cuda", "--out", "x.json"],
        ["--env", "minecart-v0", "--device", "cpu", "--out", "x.json"],
        ["--env", "all", "--device", "cpu", "--out", "x.json", "--protocol", "other.json"],
        ["--env", "all", "--device", "cpu", "--out", "x.json", "--seeds", "20269201"],
        ["--env", "all", "--device", "cpu", "--out", "--anchors"],
    ],
)
def test_only_the_frozen_invocation_is_accepted(adapter, argv):
    with pytest.raises(SystemExit):
        adapter[0].check_invocation(argv)


def test_the_frozen_invocation_passes(adapter):
    adapter[0].check_invocation(["--env", "all", "--device", "cpu", "--out", "x.json"])


def test_boundary_uses_the_same_exact_filter(adapter):
    g = payload_with_contrasts(fake_gpu())
    s = str(BENCH["minecart-v0"]["paired_seeds"][0])
    slot = g["benchmarks"]["minecart-v0"]["per_arm_seed_records"]["uniform"][s]["returns_by_mode"]["argmax"]["interior_uniform"]
    slot["mean_scaled_discounted_returns"] = slot["mean_scaled_discounted_returns"][:5]
    with pytest.raises(ValueError, match="shape"):
        adapter[0]._failing_seeds(g, PROTO)


@pytest.mark.parametrize("ok", [True, False])
def test_cli_binds_the_gpu_file_to_the_receipt_digest(tmp_path, monkeypatch, ok):
    src, out = tmp_path / "gpu.json", tmp_path / "out.json"
    src.write_text(json.dumps(fake_gpu(BENEFIT)))
    digest = ba.sha256(src) if ok else "0" * 64
    monkeypatch.setattr(sys, "argv", ["x", "--gpu", str(src), "--gpu-sha256", digest, "--out", str(out)])
    if ok:
        ba.main()
        assert json.loads(out.read_text())["inputs_sha256"]["gpu_evidence"] == digest
    else:
        with pytest.raises(ValueError, match="receipt"):
            ba.main()
        assert not out.exists()
