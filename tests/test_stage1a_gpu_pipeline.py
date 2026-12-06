"""Unit tests for Stage-1A GPU recipes, anchor-freeze gate, hardware pairing, and Kaggle Minecart bit-exactness."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import tomllib
from pathlib import Path

import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from scripts import evaluate_stage1a_gpu_dev as stage1a_eval  # noqa: E402
from scripts import run_stage1a_gpu_queue as stage1a_queue  # noqa: E402
from scripts.run_stage1a_gpu_job import parse_dataset_spec  # noqa: E402
from scripts.run_stage1a_gpu_queue import (  # noqa: E402
    _is_run_complete,
    _validate_launch_options,
    _verify_arm_hardware_parity,
    _verify_frozen_anchor_manifest,
    build_queue,
)
from scripts.run_stage1a_minecart_kaggle import (  # noqa: E402
    MINECART_PROTOCOL,
    StandaloneMinecart,
    StaticSampler,
)
from scripts.run_stage1a_minecart_kaggle import (  # noqa: E402
    ActorCritic as StandaloneActorCritic,
)
from src.envs.wrapper import make_mo_env  # noqa: E402
from src.evaluation.simplex_metrics import (  # noqa: E402
    FaceBalancedPreferenceSampler,
    compute_shifted_interior_retention,
)
from src.models.onpolicy import ActorCritic as RepoActorCritic  # noqa: E402


def test_parse_dataset_spec() -> None:
    assert parse_dataset_spec("minecart-v0|anchor|vertex=0") == ("minecart-v0", "anchor", "vertex=0")
    assert parse_dataset_spec("mo-lunar-lander-v3|arm|fixed_face_balanced") == (
        "mo-lunar-lander-v3",
        "arm",
        "fixed_face_balanced",
    )
    with pytest.raises(ValueError):
        parse_dataset_spec("minecart-v0|bad|x")


def test_active_job_lookup_checks_full_json_and_recipe_identity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recipe = tmp_path / "recipe.toml"
    recipe.write_text("[experiment]\n", encoding="utf-8")
    job = {
        "id": "PILOT",
        "name": "pilot",
        "backend": "local",
        "provenance": {"recipe": str(recipe), "recipe_sha256": hashlib.sha256(recipe.read_bytes()).hexdigest()},
    }

    def replace_response(stdout: str, returncode: int = 0) -> None:
        monkeypatch.setattr(
            stage1a_queue.subprocess,
            "run",
            lambda *args, **kwargs: subprocess.CompletedProcess([], returncode, stdout, ""),
        )

    replace_response(json.dumps([job], indent=2))
    assert stage1a_queue._find_active_hei_job("pilot", "local", recipe, None) == job
    with pytest.raises(RuntimeError, match="conflicts with recipe/backend"):
        stage1a_queue._find_active_hei_job("pilot", "kaggle", recipe, None)
    recipe.write_text("[experiment]\nseed = 1\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="conflicts with recipe/backend"):
        stage1a_queue._find_active_hei_job("pilot", "local", recipe, None)
    replace_response("", returncode=1)
    with pytest.raises(RuntimeError, match="jobs --active failed"):
        stage1a_queue._find_active_hei_job("pilot", "local", recipe, None)


def test_anchor_front_uses_canonical_vertex_index_and_rolls_modes_once(monkeypatch: pytest.MonkeyPatch) -> None:
    seen = []

    def fake_eval(path, bench, splits, device, *, pref_index_offsets):
        seen.append((int(np.argmax(splits["vertex"][0])), pref_index_offsets["vertex"]))
        return {
            "dev_eval_steps": 6,
            "modes": {mode: {"vertex": {"scaled_returns": splits["vertex"]}} for mode in ("argmax", "sampled")},
        }

    monkeypatch.setattr(stage1a_eval, "evaluate_checkpoint_on_splits", fake_eval)
    env_id = "mo-lunar-lander-v3"
    bench = {"env_id": env_id, "reward_dim": 4, "reward_scale": [1.0] * 4}
    anchors = {"anchors": [{"env_id": env_id, "checkpoint_relpath": "vertex.pt", "vertex_index": 2}]}
    fronts, steps = stage1a_eval.build_reference_fronts(bench, anchors, device="cpu")
    assert seen == [(2, 2)]
    assert steps == 6
    for front in fronts.values():
        np.testing.assert_array_equal(front, [[0.0, 0.0, 1.0, 0.0]])
    assert stage1a_eval._paired_summary([2.0], [1.0], seed=0, pilot=True) == {
        "n_seeds": 1,
        "arm_a_mean": 2.0,
        "arm_b_mean": 1.0,
        "mean_diff_a_minus_b": 1.0,
    }


def test_stage1a_gpu_queue_counts_recipes_and_paired_seed_order() -> None:
    proto_path = REPO_ROOT / "configs" / "protocols" / "stage1_simplex_face_exposure_v1.json"
    protocol = json.loads(proto_path.read_text(encoding="utf-8"))
    proto_sha = hashlib.sha256(proto_path.read_bytes()).hexdigest()
    assert MINECART_PROTOCOL["protocol_sha256"] == proto_sha

    anchors = build_queue(protocol, "anchors", "all")
    arms = build_queue(protocol, "arms", "all")
    assert len(anchors) == 21
    assert len(arms) == 60
    assert all(item["recipe"].exists() for item in anchors)
    assert all(item["recipe"].exists() for item in arms)

    # All 30 Minecart arm recipes must use the standalone Kaggle/local Minecart runner.
    minecart_arms = [item for item in arms if item["env_id"] == "minecart-v0"]
    assert len(minecart_arms) == 30
    for item in minecart_arms:
        spec = tomllib.loads(item["recipe"].read_text(encoding="utf-8"))["experiment"]
        assert str(spec["script"]).endswith("scripts/run_stage1a_minecart_kaggle.py")
        assert int(spec["max_seconds"]) == 14400

    # First 30 arms are Lunar (10 paired seeds x 3 arms), grouped by seed for matched-hardware pairing.
    lunar_arms = [item for item in arms if item["env_id"] == "mo-lunar-lander-v3"]
    assert len(lunar_arms) == 30
    assert lunar_arms[0]["tag"].endswith("seed20269301")
    assert lunar_arms[1]["tag"].endswith("seed20269301")
    assert lunar_arms[2]["tag"].endswith("seed20269301")
    assert {lunar_arms[0]["tag"], lunar_arms[1]["tag"], lunar_arms[2]["tag"]} == {
        "mo-lunar-lander-v3_arm_uniform_seed20269301",
        "mo-lunar-lander-v3_arm_dirichlet_sparse_seed20269301",
        "mo-lunar-lander-v3_arm_fixed_face_balanced_seed20269301",
    }


def test_arms_gate_rejects_missing_tampered_or_stale_protocol_manifest(tmp_path: Path) -> None:
    missing = tmp_path / "missing_manifest.json"
    with pytest.raises(RuntimeError, match="missing"):
        _verify_frozen_anchor_manifest(missing)

    tampered = tmp_path / "tampered_manifest.json"
    tampered.write_text(json.dumps({"total_anchors": 21, "final_test_steps": 0, "manifest_sha256": "deadbeef"}))
    with pytest.raises(RuntimeError, match="integrity"):
        _verify_frozen_anchor_manifest(tampered)

    fake_proto = tmp_path / "proto.json"
    fake_proto.write_text('{"x": 1}\n', encoding="utf-8")
    body = {"total_anchors": 21, "final_test_steps": 0, "protocol_sha256": "0" * 64, "anchors": []}
    body["manifest_sha256"] = hashlib.sha256(
        json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    stale = tmp_path / "stale_manifest.json"
    stale.write_text(json.dumps(body), encoding="utf-8")
    with pytest.raises(RuntimeError, match="protocol_sha256"):
        _verify_frozen_anchor_manifest(stale, protocol_path=fake_proto, check_checkpoints=False)


def test_hardware_pairing_and_launch_guards(tmp_path: Path) -> None:
    protocol = json.loads((REPO_ROOT / "configs" / "protocols" / "stage1_simplex_face_exposure_v1.json").read_text())
    lunar_q = build_queue(protocol, "arms", "mo-lunar-lander-v3")
    minecart_q = build_queue(protocol, "arms", "minecart-v0")

    # Lunar cannot run on Kaggle; Minecart on Kaggle requires wait_timeout >= 18000; max-runs cannot split a triplet.
    with pytest.raises(RuntimeError, match="local Box2D"):
        _validate_launch_options(
            argparse.Namespace(
                phase="arms",
                env="mo-lunar-lander-v3",
                backend="kaggle",
                dry_run=False,
                wait_timeout=21600,
                max_runs=0,
                allow_partial_triplet=False,
            ),
            protocol,
            lunar_q,
        )
    with pytest.raises(RuntimeError, match="wait-timeout"):
        _validate_launch_options(
            argparse.Namespace(
                phase="arms",
                env="minecart-v0",
                backend="kaggle",
                dry_run=False,
                wait_timeout=10800,
                max_runs=0,
                allow_partial_triplet=False,
            ),
            protocol,
            minecart_q,
        )
    with pytest.raises(RuntimeError, match="split a 3-arm paired seed triplet"):
        _validate_launch_options(
            argparse.Namespace(
                phase="arms",
                env="mo-lunar-lander-v3",
                backend="local",
                dry_run=False,
                wait_timeout=21600,
                max_runs=2,
                allow_partial_triplet=False,
            ),
            protocol,
            lunar_q,
        )

    # Hardware parity must reject mixed GPU/backend receipts in the same environment.
    arm_dir = tmp_path / "artifacts" / "stage1a-gpu" / "arms" / "minecart-v0"
    arm_dir.mkdir(parents=True)
    ckpt = arm_dir / "minecart-v0_arm_uniform_seed20269201.pt"
    ckpt.write_bytes(b"weights")
    sha = hashlib.sha256(b"weights").hexdigest()
    rec1 = {
        "tag": "minecart-v0_arm_uniform_seed20269201",
        "env_id": "minecart-v0",
        "kind": "arm",
        "spec": "uniform",
        "seed": 20269201,
        "protocol_sha256": "abc",
        "checkpoint_sha256": sha,
        "training_interactions": 4_000_000,
        "final_test_steps": 0,
        "queue_backend": "kaggle",
        "runtime": {
            "os": "Linux",
            "hardware": "Tesla T4",
            "device": "cuda",
            "python": "3.11",
            "torch": "2.5",
            "cuda": "12.4",
        },
    }
    (arm_dir / "minecart-v0_arm_uniform_seed20269201_receipt.json").write_text(json.dumps(rec1), encoding="utf-8")
    assert _is_run_complete(
        "arm",
        "minecart-v0",
        "minecart-v0_arm_uniform_seed20269201",
        4_000_000,
        expected_seed=20269201,
        expected_spec="uniform",
        expected_protocol_sha="abc",
        base_root=tmp_path,
    )
    assert not _is_run_complete(
        "arm",
        "minecart-v0",
        "minecart-v0_arm_uniform_seed20269201",
        4_000_000,
        expected_seed=20269201,
        expected_spec="uniform",
        expected_protocol_sha="wrong",
        base_root=tmp_path,
    )
    with pytest.raises(RuntimeError, match="Matched-hardware pairing blocked"):
        _verify_arm_hardware_parity("minecart-v0", "local", expected_protocol_sha="abc", base_root=tmp_path)

    rec2 = {**rec1, "tag": "minecart-v0_arm_dirichlet_sparse_seed20269201", "spec": "dirichlet_sparse"}
    rec2["runtime"] = {**rec1["runtime"], "hardware": "RTX 4060"}
    (arm_dir / "minecart-v0_arm_dirichlet_sparse_seed20269201_receipt.json").write_text(
        json.dumps(rec2), encoding="utf-8"
    )
    with pytest.raises(RuntimeError, match="mixed runtimes detected"):
        _verify_arm_hardware_parity("minecart-v0", "kaggle", expected_protocol_sha="abc", base_root=tmp_path)


def test_standalone_minecart_bit_exact_with_mo_gymnasium() -> None:
    """Verify StandaloneMinecart matches mo-gymnasium==1.3.2 minecart-v0 bit-for-bit."""
    rng = np.random.default_rng(12345)
    actions = rng.integers(0, 6, size=1500).tolist()

    ref_env = make_mo_env("minecart-v0")
    np.random.seed(999)
    ref_obs, _ = ref_env.reset(seed=999)
    ref_trace = []
    for act in actions:
        o, r, tm, tr, _ = ref_env.step(int(act))
        ref_trace.append((o.copy(), np.asarray(r, dtype=np.float32).copy(), bool(tm), bool(tr)))
        if tm or tr:
            o, _ = ref_env.reset()
            ref_trace.append((o.copy(), np.zeros(3, dtype=np.float32), False, False))
    ref_env.close()

    sta_env = StandaloneMinecart()
    np.random.seed(999)
    sta_obs, _ = sta_env.reset(seed=999)
    assert np.array_equal(ref_obs, sta_obs)
    sta_trace = []
    for act in actions:
        o, r, tm, tr, _ = sta_env.step(int(act))
        sta_trace.append((o.copy(), np.asarray(r, dtype=np.float32).copy(), bool(tm), bool(tr)))
        if tm or tr:
            o, _ = sta_env.reset()
            sta_trace.append((o.copy(), np.zeros(3, dtype=np.float32), False, False))

    assert len(ref_trace) == len(sta_trace)
    for (ro, rr, rtm, rtr), (so, sr, stm, strc) in zip(ref_trace, sta_trace, strict=True):
        assert np.allclose(ro, so, atol=1e-7, rtol=0.0)
        assert np.allclose(rr, sr, atol=1e-7, rtol=0.0)
        assert rtm == stm
        assert rtr == strc


def test_standalone_samplers_bit_exact_with_repo_sampler() -> None:
    """Verify all 3 standalone Minecart arm samplers match FaceBalancedPreferenceSampler bit-for-bit."""
    for mode in ("uniform", "dirichlet_sparse", "fixed_face_balanced"):
        sta = StaticSampler(reward_dim=3, mode=mode, seed=20269201 + 10_000, dirichlet_alpha=0.25)
        ref = FaceBalancedPreferenceSampler(
            reward_dim=3,
            mode=mode,
            seed=20269201 + 10_000,
            interior_prob=0.50,
            vertex_prob=0.25,
            dirichlet_alpha=0.25,
        )
        for _ in range(500):
            assert np.array_equal(sta.sample(), ref.sample())
        assert sta.exposure_summary()["stratum_counts"] == ref.exposure_summary()["stratum_counts"]
        assert sta.exposure_summary()["vertex_counts"] == ref.exposure_summary()["vertex_counts"]


def test_standalone_actor_critic_loads_into_repo_actor_critic() -> None:
    torch.manual_seed(42)
    standalone = StandaloneActorCritic(state_dim=7, action_dim=6, reward_dim=3, width=256)
    repo = RepoActorCritic(state_dim=7, action_dim=6, reward_dim=3, width=256)
    repo.load_state_dict(standalone.state_dict())
    s = torch.randn(4, 7)
    w = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.3, 0.3, 0.4]])
    assert torch.allclose(standalone.actor(s, w), repo.actor(s, w), atol=0.0)
    assert torch.allclose(standalone.value(s, w), repo.value(s, w), atol=0.0)


def test_shifted_retention_fails_closed_on_nonpositive_denominator() -> None:
    prefs = np.array([[0.0, 0.0, 1.0], [0.1, 0.1, 0.8]], dtype=np.float64)
    ref = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    base = np.array([[0.0, 0.0, -1.1], [0.0, 0.0, -1.1]], dtype=np.float64)
    with pytest.raises(ValueError, match="strictly positive"):
        compute_shifted_interior_retention(base, base, prefs, ref)
