#!/usr/bin/env python3
"""Sequential/resumable hei-research dispatcher for Stage-1A GPU anchors and arms.

Enforces the frozen Gate-1B + v1.4 Pre-Arm Stage-1A execution order:
  1. --phase anchors : runs all 21 vertex-specialist anchor recipes (12 Lunar + 9 Minecart,
     or filtered by --env) via hei-research on a pinned backend (never 'auto'),
     skipping runs whose verified 4M-step checkpoint & receipt already exist, and freezes the
     cryptographic anchor manifest when all 21 anchors complete.
  2. --phase arms    : refuses to start unless research/evidence/stage1a_vertex_anchors_frozen_v1.json
     exists and passes full cryptographic verification (manifest_sha256, protocol_sha256, and all
     21 anchor checkpoint SHA-256 hashes on disk); enforces strict per-environment matched-hardware
     pairing across every 3-arm seed triplet, reattaches to active hei-research runs instead of
     relaunching duplicates, and uses a >=21600s wait timeout ceiling.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess  # nosec B404
import sys
import time
import tomllib
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
PROTOCOL_PATH = REPO_ROOT / "configs" / "protocols" / "stage1_simplex_face_exposure_v1.json"
RECIPE_ROOT = REPO_ROOT / "configs" / "recipes" / "stage1a"
ANCHOR_MANIFEST = REPO_ROOT / "research" / "evidence" / "stage1a_vertex_anchors_frozen_v1.json"
HEI_BIN = Path(os.environ.get("HEI_RESEARCH_BIN", str(Path.home() / ".local" / "bin" / "hei-research")))


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _verify_frozen_anchor_manifest(
    path: Path,
    *,
    protocol_path: Path | None = PROTOCOL_PATH,
    check_checkpoints: bool = True,
) -> dict[str, Any]:
    if not path.exists():
        raise RuntimeError(f"Frozen anchor manifest missing ({path}). Complete and freeze all 21 vertex anchors first.")
    data = json.loads(path.read_text(encoding="utf-8"))
    recorded = data.get("manifest_sha256")
    body = {k: v for k, v in data.items() if k != "manifest_sha256"}
    canonical = json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")
    actual = hashlib.sha256(canonical).hexdigest()
    if recorded != actual or int(data.get("total_anchors", 0)) != 21 or int(data.get("final_test_steps", -1)) != 0:
        raise RuntimeError(f"Frozen anchor manifest failed integrity check: {path}")
    if protocol_path is not None and protocol_path.exists():
        expected_proto_sha = _file_sha256(protocol_path)
        if data.get("protocol_sha256") != expected_proto_sha:
            raise RuntimeError(
                f"Frozen anchor manifest protocol_sha256 ({data.get('protocol_sha256')}) does not match "
                f"{protocol_path} ({expected_proto_sha}). Re-run scripts/freeze_stage1a_anchors.py first."
            )
    if check_checkpoints:
        anchors = data.get("anchors") or []
        if len(anchors) != 21:
            raise RuntimeError(f"Frozen anchor manifest expected 21 anchor records, found {len(anchors)}")
        for rec in anchors:
            ckpt_path = REPO_ROOT / str(rec["checkpoint_relpath"])
            if not ckpt_path.is_file() or _file_sha256(ckpt_path) != rec.get("checkpoint_sha256"):
                raise RuntimeError(f"Frozen anchor checkpoint missing or SHA-256 mismatch: {rec.get('tag')}")
    return data


def _runtime_signature(receipt: dict[str, Any]) -> tuple[Any, ...]:
    rt = receipt.get("runtime") or {}
    return (
        receipt.get("queue_backend"),
        rt.get("os"),
        rt.get("hardware"),
        rt.get("device"),
        rt.get("python"),
        rt.get("torch"),
        rt.get("cuda"),
    )


def _is_run_complete(
    kind: str,
    env_id: str,
    tag: str,
    expected_steps: int,
    *,
    expected_seed: int | None = None,
    expected_spec: str | None = None,
    expected_protocol_sha: str | None = None,
    base_root: Path = REPO_ROOT,
) -> bool:
    base = base_root / "artifacts" / "stage1a-gpu" / ("anchors" if kind == "anchor" else "arms") / env_id
    ckpt = base / f"{tag}.pt"
    receipt = base / f"{tag}_receipt.json"
    if not ckpt.exists() or not receipt.exists():
        return False
    try:
        rec = json.loads(receipt.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return False
    if (
        int(rec.get("training_interactions", -1)) != expected_steps
        or int(rec.get("final_test_steps", -1)) != 0
        or _file_sha256(ckpt) != rec.get("checkpoint_sha256")
    ):
        return False
    if rec.get("env_id") != env_id or rec.get("kind") != kind:
        return False
    if expected_seed is not None and int(rec.get("seed", -1)) != expected_seed:
        return False
    if expected_spec is not None and rec.get("spec") != expected_spec:
        return False
    return not (expected_protocol_sha is not None and rec.get("protocol_sha256") != expected_protocol_sha)


def _verify_arm_hardware_parity(
    env_id: str,
    expected_backend: str,
    *,
    expected_protocol_sha: str | None = None,
    base_root: Path = REPO_ROOT,
) -> None:
    """Refuse to launch or resume arms if completed receipts mix backends, protocols, or runtimes."""
    arm_dir = base_root / "artifacts" / "stage1a-gpu" / "arms" / env_id
    if not arm_dir.is_dir():
        return
    signatures: dict[tuple[Any, ...], str] = {}
    for receipt_path in sorted(arm_dir.glob("*_receipt.json")):
        rec = json.loads(receipt_path.read_text(encoding="utf-8"))
        tag = str(rec.get("tag") or receipt_path.stem)
        recorded_backend = rec.get("queue_backend")
        if recorded_backend is not None and recorded_backend != expected_backend:
            raise RuntimeError(
                f"Matched-hardware pairing blocked for {env_id}: existing receipt {tag} ran on "
                f"backend={recorded_backend!r}, refusing to mix with backend={expected_backend!r}."
            )
        if expected_protocol_sha is not None and rec.get("protocol_sha256") != expected_protocol_sha:
            raise RuntimeError(
                f"Protocol mismatch for {tag}: receipt protocol_sha256={rec.get('protocol_sha256')!r} "
                f"!= expected {expected_protocol_sha!r}."
            )
        sig = _runtime_signature(rec)
        signatures.setdefault(sig, tag)
    if len(signatures) > 1:
        details = ", ".join(f"{tag}:{sig}" for sig, tag in signatures.items())
        raise RuntimeError(f"Matched-hardware pairing violated for {env_id}: mixed runtimes detected ({details})")


def _sync_hei_artifacts(payload: dict[str, Any], kind: str, env_id: str, tag: str, *, backend: str) -> None:
    """Copy verified checkpoint_final.pt and receipt.json into mirror dir and stamp queue_backend."""
    art_str = payload.get("artifacts")
    if not art_str:
        run_id = payload.get("id") or payload.get("run_id")
        if run_id:
            art_dir = Path.home() / ".local" / "state" / "hei-research" / "runs" / str(run_id) / "artifacts"
        else:
            return
    else:
        art_dir = Path(str(art_str))
    mirror_dir = REPO_ROOT / "artifacts" / "stage1a-gpu" / ("anchors" if kind == "anchor" else "arms") / env_id
    mirror_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dst = mirror_dir / f"{tag}.pt"
    receipt_dst = mirror_dir / f"{tag}_receipt.json"

    ckpt_src = art_dir / "checkpoint_final.pt"
    receipt_src = art_dir / "receipt.json"
    if not ckpt_dst.exists() and ckpt_src.is_file():
        tmp = mirror_dir / f"{tag}.pt.tmp"
        shutil.copy2(ckpt_src, tmp)
        tmp.replace(ckpt_dst)
    if not receipt_dst.exists() and receipt_src.is_file():
        rec = json.loads(receipt_src.read_text(encoding="utf-8"))
        rec["mirror_checkpoint"] = str(ckpt_dst.relative_to(REPO_ROOT))
        rec["queue_backend"] = backend
        tmp_rec = mirror_dir / f"{tag}_receipt.json.tmp"
        tmp_rec.write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
        tmp_rec.replace(receipt_dst)
    elif receipt_dst.exists():
        # Local runs write receipt_dst directly from run_stage1a_gpu_job.py; stamp queue_backend atomically.
        rec = json.loads(receipt_dst.read_text(encoding="utf-8"))
        if rec.get("queue_backend") != backend:
            rec["queue_backend"] = backend
            tmp_rec = mirror_dir / f"{tag}_receipt.json.tmp"
            tmp_rec.write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
            tmp_rec.replace(receipt_dst)


def _hei_prefix(agent: str | None) -> list[str]:
    cmd = [str(HEI_BIN)]
    if agent:
        cmd.extend(["--agent", agent])
    cmd.append("--json")
    return cmd


def _find_active_hei_job(recipe_name: str, agent: str | None) -> dict[str, Any] | None:
    proc = subprocess.run(  # nosec B603
        [*_hei_prefix(agent), "jobs", "--active"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0 or not proc.stdout.strip():
        return None
    try:
        jobs = json.loads(proc.stdout.strip().splitlines()[-1])
    except json.JSONDecodeError:
        return None
    if not isinstance(jobs, list):
        return None
    for job in jobs:
        if isinstance(job, dict) and job.get("name") == recipe_name:
            return job
    return None


def _run_hei_recipe(
    recipe: Path,
    backend: str,
    allow_remote: bool,
    wait_timeout: int,
    *,
    agent: str | None = None,
) -> dict[str, Any]:
    recipe_spec = tomllib.loads(recipe.read_text(encoding="utf-8"))["experiment"]
    recipe_name = str(recipe_spec["name"])

    # Reattach to an already-active hei-research job for this recipe instead of launching a duplicate.
    active = _find_active_hei_job(recipe_name, agent)
    if active is not None:
        run_id = str(active.get("id") or "")
        print(f"Reattaching to live hei-research job {run_id} for {recipe_name}...", flush=True)
        payload = active
    else:
        cmd = [*_hei_prefix(agent), "run", "--backend", backend]
        if allow_remote:
            cmd.append("--allow-remote")
        cmd.append(str(recipe))
        proc = subprocess.run(cmd, cwd=REPO_ROOT, capture_output=True, text=True, check=False)  # nosec B603
        if proc.returncode != 0:
            raise RuntimeError(
                f"hei-research run failed for {recipe.name}: {proc.stderr.strip() or proc.stdout.strip()}"
            )
        payload = json.loads(proc.stdout.strip().splitlines()[-1])

    run_id = str(payload.get("id") or payload.get("run_id") or "")
    status = str(payload.get("state") or payload.get("status") or "").lower()
    if run_id and status not in {"completed", "succeeded", "done", "ok"}:
        wait_cmd = [*_hei_prefix(agent), "wait", "--timeout", str(wait_timeout), run_id]
        wproc = subprocess.run(wait_cmd, cwd=REPO_ROOT, capture_output=True, text=True, check=False)  # nosec B603
        if wproc.returncode != 0:
            raise RuntimeError(f"hei-research wait failed for {run_id}: {wproc.stderr.strip() or wproc.stdout.strip()}")
        payload = json.loads(wproc.stdout.strip().splitlines()[-1])
        final_state = str(payload.get("state") or payload.get("status") or "").lower()
        if final_state not in {"completed", "succeeded", "done", "ok"}:
            raise RuntimeError(f"hei-research run {run_id} ended in non-completed state: {payload}")
    return payload


def build_queue(protocol: dict[str, Any], phase: str, env_filter: str) -> list[dict[str, Any]]:
    benchmarks = {b["env_id"]: b for b in protocol["benchmarks"]}
    env_order = ["mo-lunar-lander-v3", "minecart-v0"] if env_filter == "all" else [env_filter]
    items: list[dict[str, Any]] = []

    for env_id in env_order:
        bench = benchmarks[env_id]
        short_env = "minecart" if env_id == "minecart-v0" else "lunar"
        expected_steps = int(bench["training_interactions"])
        if phase == "anchors":
            for v in range(int(bench["anchor_spec"]["vertices"])):
                for seed in bench["anchor_spec"]["anchor_seeds"]:
                    name = f"stage1a-{short_env}-anchor-v{v}-s{seed}"
                    items.append(
                        {
                            "kind": "anchor",
                            "env_id": env_id,
                            "seed": int(seed),
                            "spec": f"vertex={v}",
                            "tag": f"{env_id}_anchor_vertex{v}_seed{seed}",
                            "recipe": RECIPE_ROOT / "anchors" / f"{name}.toml",
                            "expected_steps": expected_steps,
                        }
                    )
        else:
            # Strict paired-seed ordering: keep all arms for a given seed adjacent on the same backend.
            for seed in bench["paired_seeds"]:
                for arm in bench["arms_included"]:
                    name = f"stage1a-{short_env}-{arm.replace('_', '-')}-s{seed}"
                    items.append(
                        {
                            "kind": "arm",
                            "env_id": env_id,
                            "seed": int(seed),
                            "spec": str(arm),
                            "tag": f"{env_id}_arm_{arm}_seed{seed}",
                            "recipe": RECIPE_ROOT / "arms" / short_env / f"{name}.toml",
                            "expected_steps": expected_steps,
                        }
                    )
    return items


def _validate_launch_options(args: argparse.Namespace, protocol: dict[str, Any], queue: list[dict[str, Any]]) -> None:
    if args.phase == "arms" and args.env == "all" and not args.dry_run:
        raise RuntimeError(
            "Pass an explicit --env (mo-lunar-lander-v3 or minecart-v0) for --phase arms so each environment "
            "stays pinned to its single matched hardware backend."
        )
    if args.backend in {"kaggle", "colab"} and any(item["env_id"] == "mo-lunar-lander-v3" for item in queue):
        raise RuntimeError("mo-lunar-lander-v3 requires local Box2D/mo-gymnasium execution; use --backend local.")
    if args.backend == "kaggle" and not args.dry_run:
        if args.wait_timeout < 18000:
            raise RuntimeError(
                f"Kaggle --wait-timeout={args.wait_timeout}s is too low (<18000s for 14400s run + queue delay)."
            )
        for item in queue:
            spec = tomllib.loads(item["recipe"].read_text(encoding="utf-8"))["experiment"]
            if not str(spec.get("script", "")).endswith("run_stage1a_minecart_kaggle.py"):
                raise RuntimeError(
                    f"Recipe {item['recipe'].name} points to {spec.get('script')!r}; Kaggle runs require "
                    "scripts/run_stage1a_minecart_kaggle.py."
                )
    if args.phase == "arms" and args.max_runs > 0 and not args.allow_partial_triplet:
        benchmarks = {b["env_id"]: b for b in protocol["benchmarks"]}
        env_ids = sorted({item["env_id"] for item in queue})
        for env_id in env_ids:
            n_arms = len(benchmarks[env_id]["arms_included"])
            if args.max_runs % n_arms != 0:
                raise RuntimeError(
                    f"--max-runs={args.max_runs} would split a {n_arms}-arm paired seed triplet for {env_id}. "
                    f"Use a multiple of {n_arms} (or pass --allow-partial-triplet explicitly)."
                )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=["anchors", "arms"], required=True)
    parser.add_argument("--env", choices=["all", "mo-lunar-lander-v3", "minecart-v0"], default="all")
    parser.add_argument("--backend", choices=["local", "kaggle", "colab"], default="local")
    parser.add_argument("--allow-remote", action="store_true")
    parser.add_argument("--max-runs", type=int, default=0, help="Optional cap on runs executed in this invocation.")
    parser.add_argument(
        "--allow-partial-triplet",
        action="store_true",
        help="Allow --max-runs that is not a multiple of the 3 paired arms (not recommended).",
    )
    parser.add_argument("--wait-timeout", type=int, default=21600)
    parser.add_argument("--agent", default=os.environ.get("HEI_AGENT", ""))
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    protocol = json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))
    if not protocol.get("execution_authorized"):
        raise SystemExit("Protocol execution_authorized is False.")
    protocol_sha = _file_sha256(PROTOCOL_PATH)

    if args.phase == "arms":
        _verify_frozen_anchor_manifest(ANCHOR_MANIFEST, protocol_path=PROTOCOL_PATH, check_checkpoints=True)

    queue = build_queue(protocol, args.phase, args.env)
    _validate_launch_options(args, protocol, queue)

    if args.phase == "arms":
        for env_id in sorted({item["env_id"] for item in queue}):
            _verify_arm_hardware_parity(env_id, args.backend, expected_protocol_sha=protocol_sha)

    pending = [
        item
        for item in queue
        if not _is_run_complete(
            item["kind"],
            item["env_id"],
            item["tag"],
            item["expected_steps"],
            expected_seed=int(item["seed"]),
            expected_spec=str(item["spec"]),
            expected_protocol_sha=protocol_sha if args.phase == "arms" else None,
        )
    ]
    print(
        f"Stage-1A GPU queue (phase={args.phase}, env={args.env}, backend={args.backend}): "
        f"{len(queue) - len(pending)}/{len(queue)} complete, {len(pending)} pending.",
        flush=True,
    )
    if args.dry_run:
        for idx, item in enumerate(pending, start=1):
            print(f"  [{idx}/{len(pending)}] {item['tag']} -> {item['recipe'].relative_to(REPO_ROOT)}")
        return

    if not HEI_BIN.exists():
        raise SystemExit(f"hei-research binary not found at {HEI_BIN}")

    agent = str(args.agent).strip() or None

    # Mandatory pre-launch doctor & quota check.
    for sub in ("doctor", "quota"):
        res = subprocess.run(  # nosec B603
            [*_hei_prefix(agent), sub], cwd=REPO_ROOT, capture_output=True, text=True, check=True
        )
        print(f"[hei-research {sub}] {res.stdout.strip()}", flush=True)

    executed = 0
    for idx, item in enumerate(pending, start=1):
        if args.max_runs > 0 and executed >= args.max_runs:
            print(f"Reached --max-runs={args.max_runs}; stopping cleanly.", flush=True)
            break
        t0 = time.monotonic()
        print(f"[{idx}/{len(pending)}] Launching {item['tag']} via hei-research ({args.backend})...", flush=True)
        payload = _run_hei_recipe(
            item["recipe"],
            args.backend,
            args.allow_remote,
            args.wait_timeout,
            agent=agent,
        )
        _sync_hei_artifacts(payload, item["kind"], item["env_id"], item["tag"], backend=args.backend)
        wall = time.monotonic() - t0
        if not _is_run_complete(
            item["kind"],
            item["env_id"],
            item["tag"],
            item["expected_steps"],
            expected_seed=int(item["seed"]),
            expected_spec=str(item["spec"]),
            expected_protocol_sha=protocol_sha if args.phase == "arms" else None,
        ):
            raise RuntimeError(
                f"Run {item['tag']} returned from hei-research ({payload}) but verified checkpoint/receipt is missing!"
            )
        if args.phase == "arms":
            _verify_arm_hardware_parity(item["env_id"], args.backend, expected_protocol_sha=protocol_sha)
        executed += 1
        print(f"[{idx}/{len(pending)}] Verified {item['tag']} in {wall / 60.0:.1f} min.", flush=True)

    if args.phase == "anchors":
        freeze_cmd = [sys.executable, str(REPO_ROOT / "scripts" / "freeze_stage1a_anchors.py"), "--allow-partial"]
        subprocess.run(freeze_cmd, cwd=REPO_ROOT, check=True)  # nosec B603
        all_anchors = build_queue(protocol, "anchors", "all")
        if all(
            _is_run_complete(
                i["kind"],
                i["env_id"],
                i["tag"],
                i["expected_steps"],
                expected_seed=int(i["seed"]),
                expected_spec=str(i["spec"]),
            )
            for i in all_anchors
        ):
            subprocess.run(  # nosec B603
                [sys.executable, str(REPO_ROOT / "scripts" / "freeze_stage1a_anchors.py")],
                cwd=REPO_ROOT,
                check=True,
            )


if __name__ == "__main__":
    main()
