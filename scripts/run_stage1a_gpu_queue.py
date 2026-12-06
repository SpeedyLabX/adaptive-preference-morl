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
    if protocol_path is not None:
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
        seen_ids: set[tuple[str, int, int]] = set()
        for rec in anchors:
            ident = (str(rec.get("env_id")), int(rec.get("vertex_index", -1)), int(rec.get("seed", -1)))
            if ident in seen_ids:
                raise RuntimeError(f"Duplicate anchor identity in manifest: {ident}")
            seen_ids.add(ident)
            ckpt_path = REPO_ROOT / str(rec["checkpoint_relpath"])
            if not ckpt_path.is_file() or _file_sha256(ckpt_path) != rec.get("checkpoint_sha256"):
                raise RuntimeError(f"Frozen anchor checkpoint missing or SHA-256 mismatch: {rec.get('tag')}")
        if protocol_path is not None:
            proto = json.loads(protocol_path.read_text(encoding="utf-8"))
            expected_ids: set[tuple[str, int, int]] = set()
            for bench in proto.get("benchmarks", []):
                if bench.get("env_id") in {"minecart-v0", "mo-lunar-lander-v3"}:
                    for v in range(int(bench["anchor_spec"]["vertices"])):
                        for s in bench["anchor_spec"]["anchor_seeds"]:
                            expected_ids.add((str(bench["env_id"]), v, int(s)))
            if seen_ids != expected_ids:
                raise RuntimeError(
                    f"Frozen anchor manifest identities do not match protocol: "
                    f"missing={sorted(expected_ids - seen_ids)[:3]}, extra={sorted(seen_ids - expected_ids)[:3]}"
                )
    return data


def _runtime_signature(receipt: dict[str, Any]) -> tuple[Any, ...]:
    backend = receipt.get("queue_backend")
    if backend not in ("local", "kaggle", "colab"):
        raise RuntimeError(f"Receipt {receipt.get('tag')} is missing a valid queue_backend")
    rt = receipt.get("runtime")
    if not isinstance(rt, dict):
        raise RuntimeError(f"Receipt {receipt.get('tag')} is missing runtime metadata")
    required = ("os", "hardware", "device", "python", "torch")
    missing = [k for k in required if not isinstance(rt.get(k), str) or not str(rt.get(k)).strip()]
    if str(rt.get("device", "")).split(":")[0] == "cuda" and (
        not isinstance(rt.get("cuda"), str) or not str(rt.get("cuda")).strip()
    ):
        missing.append("cuda")
    if missing:
        raise RuntimeError(f"Receipt {receipt.get('tag')} is missing required runtime fields: {missing}")
    return (
        backend,
        rt["os"],
        rt["hardware"],
        rt["device"],
        rt["python"],
        rt["torch"],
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
    expected_backend: str | None = None,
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
    if expected_protocol_sha is not None and rec.get("protocol_sha256") != expected_protocol_sha:
        return False
    if expected_backend is not None:
        if rec.get("queue_backend") != expected_backend:
            return False
        _runtime_signature(rec)
    return True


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
        if recorded_backend != expected_backend:
            raise RuntimeError(
                f"Matched-hardware pairing blocked for {env_id}: existing receipt {tag} has "
                f"queue_backend={recorded_backend!r}, refusing to mix with backend={expected_backend!r}."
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
    """Copy verified checkpoint_final.pt and receipt.json into mirror dir and stamp verified queue_backend."""
    actual_backend = payload.get("backend")
    if actual_backend != backend:
        raise RuntimeError(
            f"hei-research returned backend={actual_backend!r} for {tag}, expected {backend!r}; refusing to sync."
        )
    art_str = payload.get("artifacts")
    run_id = payload.get("id")
    if not art_str or not run_id or payload.get("state") != "completed":
        raise RuntimeError(f"Missing completed hei-research artifact provenance for {tag}")
    art_dir = Path(str(art_str))
    mirror_dir = REPO_ROOT / "artifacts" / "stage1a-gpu" / ("anchors" if kind == "anchor" else "arms") / env_id
    mirror_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dst = mirror_dir / f"{tag}.pt"
    receipt_dst = mirror_dir / f"{tag}_receipt.json"

    ckpt_src = art_dir / "checkpoint_final.pt"
    receipt_src = art_dir / "receipt.json"
    existing = json.loads(receipt_dst.read_text(encoding="utf-8")) if receipt_dst.is_file() else {}
    if existing.get("queue_backend") not in (None, backend):
        raise RuntimeError(f"Conflicting queue_backend in existing receipt for {tag}")
    if receipt_src.is_file():
        rec = json.loads(receipt_src.read_text(encoding="utf-8"))
    elif backend == "local" and existing:
        # Older local jobs emitted the receipt only in the repository mirror.
        rec = existing.copy()
    else:
        raise RuntimeError(f"hei-research receipt missing for {tag}")
    if (
        rec.get("hei_run_id") != run_id
        or rec.get("tag") != tag
        or rec.get("queue_backend") not in (None, backend)
        or not ckpt_src.is_file()
        or _file_sha256(ckpt_src) != rec.get("checkpoint_sha256")
    ):
        raise RuntimeError(f"hei-research receipt or checkpoint provenance mismatch for {tag}")
    rec["mirror_checkpoint"] = str(ckpt_dst.relative_to(REPO_ROOT))
    rec["queue_backend"] = backend
    if kind == "arm":
        _runtime_signature(rec)
    if not ckpt_dst.is_file() or _file_sha256(ckpt_dst) != rec["checkpoint_sha256"]:
        tmp = mirror_dir / f"{tag}.pt.tmp"
        shutil.copy2(ckpt_src, tmp)
        tmp.replace(ckpt_dst)
    if rec != existing:
        tmp_rec = mirror_dir / f"{tag}_receipt.json.tmp"
        tmp_rec.write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
        tmp_rec.replace(receipt_dst)


def _hei_prefix(agent: str | None) -> list[str]:
    cmd = [str(HEI_BIN)]
    if agent:
        cmd.extend(["--agent", agent])
    cmd.append("--json")
    return cmd


def _hei_json(agent: str | None, *args: str) -> Any:
    proc = subprocess.run(  # nosec B603
        [*_hei_prefix(agent), *args], cwd=REPO_ROOT, capture_output=True, text=True, check=False
    )
    if proc.returncode != 0:
        raise RuntimeError(f"hei-research {' '.join(args)} failed: {proc.stderr.strip() or proc.stdout.strip()}")
    try:
        return json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"Invalid JSON from hei-research {' '.join(args)}") from exc


def _find_active_hei_job(
    recipe_name: str,
    expected_backend: str,
    expected_recipe_path: Path,
    agent: str | None,
) -> dict[str, Any] | None:
    jobs = _hei_json(agent, "jobs", "--active")
    if not isinstance(jobs, list) or any(not isinstance(job, dict) for job in jobs):
        raise RuntimeError("Unexpected active jobs response from hei-research")
    matches = [job for job in jobs if job.get("name") == recipe_name]
    if not matches:
        return None
    if len(matches) != 1:
        raise RuntimeError(f"Multiple active hei-research jobs for {recipe_name}")
    job = matches[0]
    prov = job.get("provenance") or {}
    if (
        not job.get("id")
        or job.get("backend") != expected_backend
        or prov.get("recipe") != str(expected_recipe_path.resolve())
        or prov.get("recipe_sha256") != _file_sha256(expected_recipe_path)
    ):
        raise RuntimeError(f"Active hei-research job {job.get('id')} conflicts with recipe/backend for {recipe_name}")
    return job


def _recover_local_arm_receipts(queue: list[dict[str, Any]], agent: str | None) -> None:
    """Reconcile unstamped local mirrors with their completed hei-research jobs."""
    for item in queue:
        env_id, tag = item["env_id"], item["tag"]
        path = REPO_ROOT / "artifacts" / "stage1a-gpu" / "arms" / env_id / f"{tag}_receipt.json"
        if not path.is_file():
            continue
        rec = json.loads(path.read_text(encoding="utf-8"))
        if rec.get("queue_backend") is None and rec.get("hei_run_id"):
            payload = _hei_json(agent, "status", str(rec["hei_run_id"]))
            _sync_hei_artifacts(payload, "arm", env_id, tag, backend="local")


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

    # Reattach to an already-active hei-research job for this recipe & backend instead of launching a duplicate.
    active = _find_active_hei_job(recipe_name, backend, recipe, agent)
    if active is not None:
        print(f"Reattaching to live hei-research job {active['id']} for {recipe_name}...", flush=True)
        payload = active
    else:
        cmd = ["run", "--backend", backend]
        if allow_remote:
            cmd.append("--allow-remote")
        cmd.append(str(recipe))
        payload = _hei_json(agent, *cmd)

    run_id = payload.get("id")
    if not run_id or payload.get("backend") != backend:
        raise RuntimeError(f"hei-research returned invalid job identity for {recipe_name}")
    if payload.get("state") != "completed":
        payload = _hei_json(agent, "wait", "--timeout", str(wait_timeout), run_id)
    if payload.get("id") != run_id or payload.get("state") != "completed" or payload.get("backend") != backend:
        raise RuntimeError(f"hei-research run {run_id} failed to complete on {backend}: {payload}")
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
    parser.add_argument("--seed", type=int, help="Select one paired training seed for an environment pilot.")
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
    if args.seed is not None and (args.phase != "arms" or args.env == "all"):
        parser.error("--seed requires --phase arms and a single --env")

    protocol = json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))
    if not protocol.get("execution_authorized"):
        raise SystemExit("Protocol execution_authorized is False.")
    protocol_sha = _file_sha256(PROTOCOL_PATH)

    if args.phase == "arms":
        _verify_frozen_anchor_manifest(ANCHOR_MANIFEST, protocol_path=PROTOCOL_PATH, check_checkpoints=True)

    queue = build_queue(protocol, args.phase, args.env)
    agent = str(args.agent).strip() or None
    env_queue = queue
    if args.seed is not None:
        queue = [item for item in queue if item["seed"] == args.seed]
        if not queue:
            parser.error(f"--seed {args.seed} is not a paired seed for {args.env}")
    _validate_launch_options(args, protocol, queue)

    if args.phase == "arms":
        if args.backend == "local" and not args.dry_run:
            _recover_local_arm_receipts(env_queue, agent)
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
            expected_backend=args.backend if args.phase == "arms" else None,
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

    # Mandatory pre-launch doctor & quota check.
    for sub in ("doctor", "quota"):
        res = subprocess.run(  # nosec B603
            [*_hei_prefix(agent), sub], cwd=REPO_ROOT, capture_output=True, text=True, check=True
        )
        print(f"[hei-research {sub}] {res.stdout.strip()}", flush=True)

    executed = 0
    started_seeds: set[tuple[str, int]] = set()
    for idx, item in enumerate(pending, start=1):
        if args.max_runs > 0:
            remaining_budget = args.max_runs - executed
            if remaining_budget <= 0:
                print(f"Reached --max-runs={args.max_runs}; stopping cleanly.", flush=True)
                break
            seed_key = (str(item["env_id"]), int(item["seed"]))
            if args.phase == "arms" and not args.allow_partial_triplet and seed_key not in started_seeds:
                seed_pending = sum(
                    1 for rem in pending[idx - 1 :] if (str(rem["env_id"]), int(rem["seed"])) == seed_key
                )
                if seed_pending > remaining_budget:
                    print(
                        f"Stopping cleanly before seed {item['seed']} ({seed_pending} arm(s) pending, "
                        f"only {remaining_budget} remaining in --max-runs={args.max_runs}) "
                        "to avoid splitting a triplet.",
                        flush=True,
                    )
                    break
            started_seeds.add(seed_key)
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
            expected_backend=args.backend if args.phase == "arms" else None,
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
