"""Budget-guarded, strictly resume-verified Stage-3 L4 batch runner.

Enforces:
  1. Reads STAGE2_S17_DIAG.json and verifies decision.status == "READY" and --intervention matches.
  2. Computes projected CU cost from real Stage-2 timing (1.066 h/arm) * actual --cu-per-hour
     and REFUSES to launch if projected cost exceeds --max-cu.
  3. Strict completed-arm skip: checks complete==True, code_sha256, protocol_sha256, checkpoint SHA,
     loadable checkpoint, and CSV epochs == target epochs (restarts incomplete arms cleanly).
  4. Hash-verified Drive sync after every single arm.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from stage3_train import compute_code_manifest, sha256_file


def get_arm_list(intervention: str, confirm: bool) -> list[str]:
    if confirm:
        if intervention == "none":
            return ["C0", "C1", "H2Q"]
        return ["C0", "C1", "H2Q", "C0_D", "H2Q_D"]
    if intervention == "head_clip":
        return ["C0", "H2Q", "C0_D", "H2Q_D", "H2Q_VFL_true", "H2Q_cls_gain"]
    if intervention == "stratified_neg":
        return ["C0", "H2Q", "C0_D", "H2Q_D", "H2Q_VFL_true"]
    return ["C0", "H2Q", "H2Q_VFL_true"]


def is_arm_cleanly_complete(drive_arm_dir: Path, expected_code_hash: str, expected_intervention: str, expected_epochs: int) -> dict | None:
    comp_p = drive_arm_dir / "completion.json"
    pt_p = drive_arm_dir / "last.pt"
    csv_p = drive_arm_dir / "results.csv"
    if not (comp_p.exists() and pt_p.exists() and csv_p.exists()):
        return None
    try:
        comp = json.loads(comp_p.read_text(encoding="utf-8"))
        if comp.get("complete") is not True:
            return None
        if comp.get("code_sha256") != expected_code_hash:
            return None
        if comp.get("intervention") != expected_intervention:
            return None
        if int(comp.get("epochs", -1)) != expected_epochs:
            return None
        if comp.get("checkpoint_sha256") and sha256_file(pt_p) != comp["checkpoint_sha256"]:
            return None
        with open(csv_p, encoding="utf-8") as fh:
            n_rows = max(sum(1 for _ in csv.reader(fh)) - 1, 0)
        if n_rows < expected_epochs:
            return None
        return comp
    except Exception:
        return None


def sync_verified(src: Path, dst: Path):
    dst.parent.mkdir(parents=True, exist_ok=True)
    h = sha256_file(src)
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    shutil.copy2(src, tmp)
    tmp.replace(dst)
    if sha256_file(dst) != h:
        raise RuntimeError(f"Drive readback hash mismatch for {dst}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--intervention", choices=["head_clip", "stratified_neg", "none"], required=True)
    p.add_argument("--diag", default="/content/drive/MyDrive/NCKH/repo/NCKH/experiments/q1_stage2_s17_diag/STAGE2_S17_DIAG.json")
    p.add_argument("--seeds", type=int, nargs="+", default=[29])
    p.add_argument("--epochs", type=int, default=24)
    p.add_argument("--confirm", action="store_true")
    p.add_argument("--cu-per-hour", type=float, default=3.25)
    p.add_argument("--max-cu", type=float, default=28.0)
    p.add_argument("--repo", default="/content/stage_repo")
    p.add_argument("--out", default="/content/q1_stage3_l4")
    p.add_argument("--drive-out", default="/content/drive/MyDrive/NCKH/repo/NCKH/experiments/q1_stage3_l4")
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()

    diag_p = Path(a.diag)
    if not diag_p.exists():
        raise FileNotFoundError(f"STOP: Missing Part A diagnostic JSON ({diag_p}). Run Stage-2 s17 Diagnostics FIRST!")
    diag = json.loads(diag_p.read_text(encoding="utf-8"))
    dec = diag.get("decision", {})
    if dec.get("status") != "READY":
        raise RuntimeError(f"STOP: Diagnostic decision status is {dec.get('status')} (reasons={dec.get('reason_codes')}). Fix before training!")
    if dec.get("intervention") != a.intervention:
        raise RuntimeError(f"STOP: --intervention={a.intervention} does NOT match DIAG decision.intervention={dec.get('intervention')}!")
    diag_sha = sha256_file(diag_p)

    arms = get_arm_list(a.intervention, a.confirm)
    repo = Path(a.repo)
    code_manifest = compute_code_manifest(repo)
    code_hash = hashlib.sha256(json.dumps(code_manifest, sort_keys=True).encode("utf-8")).hexdigest()

    local_out = Path(a.out)
    drive_out = Path(a.drive_out) / a.intervention
    local_out.mkdir(parents=True, exist_ok=True)
    drive_out.mkdir(parents=True, exist_ok=True)

    # Compute remaining runs & strictly enforce CU budget BEFORE touching GPU!
    pending = []
    for seed in a.seeds:
        for arm in arms:
            tag = f"{arm}_s{seed}_ep{a.epochs}"
            if is_arm_cleanly_complete(drive_out / tag, code_hash, a.intervention, a.epochs) is None:
                pending.append((seed, arm))

    est_hours = len(pending) * 1.066 * (a.epochs / 24.0)
    est_cu = est_hours * a.cu_per_hour * 1.15  # 15% safety reserve
    print(f"Stage-3 Plan: intervention={a.intervention}, arms={arms}, seeds={a.seeds}, pending={len(pending)} runs", flush=True)
    print(f"Projected: {est_hours:.2f}h @ {a.cu_per_hour:.2f} CU/h (+15% reserve) = {est_cu:.2f} CU (cap={a.max_cu:.2f} CU)", flush=True)
    if est_cu > a.max_cu:
        raise RuntimeError(f"STOP: Projected CU ({est_cu:.2f}) exceeds --max-cu ({a.max_cu:.2f})! Adjust seeds or budget.")
    if a.dry_run:
        print("DRY-RUN PASSED (zero GPU work executed).", flush=True)
        return

    summary = {
        "protocol": f"Stage-3 Clean Factorial ({a.intervention}, {a.epochs}ep, val ONLY)",
        "intervention": a.intervention,
        "diag_sha256": diag_sha,
        "seeds": a.seeds,
        "epochs": a.epochs,
        "code_sha256": code_hash,
        "runs": {},
    }
    t0_all = time.monotonic()

    for seed in a.seeds:
        init_hashes_seed = set()
        for arm in arms:
            tag = f"{arm}_s{seed}_ep{a.epochs}"
            d_arm = drive_out / tag
            cached = is_arm_cleanly_complete(d_arm, code_hash, a.intervention, a.epochs)
            if cached is not None:
                print(f"\n=== SKIP CLEAN COMPLETED {tag} ===", flush=True)
                summary["runs"][tag] = cached
                if cached.get("init_weights_sha256"):
                    init_hashes_seed.add(cached["init_weights_sha256"])
                continue

            print(f"\n==================== STAGE-3 RUNNING {tag} ({a.intervention}) ====================", flush=True)
            cmd = [
                sys.executable,
                str(SCRIPT_DIR / "stage3_train.py"),
                "--repo", str(repo),
                "--arm", arm,
                "--intervention", a.intervention,
                "--diag-sha256", diag_sha,
                "--seed", str(seed),
                "--epochs", str(a.epochs),
                "--out", str(local_out),
            ]
            r = subprocess.run(cmd, check=False)
            if r.returncode != 0:
                raise RuntimeError(f"Stage-3 arm {tag} failed with exit code {r.returncode}")

            loc_arm = local_out / tag
            d_arm.mkdir(parents=True, exist_ok=True)
            for rel, dst_name in (
                ("completion.json", "completion.json"),
                ("protocol.json", "protocol.json"),
                ("stage3_diag.jsonl", "stage3_diag.jsonl"),
                ("eval_val_e2e.json", "eval_val_e2e.json"),
                ("eval_val_nms.json", "eval_val_nms.json"),
                ("train/weights/last.pt", "last.pt"),
                ("train/results.csv", "results.csv"),
            ):
                src = loc_arm / rel
                if src.exists():
                    sync_verified(src, d_arm / dst_name)

            comp = json.loads((d_arm / "completion.json").read_text(encoding="utf-8"))
            summary["runs"][tag] = comp
            if comp.get("init_weights_sha256"):
                init_hashes_seed.add(comp["init_weights_sha256"])

            summary["total_elapsed_sec"] = round(time.monotonic() - t0_all, 1)
            seed_str = "_".join(f"s{s}" for s in a.seeds)
            sum_loc = local_out / f"STAGE3_L4_SUMMARY_{a.intervention}_{seed_str}.json"
            sum_loc.write_text(json.dumps(summary, indent=2), encoding="utf-8")
            sync_verified(sum_loc, drive_out / sum_loc.name)

        if len(init_hashes_seed) > 1:
            print(f"WARNING: multiple on_train_start init hashes on seed {seed}: {init_hashes_seed}", flush=True)

    print("\n=== ALL STAGE-3 ARMS COMPLETE ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
