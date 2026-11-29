"""Batch runner for Round-1 L4 5-Arm From-Scratch Tournament (12 epochs, seed=4, val ONLY).

Resume-safe: skips any arm that already has completion.json synced on Google Drive.
Syncs completion.json, protocol.json, eval_val_{e2e,nms}.json, results.csv, last.pt,
and training log to Drive immediately after EACH arm completes.
"""

import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

OUT_ROOT = Path("/content/q1_round1_l4")
DRIVE_OUT = Path("/content/drive/MyDrive/NCKH/repo/NCKH/experiments/q1_round1_l4")
OUT_ROOT.mkdir(parents=True, exist_ok=True)
DRIVE_OUT.mkdir(parents=True, exist_ok=True)

SEED = 4
EPOCHS = 12
ARMS = [
    "C0_baseline",
    "C1_floor",
    "H1_erf_sym",
    "H2_tal_sym_aligned",
    "H3_o2m_to_o2o_distill",
]

summary = {
    "protocol": "Round-1 L4 5-Arm From-Scratch Tournament (yolo26n.pt COCO init, A2, 6.4 GFLOPs, val ONLY)",
    "seed": SEED,
    "epochs": EPOCHS,
    "arms": {},
}

t_all = time.time()
for arm in ARMS:
    tag = f"{arm}_s{SEED}_ep{EPOCHS}"
    dst_arm = DRIVE_OUT / tag
    dst_comp = dst_arm / "completion.json"
    if dst_comp.exists():
        print(f"\n>>> SKIP {arm} (already completed on Drive: {dst_comp})", flush=True)
        summary["arms"][arm] = json.loads(dst_comp.read_text())
        continue

    t0 = time.time()
    print(f"\n================ START {arm} (seed={SEED}, epochs={EPOCHS}) ================", flush=True)
    cmd = [
        sys.executable, "/content/round1_train.py",
        "--repo", "/content/stage_repo",
        "--data", "/content/aitodr/yolo_woX/aitodr.yaml",
        "--val-images", "/content/aitodr/yolo_woX/images/val",
        "--val-labels", "/content/aitodr/labels_dota_val",
        "--arm", arm,
        "--seed", str(SEED),
        "--epochs", str(EPOCHS),
        "--out", str(OUT_ROOT),
    ]
    log_path = OUT_ROOT / f"{tag}_train.log"
    with open(log_path, "w", encoding="utf-8") as fh:
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in p.stdout:
            fh.write(line)
            if any(k in line for k in ("ROUND1_ARM_DONE", "Epoch", "100%", "Traceback", "Error", "GFLOPs")):
                print(line, end="", flush=True)
        rc = p.wait()

    elapsed = round(time.time() - t0, 1)
    run_dir = OUT_ROOT / tag
    dst_arm.mkdir(parents=True, exist_ok=True)
    shutil.copy2(log_path, DRIVE_OUT / log_path.name)

    for fn in ("completion.json", "protocol.json", "eval_val_e2e.json", "eval_val_nms.json"):
        fp = run_dir / fn
        if fp.exists():
            shutil.copy2(fp, dst_arm / fn)
    res_csv = run_dir / "train" / "results.csv"
    if res_csv.exists():
        shutil.copy2(res_csv, dst_arm / "results.csv")
    w_last = run_dir / "train" / "weights" / "last.pt"
    if w_last.exists():
        shutil.copy2(w_last, dst_arm / "last.pt")

    if (run_dir / "completion.json").exists():
        summary["arms"][arm] = json.loads((run_dir / "completion.json").read_text())
    else:
        summary["arms"][arm] = {"arm": arm, "rc": rc, "elapsed_sec": elapsed, "complete": False}

    (OUT_ROOT / "ROUND1_L4_SUMMARY.json").write_text(json.dumps(summary, indent=2))
    shutil.copy2(OUT_ROOT / "ROUND1_L4_SUMMARY.json", DRIVE_OUT / "ROUND1_L4_SUMMARY.json")
    print(f"================ DONE {arm} rc={rc} elapsed={elapsed}s ================", flush=True)

summary["total_elapsed_sec"] = round(time.time() - t_all, 1)
(OUT_ROOT / "ROUND1_L4_SUMMARY.json").write_text(json.dumps(summary, indent=2))
shutil.copy2(OUT_ROOT / "ROUND1_L4_SUMMARY.json", DRIVE_OUT / "ROUND1_L4_SUMMARY.json")

print("\n=== ROUND-1 L4 SUMMARY TABLE (val, 936 imgs, 12,003 GT) ===", flush=True)
print(f"{'Arm':<24} | {'e2e AP':>7} {'AP_vt':>7} {'AP75':>7} | {'nms AP':>7} {'AP_vt':>7} {'AP75':>7}", flush=True)
print("-" * 78, flush=True)
for arm in ARMS:
    ev = summary["arms"].get(arm, {}).get("eval_val", {})
    e2e = ev.get("e2e", {})
    nms = ev.get("nms", {})
    print(
        f"{arm:<24} | {e2e.get('AP', 0):.5f} {e2e.get('AP_vt', 0):.5f} {e2e.get('AP75', 0):.5f} | "
        f"{nms.get('AP', 0):.5f} {nms.get('AP_vt', 0):.5f} {nms.get('AP75', 0):.5f}",
        flush=True,
    )
print("\nALL_ROUND1_COMPLETE total_sec=", summary["total_elapsed_sec"], flush=True)
