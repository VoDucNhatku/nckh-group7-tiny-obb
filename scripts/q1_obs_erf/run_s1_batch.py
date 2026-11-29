import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

OUT_ROOT = Path("/content/q1_smoke_s1/batch_s4_ep4")
DRIVE_OUT = Path("/content/drive/MyDrive/NCKH/repo/NCKH/experiments/q1_smoke_s1/batch_s4_ep4")
OUT_ROOT.mkdir(parents=True, exist_ok=True)
DRIVE_OUT.mkdir(parents=True, exist_ok=True)

# Randomized blind order to avoid thermal/ordering drift
ARMS = [
    ("blind_C1", "erf_obs"),
    ("blind_C2", "baseline"),
    ("blind_C3", "floor"),
    ("blind_C4", "angle3"),
]

# Copy epoch-0 anchor summary into batch folder
anchor_src = Path("/content/q1_smoke_s1/anchor_A2_s4/eval_summary.json")
anchor = json.loads(anchor_src.read_text()) if anchor_src.exists() else {}

key_map = {code: arm for code, arm in ARMS}
(OUT_ROOT / "unblind_key.json").write_text(json.dumps(key_map, indent=2))
shutil.copy2(OUT_ROOT / "unblind_key.json", DRIVE_OUT / "unblind_key.json")

results = {
    "seed": 4,
    "epochs": 4,
    "lr0": 0.002,
    "lrf": 0.2,
    "anchor_A2_s4": anchor,
    "arms": {},
}

t_all = time.time()
for code, arm in ARMS:
    t0 = time.time()
    print(f"\n================ START {code} (seed=4, epochs=4) ================", flush=True)
    cmd = [
        sys.executable, "/content/smoke_s1_train_v2.py",
        "--repo", "/content/stage_repo",
        "--data", "/content/aitodr/yolo_woX/aitodr.yaml",
        "--val-images", "/content/aitodr/yolo_woX/images/val",
        "--val-labels", "/content/aitodr/labels_dota_val",
        "--arm", arm,
        "--seed", "4",
        "--epochs", "4",
        "--lr0", "0.002",
        "--lrf", "0.2",
        "--max-seconds", "2400",
        "--out", str(OUT_ROOT),
        "--blind-code", code,
    ]
    log_path = OUT_ROOT / f"{code}_train.log"
    with open(log_path, "w", encoding="utf-8") as fh:
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in p.stdout:
            fh.write(line)
            if any(k in line for k in ("ARM_DONE", "all ", "Epoch", "1/4", "2/4", "3/4", "4/4", "Traceback", "Error")):
                if "━━" not in line or "100%" in line:
                    print(line, end="", flush=True)
        rc = p.wait()
    elapsed = round(time.time() - t0, 1)
    run_dir = OUT_ROOT / f"{code}_s4"
    summary_path = run_dir / "summary.json"
    entry = {"blind_code": code, "arm": arm, "rc": rc, "elapsed_sec": elapsed}
    if summary_path.exists():
        entry["summary"] = json.loads(summary_path.read_text())
    results["arms"][code] = entry

    # Sync incremental outputs to Drive immediately
    dst_arm = DRIVE_OUT / f"{code}_s4"
    dst_arm.mkdir(parents=True, exist_ok=True)
    shutil.copy2(log_path, DRIVE_OUT / log_path.name)
    for fn in ("summary.json", "eval_val_e2e.json", "eval_val_nms.json"):
        fp = run_dir / fn
        if fp.exists():
            shutil.copy2(fp, dst_arm / fn)
    w_last = run_dir / "train" / "weights" / "last.pt"
    if w_last.exists():
        shutil.copy2(w_last, dst_arm / "last.pt")

    (OUT_ROOT / "S1_SEED4_SUMMARY.json").write_text(json.dumps(results, indent=2))
    shutil.copy2(OUT_ROOT / "S1_SEED4_SUMMARY.json", DRIVE_OUT / "S1_SEED4_SUMMARY.json")
    print(f"================ DONE {code} rc={rc} elapsed={elapsed}s ================", flush=True)
    if rc != 0:
        print(f"WARNING: {code} failed with rc={rc}, continuing remaining arms.", flush=True)

results["total_elapsed_sec"] = round(time.time() - t_all, 1)
(OUT_ROOT / "S1_SEED4_SUMMARY.json").write_text(json.dumps(results, indent=2))
shutil.copy2(OUT_ROOT / "S1_SEED4_SUMMARY.json", DRIVE_OUT / "S1_SEED4_SUMMARY.json")
print("\nALL_4_ARMS_COMPLETE total_sec=", results["total_elapsed_sec"], flush=True)
