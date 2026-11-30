"""Resume-safe runner for Stage-2 8-Arm Factorial 24-Epoch L4 Batch (val ONLY).

Default runs seed=17 pilot (8 arms x 24 ep ~ 5.5-6h on L4, ~20 CU) first; pass
`--seeds 17 29 43` to run all 3 seeds once pilot gates pass.
Validates `complete == True` and matching `code_sha256` before skipping any Drive arm!
"""

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

OUT_ROOT = Path("/content/q1_stage2_l4")
DRIVE_OUT = Path("/content/drive/MyDrive/NCKH/repo/NCKH/experiments/q1_stage2_l4")
ARMS = ["C0", "C1", "H2Q", "S", "C1_R", "S_R", "S_V", "S_G"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, nargs="+", default=[17])
    p.add_argument("--epochs", type=int, default=24)
    p.add_argument("--arms", nargs="+", default=ARMS)
    a = p.parse_args()

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    DRIVE_OUT.mkdir(parents=True, exist_ok=True)
    code_hash = hashlib.sha256(Path("/content/stage2_train.py").read_bytes()).hexdigest()

    summary = {
        "protocol": "Stage-2 8-Arm Factorial 24-Epoch L4 Batch (GPT-6-Astra post-replay design, val ONLY)",
        "seeds": a.seeds,
        "epochs": a.epochs,
        "code_sha256": code_hash,
        "runs": {},
    }

    t_all = time.time()
    for seed in a.seeds:
        for arm in a.arms:
            tag = f"{arm}_s{seed}_ep{a.epochs}"
            dst_arm = DRIVE_OUT / tag
            dst_comp = dst_arm / "completion.json"
            if dst_comp.exists():
                prev = json.loads(dst_comp.read_text())
                if prev.get("complete") is True and prev.get("code_sha256") == code_hash:
                    print(f"\n>>> SKIP {tag} (verified complete & matching code_sha256 on Drive)", flush=True)
                    summary["runs"][tag] = prev
                    continue

            t0 = time.time()
            print(f"\n================ START {tag} ================", flush=True)
            cmd = [
                sys.executable, "/content/stage2_train.py",
                "--repo", "/content/stage_repo",
                "--data", "/content/aitodr/yolo_woX/aitodr.yaml",
                "--val-images", "/content/aitodr/yolo_woX/images/val",
                "--val-labels", "/content/aitodr/labels_dota_val",
                "--arm", arm,
                "--seed", str(seed),
                "--epochs", str(a.epochs),
                "--out", str(OUT_ROOT),
            ]
            log_path = OUT_ROOT / f"{tag}_train.log"
            with open(log_path, "w", encoding="utf-8") as fh:
                proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
                for line in proc.stdout:
                    fh.write(line)
                    if any(k in line for k in ("INIT_WEIGHTS_SHA256", "STAGE2_ARM_DONE", "100%", "Traceback", "Error")):
                        print(line, end="", flush=True)
                rc = proc.wait()

            elapsed = round(time.time() - t0, 1)
            run_dir = OUT_ROOT / tag
            dst_arm.mkdir(parents=True, exist_ok=True)
            shutil.copy2(log_path, DRIVE_OUT / log_path.name)

            for fn in ("completion.json", "protocol.json", "o2o_diag.jsonl", "eval_val_e2e.json", "eval_val_nms.json"):
                fp = run_dir / fn
                if fp.exists():
                    shutil.copy2(fp, dst_arm / fn)
            for src_rel, dst_name in (("train/results.csv", "results.csv"), ("train/weights/last.pt", "last.pt")):
                fp = run_dir / src_rel
                if fp.exists():
                    shutil.copy2(fp, dst_arm / dst_name)

            if (run_dir / "completion.json").exists():
                summary["runs"][tag] = json.loads((run_dir / "completion.json").read_text())
            else:
                summary["runs"][tag] = {"arm": arm, "seed": seed, "rc": rc, "elapsed_sec": elapsed, "complete": False}

            out_name = f"STAGE2_L4_SUMMARY_s{'_'.join(map(str, a.seeds))}.json"
            (OUT_ROOT / out_name).write_text(json.dumps(summary, indent=2))
            shutil.copy2(OUT_ROOT / out_name, DRIVE_OUT / out_name)
            print(f"================ DONE {tag} rc={rc} elapsed={elapsed}s ================", flush=True)

    summary["total_elapsed_sec"] = round(time.time() - t_all, 1)
    out_name = f"STAGE2_L4_SUMMARY_s{'_'.join(map(str, a.seeds))}.json"
    (OUT_ROOT / out_name).write_text(json.dumps(summary, indent=2))
    shutil.copy2(OUT_ROOT / out_name, DRIVE_OUT / out_name)

    print("\n=== STAGE-2 L4 SUMMARY TABLE (val, 936 imgs, 12,003 GT) ===", flush=True)
    print(f"{'Tag':<18} | {'InitHash':<10} | {'e2e AP':>7} {'AP_vt':>7} {'AP75':>7} | {'nms AP':>7} {'AP_vt':>7}", flush=True)
    print("-" * 76, flush=True)
    for tag, rec in summary["runs"].items():
        ev = rec.get("eval_val", {})
        e2e = ev.get("e2e", {})
        nms = ev.get("nms", {})
        ih = str(rec.get("init_weights_sha256", ""))[:10]
        print(
            f"{tag:<18} | {ih:<10} | {e2e.get('AP', 0):.5f} {e2e.get('AP_vt', 0):.5f} {e2e.get('AP75', 0):.5f} | "
            f"{nms.get('AP', 0):.5f} {nms.get('AP_vt', 0):.5f}",
            flush=True,
        )
    print("\nALL_STAGE2_COMPLETE total_sec=", summary["total_elapsed_sec"], flush=True)


if __name__ == "__main__":
    main()
