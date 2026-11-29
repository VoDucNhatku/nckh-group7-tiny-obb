import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

def run(cmd, check=True):
    print(f">>> {cmd}", flush=True)
    r = subprocess.run(cmd, shell=True)
    if check and r.returncode != 0:
        raise RuntimeError(f"Command failed ({r.returncode}): {cmd}")
    return r.returncode

print("=== 1. Install packages ===", flush=True)
run("pip install -q ultralytics==8.4.174 shapely==2.2.0 scipy pyyaml pandas")
import torch, ultralytics
print(f"torch={torch.__version__} cuda={torch.cuda.is_available()} dev={torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none'} ultralytics={ultralytics.__version__}", flush=True)

DRIVE_ROOT = Path("/content/drive/MyDrive/NCKH")
DATA_DIR = DRIVE_ROOT / "data"
REPO_DRIVE = DRIVE_ROOT / "repo" / "NCKH"
STAGE = Path("/content/stage_repo")
GH = Path("/content/nckh_gh")

print("=== 2. Clone GitHub repo (for scripts/c11x) & stage scripts ===", flush=True)
if not GH.exists():
    run(f"git clone --depth 1 https://github.com/VoDucNhatku/nckh-group7-tiny-obb.git {GH}")
(STAGE / "scripts").mkdir(parents=True, exist_ok=True)
if not (STAGE / "scripts" / "c11").exists():
    shutil.copytree(REPO_DRIVE / "scripts" / "c11", STAGE / "scripts" / "c11")
if not (STAGE / "scripts" / "c11x").exists():
    shutil.copytree(GH / "scripts" / "c11x", STAGE / "scripts" / "c11x")

print("=== 3. Stage c11_A2_s4 and c11_A2_s5 checkpoints ===", flush=True)
for arm in ("c11_A2_s4", "c11_A2_s5"):
    src = REPO_DRIVE / "experiments" / "runs-woX" / arm / "weights" / "last.pt"
    dst = STAGE / "experiments" / "runs-woX" / arm / "weights" / "last.pt"
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not dst.exists():
        shutil.copy2(src, dst)
    print(f"Staged {dst} ({dst.stat().st_size / 1e6:.2f} MB)", flush=True)

print("=== 4. Extract trainval images & labels (NO test touched) ===", flush=True)
RAW = Path("/content/aitodr/raw")
RAW.mkdir(parents=True, exist_ok=True)
if not (RAW / "labels_extracted.flag").exists():
    with zipfile.ZipFile(DATA_DIR / "labels.zip") as zf:
        zf.extractall(RAW / "labels")
    (RAW / "labels_extracted.flag").write_text("ok")
if not (RAW / "imgs_extracted.flag").exists():
    with zipfile.ZipFile(DATA_DIR / "aitod_wo_xview_trainval_imgs.zip") as zf:
        zf.extractall(RAW / "imgs")
    (RAW / "imgs_extracted.flag").write_text("ok")

# Locate trainval labels dir and trainval images dir
def find_dir_with_ext(root: Path, ext: str, prefer: str = "trainval"):
    cands = {}
    for p in root.rglob(f"*{ext}"):
        cands[p.parent] = cands.get(p.parent, 0) + 1
    if not cands:
        raise FileNotFoundError(f"No {ext} found under {root}")
    ranked = sorted(cands.items(), key=lambda kv: (prefer in str(kv[0]).lower(), kv[1]), reverse=True)
    print(f"Candidates for {ext}: {[(str(k), v) for k, v in ranked[:5]]}", flush=True)
    return ranked[0][0]

lbl_trainval = find_dir_with_ext(RAW / "labels", ".txt", "trainval")
img_trainval = find_dir_with_ext(RAW / "imgs", ".png", "trainval")
print(f"lbl_trainval={lbl_trainval}", flush=True)
print(f"img_trainval={img_trainval}", flush=True)

print("=== 5. Build YOLO dataset (val_frac=0.10, seed=0, exclude_xview=True) ===", flush=True)
sys.path.insert(0, str(STAGE / "scripts" / "c11"))
import aitodr_data as ad

YOLO_DIR = Path("/content/aitodr/yolo_woX")
if not (YOLO_DIR / "aitodr.yaml").exists() or not any((YOLO_DIR / "images" / "val").glob("*")):
    res = ad.build_yolo_dataset(
        lbl_trainval.parent,
        img_trainval,
        YOLO_DIR,
        version="oc",
        exclude_xview=True,
        val_frac=0.10,
        seed=0,
    )
    print("build_yolo_dataset result:", res, flush=True)

val_imgs = sorted((YOLO_DIR / "images" / "val").glob("*"))
train_imgs = sorted((YOLO_DIR / "images" / "train").glob("*"))
print(f"YOLO counts: train={len(train_imgs)}, val={len(val_imgs)}", flush=True)

print("=== 6. Build val-only DOTA labels dir ===", flush=True)
VAL_DOTA = Path("/content/aitodr/labels_dota_val")
VAL_DOTA.mkdir(parents=True, exist_ok=True)
linked = 0
missing = 0
for img in val_imgs:
    src_lbl = lbl_trainval / f"{img.stem}.txt"
    dst_lbl = VAL_DOTA / f"{img.stem}.txt"
    if src_lbl.exists():
        if not dst_lbl.exists():
            os.symlink(src_lbl, dst_lbl)
        linked += 1
    else:
        missing += 1
print(f"VAL_DOTA: linked={linked}, missing={missing}", flush=True)

print("=== 7. Inspect c11_pipeline.predict_and_eval signature ===", flush=True)
pipe_src = (STAGE / "scripts" / "c11" / "c11_pipeline.py").read_text(encoding="utf-8", errors="ignore")
for i, line in enumerate(pipe_src.splitlines(), 1):
    if "def predict_and_eval" in line or "load_gt" in line or "exclude_stems" in line:
        print(f"L{i}: {line}", flush=True)
print("=== SETUP DONE ===", flush=True)
