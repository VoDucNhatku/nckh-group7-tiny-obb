"""Crash-proof Colab environment & val-only dataset staging for Q1 Tiny-OBB experiments.

Modes:
  - s1       : Legacy S1 mode (also stages c11_A2_s4/s5 checkpoints)
  - s17-diag : Part A Stage-2 s17 zero-train diagnostics (skips old c11_A2 checkpoints)
  - stage3   : Part B Stage-3 clean factorial training (skips old c11_A2 checkpoints)

Guarantees:
  - No shell=True string injection; uses subprocess.run(list, check=True)
  - Hash-verified sync of scripts/c11 (Drive) and scripts/c11x (GitHub) so staging never goes stale
  - Extracts trainval archive members ONLY (never touches test split)
  - Writes validated dataset_manifest.json (train/val disjointness, stem hashes, archive hashes)
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path


def run_cmd(cmd: list[str], check: bool = True) -> int:
    print(">>>", " ".join(cmd), flush=True)
    r = subprocess.run(cmd, check=False)
    if check and r.returncode != 0:
        raise RuntimeError(f"Command failed ({r.returncode}): {' '.join(cmd)}")
    return r.returncode


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sync_dir_hash_verified(src: Path, dst: Path) -> dict[str, str]:
    """Copy all files from src -> dst, updating whenever size or SHA256 differs, returning file hashes."""
    if not src.exists():
        raise FileNotFoundError(f"Required source directory missing: {src}")
    dst.mkdir(parents=True, exist_ok=True)
    hashes: dict[str, str] = {}
    for p in sorted(src.rglob("*")):
        if p.is_dir() or "__pycache__" in p.parts:
            continue
        rel = p.relative_to(src)
        target = dst / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        src_h = sha256_file(p)
        if not target.exists() or sha256_file(target) != src_h:
            shutil.copy2(p, target)
            assert sha256_file(target) == src_h, f"Copy hash mismatch: {target}"
        hashes[rel.as_posix()] = src_h
    return hashes


def extract_trainval_only(zip_path: Path, dst_dir: Path, flag_path: Path) -> dict:
    """Extract only non-test members from zip archive and validate manifest."""
    arch_hash = sha256_file(zip_path)
    if flag_path.exists():
        try:
            old = json.loads(flag_path.read_text(encoding="utf-8"))
            if old.get("archive_sha256") == arch_hash and old.get("n_files", 0) > 0:
                sample_ok = all((dst_dir / m).exists() for m in old.get("sample_files", []))
                if sample_ok:
                    print(f"Verified cached extraction: {dst_dir} ({old['n_files']} files)", flush=True)
                    return old
        except Exception:
            pass

    dst_dir.mkdir(parents=True, exist_ok=True)
    extracted = []
    skipped_test = 0
    with zipfile.ZipFile(zip_path) as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            low = info.filename.lower()
            # Strictly block any test-split file from ever being extracted!
            parts = [pt for pt in low.replace("\\", "/").split("/") if pt]
            if any(pt == "test" or pt.startswith("test_") or pt.endswith("_test") for pt in parts):
                skipped_test += 1
                continue
            zf.extract(info, dst_dir)
            extracted.append(info.filename)

    manifest = {
        "archive": str(zip_path),
        "archive_sha256": arch_hash,
        "n_files": len(extracted),
        "skipped_test_members": skipped_test,
        "sample_files": extracted[:5] + extracted[-5:] if len(extracted) >= 10 else extracted,
    }
    flag_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Extracted {len(extracted)} trainval files to {dst_dir} (blocked {skipped_test} test members)", flush=True)
    return manifest


def find_dir_with_ext(root: Path, ext: str, prefer: str = "trainval") -> Path:
    cands: dict[Path, int] = {}
    for p in root.rglob(f"*{ext}"):
        if "test" in [pt.lower() for pt in p.parts]:
            continue
        cands[p.parent] = cands.get(p.parent, 0) + 1
    if not cands:
        raise FileNotFoundError(f"No {ext} found under {root}")
    ranked = sorted(cands.items(), key=lambda kv: (prefer in str(kv[0]).lower(), kv[1]), reverse=True)
    print(f"Candidates for {ext}: {[(str(k), v) for k, v in ranked[:5]]}", flush=True)
    return ranked[0][0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["s1", "s17-diag", "stage3"], default="s1")
    ap.add_argument("--branch", default="exp/q1-obs-erf")
    ap.add_argument("--skip-pip", action="store_true")
    args = ap.parse_args()

    print(f"=== 1. Environment check (mode={args.mode}) ===", flush=True)
    if not args.skip_pip:
        run_cmd([sys.executable, "-m", "pip", "install", "-q", "ultralytics==8.4.174", "shapely==2.2.0", "scipy", "pyyaml", "pandas"])

    import torch
    import ultralytics

    assert ultralytics.__version__ == "8.4.174", f"Expected ultralytics==8.4.174, got {ultralytics.__version__}"
    pkgs = {}
    for pkg in ("ultralytics", "shapely", "scipy", "pyyaml", "numpy", "pandas", "torch"):
        try:
            pkgs[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            pkgs[pkg] = None
    assert pkgs["shapely"] == "2.2.0", f"Expected shapely==2.2.0, got {pkgs['shapely']}"
    print(
        f"cuda={torch.cuda.is_available()} dev={torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none'} pkgs={pkgs}",
        flush=True,
    )

    drive_root = Path("/content/drive/MyDrive/NCKH")
    data_dir = drive_root / "data"
    repo_drive = drive_root / "repo" / "NCKH"
    stage = Path("/content/stage_repo")
    gh = Path("/content/nckh_gh")

    print("=== 2. Hash-verified staging of scripts/c11 (Drive) and scripts/c11x (GitHub) ===", flush=True)
    if not gh.exists():
        run_cmd(["git", "clone", "--depth", "1", "-b", args.branch, "https://github.com/VoDucNhatku/nckh-group7-tiny-obb.git", str(gh)])
    c11_hashes = sync_dir_hash_verified(repo_drive / "scripts" / "c11", stage / "scripts" / "c11")
    c11x_hashes = sync_dir_hash_verified(gh / "scripts" / "c11x", stage / "scripts" / "c11x")
    assert "c11_pipeline.py" in c11_hashes, "FATAL: c11_pipeline.py missing from Drive scripts/c11!"
    print(f"Staged scripts/c11 ({len(c11_hashes)} files) and scripts/c11x ({len(c11x_hashes)} files)", flush=True)

    if args.mode == "s1":
        print("=== 3. Stage legacy c11_A2_s4 and c11_A2_s5 checkpoints (s1 mode only) ===", flush=True)
        for arm in ("c11_A2_s4", "c11_A2_s5"):
            src = repo_drive / "experiments" / "runs-woX" / arm / "weights" / "last.pt"
            dst = stage / "experiments" / "runs-woX" / arm / "weights" / "last.pt"
            dst.parent.mkdir(parents=True, exist_ok=True)
            if not dst.exists() or sha256_file(dst) != sha256_file(src):
                shutil.copy2(src, dst)
            print(f"Staged {dst} ({dst.stat().st_size / 1e6:.2f} MB)", flush=True)
    else:
        print(f"=== 3. Skipping legacy c11_A2 checkpoints in mode={args.mode} ===", flush=True)

    print("=== 4. Extract trainval images & labels (strictly NO test members) ===", flush=True)
    raw = Path("/content/aitodr/raw")
    raw.mkdir(parents=True, exist_ok=True)
    lbl_man = extract_trainval_only(data_dir / "labels.zip", raw / "labels", raw / "labels_extracted.manifest.json")
    img_man = extract_trainval_only(
        data_dir / "aitod_wo_xview_trainval_imgs.zip", raw / "imgs", raw / "imgs_extracted.manifest.json"
    )

    lbl_trainval = find_dir_with_ext(raw / "labels", ".txt", "trainval")
    img_trainval = find_dir_with_ext(raw / "imgs", ".png", "trainval")
    print(f"lbl_trainval={lbl_trainval}\nimg_trainval={img_trainval}", flush=True)

    print("=== 5. Build YOLO dataset (val_frac=0.10, seed=0, exclude_xview=True) ===", flush=True)
    sys.path.insert(0, str(stage / "scripts" / "c11"))
    import aitodr_data as ad

    assert Path(ad.__file__).resolve().is_relative_to((stage / "scripts" / "c11").resolve()), f"Wrong aitodr_data: {ad.__file__}"
    yolo_dir = Path("/content/aitodr/yolo_woX")
    if not (yolo_dir / "aitodr.yaml").exists() or not any((yolo_dir / "images" / "val").glob("*")):
        res = ad.build_yolo_dataset(
            lbl_trainval.parent,
            img_trainval,
            yolo_dir,
            version="oc",
            exclude_xview=True,
            val_frac=0.10,
            seed=0,
        )
        print("build_yolo_dataset result:", res, flush=True)

    val_imgs = sorted((yolo_dir / "images" / "val").glob("*"))
    train_imgs = sorted((yolo_dir / "images" / "train").glob("*"))
    train_stems = sorted(p.stem for p in train_imgs)
    val_stems = sorted(p.stem for p in val_imgs)
    overlap_stems = set(train_stems) & set(val_stems)
    assert len(overlap_stems) == 0, f"FATAL: train/val stem overlap: {len(overlap_stems)}"
    assert len(train_stems) > 0 and len(val_stems) > 0, f"Empty split: train={len(train_stems)}, val={len(val_stems)}"

    # Check parent-scene overlap if scene_key is available
    scene_overlap = None
    if hasattr(ad, "scene_key"):
        tr_sc = {ad.scene_key(s) for s in train_stems}
        va_sc = {ad.scene_key(s) for s in val_stems}
        scene_overlap = len(tr_sc & va_sc)

    print(f"YOLO counts: train={len(train_stems)}, val={len(val_stems)}, parent_scene_overlap={scene_overlap}", flush=True)

    print("=== 6. Build val-only DOTA labels dir ===", flush=True)
    val_dota = Path("/content/aitodr/labels_dota_val")
    val_dota.mkdir(parents=True, exist_ok=True)
    linked, missing = 0, 0
    for img in val_imgs:
        src_lbl = lbl_trainval / f"{img.stem}.txt"
        dst_lbl = val_dota / f"{img.stem}.txt"
        if src_lbl.exists():
            if not dst_lbl.exists():
                os.symlink(src_lbl, dst_lbl)
            linked += 1
        else:
            missing += 1
    assert missing == 0, f"FATAL: {missing} val DOTA labels missing!"
    print(f"VAL_DOTA: linked={linked}, missing={missing}", flush=True)

    manifest = {
        "mode": args.mode,
        "packages": pkgs,
        "c11_hashes": c11_hashes,
        "c11x_hashes": c11x_hashes,
        "labels_archive_sha256": lbl_man["archive_sha256"],
        "imgs_archive_sha256": img_man["archive_sha256"],
        "n_train": len(train_stems),
        "n_val": len(val_stems),
        "train_stems_sha256": hashlib.sha256("\n".join(train_stems).encode()).hexdigest(),
        "val_stems_sha256": hashlib.sha256("\n".join(val_stems).encode()).hexdigest(),
        "parent_scene_overlap": scene_overlap,
        "test_touched": False,
    }
    man_path = Path("/content/aitodr/dataset_manifest.json")
    man_path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    print(f"Wrote manifest: {man_path}", flush=True)
    print("=== SETUP DONE ===", flush=True)


if __name__ == "__main__":
    main()
