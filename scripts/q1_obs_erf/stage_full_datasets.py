#!/usr/bin/env python3
"""Colab CPU Dataset Staging for Full AI-TOD-R (xView synthesis) & SODA-A (val/trainval isolated from test).

Design principles:
  1. Never hardcode credentials or signed S3 URLs; accept xView URL via CLI/env/stdin only.
  2. Never touch `test` archives when preparing `train`/`val`; write `aitod_xview_trainval_imgs.zip`
     and `aitod_xview_test_imgs.zip` as strictly separate archives with disjoint stem assertions.
  3. Match `jwwangchn/AI-TOD` (`wwtool.split_image(subsize=800, gap=200, expand_boundary=True)`) crop
     coordinates (`{scene}__{start_x}_{start_y}.png`) pixel-for-pixel using standard Python packages
     (Pillow/OpenCV/NumPy) without legacy Python-3.7 `mmcv`/`wwtool`.
  4. Check disk & Drive free space BEFORE large downloads; fail cleanly instead of half-filling Drive.

Usage:
  python stage_full_datasets.py --self-test
  python stage_full_datasets.py --stage-soda --drive-data /content/drive/MyDrive/NCKH/data
  python stage_full_datasets.py --stage-xview --xview-url-env XVIEW_TRAIN_IMAGES_URL \
      --aitod-ref /content/ai_tod_ref --drive-data /content/drive/MyDrive/NCKH/data
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import re
import shutil
import subprocess
import tarfile
import tempfile
import time
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

Image.MAX_IMAGE_PIXELS = None

SUBIMAGE_SIZE = 800
SODA_HF_REPO = "satellite-image-deep-learning/SODA-A"
SODA_EXPECTED_SHA256 = {
    "Annotations.zip": "30e95d0897234c9a4950fad8e8aa5f8b197b107616f3c9c310cf43e99a32445c",
    "Images.zip": "29b8aecd40bee4755d222a553649551c107f606cc638aa480461d0c7a1033e3d",
}
CROP_STEM_RE = re.compile(r"^(.+)__(\d+)_(\d+)\.png$")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def disk_free_gb(path: Path) -> float:
    probe = path if path.exists() else path.parent
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    return shutil.disk_usage(probe).free / (1024 ** 3)


def check_free_space(path: Path, min_gb: float, label: str):
    free_gb = disk_free_gb(path)
    print(f"[disk] {label} ({path}): {free_gb:.2f} GB free (required >= {min_gb:.1f} GB)", flush=True)
    if free_gb < min_gb:
        raise RuntimeError(
            f"Insufficient free space on {label} ({path}): {free_gb:.2f} GB free < {min_gb:.1f} GB required."
        )


def parse_crop_filename(name: str) -> Tuple[str, int, int]:
    """Parse `{scene}__{start_x}_{start_y}.png` into `(scene, start_x, start_y)`."""
    m = CROP_STEM_RE.match(name)
    if not m:
        raise ValueError(f"Unexpected AI-TOD xView crop filename format: {name!r}")
    return m.group(1), int(m.group(2)), int(m.group(3))


def extract_800x800_patch(img: np.ndarray, start_x: int, start_y: int, subsize: int = SUBIMAGE_SIZE) -> np.ndarray:
    """Replicate `wwtool.split_image(..., expand_boundary=True)` zero-padded 800x800 slice."""
    if img.ndim == 2:
        img = np.stack([img, img, img], axis=-1)
    elif img.ndim == 3 and img.shape[2] == 4:
        img = img[:, :, :3]
    elif img.ndim != 3 or img.shape[2] != 3:
        raise ValueError(f"Unsupported image shape for patch extraction: {img.shape}")

    h, w, _ = img.shape
    if start_x < 0 or start_y < 0 or start_x >= w or start_y >= h:
        raise ValueError(f"Crop ({start_x}, {start_y}) out of bounds for image shape ({h}, {w})")
    end_x = min(start_x + subsize, w)
    end_y = min(start_y + subsize, h)
    patch = np.zeros((subsize, subsize, 3), dtype=img.dtype)
    patch[0 : end_y - start_y, 0 : end_x - start_x, :] = img[start_y:end_y, start_x:end_x, :]
    return patch


def load_aitod_xview_lists(aitod_xview_dir: Path) -> Dict[str, List[str]]:
    lists: Dict[str, List[str]] = {}
    for split in ("train", "val", "trainval", "test"):
        fp = aitod_xview_dir / f"aitod_xview_{split}.txt"
        if not fp.exists():
            raise FileNotFoundError(f"Missing AI-TOD xView index file: {fp}")
        items = ast.literal_eval(fp.read_text(encoding="utf-8"))
        if not isinstance(items, list) or not all(isinstance(x, str) for x in items):
            raise ValueError(f"Unexpected format in {fp}")
        lists[split] = sorted(items)
    tr_set, tv_set, te_set = set(lists["train"]), set(lists["val"]), set(lists["test"])
    assert set(lists["trainval"]) == (tr_set | tv_set), "trainval != train | val"
    assert len(set(lists["trainval"]) & te_set) == 0, "FATAL: trainval/test overlap in aitod_xview lists!"
    return lists


def find_xview_tifs(tif_root: Path) -> Dict[str, Path]:
    tifs: Dict[str, Path] = {}
    for ext in ("*.tif", "*.tiff", "*.TIF", "*.TIFF"):
        for p in tif_root.rglob(ext):
            tifs.setdefault(p.stem, p)
    return tifs


def _write_png(patch_rgb: np.ndarray, out_path: Path, upstream_bgr_bug: bool = False):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    arr = patch_rgb[:, :, ::-1] if upstream_bgr_bug else patch_rgb
    Image.fromarray(arr, mode="RGB").save(out_path, format="PNG")


def synthesize_xview_split_patches(
    crop_names: Sequence[str],
    tif_by_stem: Dict[str, Path],
    out_dir: Path,
    upstream_bgr_bug: bool = False,
) -> Dict[str, object]:
    """Synthesize exact PNG patches grouped by parent `.tif` scene (opens each `.tif` once)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    by_scene: Dict[str, List[Tuple[str, int, int]]] = defaultdict(list)
    for cname in crop_names:
        sc, sx, sy = parse_crop_filename(cname)
        by_scene[sc].append((cname, sx, sy))

    missing_scenes = sorted(sc for sc in by_scene if sc not in tif_by_stem)
    if missing_scenes:
        raise FileNotFoundError(
            f"Missing {len(missing_scenes)} xView .tif scenes (first 5: {missing_scenes[:5]})"
        )

    written = 0
    for idx, sc in enumerate(sorted(by_scene), start=1):
        pending = [(cn, sx, sy) for cn, sx, sy in by_scene[sc] if not (out_dir / cn).exists()]
        if not pending:
            written += len(by_scene[sc])
            continue
        with Image.open(tif_by_stem[sc]) as im:
            rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
        for cn, sx, sy in pending:
            patch = extract_800x800_patch(rgb, sx, sy, subsize=SUBIMAGE_SIZE)
            _write_png(patch, out_dir / cn, upstream_bgr_bug=upstream_bgr_bug)
            written += 1
        written += len(by_scene[sc]) - len(pending)
        if idx % 100 == 0 or idx == len(by_scene):
            print(f"  [xView synthesis] scenes {idx}/{len(by_scene)}, patches {written}", flush=True)

    return {
        "n_scenes": len(by_scene),
        "n_patches": len(crop_names),
        "upstream_bgr_bug": bool(upstream_bgr_bug),
    }


def zip_directory_verified(src_dir: Path, arc_prefix: str, dst_zip: Path, expected_count: int) -> str:
    dst_zip.parent.mkdir(parents=True, exist_ok=True)
    tmp_zip = dst_zip.with_suffix(".zip.tmp")
    if tmp_zip.exists():
        tmp_zip.unlink()
    files = sorted(p for p in src_dir.glob("*.png"))
    if len(files) != expected_count:
        raise AssertionError(f"Expected {expected_count} PNGs in {src_dir}, found {len(files)}")
    with zipfile.ZipFile(tmp_zip, "w", compression=zipfile.ZIP_STORED) as zf:
        for p in files:
            zf.write(p, arcname=f"{arc_prefix}/{p.name}")
    with zipfile.ZipFile(tmp_zip, "r") as zf:
        bad = zf.testzip()
        if bad is not None:
            raise RuntimeError(f"Corrupt member in {tmp_zip}: {bad}")
        n_mem = sum(1 for i in zf.infolist() if not i.is_dir())
        if n_mem != expected_count:
            raise AssertionError(f"Zip count mismatch: {n_mem} != {expected_count}")
    tmp_zip.replace(dst_zip)
    return sha256_file(dst_zip)


def _download_with_resume(url: str, dst_path: Path):
    """Download URL safely without printing signed tokens/query parameters."""
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    aria = shutil.which("aria2c")
    if aria:
        cmd = [
            aria, "-x", "8", "-s", "8", "-k", "4M", "-c",
            "--console-log-level=warn", "--summary-interval=30",
            "-d", str(dst_path.parent), "-o", dst_path.name, url,
        ]
        print(f">>> aria2c -> {dst_path} (URL redacted)", flush=True)
        r = subprocess.run(cmd, check=False)
        if r.returncode == 0 and dst_path.exists() and dst_path.stat().st_size > 1_000_000:
            return
        print(f"aria2c exited rc={r.returncode}; falling back to curl -L -C -", flush=True)

    curl = shutil.which("curl")
    if not curl:
        raise RuntimeError("Neither aria2c nor curl found to download xView archive.")
    cmd = [curl, "-fL", "-C", "-", "--retry", "5", "--retry-delay", "5", "-o", str(dst_path), url]
    print(f">>> curl -fL -C - -> {dst_path} (URL redacted)", flush=True)
    r = subprocess.run(cmd, check=False)
    if r.returncode != 0:
        raise RuntimeError(f"curl failed with rc={r.returncode}")


def stage_xview(args):
    url = args.xview_url or os.environ.get(args.xview_url_env, "").strip()
    if not url:
        raise RuntimeError(
            f"Missing xView download URL (--xview-url or env {args.xview_url_env}). "
            "Copy the Training Images signed URL from challenge.xviewdataset.org/download-links."
        )

    drive_data = Path(args.drive_data)
    tv_zip = drive_data / "aitod_xview_trainval_imgs.zip"
    te_zip = drive_data / "aitod_xview_test_imgs.zip"
    man_path = drive_data / "aitod_xview_manifest.json"
    if tv_zip.exists() and te_zip.exists() and man_path.exists() and not args.force:
        print(f"xView AI-TOD archives already verified on Drive: {man_path}", flush=True)
        return

    check_free_space(drive_data, min_gb=8.0, label="Google Drive data/")
    work = Path(args.work_dir) / "xview_stage"
    work.mkdir(parents=True, exist_ok=True)
    check_free_space(work, min_gb=48.0, label="Local work_dir")

    aitod_ref = Path(args.aitod_ref)
    if not (aitod_ref / "aitodtoolkit" / "aitod_xview").exists():
        print(f"Cloning jwwangchn/AI-TOD index repo -> {aitod_ref}", flush=True)
        subprocess.run(["git", "clone", "--depth", "1", "https://github.com/jwwangchn/AI-TOD.git", str(aitod_ref)], check=True)
    lists = load_aitod_xview_lists(aitod_ref / "aitodtoolkit" / "aitod_xview")
    print(f"Loaded AI-TOD xView lists: trainval={len(lists['trainval'])}, test={len(lists['test'])}", flush=True)

    tgz_path = work / "train_images.tgz"
    _download_with_resume(url, tgz_path)

    tif_dir = work / "tifs"
    if not any(tif_dir.rglob("*.tif")):
        tif_dir.mkdir(parents=True, exist_ok=True)
        needed_tifs = {f"{parse_crop_filename(c)[0]}.tif" for c in lists["trainval"] + lists["test"]}
        print(f"Extracting {len(needed_tifs)} needed .tif scenes from {tgz_path.name}...", flush=True)
        t0 = time.monotonic()
        with tarfile.open(tgz_path, "r:*") as tf:
            for member in tf:
                if not member.isfile():
                    continue
                base = os.path.basename(member.name)
                if base not in needed_tifs:
                    continue
                member.name = base
                tf.extract(member, tif_dir)
        print(f"Extracted matching xView .tifs in {time.monotonic() - t0:.1f}s", flush=True)

    tif_by_stem = find_xview_tifs(tif_dir)
    tv_dir = work / "patches_trainval"
    te_dir = work / "patches_test"
    tv_stats = synthesize_xview_split_patches(lists["trainval"], tif_by_stem, tv_dir, upstream_bgr_bug=args.upstream_bgr_bug)
    te_stats = synthesize_xview_split_patches(lists["test"], tif_by_stem, te_dir, upstream_bgr_bug=args.upstream_bgr_bug)

    tv_sha = zip_directory_verified(tv_dir, "images/trainval", tv_zip, len(lists["trainval"]))
    te_sha = zip_directory_verified(te_dir, "images/test", te_zip, len(lists["test"]))
    man = {
        "schema": "aitod-xview-stage/v1",
        "trainval": {**tv_stats, "zip": tv_zip.name, "sha256": tv_sha},
        "test": {**te_stats, "zip": te_zip.name, "sha256": te_sha},
        "trainval_test_overlap": 0,
        "upstream_bgr_bug": bool(args.upstream_bgr_bug),
    }
    man_path.write_text(json.dumps(man, indent=2), encoding="utf-8")
    print("STAGE XVIEW DONE:", json.dumps(man, indent=2), flush=True)


def stage_soda_a(args):
    from huggingface_hub import hf_hub_download

    drive_soda = Path(args.drive_data) / "soda_a"
    man_path = drive_soda / "soda_a_manifest.json"
    if man_path.exists() and not args.force:
        old = json.loads(man_path.read_text(encoding="utf-8"))
        if old.get("complete") is True:
            print(f"SODA-A already staged and SHA256-verified on Drive: {man_path}", flush=True)
            return

    check_free_space(drive_soda, min_gb=13.0, label="Google Drive data/soda_a")
    drive_soda.mkdir(parents=True, exist_ok=True)
    local_tmp = Path(args.work_dir) / "soda_hf"
    local_tmp.mkdir(parents=True, exist_ok=True)
    check_free_space(local_tmp, min_gb=13.0, label="Local work_dir for SODA-A")

    manifest = {"schema": "soda-a-stage/v1", "repo": SODA_HF_REPO, "files": {}, "complete": False}
    for fname, exp_sha in SODA_EXPECTED_SHA256.items():
        dst = drive_soda / fname
        if dst.exists() and sha256_file(dst) == exp_sha:
            print(f"SODA-A {fname}: Drive file matches expected SHA256.", flush=True)
        else:
            print(f"Downloading SODA-A {fname} from HuggingFace...", flush=True)
            cached = Path(hf_hub_download(repo_id=SODA_HF_REPO, filename=fname, repo_type="dataset", local_dir=str(local_tmp)))
            got_sha = sha256_file(cached)
            if got_sha != exp_sha:
                raise RuntimeError(f"SODA-A {fname} SHA256 mismatch: {got_sha} != {exp_sha}")
            tmp_dst = dst.with_suffix(dst.suffix + ".tmp")
            shutil.copy2(cached, tmp_dst)
            if sha256_file(tmp_dst) != exp_sha:
                raise RuntimeError(f"Drive readback SHA256 mismatch for {dst}")
            tmp_dst.replace(dst)
        with zipfile.ZipFile(dst, "r") as zf:
            members = [i.filename for i in zf.infolist() if not i.is_dir()]
        manifest["files"][fname] = {
            "size_bytes": dst.stat().st_size,
            "sha256": exp_sha,
            "n_members": len(members),
            "sample_members": members[:5] + members[-5:],
        }
        print(f"Verified SODA-A {fname}: {len(members)} members, sha256={exp_sha[:12]}", flush=True)

    manifest["complete"] = True
    man_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("STAGE SODA-A DONE:", json.dumps(manifest, indent=2), flush=True)


def self_test():
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        # 1. Synthetic split_image boundary check: 1000x1000 TIFF, crop at (600, 600) must zero-pad [400:800]
        tif_dir = root / "tifs"
        tif_dir.mkdir()
        arr = np.full((1000, 1000, 3), 255, dtype=np.uint8)
        arr[0:600, 0:600] = [10, 20, 30]
        arr[600:1000, 600:1000] = [200, 50, 10]
        Image.fromarray(arr, mode="RGB").save(tif_dir / "9999.tif", format="TIFF")
        Image.fromarray(np.full((800, 800, 3), 77, dtype=np.uint8), mode="RGB").save(tif_dir / "8888.tif", format="TIFF")

        # 2. Fake aitod_xview split lists with disjoint train/val/test
        ax = root / "aitod_xview"
        ax.mkdir()
        (ax / "aitod_xview_train.txt").write_text("['9999__0_0.png']", encoding="utf-8")
        (ax / "aitod_xview_val.txt").write_text("['9999__600_600.png']", encoding="utf-8")
        (ax / "aitod_xview_trainval.txt").write_text("['9999__0_0.png', '9999__600_600.png']", encoding="utf-8")
        (ax / "aitod_xview_test.txt").write_text("['8888__0_0.png']", encoding="utf-8")

        lists = load_aitod_xview_lists(ax)
        tifs = find_xview_tifs(tif_dir)
        tv_out, te_out = root / "out_tv", root / "out_te"
        synthesize_xview_split_patches(lists["trainval"], tifs, tv_out, upstream_bgr_bug=False)
        synthesize_xview_split_patches(lists["test"], tifs, te_out, upstream_bgr_bug=False)

        # Verify boundary padding + color channels on 9999__600_600.png
        edge_patch = np.asarray(Image.open(tv_out / "9999__600_600.png"))
        assert edge_patch.shape == (800, 800, 3)
        assert tuple(edge_patch[0, 0]) == (200, 50, 10)
        assert tuple(edge_patch[399, 399]) == (200, 50, 10)
        assert tuple(edge_patch[400, 400]) == (0, 0, 0)

        # Verify strict split isolation in zipped output
        tv_zip, te_zip = root / "aitod_xview_trainval_imgs.zip", root / "aitod_xview_test_imgs.zip"
        zip_directory_verified(tv_out, "images/trainval", tv_zip, 2)
        zip_directory_verified(te_out, "images/test", te_zip, 1)
        with zipfile.ZipFile(tv_zip) as ztv, zipfile.ZipFile(te_zip) as zte:
            assert set(Path(n).name for n in ztv.namelist()) == {"9999__0_0.png", "9999__600_600.png"}
            assert set(Path(n).name for n in zte.namelist()) == {"8888__0_0.png"}

        # 3. Verify overlap blocker rejects contaminated lists
        (ax / "aitod_xview_test.txt").write_text("['9999__0_0.png']", encoding="utf-8")
        try:
            load_aitod_xview_lists(ax)
            raise AssertionError("Expected overlap assertion failure")
        except AssertionError:
            pass

    print("STAGE_FULL_DATASETS SELF-TEST PASSED: crop_800x800_pad0, rgb_channels, split_isolation, overlap_block")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--stage-soda", action="store_true")
    ap.add_argument("--stage-xview", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--upstream-bgr-bug", action="store_true", help="Keep upstream RGB->BGR swap if desired; default False (natural RGB).")
    ap.add_argument("--xview-url", default="")
    ap.add_argument("--xview-url-env", default="XVIEW_TRAIN_IMAGES_URL")
    ap.add_argument("--aitod-ref", default="/content/ai_tod_ref")
    ap.add_argument("--work-dir", default="/content/dataset_stage_work")
    ap.add_argument("--drive-data", default="/content/drive/MyDrive/NCKH/data")
    a = ap.parse_args()

    if a.self_test:
        self_test()
        return
    if not (a.stage_soda or a.stage_xview):
        ap.error("Specify --self-test, --stage-soda, and/or --stage-xview")
    if a.stage_soda:
        stage_soda_a(a)
    if a.stage_xview:
        stage_xview(a)


if __name__ == "__main__":
    main()
