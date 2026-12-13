#!/usr/bin/env python3
"""CPU-Only SODA-A Provenance, Representation-Loss, Split/Leakage Audit & 800x800 Converter.

Strict Invariants:
  - Pure CPU script (zero GPU requirement; runs on Colab CPU ~0.07 CU/hr).
  - Strictly locks `test` split: verifies non-empty `train`/`val`/`test` splits and zero duplicate
    image stems BEFORE setting `test_split_locked=True`; NEVER reads `test` annotations or images.
  - Verifies archive SHA256s against `SODA_EXPECTED_SHA256` (`soda_a_manifest.json`).
  - Quantifies polygon -> `cv2.minAreaRect` OBB representation loss (exact polygon IoU overall & per bin).
  - Audits intra-dataset (`train` vs `val`) and cross-dataset (`SODA-A` vs `AI-TOD-R woX`) duplicates via SHA256 & `dHash`.
  - Converts `train` & `val` to `800x800` (overlap `200`) orthogonal YOLO OBB labels + true polygon `val` GT JSONs,
    writes manifest before packing explicit current-run files locally, verifies `testzip()`, and writes `.sha256`.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import shutil
import tempfile
import time
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image

Image.MAX_IMAGE_PIXELS = None

SODA_EXPECTED_SHA256 = {
    "Annotations.zip": "30e95d0897234c9a4950fad8e8aa5f8b197b107616f3c9c310cf43e99a32445c",
    "Images.zip": "29b8aecd40bee4755d222a553649551c107f606cc638aa480461d0c7a1033e3d",
}
IGNORE_CATEGORY_NAMES = frozenset({"ignore", "ignored", "dontcare", "background"})
_POPCOUNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def compute_dhash64_gray(img_gray: np.ndarray) -> int:
    """Compute 64-bit difference hash (`8x9` -> `8x8` horizontal gradient bits) cleanly as unsigned int."""
    small = cv2.resize(img_gray, (9, 8), interpolation=cv2.INTER_AREA)
    diff = small[:, 1:] > small[:, :-1]
    bits = diff.reshape(-1).astype(np.uint64)
    val = np.uint64(0)
    for idx, b in enumerate(bits):
        if b:
            val |= np.uint64(1) << np.uint64(idx)
    return int(val)


def dhash64_from_rgb(rgb: np.ndarray) -> int:
    if rgb.ndim == 2:
        gray = rgb
    elif rgb.shape[2] >= 3:
        gray = cv2.cvtColor(rgb[:, :, :3], cv2.COLOR_RGB2GRAY)
    else:
        gray = rgb[:, :, 0]
    return compute_dhash64_gray(gray)


def min_hamming_dhash(
    query_hashes: np.ndarray,
    ref_hashes: np.ndarray,
    max_dist_track: int = 2,
    chunk: int = 512,
) -> Dict[str, Any]:
    """Vectorized 64-bit Hamming scan returning exact total count `<= max_dist_track` + bounded sample."""
    q = np.asarray(query_hashes, dtype=np.uint64)
    r = np.asarray(ref_hashes, dtype=np.uint64)
    if len(q) == 0 or len(r) == 0:
        return {"n_query": int(len(q)), "n_ref": int(len(r)), "min_hamming": None, "n_le_max_dist": 0, "matches_sample": []}

    global_min = 64
    total_le = 0
    matches_sample: List[Tuple[int, int, int]] = []
    for q0 in range(0, len(q), chunk):
        qb = q[q0 : q0 + chunk][:, None]
        xor = np.bitwise_xor(qb, r[None, :])
        dist = np.zeros(xor.shape, dtype=np.uint8)
        for sh in range(0, 64, 8):
            dist += _POPCOUNT_LUT[((xor >> np.uint64(sh)) & np.uint64(0xFF)).astype(np.uint8)]
        b_min = int(dist.min())
        if b_min < global_min:
            global_min = b_min
        hit_qi, hit_ri = np.nonzero(dist <= max_dist_track)
        total_le += int(hit_qi.size)
        if len(matches_sample) < 50:
            for qi, ri in zip(hit_qi.tolist(), hit_ri.tolist()):
                matches_sample.append((q0 + qi, ri, int(dist[qi, ri])))
                if len(matches_sample) >= 50:
                    break
    return {
        "n_query": int(len(q)),
        "n_ref": int(len(r)),
        "min_hamming": global_min,
        "n_le_max_dist": total_le,
        "matches_sample": matches_sample,
    }


def _make_poly_backend():
    """Return exact polygon area, validity, clip-to-tile, and pairwise IoU using Shapely or OpenCV fallback."""
    try:
        from shapely.geometry import Polygon, box as shapely_box

        def _to_poly(pts_nx2: np.ndarray):
            p = Polygon(np.asarray(pts_nx2, dtype=np.float64))
            if not p.is_valid:
                p = p.buffer(0)
            return p

        def _area(pts_nx2: np.ndarray) -> float:
            return float(_to_poly(pts_nx2).area)

        def _poly_iou(pts_a: np.ndarray, pts_b: np.ndarray) -> float:
            pa, pb = _to_poly(pts_a), _to_poly(pts_b)
            aa, ab = float(pa.area), float(pb.area)
            if aa <= 1e-9 or ab <= 1e-9:
                return 0.0
            inter = float(pa.intersection(pb).area)
            union = aa + ab - inter
            return float(inter / union) if union > 1e-9 else 0.0

        def _clip_to_tile(pts_nx2: np.ndarray, x0: float, y0: float, x1: float, y1: float) -> Tuple[Optional[np.ndarray], float]:
            pa = _to_poly(pts_nx2)
            aa = float(pa.area)
            if aa <= 1e-9:
                return None, 0.0
            inter_poly = pa.intersection(shapely_box(x0, y0, x1, y1))
            ia = float(inter_poly.area)
            if ia <= 1e-9:
                return None, 0.0
            iof = ia / aa
            if inter_poly.geom_type == "MultiPolygon":
                inter_poly = max(inter_poly.geoms, key=lambda g: g.area)
            if inter_poly.geom_type != "Polygon":
                return None, 0.0
            coords = np.asarray(inter_poly.exterior.coords, dtype=np.float32)[:-1]
            if len(coords) < 3:
                return None, 0.0
            return coords - np.array([x0, y0], dtype=np.float32), float(iof)

        return "shapely", _area, _poly_iou, _clip_to_tile
    except ImportError:
        def _hull(pts_nx2: np.ndarray) -> Tuple[np.ndarray, float]:
            pts = np.asarray(pts_nx2, dtype=np.float32).reshape(-1, 2)
            if len(pts) < 3:
                return pts, 0.0
            h = cv2.convexHull(pts, returnPoints=True).reshape(-1, 2).astype(np.float32)
            return h, (float(cv2.contourArea(h)) if len(h) >= 3 else 0.0)

        def _area(pts_nx2: np.ndarray) -> float:
            return _hull(pts_nx2)[1]

        def _poly_iou(pts_a: np.ndarray, pts_b: np.ndarray) -> float:
            ha, aa = _hull(pts_a)
            hb, ab = _hull(pts_b)
            if aa <= 1e-9 or ab <= 1e-9:
                return 0.0
            inter, _ = cv2.intersectConvexConvex(ha, hb)
            union = aa + ab - float(inter)
            return float(inter / union) if union > 1e-9 else 0.0

        def _clip_to_tile(pts_nx2: np.ndarray, x0: float, y0: float, x1: float, y1: float) -> Tuple[Optional[np.ndarray], float]:
            ha, aa = _hull(pts_nx2)
            if aa <= 1e-9:
                return None, 0.0
            tile = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.float32)
            inter, inter_poly = cv2.intersectConvexConvex(ha, tile)
            if inter <= 1e-9 or inter_poly is None or len(inter_poly) < 3:
                return None, 0.0
            pts_loc = inter_poly.reshape(-1, 2).astype(np.float32) - np.array([x0, y0], dtype=np.float32)
            return pts_loc, float(inter) / aa

        return "cv2_convex_fallback", _area, _poly_iou, _clip_to_tile


def fit_obb_from_poly(pts_nx2: np.ndarray) -> Tuple[np.ndarray, float, float]:
    """Fit minimum-area rotated rectangle `cv2.minAreaRect` returning `(4, 2) corners, w, h`."""
    rect = cv2.minAreaRect(np.asarray(pts_nx2, dtype=np.float32).reshape(-1, 2))
    (_cx, _cy), (w, h), _ang = rect
    box4 = cv2.boxPoints(rect).astype(np.float32)
    return box4, float(w), float(h)


def _bin_aitod(sqrt_area: float) -> str:
    if sqrt_area < 8.0:
        return "vt"
    if sqrt_area < 16.0:
        return "t"
    if sqrt_area < 32.0:
        return "s"
    return "m"


def _bin_soda(sqrt_area: float) -> str:
    if sqrt_area <= 12.0:
        return "eS"
    if sqrt_area <= 20.0:
        return "rS"
    if sqrt_area <= 32.0:
        return "gS"
    return "Normal"


def _classify_ann_member_split(arcname: str) -> str:
    """Resolve annotation zip member split strictly (`<split>/<name>.json` or `<prefix>/<split>/<name>.json`)."""
    parts = [pt for pt in arcname.replace("\\", "/").split("/") if pt]
    if len(parts) < 2:
        raise RuntimeError(f"Unrecognized flat annotation path without split directory: {arcname!r}")
    sp = parts[-2].lower()
    if sp not in ("train", "val", "test"):
        raise RuntimeError(f"Unrecognized annotation split directory {sp!r} in {arcname!r}")
    return sp


def verify_soda_archives(ann_zip: Path, img_zip: Path, verify_sha256: bool = True) -> Dict[str, Any]:
    """Enumerate `Annotations.zip` & `Images.zip`, require non-empty valid splits & unique stems, lock `test`."""
    if not ann_zip.exists():
        raise FileNotFoundError(f"Missing SODA-A Annotations archive: {ann_zip}")
    if not img_zip.exists():
        raise FileNotFoundError(f"Missing SODA-A Images archive: {img_zip}")

    ann_sha = sha256_file(ann_zip) if verify_sha256 else None
    img_sha = sha256_file(img_zip) if verify_sha256 else None
    if verify_sha256:
        if ann_sha != SODA_EXPECTED_SHA256["Annotations.zip"]:
            raise RuntimeError(f"Annotations.zip SHA256 mismatch: {ann_sha} != {SODA_EXPECTED_SHA256['Annotations.zip']}")
        if img_sha != SODA_EXPECTED_SHA256["Images.zip"]:
            raise RuntimeError(f"Images.zip SHA256 mismatch: {img_sha} != {SODA_EXPECTED_SHA256['Images.zip']}")

    split_members: Dict[str, Dict[str, str]] = {"train": {}, "val": {}, "test": {}}
    with zipfile.ZipFile(ann_zip, "r") as zf_ann:
        for info in zf_ann.infolist():
            if info.is_dir():
                continue
            low = info.filename.replace("\\", "/")
            if not low.lower().endswith(".json"):
                continue
            sp = _classify_ann_member_split(low)
            stem = Path(low).stem
            if stem in split_members[sp]:
                raise RuntimeError(f"Duplicate JSON stem {stem!r} inside split={sp!r}")
            split_members[sp][stem] = info.filename

    tr_s, va_s, te_s = set(split_members["train"]), set(split_members["val"]), set(split_members["test"])
    if not tr_s or not va_s or not te_s:
        raise RuntimeError(
            f"Refusing SODA-A layout with empty split(s): train={len(tr_s)}, val={len(va_s)}, test={len(te_s)}"
        )
    if tr_s & va_s:
        raise RuntimeError(f"FATAL SODA-A train/val stem overlap: {len(tr_s & va_s)}")
    if (tr_s | va_s) & te_s:
        raise RuntimeError(f"FATAL SODA-A trainval/test stem overlap: {len((tr_s | va_s) & te_s)}")

    img_members: Dict[str, str] = {}
    with zipfile.ZipFile(img_zip, "r") as zf_img:
        for info in zf_img.infolist():
            if info.is_dir():
                continue
            low = info.filename.replace("\\", "/")
            ext = Path(low).suffix.lower()
            if ext not in (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"):
                continue
            parts = [pt for pt in low.split("/") if pt]
            stem = Path(low).stem
            if stem in img_members:
                raise RuntimeError(f"Duplicate image stem {stem!r} in Images.zip: {img_members[stem]!r} vs {info.filename!r}")
            if len(parts) >= 2 and parts[-2].lower() in ("train", "val", "test"):
                img_sp = parts[-2].lower()
                if (img_sp == "train" and stem not in tr_s) or (img_sp == "val" and stem not in va_s) or (img_sp == "test" and stem not in te_s):
                    raise RuntimeError(f"Image split mismatch in Images.zip: {info.filename!r} disagrees with Annotations.zip")
            img_members[stem] = info.filename

    missing_tr = sorted(s for s in tr_s if s not in img_members)
    missing_va = sorted(s for s in va_s if s not in img_members)
    if missing_tr or missing_va:
        raise RuntimeError(f"Missing SODA-A images in Images.zip: train_missing={len(missing_tr)}, val_missing={len(missing_va)}")

    return {
        "ann_zip": str(ann_zip),
        "img_zip": str(img_zip),
        "ann_sha256": ann_sha,
        "img_sha256": img_sha,
        "verify_sha256": verify_sha256,
        "test_split_locked": True,
        "test_labels_read": False,
        "test_extracted": False,
        "counts": {
            "train": len(tr_s),
            "val": len(va_s),
            "test_locked": len(te_s),
            "images_total": len(img_members),
        },
        "overlap_checks": {
            "train_val_stem_overlap": 0,
            "trainval_test_stem_overlap": 0,
        },
        "split_members": split_members,
        "img_members": img_members,
    }


def _extract_poly_coords(ann: Dict[str, Any]) -> Optional[np.ndarray]:
    """Extract `(N, 2)` polygon vertices supporting both flat `[x1, y1, ...]` and nested `[[x1, y1], ...]`."""
    for key in ("poly", "segmentation"):
        val = ann.get(key)
        if val is None:
            continue
        if key == "segmentation" and isinstance(val, list) and val and isinstance(val[0], list):
            # Support COCO `[[x1, y1, ...]]` AND nested vertex list `[[x1, y1], [x2, y2], ...]`
            if len(val) >= 3 and all(isinstance(pt, (list, tuple)) and len(pt) == 2 and all(isinstance(v, (int, float)) for v in pt) for pt in val):
                cand = val
            elif len(val) == 1 and isinstance(val[0], list):
                cand = val[0]
            else:
                cand = val[0]
        else:
            cand = val
        try:
            arr = np.asarray(cand, dtype=np.float32)
        except Exception:
            return None
        if arr.ndim == 2 and arr.shape[1] == 2 and arr.shape[0] >= 3 and np.isfinite(arr).all():
            return arr
        if arr.ndim == 1 and arr.size >= 6 and arr.size % 2 == 0 and np.isfinite(arr).all():
            return arr.reshape(-1, 2)
    return None


def _parse_soda_json_objects(
    raw_json: Dict[str, Any],
    split_cats: Dict[int, str],
    poly_area_fn,
    cid_to_idx: Optional[Dict[int, int]] = None,
) -> Tuple[List[Tuple[Optional[int], int, np.ndarray, float]], Dict[str, int], Optional[Tuple[int, int]]]:
    """Single shared SODA-A parser & ignore rule used identically by audit and tile conversion."""
    local_cats = dict(split_cats)
    for cat in raw_json.get("categories", []):
        cid = int(cat["id"])
        cname = str(cat["name"])
        local_cats[cid] = cname
        split_cats[cid] = cname

    wh = None
    im_meta = raw_json.get("images")
    if isinstance(im_meta, list):
        im_meta = im_meta[0] if im_meta else {}
    if isinstance(im_meta, dict) and "width" in im_meta and "height" in im_meta:
        wh = (int(im_meta["width"]), int(im_meta["height"]))

    cnt = Counter()
    valid_objs: List[Tuple[Optional[int], int, np.ndarray, float]] = []
    for ann in raw_json.get("annotations", []):
        cnt["raw_annotations"] += 1
        cid_raw = ann.get("category_id")
        cname = str(ann.get("category_name") or local_cats.get(cid_raw, "")).lower()
        if int(ann.get("ignore", 0)) > 0 or int(ann.get("iscrowd", 0)) > 0 or int(ann.get("difficult", 0)) > 0:
            cnt["ignored_flag"] += 1
            continue
        if cname in IGNORE_CATEGORY_NAMES:
            cnt["ignored_category"] += 1
            continue
        if cid_raw is None:
            raise RuntimeError(f"Non-ignored SODA-A annotation missing category_id: {ann}")
        cid_int = int(cid_raw)
        mapped_idx = None
        if cid_to_idx is not None:
            if cid_int not in cid_to_idx:
                raise RuntimeError(f"Unmapped SODA-A category_id={cid_int} (name={cname!r}); known={sorted(cid_to_idx)}")
            mapped_idx = cid_to_idx[cid_int]
        pts = _extract_poly_coords(ann)
        if pts is None:
            cnt["invalid_geometry"] += 1
            continue
        area = float(poly_area_fn(pts))
        if area <= 1e-3:
            cnt["zero_area_poly"] += 1
            continue
        cnt["valid_evaluable"] += 1
        valid_objs.append((mapped_idx, cid_int, pts, area))

    return valid_objs, dict(cnt), wh


def _summarize_ious(vals: List[float]) -> Dict[str, Any]:
    if not vals:
        return {"count": 0}
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "count": int(len(arr)),
        "mean": round(float(arr.mean()), 6),
        "median": round(float(np.median(arr)), 6),
        "p05": round(float(np.percentile(arr, 5.0)), 6),
        "p01": round(float(np.percentile(arr, 1.0)), 6),
        "min": round(float(arr.min()), 6),
        "frac_lt_099": round(float((arr < 0.99).mean()), 6),
        "frac_lt_095": round(float((arr < 0.95).mean()), 6),
        "frac_lt_090": round(float((arr < 0.90).mean()), 6),
    }


def audit_soda_a_cpu(
    ann_zip: Path,
    img_zip: Path,
    aitod_trainval_zip: Optional[Path] = None,
    verify_sha256: bool = True,
    max_imgs_audit: Optional[int] = None,
) -> Dict[str, Any]:
    """Audit SODA-A (`train` & `val` ONLY, `test` locked): schema, poly-vs-OBB loss, and duplicate overlap."""
    t0 = time.monotonic()
    arch = verify_soda_archives(ann_zip, img_zip, verify_sha256=verify_sha256)
    backend_name, poly_area_fn, poly_iou_fn, _ = _make_poly_backend()

    cat_by_split: Dict[str, Dict[int, str]] = {"train": {}, "val": {}}
    anns_stats: Dict[str, Dict[str, int]] = {}
    ious_all: List[float] = []
    ious_by_aitod_bin: Dict[str, List[float]] = defaultdict(list)
    ious_by_soda_bin: Dict[str, List[float]] = defaultdict(list)
    json_wh: Dict[str, Tuple[int, int]] = {}

    with zipfile.ZipFile(ann_zip, "r") as zf_ann:
        for split in ("train", "val"):
            stems_list = sorted(arch["split_members"][split])
            if max_imgs_audit is not None:
                stems_list = stems_list[:max_imgs_audit]
            st_cnt = Counter()
            for stem in stems_list:
                raw = json.loads(zf_ann.read(arch["split_members"][split][stem]).decode("utf-8"))
                objs, obj_cnt, wh = _parse_soda_json_objects(raw, cat_by_split[split], poly_area_fn, cid_to_idx=None)
                for k, v in obj_cnt.items():
                    st_cnt[k] += v
                if wh is not None:
                    json_wh[stem] = wh
                for _midx, _cid, pts, area in objs:
                    obb4, _w, _h = fit_obb_from_poly(pts)
                    iou = poly_iou_fn(pts, obb4)
                    ious_all.append(iou)
                    s_len = math.sqrt(area)
                    ious_by_aitod_bin[_bin_aitod(s_len)].append(iou)
                    ious_by_soda_bin[_bin_soda(s_len)].append(iou)
            anns_stats[split] = dict(st_cnt)

    all_cats = dict(cat_by_split["train"])
    all_cats.update(cat_by_split["val"])
    non_ignore = sorted((cid, name) for cid, name in all_cats.items() if name.lower() not in IGNORE_CATEGORY_NAMES)
    cid_to_idx = {cid: idx for idx, (cid, _) in enumerate(non_ignore)}
    names_list = [name for _, name in non_ignore]

    img_audit: Dict[str, Any] = {"train": {}, "val": {}}
    split_shas: Dict[str, set] = {"train": set(), "val": set()}
    split_hashes: Dict[str, List[int]] = {"train": [], "val": []}
    wh_mismatches: List[str] = []

    with zipfile.ZipFile(img_zip, "r") as zf_img:
        for split in ("train", "val"):
            stems_list = sorted(arch["split_members"][split])
            if max_imgs_audit is not None:
                stems_list = stems_list[:max_imgs_audit]
            dim_counts = Counter()
            for stem in stems_list:
                img_bytes = zf_img.read(arch["img_members"][stem])
                f_sha = sha256_bytes(img_bytes)
                split_shas[split].add(f_sha)
                with Image.open(io.BytesIO(img_bytes)) as im:
                    w, h = im.size
                    gray = np.asarray(im.convert("L"), dtype=np.uint8)
                dim_counts[f"{w}x{h}"] += 1
                if stem in json_wh and json_wh[stem] != (w, h):
                    wh_mismatches.append(f"{stem}:{json_wh[stem]}vs{(w, h)}")
                split_hashes[split].append(compute_dhash64_gray(gray))
            img_audit[split] = {"n_checked": len(stems_list), "dims_top5": dim_counts.most_common(5)}

    tr_va_exact_dups = len(split_shas["train"] & split_shas["val"])
    tr_va_dhash = min_hamming_dhash(
        np.asarray(split_hashes["val"], dtype=np.uint64),
        np.asarray(split_hashes["train"], dtype=np.uint64),
        max_dist_track=2,
    )

    cross_aitod = {"checked": False, "reason": "no aitod_trainval_zip provided or file missing"}
    if aitod_trainval_zip is not None and aitod_trainval_zip.exists():
        ai_shas = set()
        ai_hashes: List[int] = []
        with zipfile.ZipFile(aitod_trainval_zip, "r") as zf_ai:
            ai_mems = [
                inf for inf in zf_ai.infolist()
                if (not inf.is_dir()) and Path(inf.filename).suffix.lower() in (".png", ".jpg", ".jpeg")
                and "test" not in Path(inf.filename.lower()).parts
            ]
            for inf in ai_mems:
                b = zf_ai.read(inf.filename)
                ai_shas.add(sha256_bytes(b))
                with Image.open(io.BytesIO(b)) as im:
                    gray = np.asarray(im.convert("L"), dtype=np.uint8)
                ai_hashes.append(compute_dhash64_gray(gray))
        soda_all_shas = split_shas["train"] | split_shas["val"]
        soda_all_hashes = np.asarray(split_hashes["train"] + split_hashes["val"], dtype=np.uint64)
        dh_cross = min_hamming_dhash(soda_all_hashes, np.asarray(ai_hashes, dtype=np.uint64), max_dist_track=2)
        cross_aitod = {
            "checked": True,
            "aitod_zip": str(aitod_trainval_zip),
            "n_aitod_imgs": len(ai_hashes),
            "exact_sha256_overlap": len(soda_all_shas & ai_shas),
            "dhash_full_scene_scan": dh_cross,
        }

    return {
        "schema": "soda-a-audit/v1",
        "poly_backend": backend_name,
        "archives": {k: v for k, v in arch.items() if k not in ("split_members", "img_members")},
        "categories": {
            "raw_by_split": cat_by_split,
            "nc": len(names_list),
            "names": names_list,
            "cid_to_idx": {str(k): v for k, v in cid_to_idx.items()},
        },
        "annotations": anns_stats,
        "poly_vs_minarearect_obb_iou": {
            "overall": _summarize_ious(ious_all),
            "by_aitod_size": {k: _summarize_ious(ious_by_aitod_bin[k]) for k in ("vt", "t", "s", "m")},
            "by_soda_size": {k: _summarize_ious(ious_by_soda_bin[k]) for k in ("eS", "rS", "gS", "Normal")},
        },
        "image_integrity": {
            "splits": img_audit,
            "wh_mismatches_count": len(wh_mismatches),
            "wh_mismatches_sample": wh_mismatches[:10],
            "train_val_exact_sha256_dups": tr_va_exact_dups,
            "train_val_dhash_scan": tr_va_dhash,
        },
        "cross_dataset_aitod_woX": cross_aitod,
        "elapsed_sec": round(time.monotonic() - t0, 2),
    }


def build_soda_a_tiles(
    ann_zip: Path,
    img_zip: Path,
    out_dir: Path,
    tile_size: int = 800,
    overlap: int = 200,
    min_iof: float = 0.70,
    min_side_px: float = 2.0,
    tile_ext: str = ".jpg",
    jpg_quality: int = 95,
    verify_sha256: bool = True,
    aitod_trainval_zip: Optional[Path] = None,
    pack_zip_path: Optional[Path] = None,
    max_imgs_per_split: Optional[int] = None,
    audit_report: Optional[Dict[str, Any]] = None,
    overwrite: bool = True,
) -> Dict[str, Any]:
    """Convert SODA-A `train` & `val` (`test` STRICTLY LOCKED) into orthogonal `800x800` YOLO OBB + true-poly `val` GTs."""
    t0 = time.monotonic()
    arch = verify_soda_archives(ann_zip, img_zip, verify_sha256=verify_sha256)
    audit = audit_report if audit_report is not None else audit_soda_a_cpu(
        ann_zip, img_zip, aitod_trainval_zip=None, verify_sha256=False, max_imgs_audit=max_imgs_per_split
    )
    cid_to_idx = {int(k): int(v) for k, v in audit["categories"]["cid_to_idx"].items()}
    names_list = list(audit["categories"]["names"])
    _, poly_area_fn, _, clip_fn = _make_poly_backend()

    stride = int(tile_size) - int(overlap)
    assert stride > 0, f"tile_size ({tile_size}) must exceed overlap ({overlap})"
    if out_dir.exists():
        if overwrite:
            shutil.rmtree(out_dir)
        elif any(out_dir.iterdir()):
            raise RuntimeError(f"Output directory not empty and overwrite=False: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)
    for sp in ("train", "val"):
        (out_dir / "images" / sp).mkdir(parents=True, exist_ok=True)
        (out_dir / "labels" / sp).mkdir(parents=True, exist_ok=True)
    val_poly_dir = out_dir / "val_poly_gt"
    val_poly_dir.mkdir(parents=True, exist_ok=True)

    written_rels: List[str] = []
    conv_stats: Dict[str, Dict[str, int]] = {}
    tile_hashes: List[int] = []
    cat_seen: Dict[str, Dict[int, str]] = {"train": {}, "val": {}}

    with zipfile.ZipFile(ann_zip, "r") as zf_ann, zipfile.ZipFile(img_zip, "r") as zf_img:
        for split in ("train", "val"):
            assert split != "test"
            cnt = Counter()
            stems_list = sorted(arch["split_members"][split])
            if max_imgs_per_split is not None:
                stems_list = stems_list[:max_imgs_per_split]

            for stem in stems_list:
                raw = json.loads(zf_ann.read(arch["split_members"][split][stem]).decode("utf-8"))
                objs, obj_cnt, _ = _parse_soda_json_objects(raw, cat_seen[split], poly_area_fn, cid_to_idx=cid_to_idx)
                for k, v in obj_cnt.items():
                    cnt[k] += v

                with Image.open(io.BytesIO(zf_img.read(arch["img_members"][stem]))) as im:
                    rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
                h_im, w_im = rgb.shape[:2]

                xs = sorted(set(list(range(0, max(w_im - tile_size, 0) + 1, stride)) + [max(w_im - tile_size, 0)]))
                ys = sorted(set(list(range(0, max(h_im - tile_size, 0) + 1, stride)) + [max(h_im - tile_size, 0)]))

                for y0 in ys:
                    for x0 in xs:
                        t_stem = f"{stem}__{x0}_{y0}"
                        x1, y1 = min(x0 + tile_size, w_im), min(y0 + tile_size, h_im)
                        patch = np.zeros((tile_size, tile_size, 3), dtype=np.uint8)
                        patch[0 : y1 - y0, 0 : x1 - x0, :] = rgb[y0:y1, x0:x1, :]

                        lbl_lines: List[str] = []
                        poly_gt_records: List[Dict[str, Any]] = []
                        for cls_id, _raw_cid, pts, _area in objs:
                            loc_pts, iof = clip_fn(pts, float(x0), float(y0), float(x0 + tile_size), float(y0 + tile_size))
                            if loc_pts is None or iof < min_iof:
                                if iof > 0.0:
                                    cnt["dropped_edge_iof"] += 1
                                continue
                            obb4, obb_w, obb_h = fit_obb_from_poly(loc_pts)
                            if min(obb_w, obb_h) < min_side_px:
                                cnt["dropped_tiny_lt2px"] += 1
                                continue
                            # Do NOT independently clamp corners outside the tile (would shear a rectangle)!
                            if float(obb4.min()) < -1e-3 or float(obb4.max()) > float(tile_size) + 1e-3:
                                cnt["dropped_obb_outside_tile"] += 1
                                continue
                            obb_safe = np.clip(obb4, 0.0, float(tile_size))
                            norm_coords = obb_safe / float(tile_size)
                            flat = " ".join(f"{float(v):.6f}" for v in norm_coords.reshape(-1))
                            lbl_lines.append(f"{cls_id} {flat}")
                            cnt["kept_instances"] += 1
                            if split == "val":
                                poly_gt_records.append(
                                    {
                                        "class_id": cls_id,
                                        "class_name": names_list[cls_id],
                                        "poly": np.round(loc_pts, 2).reshape(-1).tolist(),
                                        "obb4": np.round(obb_safe, 2).reshape(-1).tolist(),
                                        "iof": round(iof, 4),
                                    }
                                )

                        img_rel = f"images/{split}/{t_stem}{tile_ext}"
                        lbl_rel = f"labels/{split}/{t_stem}.txt"
                        img_out = out_dir / img_rel
                        if tile_ext.lower() in (".jpg", ".jpeg"):
                            Image.fromarray(patch, mode="RGB").save(img_out, format="JPEG", quality=int(jpg_quality))
                        else:
                            Image.fromarray(patch, mode="RGB").save(img_out, format="PNG")
                        (out_dir / lbl_rel).write_text("\n".join(lbl_lines) + ("\n" if lbl_lines else ""), encoding="utf-8")
                        written_rels.extend([img_rel, lbl_rel])

                        if split == "val":
                            pgt_rel = f"val_poly_gt/{t_stem}.json"
                            (out_dir / pgt_rel).write_text(json.dumps({"stem": t_stem, "objects": poly_gt_records}), encoding="utf-8")
                            written_rels.append(pgt_rel)
                            tile_hashes.append(dhash64_from_rgb(patch))
                        cnt["tiles_total"] += 1
                        if lbl_lines:
                            cnt["tiles_nonempty"] += 1

            # Verify unified parser produced exact same valid_evaluable count as audit
            audit_valid = (audit.get("annotations") or {}).get(split, {}).get("valid_evaluable")
            if audit_valid is not None and cnt["valid_evaluable"] != int(audit_valid):
                raise RuntimeError(f"Audit-vs-conversion valid count mismatch on {split}: {cnt['valid_evaluable']} vs {audit_valid}")
            conv_stats[split] = dict(cnt)

    names_yaml = "\n".join(f"  {idx}: {nm}" for idx, nm in enumerate(names_list))
    yaml_txt = (
        f"path: {out_dir.as_posix()}\n"
        f"train: images/train\n"
        f"val: images/val\n"
        f"nc: {len(names_list)}\n"
        f"names:\n{names_yaml}\n"
    )
    (out_dir / "soda_a.yaml").write_text(yaml_txt, encoding="utf-8")
    written_rels.append("soda_a.yaml")

    tiled_cross = None
    if aitod_trainval_zip is not None and aitod_trainval_zip.exists() and tile_hashes:
        ai_hashes = []
        with zipfile.ZipFile(aitod_trainval_zip, "r") as zf_ai:
            for inf in zf_ai.infolist():
                if inf.is_dir() or Path(inf.filename).suffix.lower() not in (".png", ".jpg", ".jpeg"):
                    continue
                if "test" in Path(inf.filename.lower()).parts:
                    continue
                with Image.open(io.BytesIO(zf_ai.read(inf.filename))) as im:
                    ai_hashes.append(compute_dhash64_gray(np.asarray(im.convert("L"), dtype=np.uint8)))
        tiled_cross = min_hamming_dhash(np.asarray(tile_hashes, dtype=np.uint64), np.asarray(ai_hashes, dtype=np.uint64), max_dist_track=2)

    # Write conversion manifest BEFORE packing so zip includes the manifest and only current-run files!
    manifest = {
        "schema": "soda-a-yolo800/v1",
        "test_split_locked": True,
        "test_extracted": False,
        "tile_params": {"tile_size": tile_size, "overlap": overlap, "min_iof": min_iof, "min_side_px": min_side_px, "tile_ext": tile_ext},
        "conversion_stats": conv_stats,
        "tiled_val_vs_aitod_dhash": tiled_cross,
        "n_files_written": len(written_rels) + 1,
        "elapsed_sec": round(time.monotonic() - t0, 2),
    }
    man_rel = "SODA_A_CONVERSION_MANIFEST.json"
    (out_dir / man_rel).write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    written_rels.append(man_rel)

    if pack_zip_path is not None:
        pack_zip_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_z = pack_zip_path.with_suffix(".zip.tmp")
        if tmp_z.exists():
            tmp_z.unlink()
        with zipfile.ZipFile(tmp_z, "w", compression=zipfile.ZIP_STORED) as zf_out:
            for rel in sorted(written_rels):
                assert "test" not in rel.lower().split("/"), f"Refusing to pack test path: {rel}"
                zf_out.write(out_dir / rel, arcname=rel)
        with zipfile.ZipFile(tmp_z, "r") as zf_chk:
            bad = zf_chk.testzip()
            if bad is not None:
                raise RuntimeError(f"Packed SODA-A zip testzip failed: {bad}")
        tmp_z.replace(pack_zip_path)
        zip_sha = sha256_file(pack_zip_path)
        sidecar = Path(str(pack_zip_path) + ".sha256")
        sidecar.write_text(f"{zip_sha}  {pack_zip_path.name}\n", encoding="utf-8")
        manifest["packed_zip"] = {"zip_path": str(pack_zip_path), "sha256_sidecar": str(sidecar), "n_members": len(written_rels), "sha256": zip_sha}

    return manifest


def self_test():
    # 1. Verify exact min_hamming_dhash count >= 50 (no cap bug!)
    dh_all = min_hamming_dhash(np.zeros(8, dtype=np.uint64), np.zeros(8, dtype=np.uint64))
    assert dh_all["n_le_max_dist"] == 64 and len(dh_all["matches_sample"]) == 50, dh_all

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        ann_z = td_p / "Annotations.zip"
        img_z = td_p / "Images.zip"
        ai_z = td_p / "aitod_wox.zip"

        rng = np.random.default_rng(123)
        im_tr = rng.integers(0, 255, (1000, 1000, 3), dtype=np.uint8)
        im_va = rng.integers(0, 255, (1000, 1000, 3), dtype=np.uint8)
        im_te = rng.integers(0, 255, (1000, 1000, 3), dtype=np.uint8)

        def _img_bytes(arr, fmt="JPEG"):
            buf = io.BytesIO()
            Image.fromarray(arr, mode="RGB").save(buf, format=fmt)
            return buf.getvalue()

        with zipfile.ZipFile(img_z, "w") as zf:
            zf.writestr("00001.jpg", _img_bytes(im_tr))
            zf.writestr("00002.jpg", _img_bytes(im_va))
            zf.writestr("00003.jpg", _img_bytes(im_te))

        # Test nested `poly: [[x,y], ...]`, `ignore=1`, `background` category, skewed trapezoid, AND boundary triangle whose minAreaRect overshoots tile [0,800]
        cats = [{"id": 1, "name": "airplane"}, {"id": 2, "name": "ship"}, {"id": 3, "name": "background"}]
        tr_json = {
            "images": {"id": 1, "width": 1000, "height": 1000},
            "categories": cats,
            "annotations": [
                {"id": 1, "category_id": 1, "poly": [[100, 100], [120, 100], [120, 110], [100, 110]], "ignore": 0},
                {"id": 2, "category_id": 2, "poly": [200, 200, 210, 200, 210, 210, 200, 210], "ignore": 1},
                {"id": 3, "category_id": 3, "poly": [300, 300, 310, 300, 310, 310, 300, 310], "ignore": 0},
                {"id": 4, "category_id": 2, "poly": [0, 2, 2, 0, 8, 5, 6, 7], "ignore": 0},
            ],
        }
        va_json = {
            "images": {"id": 2, "width": 1000, "height": 1000},
            "categories": cats,
            "annotations": [
                {"id": 5, "category_id": 2, "poly": [100, 100, 140, 100, 125, 116, 110, 116], "ignore": 0},
            ],
        }
        te_json = {
            "images": {"id": 3, "width": 1000, "height": 1000},
            "categories": cats,
            "annotations": [{"id": 99, "category_id": 1, "poly": [10, 10, 20, 10, 20, 20, 10, 20], "ignore": 0}],
        }
        with zipfile.ZipFile(ann_z, "w") as zf:
            zf.writestr("Annotations/train/00001.json", json.dumps(tr_json))
            zf.writestr("Annotations/val/00002.json", json.dumps(va_json))
            zf.writestr("Annotations/test/00003.json", json.dumps(te_json))

        with zipfile.ZipFile(ai_z, "w") as zf:
            zf.writestr("trainval/00002_crop.png", _img_bytes(im_va[:800, :800], fmt="PNG"))

        audit = audit_soda_a_cpu(ann_z, img_z, aitod_trainval_zip=ai_z, verify_sha256=False)
        assert audit["archives"]["test_split_locked"] is True and audit["archives"]["test_labels_read"] is False
        assert "background" not in [n.lower() for n in audit["categories"]["names"]]
        assert audit["annotations"]["train"]["ignored_flag"] == 1 and audit["annotations"]["train"]["ignored_category"] == 1
        assert audit["annotations"]["train"]["valid_evaluable"] == 2

        out_tiles = td_p / "soda_tiles"
        pack_z = td_p / "soda_pack.zip"
        conv = build_soda_a_tiles(
            ann_z, img_z, out_tiles, tile_size=800, overlap=200, verify_sha256=False,
            aitod_trainval_zip=ai_z, pack_zip_path=pack_z, audit_report=audit,
        )
        assert conv["test_split_locked"] is True and conv["test_extracted"] is False
        assert conv["conversion_stats"]["train"].get("dropped_obb_outside_tile", 0) >= 1
        assert conv["tiled_val_vs_aitod_dhash"]["min_hamming"] == 0
        with zipfile.ZipFile(pack_z, "r") as zf_chk:
            assert "SODA_A_CONVERSION_MANIFEST.json" in zf_chk.namelist()
        assert Path(str(pack_z) + ".sha256").exists()

        # Verify ALL written YOLO OBB rectangles remain strictly orthogonal (zero corner-clamp shearing!)
        for lf in list((out_tiles / "labels" / "train").glob("*.txt")) + list((out_tiles / "labels" / "val").glob("*.txt")):
            for ln in lf.read_text(encoding="utf-8").splitlines():
                vals = [float(x) for x in ln.split()[1:]]
                assert len(vals) == 8 and all(0.0 <= v <= 1.0 for v in vals), ln
                pts = np.asarray(vals, dtype=np.float64).reshape(4, 2) * 800.0
                e1 = pts[1] - pts[0]
                e2 = pts[2] - pts[1]
                cos_ang = abs(float(np.dot(e1, e2))) / max(float(np.linalg.norm(e1) * np.linalg.norm(e2)), 1e-9)
                assert cos_ang < 1e-2, f"Non-orthogonal sheared OBB detected! cos={cos_ang}, pts={pts.tolist()}"

        # G2 Counter-tests: empty test split, unrecognized json split, duplicate image stem, and stem overlap MUST raise
        for bad_kind in ("missing_test", "bad_split_dir", "dup_img_stem", "train_test_overlap"):
            bad_ann = td_p / f"{bad_kind}_ann.zip"
            bad_img = img_z
            with zipfile.ZipFile(bad_ann, "w") as zf:
                zf.writestr("train/00001.json", json.dumps(tr_json))
                zf.writestr("val/00002.json", json.dumps(va_json))
                if bad_kind == "bad_split_dir":
                    zf.writestr("other/00003.json", json.dumps(te_json))
                elif bad_kind == "train_test_overlap":
                    zf.writestr("test/00001.json", json.dumps(te_json))
                elif bad_kind == "dup_img_stem":
                    zf.writestr("test/00003.json", json.dumps(te_json))
            if bad_kind == "dup_img_stem":
                bad_img = td_p / "dup_img.zip"
                with zipfile.ZipFile(bad_img, "w") as zf:
                    zf.writestr("train/00001.jpg", _img_bytes(im_tr))
                    zf.writestr("test/00001.jpg", _img_bytes(im_te))
                    zf.writestr("val/00002.jpg", _img_bytes(im_va))
                    zf.writestr("test/00003.jpg", _img_bytes(im_te))
            raised = False
            try:
                verify_soda_archives(bad_ann, bad_img, verify_sha256=False)
            except RuntimeError:
                raised = True
            assert raised, f"verify_soda_archives failed to reject {bad_kind}!"

    print("PREPARE_SODA_A_CPU SELF-TEST PASSED: dhash64_exact, unified_parser, orthogonal_obb_no_shear, local_zip_manifest, g2_4way_reject")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ann-zip", default="/content/drive/MyDrive/NCKH/data/soda_a/Annotations.zip")
    p.add_argument("--img-zip", default="/content/drive/MyDrive/NCKH/data/soda_a/Images.zip")
    p.add_argument("--aitod-trainval-zip", default="/content/drive/MyDrive/NCKH/data/aitod_wo_xview_trainval_imgs.zip")
    p.add_argument("--audit-out", default="/content/drive/MyDrive/NCKH/data/soda_a/SODA_A_AUDIT_MANIFEST.json")
    p.add_argument("--tiles-out", default="/content/soda_a_yolo800")
    p.add_argument("--pack-zip", default="/content/soda_a_yolo800_trainval.zip")
    p.add_argument("--tile-size", type=int, default=800)
    p.add_argument("--overlap", type=int, default=200)
    p.add_argument("--min-iof", type=float, default=0.70)
    p.add_argument("--tile-ext", choices=[".jpg", ".png"], default=".jpg")
    p.add_argument("--skip-sha256", action="store_true")
    p.add_argument("--audit-only", action="store_true")
    p.add_argument("--build-tiles", action="store_true")
    p.add_argument("--self-test", action="store_true")
    a = p.parse_args()

    if a.self_test:
        self_test()
        return

    ai_p = Path(a.aitod_trainval_zip) if a.aitod_trainval_zip else None
    audit = audit_soda_a_cpu(
        Path(a.ann_zip), Path(a.img_zip), aitod_trainval_zip=ai_p, verify_sha256=not a.skip_sha256
    )
    out_man = Path(a.audit_out)
    out_man.parent.mkdir(parents=True, exist_ok=True)
    tmp_m = out_man.with_suffix(".json.tmp")
    tmp_m.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    tmp_m.replace(out_man)
    print(f"Wrote SODA-A audit manifest: {out_man}", flush=True)

    if a.build_tiles and not a.audit_only:
        pack_p = Path(a.pack_zip) if a.pack_zip else None
        conv = build_soda_a_tiles(
            Path(a.ann_zip),
            Path(a.img_zip),
            Path(a.tiles_out),
            tile_size=a.tile_size,
            overlap=a.overlap,
            min_iof=a.min_iof,
            tile_ext=a.tile_ext,
            verify_sha256=False,
            aitod_trainval_zip=ai_p,
            pack_zip_path=pack_p,
            audit_report=audit,
            overwrite=True,
        )
        print("SODA-A CONVERSION DONE:", json.dumps(conv, indent=2), flush=True)


if __name__ == "__main__":
    main()
