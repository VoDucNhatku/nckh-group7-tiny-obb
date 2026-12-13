"""Step-6A Zero-Training Mechanistic Audit & Falsification Suite (`AI-TOD-R woX val` ONLY).

Implements the hardened, pre-registered Step-6A protocol (`experiments/q1-obs-erf/step6a_protocol.md`)
incorporating all 22 fixes from the independent `gpt-6.2-astra` audit:
  - Strict symlink-resolved `test`-split block + `dataset_manifest.json` stem-hash verification + `/content/aitodr/labels_dota_val` default.
  - M-6A.1 (`--extract-soda-manifest`, `--reconcile-gt`, `--nms-parity`):
      Checks zip central directory BEFORE reading `SODA_A_CONVERSION_MANIFEST.json`; exact ID-level GT
      reconciliation against `ek.load_gt` & `geometry.read_dota_label`; Step-5 `nms_12k` official-cache
      `< 1e-4` parity + single multinomial weight matrix `W` across all 7 metrics + LetterBoxed stepwise NMS ablation.
  - M-6A.2 (`--c11x-audit`):
      Existing C11x `A0`/`A2` checkpoints (`seeds 1..3` exploratory vs `4..5` replication strictly separated);
      PR-integrated `AP50_vt`/`AP75_vt` + official `AP_vt`; LetterBox-aligned raw `stage 1` (`cov`) vs official
      `YOLO.predict(conf=0.001)` `stages 2..4` (`post >= cls >= matched_1to1`); strict common-support `F1` DiD.
  - M-6A.3 (inside `--c11x-audit`):
      Canonical `180 deg` elongated (`aspect >= 1.2`) vs `90 deg` near-square (`aspect < 1.2`) angle error;
      full-image unique-assignment single-component oracle re-matching at both `0.25` & `0.05` across `vt/t/s/m`.
  - M-6A.4 (`--shift-audit`):
      Upfront 1-pass ETA feasibility guard; two-cycle zero-interpolation integer shifts (`0..7` & `8..15`)
      vs same-phase drift (`{0,8,16,32}`) on `[48, 752]` interior GTs vs strict `[32, 64)` `m` control;
      GT-phase-binned P3 anchor pull correlation.
  - `--summarize`:
      Validates `STEP6_SMOKE_CACHE.json` consistency & evaluates locked gates `F1`, `F2`, `F3`.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import inspect
import json
import math
import os
import shutil
import sys
import tempfile
import time
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import pandas as pd
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from stage2_s17_diag import (  # noqa: E402
    METRICS_7,
    _load_gt_safe,
    block_rotated_nms_probiou,
    poly8_to_xywhr_np,
    sanitize_json,
    sha256_file,
    write_json_strict,
    xywhr_to_poly8_np,
)
from stage4_step2_train import (  # noqa: E402
    collect_hardware_provenance,
    validate_gpu_name_guard,
)
from step5_train_gate import (  # noqa: E402
    _eval_preds_official,
    _make_poly_iou_backend,
    _max_finite_abs_diff,
)

CLASSES = ("airplane", "bridge", "storage-tank", "ship", "swimming-pool", "vehicle", "person", "wind-mill")
ALL_IOU_THRESHOLDS = (0.50, 0.75)
CYCLE1_SHIFTS = (0, 1, 2, 3, 4, 5, 6, 7)
CYCLE2_SHIFTS = (8, 9, 10, 11, 12, 13, 14, 15)
DRIFT_SHIFTS = (0, 8, 16, 32)
SHIFT_VALS = tuple(sorted(set(CYCLE1_SHIFTS) | set(CYCLE2_SHIFTS) | set(DRIFT_SHIFTS)))
COHORT_SPECS = {"seeds_1_to_3": [1, 2, 3], "seeds_4_to_5": [4, 5]}
STEP6A_CODE_SHA256 = sha256_file(Path(__file__).resolve())


def assert_not_test_path(path: Path, label: str = "path") -> None:
    """Fail fast if unresolved OR symlink-resolved path points to any `test` split."""
    to_check = [path]
    try:
        to_check.append(Path(os.path.realpath(str(path))))
    except Exception:
        pass
    for candidate in to_check:
        for pt in (p.lower() for p in candidate.parts):
            if pt == "test" or pt.startswith("test_") or pt.endswith("_test") or pt == "runs-wox-test":
                raise RuntimeError(f"FORBIDDEN_TEST_SPLIT_ACCESS ({label}): {path} -> {candidate}")
        low_name = candidate.name.lower()
        if "test" in low_name and ("img" in low_name or "lbl" in low_name or "label" in low_name):
            raise RuntimeError(f"FORBIDDEN_TEST_FILE_ACCESS ({label}): {path} -> {candidate}")


def _sync_files_atomic(paths: Sequence[Path], dst_dir: Optional[Path]) -> None:
    """Copy completed local cache artifacts atomically to optional Drive sync directory."""
    if dst_dir is None:
        return
    try:
        dst_dir.mkdir(parents=True, exist_ok=True)
        for src in paths:
            if src.exists():
                dst = dst_dir / src.name
                tmp = dst.with_suffix(dst.suffix + ".tmp")
                shutil.copy2(src, tmp)
                tmp.replace(dst)
    except BaseException as exc:
        print(f"[SYNC_WARN] Skipping mid-run Drive sync ({dst_dir}): {exc}", flush=True)


def verify_val_dataset_integrity(
    val_images: Path,
    val_labels: Path,
    exclude_stems: set,
    manifest_path: Optional[Path] = None,
) -> Tuple[List[str], str]:
    """Validate non-test val images, matching DOTA label files, and stem hash against manifest."""
    assert_not_test_path(val_images, "val_images")
    assert_not_test_path(val_labels, "val_labels")
    if not val_images.is_dir() or not val_labels.is_dir():
        raise FileNotFoundError(f"Missing val dir(s): val_images={val_images}, val_labels={val_labels}")

    all_imgs = sorted(p for p in val_images.iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg"))
    val_stems = sorted(p.stem for p in all_imgs if p.stem not in exclude_stems)
    if not val_stems:
        raise RuntimeError(f"No non-excluded val images found under {val_images}")

    missing_lbls = [s for s in val_stems if not (val_labels / f"{s}.txt").is_file()]
    if missing_lbls:
        raise FileNotFoundError(f"{len(missing_lbls)} val label files missing (first 5: {missing_lbls[:5]})")

    # Verify labels are DOTA pixel/class-name format rather than normalized YOLO numbers
    sample_txt = ""
    for st in val_stems[:50]:
        txt = (val_labels / f"{st}.txt").read_text(encoding="utf-8", errors="ignore").strip()
        if txt:
            sample_txt = txt
            break
    if sample_txt:
        first_line = sample_txt.splitlines()[0].split()
        if len(first_line) >= 9 and first_line[0].isdigit() and first_line[8] not in CLASSES:
            raise RuntimeError(f"Expected DOTA label format (<8 coords> <class_name>), got: {first_line[:10]}")

    val_stems_sha = hashlib.sha256("\n".join(sorted(p.stem for p in all_imgs)).encode("utf-8")).hexdigest()
    if manifest_path is not None and manifest_path.exists():
        man = json.loads(manifest_path.read_text(encoding="utf-8"))
        if man.get("test_touched") is not False:
            raise RuntimeError(f"Dataset manifest reports test_touched={man.get('test_touched')!r}!")
        if not man.get("val_stems_sha256") or man["val_stems_sha256"] != val_stems_sha:
            raise RuntimeError(f"Val stems SHA256 mismatch vs {manifest_path}: {val_stems_sha} != {man.get('val_stems_sha256')}")

    return val_stems, val_stems_sha


def hash_val_label_contents(val_labels: Path, stems: Sequence[str]) -> str:
    """Compute canonical SHA256 digest over exact DOTA `.txt` label contents for cache invalidation."""
    h = hashlib.sha256()
    for st in sorted(stems):
        h.update(st.encode("utf-8"))
        h.update(b"\0")
        h.update((val_labels / f"{st}.txt").read_bytes())
        h.update(b"\0")
    return h.hexdigest()


def poly8_to_canonical_xywhr(poly8: np.ndarray) -> np.ndarray:
    """Convert `(N, 8)` polygon to canonical long-side `(cx, cy, w, h, theta_rad)` (`w >= h`, `theta in [-pi/2, pi/2)`)."""
    arr = np.asarray(poly8, dtype=np.float64).reshape(-1, 8)
    n = len(arr)
    if n == 0:
        return np.zeros((0, 5), dtype=np.float64)
    out = np.empty((n, 5), dtype=np.float64)
    for i in range(n):
        pts = arr[i].reshape(4, 2).astype(np.float32)
        (cx, cy), (w, h), ang_deg = cv2.minAreaRect(pts)
        theta = float(ang_deg) * math.pi / 180.0
        w_f, h_f = float(w), float(h)
        if w_f < h_f:
            w_f, h_f = h_f, w_f
            theta += math.pi * 0.5
        theta = (theta + math.pi * 0.5) % math.pi - math.pi * 0.5
        out[i] = (float(cx), float(cy), max(w_f, 1e-4), max(h_f, 1e-4), theta)
    return out


def circular_angle_diff_180_deg(th_a: float, th_b: float) -> float:
    """Long-side orientation error modulo 180 deg (`[0, 90]` deg); never swaps 90-deg edges."""
    d = abs((float(th_a) - float(th_b) + math.pi * 0.5) % math.pi - math.pi * 0.5)
    return float(d * 180.0 / math.pi)


def circular_angle_diff_90_deg(th_a: float, th_b: float) -> float:
    """Modulo-90-deg orientation sensitivity ONLY for near-square (`aspect < 1.2`) boxes (`[0, 45]` deg)."""
    d = abs((float(th_a) - float(th_b) + math.pi * 0.25) % (math.pi * 0.5) - math.pi * 0.25)
    return float(d * 180.0 / math.pi)


def rotated_iou_matrix(pred_poly8: np.ndarray, gt_poly8: np.ndarray, iou_backend=None) -> np.ndarray:
    """Compute exact AABB-prefiltered polygon IoU matrix `(N_pred, N_gt)` using Shapely or CV2 fallback."""
    if iou_backend is None:
        iou_backend = _make_poly_iou_backend()
    _bname, make_poly, calc_ious = iou_backend
    p_arr = np.asarray(pred_poly8, dtype=np.float32).reshape(-1, 8)
    g_arr = np.asarray(gt_poly8, dtype=np.float32).reshape(-1, 8)
    np_n, ng_n = len(p_arr), len(g_arr)
    out = np.zeros((np_n, ng_n), dtype=np.float32)
    if np_n == 0 or ng_n == 0:
        return out

    px0 = p_arr[:, 0::2].min(axis=1)
    py0 = p_arr[:, 1::2].min(axis=1)
    px1 = p_arr[:, 0::2].max(axis=1)
    py1 = p_arr[:, 1::2].max(axis=1)

    for j in range(ng_n):
        gp8 = g_arr[j]
        gpoly, ga = make_poly(gp8)
        if ga <= 1e-9:
            continue
        gx0, gy0 = float(gp8[0::2].min()), float(gp8[1::2].min())
        gx1, gy1 = float(gp8[0::2].max()), float(gp8[1::2].max())
        hit = np.flatnonzero((px1 > gx0) & (px0 < gx1) & (py1 > gy0) & (py0 < gy1))
        if len(hit) == 0:
            continue
        out[hit, j] = calc_ious(p_arr[hit], gpoly, ga).astype(np.float32)
    return out


def match_coco_1to1_by_class(
    gt_cls: np.ndarray,
    pred_cls: np.ndarray,
    pred_scores: np.ndarray,
    iou_mat: np.ndarray,
    iou_thr: float,
    max_per_img_cls: int = 1500,
) -> Tuple[np.ndarray, np.ndarray]:
    """Greedy score-ordered COCO/AITODReval 1-to-1 matching per class at `iou_thr`."""
    n_gt = len(gt_cls)
    gt_det = np.zeros((n_gt,), dtype=bool)
    gt_match_pred = np.full((n_gt,), -1, dtype=np.int64)
    if n_gt == 0 or len(pred_scores) == 0:
        return gt_det, gt_match_pred

    for c in np.unique(gt_cls):
        gi = np.flatnonzero(gt_cls == c)
        pi = np.flatnonzero(pred_cls == c)
        if len(pi) == 0:
            continue
        order = pi[np.argsort(-pred_scores[pi], kind="mergesort")][:max_per_img_cls]
        for p_idx in order:
            avail = gi[~gt_det[gi]]
            if len(avail) == 0:
                break
            ious = iou_mat[p_idx, avail]
            best_loc = int(np.argmax(ious))
            if float(ious[best_loc]) >= float(iou_thr):
                g_hit = int(avail[best_loc])
                gt_det[g_hit] = True
                gt_match_pred[g_hit] = int(p_idx)
    return gt_det, gt_match_pred


def eval_coco_vt_official_style(
    gt_table: Dict[str, Dict[str, Any]],
    preds_dict: Dict[str, tuple],
    stems: Sequence[str],
    iou_backend=None,
    min_gt_side: float = 2.0,
    max_det_per_cls: int = 12000,
) -> Dict[str, float]:
    """Exact COCO-style per-class 101-pt PR AP across IoU 0.50:0.05:0.95 for `vt` (`min_gt_side <= sqrt(area) < 8`)."""
    if iou_backend is None:
        iou_backend = _make_poly_iou_backend()
    iou_thrs = np.linspace(0.50, 0.95, 10)
    rec_pts = np.linspace(0.0, 1.0, 101)
    n_cls = len(CLASSES)
    acc = {c: {"s": [], "tp": [], "ig": [], "npig": 0} for c in range(n_cls)}

    for st in stems:
        g = gt_table[st]
        gp8, gc, gcan = g["poly8"], g["cls"], g["can"]
        dp8, dc, dsc, dcan_raw = preds_dict.get(
            st,
            (np.zeros((0, 8), np.float32), np.zeros((0,), np.int64), np.zeros((0,), np.float32), np.zeros((0, 5), np.float32)),
        )
        dcan = poly8_to_canonical_xywhr(dp8) if len(dp8) else np.zeros((0, 5), dtype=np.float64)
        g_side = np.sqrt(np.maximum(gcan[:, 2] * gcan[:, 3], 0.0)) if len(gc) else np.zeros((0,), dtype=np.float64)
        d_side = np.sqrt(np.maximum(dcan[:, 2] * dcan[:, 3], 0.0)) if len(dc) else np.zeros((0,), dtype=np.float64)
        iou_full = rotated_iou_matrix(dp8, gp8, iou_backend=iou_backend) if (len(dc) and len(gc)) else np.zeros((len(dc), len(gc)), dtype=np.float32)

        for c in range(n_cls):
            gi = np.flatnonzero(gc == c)
            di = np.flatnonzero(dc == c)
            if len(gi) == 0 and len(di) == 0:
                continue
            if len(di) > 0:
                di = di[np.argsort(-dsc[di], kind="mergesort")][:max_det_per_cls]
            ig_g = ~((g_side[gi] >= float(min_gt_side)) & (g_side[gi] < 8.0)) if len(gi) else np.zeros((0,), dtype=bool)
            g_ord = np.argsort(ig_g.astype(int), kind="mergesort")
            gi_ord = gi[g_ord]
            gig = ig_g[g_ord]

            npig_c = int((~gig).sum())
            acc[c]["npig"] += npig_c
            if len(di) == 0:
                continue
            D, G = len(di), len(gi_ord)
            ious = iou_full[np.ix_(di, gi_ord)] if (D and G) else np.zeros((D, G), dtype=np.float32)
            dtm = -np.ones((len(iou_thrs), D), dtype=np.int64)
            dtig = np.zeros((len(iou_thrs), D), dtype=bool)
            for ti, thr in enumerate(iou_thrs):
                gtm = np.zeros((G,), dtype=bool)
                thr_eff = min(float(thr), 1.0 - 1e-10)
                for d in range(D):
                    best, m = thr_eff, -1
                    for gidx in np.flatnonzero(ious[d] >= thr_eff):
                        if gtm[gidx]:
                            continue
                        if m > -1 and (not gig[m]) and gig[gidx]:
                            break
                        if float(ious[d, gidx]) < best:
                            continue
                        best, m = float(ious[d, gidx]), int(gidx)
                    if m == -1:
                        continue
                    dtig[ti, d] = bool(gig[m])
                    dtm[ti, d] = int(gi_ord[m])
                    gtm[m] = True
            out_rng = (d_side[di] < 0.0) | (d_side[di] >= 8.0)
            dtig |= (dtm < 0) & out_rng[None, :]
            acc[c]["s"].append(dsc[di])
            acc[c]["tp"].append(dtm >= 0)
            acc[c]["ig"].append(dtig)

    per_cls_aps = []
    for c in range(n_cls):
        a = acc[c]
        if a["npig"] == 0:
            continue
        if not a["s"]:
            per_cls_aps.append(np.zeros((len(iou_thrs),), dtype=np.float64))
            continue
        scores = np.concatenate(a["s"])
        tps_m = np.concatenate(a["tp"], axis=1)
        ig_m = np.concatenate(a["ig"], axis=1)
        order = np.argsort(-scores, kind="mergesort")
        tps = tps_m[:, order] & (~ig_m[:, order])
        fps = (~tps_m[:, order]) & (~ig_m[:, order])
        tp_c = np.cumsum(tps, axis=1).astype(np.float64)
        fp_c = np.cumsum(fps, axis=1).astype(np.float64)
        aps = np.zeros((len(iou_thrs),), dtype=np.float64)
        for ti in range(len(iou_thrs)):
            tp, fp = tp_c[ti], fp_c[ti]
            if len(tp) == 0:
                continue
            rc = tp / float(a["npig"])
            pr = tp / np.maximum(tp + fp, np.spacing(1))
            pr = np.maximum.accumulate(pr[::-1])[::-1]
            idx = np.searchsorted(rc, rec_pts, side="left")
            q = np.where(idx < len(pr), pr[np.minimum(idx, len(pr) - 1)], 0.0)
            aps[ti] = float(q.mean())
        per_cls_aps.append(aps)

    if not per_cls_aps:
        return {"AP_vt_coco10": 0.0, "AP50_vt_coco": 0.0, "AP75_vt_coco": 0.0, "n_vt_classes": 0}
    mat = np.stack(per_cls_aps)
    return {
        "AP_vt_coco10": round(float(mat.mean()), 6),
        "AP50_vt_coco": round(float(mat[:, 0].mean()), 6),
        "AP75_vt_coco": round(float(mat[:, 5].mean()), 6),
        "n_vt_classes": int(len(per_cls_aps)),
    }


def evaluate_image_nested_stages(
    gt_p8: np.ndarray,
    gt_c: np.ndarray,
    raw_p8: np.ndarray,
    post_p8: np.ndarray,
    post_c: np.ndarray,
    post_sc: np.ndarray,
    score_thrs: Sequence[float] = (0.25, 0.05),
    iou_thrs: Sequence[float] = ALL_IOU_THRESHOLDS,
    iou_backend=None,
) -> Dict[float, Dict[str, np.ndarray]]:
    """Compute monotonically nested per-GT 4 stages (`raw_cov >= post_cov >= cls_cov >= matched_1to1`) safely."""
    if iou_backend is None:
        iou_backend = _make_poly_iou_backend()
    n_gt = len(gt_c)
    raw_p8_a = np.asarray(raw_p8, dtype=np.float32).reshape(-1, 8)
    post_p8_a = np.asarray(post_p8, dtype=np.float32).reshape(-1, 8)

    iou_raw = rotated_iou_matrix(raw_p8_a, gt_p8, iou_backend=iou_backend) if (n_gt and len(raw_p8_a)) else np.zeros((len(raw_p8_a), n_gt), dtype=np.float32)
    raw_max_iou = iou_raw.max(axis=0) if len(iou_raw) > 0 and n_gt > 0 else np.zeros((n_gt,), dtype=np.float32)

    iou_post = rotated_iou_matrix(post_p8_a, gt_p8, iou_backend=iou_backend) if (n_gt and len(post_p8_a)) else np.zeros((len(post_p8_a), n_gt), dtype=np.float32)

    stages_by_thr: Dict[float, Dict[str, np.ndarray]] = {}
    for sthr in score_thrs:
        keep = np.flatnonzero(post_sc >= float(sthr))
        if len(keep) > 0 and n_gt > 0:
            sub_iou = iou_post[keep]
            sub_c = post_c[keep]
            sub_sc = post_sc[keep]
            post_max_any = sub_iou.max(axis=0)
            same_mask = sub_c[:, None] == gt_c[None, :]
            sub_iou_same = np.where(same_mask, sub_iou, 0.0)
            post_max_same = sub_iou_same.max(axis=0)
            best_same_local = np.argmax(sub_iou_same, axis=0)
            best_same_global = keep[best_same_local]
        else:
            sub_iou_same = np.zeros((0, n_gt), dtype=np.float32)
            sub_c = np.zeros((0,), dtype=np.int64)
            sub_sc = np.zeros((0,), dtype=np.float32)
            post_max_any = np.zeros((n_gt,), dtype=np.float32)
            post_max_same = np.zeros((n_gt,), dtype=np.float32)
            best_same_global = np.full((n_gt,), -1, dtype=np.int64)

        # Keep raw_cov strictly isolated to `raw_max_iou` (never contaminate with `post_max_any`, Defect #3)
        raw_lt_post = int((post_max_any > raw_max_iou + 1e-4).sum()) if n_gt > 0 else 0

        st_out: Dict[str, Any] = {
            "raw_max_iou": raw_max_iou,
            "post_max_any_iou": post_max_any,
            "post_max_same_iou": post_max_same,
            "best_same_pred_idx": best_same_global,
            "raw_lt_post_violations": raw_lt_post,
        }
        for ithr in iou_thrs:
            det_i, m_local = match_coco_1to1_by_class(gt_c, sub_c, sub_sc, sub_iou_same, iou_thr=float(ithr))
            m_global = np.full((n_gt,), -1, dtype=np.int64)
            matched_mask = m_local >= 0
            if matched_mask.any():
                m_global[matched_mask] = keep[m_local[matched_mask]]
            k_tag = f"{ithr:.2f}".replace(".", "")
            st_out[f"raw_cov_{k_tag}"] = raw_max_iou >= float(ithr)
            st_out[f"post_cov_{k_tag}"] = post_max_any >= float(ithr)
            st_out[f"cls_cov_{k_tag}"] = post_max_same >= float(ithr)
            st_out[f"matched_{k_tag}"] = det_i
            st_out[f"matched_pred_idx_{k_tag}"] = m_global
        stages_by_thr[float(sthr)] = st_out

    return stages_by_thr


def compute_continuous_errors_only(
    gt_p8: np.ndarray,
    pred_p8: np.ndarray,
    gt_can: np.ndarray,
    pred_can: np.ndarray,
    iou_backend=None,
) -> Dict[str, Any]:
    """Compute continuous center/size/angle errors strictly respecting 180-deg elongated vs 90-deg near-square geometry."""
    n = len(gt_p8)
    if n == 0:
        return {"n": 0}
    if iou_backend is None:
        iou_backend = _make_poly_iou_backend()
    _bn, make_poly, calc_ious = iou_backend

    dx_arr, dy_arr, dr_arr, dr_norm_arr = [], [], [], []
    dw_rel, dh_rel, log_area_ratio = [], [], []
    dtheta_180_deg, dtheta_90_deg, aspect_gt = [], [], []
    iou_1px_x, iou_1px_y = [], []

    for i in range(n):
        px, py, pw, ph, pth = [float(v) for v in pred_can[i]]
        gx, gy, gw, gh, gth = [float(v) for v in gt_can[i]]
        g_sqrt = math.sqrt(max(gw * gh, 1e-6))

        dx, dy = px - gx, py - gy
        dr = math.hypot(dx, dy)
        dx_arr.append(dx)
        dy_arr.append(dy)
        dr_arr.append(dr)
        dr_norm_arr.append(dr / g_sqrt)
        dw_rel.append(abs(pw - gw) / max(gw, 1e-6))
        dh_rel.append(abs(ph - gh) / max(gh, 1e-6))
        log_area_ratio.append(math.log(max(pw * ph, 1e-8) / max(gw * gh, 1e-8)))
        # Long-side modulo-180 error ALWAYS computed without 90-deg swapping on elongated boxes!
        dtheta_180_deg.append(circular_angle_diff_180_deg(pth, gth))
        dtheta_90_deg.append(circular_angle_diff_90_deg(pth, gth))
        aspect_gt.append(max(gw, gh) / max(min(gw, gh), 1e-6))

        gpoly, ga = make_poly(gt_p8[i])
        shift_p8 = xywhr_to_poly8_np(
            np.array([[gx + 1.0, gy, gw, gh, gth], [gx, gy + 1.0, gw, gh, gth]], dtype=np.float32)
        )
        s_ious = calc_ious(shift_p8, gpoly, ga)
        iou_1px_x.append(float(s_ious[0]))
        iou_1px_y.append(float(s_ious[1]))

    asp = np.asarray(aspect_gt)
    d180 = np.asarray(dtheta_180_deg)
    d90 = np.asarray(dtheta_90_deg)

    def _stats(a: Sequence[float]) -> Dict[str, Optional[float]]:
        x = np.asarray(a, dtype=np.float64)
        if len(x) == 0:
            return {"n": 0, "mean": None, "median": None, "p90": None}
        return {
            "n": int(len(x)),
            "mean": round(float(x.mean()), 4),
            "median": round(float(np.median(x)), 4),
            "p90": round(float(np.percentile(x, 90.0)), 4),
        }

    return {
        "n": int(n),
        "abs_dx_px": _stats(np.abs(dx_arr)),
        "abs_dy_px": _stats(np.abs(dy_arr)),
        "dr_px": _stats(dr_arr),
        "dr_over_sqrt_area": _stats(dr_norm_arr),
        "abs_dw_over_w": _stats(dw_rel),
        "abs_dh_over_h": _stats(dh_rel),
        "log_area_ratio": _stats(log_area_ratio),
        "angle_err_180deg_all": _stats(d180),
        "angle_err_180deg_elongated_ge1_5": _stats(d180[asp >= 1.5]),
        "angle_err_180deg_modest_ge1_2": _stats(d180[asp >= 1.2]),
        "angle_err_90deg_near_square_lt1_2": _stats(d90[asp < 1.2]),
        "gt_1px_shift_iou_x": _stats(iou_1px_x),
        "gt_1px_shift_iou_y": _stats(iou_1px_y),
    }


def apply_single_component_oracle_to_preds(
    post_can: np.ndarray,
    gt_can: np.ndarray,
    gt_match_pred_unique: np.ndarray,
    target_mask: np.ndarray,
    mode: str,
) -> np.ndarray:
    """Modify ONLY one geometric component (`center`, `size`, or `angle`) on uniquely matched predictions.

    Preserves 1-to-1 prediction identity (each prediction modifies at most 1 assigned GT); unmatched predictions
    and GTs outside `target_mask` remain completely unchanged. Uses 180-deg canonical orientation on
    elongated boxes (`aspect >= 1.2`), allowing 90-deg edge alignment ONLY on `aspect < 1.2` near-square GTs.
    """
    mod_can = np.array(post_can, dtype=np.float64, copy=True)
    if mode not in ("center", "size", "angle"):
        raise ValueError(f"Unknown oracle mode={mode!r}")

    used_preds = set()
    for gi in np.flatnonzero(target_mask):
        pidx = int(gt_match_pred_unique[gi])
        if pidx < 0:
            continue
        assert pidx not in used_preds, f"Duplicate prediction {pidx} in unique assignment!"
        used_preds.add(pidx)
        px, py, pw, ph, pth = [float(v) for v in mod_can[pidx]]
        gx, gy, gw, gh, gth = [float(v) for v in gt_can[gi]]
        gt_asp = max(gw, gh) / max(min(gw, gh), 1e-6)
        if gt_asp < 1.2:
            # Near-square boxes have 90-deg edge symmetry; align modulo 90 deg before swapping components
            d1 = abs((pth - gth + math.pi * 0.5) % math.pi - math.pi * 0.5)
            pth_alt = ((pth + math.pi * 0.5) + math.pi * 0.5) % math.pi - math.pi * 0.5
            d2 = abs((pth_alt - gth + math.pi * 0.5) % math.pi - math.pi * 0.5)
            if d2 < d1:
                pw, ph, pth = ph, pw, pth_alt

        if mode == "center":
            mod_can[pidx] = (gx, gy, pw, ph, pth)
        elif mode == "size":
            mod_can[pidx] = (px, py, gw, gh, pth)
        elif mode == "angle":
            mod_can[pidx] = (px, py, pw, ph, gth)
    return mod_can


def full_image_oracle_rematch(
    gt_p8: np.ndarray,
    gt_c: np.ndarray,
    gt_can: np.ndarray,
    gt_bins: Sequence[str],
    post_p8: np.ndarray,
    post_can: np.ndarray,
    post_c: np.ndarray,
    post_sc: np.ndarray,
    score_thr: float,
    target_bin: str = "vt",
    iou_backend=None,
) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """Run full-image greedy 1-to-1 re-matching under baseline & 3 single-component oracles using full GT denominator."""
    if iou_backend is None:
        iou_backend = _make_poly_iou_backend()
    n_gt = len(gt_c)
    keep = np.flatnonzero(post_sc >= float(score_thr))
    out: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    if len(keep) == 0 or n_gt == 0:
        f_arr = np.zeros((n_gt,), dtype=bool)
        for mname in ("base", "oracle_center", "oracle_size", "oracle_angle"):
            out[mname] = (f_arr.copy(), f_arr.copy())
        return out

    sub_p8 = post_p8[keep]
    sub_can = post_can[keep]
    sub_c = post_c[keep]
    sub_sc = post_sc[keep]

    iou_base = rotated_iou_matrix(sub_p8, gt_p8, iou_backend=iou_backend)
    d50_b, _ = match_coco_1to1_by_class(gt_c, sub_c, sub_sc, iou_base, iou_thr=0.50)
    d75_b, _ = match_coco_1to1_by_class(gt_c, sub_c, sub_sc, iou_base, iou_thr=0.75)
    out["base"] = (d50_b, d75_b)

    # Fix unique 1-to-1 anchor assignment at IoU >= 0.10 before oracle substitution
    _, m10_unique = match_coco_1to1_by_class(gt_c, sub_c, sub_sc, iou_base, iou_thr=0.10)
    tgt_mask = np.asarray([b == target_bin for b in gt_bins], dtype=bool)

    for comp in ("center", "size", "angle"):
        mod_can = apply_single_component_oracle_to_preds(sub_can, gt_can, m10_unique, tgt_mask, mode=comp)
        mod_p8 = xywhr_to_poly8_np(mod_can.astype(np.float32))
        iou_mod = rotated_iou_matrix(mod_p8, gt_p8, iou_backend=iou_backend)
        d50_m, _ = match_coco_1to1_by_class(gt_c, sub_c, sub_sc, iou_mod, iou_thr=0.50)
        d75_m, _ = match_coco_1to1_by_class(gt_c, sub_c, sub_sc, iou_mod, iou_thr=0.75)
        out[f"oracle_{comp}"] = (d50_m, d75_m)
    return out


def vt_size_subbin(sqrt_area: np.ndarray) -> np.ndarray:
    """Split `vt` (`sqrt(area) < 8`) into 3 subbins (`<5.5`, `5.5-6.8`, `>=6.8`)."""
    s = np.asarray(sqrt_area, dtype=np.float64)
    out = np.full((len(s),), "vt_mid", dtype=object)
    out[s < 5.5] = "vt_lt5.5"
    out[s >= 6.8] = "vt_ge6.8"
    return out


def compute_confounder_stratified_did(
    df: pd.DataFrame,
    x_arm: str = "A2",
    y_arm: str = "A0",
    outcome: str = "det_025_0.5",
    group_col: str = "starved_A0",
    strata_cols: Sequence[str] = ("cls", "vt_subbin", "density"),
    n_boot: int = 2000,
    seed: int = 2026,
) -> Dict[str, Any]:
    """Common-support confounder-stratified DiD `(arm_x - arm_y) in g1 minus g0` with strict NaN masking."""
    if len(df) == 0:
        raise ValueError("Empty DataFrame passed to compute_confounder_stratified_did")
    sub = df[df["arm"].isin([x_arm, y_arm])].copy()
    sub["stratum"] = sub[list(strata_cols)].astype(str).agg("|".join, axis=1)

    px = sub[sub["arm"] == x_arm].set_index(["seed", "stem", "gt"]).sort_index()
    py = sub[sub["arm"] == y_arm].set_index(["seed", "stem", "gt"]).sort_index()
    if not (px.index.is_unique and py.index.is_unique):
        raise ValueError("Duplicate (seed, stem, gt) keys detected in confounder DiD input!")
    if not px.index.equals(py.index):
        raise ValueError(f"Unpaired GT key mismatch between {x_arm} and {y_arm} in confounder DiD!")

    paired = pd.DataFrame(
        {
            "seed": px.index.get_level_values(0).to_numpy(),
            "stem": px.index.get_level_values(1).to_numpy(),
            "gt": px.index.get_level_values(2).to_numpy(),
            "scene": px["scene"].to_numpy(),
            "grp": px[group_col].astype(bool).to_numpy(),
            "stratum": px["stratum"].to_numpy(),
            "diff": px[outcome].to_numpy(dtype=np.float64) - py[outcome].to_numpy(dtype=np.float64),
        }
    )

    gt_unit = paired.groupby(["stem", "gt", "scene", "grp", "stratum"], as_index=False)["diff"].mean()
    strat_codes, strat_names = pd.factorize(gt_unit["stratum"])
    scene_codes, scene_names = pd.factorize(gt_unit["scene"])
    n_sc = len(scene_names)
    n_st = len(strat_names)
    grp_bool = gt_unit["grp"].to_numpy(dtype=bool)
    diff_vals = gt_unit["diff"].to_numpy(dtype=np.float64)

    sum_g1 = np.zeros((n_sc, n_st), dtype=np.float64)
    cnt_g1 = np.zeros((n_sc, n_st), dtype=np.float64)
    sum_g0 = np.zeros((n_sc, n_st), dtype=np.float64)
    cnt_g0 = np.zeros((n_sc, n_st), dtype=np.float64)

    np.add.at(sum_g1, (scene_codes[grp_bool], strat_codes[grp_bool]), diff_vals[grp_bool])
    np.add.at(cnt_g1, (scene_codes[grp_bool], strat_codes[grp_bool]), 1.0)
    np.add.at(sum_g0, (scene_codes[~grp_bool], strat_codes[~grp_bool]), diff_vals[~grp_bool])
    np.add.at(cnt_g0, (scene_codes[~grp_bool], strat_codes[~grp_bool]), 1.0)

    def _calc_did_from_totals(s1, c1, s0, c0, use_att: bool = False) -> np.ndarray:
        valid = (c1 > 0.0) & (c0 > 0.0)
        with np.errstate(invalid="ignore", divide="ignore"):
            m1 = np.where(valid, s1 / np.maximum(c1, 1.0), 0.0)
            m0 = np.where(valid, s0 / np.maximum(c0, 1.0), 0.0)
            d_k = m1 - m0
            w_k = np.where(valid, c1 if use_att else (c1 * c0) / np.maximum(c1 + c0, 1.0), 0.0)
            w_tot = w_k.sum(axis=-1)
            return np.where(w_tot > 0.0, (w_k * d_k).sum(axis=-1) / np.maximum(w_tot, 1e-12), np.nan)

    c1_tot, c0_tot = cnt_g1.sum(), cnt_g0.sum()
    unadj_point = float((sum_g1.sum() / c1_tot) - (sum_g0.sum() / c0_tot)) if (c1_tot > 0 and c0_tot > 0) else math.nan
    mh_pt = float(_calc_did_from_totals(sum_g1.sum(0), cnt_g1.sum(0), sum_g0.sum(0), cnt_g0.sum(0), use_att=False))
    att_pt = float(_calc_did_from_totals(sum_g1.sum(0), cnt_g1.sum(0), sum_g0.sum(0), cnt_g0.sum(0), use_att=True))

    rng = np.random.default_rng(seed)
    draws_mh, draws_att, draws_unadj = [], [], []
    chunk = 250
    for start in range(0, int(n_boot), chunk):
        m = min(chunk, int(n_boot) - start)
        w = rng.multinomial(n_sc, np.full(n_sc, 1.0 / n_sc), size=m).astype(np.float64)
        bs1, bc1 = w @ sum_g1, w @ cnt_g1
        bs0, bc0 = w @ sum_g0, w @ cnt_g0
        draws_mh.append(_calc_did_from_totals(bs1, bc1, bs0, bc0, use_att=False))
        draws_att.append(_calc_did_from_totals(bs1, bc1, bs0, bc0, use_att=True))
        c1_b = bc1.sum(axis=1)
        c0_b = bc0.sum(axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            e_un = np.where(
                (c1_b > 0.0) & (c0_b > 0.0),
                (bs1.sum(axis=1) / np.maximum(c1_b, 1.0)) - (bs0.sum(axis=1) / np.maximum(c0_b, 1.0)),
                np.nan,
            )
        draws_unadj.append(e_un)

    dmh = np.concatenate(draws_mh)
    datt = np.concatenate(draws_att)
    dun = np.concatenate(draws_unadj)

    n_valid_mh = int(np.isfinite(dmh).sum())
    n_valid_un = int(np.isfinite(dun).sum())
    min_req_draws = int(math.ceil(0.95 * int(n_boot)))

    def _ci_strict(arr: np.ndarray) -> List[Optional[float]]:
        fin = arr[np.isfinite(arr)]
        if len(fin) < min_req_draws:
            return [None, None]
        lo, hi = np.percentile(fin, [2.5, 97.5])
        return [round(float(lo * 100.0), 4), round(float(hi * 100.0), 4)]

    valid_strata = (cnt_g1.sum(0) > 0) & (cnt_g0.sum(0) > 0)
    common_frac = float(cnt_g1.sum(0)[valid_strata].sum() / max(c1_tot, 1.0)) if c1_tot > 0 else 0.0
    evaluable = bool(n_valid_mh >= min_req_draws and common_frac >= 0.50 and math.isfinite(mh_pt))

    ratio = (mh_pt / unadj_point) if (evaluable and math.isfinite(mh_pt) and math.isfinite(unadj_point) and abs(unadj_point) > 1e-12) else None
    none_ci: List[Optional[float]] = [None, None]
    return {
        "status": "EVALUABLE" if evaluable else "NOT_EVALUABLE",
        "n_gt_paired_units": int(len(gt_unit)),
        "n_starved_units": int(c1_tot),
        "n_nonstarved_units": int(c0_tot),
        "n_total_strata": int(n_st),
        "n_common_support_strata": int(valid_strata.sum()),
        "common_support_starved_frac": round(common_frac, 4),
        "n_valid_draws_mh": n_valid_mh,
        "n_valid_draws_unadj": n_valid_un,
        "n_boot": int(n_boot),
        "unadjusted_did_pp": round(unadj_point * 100.0, 4) if (evaluable and math.isfinite(unadj_point)) else None,
        "unadjusted_ci95_pp": _ci_strict(dun) if evaluable else none_ci,
        "stratified_mh_did_pp": round(mh_pt * 100.0, 4) if (evaluable and math.isfinite(mh_pt)) else None,
        "stratified_mh_ci95_pp": _ci_strict(dmh) if evaluable else none_ci,
        "stratified_att_did_pp": round(att_pt * 100.0, 4) if (evaluable and math.isfinite(att_pt)) else None,
        "stratified_att_ci95_pp": _ci_strict(datt) if evaluable else none_ci,
        "mh_over_unadj_ratio": round(float(ratio), 4) if ratio is not None and math.isfinite(ratio) else None,
    }


def strict_paired_unit_diff_bootstrap(
    unit_df: pd.DataFrame,
    val_col: str,
    n_boot: int = 2000,
    seed: int = 2026,
    combine_fn=None,
) -> Dict[str, Any]:
    """Fail-closed paired scene-cluster bootstrap for a pre-paired per-`(seed, stem, gt)` contrast column."""
    if len(unit_df) == 0:
        return {"status": "NOT_EVALUABLE", "delta_pp": None, "scene_ci95_pp": [None, None], "n_valid_draws": 0, "n_boot": int(n_boot)}
    if unit_df.duplicated(["seed", "stem", "gt"]).any():
        raise ValueError("Duplicate (seed, stem, gt) keys in strict_paired_unit_diff_bootstrap!")

    per_seed = {int(s): float(g[val_col].mean()) for s, g in unit_df.groupby("seed")}
    gt_unit = unit_df.groupby(["stem", "gt", "scene"], as_index=False)[val_col].mean()
    sc_codes, sc_names = pd.factorize(gt_unit["scene"])
    n_sc = len(sc_names)
    if n_sc < 2:
        return {"status": "NOT_EVALUABLE", "delta_pp": None, "scene_ci95_pp": [None, None], "n_valid_draws": 0, "n_boot": int(n_boot)}

    vals = gt_unit[val_col].to_numpy(dtype=np.float64)
    sc_sum = np.zeros((n_sc,), dtype=np.float64)
    sc_cnt = np.zeros((n_sc,), dtype=np.float64)
    np.add.at(sc_sum, sc_codes, vals)
    np.add.at(sc_cnt, sc_codes, 1.0)
    pt = float(sc_sum.sum() / sc_cnt.sum())

    rng = np.random.default_rng(seed)
    draws = np.full((int(n_boot),), np.nan, dtype=np.float64)
    for b in range(int(n_boot)):
        w = rng.multinomial(n_sc, np.full(n_sc, 1.0 / n_sc)).astype(np.float64)
        den = float(np.dot(w, sc_cnt))
        if den > 0.0:
            draws[b] = float(np.dot(w, sc_sum) / den)

    fin = draws[np.isfinite(draws)]
    min_req = int(math.ceil(0.95 * int(n_boot)))
    if len(fin) < min_req:
        return {"status": "NOT_EVALUABLE", "delta_pp": round(pt * 100.0, 4), "scene_ci95_pp": [None, None], "n_valid_draws": int(len(fin)), "n_boot": int(n_boot)}
    lo, hi = np.percentile(fin, [2.5, 97.5])
    out: Dict[str, Any] = {
        "status": "EVALUABLE",
        "delta_pp": round(pt * 100.0, 4),
        "scene_ci95_pp": [round(float(lo * 100.0), 4), round(float(hi * 100.0), 4)],
        "per_seed_pp": {str(k): round(v * 100.0, 4) for k, v in sorted(per_seed.items())},
        "n_valid_draws": int(len(fin)),
        "n_boot": int(n_boot),
    }
    if combine_fn is not None and len(per_seed) >= 2:
        seed_vals = np.array(list(per_seed.values()), dtype=np.float64)
        se_seed = float(seed_vals.std(ddof=1)) / math.sqrt(len(seed_vals))
        comb = combine_fn({"delta": pt, "ci_lo": float(lo), "ci_hi": float(hi)}, {"per_seed": per_seed, "n": len(seed_vals), "se": se_seed})
        if math.isfinite(comb.get("lo", math.nan)) and math.isfinite(comb.get("hi", math.nan)):
            out["scene_seed_ci95_pp"] = [round(float(comb["lo"]) * 100.0, 4), round(float(comb["hi"]) * 100.0, 4)]
        else:
            out["scene_seed_ci95_pp"] = [None, None]
    return out


def extract_soda_manifest(
    soda_zip: Path,
    soda_audit_json: Optional[Path] = None,
    step_ms: float = 323.11,
    batch_size: int = 16,
    epochs: int = 24,
) -> Dict[str, Any]:
    """Verify zip central directory has 0 test members FIRST, then read exact `SODA_A_CONVERSION_MANIFEST.json`."""
    assert_not_test_path(soda_zip, "soda_zip")
    if not soda_zip.exists():
        raise FileNotFoundError(f"SODA-A zip missing: {soda_zip}")
    with zipfile.ZipFile(soda_zip, "r") as zf:
        infos_z = zf.infolist()
        test_members = [
            inf.filename
            for inf in infos_z
            if any(
                pt == "test" or pt.startswith("test_") or pt.endswith("_test")
                for pt in inf.filename.lower().replace("\\", "/").split("/")
                if pt
            )
        ]
        if test_members:
            raise RuntimeError(f"Leakage error: test members found inside SODA-A zip: {test_members[:5]}")
        exact_name = "SODA_A_CONVERSION_MANIFEST.json"
        if exact_name not in {inf.filename for inf in infos_z}:
            raise FileNotFoundError(f"Exact {exact_name!r} member missing in {soda_zip}")
        manifest = json.loads(zf.read(exact_name).decode("utf-8"))
        if manifest.get("schema") != "soda-a-yolo800/v1" or manifest.get("test_extracted") is not False:
            raise RuntimeError(f"Invalid SODA-A conversion manifest header/test flag: {manifest.get('schema')!r}")

    stats = manifest.get("conversion_stats") or {}
    tr_tiles = int((stats.get("train") or {}).get("tiles_total", 0))
    va_tiles = int((stats.get("val") or {}).get("tiles_total", 0))
    batches_per_ep = max(tr_tiles // max(int(batch_size), 1), 1)
    proj_one_arm_sec = epochs * batches_per_ep * (float(step_ms) / 1000.0)
    proj_pair_sec = 2.0 * proj_one_arm_sec + 1800.0

    out = {
        "soda_zip": str(soda_zip),
        "test_members_in_zip": 0,
        "conversion_manifest": manifest,
        "t4_projection": {
            "assumed_batch16_step_ms": float(step_ms),
            "batch_size": int(batch_size),
            "epochs": int(epochs),
            "train_tiles": tr_tiles,
            "val_tiles": va_tiles,
            "batches_per_epoch": batches_per_ep,
            "projected_one_arm_hours": round(proj_one_arm_sec / 3600.0, 2),
            "projected_pair_with_eval_hours": round(proj_pair_sec / 3600.0, 2),
            "fits_single_5_5h_session_pair": bool(proj_pair_sec <= 19800.0),
            "fits_single_5_5h_session_single_arm": bool(proj_one_arm_sec + 900.0 <= 19800.0),
        },
    }
    if soda_audit_json is not None and soda_audit_json.exists():
        assert_not_test_path(soda_audit_json, "soda_audit_json")
        aj = json.loads(soda_audit_json.read_text(encoding="utf-8"))
        if aj.get("schema") != "soda-a-audit/v1" or (aj.get("archives") or {}).get("test_extracted") is not False:
            raise RuntimeError(f"Invalid SODA-A audit JSON: {soda_audit_json}")
        out["audit_manifest_summary"] = aj.get("annotations")
    return out


def _extract_ek_poly8_and_labels(einf: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray]:
    """Extract `(N, 8)` polygon array and `(N,)` class IDs cleanly from `aitodr_evalkit.load_gt` entry."""
    if einf is None:
        return np.zeros((0, 8), dtype=np.float32), np.zeros((0,), dtype=np.int64)
    ann = einf.get("ann")
    if isinstance(ann, dict) and "bboxes" in ann:
        raw_b = np.asarray(ann["bboxes"], dtype=np.float32)
        cl = np.asarray(ann.get("labels", []), dtype=np.int64).reshape(-1)
    elif "polys" in einf:
        raw_b = np.asarray(einf["polys"], dtype=np.float32)
        cl = np.asarray(einf.get("labels", []), dtype=np.int64).reshape(-1)
    else:
        raw_b = np.asarray(einf.get("bboxes", []), dtype=np.float32)
        cl = np.asarray(einf.get("labels", []), dtype=np.int64).reshape(-1)

    if len(raw_b) == 0:
        return np.zeros((0, 8), dtype=np.float32), np.zeros((0,), dtype=np.int64)
    if raw_b.ndim == 2 and raw_b.shape[1] == 5:
        p8 = xywhr_to_poly8_np(raw_b)
    elif raw_b.ndim == 2 and raw_b.shape[1] == 8:
        p8 = raw_b.astype(np.float32)
    else:
        raise ValueError(f"Unsupported ek GT shape: {raw_b.shape}")
    if len(cl) != len(p8):
        raise ValueError(f"Mismatched ek labels ({len(cl)}) vs boxes ({len(p8)})")
    return p8, cl


def build_canonical_val_gt_and_reconcile(
    val_images: Path,
    val_labels: Path,
    exclude_stems: set,
    ek=None,
    geom=None,
    min_side: float = 2.0,
    manifest_path: Optional[Path] = None,
    iou_backend=None,
) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Any]]:
    """Build ONE canonical val GT table reconciled (count + class + geometry + evaluator_index) across TXT, `geometry`, and `ek.load_gt`."""
    stems, val_stems_sha = verify_val_dataset_integrity(val_images, val_labels, exclude_stems, manifest_path)
    cls_to_id = {c: i for i, c in enumerate(CLASSES)}
    if iou_backend is None:
        iou_backend = _make_poly_iou_backend()

    ek_by_stem = None
    if ek is not None:
        ek_infos = _load_gt_safe(ek, val_labels, val_images, exclude_stems)
        ek_by_stem = {inf["stem"]: inf for inf in ek_infos}

    raw_count = 0
    geom_kept_count = 0
    ek_total_count = 0
    ek_matched_kept_count = 0
    ek_matched_raw_only_count = 0
    unexplained_mismatches: List[Dict[str, Any]] = []
    dropped_records: List[Dict[str, Any]] = []
    reason_counts: Counter = Counter()
    vt_diff_counts: Counter = Counter()
    gt_table: Dict[str, Dict[str, Any]] = {}

    for stem in stems:
        lp = val_labels / f"{stem}.txt"
        lines = lp.read_text(encoding="utf-8", errors="ignore").splitlines()
        kept_p8, kept_cls, kept_raw_ids = [], [], []
        dropped_p8, dropped_cls, dropped_raw_ids_st = [], [], []

        for obj_id, line in enumerate(lines):
            parts = line.strip().split()
            if len(parts) < 9:
                continue
            diff = int(parts[9]) if len(parts) >= 10 else 0
            cname = parts[8]
            if diff >= 2 or cname not in cls_to_id:
                continue
            raw_count += 1
            pts_raw = np.array(parts[:8], dtype=np.float32).reshape(4, 2)
            pts_clip = np.clip(pts_raw, 0.0, 800.0)
            (_, _), (wr, hr), _ = cv2.minAreaRect(pts_raw)
            (_, _), (wc, hc), _ = cv2.minAreaRect(pts_clip)
            box_can = poly8_to_canonical_xywhr(pts_clip.reshape(1, 8))
            p8_box = xywhr_to_poly8_np(box_can.astype(np.float32))[0]
            kept = min(float(wc), float(hc)) >= float(min_side)
            if kept:
                geom_kept_count += 1
                kept_p8.append(p8_box)
                kept_cls.append(cls_to_id[cname])
                kept_raw_ids.append(obj_id)
            else:
                reason = "edge_clipped_below_2px" if min(float(wr), float(hr)) >= float(min_side) else "raw_side_below_2px"
                reason_counts[reason] += 1
                is_vt_raw = math.sqrt(max(float(wr * hr), 0.0)) < 8.0
                if is_vt_raw:
                    vt_diff_counts[reason] += 1
                dropped_p8.append(p8_box)
                dropped_cls.append(cls_to_id[cname])
                dropped_raw_ids_st.append(obj_id)
                dropped_records.append(
                    {
                        "stem": stem,
                        "raw_obj_idx": obj_id,
                        "cls": cname,
                        "reason": reason,
                        "raw_wh": [round(float(wr), 3), round(float(hr), 3)],
                        "clipped_wh": [round(float(wc), 3), round(float(hc), 3)],
                        "is_vt_raw": is_vt_raw,
                    }
                )

        if geom is not None:
            g_bx, g_cl = geom.read_dota_label(lp, min_side=min_side, clip=True)
            if len(g_bx) != len(kept_cls) or (len(g_cl) and not np.array_equal(g_cl, np.asarray(kept_cls, dtype=np.int64))):
                unexplained_mismatches.append({"stem": stem, "source": "geometry_class_or_count", "expected": len(kept_cls), "got": int(len(g_bx))})
            elif len(g_bx) > 0:
                g_can = poly8_to_canonical_xywhr(np.asarray(kept_p8, dtype=np.float32))
                c_diff = float(np.max(np.abs(np.asarray(g_bx[:, :2]) - g_can[:, :2])))
                if c_diff > 0.5:
                    unexplained_mismatches.append({"stem": stem, "source": "geometry_center_diff", "max_diff_px": round(c_diff, 4)})

        p8_arr = np.asarray(kept_p8, dtype=np.float32).reshape(-1, 8)
        cl_arr = np.asarray(kept_cls, dtype=np.int64)
        can_arr = poly8_to_canonical_xywhr(p8_arr)
        eval_indices = list(range(len(cl_arr)))

        if ek_by_stem is not None:
            einf = ek_by_stem.get(stem)
            if einf is None and len(cl_arr) > 0:
                for ki in range(len(cl_arr)):
                    unexplained_mismatches.append({"stem": stem, "source": "aitodr_evalkit_missing_stem", "kept_idx": ki})
            elif einf is not None:
                ek_p8, ek_cl = _extract_ek_poly8_and_labels(einf)
                ek_total_count += len(ek_cl)
                # Strict 1-to-1 verification even when len(ek_cl) == 0 (never leave silent eval_indices=-1!)
                eval_indices = [-1] * len(cl_arr)
                used_ek = set()
                iou_ke = rotated_iou_matrix(p8_arr, ek_p8, iou_backend=iou_backend) if (len(cl_arr) and len(ek_cl)) else np.zeros((len(cl_arr), len(ek_cl)), dtype=np.float32)
                for ki in range(len(cl_arr)):
                    c_ok = (ek_cl == cl_arr[ki]) if len(ek_cl) else np.zeros((0,), dtype=bool)
                    best_e, best_iou = -1, -1.0
                    for ei in np.flatnonzero(c_ok):
                        if int(ei) in used_ek:
                            continue
                        val_i = float(iou_ke[ki, ei])
                        if val_i > best_iou:
                            best_iou = val_i
                            best_e = int(ei)
                    if best_e >= 0 and best_iou >= 0.90:
                        eval_indices[ki] = best_e
                        used_ek.add(best_e)
                        ek_matched_kept_count += 1
                    else:
                        unexplained_mismatches.append({"stem": stem, "source": "ek_unmatched_kept_gt", "kept_idx": ki, "best_iou": round(best_iou, 4)})

                rem_ek = [ei for ei in range(len(ek_cl)) if ei not in used_ek]
                if rem_ek:
                    used_drop = set()
                    if dropped_p8:
                        dp8_arr = np.asarray(dropped_p8, dtype=np.float32).reshape(-1, 8)
                        dcl_arr = np.asarray(dropped_cls, dtype=np.int64)
                        iou_de = rotated_iou_matrix(dp8_arr, ek_p8[rem_ek], iou_backend=iou_backend)
                        for loc_i, ei in enumerate(rem_ek):
                            best_d, best_diou = -1, -1.0
                            for di in np.flatnonzero(dcl_arr == ek_cl[ei]):
                                if int(di) in used_drop:
                                    continue
                                if float(iou_de[di, loc_i]) > best_diou:
                                    best_diou = float(iou_de[di, loc_i])
                                    best_d = int(di)
                            if best_d >= 0 and best_diou >= 0.50:
                                used_drop.add(best_d)
                                ek_matched_raw_only_count += 1
                            else:
                                unexplained_mismatches.append({"stem": stem, "source": "ek_extra_unaccounted_gt", "eval_idx": int(ei)})
                    else:
                        for ei in rem_ek:
                            unexplained_mismatches.append({"stem": stem, "source": "ek_extra_unaccounted_gt", "eval_idx": int(ei)})

        gt_table[stem] = {
            "poly8": p8_arr,
            "cls": cl_arr,
            "can": can_arr,
            "raw_obj_ids": kept_raw_ids,
            "eval_indices": eval_indices,
        }

    reconcile = {
        "n_val_images_woX": len(stems),
        "val_stems_sha256": val_stems_sha,
        "val_labels_sha256": hash_val_label_contents(val_labels, stems),
        "raw_valid_diff_lt2": raw_count,
        "geometry_kept_min_side_2px": geom_kept_count,
        "ek_load_gt_count": ek_total_count if ek_by_stem is not None else geom_kept_count,
        "ek_matched_geom_kept_count": ek_matched_kept_count if ek_by_stem is not None else geom_kept_count,
        "ek_matched_dropped_lt2px_count": ek_matched_raw_only_count,
        "dropped_total": raw_count - geom_kept_count,
        "reason_counts": dict(reason_counts),
        "vt_dropped_counts": dict(vt_diff_counts),
        "unexplained_diff_count": len(unexplained_mismatches),
        "unexplained_sample": unexplained_mismatches[:20],
        "unexplained_mismatches": unexplained_mismatches,
        "canonical_map_sample": [
            {"stem": st, "n_kept": len(gt_table[st]["cls"]), "raw_obj_ids_head": gt_table[st]["raw_obj_ids"][:5], "eval_indices_head": gt_table[st]["eval_indices"][:5]}
            for st in stems[:20]
        ],
        "dropped_records_count": len(dropped_records),
        "dropped_sample": dropped_records[:50],
    }
    return gt_table, reconcile


def fast_nms_probiou_keep(
    boxes_xywhr: np.ndarray,
    scores: np.ndarray,
    classes: np.ndarray,
    iou_thr: float = 0.7,
    max_det: int = 12000,
    max_nms: int = 30000,
    max_wh: float = 7680.0,
) -> np.ndarray:
    """Fast-NMS matching Ultralytics `TorchNMS.fast_nms` (`batch_probiou` triu > iou_thr, `max_wh` class offset, `max_nms` cap)."""
    if len(scores) == 0:
        return np.zeros((0,), dtype=np.int64)
    try:
        from ultralytics.utils.metrics import batch_probiou
    except ImportError:
        from stage2_s17_diag import _probiou_pair_fallback as batch_probiou

    scores_t = torch.as_tensor(scores, dtype=torch.float32)
    order_t = torch.argsort(scores_t, descending=True)[:max_nms]
    order = order_t.cpu().numpy()
    bx_t = torch.as_tensor(boxes_xywhr[order], dtype=torch.float32)
    cls_t = torch.as_tensor(classes[order], dtype=torch.int64)

    kept_positions: List[int] = []
    for cid in torch.unique(cls_t, sorted=True).tolist():
        idx_c = torch.nonzero(cls_t == cid, as_tuple=False).squeeze(1)
        if len(idx_c) == 0:
            continue
        if len(idx_c) == 1:
            kept_positions.append(int(idx_c[0].item()))
            continue
        bc = bx_t[idx_c]
        cid_off = float(cid) * float(max_wh)
        bc_off = torch.cat((bc[:, :2] + cid_off, bc[:, 2:5]), dim=-1)
        iou = batch_probiou(bc_off, bc_off)
        iou.triu_(diagonal=1)
        keep_mask = (iou > float(iou_thr)).sum(0) <= 0
        for loc_k in torch.nonzero(keep_mask, as_tuple=False).squeeze(1).tolist():
            kept_positions.append(int(idx_c[loc_k].item()))

    if not kept_positions:
        return np.zeros((0,), dtype=np.int64)
    kept_positions.sort()
    return order[np.asarray(kept_positions[:max_det], dtype=np.int64)]


def greedy_nms_probiou_global_order(
    boxes_xywhr: np.ndarray,
    scores: np.ndarray,
    classes: np.ndarray,
    iou_thr: float = 0.7,
    max_det: int = 12000,
    max_nms: int = 30000,
) -> np.ndarray:
    """Greedy class-aware NMS using global descending score order & `max_nms` cap (strict `> iou_thr`, isolating ONLY NMS vs Fast-NMS)."""
    if len(scores) == 0:
        return np.zeros((0,), dtype=np.int64)
    try:
        from ultralytics.utils.metrics import batch_probiou
    except ImportError:
        from stage2_s17_diag import _probiou_pair_fallback as batch_probiou

    scores_t = torch.as_tensor(scores, dtype=torch.float32)
    order = torch.argsort(scores_t, descending=True)[:max_nms].cpu().numpy()
    bx_ord = torch.as_tensor(boxes_xywhr[order], dtype=torch.float32)
    c_ord = classes[order]
    suppressed = np.zeros((len(order),), dtype=bool)
    kept: List[int] = []
    for i in range(len(order)):
        if suppressed[i]:
            continue
        kept.append(int(order[i]))
        if len(kept) >= max_det:
            break
        rem = np.flatnonzero((~suppressed[i + 1 :]) & (c_ord[i + 1 :] == c_ord[i])) + (i + 1)
        if len(rem) > 0:
            ious = batch_probiou(bx_ord[i : i + 1], bx_ord[rem]).squeeze(0).numpy()
            suppressed[rem[ious > float(iou_thr)]] = True
    return np.asarray(kept, dtype=np.int64)


def _letterbox_bgr(img_bgr: np.ndarray, new_shape: Tuple[int, int] = (800, 800)) -> Tuple[np.ndarray, float, Tuple[float, float]]:
    """Exact Ultralytics LetterBox (`auto=False, scaleFill=False, stride=32`) returning `(bgr_800, gain, (pad_w, pad_h))`."""
    try:
        from ultralytics.data.augment import LetterBox

        lb = LetterBox(new_shape=new_shape, auto=False, scaleFill=False, scaleup=True, stride=32)
        out = lb(image=img_bgr)
        h0, w0 = img_bgr.shape[:2]
        gain = min(new_shape[0] / h0, new_shape[1] / w0)
        pad_w = (new_shape[1] - w0 * gain) / 2.0
        pad_h = (new_shape[0] - h0 * gain) / 2.0
        return out, float(gain), (float(pad_w), float(pad_h))
    except ImportError:
        h0, w0 = img_bgr.shape[:2]
        gain = min(new_shape[0] / h0, new_shape[1] / w0)
        nw, nh = int(round(w0 * gain)), int(round(h0 * gain))
        dw, dh = (new_shape[1] - nw) / 2.0, (new_shape[0] - nh) / 2.0
        if (w0, h0) != (nw, nh):
            img_bgr = cv2.resize(img_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
        top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
        left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
        out = cv2.copyMakeBorder(img_bgr, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))
        return out, float(gain), (float(dw), float(dh))


def _resolve_raw_branch_dicts(
    raw: Any,
    end2end: bool,
    fuse_branch: Optional[str] = None,
) -> Tuple[Optional[Dict[str, Any]], Optional[Dict[str, Any]]]:
    """Resolve raw `OBB26` forward output into `(raw_o2o, raw_o2m)` across unfused dual dict, fused `o2o`, and flat fused `o2m`."""
    if not isinstance(raw, dict):
        return None, None
    raw_o2o = raw["one2one"] if isinstance(raw.get("one2one"), dict) and ("boxes" in raw["one2one"]) else None
    raw_o2m = raw["one2many"] if isinstance(raw.get("one2many"), dict) and ("boxes" in raw["one2many"]) else None
    if raw_o2o is None and raw_o2m is None and ("boxes" in raw):
        target_is_o2o = (fuse_branch == "o2o") or (fuse_branch is None and bool(end2end))
        if target_is_o2o:
            raw_o2o = raw
        else:
            raw_o2m = raw
    return raw_o2o, raw_o2m


def _o2o_pool_to_topk_preds(
    boxes_xywhr: np.ndarray,
    scores_mat: np.ndarray,
    conf_thr: float = 0.05,
    max_det: int = 12000,
) -> tuple:
    """Replicate Ultralytics `Detect.get_topk_index` + `postprocess` + strict `> conf_thr` filter on raw `o2o` pools."""
    bx_t = torch.as_tensor(boxes_xywhr, dtype=torch.float32)
    sc_t = torch.as_tensor(scores_mat, dtype=torch.float32)
    if sc_t.numel() == 0:
        return (
            np.zeros((0, 8), dtype=np.float32),
            np.zeros((0,), dtype=np.int64),
            np.zeros((0,), dtype=np.float32),
            np.zeros((0, 5), dtype=np.float32),
        )
    anchors, nc = int(sc_t.shape[0]), int(sc_t.shape[1])
    k = min(int(max_det), anchors)
    ori_index = torch.topk(sc_t.max(dim=-1).values, k, dim=-1).indices
    scores_g = sc_t[ori_index]
    scores_flat, idx_flat = torch.topk(scores_g.flatten(), k, dim=-1)
    labels_t = (idx_flat % nc).to(dtype=torch.int64)
    anc_idx = ori_index[idx_flat // nc]
    keep = scores_flat > float(conf_thr)
    if int(keep.sum().item()) == 0:
        return (
            np.zeros((0, 8), dtype=np.float32),
            np.zeros((0,), dtype=np.int64),
            np.zeros((0,), dtype=np.float32),
            np.zeros((0, 5), dtype=np.float32),
        )
    bx_k = bx_t[anc_idx[keep]].cpu().numpy().astype(np.float32)
    cl_k = labels_t[keep].cpu().numpy().astype(np.int64)
    sc_k = scores_flat[keep].cpu().numpy().astype(np.float32)
    return (xywhr_to_poly8_np(bx_k).astype(np.float32), cl_k, sc_k, bx_k)


def _extract_letterbox_raw_pools(
    weights: Path,
    paths: Sequence[str],
    stems: Sequence[str],
    device: str = "cuda:0",
    batch: int = 8,
    use_half: bool = False,
    do_fuse: bool = False,
    fuse_branch: Optional[str] = None,
) -> Dict[str, Any]:
    """Decode raw `one2one` & `one2many` pools with exact LetterBox(800), inverse scaling, optional `fuse()` (nested or flat) and `FP16`."""
    from ultralytics import YOLO

    t0 = time.monotonic()
    yolo = YOLO(str(weights))
    net = yolo.model.to(device).eval()
    head = net.model[-1]
    if do_fuse:
        if fuse_branch is not None and hasattr(head, "end2end"):
            head.end2end = (fuse_branch == "o2o")
        if hasattr(net, "fuse"):
            net = net.fuse()
    head = net.model[-1]
    nc = int(head.nc)
    orig_infer = head._inference
    head._inference = lambda d: orig_infer(dict(d) if isinstance(d, dict) else d)
    dtype_t = torch.float16 if use_half else torch.float32
    if use_half:
        net = net.half()

    o2o_b_map, o2o_s_map, o2m_b_map, o2m_s_map = {}, {}, {}, {}
    try:
        with torch.no_grad():
            for i0 in range(0, len(paths), batch):
                b_paths = paths[i0 : i0 + batch]
                b_stems = stems[i0 : i0 + batch]
                imgs_rgb, gains, pads = [], [], []
                for fp in b_paths:
                    bgr = cv2.imread(fp)
                    lb_bgr, g, (pw, ph) = _letterbox_bgr(bgr, (800, 800))
                    imgs_rgb.append(cv2.cvtColor(lb_bgr, cv2.COLOR_BGR2RGB))
                    gains.append(g)
                    pads.append((pw, ph))

                x = torch.from_numpy(np.stack(imgs_rgb)).permute(0, 3, 1, 2).to(device=device, dtype=dtype_t) / 255.0
                out = net(x)
                raw = out[1] if isinstance(out, tuple) else out
                raw_o2o, raw_o2m = _resolve_raw_branch_dicts(raw, bool(getattr(head, "end2end", False)), fuse_branch=fuse_branch)
                if raw_o2o is not None:
                    y_o2o = orig_infer(dict(raw_o2o)).permute(0, 2, 1)
                    b1 = torch.cat([y_o2o[:, :, :4], y_o2o[:, :, 4 + nc : 5 + nc]], dim=-1).float().cpu().numpy().astype(np.float32)
                    s1 = y_o2o[:, :, 4 : 4 + nc].float().cpu().numpy().astype(np.float32)
                else:
                    b1, s1 = None, None
                if raw_o2m is not None:
                    y_o2m = orig_infer(dict(raw_o2m)).permute(0, 2, 1)
                    b2 = torch.cat([y_o2m[:, :, :4], y_o2m[:, :, 4 + nc : 5 + nc]], dim=-1).float().cpu().numpy().astype(np.float32)
                    s2 = y_o2m[:, :, 4 : 4 + nc].float().cpu().numpy().astype(np.float32)
                else:
                    b2, s2 = None, None
                for bi, st in enumerate(b_stems):
                    g = gains[bi]
                    pw, ph = pads[bi]
                    if b1 is not None and s1 is not None:
                        bx1 = b1[bi].copy()
                        bx1[:, 0] = (bx1[:, 0] - pw) / g
                        bx1[:, 1] = (bx1[:, 1] - ph) / g
                        bx1[:, 2] = bx1[:, 2] / g
                        bx1[:, 3] = bx1[:, 3] / g
                        o2o_b_map[st], o2o_s_map[st] = bx1, s1[bi]
                    if b2 is not None and s2 is not None:
                        bx2 = b2[bi].copy()
                        bx2[:, 0] = (bx2[:, 0] - pw) / g
                        bx2[:, 1] = (bx2[:, 1] - ph) / g
                        bx2[:, 2] = bx2[:, 2] / g
                        bx2[:, 3] = bx2[:, 3] / g
                        o2m_b_map[st], o2m_s_map[st] = bx2, s2[bi]
    finally:
        head._inference = orig_infer
    del yolo, net
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    if len(stems) > 0:
        if fuse_branch == "o2m" and len(o2m_b_map) != len(stems):
            raise RuntimeError(f"Expected fused o2m raw pools for {len(stems)} stems, got {len(o2m_b_map)} (o2o={len(o2o_b_map)})")
        if fuse_branch == "o2o" and len(o2o_b_map) != len(stems):
            raise RuntimeError(f"Expected fused o2o raw pools for {len(stems)} stems, got {len(o2o_b_map)} (o2m={len(o2m_b_map)})")
        if not do_fuse and len(o2m_b_map) != len(stems):
            raise RuntimeError(f"Expected unfused o2m raw pools for {len(stems)} stems, got {len(o2m_b_map)}")

    return {
        "o2o_boxes": o2o_b_map,
        "o2o_scores": o2o_s_map,
        "o2m_boxes": o2m_b_map,
        "o2m_scores": o2m_s_map,
        "elapsed_sec": round(time.monotonic() - t0, 2),
    }


def _compare_preds_per_image(
    preds_a: Dict[str, tuple],
    preds_b: Dict[str, tuple],
    stems: Sequence[str],
    iou_backend=None,
    score_floor: float = 0.001,
    max_iou_check: int = 12000,
) -> Dict[str, Any]:
    """Verify per-image full box count, monotonic score order, class IDs, score delta, and rotated IoU parity."""
    if iou_backend is None:
        iou_backend = _make_poly_iou_backend()
    n_checked = 0
    n_count_mismatch = 0
    n_cls_mismatch = 0
    n_order_mismatch = 0
    n_unmatched_box = 0
    max_score_diff = 0.0
    max_center_diff = 0.0
    min_matched_iou = 1.0

    for st in stems:
        pa0, ca0, sa0, _ = preds_a[st]
        pb0, cb0, sb0, _ = preds_b[st]
        ma = sa0 >= float(score_floor)
        mb = sb0 >= float(score_floor)
        pa, ca, sa = pa0[ma], ca0[ma], sa0[ma]
        pb, cb_arr, sb = pb0[mb], cb0[mb], sb0[mb]
        n_checked += 1
        if len(sa) > 1 and np.any(np.diff(sa) > 1e-6):
            n_order_mismatch += 1
        if len(sb) > 1 and np.any(np.diff(sb) > 1e-6):
            n_order_mismatch += 1
        if len(sa) != len(sb):
            n_count_mismatch += 1
        if len(sa) == 0 and len(sb) == 0:
            continue
        if len(sa) == 0 or len(sb) == 0:
            n_unmatched_box += max(len(sa), len(sb))
            min_matched_iou = 0.0
            continue

        oa = np.argsort(-sa, kind="mergesort")
        ob = np.argsort(-sb, kind="mergesort")
        n_cmp = min(len(oa), len(ob))
        pa_s, ca_s, sa_s = pa[oa[:n_cmp]], ca[oa[:n_cmp]], sa[oa[:n_cmp]]
        pb_s, cb_s, sb_s = pb[ob[:n_cmp]], cb_arr[ob[:n_cmp]], sb[ob[:n_cmp]]

        s_diff = float(np.max(np.abs(sa_s - sb_s)))
        max_score_diff = max(max_score_diff, s_diff)
        if not np.array_equal(ca_s, cb_s):
            if not (Counter(ca_s.tolist()) == Counter(cb_s.tolist()) and s_diff < 5e-4):
                n_cls_mismatch += 1

        k_geo = min(n_cmp, max_iou_check)
        pa_g, ca_g, sa_g = pa_s[:k_geo], ca_s[:k_geo], sa_s[:k_geo]
        pb_g, cb_g, sb_g = pb_s[:k_geo], cb_s[:k_geo], sb_s[:k_geo]
        iou_m = rotated_iou_matrix(pa_g, pb_g, iou_backend=iou_backend)
        cana = poly8_to_canonical_xywhr(pa_g)
        canb = poly8_to_canonical_xywhr(pb_g)
        used_b = set()
        for ia in range(k_geo):
            # Strict positional correspondence first unless identical tie score within 1e-4 requires tie-group matching
            if ia not in used_b and cb_g[ia] == ca_g[ia] and abs(float(sa_g[ia] - sb_g[ia])) <= 1e-3 and float(iou_m[ia, ia]) >= 0.98:
                best_ib = ia
            else:
                cand_b = [ib for ib in range(k_geo) if ib not in used_b and cb_g[ib] == ca_g[ia] and abs(float(sa_g[ia] - sb_g[ib])) < 1e-4]
                if not cand_b:
                    n_unmatched_box += 1
                    min_matched_iou = 0.0
                    continue
                best_ib = max(cand_b, key=lambda ib: float(iou_m[ia, ib]))
            used_b.add(best_ib)
            min_matched_iou = min(min_matched_iou, float(iou_m[ia, best_ib]))
            max_center_diff = max(max_center_diff, float(np.hypot(cana[ia, 0] - canb[best_ib, 0], cana[ia, 1] - canb[best_ib, 1])))

    return {
        "n_stems_checked": n_checked,
        "count_mismatch_stems": n_count_mismatch,
        "cls_mismatch_stems": n_cls_mismatch,
        "order_mismatch_stems": n_order_mismatch,
        "unmatched_box_count": n_unmatched_box,
        "max_score_abs_diff": round(max_score_diff, 6),
        "max_center_diff_px": round(max_center_diff, 4),
        "min_matched_iou": round(min_matched_iou, 6),
        "per_image_parity_ok": bool(
            n_count_mismatch == 0
            and n_cls_mismatch == 0
            and n_order_mismatch == 0
            and n_unmatched_box == 0
            and max_score_diff <= 1e-3
            and max_center_diff <= 0.5
            and min_matched_iou >= 0.98
        ),
    }


def _collect_official_predict_memory(
    weights: Path,
    paths: Sequence[str],
    stems: Sequence[str],
    nms: Optional[bool],
    conf: float,
    max_det: int = 12000,
    chunk: int = 32,
    device: Any = 0,
) -> Dict[str, tuple]:
    """Run official `YOLO.predict` in memory returning `{stem: (poly8, cls_id, conf, canonical_xywhr)}`."""
    from ultralytics import YOLO

    yolo = YOLO(str(weights))
    preds: Dict[str, tuple] = {}
    for i0 in range(0, len(paths), chunk):
        src = list(paths[i0 : i0 + chunk])
        st_chunk = list(stems[i0 : i0 + chunk])
        results = yolo.predict(src, imgsz=800, conf=conf, max_det=max_det, nms=nms, batch=chunk, device=device, stream=False, verbose=False)
        for st, res in zip(st_chunk, results):
            ob = res.obb
            if ob is None or len(ob) == 0:
                preds[st] = (
                    np.zeros((0, 8), dtype=np.float32),
                    np.zeros((0,), dtype=np.int64),
                    np.zeros((0,), dtype=np.float32),
                    np.zeros((0, 5), dtype=np.float32),
                )
            else:
                p8 = ob.xyxyxyxy.detach().cpu().numpy().reshape(-1, 8).astype(np.float32)
                ci = ob.cls.detach().cpu().numpy().astype(np.int64)
                sc = ob.conf.detach().cpu().numpy().astype(np.float32)
                bx = ob.xywhr.detach().cpu().numpy().astype(np.float32)
                ord_i = np.argsort(-sc, kind="mergesort")
                preds[st] = (p8[ord_i], ci[ord_i], sc[ord_i], bx[ord_i])
    del yolo
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return preds


def _read_dota_txt_predictions(pred_dir: Path, stems: Sequence[str], ek) -> Dict[str, tuple]:
    """Load DOTA TXT saved by `cp.predict_and_eval` into `(poly8, cls_id, conf, canonical_xywhr)`."""
    cls_to_id = {c: i for i, c in enumerate(ek.CLASSES)}
    by_stem_poly: Dict[str, List[List[float]]] = defaultdict(list)
    by_stem_cls: Dict[str, List[int]] = defaultdict(list)
    by_stem_sc: Dict[str, List[float]] = defaultdict(list)

    task1_files = sorted(pred_dir.glob("Task1_*.txt"))
    if task1_files:
        for tf in task1_files:
            cname = tf.stem[len("Task1_") :]
            if cname not in cls_to_id:
                continue
            cid = cls_to_id[cname]
            for line in tf.read_text(encoding="utf-8", errors="ignore").splitlines():
                p = line.split()
                if len(p) >= 10:
                    by_stem_poly[p[0]].append([float(v) for v in p[2:10]])
                    by_stem_cls[p[0]].append(cid)
                    by_stem_sc[p[0]].append(float(p[1]))
    else:
        for sf in sorted(pred_dir.glob("*.txt")):
            st = sf.stem
            for line in sf.read_text(encoding="utf-8", errors="ignore").splitlines():
                p = line.split()
                if len(p) >= 10 and p[8] in cls_to_id:
                    by_stem_poly[st].append([float(v) for v in p[:8]])
                    by_stem_cls[st].append(cls_to_id[p[8]])
                    by_stem_sc[st].append(float(p[9]))

    preds_dict: Dict[str, tuple] = {}
    for st in stems:
        if by_stem_poly[st]:
            p8 = np.asarray(by_stem_poly[st], dtype=np.float32).reshape(-1, 8)
            ci = np.asarray(by_stem_cls[st], dtype=np.int64)
            sc = np.asarray(by_stem_sc[st], dtype=np.float32)
            bx = poly8_to_canonical_xywhr(p8).astype(np.float32)
            ord_i = np.argsort(-sc, kind="mergesort")
            preds_dict[st] = (p8[ord_i], ci[ord_i], sc[ord_i], bx[ord_i])
        else:
            preds_dict[st] = (
                np.zeros((0, 8), dtype=np.float32),
                np.zeros((0,), dtype=np.int64),
                np.zeros((0,), dtype=np.float32),
                np.zeros((0, 5), dtype=np.float32),
            )
    return preds_dict


def _pool_to_preds_ablation(
    boxes_by_stem: Dict[str, np.ndarray],
    scores_by_stem: Dict[str, np.ndarray],
    stems: Sequence[str],
    single_label: bool,
    nms_algo: str,
    conf_thr: float = 0.001,
    max_det: int = 12000,
    iou_nms: float = 0.7,
) -> Dict[str, tuple]:
    """Controlled pool ablation fixing identical global score order, cap, and inputs across NMS variants."""
    preds_dict: Dict[str, tuple] = {}
    for stem in stems:
        bx_all = np.asarray(boxes_by_stem[stem], dtype=np.float32)
        sc_mat = np.asarray(scores_by_stem[stem], dtype=np.float32)
        if single_label:
            c_best = np.argmax(sc_mat, axis=1).astype(np.int64)
            s_best = sc_mat[np.arange(len(sc_mat)), c_best]
            keep_c = np.flatnonzero(s_best > float(conf_thr))
            a_idx, c_idx, sc = keep_c, c_best[keep_c], s_best[keep_c]
        else:
            a_idx, c_idx = np.nonzero(sc_mat > float(conf_thr))
            sc = sc_mat[a_idx, c_idx]

        bx = bx_all[a_idx]
        if len(sc) > 0:
            if nms_algo == "fast":
                keep = fast_nms_probiou_keep(bx, sc, c_idx, iou_thr=iou_nms, max_det=max_det)
            elif nms_algo == "greedy_global":
                keep = greedy_nms_probiou_global_order(bx, sc, c_idx, iou_thr=iou_nms, max_det=max_det)
            elif nms_algo == "greedy_per_cls":
                keep = block_rotated_nms_probiou(bx, sc, c_idx, iou_thr=iou_nms, max_det=max_det)
            else:
                raise ValueError(nms_algo)
            bx, sc, c_idx = bx[keep], sc[keep], c_idx[keep]
        p8 = xywhr_to_poly8_np(bx)
        preds_dict[stem] = (p8.astype(np.float32), c_idx.astype(np.int64), sc.astype(np.float32), bx.astype(np.float32))
    return preds_dict


def run_nms_parity_and_bootstrap(args) -> Dict[str, Any]:
    """Module M-6A.1: Official in-memory & TXT cache `< 1e-4` parity FIRST -> single-draw seeded bootstrap -> NMS ablation."""
    repo = Path(args.repo)
    sys.path.insert(0, str(repo / "scripts/c11"))
    sys.path.insert(0, str(repo / "scripts/c11x"))
    import aitodr_data as ad
    import aitodr_evalkit as ek
    import c11_bootstrap as cb
    import c11_pipeline as cp

    assert hasattr(cb, "evaluate_from_cache"), "FATAL: c11_bootstrap.evaluate_from_cache missing!"

    val_images = Path(args.val_images)
    val_labels = Path(args.val_labels)
    xv = ad.xview_stems()
    exclude = xv["trainval"] | xv["test"]
    stems, val_stems_sha = verify_val_dataset_integrity(val_images, val_labels, exclude, Path(args.manifest) if args.manifest else None)
    infos = _load_gt_safe(ek, val_labels, val_images, exclude)
    stems = [i["stem"] for i in infos]
    paths = [str(val_images / f"{s}.png") for s in stems]

    step5_dir = Path(args.step5_dir)
    c0_pt = step5_dir / "C0_Iso_s42_ep24" / "train" / "weights" / "last.pt"
    bx_pt = step5_dir / "BoxLive_O2O_s42_ep24" / "train" / "weights" / "last_standard_obb26.pt"
    assert c0_pt.exists() and bx_pt.exists(), f"Missing Step-5 checkpoints: {c0_pt}, {bx_pt}"

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    iou_be = _make_poly_iou_backend()
    ablation_res: Dict[str, Any] = {}
    official_caches: Dict[str, Any] = {}
    official_metrics: Dict[str, Dict[str, float]] = {}

    orig_sz = cp.EVAL.get("imgsz", 800) if hasattr(cp, "EVAL") else 800
    orig_md = cp.EVAL.get("max_det", 12000) if hasattr(cp, "EVAL") else 12000
    try:
        if hasattr(cp, "EVAL"):
            cp.EVAL["imgsz"] = 800
            cp.EVAL["max_det"] = 12000

        for arm, pt in (("C0_Iso", c0_pt), ("BoxLive_O2O", bx_pt)):
            dota_dir = out_dir / f"dota_official_{arm}_nms12k"
            st_off = cp.predict_and_eval(
                pt, val_labels, val_images, out_dir / f"official_{arm}_nms12k.json",
                head="nms", version="oc", exclude_stems=exclude, save_dota_dir=dota_dir,
            )
            m_off = {k: float(st_off[k]) for k in METRICS_7}
            official_metrics[arm] = m_off

            # 1. In-memory official predictions cache (< 1e-4 gate FIRST!) & per-image TXT round-trip check
            preds_mem = _collect_official_predict_memory(pt, paths, stems, nms=None, conf=0.001, max_det=12000)
            m_mem, c_mem = _eval_preds_official(preds_mem, infos, ek, cb)
            mem_diff = _max_finite_abs_diff(m_mem, m_off, METRICS_7)

            preds_txt = _read_dota_txt_predictions(dota_dir, stems, ek)
            m_txt, _ = _eval_preds_official(preds_txt, infos, ek, cb)
            txt_diff = _max_finite_abs_diff(m_txt, m_off, METRICS_7)
            txt_per_img = _compare_preds_per_image(preds_mem, preds_txt, stems, iou_backend=iou_be, score_floor=0.001)

            official_caches[arm] = c_mem

            # 2. Controlled ablation isolating BOTH NMS/multi-label AND precision/fusion (`use_half`, `do_fuse`)
            pools_fp32_unfused = _extract_letterbox_raw_pools(pt, paths, stems, device="cuda:0", batch=8, use_half=False, do_fuse=False)
            from ultralytics.utils.nms import TorchNMS
            from ultralytics.utils.metrics import batch_probiou

            torch_fast_parity_mismatches = 0
            for st_c in stems[:20]:
                bx_c = pools_fp32_unfused["o2m_boxes"][st_c]
                sc_c = pools_fp32_unfused["o2m_scores"][st_c]
                cb_t = np.argmax(sc_c, axis=1).astype(np.int64)
                sb_t = sc_c[np.arange(len(sc_c)), cb_t]
                kc = np.flatnonzero(sb_t > 0.001)
                if len(kc) > 1:
                    ours_k = fast_nms_probiou_keep(bx_c[kc], sb_t[kc], cb_t[kc], iou_thr=0.7, max_det=12000)
                    ord_k = torch.argsort(torch.as_tensor(sb_t[kc], dtype=torch.float32), descending=True)[:30000].cpu().numpy()
                    bxt = torch.as_tensor(bx_c[kc][ord_k], dtype=torch.float32)
                    sct = torch.as_tensor(sb_t[kc][ord_k], dtype=torch.float32)
                    clt = torch.as_tensor(cb_t[kc][ord_k], dtype=torch.float32)
                    bxt_off = torch.cat((bxt[:, :2] + clt[:, None] * 7680.0, bxt[:, 2:5]), dim=-1)
                    keep_tn = TorchNMS.fast_nms(bxt_off, sct, iou_threshold=0.7, iou_func=batch_probiou)[:12000].cpu().numpy()
                    if not np.array_equal(kc[ours_k], kc[ord_k[keep_tn]]):
                        torch_fast_parity_mismatches += 1
            if torch_fast_parity_mismatches != 0:
                raise RuntimeError(f"{arm} fast_nms_probiou_keep diverged from TorchNMS.fast_nms on {torch_fast_parity_mismatches} stems!")

            variants = {}
            for vname, sl, nalgo in (
                ("pool_single_fast_fp32_unfused", True, "fast"),
                ("pool_multi_fast_fp32_unfused", False, "fast"),
                ("pool_single_greedy_global_fp32_unfused", True, "greedy_global"),
                ("pool_multi_greedy_global_fp32_unfused", False, "greedy_global"),
                ("pool_multi_greedy_percls_fp32_unfused", False, "greedy_per_cls"),
            ):
                p_v = _pool_to_preds_ablation(pools_fp32_unfused["o2m_boxes"], pools_fp32_unfused["o2m_scores"], stems, single_label=sl, nms_algo=nalgo)
                m_v, _ = _eval_preds_official(p_v, infos, ek, cb)
                variants[vname] = {"metrics": m_v, "max_abs_diff_vs_official": _max_finite_abs_diff(m_v, m_off, METRICS_7)}
            del pools_fp32_unfused
            gc.collect()

            for vname, uh, df in (
                ("pool_single_fast_fp32_fused", False, True),
                ("pool_single_fast_fp16_unfused", True, False),
                ("pool_single_fast_fp16_fused", True, True),
            ):
                pools_x = _extract_letterbox_raw_pools(pt, paths, stems, device="cuda:0", batch=8, use_half=uh, do_fuse=df, fuse_branch="o2m" if df else None)
                p_v = _pool_to_preds_ablation(pools_x["o2m_boxes"], pools_x["o2m_scores"], stems, single_label=True, nms_algo="fast")
                m_v, _ = _eval_preds_official(p_v, infos, ek, cb)
                variants[vname] = {"metrics": m_v, "max_abs_diff_vs_official": _max_finite_abs_diff(m_v, m_off, METRICS_7)}
                del pools_x
                gc.collect()

            ablation_res[arm] = {
                "official": m_off,
                "in_memory_official_cache": {"metrics": m_mem, "max_abs_diff_vs_official": mem_diff},
                "txt_roundtrip": {"metrics": m_txt, "max_abs_diff_vs_official": txt_diff, "per_image_check": txt_per_img},
                "torch_fast_nms_mismatch_stems": torch_fast_parity_mismatches,
                "variants": variants,
            }
    finally:
        if hasattr(cp, "EVAL"):
            cp.EVAL["imgsz"] = orig_sz
            cp.EVAL["max_det"] = orig_md

    inmem_parity_ok = all(ablation_res[a]["in_memory_official_cache"]["max_abs_diff_vs_official"] < 1e-4 for a in ("C0_Iso", "BoxLive_O2O"))
    txt_parity_ok = all(
        ablation_res[a]["txt_roundtrip"]["max_abs_diff_vs_official"] < 1e-4
        and ablation_res[a]["txt_roundtrip"]["per_image_check"].get("per_image_parity_ok") is True
        for a in ("C0_Iso", "BoxLive_O2O")
    )
    if not inmem_parity_ok:
        raise RuntimeError(f"M-6A.1 parity FAILED before bootstrap: inmem={ablation_res['C0_Iso']['in_memory_official_cache']['max_abs_diff_vs_official']} / {ablation_res['BoxLive_O2O']['in_memory_official_cache']['max_abs_diff_vs_official']}")

    # Verify BOTH Drive cb.evaluate_from_cache (single RNG matrix W_scene across 7 metrics) AND cb.multi_pair_bootstrap API!
    mpb_src = inspect.getsource(cb.multi_pair_bootstrap) if hasattr(cb, "multi_pair_bootstrap") else ""
    efc_src = inspect.getsource(cb.evaluate_from_cache)
    mpb_has_seed = "seed" in str(inspect.signature(cb.multi_pair_bootstrap)) if hasattr(cb, "multi_pair_bootstrap") else False

    import aitodr_data as ad2
    scene_keys = [ad2.scene_key(s) for s in stems]
    unique_scenes = sorted(set(scene_keys))
    sc_to_idx = {s: i for i, s in enumerate(unique_scenes)}
    img_sc_idx = np.array([sc_to_idx[s] for s in scene_keys], dtype=np.int64)
    n_sc = len(unique_scenes)
    n_boot = int(args.bootstrap)
    rng = np.random.default_rng(2026)
    W_scene = rng.multinomial(n_sc, np.full(n_sc, 1.0 / n_sc), size=n_boot).astype(np.float64)
    w_sha256 = hashlib.sha256(W_scene.tobytes()).hexdigest()

    ones = np.ones((len(stems),), dtype=np.float64)
    pt_a0 = cb.evaluate_from_cache(official_caches["C0_Iso"], ones)
    pt_bx = cb.evaluate_from_cache(official_caches["BoxLive_O2O"], ones)

    deltas_by_metric: Dict[str, List[float]] = {mk: [] for mk in METRICS_7}
    for b in range(n_boot):
        mult = W_scene[b, img_sc_idx]
        sa = cb.evaluate_from_cache(official_caches["C0_Iso"], mult)
        sb = cb.evaluate_from_cache(official_caches["BoxLive_O2O"], mult)
        for mk in METRICS_7:
            deltas_by_metric[mk].append(float(sb[mk]) - float(sa[mk]))

    boot_official: Dict[str, Any] = {}
    max_boot_vs_off_diff = 0.0
    for mk in METRICS_7:
        arr = np.asarray(deltas_by_metric[mk], dtype=np.float64)
        fin = arr[np.isfinite(arr)]
        assert len(fin) == n_boot, f"Non-finite bootstrap draws on {mk}: {len(fin)}/{n_boot}"
        pt_val = float(pt_bx[mk]) - float(pt_a0[mk])
        off_diff = float(official_metrics["BoxLive_O2O"][mk]) - float(official_metrics["C0_Iso"][mk])
        max_boot_vs_off_diff = max(max_boot_vs_off_diff, abs(pt_val - off_diff))
        lo, hi = np.percentile(fin, [2.5, 97.5])
        boot_official[mk] = {
            "point": pt_val,
            "official_diff": off_diff,
            "ci_lo": float(lo),
            "ci_hi": float(hi),
            "n_valid_draws": len(fin),
            "n_boot": n_boot,
        }

    # Cross-check cb.multi_pair_bootstrap Drive API across ALL 7 METRICS_7 (point + both CI endpoints)
    cb_mpb_parity_diff = None
    cb_mpb_max_ci_diff = None
    cb_mpb_all7_ok = False
    cb_mpb_summary = {}
    if hasattr(cb, "multi_pair_bootstrap"):
        mpb_res = cb.multi_pair_bootstrap(
            {"C0_Iso": [official_caches["C0_Iso"]], "BoxLive_O2O": [official_caches["BoxLive_O2O"]]},
            [("BoxLive_O2O", "C0_Iso")],
            ad2.scene_key,
            keys=METRICS_7,
            B=n_boot,
            engine="weighted",
        )
        mpb_pair = mpb_res.get("BoxLive_O2O-C0_Iso", {})
        diffs_mpb, ci_diffs = [], []
        ci_finite_ok = True
        for mk in METRICS_7:
            if mk in mpb_pair and "ci_lo" in mpb_pair[mk] and "ci_hi" in mpb_pair[mk]:
                d_val = float(mpb_pair[mk].get("delta", mpb_pair[mk].get("point", math.nan)))
                lo_v, hi_v = float(mpb_pair[mk]["ci_lo"]), float(mpb_pair[mk]["ci_hi"])
                if not (math.isfinite(d_val) and math.isfinite(lo_v) and math.isfinite(hi_v)):
                    ci_finite_ok = False
                cb_mpb_summary[mk] = mpb_pair[mk]
                diffs_mpb.append(abs(d_val - boot_official[mk]["point"]))
                ci_diffs.append(max(abs(lo_v - boot_official[mk]["ci_lo"]), abs(hi_v - boot_official[mk]["ci_hi"])))
        if len(diffs_mpb) == len(METRICS_7) and ci_finite_ok:
            cb_mpb_parity_diff = max(diffs_mpb)
            cb_mpb_max_ci_diff = max(ci_diffs)
            cb_mpb_all7_ok = bool(cb_mpb_parity_diff < 1e-4 and cb_mpb_max_ci_diff <= 0.015)

    report = {
        "code_sha256": STEP6A_CODE_SHA256,
        "val_stems_sha256": val_stems_sha,
        "val_labels_sha256": hash_val_label_contents(val_labels, stems),
        "in_memory_official_parity_lt_1e4": inmem_parity_ok,
        "txt_roundtrip_parity_lt_1e4": txt_parity_ok,
        "seeded_boot_vs_official_max_diff": max_boot_vs_off_diff,
        "seeded_boot_parity_lt_1e4": bool(max_boot_vs_off_diff < 1e-4),
        "cb_multi_pair_max_point_diff": cb_mpb_parity_diff,
        "cb_multi_pair_max_ci_diff": cb_mpb_max_ci_diff,
        "cb_multi_pair_parity_lt_1e4": cb_mpb_all7_ok,
        "weights_matrix_sha256": w_sha256,
        "c11_bootstrap_accepts_seed_arg": mpb_has_seed,
        "c11_bootstrap_uses_rng_in_src": ("default_rng" in mpb_src or "RandomState" in mpb_src or "seed" in mpb_src),
        "evaluate_from_cache_verified": ("weights" in efc_src or "mult" in efc_src or "len(" in efc_src),
        "arms": ablation_res,
        "official_nms12k_seeded_bootstrap": boot_official,
        "cb_multi_pair_bootstrap": cb_mpb_summary,
    }
    write_json_strict(out_dir / "NMS_PARITY_ABLATION.json", report)
    return report


def run_c11x_mech_audit(args) -> Dict[str, Any]:
    """Modules M-6A.2 & M-6A.3 on existing C11x `A0`/`A2` checkpoints (`val woX` ONLY; cohorts kept strictly separate)."""
    repo = Path(args.repo)
    sys.path.insert(0, str(repo / "scripts/c11"))
    sys.path.insert(0, str(repo / "scripts/c11x"))
    sys.path.insert(0, str(repo / "scripts/rq2"))
    import aitodr_data as ad
    import aitodr_evalkit as ek
    import c11_bootstrap as cb
    import c11_pipeline as cp
    import c11x_results as cr
    import geometry as geom
    import rq2_errors as re_

    val_images = Path(args.val_images)
    val_labels = Path(args.val_labels)
    xv = ad.xview_stems()
    exclude = xv["trainval"] | xv["test"]
    man_p = Path(args.manifest) if args.manifest else None

    gt_table, rec_rep = build_canonical_val_gt_and_reconcile(val_images, val_labels, exclude, ek=ek, geom=geom, manifest_path=man_p)
    if rec_rep["unexplained_diff_count"] > 0:
        raise RuntimeError(f"Unreconciled GT count differences before M-6A.2: {rec_rep['unexplained_sample']}")

    stems = sorted(gt_table.keys())
    paths = [str(val_images / f"{s}.png") for s in stems]
    infos = _load_gt_safe(ek, val_labels, val_images, exclude)
    assert [i["stem"] for i in infos] == stems or set(i["stem"] for i in infos) == set(stems)
    stems = [i["stem"] for i in infos]
    paths = [str(val_images / f"{s}.png") for s in stems]
    val_stems_sha = rec_rep["val_stems_sha256"]

    # Build canonical GT metadata DataFrame (`starved_A0`, `vt_subbin`, `density`) directly from `gt_table`
    off_rows = []
    for st in stems:
        g = gt_table[st]
        can = g["can"]
        cls_ids = g["cls"]
        n = len(cls_ids)
        if n == 0:
            continue
        centres = can[:, :2]
        dist = np.linalg.norm(centres[:, None] - centres[None], axis=-1)
        np.fill_diagonal(dist, np.inf)
        nn16 = (dist < 16.0).sum(1)
        bins_d = re_.density_bin(nn16).tolist()
        for gi in range(n):
            a0_cand = len(geom.candidates_one(can[gi], geom.ARMS["A0"]))
            sq_a = math.sqrt(max(float(can[gi, 2] * can[gi, 3]), 0.0))
            off_rows.append(
                {
                    "stem": st,
                    "scene": ad.scene_key(st),
                    "gt": gi,
                    "cls": CLASSES[int(cls_ids[gi])],
                    "cls_id": int(cls_ids[gi]),
                    "w": float(can[gi, 2]),
                    "h": float(can[gi, 3]),
                    "sqrt_area": sq_a,
                    "bin": geom.size_bin(float(can[gi, 2]), float(can[gi, 3])),
                    "starved_A0": bool(a0_cand == 0),
                    "density": bins_d[gi],
                    "cx": float(can[gi, 0]),
                    "cy": float(can[gi, 1]),
                    "theta": float(can[gi, 4]),
                }
            )
    off_df = pd.DataFrame(off_rows)
    off_df["vt_subbin"] = np.where(off_df["bin"] == "vt", vt_size_subbin(off_df["sqrt_area"].to_numpy()), off_df["bin"])
    off_by_stem = {st: grp.sort_values("gt") for st, grp in off_df.groupby("stem")}

    out_dir = Path(args.out)
    cache_dir = out_dir / "c11x_run_caches"
    cache_dir.mkdir(parents=True, exist_ok=True)
    drive_sync_dir = Path(args.drive_sync_dir) / "c11x_run_caches" if getattr(args, "drive_sync_dir", "") else None
    runs_dir = Path(args.runs_dir)
    seeds = sorted({int(s.strip()) for s in args.seeds.split(",") if s.strip()})
    iou_backend = _make_poly_iou_backend()
    val_labels_sha = rec_rep["val_labels_sha256"]
    support_sha = hashlib.sha256(
        "|".join(sha256_file(Path(m.__file__)) for m in (ek, geom, cb) if getattr(m, "__file__", None) and Path(m.__file__).exists()).encode("utf-8")
    ).hexdigest()

    run_metrics: List[Dict[str, Any]] = []
    per_gt_frames: List[pd.DataFrame] = []
    err_records_by_arm_seed: Dict[str, Any] = {}
    oracle_frames: List[pd.DataFrame] = []

    orig_sz = cp.EVAL.get("imgsz", 800) if hasattr(cp, "EVAL") else 800
    orig_md = cp.EVAL.get("max_det", 12000) if hasattr(cp, "EVAL") else 12000
    n_boot_val = int(args.bootstrap)
    max_c11x_sec = float(getattr(args, "max_c11x_seconds", 12000))
    total_target_runs = len(seeds) * 2
    first_uncached_sec: Optional[float] = None
    t_c11x_start = time.monotonic()
    done_runs = 0
    try:
        if hasattr(cp, "EVAL"):
            cp.EVAL["imgsz"] = 800
            cp.EVAL["max_det"] = 12000

        for seed in seeds:
            for arm in ("A0", "A2"):
                done_runs += 1
                tag = f"{arm}_s{seed}"
                ckpt = runs_dir / f"c11_{arm}_s{seed}" / "weights" / "last.pt"
                assert ckpt.exists(), f"Missing C11x checkpoint: {ckpt}"
                ckpt_sha = sha256_file(ckpt)
                expected_meta = {
                    "code_sha256": STEP6A_CODE_SHA256,
                    "ckpt_sha256": ckpt_sha,
                    "val_stems_sha256": val_stems_sha,
                    "val_labels_sha256": val_labels_sha,
                    "support_files_sha256": support_sha,
                    "arm": arm,
                    "seed": seed,
                    "imgsz": 800,
                    "max_det": 12000,
                    "conf_floors": [0.25, 0.05, 0.001],
                    "n_boot": n_boot_val,
                    "boot_seed": 2026,
                    "preprocess": "LetterBox_autoFalse_800",
                    "oracle_mode": "full_image_1to1_180deg",
                    "oracle_bins": ["vt", "t", "s", "m"],
                    "raw_fuse": True,
                }

                pq_path = cache_dir / f"{tag}_pergt.parquet"
                or_path = cache_dir / f"{tag}_oracle.parquet"
                err_path = cache_dir / f"{tag}_errors.json"
                off_path = cache_dir / f"{tag}_official_e2e.json"
                meta_path = cache_dir / f"{tag}_cache_meta.json"

                cache_hit = False
                if all(p.exists() for p in (pq_path, or_path, err_path, off_path, meta_path)):
                    try:
                        old_m = json.loads(meta_path.read_text(encoding="utf-8"))
                        if old_m == expected_meta:
                            cache_hit = True
                    except Exception:
                        cache_hit = False

                if cache_hit:
                    per_gt_frames.append(pd.read_parquet(pq_path))
                    oracle_frames.append(pd.read_parquet(or_path))
                    err_records_by_arm_seed[tag] = json.loads(err_path.read_text(encoding="utf-8"))
                    m_off = json.loads(off_path.read_text(encoding="utf-8"))
                    run_metrics.append({"arm": arm, "seed": seed, "metrics": m_off, "sha256": ckpt_sha})
                    continue

                t_run0 = time.monotonic()

                # 1. Official evaluation + in-memory official e2e predictions (at conf=0.001, max_det=12000)
                st_off = cp.predict_and_eval(
                    ckpt, val_labels, val_images, out_dir / f"official_{tag}_e2e.json",
                    head="e2e", version="oc", exclude_stems=exclude, save_dota_dir=None,
                )
                m_off = {k: float(st_off[k]) for k in METRICS_7}

                preds_mem = _collect_official_predict_memory(ckpt, paths, stems, nms=False, conf=0.001, max_det=12000)
                m_mem, ev_cache = _eval_preds_official(preds_mem, infos, ek, cb)
                off_diff = _max_finite_abs_diff(m_mem, m_off, METRICS_7)
                if off_diff >= 1e-4:
                    raise RuntimeError(f"{tag} in-memory e2e cache diff vs official={off_diff} (>= 1e-4)!")

                # 2. LetterBox raw pool extraction (fused `o2o` matching AutoBackend weights!) & dual-head cross-check
                pools = _extract_letterbox_raw_pools(ckpt, paths, stems, device="cuda:0", batch=8, use_half=False, do_fuse=True, fuse_branch="o2o")
                sample_stems = stems[:50]
                o2o_raw_cmp = {
                    st_s: _o2o_pool_to_topk_preds(pools["o2o_boxes"][st_s], pools["o2o_scores"][st_s], conf_thr=0.05, max_det=12000)
                    for st_s in sample_stems
                }
                e2e_mem_05 = {}
                for st_s in sample_stems:
                    p8_m, c_m, s_m, b_m = preds_mem[st_s]
                    mk = s_m > 0.05
                    e2e_mem_05[st_s] = (p8_m[mk], c_m[mk], s_m[mk], b_m[mk])
                o2o_cross = _compare_preds_per_image(e2e_mem_05, o2o_raw_cmp, sample_stems, iou_backend=iou_backend, score_floor=0.05)

                # Cross-check fused `one2many` flat-dict branch against YOLO.predict(nms=True, conf=0.05) on first 50 stems
                sample_paths = paths[:50]
                preds_nms_50 = _collect_official_predict_memory(ckpt, sample_paths, sample_stems, nms=True, conf=0.05, max_det=12000, chunk=25)
                pools_o2m_50 = _extract_letterbox_raw_pools(ckpt, sample_paths, sample_stems, device="cuda:0", batch=8, use_half=False, do_fuse=True, fuse_branch="o2m")
                o2m_fast_50 = _pool_to_preds_ablation(
                    pools_o2m_50["o2m_boxes"],
                    pools_o2m_50["o2m_scores"],
                    sample_stems, single_label=True, nms_algo="fast", conf_thr=0.05, max_det=12000,
                )
                del pools_o2m_50
                o2m_cross = _compare_preds_per_image(preds_nms_50, o2m_fast_50, sample_stems, iou_backend=iou_backend, score_floor=0.05)
                if not o2o_cross["per_image_parity_ok"] or not o2m_cross["per_image_parity_ok"]:
                    raise RuntimeError(f"{tag} dual-head raw cross-check FAILED: o2o={o2o_cross}, o2m={o2m_cross}")

                # 3. Compute nested stages (`raw_cov` strictly isolated from LetterBox raw pool; `post/cls/matched` from official preds_mem!),
                #    COCO 10-thr `AP50_vt` / `AP75_vt`, continuous errors, and full-image oracle rematching!
                run_rows = []
                oracle_rows = []
                m_pairs = defaultdict(list)

                for stem in stems:
                    gt_st = gt_table[stem]
                    gt_p8, gt_c, gt_can = gt_st["poly8"], gt_st["cls"], gt_st["can"]
                    if len(gt_c) == 0:
                        continue
                    meta_st = off_by_stem[stem]
                    gt_bins = meta_st["bin"].tolist()

                    raw_bx = pools["o2o_boxes"][stem]
                    raw_p8 = xywhr_to_poly8_np(raw_bx)
                    post_p8, post_c, post_sc, post_can_raw = preds_mem[stem]
                    post_can = poly8_to_canonical_xywhr(post_p8) if len(post_p8) else np.zeros((0, 5), dtype=np.float64)

                    stages = evaluate_image_nested_stages(
                        gt_p8, gt_c, raw_p8, post_p8, post_c, post_sc,
                        score_thrs=(0.25, 0.05), iou_thrs=ALL_IOU_THRESHOLDS, iou_backend=iou_backend,
                    )
                    st_025, st_005 = stages[0.25], stages[0.05]

                    # Full-image unique-assignment single-component oracle re-matching at BOTH floors (0.25 & 0.05) across ALL 4 bins (`vt,t,s,m`)
                    for sc_floor, sc_tag in ((0.25, "025"), (0.05, "005")):
                        for tbin in ("vt", "t", "s", "m"):
                            if tbin not in gt_bins:
                                continue
                            or_res = full_image_oracle_rematch(
                                gt_p8, gt_c, gt_can, gt_bins, post_p8, post_can, post_c, post_sc,
                                score_thr=sc_floor, target_bin=tbin, iou_backend=iou_backend,
                            )
                            for gi in np.flatnonzero([b == tbin for b in gt_bins]):
                                mr = meta_st.iloc[gi]
                                oracle_rows.append(
                                    {
                                        "arm": arm,
                                        "seed": seed,
                                        "stem": stem,
                                        "scene": mr["scene"],
                                        "gt": int(mr["gt"]),
                                        "bin": tbin,
                                        "score_floor": sc_tag,
                                        "starved_A0": bool(mr["starved_A0"]),
                                        "base_50": bool(or_res["base"][0][gi]),
                                        "base_75": bool(or_res["base"][1][gi]),
                                        "oc_50": bool(or_res["oracle_center"][0][gi]),
                                        "oc_75": bool(or_res["oracle_center"][1][gi]),
                                        "os_50": bool(or_res["oracle_size"][0][gi]),
                                        "os_75": bool(or_res["oracle_size"][1][gi]),
                                        "oa_50": bool(or_res["oracle_angle"][0][gi]),
                                        "oa_75": bool(or_res["oracle_angle"][1][gi]),
                                    }
                                )

                    for gi in range(len(gt_c)):
                        mr = meta_st.iloc[gi]
                        run_rows.append(
                            {
                                "arm": arm,
                                "seed": seed,
                                "stem": stem,
                                "scene": mr["scene"],
                                "gt": int(mr["gt"]),
                                "cls": mr["cls"],
                                "bin": mr["bin"],
                                "vt_subbin": mr["vt_subbin"],
                                "sqrt_area": float(mr["sqrt_area"]),
                                "starved_A0": bool(mr["starved_A0"]),
                                "density": mr["density"],
                                "raw_max_iou": float(st_025["raw_max_iou"][gi]),
                                "raw_cov_0.5": bool(st_025["raw_cov_050"][gi]),
                                "raw_cov_0.75": bool(st_025["raw_cov_075"][gi]),
                                "post_025_0.5": bool(st_025["post_cov_050"][gi]),
                                "cls_025_0.5": bool(st_025["cls_cov_050"][gi]),
                                "det_025_0.5": bool(st_025["matched_050"][gi]),
                                "post_025_0.75": bool(st_025["post_cov_075"][gi]),
                                "cls_025_0.75": bool(st_025["cls_cov_075"][gi]),
                                "det_025_0.75": bool(st_025["matched_075"][gi]),
                                "post_005_0.5": bool(st_005["post_cov_050"][gi]),
                                "cls_005_0.5": bool(st_005["cls_cov_050"][gi]),
                                "det_005_0.5": bool(st_005["matched_050"][gi]),
                                "post_005_0.75": bool(st_005["post_cov_075"][gi]),
                                "cls_005_0.75": bool(st_005["cls_cov_075"][gi]),
                                "det_005_0.75": bool(st_005["matched_075"][gi]),
                            }
                        )
                        best_pidx = int(st_025["best_same_pred_idx"][gi])
                        best_iou = float(st_025["post_max_same_iou"][gi])
                        if mr["bin"] == "vt" and best_pidx >= 0 and best_iou >= 0.10:
                            m_pairs["gp8"].append(gt_p8[gi])
                            m_pairs["pp8"].append(post_p8[best_pidx])
                            m_pairs["gcan"].append(gt_can[gi])
                            m_pairs["pcan"].append(post_can[best_pidx])
                            m_pairs["iou"].append(best_iou)
                            m_pairs["st"].append(bool(mr["starved_A0"]))

                # Official-style COCO 10-threshold per-class `vt` precision evaluation + fail-closed parity check vs official `AP_vt`
                coco_vt = eval_coco_vt_official_style(gt_table, preds_mem, stems, iou_backend=iou_backend, min_gt_side=2.0, max_det_per_cls=12000)
                ap_vt_diff = abs(float(coco_vt["AP_vt_coco10"]) - float(m_off["AP_vt"]))
                if ap_vt_diff >= 0.003:
                    raise RuntimeError(f"{tag} COCO10 AP_vt ({coco_vt['AP_vt_coco10']}) diverged from official AP_vt ({m_off['AP_vt']}) by {ap_vt_diff:.6f} >= 0.003!")
                m_off["AP50_vt_coco"] = float(coco_vt["AP50_vt_coco"])
                m_off["AP75_vt_coco"] = float(coco_vt["AP75_vt_coco"])
                m_off["AP_vt_coco10"] = float(coco_vt["AP_vt_coco10"])
                m_off["coco_vt_abs_diff_vs_official"] = round(ap_vt_diff, 6)
                m_off["coco_vt_parity_lt_3e3"] = True
                m_off["inmem_official_parity_diff"] = off_diff
                m_off["o2o_raw_crosscheck_50"] = o2o_cross
                m_off["o2m_raw_crosscheck_50"] = o2m_cross
                if isinstance(ev_cache, dict):
                    m_off["eval_cache_keys"] = sorted(str(k) for k in ev_cache.keys())

                df_run = pd.DataFrame(run_rows)
                df_run["gap_025"] = df_run["det_025_0.5"].astype(int) - df_run["det_025_0.75"].astype(int)
                df_run.to_parquet(pq_path, index=False)
                per_gt_frames.append(df_run)

                df_or = pd.DataFrame(oracle_rows)
                df_or.to_parquet(or_path, index=False)
                oracle_frames.append(df_or)

                err_run = {}
                if m_pairs["iou"]:
                    aiou = np.asarray(m_pairs["iou"])
                    ast_v = np.asarray(m_pairs["st"])
                    gpa, ppa = np.asarray(m_pairs["gp8"]), np.asarray(m_pairs["pp8"])
                    gca, pca = np.asarray(m_pairs["gcan"]), np.asarray(m_pairs["pcan"])
                    for sn, msk in (
                        ("all_iou_ge_010", aiou >= 0.10),
                        ("iou_ge_025", aiou >= 0.25),
                        ("iou_ge_050", aiou >= 0.50),
                        ("starved_iou_ge_025", (aiou >= 0.25) & ast_v),
                        ("nonstarved_iou_ge_025", (aiou >= 0.25) & (~ast_v)),
                    ):
                        ix = np.flatnonzero(msk)
                        err_run[sn] = compute_continuous_errors_only(gpa[ix], ppa[ix], gca[ix], pca[ix], iou_backend=iou_backend)

                write_json_strict(err_path, err_run)
                write_json_strict(off_path, m_off)
                write_json_strict(meta_path, expected_meta)
                _sync_files_atomic((pq_path, or_path, err_path, off_path, meta_path), drive_sync_dir)
                err_records_by_arm_seed[tag] = err_run
                run_metrics.append({"arm": arm, "seed": seed, "metrics": m_off, "sha256": ckpt_sha})
                del pools
                gc.collect()

                # Upfront ETA feasibility fence right after the first uncached checkpoint!
                if first_uncached_sec is None:
                    first_uncached_sec = time.monotonic() - t_run0
                    rem_runs = max(total_target_runs - done_runs, 0)
                    proj_total_sec = (time.monotonic() - t_c11x_start) + first_uncached_sec * rem_runs
                    print(f"[C11X_ETA] First uncached run={first_uncached_sec:.1f}s -> proj_total={proj_total_sec:.1f}s (max_budget={max_c11x_sec:.0f}s)", flush=True)
                    if proj_total_sec > max_c11x_sec:
                        raise TimeoutError(f"Projected C11x audit runtime {proj_total_sec:.1f}s exceeds budget {max_c11x_sec:.0f}s!")
    finally:
        if hasattr(cp, "EVAL"):
            cp.EVAL["imgsz"] = orig_sz
            cp.EVAL["max_det"] = orig_md

    full_df = pd.concat(per_gt_frames, ignore_index=True)
    full_oracle_df = pd.concat(oracle_frames, ignore_index=True) if oracle_frames else pd.DataFrame()

    def _summarize_cohort(cohort_name: str, seed_list: List[int]) -> Dict[str, Any]:
        sub_df = full_df[full_df["seed"].isin(seed_list)].copy()
        vt_df = sub_df[sub_df["bin"] == "vt"].copy()
        res_g: Dict[str, Any] = {
            "cohort": cohort_name,
            "role": "exploratory_val_reanalysis" if cohort_name == "seeds_1_to_3" else "cross_seed_replication_same_val",
            "seeds": seed_list,
            "n_vt_per_run": int(len(vt_df) // max(len(seed_list) * 2, 1)),
        }

        nested = {}
        for sthr_tag in ("025", "005"):
            cols = [
                "raw_cov_0.5", f"post_{sthr_tag}_0.5", f"cls_{sthr_tag}_0.5", f"det_{sthr_tag}_0.5",
                "raw_cov_0.75", f"post_{sthr_tag}_0.75", f"cls_{sthr_tag}_0.75", f"det_{sthr_tag}_0.75",
            ]
            tbl = vt_df.groupby("arm")[cols].mean() * 100.0
            a0 = tbl.loc["A0"].to_dict()
            a2 = tbl.loc["A2"].to_dict()
            r50_a0, r50_a2 = a0[f"det_{sthr_tag}_0.5"], a2[f"det_{sthr_tag}_0.5"]
            r75_a0, r75_a2 = a0[f"det_{sthr_tag}_0.75"], a2[f"det_{sthr_tag}_0.75"]
            nested[sthr_tag] = {
                "A0_pct": {k: round(float(v), 4) for k, v in a0.items()},
                "A2_pct": {k: round(float(v), 4) for k, v in a2.items()},
                "dR50_pp": round(r50_a2 - r50_a0, 4),
                "dR75_pp": round(r75_a2 - r75_a0, 4),
                "gap_dR50_minus_dR75_pp": round((r50_a2 - r50_a0) - (r75_a2 - r75_a0), 4),
                "rel_R50_pct": round((r50_a2 / max(r50_a0, 1e-6) - 1.0) * 100.0, 2),
                "rel_R75_pct": round((r75_a2 / max(r75_a0, 1e-6) - 1.0) * 100.0, 2),
            }
        res_g["nested_vt"] = nested

        # Strict fail-closed bootstrap across ALL primary + subgroup comparisons (never unguarded rq2_did!)
        pa0 = vt_df[vt_df["arm"] == "A0"].set_index(["seed", "stem", "gt"]).sort_index()
        pa2 = vt_df[vt_df["arm"] == "A2"].set_index(["seed", "stem", "gt"]).sort_index()
        assert pa0.index.is_unique and pa2.index.is_unique and pa0.index.equals(pa2.index), "Unpaired A0/A2 GT keys!"
        boot_dict = {}
        for ycol in ("det_025_0.5", "det_025_0.75", "gap_025", "det_005_0.5", "det_005_0.75"):
            unit_diff = pd.DataFrame(
                {
                    "seed": pa0.index.get_level_values(0).to_numpy(),
                    "stem": pa0.index.get_level_values(1).to_numpy(),
                    "gt": pa0.index.get_level_values(2).to_numpy(),
                    "scene": pa0["scene"].to_numpy(),
                    "diff": pa2[ycol].to_numpy(dtype=np.float64) - pa0[ycol].to_numpy(dtype=np.float64),
                }
            )
            est_all = strict_paired_unit_diff_bootstrap(unit_diff, "diff", n_boot=n_boot_val, seed=2026, combine_fn=cr.combine_scene_seed)
            est_did_strict = compute_confounder_stratified_did(vt_df, outcome=ycol, n_boot=n_boot_val, seed=2026)
            boot_dict[ycol] = {
                "all_vt": est_all,
                "unadj_starved_did": {
                    "status": est_did_strict["status"],
                    "delta_pp": est_did_strict["unadjusted_did_pp"],
                    "scene_ci95_pp": est_did_strict["unadjusted_ci95_pp"],
                    "n_valid_draws": est_did_strict["n_valid_draws_unadj"],
                    "common_support_starved_frac": est_did_strict["common_support_starved_frac"],
                },
            }
        res_g["paired_bootstrap"] = boot_dict
        res_g["confounder_stratified_did"] = {
            "det_025_0.5": compute_confounder_stratified_did(vt_df, outcome="det_025_0.5", n_boot=n_boot_val, seed=2026),
            "det_025_0.75": compute_confounder_stratified_did(vt_df, outcome="det_025_0.75", n_boot=n_boot_val, seed=2026),
            "det_005_0.5": compute_confounder_stratified_did(vt_df, outcome="det_005_0.5", n_boot=n_boot_val, seed=2026),
        }

        # Summarize full-image oracle counterfactual gains + scene-cluster CI for (center - size) on this cohort
        if len(full_oracle_df) > 0:
            oc_sub = full_oracle_df[full_oracle_df["seed"].isin(seed_list)]
            or_summary = {}
            for fl in ("025", "005"):
                for tb in ("vt", "t", "s", "m"):
                    part = oc_sub[(oc_sub["score_floor"] == fl) & (oc_sub["bin"] == tb)]
                    if len(part) == 0:
                        continue
                    grp_or = part.groupby("arm")[["base_50", "oc_50", "os_50", "oa_50", "base_75", "oc_75", "os_75", "oa_75"]].mean() * 100.0
                    d_arm = {}
                    for arm_n in grp_or.index:
                        r = grp_or.loc[arm_n]
                        sub_arm = part[part["arm"] == arm_n].copy()
                        sub_arm["c_minus_s_75"] = sub_arm["oc_75"].astype(np.float64) - sub_arm["os_75"].astype(np.float64)
                        c_vs_s_boot = strict_paired_unit_diff_bootstrap(sub_arm, "c_minus_s_75", n_boot=n_boot_val, seed=2026)
                        d_arm[arm_n] = {
                            "base_R50_pct": round(float(r["base_50"]), 4),
                            "base_R75_pct": round(float(r["base_75"]), 4),
                            "dR75_oracle_center_pp": round(float(r["oc_75"] - r["base_75"]), 4),
                            "dR75_oracle_size_pp": round(float(r["os_75"] - r["base_75"]), 4),
                            "dR75_oracle_angle_pp": round(float(r["oa_75"] - r["base_75"]), 4),
                            "dR50_oracle_center_pp": round(float(r["oc_50"] - r["base_50"]), 4),
                            "dR50_oracle_size_pp": round(float(r["os_50"] - r["base_50"]), 4),
                            "dR50_oracle_angle_pp": round(float(r["oa_50"] - r["base_50"]), 4),
                            "oracle_center_minus_size_r75_boot": c_vs_s_boot,
                        }
                    or_summary[f"{tb}_{fl}"] = d_arm
            res_g["full_image_oracle_rematch"] = or_summary
        return res_g

    # Strictly NEVER create cross-cohort pools (`custom_seeds` eliminated per #10)
    groups_out = {}
    for cname, req_seeds in COHORT_SPECS.items():
        if all(s in seeds for s in req_seeds):
            groups_out[cname] = _summarize_cohort(cname, req_seeds)

    report = {
        "protocol": "Step-6A M-6A.2/M-6A.3 Zero-Train Audit on AI-TOD-R woX val ONLY",
        "pooled_allowed": False,
        "val_stems_sha256": val_stems_sha,
        "gt_reconcile": rec_rep,
        "run_official_metrics": run_metrics,
        "seed_groups": groups_out,
        "continuous_errors": err_records_by_arm_seed,
    }
    write_json_strict(out_dir / "STEP6A_C11X_MECH_AUDIT.json", report)
    return report


def shift_bgr_img_integer(img_bgr: np.ndarray, dx: int, dy: int, pad_val: int = 114) -> np.ndarray:
    """Zero-interpolation integer translation `(dx, dy)` >= 0 with constant letterbox padding."""
    h, w, c = img_bgr.shape
    out = np.full((h, w, c), int(pad_val), dtype=img_bgr.dtype)
    if dx >= w or dy >= h or dx < 0 or dy < 0:
        raise ValueError(f"Unsupported integer shift ({dx}, {dy}) for shape {img_bgr.shape}")
    out[dy:h, dx:w] = img_bgr[0 : h - dy, 0 : w - dx]
    return out


def compute_two_cycle_period8_stats(vals_by_shift: Dict[int, float]) -> Dict[str, Any]:
    """Compute Cycle 1 (`0..7`), Cycle 2 (`8..15`) modulation, cross-cycle corr, and same-phase drift (`0,8,16,32`)."""
    c1 = np.array([float(vals_by_shift[k]) for k in CYCLE1_SHIFTS], dtype=np.float64)
    c2 = np.array([float(vals_by_shift[k]) for k in CYCLE2_SHIFTS], dtype=np.float64)
    dr = np.array([float(vals_by_shift[k]) for k in DRIFT_SHIFTS], dtype=np.float64)

    r_c1 = float(c1.max() - c1.min())
    r_c2 = float(c2.max() - c2.min())
    min_cycle_range = min(r_c1, r_c2)
    drift_range = float(dr.max() - dr.min())
    mean_base = float(np.mean(np.concatenate([c1, c2])))

    k_arr = np.arange(8, dtype=np.float64)
    amp_c1 = float(np.abs(np.sum(c1 * np.exp(-2j * np.pi * k_arr / 8.0))) * 2.0 / 8.0)
    amp_c2 = float(np.abs(np.sum(c2 * np.exp(-2j * np.pi * k_arr / 8.0))) * 2.0 / 8.0)

    if np.std(c1) > 1e-12 and np.std(c2) > 1e-12:
        cross_corr = float(np.corrcoef(c1, c2)[0, 1])
    else:
        cross_corr = 0.0

    norm_min_cycle = min_cycle_range / mean_base if mean_base > 1e-9 else 0.0
    ratio = min_cycle_range / max(drift_range, 1e-12)
    return {
        "cycle1_range": round(r_c1, 6),
        "cycle2_range": round(r_c2, 6),
        "min_cycle_range": round(min_cycle_range, 6),
        "norm_min_cycle_range": round(norm_min_cycle, 6),
        "cycle1_amp_h1": round(amp_c1, 6),
        "cycle2_amp_h1": round(amp_c2, 6),
        "cross_cycle_corr": round(cross_corr, 4),
        "drift_0_8_16_32_range": round(drift_range, 6),
        "min_cycle_minus_drift": round(min_cycle_range - drift_range, 6),
        "min_cycle_over_drift_ratio": round(ratio, 4),
    }


def _bootstrap_two_cycle_period8(
    scene_keys: Sequence[str],
    num_by_shift: Dict[int, np.ndarray],
    den_arr: np.ndarray,
    n_boot: int = 2000,
    seed: int = 2026,
) -> Dict[str, Any]:
    """Scene bootstrap testing `min(cycle1_range, cycle2_range) - same_phase_drift_range`."""
    tot_den_raw = float(np.sum(den_arr))
    if tot_den_raw <= 0.0:
        return {"status": "NOT_EVALUABLE", "total_den": 0.0, "ci_excludes_zero_pos": False}

    sc_codes, _ = pd.factorize(pd.Series(scene_keys))
    n_u = int(sc_codes.max()) + 1
    den_sc = np.zeros((n_u,), dtype=np.float64)
    np.add.at(den_sc, sc_codes, den_arr)
    num_sc = {}
    for sh, arr in num_by_shift.items():
        tmp = np.zeros((n_u,), dtype=np.float64)
        np.add.at(tmp, sc_codes, arr)
        num_sc[sh] = tmp

    pt_vals = {sh: float(num_sc[sh].sum() / tot_den_raw) for sh in SHIFT_VALS}
    pt_st = compute_two_cycle_period8_stats(pt_vals)

    rng = np.random.default_rng(seed)
    ex_draws = np.full((int(n_boot),), np.nan, dtype=np.float64)
    for b in range(int(n_boot)):
        w = rng.multinomial(n_u, np.full(n_u, 1.0 / n_u)).astype(np.float64)
        d_b = float(np.dot(w, den_sc))
        if d_b <= 0.0:
            continue
        c1 = np.array([float(np.dot(w, num_sc[k]) / d_b) for k in CYCLE1_SHIFTS])
        c2 = np.array([float(np.dot(w, num_sc[k]) / d_b) for k in CYCLE2_SHIFTS])
        dr = np.array([float(np.dot(w, num_sc[k]) / d_b) for k in DRIFT_SHIFTS])
        ex_draws[b] = min(float(c1.max() - c1.min()), float(c2.max() - c2.min())) - float(dr.max() - dr.min())

    fin = ex_draws[np.isfinite(ex_draws)]
    if len(fin) < int(math.ceil(0.95 * int(n_boot))):
        return {"status": "NOT_EVALUABLE", "total_den": tot_den_raw, **pt_st, "ci_excludes_zero_pos": False}

    lo, hi = np.percentile(fin, [2.5, 97.5])
    return {
        "status": "EVALUABLE",
        "total_den": tot_den_raw,
        "values_by_shift": {str(k): round(v, 6) for k, v in pt_vals.items()},
        **pt_st,
        "excess_ci95": [round(float(lo), 6), round(float(hi), 6)],
        "ci_excludes_zero_pos": bool(lo > 0.0),
    }


def run_shift_phase_audit(args) -> Dict[str, Any]:
    """Module M-6A.4: Upfront ETA guard + two-cycle integer shifts (`0..15, 16, 32 px`) on `[48,752]` interior ROI."""
    repo = Path(args.repo)
    sys.path.insert(0, str(repo / "scripts/c11"))
    sys.path.insert(0, str(repo / "scripts/c11x"))
    sys.path.insert(0, str(repo / "scripts/rq2"))
    import aitodr_data as ad
    import aitodr_evalkit as ek
    import geometry as geom
    from ultralytics import YOLO

    val_images = Path(args.val_images)
    val_labels = Path(args.val_labels)
    xv = ad.xview_stems()
    exclude = xv["trainval"] | xv["test"]
    man_p = Path(args.manifest) if args.manifest else None

    gt_table, rec_rep = build_canonical_val_gt_and_reconcile(val_images, val_labels, exclude, ek=ek, geom=geom, manifest_path=man_p)
    if rec_rep["unexplained_diff_count"] > 0:
        raise RuntimeError(f"Unreconciled GT count differences before M-6A.4: {rec_rep['unexplained_sample']}")
    val_stems_sha = rec_rep["val_stems_sha256"]

    margin = int(args.roi_margin)
    interior_by_stem: Dict[str, Dict[str, Any]] = {}
    active_stems = []
    n_vt_tot, n_m_tot = 0, 0
    for st in sorted(gt_table.keys()):
        g = gt_table[st]
        gp8, gc, can = g["poly8"], g["cls"], g["can"]
        if len(gc) == 0:
            continue
        xs, ys = gp8[:, 0::2], gp8[:, 1::2]
        in_roi = (xs.min(axis=1) >= margin) & (xs.max(axis=1) <= 800 - margin) & (ys.min(axis=1) >= margin) & (ys.max(axis=1) <= 800 - margin)
        if not in_roi.any():
            continue
        gp_sub, gc_sub, can_sub = gp8[in_roi], gc[in_roi], can[in_roi]
        # Exact strict size bins from geometry.size_bin (`m` is strictly 32 <= sqrt(area) < 64!)
        bins_sub = np.array([geom.size_bin(float(w), float(h)) for w, h in can_sub[:, 2:4]])
        n_vt = int((bins_sub == "vt").sum())
        n_m = int((bins_sub == "m").sum())
        if n_vt == 0 and n_m == 0:
            continue
        n_vt_tot += n_vt
        n_m_tot += n_m
        interior_by_stem[st] = {"poly8": gp_sub, "cls": gc_sub, "can": can_sub, "bins": bins_sub}
        active_stems.append(st)

    scene_keys = [ad.scene_key(s) for s in active_stems]
    imgs_bgr = [cv2.imread(str(val_images / f"{s}.png")) for s in active_stems]
    iou_backend = _make_poly_iou_backend()

    out_dir = Path(args.out)
    sh_cache = out_dir / "shift_caches"
    sh_cache.mkdir(parents=True, exist_ok=True)
    drive_sh_sync = Path(args.drive_sync_dir) / "shift_caches" if getattr(args, "drive_sync_dir", "") else None
    runs_dir = Path(args.runs_dir)
    seeds = sorted({int(s.strip()) for s in args.seeds.split(",") if s.strip()})
    val_labels_sha = rec_rep["val_labels_sha256"]

    vt_counts = np.array([int((interior_by_stem[s]["bins"] == "vt").sum()) for s in active_stems], dtype=np.float64)
    m_counts = np.array([int((interior_by_stem[s]["bins"] == "m").sum()) for s in active_stems], dtype=np.float64)
    assert vt_counts.sum() > 0 and m_counts.sum() > 0, f"Empty interior bin: vt={vt_counts.sum()}, m={m_counts.sum()}"

    summary_runs: Dict[str, Any] = {}
    t_start_shift = time.monotonic()
    pass_elapsed_sample: Optional[float] = None

    for seed in seeds:
        for arm in ("A0", "A2"):
            tag = f"{arm}_s{seed}"
            ckpt = runs_dir / f"c11_{arm}_s{seed}" / "weights" / "last.pt"
            assert ckpt.exists(), f"Missing C11x checkpoint for shift test: {ckpt}"
            ckpt_sha = sha256_file(ckpt)
            expected_meta = {
                "code_sha256": STEP6A_CODE_SHA256,
                "ckpt_sha256": ckpt_sha,
                "val_stems_sha256": val_stems_sha,
                "val_labels_sha256": val_labels_sha,
                "roi_margin": margin,
                "shifts": list(SHIFT_VALS),
                "n_boot": int(args.bootstrap),
                "boot_seed": 2026,
                "conf_thr": 0.25,
                "pad_val": 114,
            }

            out_json = sh_cache / f"{tag}_shift_res.json"
            if out_json.exists():
                try:
                    cached = json.loads(out_json.read_text(encoding="utf-8"))
                    if cached.get("cache_meta") == expected_meta:
                        summary_runs[tag] = cached
                        continue
                except Exception:
                    pass

            yolo = YOLO(str(ckpt))
            axis_res: Dict[str, Any] = {}
            for axis in ("x", "y"):
                r50_vt, r75_vt, r75_m = {}, {}, {}
                # Group GT-level anchor offsets by GT phase bin (0..7 px) on shift=0 & across shifted passes
                pull_by_phase: Dict[int, Tuple[List[float], List[float]]] = {ph: ([], []) for ph in range(8)}
                all_gt_offsets, all_pred_errs = [], []

                for sh in SHIFT_VALS:
                    per_shift_cache = sh_cache / f"{tag}_{axis}_sh{sh}.npz"
                    if per_shift_cache.exists():
                        try:
                            with np.load(per_shift_cache, allow_pickle=False) as z:
                                if (
                                    str(z["meta_sha"]) == hashlib.sha256(json.dumps(expected_meta, sort_keys=True).encode()).hexdigest()
                                    and "ph_bins" in z.files
                                    and "ph_offs" in z.files
                                    and "ph_errs" in z.files
                                ):
                                    r50_vt[sh] = z["v50"]
                                    r75_vt[sh] = z["v75"]
                                    r75_m[sh] = z["m75"]
                                    for pb, po, pe in zip(z["ph_bins"].tolist(), z["ph_offs"].tolist(), z["ph_errs"].tolist()):
                                        pull_by_phase[int(pb)][0].append(float(po))
                                        pull_by_phase[int(pb)][1].append(float(pe))
                                        all_gt_offsets.append(float(po))
                                        all_pred_errs.append(float(pe))
                                    continue
                        except Exception:
                            pass

                    t_pass0 = time.monotonic()
                    dx, dy = (sh, 0) if axis == "x" else (0, sh)
                    v50 = np.zeros((len(active_stems),), dtype=np.float64)
                    v75 = np.zeros((len(active_stems),), dtype=np.float64)
                    m75 = np.zeros((len(active_stems),), dtype=np.float64)
                    sh_ph_bins, sh_ph_offs, sh_ph_errs = [], [], []

                    for i0 in range(0, len(imgs_bgr), 16):
                        batch_bgr = [shift_bgr_img_integer(imgs_bgr[j], dx, dy, pad_val=114) for j in range(i0, min(i0 + 16, len(imgs_bgr)))]
                        preds = yolo.predict(batch_bgr, imgsz=800, conf=0.25, max_det=12000, nms=False, device=0, verbose=False)
                        for bj, res in enumerate(preds):
                            im_idx = i0 + bj
                            st = active_stems[im_idx]
                            meta = interior_by_stem[st]
                            if res.obb is None or len(res.obb) == 0:
                                continue
                            ob = res.obb
                            p8 = ob.xyxyxyxy.detach().cpu().numpy().reshape(-1, 8).astype(np.float32)
                            p8[:, 0::2] -= float(dx)
                            p8[:, 1::2] -= float(dy)
                            pc = ob.cls.detach().cpu().numpy().astype(np.int64)
                            ps = ob.conf.detach().cpu().numpy().astype(np.float32)

                            gp_sub, gc_sub = meta["poly8"], meta["cls"]
                            iou_m = rotated_iou_matrix(p8, gp_sub, iou_backend=iou_backend)
                            d50, _ = match_coco_1to1_by_class(gc_sub, pc, ps, iou_m, iou_thr=0.50)
                            d75, _ = match_coco_1to1_by_class(gc_sub, pc, ps, iou_m, iou_thr=0.75)

                            is_vt = meta["bins"] == "vt"
                            is_m = meta["bins"] == "m"
                            v50[im_idx] = float(d50[is_vt].sum())
                            v75[im_idx] = float(d75[is_vt].sum())
                            m75[im_idx] = float(d75[is_m].sum())

                            d25, m25_idx = match_coco_1to1_by_class(gc_sub, pc, ps, iou_m, iou_thr=0.25)
                            for gi in np.flatnonzero(d25 & is_vt):
                                pidx = int(m25_idx[gi])
                                pred_c = poly8_to_canonical_xywhr(p8[pidx : pidx + 1])[0]
                                coord_gt = float(meta["can"][gi, 0] if axis == "x" else meta["can"][gi, 1])
                                coord_pr = float(pred_c[0] if axis == "x" else pred_c[1])
                                shifted_coord = coord_gt + float(sh)
                                anc_shifted = (math.floor(shifted_coord / 8.0) + 0.5) * 8.0
                                off_val = anc_shifted - shifted_coord
                                err_val = coord_pr - coord_gt
                                ph_bin = int(math.floor(shifted_coord) % 8)
                                pull_by_phase[ph_bin][0].append(off_val)
                                pull_by_phase[ph_bin][1].append(err_val)
                                all_gt_offsets.append(off_val)
                                all_pred_errs.append(err_val)
                                sh_ph_bins.append(ph_bin)
                                sh_ph_offs.append(off_val)
                                sh_ph_errs.append(err_val)

                    r50_vt[sh] = v50
                    r75_vt[sh] = v75
                    r75_m[sh] = m75
                    np.savez(
                        per_shift_cache,
                        v50=v50,
                        v75=v75,
                        m75=m75,
                        ph_bins=np.asarray(sh_ph_bins, dtype=np.int64),
                        ph_offs=np.asarray(sh_ph_offs, dtype=np.float64),
                        ph_errs=np.asarray(sh_ph_errs, dtype=np.float64),
                        meta_sha=np.array(hashlib.sha256(json.dumps(expected_meta, sort_keys=True).encode()).hexdigest()),
                    )
                    _sync_files_atomic((per_shift_cache,), drive_sh_sync)
                    if pass_elapsed_sample is None:
                        pass_elapsed_sample = time.monotonic() - t_pass0
                        est_total = pass_elapsed_sample * len(SHIFT_VALS) * 2 * len(seeds) * 2
                        print(f"[SHIFT_ETA] First pass={pass_elapsed_sample:.2f}s -> est_total={est_total:.1f}s (max_budget={args.max_shift_seconds}s)", flush=True)
                        if est_total > float(args.max_shift_seconds):
                            raise TimeoutError(f"Projected shift audit runtime {est_total:.1f}s exceeds budget {args.max_shift_seconds}s!")

                # GT-phase-binned mean signed error & anchor-pull correlation
                phase_err_table = {}
                for ph in range(8):
                    offs, errs = pull_by_phase[ph]
                    phase_err_table[str(ph)] = {
                        "n": len(errs),
                        "mean_anchor_offset_px": round(float(np.mean(offs)), 4) if offs else None,
                        "mean_signed_center_err_px": round(float(np.mean(errs)), 4) if errs else None,
                        "mean_abs_center_err_px": round(float(np.mean(np.abs(errs))), 4) if errs else None,
                    }
                anchor_pull_corr_overall = (
                    round(float(np.corrcoef(np.asarray(all_gt_offsets), np.asarray(all_pred_errs))[0, 1]), 4)
                    if len(all_gt_offsets) >= 10
                    else None
                )

                axis_res[axis] = {
                    "vt_R50": _bootstrap_two_cycle_period8(scene_keys, r50_vt, vt_counts, n_boot=int(args.bootstrap), seed=2026),
                    "vt_R75": _bootstrap_two_cycle_period8(scene_keys, r75_vt, vt_counts, n_boot=int(args.bootstrap), seed=2026),
                    "m_R75_control": _bootstrap_two_cycle_period8(scene_keys, r75_m, m_counts, n_boot=int(args.bootstrap), seed=2026),
                    "gt_phase_binned_errors": phase_err_table,
                    "anchor_pull_corr_overall": anchor_pull_corr_overall,
                }

            res_arm = {"arm": arm, "seed": seed, "cache_meta": expected_meta, "axes": axis_res}
            write_json_strict(out_json, res_arm)
            _sync_files_atomic((out_json,), drive_sh_sync)
            summary_runs[tag] = res_arm
            del yolo
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    report = {
        "protocol": "Step-6A M-6A.4 Two-Cycle Integer Translation Phase Audit (val woX ONLY)",
        "val_stems_sha256": val_stems_sha,
        "roi_margin_px": margin,
        "n_active_imgs": len(active_stems),
        "n_vt_interior": n_vt_tot,
        "n_m_interior": n_m_tot,
        "elapsed_sec": round(time.monotonic() - t_start_shift, 1),
        "runs": summary_runs,
    }
    write_json_strict(out_dir / "STEP6A_SHIFT_AUDIT.json", report)
    return report


def evaluate_step6a_gates(out_dir: Path) -> Dict[str, Any]:
    """Evaluate locked `F1`, `F2`, `F3` gates strictly; separate scientific verdict from compute feasibility and 3-state `F2`."""
    req_files = {
        "step6_smoke": out_dir / "STEP6_SMOKE_CACHE.json",
        "soda_manifest": out_dir / "SODA_A_CONVERSION_MANIFEST_AUDIT.json",
        "gt_reconcile": out_dir / "GT_RECONCILE.json",
        "nms_parity": out_dir / "NMS_PARITY_ABLATION.json",
        "c11x_audit": out_dir / "STEP6A_C11X_MECH_AUDIT.json",
        "shift_audit": out_dir / "STEP6A_SHIFT_AUDIT.json",
    }
    loaded = {}
    missing = []
    for k, fp in req_files.items():
        if not fp.exists():
            missing.append(k)
        else:
            loaded[k] = json.loads(fp.read_text(encoding="utf-8"))

    if missing:
        res = {
            "scientific_verdict": "INCOMPLETE_OR_INTEGRITY_HOLD",
            "compute_feasibility": {"status": "NOT_EVALUABLE"},
            "operational_verdict": "HOLD_DIAGNOSTIC",
            "verdict": "HOLD_DIAGNOSTIC",
            "reason": "missing_required_reports",
            "missing": missing,
        }
        write_json_strict(out_dir / "STEP6A_SUMMARY.json", res)
        return res

    # 1. M-6A.1 Prerequisites: separate scientific/data integrity from SODA T4 5.5h compute feasibility
    nms_p = loaded["nms_parity"]
    nms_ok = bool(
        nms_p.get("in_memory_official_parity_lt_1e4") is True
        and nms_p.get("txt_roundtrip_parity_lt_1e4") is True
        and nms_p.get("seeded_boot_parity_lt_1e4") is True
        and nms_p.get("cb_multi_pair_parity_lt_1e4") is True
    )
    gt_r = loaded["gt_reconcile"]
    gt_ok = bool(int(gt_r.get("geometry_kept_min_side_2px", 0)) > 0 and gt_r.get("unexplained_diff_count", 1) == 0)
    soda_proj = loaded["soda_manifest"].get("t4_projection") or {}
    soda_integrity_ok = bool(
        int(soda_proj.get("train_tiles", 0)) > 0
        and loaded["soda_manifest"].get("test_members_in_zip", 1) == 0
    )
    soda_fits_5_5h = bool(soda_proj.get("fits_single_5_5h_session_single_arm") is True)
    soda_ok = bool(soda_integrity_ok and soda_fits_5_5h)

    sm = loaded["step6_smoke"]
    pv = sm.get("paired_val")
    smoke_cache_ok = isinstance(pv, dict) and ("0.25" in pv)
    smoke_man = (pv.get("manifest") or {}) if isinstance(pv, dict) else {}
    smoke_manifest_ok = bool(
        smoke_man.get("verified") is True
        and smoke_man.get("val_stems_sha256")
        and smoke_man.get("val_stems_sha256") == gt_r.get("val_stems_sha256")
    )

    sg = loaded["c11x_audit"].get("seed_groups") or {}
    both_cohorts = all(
        (g in sg) and (sg[g].get("seeds") == COHORT_SPECS[g])
        for g in ("seeds_1_to_3", "seeds_4_to_5")
    )

    smoke_match_13 = False
    if smoke_cache_ok and "seeds_1_to_3" in sg:
        sm_r50 = (pv["0.25"].get("det_0.5_all") or {}).get("delta_pp")
        sm_r75 = (pv["0.25"].get("det_0.75_all") or {}).get("delta_pp")
        pb13 = sg["seeds_1_to_3"].get("paired_bootstrap") or {}
        au_r50 = (pb13.get("det_025_0.5") or {}).get("all_vt", {}).get("delta_pp")
        au_r75 = (pb13.get("det_025_0.75") or {}).get("all_vt", {}).get("delta_pp")
        arch_vt = (sm.get("archived_val") or {}).get("vt") or {}
        nest_025 = (sg["seeds_1_to_3"].get("nested_vt") or {}).get("025") or {}
        means_ok = False
        if isinstance(arch_vt, dict) and isinstance(nest_025, dict):
            a0_m, a2_m = arch_vt.get("A0_pct"), arch_vt.get("A2_pct")
            n0_m, n2_m = nest_025.get("A0_pct"), nest_025.get("A2_pct")
            if (
                isinstance(a0_m, list) and len(a0_m) == 2
                and isinstance(a2_m, list) and len(a2_m) == 2
                and isinstance(n0_m, dict) and isinstance(n2_m, dict)
            ):
                vals_ok = []
                for am_v, nm_v in ((a0_m, n0_m), (a2_m, n2_m)):
                    v50, v75 = nm_v.get("det_025_0.5"), nm_v.get("det_025_0.75")
                    if v50 is not None and v75 is not None:
                        vals_ok.append(
                            abs(float(am_v[0]) - float(v50)) <= 0.25
                            and abs(float(am_v[1]) - float(v75)) <= 0.25
                        )
                means_ok = len(vals_ok) == 2 and all(vals_ok)
        if None not in (sm_r50, sm_r75, au_r50, au_r75):
            smoke_match_13 = bool(
                means_ok
                and abs(float(sm_r50) - float(au_r50)) <= 0.25
                and abs(float(sm_r75) - float(au_r75)) <= 0.25
            )

    m6a1_scientific_ok = bool(nms_ok and gt_ok and soda_integrity_ok and smoke_cache_ok and smoke_manifest_ok and smoke_match_13)
    m6a1_ok = bool(m6a1_scientific_ok and soda_fits_5_5h)

    # 2. F1: Confounder-stratified DiD evaluation (strictly NOT_EVALUABLE unless >= 50% common support & >=95% finite draws)
    f1_by_group = {}
    for gname in ("seeds_1_to_3", "seeds_4_to_5"):
        if gname not in sg:
            f1_by_group[gname] = {"status": "NOT_EVALUABLE", "falsified": None}
            continue
        cd = (sg[gname].get("confounder_stratified_did") or {}).get("det_025_0.5") or {}
        if cd.get("status") != "EVALUABLE":
            f1_by_group[gname] = {"status": "NOT_EVALUABLE", "falsified": None, "common_support_starved_frac": cd.get("common_support_starved_frac")}
            continue
        mh_pt = cd.get("stratified_mh_did_pp")
        mh_ci = cd.get("stratified_mh_ci95_pp") or [None, None]
        ratio = cd.get("mh_over_unadj_ratio")
        if mh_pt is None or mh_ci[0] is None or mh_ci[1] is None:
            f1_by_group[gname] = {"status": "NOT_EVALUABLE", "falsified": None}
            continue
        ci_cov_0 = mh_ci[0] <= 0.0 <= mh_ci[1]
        fals = bool((mh_pt <= 0.0) or ((ratio is not None and ratio < 0.25) and ci_cov_0))
        f1_by_group[gname] = {
            "status": "EVALUABLE",
            "mh_did_pp": mh_pt,
            "mh_ci95_pp": mh_ci,
            "mh_over_unadj_ratio": ratio,
            "falsified": fals,
        }
    f1_all_eval = all(f1_by_group[g].get("status") == "EVALUABLE" for g in ("seeds_1_to_3", "seeds_4_to_5"))
    f1_falsified = bool(f1_all_eval and all(f1_by_group[g].get("falsified") is True for g in ("seeds_1_to_3", "seeds_4_to_5")))

    # 3. F2: Two-cycle stride-8 grid phase (3-state: NON_FALSIFIED vs FALSIFIED vs NOT_EVALUABLE when shift runs/axes missing!)
    req_shift_seeds = (1, 4, 5)
    req_shift_arms = ("A0", "A2")
    sh_runs = loaded["shift_audit"].get("runs") or {}
    f2_hits = []
    f2_pass_by_arm_axis: Dict[Tuple[str, str], Dict[int, Optional[bool]]] = defaultdict(dict)
    missing_shift_runs: List[str] = []
    not_evaluable_axes: List[str] = []

    for arm_r in req_shift_arms:
        for seed_r in req_shift_seeds:
            rname = f"{arm_r}_s{seed_r}"
            rdata = sh_runs.get(rname)
            if not isinstance(rdata, dict):
                missing_shift_runs.append(rname)
                for ax in ("x", "y"):
                    f2_hits.append({"run": rname, "arm": arm_r, "seed": seed_r, "axis": ax, "status": "MISSING", "passed": None})
                    f2_pass_by_arm_axis[(arm_r, ax)][seed_r] = None
                continue
            for ax in ("x", "y"):
                axd = (rdata.get("axes") or {}).get(ax) or {}
                v75 = axd.get("vt_R75") or {}
                m75 = axd.get("m_R75_control") or {}
                if v75.get("status") != "EVALUABLE" or m75.get("status") != "EVALUABLE":
                    not_evaluable_axes.append(f"{rname}_{ax}")
                    f2_hits.append({"run": rname, "arm": arm_r, "seed": seed_r, "axis": ax, "status": "NOT_EVALUABLE", "passed": None})
                    f2_pass_by_arm_axis[(arm_r, ax)][seed_r] = None
                    continue
                r_ratio = float(v75.get("min_cycle_over_drift_ratio", 0.0))
                ci_pos = bool(v75.get("ci_excludes_zero_pos", False))
                cc = float(v75.get("cross_cycle_corr", 0.0))
                vt_norm = float(v75.get("norm_min_cycle_range", 0.0))
                m_norm = float(m75.get("norm_min_cycle_range", 0.0))
                passed = bool(r_ratio >= 1.5 and ci_pos and cc >= 0.50 and vt_norm > m_norm)
                f2_hits.append({"run": rname, "arm": arm_r, "seed": seed_r, "axis": ax, "status": "EVALUABLE", "ratio": r_ratio, "cross_corr": cc, "ci_pos": ci_pos, "vt_norm": vt_norm, "m_norm": m_norm, "passed": passed})
                f2_pass_by_arm_axis[(arm_r, ax)][seed_r] = passed

    f2_replicated_pairs: List[str] = []
    f2_pair_statuses: Dict[str, str] = {}
    for arm_r in req_shift_arms:
        for ax in ("x", "y"):
            pkey = f"{arm_r}_{ax}"
            smap = f2_pass_by_arm_axis[(arm_r, ax)]
            vals = [smap.get(sd) for sd in req_shift_seeds]
            if all(v is True for v in vals):
                f2_replicated_pairs.append(pkey)
                f2_pair_statuses[pkey] = "NON_FALSIFIED"
            elif any(v is False for v in vals):
                f2_pair_statuses[pkey] = "FALSIFIED"
            else:
                f2_pair_statuses[pkey] = "NOT_EVALUABLE"

    if len(f2_replicated_pairs) > 0:
        f2_status = "NON_FALSIFIED"
        f2_falsified: Optional[bool] = False
    elif len(missing_shift_runs) == 0 and len(not_evaluable_axes) == 0:
        f2_status = "FALSIFIED"
        f2_falsified = True
    else:
        f2_status = "NOT_EVALUABLE"
        f2_falsified = None

    # 4. F3: SAME pre-registered mechanistic contrast replicates independently with CI exclusion across BOTH cohorts!
    gap_rep = False
    oracle_center_dom = False
    if both_cohorts:
        g13_ci = (sg["seeds_1_to_3"].get("paired_bootstrap") or {}).get("gap_025", {}).get("all_vt", {}).get("scene_ci95_pp") or [None, None]
        g45_ci = (sg["seeds_4_to_5"].get("paired_bootstrap") or {}).get("gap_025", {}).get("all_vt", {}).get("scene_ci95_pp") or [None, None]
        gap_rep = bool(g13_ci[0] is not None and g45_ci[0] is not None and g13_ci[0] > 0.0 and g45_ci[0] > 0.0)

        or13 = ((sg["seeds_1_to_3"].get("full_image_oracle_rematch") or {}).get("vt_025") or {}).get("A2") or {}
        or45 = ((sg["seeds_4_to_5"].get("full_image_oracle_rematch") or {}).get("vt_025") or {}).get("A2") or {}
        if or13 and or45:
            b13 = or13.get("oracle_center_minus_size_r75_boot") or {}
            b45 = or45.get("oracle_center_minus_size_r75_boot") or {}
            ci13 = b13.get("scene_ci95_pp") or [None, None]
            ci45 = b45.get("scene_ci95_pp") or [None, None]
            d13 = b13.get("delta_pp")
            d45 = b45.get("delta_pp")
            if None not in (d13, d45, ci13[0], ci45[0]):
                oracle_center_dom = bool(d13 > 10.0 and d45 > 10.0 and ci13[0] > 0.0 and ci45[0] > 0.0)

    sci_mech_rep = bool(both_cohorts and (gap_rep or oracle_center_dom or (f2_status == "NON_FALSIFIED")))
    if not (m6a1_scientific_ok and both_cohorts):
        scientific_verdict = "INCOMPLETE_OR_INTEGRITY_HOLD"
    elif sci_mech_rep:
        scientific_verdict = "SCIENTIFIC_GO_STEP6B"
    else:
        scientific_verdict = "SCIENTIFIC_HOLD_DIAGNOSTIC"

    if scientific_verdict == "SCIENTIFIC_GO_STEP6B" and soda_fits_5_5h:
        operational_verdict = "GO_STEP6B_SODA_SINGLE_SESSION_T4"
    elif scientific_verdict == "SCIENTIFIC_GO_STEP6B":
        operational_verdict = "GO_STEP6B_NEEDS_MULTI_SESSION_OR_SUBSET_PLAN"
    else:
        operational_verdict = "HOLD_DIAGNOSTIC"

    compute_feasibility = {
        "soda_train_tiles": int(soda_proj.get("train_tiles", 0)),
        "soda_single_arm_est_hours": soda_proj.get("projected_one_arm_hours"),
        "soda_fits_single_5_5h_t4_session": soda_fits_5_5h,
        "soda_execution_mode": "SINGLE_SESSION_T4" if soda_fits_5_5h else "MULTI_SESSION_CHECKPOINT_RESUME_OR_SUBSET_REQUIRED",
        "step6b_single_session_t4_ready": bool(scientific_verdict == "SCIENTIFIC_GO_STEP6B" and soda_fits_5_5h),
    }

    summary = {
        "protocol": "Step-6A Falsification & Release Gate Summary",
        "scientific_verdict": scientific_verdict,
        "compute_feasibility": compute_feasibility,
        "operational_verdict": operational_verdict,
        "verdict": operational_verdict,
        "m6a1_scientific_integrity_ok": m6a1_scientific_ok,
        "m6a1_prerequisites_ok": m6a1_ok,
        "m6a1_checks": {
            "nms_ok": nms_ok,
            "gt_ok": gt_ok,
            "soda_integrity_ok": soda_integrity_ok,
            "soda_fits_5_5h": soda_fits_5_5h,
            "soda_ok": soda_ok,
            "smoke_cache_ok": smoke_cache_ok,
            "smoke_manifest_ok": smoke_manifest_ok,
            "smoke_match_seeds_1_to_3": smoke_match_13,
        },
        "f1_starvation_specificity": {"status": "EVALUABLE" if f1_all_eval else "NOT_EVALUABLE", "falsified": f1_falsified if f1_all_eval else None, "by_seed_group": f1_by_group},
        "f2_stride8_grid_phase": {
            "status": f2_status,
            "falsified": f2_falsified,
            "replicated_arm_axes": f2_replicated_pairs,
            "missing_runs": missing_shift_runs,
            "not_evaluable_axes": not_evaluable_axes,
            "pair_statuses": f2_pair_statuses,
            "axes_checked": f2_hits,
        },
        "f3_release_gate": {
            "both_cohorts_present": both_cohorts,
            "gap_025_replicated_both_cohorts_ci_gt0": gap_rep,
            "oracle_center_dom_both_cohorts": oracle_center_dom,
            "f2_status": f2_status,
            "f2_non_falsified": (f2_status == "NON_FALSIFIED"),
            "scientific_go_step6b": (scientific_verdict == "SCIENTIFIC_GO_STEP6B"),
            "compute_single_session_t4_ready": soda_fits_5_5h,
            "go_step6b_soda_single_session_t4": (operational_verdict == "GO_STEP6B_SODA_SINGLE_SESSION_T4"),
            "go_step6b_soda": (scientific_verdict == "SCIENTIFIC_GO_STEP6B"),
        },
        "reports": loaded,
    }
    write_json_strict(out_dir / "STEP6A_SUMMARY.json", summary)
    return summary


def run_drive_preflight(args) -> Dict[str, Any]:
    """Check presence and basic readability of ALL required Drive artifacts BEFORE allocating GPU runtime."""
    drive_root = Path(args.drive_root)
    drive_exp = Path(args.drive_exp)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    missing: List[str] = []
    c11x_val = drive_exp / "c11x-explore-val"
    fates_files = sorted((c11x_val / "fates").glob("*.parquet")) if (c11x_val / "fates").is_dir() else []
    rq2_gz = c11x_val / "rq2_trainval" / "rq2_per_gt.csv.gz"
    c11x_dec = c11x_val / "decision.json"
    if not c11x_val.is_dir():
        missing.append(str(c11x_val))
    if not fates_files:
        missing.append(str(c11x_val / "fates" / "*.parquet"))
    if not rq2_gz.is_file() or rq2_gz.stat().st_size == 0:
        missing.append(str(rq2_gz))
    if not c11x_dec.is_file():
        missing.append(str(c11x_dec))

    c11x_ckpts: Dict[str, str] = {}
    runs_dir = drive_exp / "runs-woX"
    for arm in ("A0", "A2"):
        for seed in (1, 2, 3, 4, 5):
            tag = f"c11_{arm}_s{seed}"
            ck = runs_dir / tag / "weights" / "last.pt"
            c11x_ckpts[tag] = str(ck)
            if not ck.is_file() or ck.stat().st_size == 0:
                missing.append(str(ck))

    step5_dir = drive_exp / "q1_step5_boxlive_t4"
    c0_ck = step5_dir / "C0_Iso_s42_ep24" / "train" / "weights" / "last.pt"
    bx_ck = step5_dir / "BoxLive_O2O_s42_ep24" / "train" / "weights" / "last_standard_obb26.pt"
    for ck in (c0_ck, bx_ck):
        if not ck.is_file() or ck.stat().st_size == 0:
            missing.append(str(ck))

    soda_zip = drive_root / "data" / "soda_a" / "soda_a_yolo800_trainval.zip"
    soda_aud = drive_root / "data" / "soda_a" / "SODA_A_AUDIT_MANIFEST.json"
    for p in (soda_zip, soda_aud):
        if not p.is_file() or p.stat().st_size == 0:
            missing.append(str(p))

    c11_dir = drive_root / "repo" / "NCKH" / "scripts" / "c11"
    c11_req = ("aitodr_data.py", "aitodr_evalkit.py", "c11_bootstrap.py", "c11_pipeline.py")
    for fn in c11_req:
        fp = c11_dir / fn
        if not fp.is_file() or fp.stat().st_size == 0:
            missing.append(str(fp))

    report = {
        "drive_root": str(drive_root),
        "drive_exp": str(drive_exp),
        "all_ok": len(missing) == 0,
        "c11x_explore_val": {
            "exists": c11x_val.is_dir(),
            "fates_parquet_count": len(fates_files),
            "rq2_per_gt_bytes": rq2_gz.stat().st_size if rq2_gz.is_file() else 0,
            "decision_json_exists": c11x_dec.is_file(),
        },
        "c11x_ckpts_count": len(c11x_ckpts),
        "step5_ckpts_ok": c0_ck.is_file() and bx_ck.is_file(),
        "soda_files_ok": soda_zip.is_file() and soda_aud.is_file(),
        "c11_scripts_ok": all((c11_dir / fn).is_file() for fn in c11_req),
        "missing": missing,
    }
    write_json_strict(out_dir / "DRIVE_PREFLIGHT.json", report)
    if not report["all_ok"]:
        raise FileNotFoundError(f"Drive preflight FAILED; missing={missing}")
    return report


def run_integration_smoke(args) -> Dict[str, Any]:
    """Run real-image + real-checkpoint integration smoke on a small `AI-TOD-R woX val` subset (NO full-val metrics written)."""
    t0 = time.monotonic()
    repo = Path(args.repo)
    sys.path.insert(0, str(repo / "scripts/c11"))
    sys.path.insert(0, str(repo / "scripts/c11x"))
    sys.path.insert(0, str(repo / "scripts/rq2"))
    import aitodr_data as ad
    import aitodr_evalkit as ek
    import geometry as geom
    from ultralytics import YOLO
    from ultralytics.utils.metrics import batch_probiou
    from ultralytics.utils.nms import TorchNMS

    val_images = Path(args.val_images)
    val_labels = Path(args.val_labels)
    xv = ad.xview_stems()
    exclude = xv["trainval"] | xv["test"]
    man_p = Path(args.manifest) if args.manifest else None
    gt_table, rec_rep = build_canonical_val_gt_and_reconcile(val_images, val_labels, exclude, ek=ek, geom=geom, manifest_path=man_p)
    if rec_rep["unexplained_diff_count"] > 0:
        raise RuntimeError(f"Integration smoke GT reconcile failed: {rec_rep['unexplained_sample']}")

    # Select first N stems, prioritizing stems with >= 1 `vt` GT so nested/oracle/shift code paths execute on real tiny objects
    n_smoke = max(int(getattr(args, "smoke_images", 8)), 1)
    vt_stems, non_vt_stems = [], []
    for st in sorted(gt_table.keys()):
        can = gt_table[st]["can"]
        bins = [geom.size_bin(float(w), float(h)) for w, h in can[:, 2:4]] if len(can) else []
        if "vt" in bins:
            vt_stems.append(st)
        elif len(bins) > 0:
            non_vt_stems.append(st)
    smoke_stems = (vt_stems + non_vt_stems)[:n_smoke]
    assert len(smoke_stems) > 0, "No non-empty val stems for integration smoke!"
    smoke_paths = [str(val_images / f"{s}.png") for s in smoke_stems]

    req_dev = str(getattr(args, "device", "cuda:0"))
    is_cuda = req_dev.startswith("cuda") and torch.cuda.is_available()
    pool_dev = req_dev if is_cuda else "cpu"
    pred_dev: Any = 0 if is_cuda else "cpu"

    c0_pt = Path(args.step5_dir) / "C0_Iso_s42_ep24" / "train" / "weights" / "last.pt"
    a0_pt = Path(args.runs_dir) / "c11_A0_s1" / "weights" / "last.pt"
    assert c0_pt.is_file() and a0_pt.is_file(), f"Missing smoke checkpoints: {c0_pt}, {a0_pt}"

    # 1. Step-5 checkpoint raw pools across unfused, fused o2m (flat dict), fused o2o + FP16 when on CUDA
    pool_modes: List[Tuple[str, bool, bool, Optional[str]]] = [
        ("fp32_unfused", False, False, None),
        ("fp32_fused_o2m", False, True, "o2m"),
        ("fp32_fused_o2o", False, True, "o2o"),
    ]
    if is_cuda:
        pool_modes.extend([
            ("fp16_unfused", True, False, None),
            ("fp16_fused_o2m", True, True, "o2m"),
        ])

    pool_checks: Dict[str, Any] = {}
    ref_o2m = None
    for mname, uh, df, fb in pool_modes:
        pr = _extract_letterbox_raw_pools(c0_pt, smoke_paths, smoke_stems, device=pool_dev, batch=min(4, len(smoke_stems)), use_half=uh, do_fuse=df, fuse_branch=fb)
        target_b = pr["o2o_boxes"] if fb == "o2o" else pr["o2m_boxes"]
        target_s = pr["o2o_scores"] if fb == "o2o" else pr["o2m_scores"]
        assert len(target_b) == len(smoke_stems), f"Smoke pool {mname} missing stems!"
        for st in smoke_stems:
            assert target_b[st].shape[0] > 0 and np.all(np.isfinite(target_b[st])), f"Invalid boxes in {mname} for {st}"
            assert target_s[st].shape[0] == target_b[st].shape[0] and np.all(np.isfinite(target_s[st])), f"Invalid scores in {mname} for {st}"
        if mname == "fp32_unfused":
            ref_o2m = pr
        pool_checks[mname] = {"stems": len(smoke_stems), "elapsed_sec": pr["elapsed_sec"], "ok": True}

    # 2. Live TorchNMS.fast_nms parity vs fast_nms_probiou_keep on real C0_Iso raw o2m candidates
    assert ref_o2m is not None
    torch_nms_mismatches = 0
    for st in smoke_stems:
        bx_c, sc_c = ref_o2m["o2m_boxes"][st], ref_o2m["o2m_scores"][st]
        cb_t = np.argmax(sc_c, axis=1).astype(np.int64)
        sb_t = sc_c[np.arange(len(sc_c)), cb_t]
        kc = np.flatnonzero(sb_t > 0.001)
        if len(kc) > 1:
            ours_k = fast_nms_probiou_keep(bx_c[kc], sb_t[kc], cb_t[kc], iou_thr=0.7, max_det=12000)
            ord_k = torch.argsort(torch.as_tensor(sb_t[kc], dtype=torch.float32), descending=True)[:30000].cpu().numpy()
            bxt = torch.as_tensor(bx_c[kc][ord_k], dtype=torch.float32)
            sct = torch.as_tensor(sb_t[kc][ord_k], dtype=torch.float32)
            clt = torch.as_tensor(cb_t[kc][ord_k], dtype=torch.float32)
            bxt_off = torch.cat((bxt[:, :2] + clt[:, None] * 7680.0, bxt[:, 2:5]), dim=-1)
            keep_tn = TorchNMS.fast_nms(bxt_off, sct, iou_threshold=0.7, iou_func=batch_probiou)[:12000].cpu().numpy()
            if not np.array_equal(kc[ours_k], kc[ord_k[keep_tn]]):
                torch_nms_mismatches += 1
    assert torch_nms_mismatches == 0, f"Smoke TorchNMS mismatch count={torch_nms_mismatches}"

    # 3. C11x checkpoint (`c11_A0_s1`): fused o2o vs predict(nms=False) AND fused o2m vs predict(nms=True)
    iou_be = _make_poly_iou_backend()
    preds_e2e = _collect_official_predict_memory(a0_pt, smoke_paths, smoke_stems, nms=False, conf=0.05, max_det=12000, chunk=min(4, len(smoke_stems)), device=pred_dev)
    pools_o2o = _extract_letterbox_raw_pools(a0_pt, smoke_paths, smoke_stems, device=pool_dev, batch=min(4, len(smoke_stems)), use_half=False, do_fuse=True, fuse_branch="o2o")
    raw_o2o_cmp = {st: _o2o_pool_to_topk_preds(pools_o2o["o2o_boxes"][st], pools_o2o["o2o_scores"][st], conf_thr=0.05, max_det=12000) for st in smoke_stems}
    o2o_chk = _compare_preds_per_image(preds_e2e, raw_o2o_cmp, smoke_stems, iou_backend=iou_be, score_floor=0.05)
    assert o2o_chk["per_image_parity_ok"] is True, f"Smoke o2o parity failed: {o2o_chk}"

    preds_nms = _collect_official_predict_memory(a0_pt, smoke_paths, smoke_stems, nms=True, conf=0.05, max_det=12000, chunk=min(4, len(smoke_stems)), device=pred_dev)
    pools_o2m = _extract_letterbox_raw_pools(a0_pt, smoke_paths, smoke_stems, device=pool_dev, batch=min(4, len(smoke_stems)), use_half=False, do_fuse=True, fuse_branch="o2m")
    raw_o2m_cmp = _pool_to_preds_ablation(pools_o2m["o2m_boxes"], pools_o2m["o2m_scores"], smoke_stems, single_label=True, nms_algo="fast", conf_thr=0.05, max_det=12000)
    o2m_chk = _compare_preds_per_image(preds_nms, raw_o2m_cmp, smoke_stems, iou_backend=iou_be, score_floor=0.05)
    assert o2m_chk["per_image_parity_ok"] is True, f"Smoke o2m parity failed: {o2m_chk}"

    # 4. Nested stages, oracle (`vt/t/s/m`), and 3-shift smoke `(0, 3, 8)`
    oracle_bins_checked: set = set()
    for st in smoke_stems:
        gst = gt_table[st]
        gp8, gc, gcan = gst["poly8"], gst["cls"], gst["can"]
        gbins = [geom.size_bin(float(w), float(h)) for w, h in gcan[:, 2:4]]
        raw_p8 = xywhr_to_poly8_np(pools_o2o["o2o_boxes"][st])
        post_p8, post_c, post_sc, _ = preds_e2e[st]
        post_can = poly8_to_canonical_xywhr(post_p8) if len(post_p8) else np.zeros((0, 5), dtype=np.float64)
        st_out = evaluate_image_nested_stages(gp8, gc, raw_p8, post_p8, post_c, post_sc, score_thrs=(0.25, 0.05), iou_backend=iou_be)
        assert len(st_out[0.25]["matched_050"]) == len(gc)
        for tb in ("vt", "t", "s", "m"):
            if tb in gbins:
                oracle_bins_checked.add(tb)
                full_image_oracle_rematch(gp8, gc, gcan, gbins, post_p8, post_can, post_c, post_sc, score_thr=0.25, target_bin=tb, iou_backend=iou_be)

    yolo_sh = YOLO(str(a0_pt))
    imgs_sh = [cv2.imread(p) for p in smoke_paths[:min(4, len(smoke_paths))]]
    for dx in (0, 3, 8):
        shifted = [shift_bgr_img_integer(im, dx, 0, pad_val=114) for im in imgs_sh]
        res_l = yolo_sh.predict(shifted, imgsz=800, conf=0.25, max_det=12000, nms=False, device=pred_dev, verbose=False)
        assert len(res_l) == len(shifted)
    del yolo_sh, pools_o2o, pools_o2m, ref_o2m
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    out = {
        "passed": True,
        "device": pool_dev,
        "n_smoke_stems": len(smoke_stems),
        "val_stems_sha256": rec_rep["val_stems_sha256"],
        "pool_checks": pool_checks,
        "torch_nms_mismatches": torch_nms_mismatches,
        "o2o_crosscheck": o2o_chk,
        "o2m_crosscheck": o2m_chk,
        "oracle_bins_exercised": sorted(oracle_bins_checked),
        "shifts_exercised": [0, 3, 8],
        "elapsed_sec": round(time.monotonic() - t0, 2),
    }
    write_json_strict(Path(args.out) / "INTEGRATION_SMOKE.json", out)
    return out


def self_test() -> None:
    """Offline G1/G2 self-test verifying IoU, empty keep, 180-deg angle oracle, full-image oracle, confounder DiD, 2-cycle shifts & gates."""
    iou_be = _make_poly_iou_backend()
    # 1. Exact 6x6 pixel sensitivity
    gt = np.array([[100.0, 100.0, 6.0, 6.0, 0.0]], dtype=np.float32)
    gp8 = xywhr_to_poly8_np(gt)
    for dx, want in ((0.0, 1.0), (1.0, 30.0 / 42.0), (2.0, 0.5), (3.0, 1.0 / 3.0)):
        pp8 = xywhr_to_poly8_np(np.array([[100.0 + dx, 100.0, 6.0, 6.0, 0.0]], dtype=np.float32))
        got = float(rotated_iou_matrix(pp8, gp8, iou_backend=iou_be)[0, 0])
        assert abs(got - want) < 1e-4

    # 2. Empty keep (>= 0.25 empty while >= 0.05 non-empty) AND raw_cov never contaminated by post (#2, Defect #3)
    raw_bx = np.array([[100.0, 100.0, 6.0, 6.0, 0.0]], dtype=np.float32)
    raw_p8 = xywhr_to_poly8_np(raw_bx)
    far_p8 = xywhr_to_poly8_np(np.array([[300.0, 300.0, 6.0, 6.0, 0.0]], dtype=np.float32))
    st_empty = evaluate_image_nested_stages(
        gp8, np.array([0]), far_p8, raw_p8, np.array([0]), np.array([0.10]),
        score_thrs=(0.25, 0.05), iou_backend=iou_be,
    )
    assert int(st_empty[0.25]["matched_pred_idx_050"][0]) == -1 and bool(st_empty[0.05]["matched_050"][0])
    assert bool(st_empty[0.05]["raw_cov_050"][0]) is False and int(st_empty[0.05]["raw_lt_post_violations"]) == 1

    # 3. 12x4 elongated box rotated by 90 deg MUST report ~90 deg error & angle oracle=1.0 (#9)
    gt12 = np.array([[200.0, 200.0, 12.0, 4.0, 0.0]], dtype=np.float32)
    pr12 = np.array([[200.0, 200.0, 12.0, 4.0, math.pi * 0.5]], dtype=np.float32)
    g12_p8, p12_p8 = xywhr_to_poly8_np(gt12), xywhr_to_poly8_np(pr12)
    g12_can, p12_can = poly8_to_canonical_xywhr(g12_p8), poly8_to_canonical_xywhr(p12_p8)
    err12 = compute_continuous_errors_only(g12_p8, p12_p8, g12_can, p12_can, iou_backend=iou_be)
    assert abs(err12["angle_err_180deg_elongated_ge1_5"]["mean"] - 90.0) < 1e-2, f"Bad 90-deg angle err: {err12}"
    or12 = full_image_oracle_rematch(
        g12_p8, np.array([0]), g12_can, ["vt"], p12_p8, p12_can, np.array([0]), np.array([0.8]),
        score_thr=0.25, target_bin="vt", iou_backend=iou_be,
    )
    assert bool(or12["base"][1][0]) is False and bool(or12["oracle_angle"][1][0]) is True and bool(or12["oracle_size"][1][0]) is False

    # 4. Confounder collapse G2 test + NaN draw masking
    rows_conf = []
    for seed in (1, 2):
        for sc in range(30):
            for idx_g in range(6):
                subb = "a" if idx_g < 3 else "b"
                starved = (idx_g % 2 == 0) if subb == "a" else (idx_g % 5 == 0)
                for arm, base in (("A0", 0.2), ("A2", 0.2 + (0.4 if subb == "a" else 0.0))):
                    rows_conf.append({"arm": arm, "seed": seed, "stem": f"s{sc}", "gt": idx_g, "scene": f"sc{sc}", "cls": "c0", "vt_subbin": subb, "density": "iso", "starved_A0": starved, "det_025_0.5": base})
    did_c = compute_confounder_stratified_did(pd.DataFrame(rows_conf), n_boot=200, seed=7)
    assert did_c["status"] == "EVALUABLE" and abs(did_c["stratified_mh_did_pp"]) < 1e-6

    # 5. Two-cycle F2 rejects one-off spike at shift 3 that fails to replicate at shift 11 (#13)
    one_off = {s: 0.20 + (0.30 if s == 3 else 0.0) for s in SHIFT_VALS}
    st_off_spike = compute_two_cycle_period8_stats(one_off)
    assert st_off_spike["cycle2_range"] == 0.0 and st_off_spike["min_cycle_over_drift_ratio"] == 0.0

    # 6. Symlink test-split lock
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        assert evaluate_step6a_gates(td_p / "empty")["verdict"] == "HOLD_DIAGNOSTIC"
        blocked = False
        try:
            assert_not_test_path(td_p / "images" / "test")
        except RuntimeError:
            blocked = True
        assert blocked

    print("STEP6A_MECH_AUDIT SELF-TEST PASSED: 6x6_iou, empty_keep, 90deg_180_oracle, confounder_did, 2cycle_p8_spike_reject, test_lock")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--preflight-drive", action="store_true")
    ap.add_argument("--integration-smoke", action="store_true")
    ap.add_argument("--extract-soda-manifest", action="store_true")
    ap.add_argument("--reconcile-gt", action="store_true")
    ap.add_argument("--nms-parity", action="store_true")
    ap.add_argument("--c11x-audit", action="store_true")
    ap.add_argument("--shift-audit", action="store_true")
    ap.add_argument("--summarize", action="store_true")
    ap.add_argument("--repo", default="/content/stage_repo")
    ap.add_argument("--drive-root", default="/content/drive/MyDrive/NCKH")
    ap.add_argument("--drive-exp", default="/content/drive/MyDrive/NCKH/repo/NCKH/experiments")
    ap.add_argument("--val-images", default="/content/aitodr/yolo_woX/images/val")
    ap.add_argument("--val-labels", default="/content/aitodr/labels_dota_val")
    ap.add_argument("--manifest", default="/content/aitodr/dataset_manifest.json")
    ap.add_argument("--soda-zip", default="/content/drive/MyDrive/NCKH/data/soda_a/soda_a_yolo800_trainval.zip")
    ap.add_argument("--soda-audit-json", default="")
    ap.add_argument("--step5-dir", default="/content/drive/MyDrive/NCKH/repo/NCKH/experiments/q1_step5_boxlive_t4")
    ap.add_argument("--runs-dir", default="/content/drive/MyDrive/NCKH/repo/NCKH/experiments/runs-woX")
    ap.add_argument("--out", default="/content/q1_step6a_mech_audit")
    ap.add_argument("--seeds", default="1,2,3,4,5")
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--roi-margin", type=int, default=48)
    ap.add_argument("--smoke-images", type=int, default=8)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--max-c11x-seconds", type=int, default=12000)
    ap.add_argument("--max-shift-seconds", type=int, default=9000)
    ap.add_argument("--drive-sync-dir", default="")
    ap.add_argument("--require-gpu-substr", default="T4")
    args = ap.parse_args()

    if args.self_test:
        self_test()
        return

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.preflight_drive:
        pf = run_drive_preflight(args)
        print("DRIVE_PREFLIGHT_OK:", json.dumps(pf["c11x_explore_val"]), flush=True)

    if args.integration_smoke:
        if str(args.device).startswith("cuda"):
            hw = collect_hardware_provenance()
            validate_gpu_name_guard(hw["gpu_name"], args.require_gpu_substr)
        smk = run_integration_smoke(args)
        print("INTEGRATION_SMOKE_OK:", json.dumps({k: smk[k] for k in ("device", "n_smoke_stems", "torch_nms_mismatches", "elapsed_sec")}), flush=True)

    if args.extract_soda_manifest:
        man = extract_soda_manifest(Path(args.soda_zip), Path(args.soda_audit_json) if args.soda_audit_json else None)
        write_json_strict(out_dir / "SODA_A_CONVERSION_MANIFEST_AUDIT.json", man)
        print("SODA_A_MANIFEST_OK:", json.dumps(man["t4_projection"]), flush=True)

    if args.reconcile_gt:
        sys.path.insert(0, str(Path(args.repo) / "scripts/c11"))
        sys.path.insert(0, str(Path(args.repo) / "scripts/rq2"))
        import aitodr_data as ad
        import aitodr_evalkit as ek
        import geometry as geom
        exclude = ad.xview_stems()["trainval"] | ad.xview_stems()["test"]
        _, rec = build_canonical_val_gt_and_reconcile(
            Path(args.val_images), Path(args.val_labels), exclude,
            ek=ek, geom=geom, manifest_path=Path(args.manifest) if args.manifest else None,
        )
        rec["code_sha256"] = STEP6A_CODE_SHA256
        write_json_strict(out_dir / "GT_RECONCILE.json", rec)
        print("GT_RECONCILE_OK:", json.dumps({k: rec[k] for k in ("raw_valid_diff_lt2", "geometry_kept_min_side_2px", "ek_load_gt_count", "unexplained_diff_count", "reason_counts", "vt_dropped_counts")}), flush=True)
        if rec["unexplained_diff_count"] > 0:
            raise RuntimeError(f"Unexplained GT reconciliation diffs: {rec['unexplained_mismatches'][:10]}")

    if args.nms_parity:
        hw = collect_hardware_provenance()
        validate_gpu_name_guard(hw["gpu_name"], args.require_gpu_substr)
        rep = run_nms_parity_and_bootstrap(args)
        print("NMS_PARITY_OK:", json.dumps({"inmem_lt_1e4": rep["in_memory_official_parity_lt_1e4"], "boot_lt_1e4": rep["seeded_boot_parity_lt_1e4"]}), flush=True)

    if args.c11x_audit:
        hw = collect_hardware_provenance()
        validate_gpu_name_guard(hw["gpu_name"], args.require_gpu_substr)
        rep = run_c11x_mech_audit(args)
        print("C11X_MECH_AUDIT_OK: cohorts=", list(rep["seed_groups"].keys()), flush=True)

    if args.shift_audit:
        hw = collect_hardware_provenance()
        validate_gpu_name_guard(hw["gpu_name"], args.require_gpu_substr)
        rep = run_shift_phase_audit(args)
        print("SHIFT_AUDIT_OK: active_imgs=", rep["n_active_imgs"], "n_vt=", rep["n_vt_interior"], "n_m=", rep["n_m_interior"], flush=True)

    if args.summarize:
        sum_rep = evaluate_step6a_gates(out_dir)
        print("STEP6A_VERDICT:", sum_rep["verdict"], flush=True)


if __name__ == "__main__":
    main()
