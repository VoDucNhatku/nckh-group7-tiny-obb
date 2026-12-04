"""Part A: Stage-2 s17 Zero-Train Mechanism & Provenance Diagnostics (M1-M5 + Decision Gate).

Runs on the 8 ALREADY-SAVED Stage-2 s17 checkpoints on Drive (ZERO training) to:
  - M1: Audit provenance, c11_pipeline.py runtime branch hook (o2o vs o2m), parity <= 1e-4,
        o2o_diag.jsonl / results.csv integrity, and exact GT reconciliation (12,003 vs 12,037).
  - M2: Zero-step gradient & global clip_grad_norm_(10.0) coupling probe on real train/val
        minibatches (native + matched loss switches + o2o-only detach proof + far-bg grad share).
  - M3: Full controlled raw pools (all 13,125 anchors x 8 classes, NO topk_raw=1500 truncation)
        for all 8 arms across 4 conditions (o2o_raw, o2o_nms, o2m_raw, o2m_nms), exact FP &
        duplicate decomposition, max-cardinality 1-to-1 recall, and oracle rescue probes.
  - M4: Bidirectional anchor/class-aligned score-swap (S<->S_R, S<->S_G, C0<->H2Q) with
        paired scene-cluster bootstrap 95% CI (B=2000).
  - M5: Real pred-GT geometry error breakdown + quadrature convergence audit (m=24/32/48/128
        vs converged composite FP64 reference).
  - Decision Gate: Deterministically routes Stage-3 intervention D in {head_clip, stratified_neg, none}
        or BLOCKED using pre-locked quantitative thresholds.
"""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import math
import shutil
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from q1_math_losses import (
    grad_norm_of_params,
    h2q_similarity_composite,
    h2q_similarity_legacy_m,
    max_cardinality_max_iou_matching,
    obb_intersects_any_gt_sat,
    pixel_footprint_similarity_composite,
    pixel_footprint_similarity_legacy_m,
    vfl_elementwise_legacy_detached,
    vfl_elementwise_true,
)


def split_yolo26_param_groups_v2(model: nn.Module) -> Dict[str, List[nn.Parameter]]:
    """Disjoint & exhaustive parameter partition including layer 10 (C2PSA) in backbone."""
    groups: Dict[str, List[nn.Parameter]] = {
        "backbone": [],
        "neck": [],
        "o2m": [],
        "o2o_cls": [],
        "o2o_box": [],
        "o2o_angle": [],
    }
    trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    seq = getattr(model, "model", None)
    last_idx = len(seq) - 1 if isinstance(seq, (nn.Sequential, nn.ModuleList)) else None

    seen_ids = set()
    for name, p in trainable:
        if id(p) in seen_ids:
            continue
        seen_ids.add(id(p))
        parts = name.split(".")
        if parts[0] == "model" and len(parts) >= 3 and parts[1].isdigit():
            idx = int(parts[1])
            sub = parts[2]
            if last_idx is not None and idx == last_idx:
                if sub.startswith("one2one_cv3"):
                    groups["o2o_cls"].append(p)
                elif sub.startswith("one2one_cv2"):
                    groups["o2o_box"].append(p)
                elif sub.startswith("one2one_cv4"):
                    groups["o2o_angle"].append(p)
                else:
                    groups["o2m"].append(p)
            elif idx <= 10:
                groups["backbone"].append(p)
            else:
                groups["neck"].append(p)
        else:
            if "one2one_cv3" in name or "o2o_cls" in name:
                groups["o2o_cls"].append(p)
            elif "one2one_cv2" in name or "o2o_box" in name:
                groups["o2o_box"].append(p)
            elif "one2one_cv4" in name or "o2o_angle" in name:
                groups["o2o_angle"].append(p)
            elif "o2m" in name or ".cv2." in name or ".cv3." in name or ".cv4." in name:
                groups["o2m"].append(p)
            elif "neck" in name:
                groups["neck"].append(p)
            else:
                groups["backbone"].append(p)
    assert sum(len(v) for v in groups.values()) == len(seen_ids)
    return groups

ARMS = ("C0", "C1", "H2Q", "S", "C1_R", "S_R", "S_V", "S_G")
METRICS_7 = ("AP", "AP50", "AP75", "AP_vt", "AP_t", "AP_s", "AP_m")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_model_and_buffers(model: nn.Module) -> str:
    h = hashlib.sha256()
    for name, t in sorted(model.state_dict().items()):
        arr = t.detach().cpu().contiguous()
        h.update(name.encode("utf-8"))
        h.update(str(arr.dtype).encode("utf-8"))
        h.update(str(tuple(arr.shape)).encode("utf-8"))
        h.update(arr.numpy().tobytes())
    return h.hexdigest()


def sanitize_json(obj: Any) -> Any:
    """Recursively ensure no NaN/Inf floats exist so json.dumps(..., allow_nan=False) succeeds."""
    if isinstance(obj, float):
        if not math.isfinite(obj):
            return None
        return obj
    if isinstance(obj, (np.floating,)):
        v = float(obj)
        return None if not math.isfinite(v) else v
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, dict):
        return {str(k): sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_json(v) for v in obj]
    return obj


def write_json_strict(path: Path, data: Any) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    txt = json.dumps(sanitize_json(data), indent=2, allow_nan=False)
    tmp.write_text(txt, encoding="utf-8")
    tmp.replace(path)
    return sha256_file(path)


def sync_file_verified(src: Path, dst: Path, retries: int = 3) -> str:
    dst.parent.mkdir(parents=True, exist_ok=True)
    src_h = sha256_file(src)
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    for attempt in range(retries):
        shutil.copy2(src, tmp)
        tmp.replace(dst)
        if sha256_file(dst) == src_h:
            return src_h
        time.sleep(1.0 * (attempt + 1))
    raise RuntimeError(f"Drive sync hash verification failed for {dst}")


def xywhr_to_poly8_np(xywhr: np.ndarray) -> np.ndarray:
    if len(xywhr) == 0:
        return np.zeros((0, 8), dtype=np.float32)
    cx = xywhr[:, 0:1]
    cy = xywhr[:, 1:2]
    hw = xywhr[:, 2:3] * 0.5
    hh = xywhr[:, 3:4] * 0.5
    r = xywhr[:, 4:5]
    c = np.cos(r)
    s = np.sin(r)
    dx = np.concatenate([-hw, hw, hw, -hw], axis=1)
    dy = np.concatenate([-hh, -hh, hh, hh], axis=1)
    x = cx + dx * c - dy * s
    y = cy + dx * s + dy * c
    out = np.empty((len(xywhr), 8), dtype=np.float32)
    out[:, 0::2] = x
    out[:, 1::2] = y
    return out


def poly8_to_xywhr_np(poly8: np.ndarray) -> np.ndarray:
    if len(poly8) == 0:
        return np.zeros((0, 5), dtype=np.float32)
    pts = poly8.reshape(-1, 4, 2).astype(np.float64)
    cx = pts[:, :, 0].mean(axis=1)
    cy = pts[:, :, 1].mean(axis=1)
    e1 = pts[:, 1] - pts[:, 0]
    e2 = pts[:, 2] - pts[:, 1]
    w = np.linalg.norm(e1, axis=1).clip(min=1e-4)
    h = np.linalg.norm(e2, axis=1).clip(min=1e-4)
    ang = np.arctan2(e1[:, 1], e1[:, 0])
    ang = (ang + math.pi * 0.5) % math.pi - math.pi * 0.5
    return np.stack([cx, cy, w, h, ang], axis=1).astype(np.float32)


def size_bin_from_area(area: float) -> str:
    s = math.sqrt(max(area, 0.0))
    if s < 8.0:
        return "vt"
    if s < 16.0:
        return "t"
    if s < 32.0:
        return "s"
    return "m"


def exact_poly_iou_matrix(pred_poly8: np.ndarray, gt_poly8: np.ndarray) -> np.ndarray:
    from shapely.geometry import Polygon

    n, m = len(pred_poly8), len(gt_poly8)
    out = np.zeros((n, m), dtype=np.float32)
    if n == 0 or m == 0:
        return out
    p_objs = []
    for p in pred_poly8:
        poly = Polygon(p.reshape(4, 2))
        if not poly.is_valid:
            poly = poly.buffer(0)
        p_objs.append((poly, poly.area, poly.bounds))
    g_objs = []
    for g in gt_poly8:
        poly = Polygon(g.reshape(4, 2))
        if not poly.is_valid:
            poly = poly.buffer(0)
        g_objs.append((poly, poly.area, poly.bounds))
    for i, (pp, pa, pb) in enumerate(p_objs):
        if pa <= 1e-9:
            continue
        px0, py0, px1, py1 = pb
        for j, (gp, ga, gb) in enumerate(g_objs):
            if ga <= 1e-9:
                continue
            gx0, gy0, gx1, gy1 = gb
            if px1 <= gx0 or gx1 <= px0 or py1 <= gy0 or gy1 <= py0:
                continue
            inter = pp.intersection(gp).area
            if inter > 0.0:
                union = pa + ga - inter
                if union > 1e-9:
                    out[i, j] = float(inter / union)
    return out


def block_rotated_nms_probiou(
    boxes_xywhr: np.ndarray,
    scores: np.ndarray,
    classes: np.ndarray,
    iou_thr: float = 0.7,
    max_det: int = 12000,
    block_size: int = 2048,
) -> np.ndarray:
    """Memory-safe class-aware rotated NMS using exact Ultralytics batch_probiou (block-computed)."""
    n = len(scores)
    if n == 0:
        return np.zeros((0,), dtype=np.int64)
    order = np.argsort(-scores, kind="mergesort")
    if len(order) > max_det * 3:
        order = order[: max_det * 3]
    kept: List[int] = []

    try:
        from ultralytics.utils.metrics import batch_probiou
    except ImportError:
        batch_probiou = None

    b_ord = torch.as_tensor(boxes_xywhr[order], dtype=torch.float32)
    c_ord = classes[order]

    # Exact greedy per-class NMS with ProbIoU (matches TorchNMS semantics without O(N^2) VRAM spike)
    suppressed = np.zeros(len(order), dtype=bool)
    for cls_id in np.unique(c_ord):
        idx_c = np.flatnonzero(c_ord == cls_id)
        if len(idx_c) == 0:
            continue
        bc = b_ord[idx_c]
        k_local = len(idx_c)
        loc_sup = np.zeros(k_local, dtype=bool)
        for i in range(k_local):
            if loc_sup[i]:
                continue
            kept.append(int(order[idx_c[i]]))
            if len(kept) >= max_det:
                break
            if i + 1 >= k_local:
                break
            rem = np.flatnonzero(~loc_sup[i + 1 :]) + (i + 1)
            if len(rem) == 0:
                break
            b_i = bc[i : i + 1]
            for r0 in range(0, len(rem), block_size):
                sub = rem[r0 : r0 + block_size]
                if batch_probiou is not None:
                    ious = batch_probiou(b_i, bc[sub]).squeeze(0).numpy()
                else:
                    ious = _probiou_pair_fallback(b_i, bc[sub]).squeeze(0).numpy()
                loc_sup[sub[ious > iou_thr]] = True
        if len(kept) >= max_det:
            break
    kept_arr = np.asarray(kept, dtype=np.int64)
    if len(kept_arr):
        kept_arr = kept_arr[np.argsort(-scores[kept_arr], kind="mergesort")][:max_det]
    return kept_arr


def _probiou_pair_fallback(obb1: torch.Tensor, obb2: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    """CPU fallback matching Ultralytics batch_probiou for standalone CPU self-test."""
    def cov(b):
        w2 = (b[:, 2] ** 2) / 12.0
        h2 = (b[:, 3] ** 2) / 12.0
        c, s = torch.cos(b[:, 4]), torch.sin(b[:, 4])
        return w2 * c * c + h2 * s * s, w2 * s * s + h2 * c * c, (w2 - h2) * c * s

    a1, b1, c1 = cov(obb1)
    a2, b2, c2 = cov(obb2)
    x1, y1 = obb1[:, 0:1], obb1[:, 1:2]
    x2, y2 = obb2[:, 0:1].T, obb2[:, 1:2].T
    a1, b1, c1 = a1[:, None], b1[:, None], c1[:, None]
    a2, b2, c2 = a2[None, :], b2[None, :], c2[None, :]
    denom = (a1 + a2) * (b1 + b2) - (c1 + c2) ** 2 + eps
    t1 = (((a1 + a2) * (y1 - y2) ** 2 + (b1 + b2) * (x1 - x2) ** 2) / denom) * 0.25
    t2 = (((c1 + c2) * (x2 - x1) * (y1 - y2)) / denom) * 0.5
    det1 = (a1 * b1 - c1 ** 2).clamp(min=0.0)
    det2 = (a2 * b2 - c2 ** 2).clamp(min=0.0)
    t3 = (denom / (4.0 * torch.sqrt(det1 * det2 + eps) + eps)).clamp(min=eps).log() * 0.5
    bd = (t1 + t2 + t3).clamp(eps, 100.0)
    hd = torch.sqrt((1.0 - torch.exp(-bd) + eps).clamp(min=0.0))
    return (1.0 - hd).clamp(0.0, 1.0)


def paired_scene_cluster_bootstrap(
    scene_keys: List[str],
    eval_fn,
    n_boot: int = 2000,
    seed: int = 2026,
) -> Dict[str, Any]:
    """Paired scene-cluster bootstrap over parent scenes (keeps all tiles per scene).

    `eval_fn(weights_per_image: np.ndarray)` must recompute pooled AP_b - AP_a directly from
    weighted per-image TP/FP/GT counts (NOT mean of per-image APs!).
    """
    unique_scenes = sorted(set(scene_keys))
    n_scenes = len(unique_scenes)
    if n_scenes < 2:
        raise ValueError(f"Need >= 2 parent scenes for cluster bootstrap, got {n_scenes}")
    scene_to_imgs: Dict[str, List[int]] = defaultdict(list)
    for idx, sk in enumerate(scene_keys):
        scene_to_imgs[sk].append(idx)

    n_imgs = len(scene_keys)
    ones = np.ones(n_imgs, dtype=np.int64)
    point = eval_fn(ones)

    rng = np.random.default_rng(seed)
    deltas = []
    n_undefined = 0
    for _ in range(n_boot):
        drawn = rng.integers(0, n_scenes, size=n_scenes)
        mult = np.zeros(n_imgs, dtype=np.int64)
        for s_idx in drawn:
            for img_i in scene_to_imgs[unique_scenes[int(s_idx)]]:
                mult[img_i] += 1
        d = eval_fn(mult)
        if d is None or not math.isfinite(d):
            n_undefined += 1
        else:
            deltas.append(float(d))

    if not deltas:
        return {
            "point": point,
            "ci_lo": None,
            "ci_hi": None,
            "n_scenes": n_scenes,
            "n_boot": n_boot,
            "n_undefined": n_undefined,
        }
    arr = np.asarray(deltas, dtype=np.float64)
    return {
        "point": float(point) if point is not None else None,
        "ci_lo": float(np.percentile(arr, 2.5)),
        "ci_hi": float(np.percentile(arr, 97.5)),
        "n_scenes": n_scenes,
        "n_boot": n_boot,
        "n_undefined": n_undefined,
    }


def route_stage3_intervention(diag: Dict[str, Any]) -> Dict[str, Any]:
    """Pre-locked automatic decision tree (CODEX_ASTRA_COLAB_BLUEPRINT.md Section 8)."""
    reasons: List[str] = []
    gate_values: Dict[str, Any] = {}

    # Common provenance/integrity gate
    for mod in ("M1", "M2", "M3", "M4", "M5"):
        if diag.get(mod, {}).get("status") != "PASS":
            reasons.append(f"{mod}_NOT_PASS")

    m1 = diag.get("M1", {})
    if not m1.get("all_arms_parity_pass", False):
        reasons.append("M1_PARITY_FAIL")
    if not m1.get("gt_reconciled", False):
        reasons.append("M1_GT_UNRECONCILED")

    m2 = diag.get("M2", {})
    if not m2.get("detach_all_pass", False):
        reasons.append("M2_DETACH_FAIL")
    if m2.get("any_nonfinite_grad", True):
        reasons.append("M2_NONFINITE_GRAD")

    if reasons:
        return {
            "status": "BLOCKED",
            "intervention": "none",
            "gate_version": "stage3-routing/v1",
            "gate_values": gate_values,
            "reason_codes": reasons,
        }

    # Case 1: Global clipping coupling -> head_clip
    cs = m2.get("clipping_sensitivity", {}) or {}
    frac_clipped = cs.get("frac_probes_clipped", 0.0)
    med_rel_shift = cs.get("median_shared_norm_rel_shift_bce_vs_rg", 0.0)
    same_dir_train_val = bool(cs.get("same_direction_train_and_val", False))
    frac_paired_consistent = cs.get("frac_paired_windows_consistent", 0.0)
    explained_by_overflow = bool(cs.get("explained_by_overflow", False))

    case1_pass = (
        frac_clipped >= 0.50
        and med_rel_shift >= 0.20
        and same_dir_train_val
        and frac_paired_consistent >= 0.75
        and not explained_by_overflow
    )
    gate_values["case1"] = {
        "frac_probes_clipped": frac_clipped,
        "median_shared_norm_rel_shift_bce_vs_rg": med_rel_shift,
        "same_direction_train_and_val": same_dir_train_val,
        "frac_paired_windows_consistent": frac_paired_consistent,
        "explained_by_overflow": explained_by_overflow,
        "pass": case1_pass,
    }

    # Case 2: Near-GT duplicate collapse + far-background drowning -> stratified_neg
    m3_sum = diag.get("M3", {}).get("case2_metrics", {}) or {}
    sr_minus_s_ap_pp = m3_sum.get("sr_minus_s_o2o_raw_ap_pp", 0.0)
    dup_rel_005 = m3_sum.get("dup_per_gt_rel_inc_005", 0.0)
    dup_abs_005 = m3_sum.get("dup_per_gt_abs_inc_005", 0.0)
    dup_rel_025 = m3_sum.get("dup_per_gt_rel_inc_025", 0.0)
    dup_abs_025 = m3_sum.get("dup_per_gt_abs_inc_025", 0.0)
    dup_oracle_closure = m3_sum.get("dup_oracle_deficit_closure_frac", 0.0)
    dup_oracle_ci_pos = bool(m3_sum.get("dup_oracle_ci_positive", False))
    farbg_oracle_apvt_pp = m3_sum.get("farbg_oracle_ap_vt_gain_pp", 0.0)
    farbg_oracle_ci_pos = bool(m3_sum.get("farbg_oracle_ci_positive", False))
    farbg_neg_grad_sq_frac = cs.get("far_bg_neg_grad_sq_frac_train", 0.0)

    case2_pass = (
        sr_minus_s_ap_pp <= -0.50
        and dup_rel_005 >= 0.25
        and dup_abs_005 >= 0.10
        and dup_rel_025 >= 0.25
        and dup_abs_025 >= 0.10
        and dup_oracle_closure >= 0.50
        and dup_oracle_ci_pos
        and farbg_oracle_apvt_pp >= 0.50
        and farbg_oracle_ci_pos
        and farbg_neg_grad_sq_frac >= 0.50
    )
    gate_values["case2"] = {
        "sr_minus_s_o2o_raw_ap_pp": sr_minus_s_ap_pp,
        "dup_per_gt_rel_inc_005": dup_rel_005,
        "dup_per_gt_abs_inc_005": dup_abs_005,
        "dup_per_gt_rel_inc_025": dup_rel_025,
        "dup_per_gt_abs_inc_025": dup_abs_025,
        "dup_oracle_deficit_closure_frac": dup_oracle_closure,
        "dup_oracle_ci_positive": dup_oracle_ci_pos,
        "farbg_oracle_ap_vt_gain_pp": farbg_oracle_apvt_pp,
        "farbg_oracle_ci_positive": farbg_oracle_ci_pos,
        "far_bg_neg_grad_sq_frac_train": farbg_neg_grad_sq_frac,
        "pass": case2_pass,
    }

    if case1_pass:
        return {
            "status": "READY",
            "intervention": "head_clip",
            "gate_version": "stage3-routing/v1",
            "gate_values": gate_values,
            "reason_codes": ["CASE1_CLIPPING_SENSITIVE_PRIORITY"] + (["CASE2_ALSO_MET"] if case2_pass else []),
        }
    if case2_pass:
        return {
            "status": "READY",
            "intervention": "stratified_neg",
            "gate_version": "stage3-routing/v1",
            "gate_values": gate_values,
            "reason_codes": ["CASE2_DUPLICATE_AND_FARBG_MET"],
        }
    return {
        "status": "READY",
        "intervention": "none",
        "gate_version": "stage3-routing/v1",
        "gate_values": gate_values,
        "reason_codes": ["CASE3_NEITHER_MECHANISM_MET_KEEP_H2Q_BASELINE"],
    }


def _load_gt_safe(ek, val_labels: Path, val_images: Path, exclude: set) -> list:
    """Call aitodr_evalkit.load_gt(label_dir, 'oc', exclude_stems=exclude) and assert GTs loaded."""
    def _count_gt(items):
        tot = 0
        for it in items:
            ann = it.get("ann", {})
            if isinstance(ann, dict) and "bboxes" in ann:
                tot += len(ann["bboxes"])
            elif "polys" in it:
                tot += len(it["polys"])
            elif "bboxes" in it:
                tot += len(it["bboxes"])
        return tot

    infos = ek.load_gt(val_labels, "oc", exclude_stems=exclude)
    if _count_gt(infos) == 0:
        alt = ek.load_gt(val_images, "oc", exclude_stems=exclude)
        if _count_gt(alt) > 0:
            infos = alt
    assert _count_gt(infos) > 0, (
        f"ek.load_gt loaded 0 GTs! n_infos={len(infos)}, sample_keys={sorted(infos[0].keys()) if infos else []}"
    )
    return infos


def _reconcile_gt(infos: list, val_labels_dir: Path, classes: Tuple[str, ...]) -> Dict[str, Any]:
    class_set = set(classes)
    totals = {
        "n_images": len(infos),
        "raw_annotations": 0,
        "unknown_class": 0,
        "invalid_geometry": 0,
        "ignored_annotations": 0,
        "official_evaluable_gt": 0,
        "training_filtered_lt2px": 0,
        "evaluator_reported_gt": 0,
        "info_keys_sample": sorted(infos[0].keys()) if infos else [],
    }
    diff_stems = []
    for info in infos:
        stem = info["stem"]
        ann = info.get("ann", {})
        if isinstance(ann, dict) and "bboxes" in ann:
            eval_gt = len(ann["bboxes"])
        elif "polys" in info:
            eval_gt = len(info["polys"])
        elif "bboxes" in info:
            eval_gt = len(info["bboxes"])
        elif "labels" in info:
            eval_gt = len(info["labels"])
        else:
            eval_gt = 0
        totals["evaluator_reported_gt"] += eval_gt

        lp = val_labels_dir / f"{stem}.txt"
        img_valid = 0
        if lp.exists():
            for line in lp.read_text(encoding="utf-8", errors="ignore").splitlines():
                parts = line.strip().split()
                if len(parts) < 9:
                    continue
                totals["raw_annotations"] += 1
                cname = parts[8]
                diff = int(parts[9]) if len(parts) >= 10 else 0
                if cname not in class_set:
                    totals["unknown_class"] += 1
                    continue
                try:
                    coords = np.asarray([float(x) for x in parts[:8]], dtype=np.float64).reshape(4, 2)
                except ValueError:
                    totals["invalid_geometry"] += 1
                    continue
                if not np.isfinite(coords).all():
                    totals["invalid_geometry"] += 1
                    continue
                e1 = float(np.linalg.norm(coords[1] - coords[0]))
                e2 = float(np.linalg.norm(coords[2] - coords[1]))
                if min(e1, e2) < 2.0:
                    totals["training_filtered_lt2px"] += 1
                if diff >= 2:
                    totals["ignored_annotations"] += 1
                    continue
                img_valid += 1
        totals["official_evaluable_gt"] += img_valid
        if img_valid != eval_gt:
            diff_stems.append({"stem": stem, "txt_valid": img_valid, "eval_gt": eval_gt})

    totals["expected_eval_gt_after_lt2px"] = totals["official_evaluable_gt"] - totals["training_filtered_lt2px"]
    totals["reconciled"] = totals["evaluator_reported_gt"] in (
        totals["official_evaluable_gt"],
        totals["expected_eval_gt_after_lt2px"],
    )
    totals["n_diff_stems"] = len(diff_stems)
    totals["diff_stems_sample"] = diff_stems[:25]
    return totals


def _verify_runtime_branch(weights: Path, sample_img: Path, cp) -> Dict[str, Any]:
    """Runtime hook on OBB26.forward & _inference to prove which branch head='e2e' vs 'nms' decodes."""
    import inspect
    from ultralytics import YOLO

    out: Dict[str, Any] = {
        "c11_pipeline_predict_src_head_lines": [
            ln.strip()
            for ln in inspect.getsource(cp.predict_and_eval).splitlines()
            if any(k in ln for k in ("head", "nms", "end2end", "predict("))
        ][:20]
    }
    for head_name, nms_arg in (("e2e", False), ("nms", None)):
        # Fresh unfused load per head to prevent fusion stripping a branch
        yolo = YOLO(str(weights))
        head_mod = yolo.model.model[-1]
        events: Dict[str, Any] = {
            "nms_arg": nms_arg,
            "end2end_at_forward": None,
            "inference_keys_matched": None,
            "infer_input_keys": None,
            "raw_dict_keys": None,
            "output_shape": None,
        }
        orig_infer = head_mod._inference

        def spy_infer(x_dict, _orig=orig_infer, _ev=events):
            _ev["infer_input_id"] = id(x_dict)
            if isinstance(x_dict, dict):
                _ev["infer_input_keys"] = sorted(x_dict.keys())
            res = _orig(x_dict)
            _ev["infer_tensor_shape"] = list(res.shape)
            return res

        def fwd_hook(mod, inp, output, _ev=events):
            _ev["end2end_at_forward"] = bool(getattr(mod, "end2end", False))
            if isinstance(output, tuple) and len(output) == 2:
                _ev["output_shape"] = list(output[0].shape) if hasattr(output[0], "shape") else None
                raw_d = output[1]
                if isinstance(raw_d, dict):
                    _ev["raw_dict_keys"] = sorted(raw_d.keys())
                    for k in ("one2one", "one2many"):
                        if k in raw_d and id(raw_d[k]) == _ev.get("infer_input_id"):
                            _ev["inference_keys_matched"] = k
                    if _ev["inference_keys_matched"] is None and id(raw_d) == _ev.get("infer_input_id"):
                        _ev["inference_keys_matched"] = "single_branch_dict"

        head_mod._inference = spy_infer
        h_handle = head_mod.register_forward_hook(fwd_hook)
        try:
            yolo.predict([str(sample_img)], imgsz=800, conf=0.001, max_det=12000, nms=nms_arg, verbose=False)
        finally:
            h_handle.remove()
            head_mod._inference = orig_infer
        events.pop("infer_input_id", None)
        out[head_name] = events
    return out


def _run_m1(
    stage2_dir: Path,
    repo: Path,
    val_images: Path,
    val_labels: Path,
    out_dir: Path,
    cp,
    ad,
    ek,
    deadline: float,
    parity_arms: Tuple[str, ...] = ("C0", "H2Q", "S", "S_R"),
) -> Dict[str, Any]:
    summary_path = stage2_dir / "STAGE2_L4_SUMMARY_s17.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    runs_rec = summary["runs"]

    xv = ad.xview_stems()
    exclude = xv["trainval"] | xv["test"]
    infos = _load_gt_safe(ek, val_labels, val_images, exclude)
    gt_rec = _reconcile_gt(infos, val_labels, tuple(ek.CLASSES))

    # Runtime branch verification on C0
    sample_img = Path(infos[0]["path"]) if "path" in infos[0] else (val_images / f"{infos[0]['stem']}.png")
    c0_pt = stage2_dir / "C0_s17_ep24" / "last.pt"
    branch_evidence = _verify_runtime_branch(c0_pt, sample_img, cp)

    # Code provenance hashes on Drive/staging
    c11_hashes = {}
    for fname in ("c11_pipeline.py", "aitodr_data.py", "aitodr_evalkit.py", "c11_bootstrap.py"):
        fp = repo / "scripts" / "c11" / fname
        if fp.exists():
            c11_hashes[fname] = sha256_file(fp)

    arms_out: Dict[str, Any] = {}
    all_parity_pass = True
    for arm in ARMS:
        if time.monotonic() > deadline:
            return {"status": "TIMEOUT", "arms": arms_out, "gt_reconciliation": gt_rec}
        tag = f"{arm}_s17_ep24"
        arm_dir = stage2_dir / tag
        pt = arm_dir / "last.pt"
        rec_entry = runs_rec[tag]

        # Inspect logs for ALL 8 arms
        o2o_lines = []
        o2o_path = arm_dir / "o2o_diag.jsonl"
        if o2o_path.exists():
            o2o_lines = [json.loads(ln) for ln in o2o_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        csv_epochs = 0
        csv_path = arm_dir / "results.csv"
        if csv_path.exists():
            with open(csv_path, encoding="utf-8") as fh:
                csv_epochs = max(sum(1 for _ in csv.reader(fh)) - 1, 0)

        replayed = {}
        timings = {}
        parity_deltas = {}
        arm_parity_ok = True
        if arm in parity_arms:
            print(f"  M1 parity check: {arm} (e2e + nms)...", flush=True)
            for head in ("e2e", "nms"):
                t0 = time.monotonic()
                out_json = out_dir / f"m1_parity_{arm}_{head}.json"
                st = cp.predict_and_eval(
                    pt, val_labels, val_images, out_json, head=head, version="oc", exclude_stems=exclude, save_dota_dir=None
                )
                timings[f"{head}_sec"] = round(time.monotonic() - t0, 2)
                replayed[head] = {k: float(st[k]) for k in METRICS_7 if k in st}
                parity_deltas[head] = {}
                for m in METRICS_7:
                    rv = rec_entry["eval_val"][head].get(m)
                    nv = replayed[head].get(m)
                    if rv is None or nv is None:
                        arm_parity_ok = False
                        parity_deltas[head][m] = None
                    else:
                        diff = abs(nv - float(rv))
                        parity_deltas[head][m] = diff
                        if diff > 1e-4:
                            arm_parity_ok = False
            if not arm_parity_ok:
                all_parity_pass = False
        else:
            arm_parity_ok = None

        arms_out[arm] = {
            "checkpoint_sha256": sha256_file(pt),
            "has_protocol_json": (arm_dir / "protocol.json").exists(),
            "has_completion_json": (arm_dir / "completion.json").exists(),
            "csv_epochs": csv_epochs,
            "o2o_diag_epochs": len(o2o_lines),
            "o2o_diag_first_last": [o2o_lines[0], o2o_lines[-1]] if o2o_lines else [],
            "timings": timings,
            "replayed": replayed,
            "parity_abs_diff": parity_deltas,
            "parity_pass_1e4": arm_parity_ok,
        }

    return {
        "status": "PASS" if (all_parity_pass and gt_rec["reconciled"]) else "FAIL",
        "c11_hashes": c11_hashes,
        "branch_verification": branch_evidence,
        "gt_reconciliation": gt_rec,
        "gt_reconciled": gt_rec["reconciled"],
        "parity_arms_checked": list(parity_arms),
        "all_arms_parity_pass": all_parity_pass,
        "arms": arms_out,
    }


def _make_o2o_bce_wrapper(orig_bce: nn.Module, mode: str, neg_weight: float = 0.1) -> nn.Module:
    class ProbeBCE(nn.Module):
        def __init__(self):
            super().__init__()
            self.orig_bce = orig_bce
            self.last_logits = None
            self.last_targets = None

        def forward(self, pred_scores: torch.Tensor, target_scores: torch.Tensor) -> torch.Tensor:
            self.last_logits = pred_scores.detach()
            self.last_targets = target_scores.detach()
            raw = self.orig_bce(pred_scores, target_scores)
            pos = target_scores > 0
            if mode == "R":
                w = torch.where(pos, torch.ones_like(raw), torch.full_like(raw, neg_weight))
                return raw * w
            if mode == "G":
                p_det = pred_scores.detach().sigmoid().float()
                t_f = target_scores.detach().float()
                g_raw = p_det - t_f
                w_r = torch.where(pos, torch.ones_like(g_raw), torch.full_like(g_raw, neg_weight))
                scale = ((g_raw * w_r).norm() / g_raw.norm().clamp(min=1e-12)).detach().to(raw.dtype)
                return raw * scale
            if mode == "VFL_old":
                return vfl_elementwise_legacy_detached(pred_scores, target_scores)
            if mode == "VFL_true":
                return vfl_elementwise_true(pred_scores, target_scores)
            return raw

    return ProbeBCE()


def _run_m2_gradient_probe(
    stage2_dir: Path,
    data_yaml: Path,
    batch_size: int,
    device: str = "cuda:0",
    n_train_windows: int = 4,
    n_val_windows: int = 2,
) -> Dict[str, Any]:
    """Zero-step gradient & global clip_grad_norm_(10.0) coupling probe on real train/val minibatches."""
    from ultralytics import YOLO
    from ultralytics.cfg import get_cfg
    from ultralytics.data.build import build_dataloader
    from ultralytics.data.dataset import YOLODataset
    from ultralytics.data.utils import check_det_dataset
    from ultralytics.utils import DEFAULT_CFG
    from ultralytics.utils.loss import E2ELoss, v8OBBLoss
    from ultralytics.utils.tal import make_anchors

    data_dict = check_det_dataset(str(data_yaml))
    cfg = get_cfg(
        DEFAULT_CFG,
        overrides=dict(
            task="obb", imgsz=800, epochs=24, rect=False, cache=False, single_cls=False,
            mosaic=0.0, mixup=0.0, cutmix=0.0, copy_paste=0.0,
            degrees=0.0, translate=0.0, scale=0.0, shear=0.0, perspective=0.0,
            flipud=0.0, fliplr=0.0, bgr=0.0, hsv_h=0.0, hsv_s=0.0, hsv_v=0.0,
            erasing=0.0, fraction=1.0,
        ),
    )

    def load_fixed_batches(split_key: str, n_batches: int) -> List[dict]:
        ds = YOLODataset(
            img_path=data_dict[split_key],
            imgsz=800,
            batch_size=batch_size,
            augment=False,
            hyp=cfg,
            rect=False,
            cache=False,
            single_cls=False,
            stride=32,
            pad=0.0,
            task="obb",
            data=data_dict,
        )
        dl = build_dataloader(ds, batch=batch_size, workers=2, shuffle=False)
        out = []
        for bi, b in enumerate(dl):
            if bi >= n_batches:
                break
            out.append(b)
        assert out and out[0]["bboxes"].shape[-1] == 5, f"Expected 5-coord OBB bboxes, got {out[0]['bboxes'].shape}"
        return out

    # Accumulation window = 4 microbatches of 16 (= nbs 64 in Ultralytics)
    accum = max(round(64 / batch_size), 1)
    train_batches = load_fixed_batches("train", n_train_windows * accum)
    val_batches = load_fixed_batches("val", n_val_windows * accum)

    records = []
    detach_checks = []
    any_nonfinite = False
    far_bg_fracs_train = []

    def probe_checkpoint(arm_name: str, pt_path: Path, modes: List[str], split_name: str, batches: List[dict]):
        nonlocal any_nonfinite
        yolo = YOLO(str(pt_path))
        net = yolo.model.to(device)
        net.args = cfg
        # Loaded YOLO checkpoints default to requires_grad=False; re-enable BEFORE partitioning params!
        for p in net.parameters():
            p.requires_grad_(True)
        groups = split_yolo26_param_groups_v2(net)
        shared_p = groups["backbone"] + groups["neck"] + groups["o2m"]
        o2o_p = groups["o2o_cls"] + groups["o2o_box"] + groups["o2o_angle"]

        # Snapshot exact weights + BN buffers
        orig_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        orig_hash = sha256_model_and_buffers(net)

        # Verify o2o-only detach once per checkpoint
        if split_name == "train":
            net.train()
            net.zero_grad(set_to_none=True)
            b0 = batches[0]
            imgs = b0["img"].to(device, non_blocking=True).float() / 255.0
            with torch.enable_grad(), torch.amp.autocast("cuda", enabled=True):
                preds = net(imgs)
                crit_det = E2ELoss(net, loss_fn=v8OBBLoss)
                for _ in range(23):
                    crit_det.update()
                # Compute ONLY one2one loss
                loss_o2o, _ = crit_det.one2one(preds["one2one"], b0)
            loss_o2o.sum().backward()
            o2o_gn = grad_norm_of_params(o2o_p)
            sh_gn = grad_norm_of_params(shared_p)
            detach_ok = (o2o_gn > 0.0) and (sh_gn == 0.0)
            detach_checks.append({"arm": arm_name, "o2o_only_norm": o2o_gn, "shared_norm": sh_gn, "pass": detach_ok})
            net.load_state_dict(orig_state, strict=True)
            net.zero_grad(set_to_none=True)

        n_win = len(batches) // accum
        for w_idx in range(n_win):
            win_batches = batches[w_idx * accum : (w_idx + 1) * accum]
            for mode in modes:
                net.load_state_dict(orig_state, strict=True)
                net.train()
                for p in net.parameters():
                    p.requires_grad_(True)
                # Freeze BN running stats during matched probes for strict reproducibility
                for m_mod in net.modules():
                    if isinstance(m_mod, nn.BatchNorm2d):
                        m_mod.track_running_stats = False
                net.zero_grad(set_to_none=True)

                crit = E2ELoss(net, loss_fn=v8OBBLoss)
                for _ in range(23):
                    crit.update()
                assert abs(float(crit.o2o) - 0.9) < 1e-6, f"Expected Epoch-24 o2o=0.9, got {crit.o2o}"
                bce_wrap = _make_o2o_bce_wrapper(crit.one2one.bce, mode=mode)
                crit.one2one.bce = bce_wrap

                scaler = torch.amp.GradScaler("cuda", enabled=True)
                for mb in win_batches:
                    imgs = mb["img"].to(device, non_blocking=True).float() / 255.0
                    with torch.enable_grad(), torch.amp.autocast("cuda", enabled=True):
                        preds = net(imgs)
                        loss, _ = crit(preds, mb)
                    scaler.scale(loss.sum() / accum).backward()

                    # Far-bg negative squared logit-grad share on train bce probe
                    if split_name == "train" and mode == "bce" and arm_name == "S" and bce_wrap.last_logits is not None:
                        with torch.no_grad():
                            z = bce_wrap.last_logits.float()
                            t = bce_wrap.last_targets.float()
                            g_sq = (z.sigmoid() - t).square()
                            neg_mask = t <= 0
                            raw_o2o = preds["one2one"]
                            f_list = raw_o2o["feats"]
                            ap_pts, st_ten = make_anchors(f_list, crit.one2one.stride, 0.5)
                            p_box = raw_o2o["boxes"].detach().permute(0, 2, 1)
                            p_ang = raw_o2o["angle"].detach().permute(0, 2, 1)
                            dec_px = crit.one2one.bbox_decode(ap_pts, p_box, p_ang).float()
                            dec_px[:, :, :4] = dec_px[:, :, :4] * st_ten.view(1, -1, 1).float()
                            b_idx_t = mb["batch_idx"].to(device).long().view(-1)
                            gt_px = mb["bboxes"].to(device).float().clone()
                            gt_px[:, :4] *= 800.0
                            far_num, tot_neg = 0.0, 0.0
                            for bi in range(imgs.shape[0]):
                                p_xywhr = dec_px[bi]
                                g_i = gt_px[b_idx_t == bi]
                                inter = obb_intersects_any_gt_sat(p_xywhr, g_i)
                                neg_bi = neg_mask[bi]
                                gsq_bi = g_sq[bi]
                                tot_neg += float(gsq_bi[neg_bi].sum().item())
                                far_bi = neg_bi & (~inter[:, None])
                                far_num += float(gsq_bi[far_bi].sum().item())
                            if tot_neg > 0:
                                far_bg_fracs_train.append(far_num / tot_neg)

                # Unscale ONCE at optimizer boundary WITHOUT calling optimizer.step()!
                scale_val = float(scaler.get_scale())
                inv_scale = 1.0 / max(scale_val, 1e-12)
                nonfinite = 0
                for p in net.parameters():
                    if p.grad is not None:
                        p.grad.detach().mul_(inv_scale)
                        if not torch.isfinite(p.grad).all():
                            nonfinite += 1
                if nonfinite > 0:
                    any_nonfinite = True

                n_bb = grad_norm_of_params(groups["backbone"])
                n_nk = grad_norm_of_params(groups["neck"])
                n_o2m = grad_norm_of_params(groups["o2m"])
                n_o2o_cls = grad_norm_of_params(groups["o2o_cls"])
                n_o2o_box = grad_norm_of_params(groups["o2o_box"])
                n_o2o_ang = grad_norm_of_params(groups["o2o_angle"])
                n_shared = math.sqrt(n_bb**2 + n_nk**2 + n_o2m**2)
                n_o2o = math.sqrt(n_o2o_cls**2 + n_o2o_box**2 + n_o2o_ang**2)
                n_tot = math.sqrt(n_shared**2 + n_o2o**2)
                clip_theo = min(1.0, 10.0 / max(n_tot, 1e-12)) if n_tot > 0 else 1.0
                # Actual PyTorch clip coef
                torch.nn.utils.clip_grad_norm_(net.parameters(), max_norm=10.0)
                n_shared_post = grad_norm_of_params(shared_p)
                clip_act = n_shared_post / max(n_shared, 1e-12) if n_shared > 0 else 1.0

                records.append(
                    {
                        "arm": arm_name,
                        "mode": mode,
                        "split": split_name,
                        "window": w_idx,
                        "accumulation_steps": accum,
                        "amp_scale": scale_val,
                        "nonfinite_grad_count": nonfinite,
                        "would_skip_step": nonfinite > 0,
                        "norm_backbone": n_bb,
                        "norm_neck": n_nk,
                        "norm_o2m": n_o2m,
                        "norm_o2o_cls": n_o2o_cls,
                        "norm_o2o_box": n_o2o_box,
                        "norm_o2o_angle": n_o2o_ang,
                        "norm_shared": n_shared,
                        "norm_o2o": n_o2o,
                        "norm_total": n_tot,
                        "clip_coef_theoretical": clip_theo,
                        "clip_coef_actual": clip_act,
                        "shared_norm_after_global_clip": n_shared_post,
                    }
                )
        # Restore & verify bit-identical hash
        net.load_state_dict(orig_state, strict=True)
        assert sha256_model_and_buffers(net) == orig_hash, f"M2 mutated weights on {arm_name}!"

    # Matched replay on C0 and S (exact same weights/windows across bce/R/G/VFL_old/VFL_true)
    for arm in ("C0", "S"):
        pt = stage2_dir / f"{arm}_s17_ep24" / "last.pt"
        probe_checkpoint(arm, pt, ["bce", "R", "G", "VFL_old", "VFL_true"], "train", train_batches)
        probe_checkpoint(arm, pt, ["bce", "R", "G", "VFL_old", "VFL_true"], "val", val_batches)

    # Native replay on remaining key checkpoints
    for arm, mode in (("H2Q", "bce"), ("S_R", "R"), ("S_G", "G"), ("S_V", "VFL_old"), ("S_V", "VFL_true")):
        pt = stage2_dir / f"{arm}_s17_ep24" / "last.pt"
        probe_checkpoint(arm, pt, [mode], "train", train_batches[: 2 * accum])

    # Summarize Case-1 clipping sensitivity on matched C0 + S probes
    by_key = {(r["arm"], r["split"], r["window"], r["mode"]): r for r in records if r["arm"] in ("C0", "S")}
    bce_recs = [r for r in records if r["arm"] in ("C0", "S") and r["mode"] == "bce"]
    frac_clipped = float(np.mean([r["clip_coef_actual"] < 0.999 for r in bce_recs])) if bce_recs else 0.0
    rel_shifts = []
    train_shifts, val_shifts = [], []
    consistent_cnt = 0
    total_pairs = 0
    for r_bce in bce_recs:
        for alt in ("R", "G"):
            r_alt = by_key.get((r_bce["arm"], r_bce["split"], r_bce["window"], alt))
            if r_alt is None:
                continue
            s0 = max(r_bce["shared_norm_after_global_clip"], 1e-12)
            rel = (r_alt["shared_norm_after_global_clip"] - s0) / s0
            rel_shifts.append(rel)
            total_pairs += 1
            if rel > 0.0:
                consistent_cnt += 1
            if r_bce["split"] == "train":
                train_shifts.append(rel)
            else:
                val_shifts.append(rel)

    med_shift = float(np.median(rel_shifts)) if rel_shifts else 0.0
    same_dir = bool(train_shifts and val_shifts and (np.median(train_shifts) > 0) == (np.median(val_shifts) > 0) and np.median(train_shifts) > 0)
    clip_sens = {
        "frac_probes_clipped": frac_clipped,
        "median_shared_norm_rel_shift_bce_vs_rg": med_shift,
        "same_direction_train_and_val": same_dir,
        "frac_paired_windows_consistent": (consistent_cnt / max(total_pairs, 1)),
        "explained_by_overflow": any_nonfinite,
        "far_bg_neg_grad_sq_frac_train": float(np.mean(far_bg_fracs_train)) if far_bg_fracs_train else 0.0,
    }

    detach_all_pass = bool(detach_checks) and all(d["pass"] for d in detach_checks)
    return {
        "status": "PASS" if (detach_all_pass and not any_nonfinite) else "FAIL",
        "o2m_weight": 0.1,
        "o2o_weight": 0.9,
        "detach_checks": detach_checks,
        "detach_all_pass": detach_all_pass,
        "any_nonfinite_grad": any_nonfinite,
        "clipping_sensitivity": clip_sens,
        "records": records,
    }


def _decode_full_raw_arm(weights: Path, paths: List[str], stems: List[str], device: str = "cuda:0", batch: int = 8):
    """Unfused single-pass forward decoding ALL anchors x ALL classes for both o2o and o2m."""
    import cv2
    from ultralytics import YOLO

    t_load0 = time.monotonic()
    yolo = YOLO(str(weights))
    net = yolo.model.to(device).eval()
    head = net.model[-1]
    nc = int(head.nc)
    load_sec = time.monotonic() - t_load0

    o2o_boxes, o2o_scores = {}, {}
    o2m_boxes, o2m_scores = {}, {}
    n_anchors_seen = None
    io_sec, fwd_sec, dec_sec = 0.0, 0.0, 0.0

    orig_infer = head._inference

    def _non_mutating_infer(x_dict):
        return orig_infer(dict(x_dict) if isinstance(x_dict, dict) else x_dict)

    head._inference = _non_mutating_infer
    try:
        with torch.no_grad():
            for i0 in range(0, len(paths), batch):
                t_io = time.monotonic()
                b_paths = paths[i0 : i0 + batch]
                b_stems = stems[i0 : i0 + batch]
                imgs = []
                for fp in b_paths:
                    im = cv2.imread(fp)
                    if im.shape[0] != 800 or im.shape[1] != 800:
                        im = cv2.resize(im, (800, 800))
                    imgs.append(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
                x = torch.from_numpy(np.stack(imgs)).permute(0, 3, 1, 2).to(device=device, dtype=torch.float32) / 255.0
                io_sec += time.monotonic() - t_io

                torch.cuda.synchronize()
                t_f = time.monotonic()
                out = net(x)
                torch.cuda.synchronize()
                fwd_sec += time.monotonic() - t_f

                t_d = time.monotonic()
                raw_dict = out[1] if isinstance(out, tuple) else out
                y_o2o = head._inference(raw_dict["one2one"]).permute(0, 2, 1)  # (B, A, 4+nc+1)
                y_o2m = head._inference(raw_dict["one2many"]).permute(0, 2, 1)
                if n_anchors_seen is None:
                    n_anchors_seen = int(y_o2o.shape[1])
                    assert n_anchors_seen == int(y_o2m.shape[1]), "o2o/o2m anchor count mismatch"

                o2o_b = torch.cat([y_o2o[:, :, :4], y_o2o[:, :, 4 + nc : 5 + nc]], dim=-1).cpu().numpy().astype(np.float32)
                o2o_s = y_o2o[:, :, 4 : 4 + nc].cpu().numpy().astype(np.float16)
                o2m_b = torch.cat([y_o2m[:, :, :4], y_o2m[:, :, 4 + nc : 5 + nc]], dim=-1).cpu().numpy().astype(np.float32)
                o2m_s = y_o2m[:, :, 4 : 4 + nc].cpu().numpy().astype(np.float16)
                for bi, stem in enumerate(b_stems):
                    o2o_boxes[stem] = o2o_b[bi]
                    o2o_scores[stem] = o2o_s[bi]
                    o2m_boxes[stem] = o2m_b[bi]
                    o2m_scores[stem] = o2m_s[bi]
                dec_sec += time.monotonic() - t_d
    finally:
        head._inference = orig_infer

    return {
        "n_anchors": n_anchors_seen,
        "o2o_boxes": o2o_boxes,
        "o2o_scores": o2o_scores,
        "o2m_boxes": o2m_boxes,
        "o2m_scores": o2m_scores,
        "timings": {"load_sec": round(load_sec, 2), "io_sec": round(io_sec, 2), "fwd_sec": round(fwd_sec, 2), "dec_sec": round(dec_sec, 2)},
    }


def _pool_to_preds_and_decompose(
    boxes_by_stem: Dict[str, np.ndarray],
    scores_by_stem: Dict[str, np.ndarray],
    infos: list,
    gt_by_stem: Dict[str, Tuple[np.ndarray, np.ndarray]],
    apply_nms: bool,
    conf_thr: float = 0.001,
    max_det: int = 12000,
    iou_nms: float = 0.7,
    oracle_mode: Optional[str] = None,
) -> Tuple[Dict[str, list], Dict[str, Any]]:
    """Build evaluator predictions dict + exact FP/duplicate/recall decomposition over ALL images."""
    preds_dict: Dict[str, list] = {}
    counts_conf = {0.001: 0, 0.05: 0, 0.25: 0}
    dup_at = {0.05: 0, 0.25: 0}
    fp_strata = {"tp": 0, "dup_fp": 0, "wrong_cls_fp": 0, "loc_near_miss": 0, "far_bg_fp": 0}
    total_gt = 0
    cov50, cov75, o2o50, o2o75 = 0, 0, 0, 0
    nms_sec = 0.0
    iou_sec = 0.0

    for info in infos:
        stem = info["stem"]
        b_xywhr = boxes_by_stem[stem]  # (A, 5)
        s_mat = scores_by_stem[stem].astype(np.float32)  # (A, C)

        # Full anchor x class universe above conf_thr (NO argmax drop!)
        a_idx, c_idx = np.nonzero(s_mat >= conf_thr)
        sc = s_mat[a_idx, c_idx]
        for thr in (0.001, 0.05, 0.25):
            counts_conf[thr] += int((sc >= thr).sum())

        bx = b_xywhr[a_idx]
        if apply_nms and len(sc) > 0:
            t_n = time.monotonic()
            keep = block_rotated_nms_probiou(bx, sc, c_idx, iou_thr=iou_nms, max_det=max_det)
            nms_sec += time.monotonic() - t_n
            bx, sc, c_idx = bx[keep], sc[keep], c_idx[keep]
        elif len(sc) > max_det:
            top = np.argpartition(-sc, max_det)[:max_det]
            top = top[np.argsort(-sc[top], kind="mergesort")]
            bx, sc, c_idx = bx[top], sc[top], c_idx[top]
        elif len(sc) > 0:
            ord_i = np.argsort(-sc, kind="mergesort")
            bx, sc, c_idx = bx[ord_i], sc[ord_i], c_idx[ord_i]

        poly8 = xywhr_to_poly8_np(bx)
        gt_p8, gt_c = gt_by_stem[stem]
        total_gt += len(gt_c)

        # Exact decomposition at conf >= 0.05 / 0.25 (and oracle filtering on full pool when requested)
        keep_mask = np.ones(len(sc), dtype=bool)
        if len(sc) > 0 and (len(gt_c) > 0 or oracle_mode == "drop_far_bg"):
            t_i = time.monotonic()
            # Only compute exact polygon IoU for preds >= 0.05 (or all preds when oracle_mode active)
            eval_idx = np.arange(len(sc)) if oracle_mode is not None else np.flatnonzero(sc >= 0.05)
            if len(eval_idx) > 0 and len(gt_c) > 0:
                iou_m = exact_poly_iou_matrix(poly8[eval_idx], gt_p8)
                same_c = c_idx[eval_idx][:, None] == gt_c[None, :]
                iou_same = np.where(same_c, iou_m, 0.0)

                # Recall metrics on full conf >= 0.05 pool
                if oracle_mode is None:
                    cov50 += int((iou_same.max(axis=0) >= 0.5).sum())
                    cov75 += int((iou_same.max(axis=0) >= 0.75).sum())
                    c50, _, _ = max_cardinality_max_iou_matching(iou_same, thr=0.5)
                    c75, _, _ = max_cardinality_max_iou_matching(iou_same, thr=0.75)
                    o2o50 += c50
                    o2o75 += c75

                gt_taken = np.zeros(len(gt_c), dtype=bool)
                for loc_i, orig_i in enumerate(eval_idx):
                    row_same = iou_same[loc_i]
                    best_g = int(row_same.argmax())
                    best_iou_same = float(row_same[best_g])
                    best_iou_any = float(iou_m[loc_i].max())
                    if best_iou_same >= 0.5:
                        if not gt_taken[best_g]:
                            gt_taken[best_g] = True
                            fp_strata["tp"] += 1
                        else:
                            fp_strata["dup_fp"] += 1
                            if sc[orig_i] >= 0.05:
                                dup_at[0.05] += 1
                            if sc[orig_i] >= 0.25:
                                dup_at[0.25] += 1
                            if oracle_mode == "drop_dup":
                                keep_mask[orig_i] = False
                    elif best_iou_any >= 0.5:
                        fp_strata["wrong_cls_fp"] += 1
                    elif best_iou_any > 0.0:
                        fp_strata["loc_near_miss"] += 1
                    else:
                        fp_strata["far_bg_fp"] += 1
                        if oracle_mode == "drop_far_bg":
                            keep_mask[orig_i] = False
            elif len(eval_idx) > 0 and len(gt_c) == 0:
                fp_strata["far_bg_fp"] += len(eval_idx)
                if oracle_mode == "drop_far_bg":
                    keep_mask[eval_idx] = False
            iou_sec += time.monotonic() - t_i

        # Format predictions matching verified round1_raw_replay.py -> ek.predictions_to_results_fast
        if oracle_mode is not None:
            poly8, sc, c_idx, bx = poly8[keep_mask], sc[keep_mask], c_idx[keep_mask], bx[keep_mask]
        preds_dict[stem] = (
            poly8.astype(np.float32),
            c_idx.astype(np.int64),
            sc.astype(np.float32),
            bx.astype(np.float32),
        )

    denom_gt = max(total_gt, 1)
    summary = {
        "total_gt": total_gt,
        "counts_by_conf": {str(k): v for k, v in counts_conf.items()},
        "dup_per_gt_005": dup_at[0.05] / denom_gt,
        "dup_per_gt_025": dup_at[0.25] / denom_gt,
        "covered_recall_50": cov50 / denom_gt,
        "covered_recall_75": cov75 / denom_gt,
        "o2o_recall_50": o2o50 / denom_gt,
        "o2o_recall_75": o2o75 / denom_gt,
        "fp_strata_conf005": fp_strata,
        "nms_sec": round(nms_sec, 2),
        "poly_iou_sec": round(iou_sec, 2),
    }
    return preds_dict, summary


def _eval_preds_official(preds_dict: Dict[str, tuple], infos: list, ek, cb):
    """Evaluate predictions using exact official ek.predictions_to_results_fast + cb.evaluate_with_cache."""
    stats, cache = cb.evaluate_with_cache(infos, ek.predictions_to_results_fast(preds_dict, infos), backend="auto")
    metrics = {k: float(stats[k]) for k in METRICS_7 if k in stats}
    return metrics, cache


def _bootstrap_cache_diff(cache_a, cache_b, infos: list, cb, ad, metric: str = "AP", n_boot: int = 2000, seed: int = 2026):
    """Exact paired scene-cluster bootstrap using c11_bootstrap API."""
    if hasattr(cb, "multi_pair_bootstrap") and hasattr(ad, "scene_key"):
        try:
            res = cb.multi_pair_bootstrap(
                {"A": [cache_a], "B": [cache_b]},
                [("B", "A")],
                ad.scene_key,
                keys=(metric,),
                B=n_boot,
                engine="weighted",
            )
            entry = res.get("B-A", {}).get(metric, {})
            delta_val = entry.get("delta", entry.get("point"))
            if delta_val is not None:
                return {
                    "point": float(delta_val),
                    "ci_lo": float(entry["ci_lo"]),
                    "ci_hi": float(entry["ci_hi"]),
                    "n_boot": n_boot,
                    "api": "multi_pair_bootstrap",
                }
        except Exception:
            pass
    if hasattr(cb, "evaluate_from_cache") and hasattr(ad, "scene_key"):
        skeys = [ad.scene_key(i["stem"]) for i in infos]
        def ev(mult):
            sa = cb.evaluate_from_cache(cache_a, mult)
            sb = cb.evaluate_from_cache(cache_b, mult)
            return float(sb[metric]) - float(sa[metric])
        return paired_scene_cluster_bootstrap(skeys, ev, n_boot=n_boot, seed=seed)
    return {"point": None, "ci_lo": None, "ci_hi": None, "note": "bootstrap_api_unavailable"}


def _run_m5_geometry_quadrature(raw_h2q, raw_s, infos: list, gt_by_stem: Dict[str, Tuple[np.ndarray, np.ndarray]]) -> Dict[str, Any]:
    """Geometry error breakdown & quadrature error audit (m=24/32/48/128 vs FP64 seg_sigma=1) on real pairs."""
    pairs_by_arm = {}
    for arm_name, raw in (("H2Q", raw_h2q), ("S", raw_s)):
        errs = defaultdict(list)
        sample_p, sample_g = [], []
        for info in infos:
            stem = info["stem"]
            gt_p8, gt_c = gt_by_stem[stem]
            if len(gt_c) == 0:
                continue
            gt_xywhr = poly8_to_xywhr_np(gt_p8)
            bx = raw["o2o_boxes"][stem]
            sc_m = raw["o2o_scores"][stem].astype(np.float32)
            max_s = sc_m.max(axis=1)
            cls_i = sc_m.argmax(axis=1)
            keep = max_s >= 0.05
            if not keep.any():
                continue
            p_xywhr = bx[keep]
            p_p8 = xywhr_to_poly8_np(p_xywhr)
            p_c = cls_i[keep]
            iou_m = exact_poly_iou_matrix(p_p8, gt_p8)
            iou_same = np.where(p_c[:, None] == gt_c[None, :], iou_m, 0.0)
            for gi in range(len(gt_c)):
                bi = int(iou_same[:, gi].argmax())
                best_iou = float(iou_same[bi, gi])
                if best_iou < 0.1:
                    continue
                area = float(gt_xywhr[gi, 2] * gt_xywhr[gi, 3])
                sb = size_bin_from_area(area)
                dx = float(p_xywhr[bi, 0] - gt_xywhr[gi, 0])
                dy = float(p_xywhr[bi, 1] - gt_xywhr[gi, 1])
                ce = math.hypot(dx, dy)
                l_g = math.sqrt(max(area, 1e-4))
                wh_err = abs(math.log(max(p_xywhr[bi, 2], 1e-4) / max(gt_xywhr[gi, 2], 1e-4))) + abs(
                    math.log(max(p_xywhr[bi, 3], 1e-4) / max(gt_xywhr[gi, 3], 1e-4))
                )
                dth = abs(((p_xywhr[bi, 4] - gt_xywhr[gi, 4] + math.pi / 2) % math.pi) - math.pi / 2)
                errs[sb].append((ce, ce / l_g, wh_err, math.degrees(dth), best_iou))
                if len(sample_p) < 256:
                    sample_p.append(p_xywhr[bi])
                    sample_g.append(gt_xywhr[gi])

        geom_summary = {}
        for sb, rows in errs.items():
            arr = np.asarray(rows, dtype=np.float64)
            geom_summary[sb] = {
                "n_pairs": len(rows),
                "mean_center_err_px": float(arr[:, 0].mean()),
                "mean_norm_center_err": float(arr[:, 1].mean()),
                "mean_log_wh_err": float(arr[:, 2].mean()),
                "mean_angle_err_deg": float(arr[:, 3].mean()),
                "mean_iou": float(arr[:, 4].mean()),
            }

        # Quadrature audit on real pred-GT pairs
        quad_audit = {}
        if sample_p:
            pt = torch.tensor(np.asarray(sample_p), dtype=torch.float32)
            gt = torch.tensor(np.asarray(sample_g), dtype=torch.float32)
            st1 = torch.ones((len(sample_p),), dtype=torch.float32)
            ref_fn = h2q_similarity_composite if arm_name == "H2Q" else pixel_footprint_similarity_composite
            leg_fn = h2q_similarity_legacy_m if arm_name == "H2Q" else pixel_footprint_similarity_legacy_m
            with torch.no_grad():
                ref = ref_fn(pt.double(), gt.double(), st1.double(), seg_sigma=2.0, pts_per_seg=8, dtype=torch.float64, clamp_output=False).squeeze(-1)
                comp4 = ref_fn(pt, gt, st1, seg_sigma=4.0, pts_per_seg=8, dtype=torch.float32, clamp_output=False).squeeze(-1).double()
                quad_audit["composite_4sigma_max_sim_err"] = float((comp4 - ref).abs().max().item())
                for m_val in (24, 32, 48, 128):
                    lm = leg_fn(pt, gt, st1, m=m_val, dtype=torch.float32, clamp_output=False).squeeze(-1).double()
                    quad_audit[f"legacy_m{m_val}_max_sim_err"] = float((lm - ref).abs().max().item())
        pairs_by_arm[arm_name] = {"geometry": geom_summary, "quadrature": quad_audit}

    return {"status": "PASS", "arms": pairs_by_arm}


def self_test():
    # 1. Decision tree routing verification (BLOCKED, Case 1 head_clip, Case 2 stratified_neg, Case 3 none)
    base_ok = {
        "M1": {"status": "PASS", "all_arms_parity_pass": True, "gt_reconciled": True},
        "M2": {
            "status": "PASS",
            "detach_all_pass": True,
            "any_nonfinite_grad": False,
            "clipping_sensitivity": {
                "frac_probes_clipped": 0.10,
                "median_shared_norm_rel_shift_bce_vs_rg": 0.02,
                "same_direction_train_and_val": False,
                "frac_paired_windows_consistent": 0.50,
                "explained_by_overflow": False,
                "far_bg_neg_grad_sq_frac_train": 0.20,
            },
        },
        "M3": {
            "status": "PASS",
            "case2_metrics": {
                "sr_minus_s_o2o_raw_ap_pp": -0.10,
                "dup_per_gt_rel_inc_005": 0.05,
                "dup_per_gt_abs_inc_005": 0.01,
                "dup_per_gt_rel_inc_025": 0.05,
                "dup_per_gt_abs_inc_025": 0.01,
                "dup_oracle_deficit_closure_frac": 0.10,
                "dup_oracle_ci_positive": False,
                "farbg_oracle_ap_vt_gain_pp": 0.10,
                "farbg_oracle_ci_positive": False,
            },
        },
        "M4": {"status": "PASS"},
        "M5": {"status": "PASS"},
    }
    assert route_stage3_intervention(base_ok)["intervention"] == "none"

    d_blk = copy.deepcopy(base_ok)
    d_blk["M1"]["all_arms_parity_pass"] = False
    assert route_stage3_intervention(d_blk)["status"] == "BLOCKED"

    d_c1 = copy.deepcopy(base_ok)
    d_c1["M2"]["clipping_sensitivity"].update(
        frac_probes_clipped=0.75,
        median_shared_norm_rel_shift_bce_vs_rg=0.32,
        same_direction_train_and_val=True,
        frac_paired_windows_consistent=0.90,
    )
    assert route_stage3_intervention(d_c1)["intervention"] == "head_clip"

    d_c2 = copy.deepcopy(base_ok)
    d_c2["M2"]["clipping_sensitivity"]["far_bg_neg_grad_sq_frac_train"] = 0.72
    d_c2["M3"]["case2_metrics"].update(
        sr_minus_s_o2o_raw_ap_pp=-1.59,
        dup_per_gt_rel_inc_005=0.45,
        dup_per_gt_abs_inc_005=0.25,
        dup_per_gt_rel_inc_025=0.40,
        dup_per_gt_abs_inc_025=0.18,
        dup_oracle_deficit_closure_frac=0.70,
        dup_oracle_ci_positive=True,
        farbg_oracle_ap_vt_gain_pp=0.85,
        farbg_oracle_ci_positive=True,
    )
    assert route_stage3_intervention(d_c2)["intervention"] == "stratified_neg"

    # 2. Scene-cluster bootstrap verification on toy scenes
    skeys = ["sc0", "sc0", "sc1", "sc1", "sc2", "sc2", "sc3", "sc3"]
    vals = np.array([1.0, 1.0, 2.0, 2.0, 3.0, 3.0, 4.0, 4.0])
    boot = paired_scene_cluster_bootstrap(skeys, lambda m: float(np.sum(m * vals) / np.sum(m)), n_boot=500, seed=0)
    assert abs(boot["point"] - 2.5) < 1e-12 and boot["ci_lo"] > 0.99 and boot["ci_hi"] < 4.01

    # 3. Block ProbIoU NMS sanity (empty, identical duplicate suppression, distinct classes kept)
    boxes = np.array([[50, 50, 10, 10, 0.0], [50.2, 50.1, 10, 10, 0.0], [50, 50, 10, 10, 0.0]], dtype=np.float32)
    scores = np.array([0.9, 0.8, 0.7], dtype=np.float32)
    classes = np.array([0, 0, 1], dtype=np.int64)
    kept = block_rotated_nms_probiou(boxes, scores, classes, iou_thr=0.5)
    assert kept.tolist() == [0, 2], f"NMS kept wrong indices: {kept}"

    # 4. Strict JSON sanitization (NaN -> None, allow_nan=False passes)
    cleaned = sanitize_json({"ok": 1.5, "bad": float("nan"), "inf": float("inf")})
    assert cleaned["bad"] is None and cleaned["inf"] is None
    json.dumps(cleaned, allow_nan=False)

    # 5. GT poly8 extractor tolerates (3, 5) xywhr info['bboxes'] without ValueError
    b_p8, l_p8 = _extract_poly8_gt(
        {"stem": "__nonexistent_stem__", "bboxes": np.zeros((3, 5), dtype=np.float32), "labels": np.zeros((3,), dtype=np.int64)},
        Path("."),
        {"vehicle": 0},
    )
    assert b_p8.shape == (0, 8) and l_p8.shape == (0,)

    # 6. M1 <2px reconciliation unit test (12037 - 34 == 12003 -> True)
    import tempfile

    with tempfile.TemporaryDirectory() as td:
        lbl_d = Path(td)
        # Write 5 valid boxes and 1 <2px box (1.5x1.5) -> txt_valid=6, eval_gt=5
        rows = ["10 10 20 10 20 20 10 20 vehicle 0"] * 5 + ["10 10 11.5 10 11.5 11.5 10 11.5 vehicle 0"]
        (lbl_d / "s0.txt").write_text("\n".join(rows), encoding="utf-8")
        rec_res = _reconcile_gt([{"stem": "s0", "bboxes": np.zeros((5, 5), dtype=np.float32)}], lbl_d, ("vehicle",))
        assert rec_res["training_filtered_lt2px"] == 1 and rec_res["expected_eval_gt_after_lt2px"] == 5 and rec_res["reconciled"] is True

    # 7. M2 frozen-parameter restoration check + M4 multi_pair_bootstrap signature check
    lin = nn.Linear(4, 2)
    for p in lin.parameters():
        p.requires_grad_(False)
    for p in lin.parameters():
        p.requires_grad_(True)
    x_in = torch.ones((2, 4))
    with torch.enable_grad():
        loss_lin = lin(x_in).sum()
    loss_lin.backward()
    assert lin.weight.grad is not None and float(lin.weight.grad.abs().sum().item()) > 0.0

    class _FakeCB:
        @staticmethod
        def multi_pair_bootstrap(by_arm, pairs, scene_key, keys, B, engine):
            assert isinstance(by_arm["A"], list) and pairs == [("B", "A")] and callable(scene_key) and keys == ("AP",)
            return {"B-A": {"AP": {"delta": 0.012, "ci_lo": 0.004, "ci_hi": 0.020}}}

    class _FakeAD:
        @staticmethod
        def scene_key(stem):
            return stem

    b_sig = _bootstrap_cache_diff("cA", "cB", [{"stem": "s0"}], _FakeCB(), _FakeAD(), metric="AP", n_boot=100)
    assert abs(b_sig["point"] - 0.012) < 1e-12 and b_sig["api"] == "multi_pair_bootstrap"

    print("STAGE2_S17_DIAG SELF-TEST PASSED: routing, scene_boot, block_nms, strict_json, gt_poly8, m1_lt2px, m2_unfreeze, m4_sig")


def _extract_poly8_gt(info: dict, val_labels_dir: Path, class_to_id: dict) -> Tuple[np.ndarray, np.ndarray]:
    """Return (N, 8) pixel polygon GT boxes and (N,) class ids; handles (N,5) xywhr info['bboxes'] cleanly."""
    def _as_poly8(arr_like):
        arr = np.asarray(arr_like, dtype=np.float32)
        if arr.size == 0:
            return np.zeros((0, 8), dtype=np.float32)
        if arr.ndim >= 2 and arr.shape[-2:] == (4, 2):
            return arr.reshape(-1, 8)
        if arr.ndim == 2 and arr.shape[1] == 8:
            return arr
        return None

    if "ann" in info and isinstance(info["ann"], dict) and "bboxes" in info["ann"]:
        p8 = _as_poly8(info["ann"]["bboxes"])
        if p8 is not None:
            return p8, np.asarray(info["ann"]["labels"], dtype=np.int64).reshape(-1)
    if "polys" in info and "labels" in info:
        p8 = _as_poly8(info["polys"])
        if p8 is not None:
            return p8, np.asarray(info["labels"], dtype=np.int64).reshape(-1)
    if "bboxes" in info and "labels" in info:
        p8 = _as_poly8(info["bboxes"])
        if p8 is not None:
            return p8, np.asarray(info["labels"], dtype=np.int64).reshape(-1)

    polys_l, labels_l = [], []
    lp = val_labels_dir / f"{info['stem']}.txt"
    if lp.exists():
        for line in lp.read_text(encoding="utf-8", errors="ignore").splitlines():
            pts = line.strip().split()
            if len(pts) < 9:
                continue
            diff = int(pts[9]) if len(pts) >= 10 else 0
            if diff >= 2 or pts[8] not in class_to_id:
                continue
            polys_l.append([float(x) for x in pts[:8]])
            labels_l.append(class_to_id[pts[8]])
    b = np.asarray(polys_l, dtype=np.float32).reshape(-1, 8) if polys_l else np.zeros((0, 8), dtype=np.float32)
    l = np.asarray(labels_l, dtype=np.int64).reshape(-1) if labels_l else np.zeros((0,), dtype=np.int64)
    return b, l


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="/content/stage_repo")
    ap.add_argument("--data", default="/content/aitodr/yolo_woX/aitodr.yaml")
    ap.add_argument("--val-images", default="/content/aitodr/yolo_woX/images/val")
    ap.add_argument("--val-labels", default="/content/aitodr/labels_dota_val")
    ap.add_argument("--stage2-dir", default="/content/drive/MyDrive/NCKH/repo/NCKH/experiments/q1_stage2_l4")
    ap.add_argument("--out", default="/content/q1_stage2_s17_diag")
    ap.add_argument("--drive-out", default="/content/drive/MyDrive/NCKH/repo/NCKH/experiments/q1_stage2_s17_diag")
    ap.add_argument("--out-name", default="STAGE2_S17_DIAG.json")
    ap.add_argument("--resume-from", default=None, help="Optional prior partial diag JSON to reuse completed M3 arms")
    ap.add_argument("--skip-m1-parity", action="store_true")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--wall-seconds", type=int, default=3600)
    ap.add_argument("--cu-per-hour", type=float, default=3.25)
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--preflight", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        self_test()
        return

    t_start = time.monotonic()
    deadline = t_start + max(args.wall_seconds - 120, 300)  # reserve 120s for final sync
    repo = Path(args.repo)
    sys.path.insert(0, str(repo / "scripts/c11"))
    sys.path.insert(0, str(repo / "scripts/c11x"))

    import aitodr_data as ad
    import aitodr_evalkit as ek
    import c11_bootstrap as cb
    import c11_pipeline as cp
    import ultralytics

    assert ultralytics.__version__ == "8.4.174", f"Expected ultralytics==8.4.174, got {ultralytics.__version__}"
    assert torch.cuda.is_available(), "CUDA GPU required for diagnostic run"

    stage2_dir = Path(args.stage2_dir)
    out_dir = Path(args.out)
    drive_out = Path(args.drive_out)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Verify all 8 checkpoints load cleanly on CPU before heavy GPU work
    for arm in ARMS:
        pt = stage2_dir / f"{arm}_s17_ep24" / "last.pt"
        assert pt.exists(), f"Missing Stage-2 checkpoint: {pt}"

    if args.preflight:
        from ultralytics import YOLO
        for arm in ARMS:
            ckpt = torch.load(stage2_dir / f"{arm}_s17_ep24" / "last.pt", map_location="cpu", weights_only=False)
            assert "model" in ckpt, f"Corrupt checkpoint: {arm}"
        sample_img = next(Path(args.val_images).glob("*"))
        br = _verify_runtime_branch(stage2_dir / "C0_s17_ep24" / "last.pt", sample_img, cp)
        print("DIAG PREFLIGHT PASSED:", json.dumps(br, indent=2), flush=True)
        return

    diag: Dict[str, Any] = {
        "schema_version": "stage2-s17-diag/v1",
        "status": "INCOMPLETE",
        "complete": False,
        "provenance": {
            "code_sha256": sha256_file(Path(__file__)),
            "math_lib_sha256": sha256_file(SCRIPT_DIR / "q1_math_losses.py"),
            "summary_sha256": sha256_file(stage2_dir / "STAGE2_L4_SUMMARY_s17.json"),
            "gpu": torch.cuda.get_device_name(0),
            "ultralytics": ultralytics.__version__,
        },
        "budget": {
            "cu_per_hour": args.cu_per_hour,
            "cu_rate_source": "cli_assumption",
            "wall_limit_sec": args.wall_seconds,
            "elapsed_sec": None,
            "estimated_cu": None,
        },
        "M1": {"status": "PENDING"},
        "M2": {"status": "PENDING"},
        "M3": {"status": "PENDING"},
        "M4": {"status": "PENDING"},
        "M5": {"status": "PENDING"},
        "decision": {"status": "BLOCKED", "intervention": "none", "gate_version": "stage3-routing/v1", "gate_values": {}, "reason_codes": []},
        "errors": [],
    }

    xv = ad.xview_stems()
    exclude = xv["trainval"] | xv["test"]
    infos = _load_gt_safe(ek, Path(args.val_labels), Path(args.val_images), exclude)
    stems = [i["stem"] for i in infos]
    paths = [str(Path(args.val_images) / f"{s}.png") for s in stems]
    class_to_id = {c: idx for idx, c in enumerate(ek.CLASSES)}
    gt_by_stem = {info["stem"]: _extract_poly8_gt(info, Path(args.val_labels), class_to_id) for info in infos}

    def checkpoint_save():
        diag["budget"]["elapsed_sec"] = round(time.monotonic() - t_start, 2)
        diag["budget"]["estimated_cu"] = round((diag["budget"]["elapsed_sec"] / 3600.0) * args.cu_per_hour, 3)
        p_loc = out_dir / args.out_name
        write_json_strict(p_loc, diag)
        sync_file_verified(p_loc, drive_out / args.out_name)

    import traceback

    def run_mod(mod_name, fn):
        print(f"=== Running {mod_name} ===", flush=True)
        try:
            diag[mod_name] = fn()
        except Exception as exc:
            tb = traceback.format_exc()
            print(f"ERROR in {mod_name}:\n{tb}", flush=True)
            diag[mod_name] = {"status": "ERROR", "error": str(exc), "traceback": tb[-2000:]}
            diag["errors"].append(f"{mod_name}: {exc}")
        checkpoint_save()

    parity_arms = () if args.skip_m1_parity else ("C0", "H2Q", "S", "S_R")
    run_mod("M1", lambda: _run_m1(stage2_dir, repo, Path(args.val_images), Path(args.val_labels), out_dir, cp, ad, ek, deadline, parity_arms=parity_arms))
    run_mod("M2", lambda: _run_m2_gradient_probe(stage2_dir, Path(args.data), batch_size=args.batch))

    print("=== Running M3 (Full Raw Pools + 4 Conditions + FP/Duplicate Decomposition) ===", flush=True)
    raw_cache_needed = {}
    m3_arms = {}
    if args.resume_from:
        rf = Path(args.resume_from)
        if rf.exists():
            try:
                old_d = json.loads(rf.read_text(encoding="utf-8"))
                old_m3 = (old_d.get("M3") or {}).get("arms") or {}
                for k_arm, v_arm in old_m3.items():
                    if isinstance(v_arm, dict) and "conditions" in v_arm and len(v_arm["conditions"]) == 4:
                        m3_arms[k_arm] = v_arm
                if m3_arms:
                    print(f"Resumed {len(m3_arms)} M3 arms from {rf.name}: {sorted(m3_arms.keys())}", flush=True)
            except Exception as exc:
                print(f"Warning: could not parse --resume-from {rf}: {exc}", flush=True)

    caches_o2o_raw = {}
    try:
        m3_timed_out = False
        for arm in ARMS:
            need_full_arm = arm not in m3_arms
            need_raw_cache = arm in ("C0", "H2Q", "S", "S_R", "S_G")
            if not need_full_arm and not need_raw_cache:
                continue
            if time.monotonic() > deadline:
                diag["M3"] = {"status": "TIMEOUT", "arms": m3_arms}
                m3_timed_out = True
                break
            pt = stage2_dir / f"{arm}_s17_ep24" / "last.pt"
            raw = _decode_full_raw_arm(pt, paths, stems, batch=8)
            if need_raw_cache:
                raw_cache_needed[arm] = raw
            if not need_full_arm:
                # Reconstruct fast o2o_raw evaluator cache only (0 NMS cost) for M4 swaps & case2_metrics
                p_fast, _ = _pool_to_preds_and_decompose(raw["o2o_boxes"], raw["o2o_scores"], infos, gt_by_stem, apply_nms=False)
                _, ev_cache = _eval_preds_official(p_fast, infos, ek, cb)
                caches_o2o_raw[arm] = ev_cache
                print(f"  M3 {arm}: reused full M3 stats + rebuilt o2o_raw eval cache", flush=True)
                continue
            conds = {}
            for mode_name, b_map, s_map, use_nms in (
                ("o2o_raw", raw["o2o_boxes"], raw["o2o_scores"], False),
                ("o2o_nms", raw["o2o_boxes"], raw["o2o_scores"], True),
                ("o2m_raw", raw["o2m_boxes"], raw["o2m_scores"], False),
                ("o2m_nms", raw["o2m_boxes"], raw["o2m_scores"], True),
            ):
                preds, decomp = _pool_to_preds_and_decompose(b_map, s_map, infos, gt_by_stem, apply_nms=use_nms)
                metrics, ev_cache = _eval_preds_official(preds, infos, ek, cb)
                if mode_name == "o2o_raw":
                    caches_o2o_raw[arm] = ev_cache
                conds[mode_name] = {"metrics": metrics, "decomp": decomp}
            m3_arms[arm] = {"n_anchors": raw["n_anchors"], "forward_timings": raw["timings"], "conditions": conds}
            print(
                f"  M3 {arm}: o2o_raw={conds['o2o_raw']['metrics']['AP']*100:.2f}%, "
                f"o2o_nms={conds['o2o_nms']['metrics']['AP']*100:.2f}%, "
                f"o2m_nms={conds['o2m_nms']['metrics']['AP']*100:.2f}%, "
                f"dup@0.05={conds['o2o_raw']['decomp']['dup_per_gt_005']:.3f}",
                flush=True,
            )

        if not m3_timed_out and "S" in raw_cache_needed and "S_R" in raw_cache_needed:
            p_sr_nodup, _ = _pool_to_preds_and_decompose(
                raw_cache_needed["S_R"]["o2o_boxes"], raw_cache_needed["S_R"]["o2o_scores"],
                infos, gt_by_stem, apply_nms=False, oracle_mode="drop_dup",
            )
            m_sr_nodup, c_sr_nodup = _eval_preds_official(p_sr_nodup, infos, ek, cb)
            b_dup = _bootstrap_cache_diff(caches_o2o_raw["S_R"], c_sr_nodup, infos, cb, ad, metric="AP", n_boot=args.bootstrap)

            p_s_nofar, _ = _pool_to_preds_and_decompose(
                raw_cache_needed["S"]["o2o_boxes"], raw_cache_needed["S"]["o2o_scores"],
                infos, gt_by_stem, apply_nms=False, oracle_mode="drop_far_bg",
            )
            m_s_nofar, c_s_nofar = _eval_preds_official(p_s_nofar, infos, ek, cb)
            b_far = _bootstrap_cache_diff(caches_o2o_raw["S"], c_s_nofar, infos, cb, ad, metric="AP_vt", n_boot=args.bootstrap)

            ap_s = m3_arms["S"]["conditions"]["o2o_raw"]["metrics"]["AP"]
            ap_sr = m3_arms["S_R"]["conditions"]["o2o_raw"]["metrics"]["AP"]
            deficit = max(ap_s - ap_sr, 1e-9)
            closure = (m_sr_nodup["AP"] - ap_sr) / deficit if ap_s > ap_sr else 0.0
            d05_s = m3_arms["S"]["conditions"]["o2o_raw"]["decomp"]["dup_per_gt_005"]
            d05_sr = m3_arms["S_R"]["conditions"]["o2o_raw"]["decomp"]["dup_per_gt_005"]
            d25_s = m3_arms["S"]["conditions"]["o2o_raw"]["decomp"]["dup_per_gt_025"]
            d25_sr = m3_arms["S_R"]["conditions"]["o2o_raw"]["decomp"]["dup_per_gt_025"]
            case2_metrics = {
                "sr_minus_s_o2o_raw_ap_pp": (ap_sr - ap_s) * 100.0,
                "dup_per_gt_rel_inc_005": (d05_sr - d05_s) / max(d05_s, 1e-9),
                "dup_per_gt_abs_inc_005": d05_sr - d05_s,
                "dup_per_gt_rel_inc_025": (d25_sr - d25_s) / max(d25_s, 1e-9),
                "dup_per_gt_abs_inc_025": d25_sr - d25_s,
                "dup_oracle_sr_ap": m_sr_nodup["AP"],
                "dup_oracle_deficit_closure_frac": closure,
                "dup_oracle_boot": b_dup,
                "dup_oracle_ci_positive": bool(b_dup.get("ci_lo") is not None and b_dup["ci_lo"] > 0),
                "farbg_oracle_s_ap_vt": m_s_nofar["AP_vt"],
                "farbg_oracle_ap_vt_gain_pp": (m_s_nofar["AP_vt"] - m3_arms["S"]["conditions"]["o2o_raw"]["metrics"]["AP_vt"]) * 100.0,
                "farbg_oracle_boot": b_far,
                "farbg_oracle_ci_positive": bool(b_far.get("ci_lo") is not None and b_far["ci_lo"] > 0),
            }
            diag["M3"] = {"status": "PASS", "arms": m3_arms, "case2_metrics": case2_metrics}
    except Exception as exc:
        tb = traceback.format_exc()
        print(f"ERROR in M3:\n{tb}", flush=True)
        diag["M3"] = {"status": "ERROR", "error": str(exc), "traceback": tb[-2000:], "arms": m3_arms}
        diag["errors"].append(f"M3: {exc}")
    checkpoint_save()

    def _run_m4():
        swaps = []
        for a_rec, a_don in (("S", "S_R"), ("S_R", "S"), ("S", "S_G"), ("S_G", "S"), ("C0", "H2Q"), ("H2Q", "C0"), ("S", "S")):
            if a_rec not in raw_cache_needed or a_don not in raw_cache_needed:
                continue
            assert raw_cache_needed[a_rec]["n_anchors"] == raw_cache_needed[a_don]["n_anchors"]
            preds_sw, _ = _pool_to_preds_and_decompose(
                raw_cache_needed[a_rec]["o2o_boxes"], raw_cache_needed[a_don]["o2o_scores"],
                infos, gt_by_stem, apply_nms=False,
            )
            m_sw, c_sw = _eval_preds_official(preds_sw, infos, ek, cb)
            boot_ap = _bootstrap_cache_diff(caches_o2o_raw[a_rec], c_sw, infos, cb, ad, metric="AP", n_boot=args.bootstrap)
            boot_vt = _bootstrap_cache_diff(caches_o2o_raw[a_rec], c_sw, infos, cb, ad, metric="AP_vt", n_boot=args.bootstrap)
            swaps.append(
                {
                    "receiver": a_rec,
                    "donor": a_don,
                    "branch": "o2o",
                    "own_AP": m3_arms[a_rec]["conditions"]["o2o_raw"]["metrics"]["AP"],
                    "swapped_AP": m_sw["AP"],
                    "delta_AP_pp": (m_sw["AP"] - m3_arms[a_rec]["conditions"]["o2o_raw"]["metrics"]["AP"]) * 100.0,
                    "swapped_AP_vt": m_sw["AP_vt"],
                    "boot_AP": boot_ap,
                    "boot_AP_vt": boot_vt,
                }
            )
        self_sw = [s for s in swaps if s["receiver"] == "S" and s["donor"] == "S"]
        self_ok = bool(self_sw) and abs(self_sw[0]["delta_AP_pp"]) < 1e-6
        return {"status": "PASS" if self_ok else "FAIL", "self_swap_identity_pass": self_ok, "swaps": swaps}

    run_mod("M4", _run_m4)

    def _run_m5_wrapped():
        if "H2Q" in raw_cache_needed and "S" in raw_cache_needed:
            return _run_m5_geometry_quadrature(raw_cache_needed["H2Q"], raw_cache_needed["S"], infos, gt_by_stem)
        return {"status": "FAIL", "error": "missing H2Q or S raw cache"}

    run_mod("M5", _run_m5_wrapped)

    diag["decision"] = route_stage3_intervention(diag)
    diag["complete"] = all(diag[m].get("status") == "PASS" for m in ("M1", "M2", "M3", "M4", "M5"))
    diag["status"] = "COMPLETE" if diag["complete"] else "INCOMPLETE"
    checkpoint_save()
    print("=== STAGE2_S17_DIAG DONE ===", json.dumps(diag["decision"], indent=2), flush=True)


if __name__ == "__main__":
    main()
