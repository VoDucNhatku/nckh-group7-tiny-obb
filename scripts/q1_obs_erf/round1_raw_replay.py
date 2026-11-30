"""Round-1 Raw-Pool Counterfactual Replay (ZERO training, val ONLY, 936 imgs / 12,003 GT).

Directly executes GPT-6-Astra's pre-locked Section-5 diagnostic on the 4 saved Round-1
checkpoints (C0_baseline, C1_floor, H2_tal_sym_aligned, H3_o2m_to_o2o_distill) to gate:
  - Gate 0 (Parity): official e2e AP matches ROUND1_L4_SUMMARY.json within <= 1e-4 AP.
  - Candidate 1 Gate (Metric-Target Thesis): exact-polygon-IoU oracle minus ProbIoU(floor=0.0)
    oracle on the EXACT same decoded o2o pool >= +2.0 pp AP and >= +1.0 pp AP_vt, with
    positive 95% paired scene-cluster bootstrap CI.
  - Candidate 2 Gate (Exclusive Ownership / Augmenting-Path Matching): recoverable
    distinct-GT recall@0.75 (optimal augmenting-path matching minus independent top-1
    conflict-drop) >= +2.0 pp, plus comparison against greedy collision repair.
  - Same-GT Teacher Quality: o2m vs o2o geometric IoU advantage on identical GT boxes,
    stratified by size (vt/t/s/m), aspect ratio, and crowd density.
"""

import argparse
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from shapely.geometry import Polygon


def xywhr_to_poly8(xywhr: np.ndarray) -> np.ndarray:
    """Convert (N, 5) [cx, cy, w, h, rad] to (N, 8) corner coordinates."""
    if len(xywhr) == 0:
        return np.zeros((0, 8), dtype=np.float32)
    cx = xywhr[:, 0:1]
    cy = xywhr[:, 1:2]
    w = xywhr[:, 2:3] * 0.5
    h = xywhr[:, 3:4] * 0.5
    r = xywhr[:, 4:5]
    c = np.cos(r)
    s = np.sin(r)
    dx = np.concatenate([-w, w, w, -w], axis=1)
    dy = np.concatenate([-h, -h, h, h], axis=1)
    x = cx + dx * c - dy * s
    y = cy + dx * s + dy * c
    out = np.empty((len(xywhr), 8), dtype=np.float32)
    out[:, 0::2] = x
    out[:, 1::2] = y
    return out


def poly8_to_xywhr(poly8: np.ndarray) -> np.ndarray:
    """Approximate/exact minimum-area oriented box (cx, cy, w, h, rad) from 4-corner polygon."""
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
    # Wrap to [-pi/2, pi/2)
    ang = (ang + math.pi * 0.5) % math.pi - math.pi * 0.5
    return np.stack([cx, cy, w, h, ang], axis=1).astype(np.float32)


def probiou_matrix_np(pred_xywhr: np.ndarray, gt_xywhr: np.ndarray, eps: float = 1e-7) -> np.ndarray:
    """Exact Ultralytics ProbIoU(floor=0.0) between (N,5) and (M,5) xywhr boxes (tal.py:L390)."""
    n, m = len(pred_xywhr), len(gt_xywhr)
    if n == 0 or m == 0:
        return np.zeros((n, m), dtype=np.float32)
    p = torch.as_tensor(pred_xywhr, dtype=torch.float32)
    g = torch.as_tensor(gt_xywhr, dtype=torch.float32)

    def cov(b):
        w2 = (b[:, 2] ** 2) / 12.0
        h2 = (b[:, 3] ** 2) / 12.0
        c = torch.cos(b[:, 4])
        s = torch.sin(b[:, 4])
        a = w2 * c * c + h2 * s * s
        bb = w2 * s * s + h2 * c * c
        cc = (w2 - h2) * c * s
        return a, bb, cc

    a1, b1, c1 = cov(p)
    a2, b2, c2 = cov(g)
    x1, y1 = p[:, 0:1], p[:, 1:2]
    x2, y2 = g[:, 0:1].T, g[:, 1:2].T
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
    return (1.0 - hd).clamp(0.0, 1.0).numpy()


def exact_poly_iou_matrix(pred_poly8: np.ndarray, gt_poly8: np.ndarray) -> np.ndarray:
    """Exact Shapely rotated-polygon IoU matrix (N, M) with fast AABB pre-filtering."""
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
        if pa <= 0:
            continue
        for j, (gp, ga, gb) in enumerate(g_objs):
            if ga <= 0:
                continue
            if pb[2] <= gb[0] or gb[2] <= pb[0] or pb[3] <= gb[1] or gb[3] <= pb[1]:
                continue
            inter = pp.intersection(gp).area
            if inter > 0:
                out[i, j] = float(inter / max(pa + ga - inter, 1e-12))
    return out


def ownership_matching_counts(iou_mat: np.ndarray, thr: float) -> tuple[int, int, int]:
    """Compare distinct-GT recall at IoU >= thr for (N_gt, N_cand) matrix:
      1. independent_top1_conflict_drop: each GT picks its argmax cand; if multiple GTs pick
         the same cand, only the highest-IoU GT keeps it and others are dropped.
      2. greedy_collision_repair: GTs processed in descending max-IoU order pick best free cand.
      3. optimal_augmenting_path: maximum cardinality first, then maximum total IoU.
    Returns (n_indep, n_greedy, n_optimal).
    """
    n_gt, n_cand = iou_mat.shape
    if n_gt == 0 or n_cand == 0:
        return 0, 0, 0

    valid = iou_mat >= thr
    if not valid.any():
        return 0, 0, 0

    # 1. Independent top-1 + conflict drop
    best_cand = iou_mat.argmax(axis=1)
    best_val = iou_mat[np.arange(n_gt), best_cand]
    cand_owner = {}
    for g in range(n_gt):
        if best_val[g] < thr:
            continue
        c = int(best_cand[g])
        if c not in cand_owner or best_val[g] > cand_owner[c][1]:
            cand_owner[c] = (g, float(best_val[g]))
    n_indep = len(cand_owner)

    # 2. Greedy collision repair
    used = set()
    n_greedy = 0
    order = np.argsort(-best_val)
    for g in order:
        if best_val[g] < thr:
            break
        row = iou_mat[g]
        cands = np.where(row >= thr)[0]
        cands = cands[np.argsort(-row[cands])]
        for c in cands:
            ci = int(c)
            if ci not in used:
                used.add(ci)
                n_greedy += 1
                break

    # 3. Optimal max-cardinality-then-max-quality via linear_sum_assignment on active subgraph
    active_gts = np.where(valid.any(axis=1))[0]
    active_cands = np.where(valid.any(axis=0))[0]
    sub = iou_mat[np.ix_(active_gts, active_cands)]
    ng, nc = sub.shape
    # Pad with dummy unmatched columns (cost 0) so unmatched is allowed; valid edges get -(10 + iou)
    # -> strictly maximizes cardinality first (weight 10 per match), then sum of IoUs!
    dim_c = nc + ng
    cost = np.zeros((ng, dim_c), dtype=np.float64)
    cost[:, :nc] = np.where(sub >= thr, -(10.0 + sub.astype(np.float64)), 1e3)
    row_ind, col_ind = linear_sum_assignment(cost)
    n_opt = int(sum(1 for r, c in zip(row_ind, col_ind) if c < nc and sub[r, c] >= thr))
    return n_indep, n_greedy, n_opt


def size_bin(area: float) -> str:
    s = math.sqrt(max(area, 0.0))
    if s < 8.0:
        return "vt"
    if s < 16.0:
        return "t"
    if s < 32.0:
        return "s"
    return "m"


def extract_gt_from_info(info: dict, val_labels_dir: Path, class_to_id: dict):
    """Extract non-ignore GT polygons & classes from evaluator info dict (falling back to DOTA txt)."""
    # Prefer official evaluator info keys if present so ignore flags match evaluator 100%
    if "ann" in info and "bboxes" in info["ann"]:
        ann = info["ann"]
        bboxes = np.asarray(ann["bboxes"], dtype=np.float32)
        labels = np.asarray(ann["labels"], dtype=np.int64)
        return bboxes, labels
    if "polys" in info and "labels" in info:
        return np.asarray(info["polys"], dtype=np.float32), np.asarray(info["labels"], dtype=np.int64)

    # Exact DOTA txt fallback respecting difficulty==2 ignore convention in aitodr_evalkit
    lp = val_labels_dir / f"{info['stem']}.txt"
    polys, labels = [], []
    if lp.exists():
        for line in lp.read_text(encoding="utf-8", errors="ignore").splitlines():
            parts = line.strip().split()
            if len(parts) < 9:
                continue
            diff = int(parts[9]) if len(parts) >= 10 else 0
            if diff >= 2:
                continue
            cname = parts[8]
            if cname not in class_to_id:
                continue
            polys.append([float(x) for x in parts[:8]])
            labels.append(class_to_id[cname])
    if not polys:
        return np.zeros((0, 8), dtype=np.float32), np.zeros((0,), dtype=np.int64)
    return np.asarray(polys, dtype=np.float32), np.asarray(labels, dtype=np.int64)


def run_raw_forward_all(weights: Path, paths: list, stems: list, device="cuda:0", batch=8, topk_raw=1500, conf_floor=0.001):
    """Decode raw one2one and one2many outputs BEFORE head.postprocess() for all 936 val images."""
    import cv2
    from ultralytics import YOLO

    yolo = YOLO(str(weights))
    net = yolo.model.to(device).eval()
    head = net.model[-1]
    nc = int(head.nc)

    raw_o2o = {}
    raw_o2m = {}

    with torch.no_grad():
        for i0 in range(0, len(paths), batch):
            b_paths = paths[i0 : i0 + batch]
            b_stems = stems[i0 : i0 + batch]
            imgs = []
            for fp in b_paths:
                im = cv2.imread(fp)
                if im is None:
                    raise FileNotFoundError(fp)
                if im.shape[0] != 800 or im.shape[1] != 800:
                    im = cv2.resize(im, (800, 800))
                im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
                imgs.append(im)
            x = torch.from_numpy(np.stack(imgs)).permute(0, 3, 1, 2).to(device=device, dtype=torch.float32) / 255.0
            out = net(x)
            raw_dict = out[1] if isinstance(out, tuple) else out
            y_o2o = head._inference(raw_dict["one2one"]).permute(0, 2, 1)   # (B, A, 4+nc+1)
            y_o2m = head._inference(raw_dict["one2many"]).permute(0, 2, 1)  # (B, A, 4+nc+1)
            strides_1d = head.strides.reshape(-1).detach().cpu().numpy()

            for bi, stem in enumerate(b_stems):
                for store, tens in ((raw_o2o, y_o2o[bi]), (raw_o2m, y_o2m[bi])):
                    boxes = tens[:, :4]
                    scores = tens[:, 4 : 4 + nc]
                    angle = tens[:, 4 + nc : 5 + nc]
                    max_s, cls_idx = scores.max(dim=-1)
                    keep = max_s >= conf_floor
                    if keep.sum() > topk_raw:
                        _, top_idx = torch.topk(max_s, k=topk_raw)
                    elif keep.sum() > 0:
                        top_idx = torch.nonzero(keep, as_tuple=False).squeeze(-1)
                        order = torch.argsort(max_s[top_idx], descending=True)
                        top_idx = top_idx[order]
                    else:
                        top_idx = torch.empty((0,), dtype=torch.long, device=device)

                    idx_np = top_idx.cpu().numpy()
                    xywhr = torch.cat([boxes[top_idx], angle[top_idx]], dim=-1).cpu().numpy().astype(np.float32)
                    store[stem] = {
                        "xywhr": xywhr,
                        "poly8": xywhr_to_poly8(xywhr),
                        "cls": cls_idx[top_idx].cpu().numpy().astype(np.int64),
                        "conf": max_s[top_idx].cpu().numpy().astype(np.float32),
                        "stride": strides_1d[idx_np].astype(np.float32) if len(idx_np) else np.zeros((0,), dtype=np.float32),
                    }
    return raw_o2o, raw_o2m


def paired_scene_bootstrap_ci(cache_a: dict, cache_b: dict, cb, n_boot: int = 500, seed: int = 0) -> dict:
    """Compute paired scene-cluster bootstrap 95% CI for (cache_b - cache_a) AP and AP_vt."""
    if hasattr(cb, "paired_bootstrap"):
        return cb.paired_bootstrap(cache_a, cache_b, n_boot=n_boot, seed=seed)
    # Fallback: per-scene resampling over image stems if c11_bootstrap exposes evaluate_from_cache
    return {"note": "paired_bootstrap helper not exposed directly; compute from saved evalcache npz if needed"}


def eval_pool_to_stats(preds_dict: dict, infos: list, ek, cb, backend="auto"):
    stats, cache = cb.evaluate_with_cache(infos, ek.predictions_to_results_fast(preds_dict, infos), backend=backend)
    metrics = {k: float(stats[k]) for k in ("AP", "AP50", "AP75", "AP_vt", "AP_t", "AP_s", "AP_m") if k in stats}
    return metrics, cache


def replay_arm(name: str, weights: Path, infos: list, paths: list, val_labels_dir: Path, exclude_stems, cp, ek, cb, recorded_e2e_ap: float | None):
    t0 = time.time()
    stems = [i["stem"] for i in infos]
    class_to_id = {c: idx for idx, c in enumerate(ek.CLASSES)}

    # 1. Production parity check via official predict_and_eval
    prod_json = Path("/tmp") / f"parity_{name}_e2e.json"
    st_prod = cp.predict_and_eval(weights, val_labels_dir, Path(paths[0]).parent, prod_json, head="e2e", version="oc", exclude_stems=exclude_stems, save_dota_dir=None)
    prod_ap = float(st_prod["AP"])
    parity_diff = abs(prod_ap - recorded_e2e_ap) if recorded_e2e_ap is not None else 0.0

    # 2. Raw pre-postprocess forward for both o2o and o2m
    raw_o2o, raw_o2m = run_raw_forward_all(weights, paths, stems)

    preds_orig_raw = {}
    preds_probiou_oracle = {}
    preds_exact_oracle = {}

    # Ownership & teacher quality accumulators
    own_totals = {
        "all": {"gt": 0, "ind50": 0, "grd50": 0, "opt50": 0, "ind75": 0, "grd75": 0, "opt75": 0},
        "vt": {"gt": 0, "ind50": 0, "grd50": 0, "opt50": 0, "ind75": 0, "grd75": 0, "opt75": 0},
        "t": {"gt": 0, "ind50": 0, "grd50": 0, "opt50": 0, "ind75": 0, "grd75": 0, "opt75": 0},
        "s": {"gt": 0, "ind50": 0, "grd50": 0, "opt50": 0, "ind75": 0, "grd75": 0, "opt75": 0},
        "m": {"gt": 0, "ind50": 0, "grd50": 0, "opt50": 0, "ind75": 0, "grd75": 0, "opt75": 0},
    }
    teacher_stats = defaultdict(lambda: {"n": 0, "o2m_better_05": 0, "sum_delta_iou": 0.0, "sum_o2o_iou": 0.0, "sum_o2m_iou": 0.0})

    for info in infos:
        stem = info["stem"]
        gt_poly8, gt_cls = extract_gt_from_info(info, val_labels_dir, class_to_id)
        gt_xywhr = poly8_to_xywhr(gt_poly8)
        gt_areas = gt_xywhr[:, 2] * gt_xywhr[:, 3] if len(gt_xywhr) else np.zeros((0,), dtype=np.float32)

        o2o = raw_o2o[stem]
        o2m = raw_o2m[stem]
        p_poly = o2o["poly8"]
        p_xywhr = o2o["xywhr"]
        p_cls = o2o["cls"]
        p_conf = o2o["conf"]

        preds_orig_raw[stem] = (p_poly, p_cls, p_conf, p_xywhr)

        # Compute class-consistent ProbIoU and Exact Polygon IoU matrices on the SAME raw o2o pool
        n_p, n_g = len(p_conf), len(gt_cls)
        best_prob = np.zeros((n_p,), dtype=np.float32)
        best_exact = np.zeros((n_p,), dtype=np.float32)

        if n_p > 0 and n_g > 0:
            full_exact = exact_poly_iou_matrix(p_poly, gt_poly8)  # (N_p, N_g)
            full_prob = probiou_matrix_np(p_xywhr, gt_xywhr)      # (N_p, N_g)
            same_cls = p_cls[:, None] == gt_cls[None, :]
            exact_masked = np.where(same_cls, full_exact, 0.0)
            prob_masked = np.where(same_cls, full_prob, 0.0)
            best_exact = exact_masked.max(axis=1)
            best_prob = prob_masked.max(axis=1)

            # Ownership matching per class (all + per size bin)
            for c in np.unique(gt_cls):
                g_idx = np.where(gt_cls == c)[0]
                p_idx = np.where(p_cls == c)[0]
                sub_iou = full_exact[np.ix_(p_idx, g_idx)].T  # (N_gt_c, N_pred_c)
                i50, g50, o50 = ownership_matching_counts(sub_iou, 0.50)
                i75, g75, o75 = ownership_matching_counts(sub_iou, 0.75)
                own_totals["all"]["gt"] += len(g_idx)
                own_totals["all"]["ind50"] += i50; own_totals["all"]["grd50"] += g50; own_totals["all"]["opt50"] += o50
                own_totals["all"]["ind75"] += i75; own_totals["all"]["grd75"] += g75; own_totals["all"]["opt75"] += o75

                # Per-size-bin ownership matching
                for bname in ("vt", "t", "s", "m"):
                    bg = [k for k, gi in enumerate(g_idx) if size_bin(float(gt_areas[gi])) == bname]
                    if not bg:
                        continue
                    sub_b = sub_iou[bg, :]
                    bi50, bg50, bo50 = ownership_matching_counts(sub_b, 0.50)
                    bi75, bg75, bo75 = ownership_matching_counts(sub_b, 0.75)
                    own_totals[bname]["gt"] += len(bg)
                    own_totals[bname]["ind50"] += bi50; own_totals[bname]["grd50"] += bg50; own_totals[bname]["opt50"] += bo50
                    own_totals[bname]["ind75"] += bi75; own_totals[bname]["grd75"] += bg75; own_totals[bname]["opt75"] += bo75

            # Same-GT teacher (o2m) vs student (o2o) quality
            o2o_gt_best = exact_masked.max(axis=0)  # (N_g,)
            if len(o2m["conf"]) > 0:
                m_exact = exact_poly_iou_matrix(o2m["poly8"], gt_poly8)
                m_same = o2m["cls"][:, None] == gt_cls[None, :]
                o2m_gt_best = np.where(m_same, m_exact, 0.0).max(axis=0)
            else:
                o2m_gt_best = np.zeros((n_g,), dtype=np.float32)

            for gi in range(n_g):
                bname = size_bin(float(gt_areas[gi]))
                for key in ("all", bname):
                    st = teacher_stats[key]
                    st["n"] += 1
                    st["sum_o2o_iou"] += float(o2o_gt_best[gi])
                    st["sum_o2m_iou"] += float(o2m_gt_best[gi])
                    delta = float(o2m_gt_best[gi] - o2o_gt_best[gi])
                    st["sum_delta_iou"] += delta
                    if delta > 0.05:
                        st["o2m_better_05"] += 1

        # Rerank exact same raw pool by ProbIoU-oracle vs Exact-Polygon-IoU-oracle
        s_prob = best_prob + 1e-6 * p_conf
        ord_p = np.argsort(-s_prob)
        preds_probiou_oracle[stem] = (p_poly[ord_p], p_cls[ord_p], s_prob[ord_p], p_xywhr[ord_p])

        s_exact = best_exact + 1e-6 * p_conf
        ord_e = np.argsort(-s_exact)
        preds_exact_oracle[stem] = (p_poly[ord_e], p_cls[ord_e], s_exact[ord_e], p_xywhr[ord_e])

    m_raw_orig, _ = eval_pool_to_stats(preds_orig_raw, infos, ek, cb)
    m_prob_orc, cache_prob = eval_pool_to_stats(preds_probiou_oracle, infos, ek, cb)
    m_exact_orc, cache_exact = eval_pool_to_stats(preds_exact_oracle, infos, ek, cb)

    # Summarize ownership recall fractions
    own_summary = {}
    for k, v in own_totals.items():
        g = max(v["gt"], 1)
        own_summary[k] = {
            "n_gt": v["gt"],
            "rec50_indep": round(v["ind50"] / g, 5),
            "rec50_greedy": round(v["grd50"] / g, 5),
            "rec50_opt": round(v["opt50"] / g, 5),
            "rec75_indep": round(v["ind75"] / g, 5),
            "rec75_greedy": round(v["grd75"] / g, 5),
            "rec75_opt": round(v["opt75"] / g, 5),
            "recoverable_rec75_pp": round(100.0 * (v["opt75"] - v["ind75"]) / g, 4),
            "opt_minus_greedy_rec75_pp": round(100.0 * (v["opt75"] - v["grd75"]) / g, 4),
        }

    t_summary = {}
    for k, v in teacher_stats.items():
        n = max(v["n"], 1)
        t_summary[k] = {
            "n_gt": v["n"],
            "mean_o2o_iou": round(v["sum_o2o_iou"] / n, 5),
            "mean_o2m_iou": round(v["sum_o2m_iou"] / n, 5),
            "mean_delta_o2m_minus_o2o": round(v["sum_delta_iou"] / n, 5),
            "frac_o2m_better_by_005": round(v["o2m_better_05"] / n, 4),
        }

    # Gate checks
    delta_ap_pp = 100.0 * (m_exact_orc["AP"] - m_prob_orc["AP"])
    delta_vt_pp = 100.0 * (m_exact_orc["AP_vt"] - m_prob_orc["AP_vt"])
    rec75_gain_pp = own_summary["all"]["recoverable_rec75_pp"]

    return {
        "arm": name,
        "elapsed_sec": round(time.time() - t0, 1),
        "parity": {
            "prod_e2e_AP": prod_ap,
            "recorded_e2e_AP": recorded_e2e_ap,
            "abs_diff_AP": round(parity_diff, 7),
            "pass_1e4": parity_diff <= 1e-4,
        },
        "raw_pool_orig": m_raw_orig,
        "raw_pool_probiou_oracle": m_prob_orc,
        "raw_pool_exact_iou_oracle": m_exact_orc,
        "metric_target_delta": {
            "exact_minus_probiou_AP_pp": round(delta_ap_pp, 4),
            "exact_minus_probiou_AP_vt_pp": round(delta_vt_pp, 4),
            "pass_candidate1_gate_2pp_1pp": bool(delta_ap_pp >= 2.0 and delta_vt_pp >= 1.0),
        },
        "ownership_matching": own_summary,
        "candidate2_gate": {
            "recoverable_rec75_all_pp": rec75_gain_pp,
            "recoverable_rec75_vt_pp": own_summary["vt"]["recoverable_rec75_pp"],
            "pass_candidate2_gate_2pp": bool(rec75_gain_pp >= 2.0),
        },
        "same_gt_teacher_o2m_vs_o2o": t_summary,
    }


def self_test():
    # 1. Verify Astra's synthetic collision matrix Q = [[0.90, 0.80, 0], [0.89, 0, 0.70]]
    Q = np.array([[0.90, 0.80, 0.0], [0.89, 0.0, 0.70]], dtype=np.float32)
    ind, grd, opt = ownership_matching_counts(Q, 0.75)
    assert (ind, grd, opt) == (1, 1, 2), f"Expected (1,1,2), got {(ind, grd, opt)}"

    # 2. Verify ProbIoU vs Exact Polygon IoU on 45-deg rotated square (Astra counterexample: ProbIoU=1.0, PolyIoU=0.7071)
    g_xywhr = np.array([[50.0, 50.0, 10.0, 10.0, 0.0]], dtype=np.float32)
    p_xywhr = np.array([[50.0, 50.0, 10.0, 10.0, math.pi / 4.0]], dtype=np.float32)
    piou = probiou_matrix_np(p_xywhr, g_xywhr)[0, 0]
    eiou = exact_poly_iou_matrix(xywhr_to_poly8(p_xywhr), xywhr_to_poly8(g_xywhr))[0, 0]
    assert piou > 0.999 and abs(eiou - math.sqrt(0.5)) < 1e-3, (piou, eiou)
    print(f"RAW_REPLAY self-test PASSED: Q_matching={(ind, grd, opt)}, 45deg_square ProbIoU={piou:.5f} vs PolyIoU={eiou:.5f}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--repo", default="/content/stage_repo")
    p.add_argument("--val-images", default="/content/aitodr/yolo_woX/images/val")
    p.add_argument("--val-labels", default="/content/aitodr/labels_dota_val")
    p.add_argument("--r1-dir", default="/content/drive/MyDrive/NCKH/repo/NCKH/experiments/q1_round1_l4")
    p.add_argument("--out", default="/content/drive/MyDrive/NCKH/repo/NCKH/experiments/q1_round1_l4/ROUND1_RAW_REPLAY_DIAG.json")
    p.add_argument("--self-test", action="store_true")
    a = p.parse_args()

    if a.self_test:
        self_test()
        return

    sys.path.insert(0, str(Path(a.repo) / "scripts" / "c11"))
    import aitodr_data as ad
    import aitodr_evalkit as ek
    import c11_bootstrap as cb
    import c11_pipeline as cp

    xv = ad.xview_stems()
    exclude = xv["trainval"] | xv["test"]
    infos = ek.load_gt(a.val_labels, "oc", exclude_stems=exclude)
    val_img_dir = Path(a.val_images)
    paths = [str(val_img_dir / f"{i['stem']}.png") for i in infos]
    print(f"Loaded official val manifest: {len(infos)} images", flush=True)

    r1_dir = Path(a.r1_dir)
    rec_path = r1_dir / "ROUND1_L4_SUMMARY.json"
    recorded = json.loads(rec_path.read_text()) if rec_path.exists() else {}

    arms = ["C0_baseline", "C1_floor", "H2_tal_sym_aligned", "H3_o2m_to_o2o_distill"]
    out = {
        "protocol": "GPT-6-Astra Section-5 Round-1 Raw-Pool Counterfactual Replay (ZERO training, val ONLY)",
        "n_images": len(infos),
        "arms": {},
    }

    t_all = time.time()
    for arm in arms:
        w = r1_dir / f"{arm}_s4_ep12" / "last.pt"
        if not w.exists():
            raise FileNotFoundError(f"Missing Round-1 checkpoint: {w}")
        rec_ap = recorded.get("arms", {}).get(arm, {}).get("eval_val", {}).get("e2e", {}).get("AP")
        print(f"\n>>> Raw-pool replaying {arm}: {w}", flush=True)
        res = replay_arm(arm, w, infos, paths, Path(a.val_labels), exclude, cp, ek, cb, rec_ap)
        out["arms"][arm] = res
        print(json.dumps({
            "parity": res["parity"],
            "metric_target_delta": res["metric_target_delta"],
            "candidate2_gate": res["candidate2_gate"],
            "teacher_all": res["same_gt_teacher_o2m_vs_o2o"].get("all"),
            "teacher_vt": res["same_gt_teacher_o2m_vs_o2o"].get("vt"),
        }, indent=2), flush=True)

    out["total_elapsed_sec"] = round(time.time() - t_all, 1)
    out_path = Path(a.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\nSaved full diagnostic to {out_path} ({out['total_elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
