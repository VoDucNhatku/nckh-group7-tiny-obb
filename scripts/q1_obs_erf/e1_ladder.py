#!/usr/bin/env python3
"""E1'' GT-shape substitution ladder for tiny oriented detection (val only, no training).

Question: for objects < 8 px, which box component (centre, side lengths, angle) causes the
AP collapse between IoU 0.5 and 0.75?

Same detections, same COCO-style matching, three IoU definitions (pointwise nested):
    IoU_L3(p, g) = OBB_IoU(p, g_poly)                                   # protocol metric
    IoU_L2(p, g) = max(IoU_L3, OBB_IoU((cx_p, cy_p, w_p, h_p, th_g), g_poly)
                       [, OBB_IoU((cx_p, cy_p, h_p, w_p, th_g), g_poly) if AR_g < 1.3])
    IoU_L0(p, g) = max(IoU_L2, OBB_IoU((cx_p, cy_p, w_g, h_g, th_g), g_poly))
so IoU_L0 >= IoU_L2 >= IoU_L3 for every pair. Attribution per size bin:
    centre loss = 1 - AP_L0, size loss = AP_L0 - AP_L2, orientation loss = AP_L2 - AP_L3
(orientation claimed only for AR >= 1.5 bins). Boxes are canonicalised to long edge, angle mod 180.

Gate: our L3 evaluator must reproduce the official evalkit AP and AP_vt (|diff| <= 0.3 pp)
before any L0/L2 number is reported as valid.

Modes:
    --self-test   CPU, synthetic, no dataset (run locally and on Colab).
    default       Colab: decode C0 checkpoints with stage2_s17_diag helpers, evaluate ladder.
Design: PROPOSAL_v4 + round-4 critique (scratch/q1_review). Does not modify frozen files.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
IOU_THRS = np.round(np.arange(0.5, 0.951, 0.05), 2)
REC_PTS = np.linspace(0.0, 1.0, 101)
SIZE_BINS = {"all": (0.0, 1e9), "vt": (0.0, 8.0), "t": (8.0, 16.0), "s": (16.0, 32.0), "m": (32.0, 1e9)}
AR_BINS = {"ar_lt1.3": (1.0, 1.3), "ar_1.3_1.5": (1.3, 1.5), "ar_ge1.5": (1.5, 1e9)}
LEVELS = ("L0", "L2", "L3")


# ----------------------------------------------------------------------------- geometry
def canon_xywhr(b: np.ndarray) -> np.ndarray:
    """Long-edge canonical (w >= h), angle in [-pi/2, pi/2)."""
    b = np.asarray(b, dtype=np.float64).reshape(-1, 5).copy()
    swap = b[:, 3] > b[:, 2]
    b[swap, 2], b[swap, 3] = b[swap, 3].copy(), b[swap, 2].copy()
    b[swap, 4] += math.pi / 2
    b[:, 4] = (b[:, 4] + math.pi / 2) % math.pi - math.pi / 2
    return b


def xywhr_to_quad(b: np.ndarray) -> np.ndarray:
    b = np.asarray(b, dtype=np.float64).reshape(-1, 5)
    cx, cy, w, h, t = b.T
    c, s = np.cos(t), np.sin(t)
    dx = np.stack([w / 2, -w / 2, -w / 2, w / 2], 1)
    dy = np.stack([h / 2, h / 2, -h / 2, -h / 2], 1)
    x = cx[:, None] + dx * c[:, None] - dy * s[:, None]
    y = cy[:, None] + dx * s[:, None] + dy * c[:, None]
    return np.stack([x, y], -1)  # (N, 4, 2)


def poly8_to_rect(p8: np.ndarray) -> np.ndarray:
    """Rectangle fit of a (possibly non-rectangular) quad: mean opposite edges; canonical."""
    q = np.asarray(p8, dtype=np.float64).reshape(-1, 4, 2)
    cx, cy = q[:, :, 0].mean(1), q[:, :, 1].mean(1)
    e0, e1, e2, e3 = (q[:, 1] - q[:, 0]), (q[:, 2] - q[:, 1]), (q[:, 3] - q[:, 2]), (q[:, 0] - q[:, 3])
    w = 0.5 * (np.linalg.norm(e0, axis=1) + np.linalg.norm(e2, axis=1))
    h = 0.5 * (np.linalg.norm(e1, axis=1) + np.linalg.norm(e3, axis=1))
    d = e0 - e2
    t = np.arctan2(d[:, 1], d[:, 0])
    return canon_xywhr(np.stack([cx, cy, np.maximum(w, 1e-4), np.maximum(h, 1e-4), t], 1))


def _poly_area(pts: List[Tuple[float, float]]) -> float:
    n = len(pts)
    if n < 3:
        return 0.0
    a = 0.0
    for i in range(n):
        x1, y1 = pts[i]
        x2, y2 = pts[(i + 1) % n]
        a += x1 * y2 - x2 * y1
    return abs(a) * 0.5


def _ccw(q: np.ndarray) -> np.ndarray:
    x, y = q[:, 0], q[:, 1]
    s = np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)
    return q if s >= 0 else q[::-1]


def convex_iou_py(a: np.ndarray, b: np.ndarray) -> float:
    """Exact IoU of two convex quads (4,2) by Sutherland-Hodgman clipping."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    o = b.mean(0)  # local frame: coincident edges (L2/L0 substitutions) stay numerically exact
    a, b = _ccw(a - o), _ccw(b - o)
    scale = max(float(np.abs(b).max()), float(np.abs(a).max()), 1.0)
    tol = 1e-9 * scale * scale
    out = [tuple(p) for p in a]
    for i in range(4):
        if not out:
            break
        cx1, cy1 = b[i]
        cx2, cy2 = b[(i + 1) % 4]
        inp, out = out, []

        def inside(p):
            return (cx2 - cx1) * (p[1] - cy1) - (cy2 - cy1) * (p[0] - cx1) >= -tol

        def inter(p, q):
            x1, y1 = p
            x2, y2 = q
            dc = (cx1 - cx2, cy1 - cy2)
            dp = (x1 - x2, y1 - y2)
            n1 = cx1 * cy2 - cy1 * cx2
            n2 = x1 * y2 - y1 * x2
            den = dc[0] * dp[1] - dc[1] * dp[0]
            if abs(den) < 1e-18:
                return q
            return ((n1 * dp[0] - n2 * dc[0]) / den, (n1 * dp[1] - n2 * dc[1]) / den)

        for j in range(len(inp)):
            cur, prev = inp[j], inp[j - 1]
            if inside(cur):
                if not inside(prev):
                    out.append(inter(prev, cur))
                out.append(cur)
            elif inside(prev):
                out.append(inter(prev, cur))
    ia = _poly_area(out)
    ua = _poly_area([tuple(p) for p in a]) + _poly_area([tuple(p) for p in b]) - ia
    return float(ia / ua) if ua > 0 else 0.0


def pair_iou(qa: np.ndarray, qb: np.ndarray, backend: str = "auto") -> np.ndarray:
    """IoU for aligned arrays of quads (N,4,2) vs (N,4,2)."""
    n = len(qa)
    if n == 0:
        return np.zeros(0)
    if backend in ("auto", "shapely"):
        try:
            import shapely

            pa = shapely.polygons(np.concatenate([qa, qa[:, :1]], 1))
            pb = shapely.polygons(np.concatenate([qb, qb[:, :1]], 1))
            inter = shapely.area(shapely.intersection(pa, pb))
            uni = shapely.area(pa) + shapely.area(pb) - inter
            return np.where(uni > 0, inter / np.maximum(uni, 1e-12), 0.0)
        except ImportError:
            if backend == "shapely":
                raise
    return np.array([convex_iou_py(qa[i], qb[i]) for i in range(n)])


def ladder_iou_pairs(p_rect: np.ndarray, g_rect: np.ndarray, g_quad: np.ndarray, backend: str = "auto") -> Dict[str, np.ndarray]:
    """Aligned pairs: p_rect (N,5) canonical, g_rect (N,5) canonical, g_quad (N,4,2) original GT polygon."""
    n = len(p_rect)
    if n == 0:
        return {k: np.zeros(0) for k in LEVELS}
    l3 = pair_iou(xywhr_to_quad(p_rect), g_quad, backend)
    pa = p_rect.copy()
    pa[:, 4] = g_rect[:, 4]
    l2 = np.maximum(l3, pair_iou(xywhr_to_quad(pa), g_quad, backend))
    ar_g = g_rect[:, 2] / np.maximum(g_rect[:, 3], 1e-9)
    sq = ar_g < 1.3
    if sq.any():
        pb = pa[sq].copy()
        pb[:, 2], pb[:, 3] = pa[sq, 3], pa[sq, 2]
        l2[sq] = np.maximum(l2[sq], pair_iou(xywhr_to_quad(pb), g_quad[sq], backend))
    pc = g_rect.copy()
    pc[:, 0], pc[:, 1] = p_rect[:, 0], p_rect[:, 1]
    l0 = np.maximum(l2, pair_iou(xywhr_to_quad(pc), g_quad, backend))
    return {"L0": l0, "L2": l2, "L3": l3}


# ----------------------------------------------------------------------------- per-image IoU matrices
def image_ladder_matrices(det_xywhr, det_cls, gt_p8, gt_cls, backend="auto") -> Dict[str, np.ndarray]:
    """Dense (D, G) matrices per level; zero for different classes or non-overlapping prefilter."""
    D, G = len(det_cls), len(gt_cls)
    mats = {k: np.zeros((D, G)) for k in LEVELS}
    if D == 0 or G == 0:
        return mats
    pr = canon_xywhr(det_xywhr)
    gr = poly8_to_rect(gt_p8)
    gq = np.asarray(gt_p8, float).reshape(-1, 4, 2)
    diag_p = np.hypot(pr[:, 2], pr[:, 3])
    diag_g = np.hypot(gr[:, 2], gr[:, 3])
    dist = np.hypot(pr[:, None, 0] - gr[None, :, 0], pr[:, None, 1] - gr[None, :, 1])
    reach = np.maximum(diag_g[None, :], 0.5 * (diag_p[:, None] + diag_g[None, :])) + 1e-6
    cand = (det_cls[:, None] == gt_cls[None, :]) & (dist <= reach)
    di, gi = np.nonzero(cand)
    if len(di) == 0:
        return mats
    res = ladder_iou_pairs(pr[di], gr[gi], gq[gi], backend)
    for k in LEVELS:
        mats[k][di, gi] = res[k]
    return mats


# ----------------------------------------------------------------------------- COCO-style evaluator
def _match_img(ious: np.ndarray, dt_area: np.ndarray, gt_ignore: np.ndarray, rng: Tuple[float, float]):
    """Faithful COCO evaluateImg for one (image, class, area range). ious (D,G), dets score-sorted.
    Returns dtm (T,D) matched gt idx or -1, dt_ig (T,D) bool."""
    T, D, G = len(IOU_THRS), ious.shape[0], ious.shape[1]
    g_order = np.argsort(gt_ignore.astype(int), kind="mergesort")
    ious = ious[:, g_order] if G else ious
    gig = gt_ignore[g_order]
    dtm = -np.ones((T, D), dtype=np.int64)
    dtig = np.zeros((T, D), dtype=bool)
    for ti, t in enumerate(IOU_THRS):
        gtm = np.zeros(G, dtype=bool)
        thr_eff = min(t, 1 - 1e-10)
        for d in range(D):
            best, m = thr_eff, -1
            # only GTs that can pass the threshold matter; order (non-ignored first) preserved
            for g in np.flatnonzero(ious[d] >= thr_eff):
                if gtm[g]:
                    continue
                if m > -1 and not gig[m] and gig[g]:
                    break
                if ious[d, g] < best:
                    continue
                best, m = ious[d, g], g
            if m == -1:
                continue
            dtig[ti, d] = gig[m]
            dtm[ti, d] = g_order[m]
            gtm[m] = True
    s = np.sqrt(np.maximum(dt_area, 0.0))
    out_rng = (s < rng[0]) | (s >= rng[1])
    dtig |= (dtm < 0) & out_rng[None, :]
    return dtm, dtig


def _ap_from(scores, tps_mask, ig_mask, npig):
    """scores (N,), tps_mask (T,N), ig_mask (T,N). Returns AP per threshold (T,) or None."""
    if npig == 0:
        return None
    order = np.argsort(-scores, kind="mergesort")
    tps = tps_mask[:, order] & ~ig_mask[:, order]
    fps = ~tps_mask[:, order] & ~ig_mask[:, order]
    tp_c, fp_c = np.cumsum(tps, 1).astype(float), np.cumsum(fps, 1).astype(float)
    aps = np.zeros(len(IOU_THRS))
    for ti in range(len(IOU_THRS)):
        tp, fp = tp_c[ti], fp_c[ti]
        if len(tp) == 0:
            aps[ti] = 0.0
            continue
        rc = tp / npig
        pr = tp / np.maximum(tp + fp, np.spacing(1))
        pr = np.maximum.accumulate(pr[::-1])[::-1]
        idx = np.searchsorted(rc, REC_PTS, side="left")
        q = np.where(idx < len(pr), pr[np.minimum(idx, len(pr) - 1)], 0.0)
        aps[ti] = q.mean()
    return aps


def evaluate_ladder(images: List[dict], n_cls: int, max_det: int = 1500, min_gt_side: float = 2.0, backend="auto") -> Dict:
    """images: list of {det_xywhr (D,5), det_cls (D,), det_score (D,), gt_p8 (G,8), gt_cls (G,)}.
    Returns {level: {bin: {AP, AP50, AP75}}} plus GT-switch and max-matching diagnostics."""
    bins = dict(SIZE_BINS)
    bins.update({f"vt_{k}": None for k in AR_BINS})
    acc = {lv: {b: {c: {"s": [], "tp": [], "ig": [], "npig": 0} for c in range(n_cls)} for b in bins} for lv in LEVELS}
    switch = {"L0": [0, 0], "L2": [0, 0]}  # [switched, both_matched] at IoU 0.5, bin all
    for im in images:
        dx, dc, ds = im["det_xywhr"], im["det_cls"], im["det_score"]
        gp, gc = im["gt_p8"], im["gt_cls"]
        mats = image_ladder_matrices(dx, dc, gp, gc, backend)
        g_rect = poly8_to_rect(gp) if len(gc) else np.zeros((0, 5))
        g_area = np.array([_poly_area([tuple(p) for p in q]) for q in np.asarray(gp, float).reshape(-1, 4, 2)]) if len(gc) else np.zeros(0)
        g_side = np.sqrt(g_area)
        g_ar = g_rect[:, 2] / np.maximum(g_rect[:, 3], 1e-9) if len(gc) else np.zeros(0)
        d_rect = canon_xywhr(dx) if len(dc) else np.zeros((0, 5))
        d_area = d_rect[:, 2] * d_rect[:, 3] if len(dc) else np.zeros(0)
        for c in np.unique(np.concatenate([dc, gc]).astype(int)) if (len(dc) + len(gc)) else []:
            di = np.flatnonzero(dc == c)
            di = di[np.argsort(-ds[di], kind="mergesort")][:max_det]
            gi = np.flatnonzero(gc == c)
            matched_at = {}
            for b, rng in bins.items():
                if rng is None:
                    arname = b[3:]
                    lo, hi = AR_BINS[arname]
                    ig = ~((g_side >= min_gt_side) & (g_side < 8.0) & (g_ar >= lo) & (g_ar < hi))
                    rng_eff = (0.0, 8.0)
                else:
                    ig = ~((g_side >= max(min_gt_side, rng[0])) & (g_side < rng[1]))
                    rng_eff = rng
                ig_c = ig[gi]
                for lv in LEVELS:
                    ious = mats[lv][np.ix_(di, gi)]
                    dtm, dtig = _match_img(ious, d_area[di], ig_c, rng_eff)
                    a = acc[lv][b][c]
                    a["s"].append(ds[di])
                    a["tp"].append(dtm >= 0)
                    a["ig"].append(dtig)
                    a["npig"] += int((~ig_c).sum())
                    if b == "all":
                        matched_at[lv] = dtm[0]
            if "L3" in matched_at:
                m3 = matched_at["L3"]
                for lv in ("L0", "L2"):
                    both = (m3 >= 0) & (matched_at[lv] >= 0)
                    switch[lv][0] += int((both & (m3 != matched_at[lv])).sum())
                    switch[lv][1] += int(both.sum())
    out = {}
    for lv in LEVELS:
        out[lv] = {}
        for b in bins:
            per_c = []
            for c in range(n_cls):
                a = acc[lv][b][c]
                if a["npig"] == 0:
                    continue
                s = np.concatenate(a["s"]) if a["s"] else np.zeros(0)
                T = len(IOU_THRS)
                tp = np.concatenate(a["tp"], 1) if a["tp"] else np.zeros((T, 0), bool)
                ig = np.concatenate(a["ig"], 1) if a["ig"] else np.zeros((T, 0), bool)
                per_c.append(_ap_from(s, tp, ig, a["npig"]))
            if per_c:
                arr = np.stack(per_c)
                out[lv][b] = {"AP": float(arr.mean()), "AP50": float(arr[:, 0].mean()), "AP75": float(arr[:, 5].mean()), "n_cls": len(per_c)}
            else:
                out[lv][b] = None
    out["gt_switch_rate_vs_L3"] = {lv: (switch[lv][0] / switch[lv][1] if switch[lv][1] else None) for lv in switch}
    return out


def attribution(res: Dict) -> Dict:
    out = {}
    for b in res["L3"]:
        if not all(res[lv].get(b) for lv in LEVELS):
            continue
        a0, a2, a3 = (res[lv][b]["AP"] for lv in LEVELS)
        out[b] = {"centre_loss": 1.0 - a0, "size_loss": a0 - a2, "orientation_loss": a2 - a3}
    return out


# ----------------------------------------------------------------------------- self-test
def self_test():
    rng = np.random.default_rng(0)
    sq = np.array([[0, 0, 10, 10, 0.0]])
    # 1. geometry
    assert abs(convex_iou_py(xywhr_to_quad(sq)[0], xywhr_to_quad(sq)[0]) - 1) < 1e-9
    sh = np.array([[1, 0, 10, 10, 0.0]])
    assert abs(convex_iou_py(xywhr_to_quad(sq)[0], xywhr_to_quad(sh)[0]) - 9 / 11) < 1e-9
    r45 = np.array([[0, 0, 10, 10, math.pi / 4]])
    assert abs(convex_iou_py(xywhr_to_quad(sq)[0], xywhr_to_quad(r45)[0]) - (math.sqrt(2) / 2)) < 1e-6
    far = np.array([[50, 0, 10, 10, 0.0]])
    assert convex_iou_py(xywhr_to_quad(sq)[0], xywhr_to_quad(far)[0]) == 0.0
    # 90-degree equivalence after canonicalisation
    a = canon_xywhr(np.array([[3, 4, 2, 10, 0.3]]))
    b = canon_xywhr(np.array([[3, 4, 10, 2, 0.3 + math.pi / 2]]))
    assert np.allclose(a, b, atol=1e-9), (a, b)
    # 2. round-4 critic counter-examples are now monotone
    g = canon_xywhr(np.array([[0, 0, 10, 2, 0.0]]))
    p = canon_xywhr(np.array([[3, 1.5, 10, 2, math.pi / 4]]))
    r = ladder_iou_pairs(p, g, xywhr_to_quad(g), backend="py")
    assert r["L0"][0] >= r["L2"][0] >= r["L3"][0] > 0.1
    g = canon_xywhr(np.array([[0, 0, 4, 4, 0.0]]))
    p = canon_xywhr(np.array([[1.5, 0, 7, 4, 0.0]]))
    r = ladder_iou_pairs(p, g, xywhr_to_quad(g), backend="py")
    assert r["L0"][0] >= r["L2"][0] >= r["L3"][0]
    # 3. random monotonicity
    G = canon_xywhr(np.column_stack([rng.uniform(0, 20, 300), rng.uniform(0, 20, 300), rng.uniform(2, 12, 300), rng.uniform(2, 12, 300), rng.uniform(-1.6, 1.6, 300)]))
    P = canon_xywhr(G + np.column_stack([rng.normal(0, 1.5, 300), rng.normal(0, 1.5, 300), rng.normal(0, 1, 300), rng.normal(0, 1, 300), rng.normal(0, 0.4, 300)]) * [1, 1, 1, 1, 1])
    P[:, 2:4] = np.maximum(P[:, 2:4], 0.5)
    P = canon_xywhr(P)
    r = ladder_iou_pairs(P, G, xywhr_to_quad(G), backend="py")
    assert np.all(r["L0"] >= r["L2"] - 1e-12) and np.all(r["L2"] >= r["L3"] - 1e-12)
    # 4. shapely cross-check if available
    try:
        import shapely  # noqa: F401

        r_sh = ladder_iou_pairs(P, G, xywhr_to_quad(G), backend="shapely")
        maxd = max(float(np.abs(r_sh[k] - r[k]).max()) for k in LEVELS)
        assert maxd < 1e-6, maxd
        sh_note = f"shapely_max_diff={maxd:.1e}"
    except ImportError:
        sh_note = "shapely_absent(py backend only)"

    # 5. evaluator: synthetic dataset, elongated tiny + small objects
    def make_images(n_img=40, jitter=None, seed=1):
        rg = np.random.default_rng(seed)
        ims = []
        for _ in range(n_img):
            k = 8
            gtx = np.column_stack([rg.uniform(20, 780, k), rg.uniform(20, 780, k), rg.uniform(5, 7.5, k) * 1.0, rg.uniform(2, 3, k), rg.uniform(-1.5, 1.5, k)])
            big = np.column_stack([rg.uniform(20, 780, 3), rg.uniform(20, 780, 3), rg.uniform(20, 28, 3), rg.uniform(14, 20, 3), rg.uniform(-1.5, 1.5, 3)])
            gx = canon_xywhr(np.vstack([gtx, big]))
            gc = rg.integers(0, 2, len(gx))
            dx = gx.copy()
            if jitter == "centre":
                dx[:, 0] += 1.2
            elif jitter == "size":
                dx[:, 2] *= 1.6
            elif jitter == "angle":
                dx[:, 4] += 0.6
            ims.append({"det_xywhr": dx, "det_cls": gc.copy(), "det_score": rg.uniform(0.3, 1.0, len(gx)), "gt_p8": xywhr_to_quad(gx).reshape(-1, 8), "gt_cls": gc})
        return ims

    perfect = evaluate_ladder(make_images(), n_cls=2, backend="py")
    for lv in LEVELS:
        for b in ("all", "vt", "s"):
            assert abs(perfect[lv][b]["AP"] - 1.0) < 1e-9, (lv, b, perfect[lv][b])
    rc = evaluate_ladder(make_images(jitter="centre"), n_cls=2, backend="py")
    assert rc["L0"]["vt"]["AP"] < 0.9 and abs(rc["L2"]["vt"]["AP"] - rc["L0"]["vt"]["AP"]) < 1e-9 and abs(rc["L3"]["vt"]["AP"] - rc["L2"]["vt"]["AP"]) < 1e-9
    rs = evaluate_ladder(make_images(jitter="size"), n_cls=2, backend="py")
    assert abs(rs["L0"]["vt"]["AP"] - 1.0) < 1e-9 and rs["L2"]["vt"]["AP"] < 0.9
    ra = evaluate_ladder(make_images(jitter="angle"), n_cls=2, backend="py")
    assert abs(ra["L0"]["vt"]["AP"] - 1.0) < 1e-9 and abs(ra["L2"]["vt"]["AP"] - 1.0) < 1e-9 and ra["L3"]["vt"]["AP"] < 0.9
    # 6. relabelling GT by 90 degrees changes nothing
    ims = make_images(jitter="angle", seed=3)
    ims2 = []
    for im in ims:
        q = im["gt_p8"].reshape(-1, 4, 2)
        ims2.append(dict(im, gt_p8=np.roll(q, 1, axis=1).reshape(-1, 8)))
    a1 = evaluate_ladder(ims, n_cls=2, backend="py")
    a2 = evaluate_ladder(ims2, n_cls=2, backend="py")
    for lv in LEVELS:
        assert abs(a1[lv]["vt"]["AP"] - a2[lv]["vt"]["AP"]) < 1e-9
    print(
        "E1_LADDER SELF-TEST PASSED: geometry(4), canon90, critic_counterexamples(2), random_monotone(300), "
        f"{sh_note}, evaluator(perfect/centre/size/angle isolate), relabel90_invariant; "
        f"centre-jitter vt AP_L0={rc['L0']['vt']['AP']:.3f}, size-jitter vt AP_L2={rs['L2']['vt']['AP']:.3f}, angle-jitter vt AP_L3={ra['L3']['vt']['AP']:.3f}"
    )


# ----------------------------------------------------------------------------- Colab runner
def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for ch in iter(lambda: fh.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def discover_c0(roots: List[Path]) -> Dict[str, Path]:
    found = {}
    for root in roots:
        if not root.exists():
            continue
        for ep in (24, 48):
            for s in (29, 43, 61):
                name = f"C0_s{s}_ep{ep}"
                if name in found:
                    continue
                for cand in (root / name / "last.pt", root / name / "train" / "weights" / "last.pt"):
                    if cand.exists():
                        found[name] = cand
                        break
    return found


def run_colab(args):
    import torch

    sys.path.insert(0, str(SCRIPT_DIR))
    repo = Path(args.repo)
    sys.path.insert(0, str(repo / "scripts/c11"))
    sys.path.insert(0, str(repo / "scripts/c11x"))
    import aitodr_data as ad
    import aitodr_evalkit as ek
    import c11_bootstrap as cb
    import ultralytics
    import stage2_s17_diag as sd

    assert ultralytics.__version__ == "8.4.174"
    assert torch.cuda.is_available()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    xv = ad.xview_stems()
    exclude = xv["trainval"] | xv["test"]
    infos = sd._load_gt_safe(ek, Path(args.val_labels), Path(args.val_images), exclude)
    stems = [i["stem"] for i in infos]
    paths = [str(Path(args.val_images) / f"{s}.png") for s in stems]
    class_to_id = {c: i for i, c in enumerate(ek.CLASSES)}
    gt_by_stem = {i["stem"]: sd._extract_poly8_gt(i, Path(args.val_labels), class_to_id) for i in infos}
    n_cls = len(ek.CLASSES)

    ckpts = discover_c0([Path(r) for r in args.ckpt_roots])
    if args.only:
        ckpts = {k: v for k, v in ckpts.items() if k in set(args.only)}
    print(f"E1: found {len(ckpts)} C0 checkpoints: {sorted(ckpts)}", flush=True)
    res = {
        "schema": "e1-ladder/v1",
        "code_sha256": sha256_file(Path(__file__)),
        "gpu": torch.cuda.get_device_name(0),
        "n_val_images": len(infos),
        "max_det": args.max_det,
        "min_gt_side": args.min_gt_side,
        "gate_tol_pp": args.gate_tol_pp,
        "runs": {},
        "test_access": False,
    }
    out_json = out_dir / args.out_name
    for name, pt in sorted(ckpts.items()):
        t0 = time.monotonic()
        raw = sd._decode_full_raw_arm(pt, paths, stems, batch=8)
        run = {"checkpoint_sha256": sha256_file(pt), "heads": {}}
        for head, bkey, skey, use_nms in (("e2e", "o2o_boxes", "o2o_scores", False), ("nms", "o2m_boxes", "o2m_scores", True)):
            preds, _ = sd._pool_to_preds_and_decompose(raw[bkey], raw[skey], infos, gt_by_stem, apply_nms=use_nms)
            official, _ = sd._eval_preds_official(preds, infos, ek, cb)
            images = []
            for info in infos:
                p8, c_idx, sc, bx = preds[info["stem"]]
                gp, gc = gt_by_stem[info["stem"]]
                images.append({"det_xywhr": bx, "det_cls": c_idx, "det_score": sc, "gt_p8": gp, "gt_cls": gc})
            lad = evaluate_ladder(images, n_cls=n_cls, max_det=args.max_det, min_gt_side=args.min_gt_side)
            gate = {}
            for ok, lk in (("AP", "all"), ("AP_vt", "vt"), ("AP_t", "t"), ("AP_s", "s")):
                if ok in official and lad["L3"].get(lk):
                    gate[ok] = round((lad["L3"][lk]["AP"] - official[ok]) * 100, 4)
            gate_pass = bool(gate) and all(abs(v) <= args.gate_tol_pp for v in gate.values())
            run["heads"][head] = {
                "official": official,
                "ladder": lad,
                "attribution": attribution(lad) if gate_pass else None,
                "gate_diff_pp": gate,
                "gate_pass": gate_pass,
            }
            print(f"  {name}/{head}: gate_pass={gate_pass} diff_pp={gate} vt L0/L2/L3 AP="
                  f"{[round(lad[l]['vt']['AP']*100, 2) if lad[l].get('vt') else None for l in LEVELS]}", flush=True)
        run["sec"] = round(time.monotonic() - t0, 1)
        res["runs"][name] = run
        out_json.write_text(json.dumps(res, indent=2), encoding="utf-8")
        if args.drive_out:
            dst = Path(args.drive_out)
            dst.mkdir(parents=True, exist_ok=True)
            (dst / args.out_name).write_text(json.dumps(res, indent=2), encoding="utf-8")
        if args.smoke:
            print("E1 SMOKE: stopped after first checkpoint (inspect gate before full run).", flush=True)
            break
    res["complete"] = (not args.smoke) and len(res["runs"]) == len(ckpts)
    out_json.write_text(json.dumps(res, indent=2), encoding="utf-8")
    if args.drive_out:
        (Path(args.drive_out) / args.out_name).write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"E1 DONE: {out_json}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="first checkpoint only")
    ap.add_argument("--repo", default="/content/stage_repo")
    ap.add_argument("--val-images", default="/content/aitodr/yolo_woX/images/val")
    ap.add_argument("--val-labels", default="/content/aitodr/labels_dota_val")
    ap.add_argument("--ckpt-roots", nargs="+", default=[])
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--max-det", type=int, default=1500)
    ap.add_argument("--min-gt-side", type=float, default=2.0)
    ap.add_argument("--gate-tol-pp", type=float, default=0.3)
    ap.add_argument("--out", default="/content/q1_e1_ladder")
    ap.add_argument("--drive-out", default=None)
    ap.add_argument("--out-name", default="E1_LADDER.json")
    a = ap.parse_args()
    if a.self_test:
        self_test()
        return
    run_colab(a)


if __name__ == "__main__":
    main()
