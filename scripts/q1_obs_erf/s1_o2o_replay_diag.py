"""Zero-training checkpoint replay diagnostic for the S1 e2e-vs-nms split.

Follows the pre-locked protocol from experiments/q1-obs-erf/s1_results/CODEX_S1_AUDIT.md:
Replays the 5 saved S1 checkpoints (anchor_A2_s4, blind_C1..C4) on the exact same
val split (936 images, 12,003 GT, test firewall enforced) using the SAME o2o
prediction pool under 3 conditions:
  1. orig_e2e     : unmodified o2o end-to-end predictions (parity gate: +/-0.0001 AP)
  2. o2o_rot_nms  : rotated NMS applied directly to the o2o prediction pool
  3. o2o_oracle   : IoU-oracle score reranking on val keeping boxes & classes fixed
                    (diagnostic ceiling only, NOT a deployable result)

Pre-locked gates (relative to baseline e2e):
  - Parity gate   : |orig_e2e.AP - recorded_s1_e2e.AP| <= 0.0001
  - GO rank/dup   : NMS or oracle closes >=80% of (baseline - erf_obs) AP gap,
                    residual <= 0.002 AP, AP_vt deficit <= 0.002
  - KILL calib    : both interventions leave residual >= 0.010 AP
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch


def obb_iou_matrix_xywhr(boxes1: np.ndarray, boxes2: np.ndarray) -> np.ndarray:
    """Compute rotated IoU matrix between two (N,5) and (M,5) xywhr arrays using Ultralytics batch_probiou/shapely."""
    from shapely.geometry import Polygon

    def xywhr_to_poly(b):
        cx, cy, w, h, r = float(b[0]), float(b[1]), float(b[2]), float(b[3]), float(b[4])
        cos_r, sin_r = np.cos(r), np.sin(r)
        dx = w * 0.5
        dy = h * 0.5
        corners = np.array([[-dx, -dy], [dx, -dy], [dx, dy], [-dx, dy]], dtype=np.float64)
        rot = np.array([[cos_r, -sin_r], [sin_r, cos_r]], dtype=np.float64)
        pts = corners @ rot.T + np.array([cx, cy])
        return Polygon(pts)

    n, m = len(boxes1), len(boxes2)
    out = np.zeros((n, m), dtype=np.float32)
    if n == 0 or m == 0:
        return out
    p1 = [xywhr_to_poly(b) for b in boxes1]
    p2 = [xywhr_to_poly(b) for b in boxes2]
    a1 = np.array([p.area for p in p1], dtype=np.float64)
    a2 = np.array([p.area for p in p2], dtype=np.float64)
    for i in range(n):
        if a1[i] <= 0:
            continue
        b1 = p1[i].bounds
        for j in range(m):
            if a2[j] <= 0:
                continue
            b2 = p2[j].bounds
            if b1[2] <= b2[0] or b2[2] <= b1[0] or b1[3] <= b2[1] or b2[3] <= b1[1]:
                continue
            inter = p1[i].intersection(p2[j]).area
            if inter > 0:
                union = a1[i] + a2[j] - inter
                out[i, j] = float(inter / max(union, 1e-12))
    return out


def polys_to_iou_vs_gt(pred_polys: np.ndarray, pred_cls: np.ndarray, gt_polys: np.ndarray, gt_cls: np.ndarray) -> np.ndarray:
    """For each prediction, return max exact polygon IoU against same-class GT in the image."""
    from shapely.geometry import Polygon

    n = len(pred_polys)
    max_iou = np.zeros(n, dtype=np.float32)
    if n == 0 or len(gt_polys) == 0:
        return max_iou

    gt_objs = []
    for p, c in zip(gt_polys, gt_cls):
        poly = Polygon(np.asarray(p, dtype=np.float64).reshape(4, 2))
        if not poly.is_valid:
            poly = poly.buffer(0)
        gt_objs.append((int(c), poly, poly.area, poly.bounds))

    for i in range(n):
        c = int(pred_cls[i])
        poly = Polygon(np.asarray(pred_polys[i], dtype=np.float64).reshape(4, 2))
        if not poly.is_valid:
            poly = poly.buffer(0)
        area = poly.area
        if area <= 0:
            continue
        b1 = poly.bounds
        best = 0.0
        for gc, gpoly, garea, b2 in gt_objs:
            if gc != c or garea <= 0:
                continue
            if b1[2] <= b2[0] or b2[2] <= b1[0] or b1[3] <= b2[1] or b2[3] <= b1[1]:
                continue
            inter = poly.intersection(gpoly).area
            if inter > 0:
                iou = inter / max(area + garea - inter, 1e-12)
                if iou > best:
                    best = iou
        max_iou[i] = float(best)
    return max_iou


def _index_fourth(fourth, idx):
    if fourth is None:
        return None
    if isinstance(fourth, np.ndarray) and len(fourth) > 0:
        return fourth[idx]
    return fourth


def apply_rotated_nms_per_class(polys: np.ndarray, cls: np.ndarray, conf: np.ndarray, fourth, iou_thr: float = 0.7):
    """Apply exact Shapely rotated-polygon NMS (class-wise, descending conf) on an o2o prediction pool."""
    from shapely.geometry import Polygon

    n = len(conf)
    if n == 0:
        return polys, cls, conf, fourth

    keep_all = []
    for c in np.unique(cls):
        idx = np.where(cls == c)[0]
        order = idx[np.argsort(-conf[idx])]
        kept_geoms = []
        for i in order:
            poly = Polygon(np.asarray(polys[i], dtype=np.float64).reshape(4, 2))
            if not poly.is_valid:
                poly = poly.buffer(0)
            area = poly.area
            if area <= 0:
                continue
            b1 = poly.bounds
            suppressed = False
            for gpoly, garea, b2 in kept_geoms:
                if b1[2] <= b2[0] or b2[2] <= b1[0] or b1[3] <= b2[1] or b2[3] <= b1[1]:
                    continue
                inter = poly.intersection(gpoly).area
                if inter > 0 and (inter / max(area + garea - inter, 1e-12)) > iou_thr:
                    suppressed = True
                    break
            if not suppressed:
                keep_all.append(i)
                kept_geoms.append((poly, area, b1))

    if not keep_all:
        empty_idx = np.zeros((0,), dtype=np.int64)
        return polys[empty_idx], cls[empty_idx], conf[empty_idx], _index_fourth(fourth, empty_idx)
    keep = np.asarray(keep_all, dtype=np.int64)
    keep = keep[np.argsort(-conf[keep])]
    return polys[keep], cls[keep], conf[keep], _index_fourth(fourth, keep)


def load_dota_gt_polys(label_path: Path, class_to_id: dict):
    """Parse exact 8-coord DOTA ground-truth polygons & class ids from val_labels/<stem>.txt."""
    polys, clss = [], []
    if not label_path.exists():
        return np.zeros((0, 8), dtype=np.float64), np.zeros((0,), dtype=np.int64)
    for line in label_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = line.strip().split()
        if len(parts) < 9:
            continue
        cname = parts[8]
        if cname not in class_to_id:
            continue
        try:
            coords = [float(x) for x in parts[:8]]
        except ValueError:
            continue
        polys.append(coords)
        clss.append(class_to_id[cname])
    if not polys:
        return np.zeros((0, 8), dtype=np.float64), np.zeros((0,), dtype=np.int64)
    return np.asarray(polys, dtype=np.float64), np.asarray(clss, dtype=np.int64)


def eval_preds_dict(preds: dict, infos: list, ek, cb, backend: str = "auto") -> dict:
    stats, _ = cb.evaluate_with_cache(infos, ek.predictions_to_results_fast(preds, infos), backend=backend)
    return {k: float(stats[k]) for k in ("AP", "AP50", "AP75", "AP_vt", "AP_t", "AP_s", "AP_m") if k in stats}


def extract_o2o_pool(weights: Path, paths: list, cp, ek, device=0, batch=8) -> dict:
    """Run o2o head (nms=False) with exact official EVAL args from c11_pipeline."""
    from ultralytics import YOLO

    model = YOLO(str(weights))
    preds = {}
    for k in range(0, len(paths), 256):
        res = model.predict(
            paths[k : k + 256],
            stream=True,
            verbose=False,
            device=device,
            batch=batch,
            nms=False,
            **cp.EVAL,
        )
        preds.update(ek.ultralytics_results_to_preds_fast(res))
    return preds


def run_checkpoint_replay(name: str, weights: Path, infos: list, paths: list, val_labels_dir: Path, cp, ek, cb, iou_thr: float = 0.7) -> dict:
    t0 = time.time()
    preds_orig = extract_o2o_pool(weights, paths, cp, ek)
    t_pred = time.time() - t0

    # Condition 1: original e2e
    m_orig = eval_preds_dict(preds_orig, infos, ek, cb)

    # Condition 2: rotated NMS on exact same o2o pool
    preds_nms = {}
    kept_ratios = []
    for stem, (polys, cls, conf, fourth) in preds_orig.items():
        p2, c2, s2, f2 = apply_rotated_nms_per_class(polys, cls, conf, fourth, iou_thr=iou_thr)
        preds_nms[stem] = (p2, c2, s2, f2)
        if len(conf) > 0:
            kept_ratios.append(len(s2) / len(conf))
    m_nms = eval_preds_dict(preds_nms, infos, ek, cb)

    # Condition 3: IoU-oracle reranking on exact same o2o pool (boxes & classes untouched)
    class_to_id = {c: i for i, c in enumerate(ek.CLASSES)}
    preds_oracle = {}
    for stem, (polys, cls, conf, fourth) in preds_orig.items():
        gt_polys, gt_cls = load_dota_gt_polys(val_labels_dir / f"{stem}.txt", class_to_id)
        oracle_scores = polys_to_iou_vs_gt(polys, cls, gt_polys, gt_cls)
        reranked = oracle_scores + 1e-6 * conf.astype(np.float32)
        order = np.argsort(-reranked)
        preds_oracle[stem] = (polys[order], cls[order], reranked[order], _index_fourth(fourth, order))
    m_oracle = eval_preds_dict(preds_oracle, infos, ek, cb)

    return {
        "name": name,
        "weights": str(weights),
        "predict_seconds": round(t_pred, 1),
        "o2o_nms_iou_thr": iou_thr,
        "mean_kept_fraction_after_nms": round(float(np.mean(kept_ratios)) if kept_ratios else 1.0, 4),
        "orig_e2e": m_orig,
        "o2o_rot_nms": m_nms,
        "o2o_oracle": m_oracle,
    }


def evaluate_gates(rep: dict, recorded_s1: dict) -> dict:
    """Apply the pre-locked CODEX_S1_AUDIT.md Go/Kill numerical gates."""
    gates = {"parity_checks": {}, "parity_passed": True}
    # Check parity against S1_SEED4_FULL_RESULTS.json
    rec_map = {"anchor_A2_s4": recorded_s1["anchor_A2_s4"]["e2e"]}
    for code, entry in recorded_s1["arms"].items():
        rec_map[entry["arm"]] = entry["eval_val"]["e2e"]

    for arm_name, rec_m in rec_map.items():
        if arm_name in rep:
            diff = abs(rep[arm_name]["orig_e2e"]["AP"] - rec_m["AP"])
            ok = diff <= 0.0001
            gates["parity_checks"][arm_name] = {"abs_diff_AP": round(diff, 7), "pass": ok}
            if not ok:
                gates["parity_passed"] = False

    if "baseline" in rep and "erf_obs" in rep:
        base_ap = rep["baseline"]["orig_e2e"]["AP"]
        base_vt = rep["baseline"]["orig_e2e"]["AP_vt"]
        erf_orig = rep["erf_obs"]["orig_e2e"]["AP"]
        gap_orig = base_ap - erf_orig

        summary = {"gap_orig_AP": round(gap_orig, 6)}
        for cond in ("o2o_rot_nms", "o2o_oracle"):
            # Apply the SAME intervention to baseline as well (fair paired comparison per Codex audit)
            b_c = rep["baseline"][cond]["AP"]
            e_c = rep["erf_obs"][cond]["AP"]
            b_vt_c = rep["baseline"][cond]["AP_vt"]
            e_vt_c = rep["erf_obs"][cond]["AP_vt"]
            residual_paired = b_c - e_c
            residual_vs_orig_base = base_ap - e_c
            closed_frac = (gap_orig - residual_paired) / max(gap_orig, 1e-9)
            summary[cond] = {
                "baseline_AP": round(b_c, 6),
                "erf_obs_AP": round(e_c, 6),
                "residual_paired_AP": round(residual_paired, 6),
                "residual_vs_orig_base_AP": round(residual_vs_orig_base, 6),
                "closed_fraction": round(closed_frac, 4),
                "ap_vt_deficit_paired": round(b_vt_c - e_vt_c, 6),
            }

        best_res = min(summary["o2o_rot_nms"]["residual_paired_AP"], summary["o2o_oracle"]["residual_paired_AP"])
        best_closed = max(summary["o2o_rot_nms"]["closed_fraction"], summary["o2o_oracle"]["closed_fraction"])
        best_vt_def = min(summary["o2o_rot_nms"]["ap_vt_deficit_paired"], summary["o2o_oracle"]["ap_vt_deficit_paired"])

        if not gates["parity_passed"]:
            verdict = "STOP_PARITY_MISMATCH"
        elif best_closed >= 0.80 and best_res <= 0.002 and best_vt_def <= 0.002:
            verdict = "GO_RANKING_OR_DUPLICATE_FIX"
        elif best_res >= 0.010:
            verdict = "KILL_CALIBRATION_ONLY_INVESTIGATE_LOCALIZATION"
        else:
            verdict = "INCONCLUSIVE_MIXED_CAUSE"
        summary["verdict"] = verdict
        gates["erf_vs_baseline_gate"] = summary
    return gates


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--repo", default="/content/stage_repo")
    p.add_argument("--val-images", default="/content/aitodr/yolo_woX/images/val")
    p.add_argument("--val-labels", default="/content/aitodr/labels_dota_val")
    p.add_argument("--anchor", default="/content/stage_repo/experiments/runs-woX/c11_A2_s4/weights/last.pt")
    p.add_argument("--batch-dir", default="/content/drive/MyDrive/NCKH/repo/NCKH/experiments/q1_smoke_s1/batch_s4_ep4")
    p.add_argument("--recorded-json", default="/content/drive/MyDrive/NCKH/repo/NCKH/experiments/q1_smoke_s1/batch_s4_ep4/S1_SEED4_FULL_RESULTS.json")
    p.add_argument("--iou-thr", type=float, default=0.7)
    p.add_argument("--out", default="/content/drive/MyDrive/NCKH/repo/NCKH/experiments/q1_smoke_s1/batch_s4_ep4/S1_O2O_REPLAY_DIAG.json")
    a = p.parse_args()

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
    print(f"Loaded val manifest: {len(infos)} images", flush=True)

    bdir = Path(a.batch_dir)
    ckpts = {
        "anchor_A2_s4": Path(a.anchor),
        "erf_obs": bdir / "blind_C1_s4" / "last.pt",
        "baseline": bdir / "blind_C2_s4" / "last.pt",
        "floor": bdir / "blind_C3_s4" / "last.pt",
        "angle3": bdir / "blind_C4_s4" / "last.pt",
    }

    replay = {}
    for name, w in ckpts.items():
        if not w.exists():
            # Fallback to local /content path if Drive copy omitted
            alt = Path("/content/q1_smoke_s1/batch_s4_ep4") / w.parent.name / "train/weights/last.pt"
            if alt.exists():
                w = alt
        if not w.exists():
            raise FileNotFoundError(f"Missing checkpoint for {name}: {w}")
        print(f"\n>>> Replaying {name}: {w}", flush=True)
        replay[name] = run_checkpoint_replay(name, w, infos, paths, Path(a.val_labels), cp, ek, cb, iou_thr=a.iou_thr)
        print(json.dumps({k: replay[name][k] for k in ("orig_e2e", "o2o_rot_nms", "o2o_oracle", "mean_kept_fraction_after_nms")}), flush=True)

    recorded = json.loads(Path(a.recorded_json).read_text()) if Path(a.recorded_json).exists() else None
    gates = evaluate_gates(replay, recorded) if recorded else {}

    out_obj = {
        "protocol": "CODEX_S1_AUDIT zero-training o2o checkpoint replay (val ONLY, test=False)",
        "n_images": len(infos),
        "iou_thr": a.iou_thr,
        "replay": replay,
        "gates": gates,
    }
    out_path = Path(a.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out_obj, indent=2))
    print("\n=== GATES ===", flush=True)
    print(json.dumps(gates, indent=2), flush=True)
    print(f"Saved replay diagnostic to {out_path}", flush=True)


if __name__ == "__main__":
    main()
