"""Step-5 Paired T4 Gate Trainer, Preflight Smoke, Telemetry, Coverage & Decision Gate.

Arms:
  - `C0_Iso`      : Vanilla `OBB26` control (`seed=42`, `24ep`, `800px`, `batch=16`, A2 16px floor, decoupled clip 10.0)
  - `BoxLive_O2O` : Single-execution `one2one_cv2` live shared features (`one2one_cv3/4` detached),
                    exported back to ordinary `OBB26` post-train with zero additional inference computation.
  - `FullLive_O2O`: Registered for matched-state FPN gradient probes and downstream specificity control ONLY
                    (NOT trained inside the `<= 5.5h` paired pilot).

Implements all 6 Red-Team modifications from `step5_protocol.md` + all 17 Codex audit hardening fixes
without modifying any frozen files.
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import pickle
import shutil
import sys
import tempfile
import time
import types
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from stage2_s17_diag import (  # noqa: E402
    METRICS_7,
    _bootstrap_cache_diff,
    _eval_preds_official,
    _extract_poly8_gt,
    _load_gt_safe,
    _pool_to_preds_and_decompose,
    paired_scene_cluster_bootstrap,
    sanitize_json,
    sha256_model_and_buffers,
    write_json_strict,
    xywhr_to_poly8_np,
)
from stage4_step2_train import (  # noqa: E402
    collect_hardware_provenance,
    hash_backbone_0_to_10,
    install_step2_assigner_patch,
    measure_model_cost,
    seed_everything_before_init,
    sha256_file,
    validate_gpu_name_guard,
)
from step4b_ogc_replay import benchmark_alternating_latency  # noqa: E402
from step5_box_feature_route import (  # noqa: E402
    BoxLiveOBB26,
    attach_boxlive_head,
    build_matched_mock_trio,
    compare_obb_predictions_bit_exact,
    export_checkpoint_to_standard_obb26,
    partition_shared_vs_o2o_params,
    register_step5_modules_in_ultralytics,
    verify_single_execution_and_routing,
)

STEP5_ARMS = ("C0_Iso", "BoxLive_O2O", "FullLive_O2O")
PAIRED_GATE_ARMS = ("C0_Iso", "BoxLive_O2O")
LOCKED_SEED = 42
LOCKED_EPOCHS = 24
LOCKED_N_BOOT = 2000


def get_step5_spec(arm: str) -> Dict[str, Any]:
    specs = {
        "C0_Iso":       {"route_mode": "detached",  "imgsz": 800, "batch": 16, "iso_trunk": True},
        "BoxLive_O2O":  {"route_mode": "box_live",  "imgsz": 800, "batch": 16, "iso_trunk": True},
        "FullLive_O2O": {"route_mode": "full_live", "imgsz": 800, "batch": 16, "iso_trunk": True},
    }
    if arm not in specs:
        raise ValueError(f"Unknown Step-5 arm={arm!r}; expected one of {STEP5_ARMS}")
    return dict(specs[arm])


def _new_epoch_diag_state() -> Dict[str, Any]:
    return {
        "reg_max": None,
        "use_dfl": None,
        "bbox_loss_class": None,
        "o2m_weight_start": None,
        "o2m_weight_end": None,
        "o2o_weight_start": None,
        "o2o_weight_end": None,
        "criterion_updates": None,
        "opt_step_calls": 0,
        "opt_steps_taken": 0,
        "opt_steps_skipped": 0,
        "nonfinite_steps": 0,
        "nonfinite_shared_tensors": 0,
        "nonfinite_o2o_tensors": 0,
        "scaler_scales_before": [],
        "scaler_scales_after": [],
        "ema_updates": 0,
        "ema_updates_on_skipped": 0,
        "sh_pre_norms": [],
        "o2o_pre_norms": [],
        "sh_clip_coefs": [],
        "o2o_clip_coefs": [],
        "sh_clipped_count": 0,
        "o2o_clipped_count": 0,
        "fg_by_level": {"o2m": [0, 0, 0], "o2o": [0, 0, 0]},
        "weight_by_level": {"o2m": [0.0, 0.0, 0.0], "o2o": [0.0, 0.0, 0.0]},
    }


def _register_opt_step_hook_once(optimizer: torch.optim.Optimizer, counter: Dict[str, int]):
    if not getattr(optimizer, "_step5_post_hook_attached", False):
        def _hook(_opt, _args, _kwargs):
            counter["taken"] += 1

        optimizer.register_step_post_hook(_hook)
        setattr(optimizer, "_step5_post_hook_attached", True)
        setattr(optimizer, "_step5_counter_ref", counter)
    else:
        bound = getattr(optimizer, "_step5_counter_ref", None)
        if bound is not counter:
            raise RuntimeError("Optimizer post-hook called with a mismatched counter dict instance!")


def execute_instrumented_optimizer_step(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: Optional[Any],
    ema: Optional[Any],
    opt_step_counter: Dict[str, int],
    epoch_diag: Dict[str, Any],
    max_norm: float = 10.0,
) -> Dict[str, Any]:
    """Perform unscale -> pre-clip/nonfinite logging -> decoupled clip -> scaler.step/update -> EMA."""
    _register_opt_step_hook_once(optimizer, opt_step_counter)
    use_scaler = scaler is not None and bool(getattr(scaler, "is_enabled", lambda: True)())
    scale_before = float(scaler.get_scale()) if use_scaler else 1.0
    if use_scaler:
        scaler.unscale_(optimizer)

    sh_p, o2o_map = partition_shared_vs_o2o_params(model)
    o2o_p = [p for lst in o2o_map.values() for p in lst]

    nf_sh = sum(1 for p in sh_p if p.grad is not None and (not torch.isfinite(p.grad).all()))
    nf_o2o = sum(1 for p in o2o_p if p.grad is not None and (not torch.isfinite(p.grad).all()))
    if nf_sh + nf_o2o > 0:
        epoch_diag["nonfinite_steps"] += 1
        epoch_diag["nonfinite_shared_tensors"] += int(nf_sh)
        epoch_diag["nonfinite_o2o_tensors"] += int(nf_o2o)

    sh_n = float(torch.nn.utils.clip_grad_norm_(sh_p, max_norm=max_norm).item()) if sh_p else 0.0
    o2o_n = float(torch.nn.utils.clip_grad_norm_(o2o_p, max_norm=max_norm).item()) if o2o_p else 0.0

    if math.isfinite(sh_n):
        epoch_diag["sh_pre_norms"].append(sh_n)
        coef_sh = min(1.0, float(max_norm) / max(sh_n, 1e-12)) if sh_n > 0.0 else 1.0
        epoch_diag["sh_clip_coefs"].append(coef_sh)
        if sh_n > max_norm:
            epoch_diag["sh_clipped_count"] += 1
    if math.isfinite(o2o_n):
        epoch_diag["o2o_pre_norms"].append(o2o_n)
        coef_o2o = min(1.0, float(max_norm) / max(o2o_n, 1e-12)) if o2o_n > 0.0 else 1.0
        epoch_diag["o2o_clip_coefs"].append(coef_o2o)
        if o2o_n > max_norm:
            epoch_diag["o2o_clipped_count"] += 1

    taken_before = int(opt_step_counter["taken"])
    if use_scaler:
        scaler.step(optimizer)
        scaler.update()
        scale_after = float(scaler.get_scale())
    else:
        if nf_sh + nf_o2o == 0:
            optimizer.step()
        scale_after = 1.0
    did_step = int(opt_step_counter["taken"]) > taken_before

    epoch_diag["opt_step_calls"] += 1
    if did_step:
        epoch_diag["opt_steps_taken"] += 1
    else:
        epoch_diag["opt_steps_skipped"] += 1
    epoch_diag["scaler_scales_before"].append(scale_before)
    epoch_diag["scaler_scales_after"].append(scale_after)

    optimizer.zero_grad()
    if ema is not None:
        ema.update(model)
        epoch_diag["ema_updates"] += 1
        if not did_step:
            epoch_diag["ema_updates_on_skipped"] += 1

    return {
        "did_step": did_step,
        "scale_before": scale_before,
        "scale_after": scale_after,
        "nf_sh": nf_sh,
        "nf_o2o": nf_o2o,
        "sh_pre_norm": sh_n,
        "o2o_pre_norm": o2o_n,
    }


def summarize_epoch_diag(epoch: int, d: Dict[str, Any]) -> Dict[str, Any]:
    def _stats(vals: List[float]) -> Dict[str, Optional[float]]:
        if not vals:
            return {"mean": None, "p95": None, "max": None}
        arr = np.asarray(vals, dtype=np.float64)
        return {
            "mean": round(float(arr.mean()), 4),
            "p95": round(float(np.percentile(arr, 95.0)), 4),
            "max": round(float(arr.max()), 4),
        }

    n_calls = max(int(d["opt_step_calls"]), 1)
    sh_s = _stats(d["sh_pre_norms"])
    o2o_s = _stats(d["o2o_pre_norms"])
    scales_a = d["scaler_scales_after"]
    return {
        "epoch": int(epoch),
        "reg_max": d["reg_max"],
        "use_dfl": d["use_dfl"],
        "bbox_loss_class": d["bbox_loss_class"],
        "o2m_weight_start": d["o2m_weight_start"],
        "o2m_weight_end": d["o2m_weight_end"],
        "o2o_weight_start": d["o2o_weight_start"],
        "o2o_weight_end": d["o2o_weight_end"],
        "criterion_updates": d["criterion_updates"],
        "opt_step_calls": int(d["opt_step_calls"]),
        "opt_steps_taken": int(d["opt_steps_taken"]),
        "opt_steps_skipped": int(d["opt_steps_skipped"]),
        "nonfinite_steps": int(d["nonfinite_steps"]),
        "nonfinite_shared_tensors": int(d["nonfinite_shared_tensors"]),
        "nonfinite_o2o_tensors": int(d["nonfinite_o2o_tensors"]),
        "scaler_scale_min": min(scales_a) if scales_a else None,
        "scaler_scale_max": max(scales_a) if scales_a else None,
        "scaler_scale_end": scales_a[-1] if scales_a else None,
        "ema_updates": int(d["ema_updates"]),
        "ema_updates_on_skipped": int(d["ema_updates_on_skipped"]),
        "sh_pre_norm_mean": sh_s["mean"],
        "sh_pre_norm_p95": sh_s["p95"],
        "sh_pre_norm_max": sh_s["max"],
        "sh_clip_coef_mean": round(float(np.mean(d["sh_clip_coefs"])), 4) if d["sh_clip_coefs"] else None,
        "sh_clip_frac": round(float(d["sh_clipped_count"]) / n_calls, 4),
        "o2o_pre_norm_mean": o2o_s["mean"],
        "o2o_pre_norm_p95": o2o_s["p95"],
        "o2o_pre_norm_max": o2o_s["max"],
        "o2o_clip_coef_mean": round(float(np.mean(d["o2o_clip_coefs"])), 4) if d["o2o_clip_coefs"] else None,
        "o2o_clip_frac": round(float(d["o2o_clipped_count"]) / n_calls, 4),
        "fg_by_level_o2m": list(d["fg_by_level"]["o2m"]),
        "fg_by_level_o2o": list(d["fg_by_level"]["o2o"]),
        "weight_by_level_o2m": [round(float(x), 3) for x in d["weight_by_level"]["o2m"]],
        "weight_by_level_o2o": [round(float(x), 3) for x in d["weight_by_level"]["o2o"]],
    }


def _attach_branch_observer(branch_loss: Any, branch_name: str, diag_box: Dict[str, Any]):
    """Read-only assigner & feature-count observer reading `diag_box['current']` dynamically every step."""
    orig_assigner = branch_loss.assigner
    orig_loss = branch_loss.loss
    cur_counts: Dict[str, Optional[List[int]]] = {"c": None}

    def observed_assigner(*a, **kw):
        res = orig_assigner(*a, **kw)
        d = diag_box.get("current")
        cnts = cur_counts["c"]
        if d is not None and cnts is not None:
            _, _, target_scores, fg_mask, _ = res
            if fg_mask.shape[1] == sum(cnts):
                with torch.no_grad():
                    fg_b = fg_mask.bool()
                    w_tot = target_scores.sum(-1)
                    off = 0
                    for li, cnt in enumerate(cnts):
                        if li < len(d["fg_by_level"][branch_name]):
                            fg_l = fg_b[:, off : off + cnt]
                            w_l = w_tot[:, off : off + cnt][fg_l]
                            d["fg_by_level"][branch_name][li] += int(fg_l.sum().item())
                            d["weight_by_level"][branch_name][li] += float(w_l.sum().item())
                        off += cnt
        return res

    def observed_loss(preds, batch):
        if isinstance(preds, dict) and preds.get("feats") is not None:
            cur_counts["c"] = [int(f.shape[2]) * int(f.shape[3]) for f in preds["feats"]]
        else:
            cur_counts["c"] = None
        return orig_loss(preds, batch)

    branch_loss.assigner = observed_assigner
    branch_loss.loss = observed_loss


def _record_e2e_meta(e2e_loss: Any, diag_box: Dict[str, Any]):
    d = diag_box.get("current")
    if d is None:
        return
    o2o_branch = getattr(e2e_loss, "one2one", None)
    bbox_loss = getattr(o2o_branch, "bbox_loss", None) if o2o_branch is not None else None
    if d["reg_max"] is None and o2o_branch is not None:
        d["reg_max"] = int(getattr(o2o_branch, "reg_max", -1))
        d["use_dfl"] = bool(getattr(o2o_branch, "use_dfl", False))
        d["bbox_loss_class"] = type(bbox_loss).__name__ if bbox_loss is not None else None
    if d["o2m_weight_start"] is None:
        d["o2m_weight_start"] = float(e2e_loss.o2m)
        d["o2o_weight_start"] = float(e2e_loss.o2o)
    d["o2m_weight_end"] = float(e2e_loss.o2m)
    d["o2o_weight_end"] = float(e2e_loss.o2o)
    d["criterion_updates"] = int(getattr(e2e_loss, "updates", 0))


def _build_observed_e2e_loss_class():
    """Build thin zero-math-change observer wrapper around Ultralytics `E2ELoss(v8OBBLoss)`."""
    import ultralytics.utils.loss as uloss

    class Step5ObservedE2ELoss(uloss.E2ELoss):
        def __init__(self, model, diag_box: Optional[Dict[str, Any]] = None):
            super().__init__(model, loss_fn=uloss.v8OBBLoss)
            self.diag_box = diag_box if diag_box is not None else {"current": None}
            _attach_branch_observer(self.one2many, "o2m", self.diag_box)
            _attach_branch_observer(self.one2one, "o2o", self.diag_box)

        def __call__(self, preds, batch):
            _record_e2e_meta(self, self.diag_box)
            return super().__call__(preds, batch)

    return Step5ObservedE2ELoss


def install_step5_criterion_patch(diag_box: Dict[str, Any]):
    """Patch `OBBModel.init_criterion` to return zero-math-change `Step5ObservedE2ELoss` reading `diag_box` live."""
    from ultralytics.nn.tasks import OBBModel

    ObservedE2ELoss = _build_observed_e2e_loss_class()
    orig_init = OBBModel.init_criterion

    def patched_init(self):
        return ObservedE2ELoss(self, diag_box=diag_box)

    OBBModel.init_criterion = patched_init

    def restore():
        OBBModel.init_criterion = orig_init

    return restore


def probe_fpn_gradient_alignment(
    model_src: nn.Module,
    batch_imgs: torch.Tensor,
    batch_dict: Dict[str, Any],
    criterion: Any,
    diag_box: Optional[Dict[str, Any]] = None,
    amp: bool = True,
) -> Dict[str, Any]:
    """On a deep copy with frozen BN stats & paused telemetry, measure P3/P4/P5 grad norms & cosines."""
    net = copy.deepcopy(model_src)
    net.eval()
    for mod in net.modules():
        if isinstance(mod, nn.BatchNorm2d):
            mod.track_running_stats = False
    for p in net.parameters():
        p.requires_grad_(True)

    orig_head = net.model[-1]
    is_wrapped = isinstance(orig_head, BoxLiveOBB26)
    base_head = orig_head.base_head if is_wrapped else orig_head
    if not is_wrapped:
        net.model[-1] = BoxLiveOBB26(base_head, route_mode="box_live")

    head_mod = net.model[-1]
    snap_hash = sha256_model_and_buffers(net)
    captured: Dict[str, List[torch.Tensor]] = {}

    def _pre_hook(_mod, args):
        feats = list(args[0])
        for xi in feats:
            if not xi.requires_grad:
                xi.requires_grad_(True)
            xi.retain_grad()
        captured["x"] = feats

    handle = head_mod.register_forward_pre_hook(_pre_hook)
    dev_type = batch_imgs.device.type

    # Pause telemetry collection cleanly so probe calls do not inflate epoch diag counters
    saved_diag = diag_box.get("current") if diag_box is not None else None
    if diag_box is not None:
        diag_box["current"] = None

    def _run_grad(route_mode: str, branch: str) -> List[torch.Tensor]:
        head_mod.route_mode = route_mode
        net.train()
        for mod in net.modules():
            if isinstance(mod, nn.BatchNorm2d):
                mod.track_running_stats = False
        net.zero_grad(set_to_none=True)
        captured.clear()
        with torch.enable_grad(), torch.amp.autocast(dev_type, enabled=bool(amp and dev_type == "cuda")):
            preds = net(batch_imgs)
            if branch == "o2m":
                lv, _ = criterion.one2many(preds["one2many"], batch_dict)
                w = float(getattr(criterion, "o2m", 1.0))
            else:
                lv, _ = criterion.one2one(preds["one2one"], batch_dict)
                w = float(getattr(criterion, "o2o", 1.0))
            (lv.sum() * w).backward()
        grads = [
            xi.grad.detach().float().clone() if xi.grad is not None else torch.zeros_like(xi, dtype=torch.float32)
            for xi in captured["x"]
        ]
        net.zero_grad(set_to_none=True)
        return grads

    try:
        g_o2m = _run_grad("detached", "o2m")
        g_box = _run_grad("box_live", "o2o")
        g_full = _run_grad("full_live", "o2o")
        assert sha256_model_and_buffers(net) == snap_hash, "FPN gradient probe mutated copy state!"
    finally:
        handle.remove()
        if diag_box is not None:
            diag_box["current"] = saved_diag

    def _cosine(a: torch.Tensor, b: torch.Tensor) -> Optional[float]:
        na = float(a.norm().item())
        nb = float(b.norm().item())
        if na <= 1e-12 or nb <= 1e-12:
            return None
        return float((a.reshape(-1) @ b.reshape(-1)).item() / (na * nb))

    levels = ("P3", "P4", "P5")
    per_level = {}
    for li, lname in enumerate(levels):
        if li >= len(g_o2m):
            continue
        nm = float(g_o2m[li].norm().item())
        nb = float(g_box[li].norm().item())
        nf = float(g_full[li].norm().item())
        per_level[lname] = {
            "o2m_norm": round(nm, 6),
            "o2o_box_norm": round(nb, 6),
            "o2o_full_norm": round(nf, 6),
            "ratio_o2o_box_over_o2m": round(nb / max(nm, 1e-12), 4) if nm > 0 else None,
            "ratio_o2o_full_over_o2m": round(nf / max(nm, 1e-12), 4) if nm > 0 else None,
            "cos_o2o_box_vs_o2m": _cosine(g_box[li], g_o2m[li]),
            "cos_o2o_full_vs_o2m": _cosine(g_full[li], g_o2m[li]),
            "cos_o2o_box_vs_o2o_full": _cosine(g_box[li], g_full[li]),
        }
    return {
        "criterion_o2m_weight": float(getattr(criterion, "o2m", 1.0)),
        "criterion_o2o_weight": float(getattr(criterion, "o2o", 1.0)),
        "levels": per_level,
    }


def _make_poly_iou_backend():
    """Return exact polygon area & pairwise IoU helper (`shapely==2.2.0` on Colab, `cv2` fallback locally)."""
    try:
        from shapely.geometry import Polygon

        def _make_poly(p8: np.ndarray):
            poly = Polygon(np.asarray(p8, dtype=np.float64).reshape(4, 2))
            if not poly.is_valid:
                poly = poly.buffer(0)
            return poly, float(poly.area)

        def _ious(cand_p8: np.ndarray, gt_poly_obj, gt_area: float) -> np.ndarray:
            if len(cand_p8) == 0 or gt_area <= 1e-9:
                return np.zeros((len(cand_p8),), dtype=np.float64)
            out = np.zeros((len(cand_p8),), dtype=np.float64)
            for idx, cp8 in enumerate(cand_p8):
                pp, pa = _make_poly(cp8)
                if pa <= 1e-9:
                    continue
                inter = pp.intersection(gt_poly_obj).area
                if inter > 0.0:
                    union = pa + gt_area - inter
                    if union > 1e-9:
                        out[idx] = float(inter / union)
            return out

        return "shapely", _make_poly, _ious
    except ImportError:
        import cv2

        def _make_poly(p8: np.ndarray):
            pts = np.asarray(p8, dtype=np.float32).reshape(4, 2)
            hull = cv2.convexHull(pts, returnPoints=True).reshape(-1, 2).astype(np.float32)
            area = float(cv2.contourArea(hull)) if len(hull) >= 3 else 0.0
            return hull, area

        def _ious(cand_p8: np.ndarray, gt_hull: np.ndarray, gt_area: float) -> np.ndarray:
            if len(cand_p8) == 0 or gt_area <= 1e-9:
                return np.zeros((len(cand_p8),), dtype=np.float64)
            out = np.zeros((len(cand_p8),), dtype=np.float64)
            for idx, cp8 in enumerate(cand_p8):
                ch, ca = _make_poly(cp8)
                if ca <= 1e-9:
                    continue
                inter, _ = cv2.intersectConvexConvex(ch, gt_hull)
                if inter > 0.0:
                    union = ca + gt_area - float(inter)
                    if union > 1e-9:
                        out[idx] = float(inter / union)
            return out

        return "cv2_convex_fallback", _make_poly, _ious


def compute_vt_coverage_75(
    o2o_boxes_by_stem: Dict[str, np.ndarray],
    o2o_scores_by_stem: Dict[str, np.ndarray],
    infos: list,
    gt_by_stem: Dict[str, Tuple[np.ndarray, np.ndarray]],
    vt_max_sqrt_area: float = 8.0,
    iou_thr: float = 0.75,
    max_det_post: int = 12000,
) -> Dict[str, Any]:
    """Compute pre-filter raw `vt` coverage `@ poly IoU >= 0.75` plus FP32 post-filter coverages cleanly."""
    backend_name, make_poly, calc_ious = _make_poly_iou_backend()
    vt_max_area = float(vt_max_sqrt_area) ** 2
    n_imgs = len(infos)

    per_img_vt_total = np.zeros((n_imgs,), dtype=np.int64)
    per_img_raw_cov = np.zeros((n_imgs,), dtype=np.int64)
    per_img_post001_cov = np.zeros((n_imgs,), dtype=np.int64)
    per_img_post001_cls_cov = np.zeros((n_imgs,), dtype=np.int64)
    per_img_post05_cov = np.zeros((n_imgs,), dtype=np.int64)
    per_img_post05_cls_cov = np.zeros((n_imgs,), dtype=np.int64)

    for im_i, info in enumerate(infos):
        stem = info["stem"]
        gt_p8, gt_c = gt_by_stem[stem]
        if len(gt_c) == 0:
            continue

        vt_objs = []
        for gi in range(len(gt_c)):
            gp8 = gt_p8[gi]
            gpoly, ga = make_poly(gp8)
            if 1e-6 < ga < vt_max_area:
                xs = gp8[0::2]
                ys = gp8[1::2]
                vt_objs.append((gpoly, ga, int(gt_c[gi]), float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())))

        if not vt_objs:
            continue
        per_img_vt_total[im_i] = len(vt_objs)

        raw_bx = np.asarray(o2o_boxes_by_stem[stem], dtype=np.float32)
        raw_sc = np.asarray(o2o_scores_by_stem[stem], dtype=np.float32)  # Always FP32!
        raw_p8 = xywhr_to_poly8_np(raw_bx)
        px0 = raw_p8[:, 0::2].min(axis=1)
        py0 = raw_p8[:, 1::2].min(axis=1)
        px1 = raw_p8[:, 0::2].max(axis=1)
        py1 = raw_p8[:, 1::2].max(axis=1)

        a001, c001 = np.nonzero(raw_sc >= 0.001)
        if len(a001) > 0:
            s001 = raw_sc[a001, c001]
            if len(s001) > max_det_post:
                top = np.argpartition(-s001, max_det_post)[:max_det_post]
                a001, c001, s001 = a001[top], c001[top], s001[top]
            mask05 = s001 >= 0.05
            a05, c05 = a001[mask05], c001[mask05]
        else:
            a05, c05 = a001, c001

        raw_covered = 0
        p001_cov, p001_cls_cov = 0, 0
        p05_cov, p05_cls_cov = 0, 0
        for gpoly, ga, gcls, gx0, gy0, gx1, gy1 in vt_objs:
            aabb_hit = (px1 > gx0) & (px0 < gx1) & (py1 > gy0) & (py0 < gy1)
            cand_raw = np.flatnonzero(aabb_hit)
            if len(cand_raw) == 0:
                continue
            ious_raw = calc_ious(raw_p8[cand_raw], gpoly, ga)
            hit_ancs = set(int(cand_raw[k]) for k in np.flatnonzero(ious_raw >= iou_thr))
            if not hit_ancs:
                continue
            raw_covered += 1

            if len(a001) > 0:
                m001 = np.isin(a001, list(hit_ancs))
                if m001.any():
                    p001_cov += 1
                    if (c001[m001] == gcls).any():
                        p001_cls_cov += 1
            if len(a05) > 0:
                m05 = np.isin(a05, list(hit_ancs))
                if m05.any():
                    p05_cov += 1
                    if (c05[m05] == gcls).any():
                        p05_cls_cov += 1

        per_img_raw_cov[im_i] = raw_covered
        per_img_post001_cov[im_i] = p001_cov
        per_img_post001_cls_cov[im_i] = p001_cls_cov
        per_img_post05_cov[im_i] = p05_cov
        per_img_post05_cls_cov[im_i] = p05_cls_cov

    tot_vt = int(per_img_vt_total.sum())
    denom = max(tot_vt, 1)
    return {
        "backend": backend_name,
        "vt_max_sqrt_area": float(vt_max_sqrt_area),
        "iou_thr": float(iou_thr),
        "n_vt_gt": tot_vt,
        "n_imgs_with_vt": int((per_img_vt_total > 0).sum()),
        "raw_vt_cov_75": float(per_img_raw_cov.sum()) / denom,
        "post001_vt_cov_75_agnostic": float(per_img_post001_cov.sum()) / denom,
        "post001_vt_cov_75_cls": float(per_img_post001_cls_cov.sum()) / denom,
        "post05_vt_cov_75_agnostic": float(per_img_post05_cov.sum()) / denom,
        "post05_vt_cov_75_cls": float(per_img_post05_cls_cov.sum()) / denom,
        "per_img": {
            "vt_total": per_img_vt_total,
            "raw_cov": per_img_raw_cov,
            "post001_cov": per_img_post001_cov,
            "post001_cls_cov": per_img_post001_cls_cov,
            "post05_cov": per_img_post05_cov,
            "post05_cls_cov": per_img_post05_cls_cov,
        },
    }


def bootstrap_vt_coverage_diff(
    scene_keys: Sequence[str],
    vt_total: np.ndarray,
    cov_a: np.ndarray,
    cov_b: np.ndarray,
    n_boot: int = LOCKED_N_BOOT,
    seed: int = 2026,
) -> Dict[str, Any]:
    """Paired scene-clustered bootstrap for `cov_b - cov_a` (exact pooled ratio per bootstrap draw)."""
    def _eval(mult: np.ndarray) -> Optional[float]:
        den = float(np.dot(mult, vt_total))
        if den <= 0.0:
            return None
        return float(np.dot(mult, cov_b) - np.dot(mult, cov_a)) / den

    return paired_scene_cluster_bootstrap(list(scene_keys), _eval, n_boot=n_boot, seed=seed)


def _max_finite_abs_diff(a_metrics: Dict[str, Any], b_metrics: Dict[str, Any], keys: Sequence[str]) -> float:
    """Compute max abs diff across all keys, returning `inf` immediately if ANY metric is missing or non-finite."""
    mx = 0.0
    for k in keys:
        va = a_metrics.get(k)
        vb = b_metrics.get(k)
        if va is None or vb is None:
            return float("inf")
        fa, fb = float(va), float(vb)
        if not (math.isfinite(fa) and math.isfinite(fb)):
            return float("inf")
        d = abs(fa - fb)
        if d > mx:
            mx = d
    return mx


def _extract_ci_raw_pp(boot_entry: Optional[Dict[str, Any]]) -> Tuple[Optional[float], Optional[float], Optional[float]]:
    if not isinstance(boot_entry, dict):
        return None, None, None
    pt, lo, hi = boot_entry.get("point"), boot_entry.get("ci_lo"), boot_entry.get("ci_hi")
    if pt is None or lo is None or hi is None:
        return None, None, None
    f_pt, f_lo, f_hi = float(pt) * 100.0, float(lo) * 100.0, float(hi) * 100.0
    if not (math.isfinite(f_pt) and math.isfinite(f_lo) and math.isfinite(f_hi)):
        return None, None, None
    return f_pt, f_lo, f_hi


def evaluate_step5_gate(summary: Dict[str, Any]) -> Dict[str, Any]:
    """Apply all locked Red-Team Step-5 Gate criteria with unrounded comparisons and full validity checks."""
    preflight_d = summary.get("preflight") or {}
    preflight_ok = bool(preflight_d.get("preflight_pass", False))
    within_fence = bool(preflight_d.get("within_session_fence", False))

    arms = summary.get("arms") or {}
    c0_a = arms.get("C0_Iso") or {}
    bx_a = arms.get("BoxLive_O2O") or {}

    both_complete = bool(c0_a.get("train_complete") and bx_a.get("train_complete"))
    seed_ok = (c0_a.get("seed") == LOCKED_SEED) and (bx_a.get("seed") == LOCKED_SEED)
    epochs_ok = (c0_a.get("epochs") == LOCKED_EPOCHS) and (bx_a.get("epochs") == LOCKED_EPOCHS)
    diag_ok = (c0_a.get("diag_epochs_logged") == LOCKED_EPOCHS) and (bx_a.get("diag_epochs_logged") == LOCKED_EPOCHS)

    req_probes = {"epoch_0_init", f"epoch_{LOCKED_EPOCHS // 2}", f"epoch_{LOCKED_EPOCHS}"}
    probes_ok = req_probes.issubset(set(c0_a.get("fpn_probe_keys") or [])) and req_probes.issubset(
        set(bx_a.get("fpn_probe_keys") or [])
    )

    h_c0 = c0_a.get("pre_attach_full_state_sha256")
    h_bx = bx_a.get("pre_attach_full_state_sha256")
    init_hash_match = bool(h_c0 and h_bx and h_c0 == h_bx)

    exp_meta = bx_a.get("export_standard") or {}
    std_exported = bool(
        exp_meta.get("exported", False)
        and exp_meta.get("head_class_after") not in (None, "BoxLiveOBB26")
    )
    export_parity_ok = bool(exp_meta.get("parity_exact") is True)
    same_params = (
        c0_a.get("n_params") is not None
        and exp_meta.get("n_params_after") is not None
        and int(c0_a["n_params"]) == int(exp_meta["n_params_after"])
    )

    ev_d = summary.get("eval") or {}
    parity_checks_ok = True
    for aname in ("C0_Iso", "BoxLive_O2O"):
        aev = ev_d.get(aname) or {}
        if aev.get("checkpoint_sha_verified") is not True:
            parity_checks_ok = False
        for pk in ("pool_parity_abs_diff_e2e_12k", "pool_parity_abs_diff_nms_12k", "pool_parity_abs_diff_e2e_300"):
            pv = aev.get(pk)
            if pv is None or not math.isfinite(float(pv)) or float(pv) >= 1e-4:
                parity_checks_ok = False

    boot = summary.get("paired_scene_bootstrap") or {}
    n_boot_val = (boot.get("meta") or {}).get("n_boot")
    boot_ok = n_boot_val is not None and int(n_boot_val) >= LOCKED_N_BOOT

    b_e2e_12k = boot.get("e2e_maxdet12000") or {}
    b_nms_12k = boot.get("nms_maxdet12000") or {}
    b_e2e_300 = boot.get("e2e_maxdet300") or {}
    b_cov = boot.get("vt_coverage_75") or {}

    ap_vt_pt, ap_vt_lo, _ = _extract_ci_raw_pp(b_e2e_12k.get("AP_vt"))
    ap_pt, _, _ = _extract_ci_raw_pp(b_e2e_12k.get("AP"))
    cov_pt, cov_lo, _ = _extract_ci_raw_pp(b_cov.get("raw_vt_cov_75"))
    _t_pt, ap_t_lo, _ = _extract_ci_raw_pp(b_e2e_12k.get("AP_t"))
    _s_pt, ap_s_lo, _ = _extract_ci_raw_pp(b_e2e_12k.get("AP_s"))
    _m_pt, ap_m_lo, _ = _extract_ci_raw_pp(b_e2e_12k.get("AP_m"))
    _na_pt, nms_ap_lo, _ = _extract_ci_raw_pp(b_nms_12k.get("AP"))
    _nv_pt, nms_vt_lo, _ = _extract_ci_raw_pp(b_nms_12k.get("AP_vt"))
    d300_pt, _, _ = _extract_ci_raw_pp(b_e2e_300.get("AP"))
    d300_vt_pt, d300_vt_lo, _ = _extract_ci_raw_pp(b_e2e_300.get("AP_vt"))

    lat_300 = (summary.get("latency_deploy_maxdet300") or {}).get("predict_pipeline_ms") or {}
    lat_12k = (summary.get("latency_matched_eval") or {}).get("predict_pipeline_ms") or {}
    p95_c0_300 = (lat_300.get("C0_Iso_e2e") or {}).get("p95_ms")
    p95_bx_300 = (lat_300.get("BoxLive_std_e2e") or {}).get("p95_ms")
    mean_c0_12k = (lat_12k.get("C0_Iso_e2e") or {}).get("mean_ms")
    mean_bx_12k = (lat_12k.get("BoxLive_std_e2e") or {}).get("mean_ms")

    # Compare UNROUNDED exact ratios!
    p95_ratio_300_raw = (
        float(p95_bx_300) / float(p95_c0_300)
        if p95_c0_300 and p95_bx_300 and float(p95_c0_300) > 0
        else None
    )
    mean_ratio_12k_raw = (
        float(mean_bx_12k) / float(mean_c0_12k)
        if mean_c0_12k and mean_bx_12k and float(mean_c0_12k) > 0
        else None
    )

    all_metrics_present = all(
        v is not None and math.isfinite(float(v))
        for v in (
            ap_vt_pt, ap_vt_lo, ap_pt, cov_pt, cov_lo,
            ap_t_lo, ap_s_lo, ap_m_lo, nms_ap_lo, nms_vt_lo,
            d300_pt, d300_vt_lo, p95_ratio_300_raw, mean_ratio_12k_raw,
        )
    )
    valid_run = bool(
        preflight_ok
        and within_fence
        and both_complete
        and seed_ok
        and epochs_ok
        and diag_ok
        and probes_ok
        and init_hash_match
        and std_exported
        and export_parity_ok
        and same_params
        and parity_checks_ok
        and boot_ok
        and all_metrics_present
    )
    if not valid_run:
        return {
            "valid_run": False,
            "gate_pass": False,
            "status": "INCONCLUSIVE",
            "checks": {
                "preflight_ok": preflight_ok,
                "within_fence": within_fence,
                "both_complete": both_complete,
                "seed_ok": seed_ok,
                "epochs_ok": epochs_ok,
                "diag_ok": diag_ok,
                "probes_ok": probes_ok,
                "init_hash_match": init_hash_match,
                "std_exported": std_exported,
                "export_parity_ok": export_parity_ok,
                "same_params": same_params,
                "parity_checks_ok": parity_checks_ok,
                "boot_ok": boot_ok,
                "all_metrics_present": all_metrics_present,
            },
        }

    # Exact unrounded threshold comparisons
    checks = {
        "primary_dAP_vt_ge_0_50pp": ap_vt_pt >= 0.50,
        "primary_dAP_vt_ci_lo_gt_0": ap_vt_lo > 0.0,
        "primary_dAP_ge_0_20pp": ap_pt >= 0.20,
        "mech_raw_vt_cov75_ge_2_0pp": cov_pt >= 2.0,
        "mech_raw_vt_cov75_ci_lo_gt_0": cov_lo > 0.0,
        "guard_e2e_AP_t_ci_lo_gt_neg0_20": ap_t_lo > -0.20,
        "guard_e2e_AP_s_ci_lo_gt_neg0_20": ap_s_lo > -0.20,
        "guard_e2e_AP_m_ci_lo_gt_neg0_20": ap_m_lo > -0.20,
        "guard_nms_AP_ci_lo_gt_neg0_20": nms_ap_lo > -0.20,
        "guard_nms_AP_vt_ci_lo_gt_neg0_20": nms_vt_lo > -0.20,
        "deploy300_dAP_vt_ci_lo_gt_0": d300_vt_lo > 0.0,
        "deploy300_dAP_ge_0": d300_pt >= 0.0,
        "latency_300_p95_ratio_le_1_05": p95_ratio_300_raw <= 1.05,
        "latency_12000_mean_ratio_le_1_02": mean_ratio_12k_raw <= 1.02,
    }
    passed = all(checks.values())
    return {
        "valid_run": True,
        "gate_pass": passed,
        "status": "PASS_GO_FULLLIVE_AND_MULTISEED" if passed else "KILL_BOXLIVE_SHIFT_TO_SECOND_FAMILY_AND_SODA",
        "values_pp": {
            "dAP_vt_12000": round(ap_vt_pt, 4),
            "dAP_vt_12000_ci_lo": round(ap_vt_lo, 4),
            "dAP_12000": round(ap_pt, 4),
            "d_raw_vt_cov75": round(cov_pt, 4),
            "d_raw_vt_cov75_ci_lo": round(cov_lo, 4),
            "dAP_t_12000_ci_lo": round(ap_t_lo, 4),
            "dAP_s_12000_ci_lo": round(ap_s_lo, 4),
            "dAP_m_12000_ci_lo": round(ap_m_lo, 4),
            "d_nms_AP_ci_lo": round(nms_ap_lo, 4),
            "d_nms_AP_vt_ci_lo": round(nms_vt_lo, 4),
            "dAP_300": round(d300_pt, 4),
            "dAP_vt_300": round(d300_vt_pt, 4),
            "dAP_vt_300_ci_lo": round(d300_vt_lo, 4),
            "p95_ratio_300": round(p95_ratio_300_raw, 4),
            "mean_ratio_12000": round(mean_ratio_12k_raw, 4),
        },
        "checks": checks,
    }


def _extract_standard_pools(weights: Path, paths: List[str], stems: List[str], device: str = "cuda:0", batch: int = 8) -> Dict[str, Any]:
    """Single-pass decoded `one2one` and `one2many` pools in FP32 on standard `OBB26` checkpoint."""
    import cv2
    from ultralytics import YOLO

    t0 = time.monotonic()
    yolo = YOLO(str(weights))
    net = yolo.model.to(device).eval()
    head = net.model[-1]
    assert not isinstance(head, BoxLiveOBB26), f"Expected exported standard OBB26, got {type(head)}"
    nc = int(head.nc)
    orig_infer = head._inference
    head._inference = lambda d: orig_infer(dict(d) if isinstance(d, dict) else d)
    o2o_b_map, o2o_s_map, o2m_b_map, o2m_s_map = {}, {}, {}, {}
    try:
        with torch.no_grad():
            for i0 in range(0, len(paths), batch):
                b_paths = paths[i0 : i0 + batch]
                b_stems = stems[i0 : i0 + batch]
                imgs = []
                for fp in b_paths:
                    im = cv2.imread(fp)
                    if im.shape[0] != 800 or im.shape[1] != 800:
                        im = cv2.resize(im, (800, 800))
                    imgs.append(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
                x = torch.from_numpy(np.stack(imgs)).permute(0, 3, 1, 2).to(device=device, dtype=torch.float32) / 255.0
                out = net(x)
                raw = out[1] if isinstance(out, tuple) else out
                y_o2o = orig_infer(dict(raw["one2one"])).permute(0, 2, 1)
                y_o2m = orig_infer(dict(raw["one2many"])).permute(0, 2, 1)
                b1 = torch.cat([y_o2o[:, :, :4], y_o2o[:, :, 4 + nc : 5 + nc]], dim=-1).cpu().numpy().astype(np.float32)
                s1 = y_o2o[:, :, 4 : 4 + nc].cpu().numpy().astype(np.float32)
                b2 = torch.cat([y_o2m[:, :, :4], y_o2m[:, :, 4 + nc : 5 + nc]], dim=-1).cpu().numpy().astype(np.float32)
                s2 = y_o2m[:, :, 4 : 4 + nc].cpu().numpy().astype(np.float32)
                for bi, stem in enumerate(b_stems):
                    o2o_b_map[stem], o2o_s_map[stem] = b1[bi], s1[bi]
                    o2m_b_map[stem], o2m_s_map[stem] = b2[bi], s2[bi]
    finally:
        head._inference = orig_infer
    del yolo, net
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return {
        "o2o_boxes": o2o_b_map,
        "o2o_scores": o2o_s_map,
        "o2m_boxes": o2m_b_map,
        "o2m_scores": o2m_s_map,
        "elapsed_sec": round(time.monotonic() - t0, 2),
    }


def _verify_live_export_parity(raw_pt: Path, std_pt: Path, sample_img: Path) -> Dict[str, Any]:
    """Compare predictions between `BoxLive_O2O` and exported `OBB26` using bit-exact check + explicit branch selection."""
    from ultralytics import YOLO

    register_step5_modules_in_ultralytics()
    modes: Dict[str, Any] = {}
    for mode_name, nms_arg, expected_e2e in (("e2e", False, True), ("nms", True, False)):
        y_raw = YOLO(str(raw_pt))
        y_std = YOLO(str(std_pt))

        seen_branches = {}
        for tag, yobj in (("raw", y_raw), ("std", y_std)):
            hm = yobj.model.model[-1]
            hm.end2end = expected_e2e
            bh = getattr(hm, "base_head", hm)
            ev: Dict[str, Any] = {"end2end": None}
            orig_inf = bh._inference

            def _spy_inf(d, _orig=orig_inf, _ev=ev, _hm=hm):
                _ev["end2end"] = bool(getattr(_hm, "end2end", False))
                return _orig(d)

            bh._inference = _spy_inf
            try:
                res = yobj.predict(
                    [str(sample_img)], imgsz=800, conf=0.001, max_det=12000, nms=nms_arg, device=0, verbose=False
                )[0]
            finally:
                bh._inference = orig_inf
            assert ev["end2end"] is expected_e2e, f"{tag} mode={mode_name}: expected end2end={expected_e2e}, got {ev['end2end']}"
            seen_branches[tag] = res.obb

        cmp_r = compare_obb_predictions_bit_exact(
            seen_branches["raw"].xywhr,
            seen_branches["raw"].conf,
            seen_branches["raw"].cls,
            seen_branches["std"].xywhr,
            seen_branches["std"].conf,
            seen_branches["std"].cls,
        )
        cmp_r["expected_end2end"] = expected_e2e
        modes[mode_name] = cmp_r

    return {"parity_exact": all(v["exact"] for v in modes.values()), "modes": modes}


def smoke_cuda(args) -> Dict[str, Any]:
    """G4 Live CUDA Preflight: routing, ObservedE2ELoss parity, finite+overflow GradScaler, export, runtime fence."""
    repo = Path(args.repo)
    sys.path.insert(0, str(repo / "scripts/c11"))
    sys.path.insert(0, str(repo / "scripts/c11x"))

    import aitodr_data as ad
    import c11_pipeline as cp
    import c11x_assign as ca
    import ultralytics
    from c11x_train import RECIPE_C11
    from ultralytics import YOLO
    from ultralytics.cfg import get_cfg
    from ultralytics.data.build import build_dataloader
    from ultralytics.data.dataset import YOLODataset
    from ultralytics.data.utils import check_det_dataset
    from ultralytics.nn.tasks import OBBModel
    from ultralytics.utils import DEFAULT_CFG
    from ultralytics.utils.loss import E2ELoss, v8OBBLoss
    from ultralytics.utils.torch_utils import ModelEMA

    register_step5_modules_in_ultralytics()
    assert ultralytics.__version__ == "8.4.174", f"Expected ultralytics==8.4.174, got {ultralytics.__version__}"
    assert torch.cuda.is_available(), "CUDA GPU required for --smoke-cuda"
    hw = collect_hardware_provenance()
    validate_gpu_name_guard(hw["gpu_name"], getattr(args, "require_gpu_substr", "T4"))
    print("STEP5 SMOKE HARDWARE:", json.dumps(hw), flush=True)

    data_dict = check_det_dataset(str(args.data))
    nc_ds = int(data_dict["nc"])
    names_ds = dict(data_dict["names"])
    assert nc_ds == 8, f"Expected AI-TOD-R nc==8, got {nc_ds}"
    cfg800 = get_cfg(DEFAULT_CFG, overrides=dict(task="obb", **{k: v for k, v in RECIPE_C11.items() if k in DEFAULT_CFG}))
    ds_tr = YOLODataset(
        img_path=data_dict["train"], imgsz=800, batch_size=16, augment=False,
        hyp=cfg800, rect=False, cache=False, single_cls=False, stride=32, pad=0.0, task="obb", data=data_dict,
    )
    n_train_batches = max(len(ds_tr) // 16, 1)
    dl_probe = build_dataloader(ds_tr, batch=4, workers=0, shuffle=False)
    b4 = next(iter(dl_probe))
    imgs4 = b4["img"].cuda().float() / 255.0

    coco_src = YOLO("yolo26n.pt")
    ca.apply_arm("A2")
    restore_sel = install_step2_assigner_patch()
    diag_box: Dict[str, Any] = {"current": _new_epoch_diag_state()}
    restore_crit = install_step5_criterion_patch(diag_box)

    try:
        seed_everything_before_init(LOCKED_SEED)
        m_ctrl = OBBModel("yolo26n-obb.yaml", ch=3, nc=nc_ds, verbose=False)
        m_ctrl.nc, m_ctrl.names, m_ctrl.args = nc_ds, names_ds, cfg800
        m_ctrl.load(coco_src.model, verbose=False)
        pre_sha = sha256_model_and_buffers(m_ctrl)
        bb_sha = hash_backbone_0_to_10(m_ctrl)
        m_ctrl = m_ctrl.cuda()

        m_box = copy.deepcopy(m_ctrl)
        attach_boxlive_head(m_box, route_mode="box_live")
        assert hash_backbone_0_to_10(m_box) == bb_sha

        m_full = copy.deepcopy(m_ctrl)
        attach_boxlive_head(m_full, route_mode="full_live")

        # 1. Routing, single-BN, unwrap, and control restoration parity
        crit_up = E2ELoss(m_ctrl, loss_fn=v8OBBLoss)
        crit_obs = _build_observed_e2e_loss_class()(m_ctrl, diag_box=diag_box)
        orig_ctrl_e2e = bool(m_ctrl.model[-1].end2end)
        routing_report = verify_single_execution_and_routing(
            m_ctrl, m_box, m_full, imgs4,
            o2o_criterion=lambda p: crit_up.one2one(p["one2one"], b4),
        )
        assert routing_report["preflight_pass"] is True
        assert bool(m_ctrl.model[-1].end2end) is orig_ctrl_e2e, (
            f"verify_single_execution_and_routing mutated m_ctrl.model[-1].end2end: "
            f"{orig_ctrl_e2e} -> {m_ctrl.model[-1].end2end}"
        )
        # Confirm live OBB26 head supports explicit toggling to True and restoring orig_ctrl_e2e
        m_ctrl.model[-1].end2end = True
        assert bool(m_ctrl.model[-1].end2end) is True
        m_ctrl.model[-1].end2end = orig_ctrl_e2e
        assert bool(m_ctrl.model[-1].end2end) is orig_ctrl_e2e

        # 2. Zero-math-change parity between ObservedE2ELoss and upstream E2ELoss
        with torch.no_grad():
            m_ctrl.train()
            for mod in m_ctrl.modules():
                if isinstance(mod, nn.BatchNorm2d):
                    mod.track_running_stats = False
            pr_up = m_ctrl(imgs4)
            assert "one2many" in pr_up and "one2one" in pr_up
            l_up, _ = crit_up(pr_up, b4)
            l_ob, _ = crit_obs(pr_up, b4)
            obs_diff = float((l_up.float() - l_ob.float()).abs().max().item())
            assert obs_diff < 1e-5, f"ObservedE2ELoss drifted from upstream: {obs_diff}"

        # 3. FPN gradient probe (pauses telemetry cleanly) + finite AMP step + forged inf-overflow skip test
        fpn_probe0 = probe_fpn_gradient_alignment(m_box, imgs4, b4, crit_obs, diag_box=diag_box, amp=True)

        opt = torch.optim.SGD([p for p in m_box.parameters() if p.requires_grad], lr=1e-4)
        scaler = torch.amp.GradScaler("cuda", enabled=True, init_scale=1024.0)
        ema = ModelEMA(m_box)
        cnt = {"taken": 0}
        m_box.train()
        m_box.args = cfg800
        for mod in m_box.modules():
            if isinstance(mod, nn.BatchNorm2d):
                mod.track_running_stats = True
        opt.zero_grad(set_to_none=True)
        b4_gpu = {"img": imgs4, "batch_idx": b4["batch_idx"], "cls": b4["cls"], "bboxes": b4["bboxes"]}
        with torch.amp.autocast("cuda", enabled=True):
            loss_v, _ = m_box(b4_gpu)
        scaler.scale(loss_v.sum()).backward()
        st_fin = execute_instrumented_optimizer_step(m_box, opt, scaler, ema, cnt, diag_box["current"], max_norm=10.0)
        assert st_fin["did_step"] is True and diag_box["current"]["opt_steps_taken"] == 1

        # Forged inf grad check: MUST skip optimizer step, drop scaler scale, and count ema_updates_on_skipped!
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=True):
            loss_ov, _ = m_box(b4_gpu)
        scaler.scale(loss_ov.sum()).backward()
        next(p for p in m_box.parameters() if p.grad is not None).grad.fill_(float("inf"))
        st_ov = execute_instrumented_optimizer_step(m_box, opt, scaler, ema, cnt, diag_box["current"], max_norm=10.0)
        assert st_ov["did_step"] is False and st_ov["scale_after"] < st_ov["scale_before"]
        assert diag_box["current"]["opt_steps_skipped"] == 1 and diag_box["current"]["ema_updates_on_skipped"] == 1

        # 4. Export & live prediction parity (e2e + nms + empty/cls check)
        xv = ad.xview_stems()
        exclude = xv["trainval"] | xv["test"]
        val_lbl_root = Path(args.val_labels)
        cands_nonempty = [
            vp for vp in sorted(Path(args.val_images).glob("*.png"))
            if vp.stem not in exclude
            and (val_lbl_root / f"{vp.stem}.txt").is_file()
            and (val_lbl_root / f"{vp.stem}.txt").stat().st_size > 0
        ]
        if len(cands_nonempty) >= 2:
            val_imgs = cands_nonempty[:2]
        else:
            val_imgs = [
                vp for vp in sorted(Path(args.val_images).glob("*.png"))
                if vp.stem not in exclude and (val_lbl_root / f"{vp.stem}.txt").is_file()
            ][:2]
        assert len(val_imgs) == 2
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            raw_pt = td_p / "boxlive_raw.pt"
            std_pt = td_p / "boxlive_std.pt"
            ema.update_attr(m_box, include=["yaml", "nc", "args", "names", "stride"])
            ema_snap = copy.deepcopy(ema.ema).half().to(memory_format=torch.contiguous_format)
            if hasattr(ema_snap, "criterion"):
                ema_snap.criterion = None
            torch.save({"epoch": 0, "model": None, "ema": ema_snap, "updates": ema.updates, "train_args": vars(cfg800)}, raw_pt)
            exp_meta = export_checkpoint_to_standard_obb26(raw_pt, std_pt)
            restore_crit()
            restore_crit = lambda: None
            restore_sel()
            restore_sel = lambda: None
            ca.remove_patch()
            par_live = _verify_live_export_parity(raw_pt, std_pt, val_imgs[0])
            assert par_live["parity_exact"] is True, f"Live export parity failed: {par_live}"
            mini_img, mini_lbl = td_p / "imgs", td_p / "lbls"
            mini_img.mkdir(); mini_lbl.mkdir()
            for vp in val_imgs:
                shutil.copy2(vp, mini_img / vp.name)
                shutil.copy2(Path(args.val_labels) / f"{vp.stem}.txt", mini_lbl / f"{vp.stem}.txt")
            st = cp.predict_and_eval(std_pt, mini_lbl, mini_img, td_p / "e.json", head="e2e", version="oc", exclude_stems=exclude)
            assert math.isfinite(float(st["AP"]))

        # 5. Real batch=16 AMP timing projection with persistent counters
        ca.apply_arm("A2")
        restore_sel = install_step2_assigner_patch()
        restore_crit = install_step5_criterion_patch(diag_box)
        b_idx_tiles = [b4["batch_idx"] + 4 * k for k in range(4)]
        b16 = {
            "img": imgs4.repeat(4, 1, 1, 1),
            "batch_idx": torch.cat(b_idx_tiles, dim=0),
            "cls": b4["cls"].repeat(4, 1),
            "bboxes": b4["bboxes"].repeat(4, 1),
        }
        step_ms = {}
        for tag, mod in (("C0_Iso", m_ctrl), ("BoxLive_O2O", m_box)):
            mod.train()
            mod.args = cfg800
            o_t = torch.optim.SGD([p for p in mod.parameters() if p.requires_grad], lr=1e-4)
            sc_t = torch.amp.GradScaler("cuda", enabled=True)
            cnt_t = {"taken": 0}
            d_t = _new_epoch_diag_state()
            ts = []
            for it in range(5):
                o_t.zero_grad(set_to_none=True)
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                with torch.amp.autocast("cuda", enabled=True):
                    lv, _ = mod(b16)
                sc_t.scale(lv.sum()).backward()
                execute_instrumented_optimizer_step(mod, o_t, sc_t, None, cnt_t, d_t, max_norm=10.0)
                torch.cuda.synchronize()
                dt = time.perf_counter() - t0
                if it >= 1:
                    ts.append(dt)
            step_ms[tag] = round(float(np.mean(ts)) * 1000.0, 2)

        proj_train_sec = LOCKED_EPOCHS * n_train_batches * ((step_ms["C0_Iso"] + step_ms["BoxLive_O2O"]) / 1000.0)
        proj_total_sec = proj_train_sec + 1800.0
        within_fence = proj_total_sec <= float(args.max_session_seconds)
        report = {
            "preflight_pass": True,
            "hardware": hw,
            "pre_attach_full_state_sha256": pre_sha,
            "observed_loss_diff": obs_diff,
            "routing_report": routing_report,
            "fpn_probe_init": fpn_probe0,
            "export_meta": exp_meta,
            "live_export_parity": par_live,
            "scaler_overflow_skip_verified": True,
            "train_batches_per_epoch": n_train_batches,
            "batch16_step_ms": step_ms,
            "projected_train_sec": round(proj_train_sec, 1),
            "projected_total_sec": round(proj_total_sec, 1),
            "max_session_seconds": int(args.max_session_seconds),
            "within_session_fence": within_fence,
        }
        out_p = Path(args.out)
        out_p.mkdir(parents=True, exist_ok=True)
        write_json_strict(out_p / "STEP5_SMOKE_PREFLIGHT.json", report)
        print("STEP5_SMOKE_PREFLIGHT PASS:", json.dumps(sanitize_json({"batch16_step_ms": step_ms, "projected_total_sec": report["projected_total_sec"], "within_fence": within_fence})), flush=True)
        if not within_fence:
            raise RuntimeError(
                f"Projected runtime {report['projected_total_sec']}s exceeds hard ceiling {args.max_session_seconds}s!"
            )
        return sanitize_json(report)
    finally:
        restore_crit()
        restore_sel()
        ca.remove_patch()
        torch.cuda.empty_cache()


def train_step5_arm(args, arm: str) -> Dict[str, Any]:
    """Train one Step-5 arm (`C0_Iso` or `BoxLive_O2O`) with mandatory FPN probes, full hashes, and export."""
    repo = Path(args.repo)
    sys.path.insert(0, str(repo / "scripts/c11"))
    sys.path.insert(0, str(repo / "scripts/c11x"))

    import c11x_assign as ca
    import ultralytics
    from c11x_train import RECIPE_C11
    from ultralytics import YOLO
    from ultralytics.cfg import get_cfg
    from ultralytics.data.build import build_dataloader
    from ultralytics.data.dataset import YOLODataset
    from ultralytics.data.utils import check_det_dataset
    from ultralytics.models.yolo.obb import OBBTrainer
    from ultralytics.utils import DEFAULT_CFG

    register_step5_modules_in_ultralytics()
    assert ultralytics.__version__ == "8.4.174", f"Expected ultralytics==8.4.174, got {ultralytics.__version__}"
    assert torch.cuda.is_available(), "CUDA GPU required"
    hw = collect_hardware_provenance()
    validate_gpu_name_guard(hw["gpu_name"], getattr(args, "require_gpu_substr", "T4"))

    spec = get_step5_spec(arm)
    out_dir = Path(args.out) / f"{arm}_s{args.seed}_ep{args.epochs}"
    out_dir.mkdir(parents=True, exist_ok=True)

    recipe = dict(RECIPE_C11)
    recipe.update(
        imgsz=spec["imgsz"],
        batch=spec["batch"],
        epochs=int(args.epochs),
        val=False,
        plots=False,
        exist_ok=True,
        project=str(out_dir),
        name="train",
        data=str(args.data),
        seed=int(args.seed),
        device=0,
        model="yolo26n-obb.yaml",
    )

    data_dict = check_det_dataset(str(args.data))
    cfg_probe = get_cfg(DEFAULT_CFG, overrides=dict(task="obb", imgsz=800, rect=False, cache=False, mosaic=0.0))
    ds_probe = YOLODataset(
        img_path=data_dict["train"], imgsz=800, batch_size=4, augment=False,
        hyp=cfg_probe, rect=False, cache=False, single_cls=False, stride=32, pad=0.0, task="obb", data=data_dict,
    )
    b4_probe = next(iter(build_dataloader(ds_probe, batch=4, workers=0, shuffle=False)))
    imgs4_probe = b4_probe["img"].cuda().float() / 255.0

    diag_box: Dict[str, Any] = {"current": _new_epoch_diag_state()}
    opt_counter = {"taken": 0}
    runtime_checks: Dict[str, Any] = {
        "pre_attach_full_state_sha256": None,
        "backbone_0_10_pre_sha256": None,
        "backbone_0_10_post_sha256": None,
        "n_params": None,
        "gflops_e2e": None,
    }
    completed_epochs = {"n": 0}
    diag_rows_logged = {"n": 0}
    fpn_probes: Dict[str, Any] = {}
    probe_epochs = {max(1, int(args.epochs) // 2), int(args.epochs)}
    diag_log = out_dir / "step5_diag.jsonl"
    if diag_log.exists():
        diag_log.unlink()

    coco_src_shared = YOLO("yolo26n.pt")

    class Step5OBBTrainer(OBBTrainer):
        def get_model(self, cfg=None, weights=None, verbose=True):
            seed_everything_before_init(int(args.seed))
            model = super().get_model(cfg=cfg, weights=None, verbose=verbose)
            model.load(coco_src_shared.model)
            runtime_checks["pre_attach_full_state_sha256"] = sha256_model_and_buffers(model)
            bb_pre = hash_backbone_0_to_10(model)
            if spec["route_mode"] != "detached":
                attach_boxlive_head(model, route_mode=spec["route_mode"])
            cost = measure_model_cost(model, imgsz=spec["imgsz"])
            bb_post = hash_backbone_0_to_10(model)
            assert bb_pre == bb_post, f"Backbone[0..10] mismatch after attach on {arm}!"
            runtime_checks["backbone_0_10_pre_sha256"] = bb_pre
            runtime_checks["backbone_0_10_post_sha256"] = bb_post
            runtime_checks.update(cost)
            return model

        def optimizer_step(self):
            execute_instrumented_optimizer_step(
                self.model, self.optimizer, self.scaler, self.ema,
                opt_counter, diag_box["current"], max_norm=10.0,
            )

    def on_train_start(trainer):
        assert int(trainer.model.nc) == 8
        assert int(trainer.batch_size) == spec["batch"]
        assert bool(trainer.amp) is True
        if getattr(trainer.model, "criterion", None) is None:
            trainer.model.criterion = trainer.model.init_criterion()
        crit0 = trainer.model.criterion
        assert crit0 is not None, "FATAL: failed to initialize criterion before epoch_0_init probe!"
        fpn_probes["epoch_0_init"] = probe_fpn_gradient_alignment(
            trainer.model, imgs4_probe, b4_probe, crit0, diag_box=diag_box, amp=True
        )
        print(f"STEP5_START {arm} s{args.seed}: params={runtime_checks['n_params']} pre_sha={runtime_checks['pre_attach_full_state_sha256'][:12]}", flush=True)

    def on_epoch_end(trainer):
        ep = int(trainer.epoch) + 1
        completed_epochs["n"] = ep
        row = summarize_epoch_diag(ep, diag_box["current"])
        with open(diag_log, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(sanitize_json(row), allow_nan=False) + "\n")
        diag_rows_logged["n"] += 1
        if ep in probe_epochs:
            crit = getattr(trainer.model, "criterion", None) or trainer.model.init_criterion()
            fpn_probes[f"epoch_{ep}"] = probe_fpn_gradient_alignment(
                trainer.model, imgs4_probe, b4_probe, crit, diag_box=diag_box, amp=True
            )
        diag_box["current"] = _new_epoch_diag_state()

    ca.apply_arm("A2")
    restore_sel = install_step2_assigner_patch()
    restore_crit = install_step5_criterion_patch(diag_box)
    trainer = Step5OBBTrainer(overrides=recipe)
    trainer.add_callback("on_train_start", on_train_start)
    trainer.add_callback("on_train_epoch_end", on_epoch_end)
    t0 = time.monotonic()
    try:
        trainer.train()
        train_sec = time.monotonic() - t0
    finally:
        restore_crit()
        restore_sel()
        ca.remove_patch()

    expected_probes = {"epoch_0_init"} | {f"epoch_{pe}" for pe in probe_epochs}
    assert expected_probes.issubset(fpn_probes.keys()), f"Missing FPN probes: {expected_probes - set(fpn_probes)}"
    write_json_strict(out_dir / "fpn_grad_probes.json", fpn_probes)

    last_pt = out_dir / "train" / "weights" / "last.pt"
    assert last_pt.exists(), f"Missing trained checkpoint: {last_pt}"
    ckpt_sha = sha256_file(last_pt)

    export_info: Dict[str, Any] = {
        "exported": False,
        "std_pt": str(last_pt),
        "std_sha256": ckpt_sha,
        "n_params_after": runtime_checks["n_params"],
        "head_class_after": "OBB26",
        "parity_exact": True,
    }
    if spec["route_mode"] != "detached":
        std_pt = out_dir / "train" / "weights" / "last_standard_obb26.pt"
        exp_meta = export_checkpoint_to_standard_obb26(last_pt, std_pt)
        val_sample = sorted(Path(args.val_images).glob("*.png"))[0]
        par = _verify_live_export_parity(last_pt, std_pt, val_sample)
        slot_key = "ema" if exp_meta["param_counts"].get("ema") is not None else "model"
        export_info = {
            "exported": True,
            "std_pt": str(std_pt),
            "std_sha256": exp_meta["dst_sha256"],
            "n_params_after": exp_meta["param_counts"].get(slot_key),
            "head_class_after": exp_meta["head_types_after"].get(slot_key),
            "parity_exact": bool(par["parity_exact"]),
            "parity_detail": par,
        }
    else:
        ckpt_c0 = torch.load(last_pt, map_location="cpu", weights_only=False)
        mod_c0 = ckpt_c0.get("ema") or ckpt_c0.get("model")
        if mod_c0 is not None and hasattr(mod_c0, "model"):
            export_info["head_class_after"] = type(mod_c0.model[-1]).__name__
            export_info["n_params_after"] = sum(p.numel() for p in mod_c0.parameters())

    comp = {
        "arm": arm,
        "spec": spec,
        "seed": int(args.seed),
        "epochs": completed_epochs["n"],
        "diag_epochs_logged": diag_rows_logged["n"],
        "fpn_probe_keys": sorted(fpn_probes.keys()),
        "train_complete": (completed_epochs["n"] == int(args.epochs)),
        "pre_attach_full_state_sha256": runtime_checks["pre_attach_full_state_sha256"],
        "backbone_0_10_init_sha256": runtime_checks["backbone_0_10_post_sha256"],
        "n_params": runtime_checks["n_params"],
        "gflops_e2e": runtime_checks["gflops_e2e"],
        "checkpoint_sha256": ckpt_sha,
        "export_standard": export_info,
        "hardware": hw,
        "train_seconds": round(train_sec, 1),
        "diag_jsonl": str(diag_log),
        "fpn_grad_probes_json": str(out_dir / "fpn_grad_probes.json"),
    }
    write_json_strict(out_dir / "completion.json", comp)
    return sanitize_json(comp)


def run_bootstrap_from_cache_dir(cache_dir: Path, repo: Path, n_boot: int = LOCKED_N_BOOT, seed: int = 2026) -> Dict[str, Any]:
    """Compute paired scene-clustered bootstrap purely on CPU from saved `eval_caches/`."""
    sys.path.insert(0, str(repo / "scripts/c11"))
    import aitodr_data as ad
    import c11_bootstrap as cb

    meta = json.loads((cache_dir / "bootstrap_meta.json").read_text(encoding="utf-8"))
    with open(cache_dir / "eval_caches.pkl", "rb") as fh:
        cd = pickle.load(fh)
    infos = [{"stem": s} for s in meta["stems"]]
    scene_keys = meta["scene_keys"]
    cov_c0 = dict(np.load(cache_dir / "C0_Iso_vt_cov_per_img.npz"))
    cov_bx = dict(np.load(cache_dir / "BoxLive_O2O_vt_cov_per_img.npz"))

    return {
        "e2e_maxdet12000": {
            m: _bootstrap_cache_diff(cd["caches_12k_e2e"]["C0_Iso"], cd["caches_12k_e2e"]["BoxLive_O2O"], infos, cb, ad, metric=m, n_boot=n_boot, seed=seed)
            for m in METRICS_7
        },
        "nms_maxdet12000": {
            m: _bootstrap_cache_diff(cd["caches_12k_nms"]["C0_Iso"], cd["caches_12k_nms"]["BoxLive_O2O"], infos, cb, ad, metric=m, n_boot=n_boot, seed=seed)
            for m in METRICS_7
        },
        "e2e_maxdet300": {
            m: _bootstrap_cache_diff(cd["caches_300_e2e"]["C0_Iso"], cd["caches_300_e2e"]["BoxLive_O2O"], infos, cb, ad, metric=m, n_boot=n_boot, seed=seed)
            for m in METRICS_7
        },
        "vt_coverage_75": {
            "raw_vt_cov_75": bootstrap_vt_coverage_diff(scene_keys, cov_c0["vt_total"], cov_c0["raw_cov"], cov_bx["raw_cov"], n_boot=n_boot, seed=seed),
            "post001_vt_cov_75_agnostic": bootstrap_vt_coverage_diff(scene_keys, cov_c0["vt_total"], cov_c0["post001_cov"], cov_bx["post001_cov"], n_boot=n_boot, seed=seed),
            "post05_vt_cov_75_agnostic": bootstrap_vt_coverage_diff(scene_keys, cov_c0["vt_total"], cov_c0["post05_cov"], cov_bx["post05_cov"], n_boot=n_boot, seed=seed),
        },
        "meta": {
            "n_scenes_total": meta["n_scenes_total"],
            "n_scenes_with_vt": meta["n_scenes_with_vt"],
            "n_vt_gt": meta["n_vt_gt"],
            "n_boot": int(n_boot),
            "seed": int(seed),
        },
    }


def eval_paired_gate(args, preflight_report: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Evaluate trained `C0_Iso` & exported `BoxLive_O2O` on `val woX`, running latency first & checking all parities."""
    out_root = Path(args.out)
    eval_dir = out_root / "paired_eval"
    cache_dir = eval_dir / "eval_caches"
    cache_dir.mkdir(parents=True, exist_ok=True)

    c0_comp_p = out_root / f"C0_Iso_s{args.seed}_ep{args.epochs}" / "completion.json"
    bx_comp_p = out_root / f"BoxLive_O2O_s{args.seed}_ep{args.epochs}" / "completion.json"
    if preflight_report is None and (out_root / "STEP5_SMOKE_PREFLIGHT.json").exists():
        preflight_report = json.loads((out_root / "STEP5_SMOKE_PREFLIGHT.json").read_text(encoding="utf-8"))

    if not c0_comp_p.exists() or not bx_comp_p.exists():
        inc = {
            "protocol": "Step-5 Paired T4 Gate (INCOMPLETE)",
            "preflight": {
                "preflight_pass": bool((preflight_report or {}).get("preflight_pass", False)),
                "within_session_fence": bool((preflight_report or {}).get("within_session_fence", False)),
            },
            "arms": {
                "C0_Iso": json.loads(c0_comp_p.read_text(encoding="utf-8")) if c0_comp_p.exists() else {"train_complete": False},
                "BoxLive_O2O": json.loads(bx_comp_p.read_text(encoding="utf-8")) if bx_comp_p.exists() else {"train_complete": False},
            },
        }
        inc["step5_gate"] = evaluate_step5_gate(inc)
        cleaned = sanitize_json(inc)
        write_json_strict(out_root / "STEP5_GATE_SUMMARY.json", cleaned)
        return cleaned

    c0_comp = json.loads(c0_comp_p.read_text(encoding="utf-8"))
    bx_comp = json.loads(bx_comp_p.read_text(encoding="utf-8"))
    c0_pt = Path(c0_comp["export_standard"]["std_pt"])
    bx_pt = Path(bx_comp["export_standard"]["std_pt"])
    c0_sha_ok = c0_pt.exists() and sha256_file(c0_pt) == c0_comp["export_standard"]["std_sha256"]
    bx_sha_ok = bx_pt.exists() and sha256_file(bx_pt) == bx_comp["export_standard"]["std_sha256"]

    repo = Path(args.repo)
    sys.path.insert(0, str(repo / "scripts/c11"))
    sys.path.insert(0, str(repo / "scripts/c11x"))
    import aitodr_data as ad
    import aitodr_evalkit as ek
    import c11_bootstrap as cb
    import c11_pipeline as cp
    from PIL import Image

    hw = collect_hardware_provenance()
    validate_gpu_name_guard(hw["gpu_name"], getattr(args, "require_gpu_substr", "T4"))

    xv = ad.xview_stems()
    exclude = xv["trainval"] | xv["test"]
    val_images = Path(args.val_images)
    val_labels = Path(args.val_labels)
    infos = _load_gt_safe(ek, val_labels, val_images, exclude)
    stems = [i["stem"] for i in infos]
    paths = [str(val_images / f"{s}.png") for s in stems]
    class_to_id = {c: idx for idx, c in enumerate(ek.CLASSES)}
    gt_by_stem = {info["stem"]: _extract_poly8_gt(info, val_labels, class_to_id) for info in infos}

    # 1. Symmetric A/B/B/A latency FIRST (fast & protects latency endpoint if session fence approaches)
    imgs_bgr = [np.asarray(Image.open(p).convert("RGB"))[:, :, ::-1].copy() for p in paths[:60]]
    lat_cases = [
        {"name": "C0_Iso_e2e", "weights": c0_pt, "ogc_mode": None, "skip_unused_branch": False, "nms": False},
        {"name": "BoxLive_std_e2e", "weights": bx_pt, "ogc_mode": None, "skip_unused_branch": False, "nms": False},
    ]
    lat_deploy = benchmark_alternating_latency(lat_cases, imgs_bgr, imgsz=800, conf=0.001, max_det=300, warmup=15, timed=60)
    lat_matched = benchmark_alternating_latency(lat_cases, imgs_bgr, imgsz=800, conf=0.001, max_det=12000, warmup=15, timed=60)
    write_json_strict(eval_dir / "latency_deploy_maxdet300.json", lat_deploy)
    write_json_strict(eval_dir / "latency_matched_eval.json", lat_matched)

    # 2. Per-arm sequential evaluation & cache construction (freeing raw pools immediately!)
    eval_res: Dict[str, Any] = {}
    caches_12k_e2e: Dict[str, Any] = {}
    caches_12k_nms: Dict[str, Any] = {}
    caches_300_e2e: Dict[str, Any] = {}
    vt_total_ref = None

    orig_imgsz = cp.EVAL.get("imgsz", 800) if hasattr(cp, "EVAL") else 800
    orig_max_det = cp.EVAL.get("max_det", 12000) if hasattr(cp, "EVAL") else 12000
    try:
        for arm, pt, sha_ok in (("C0_Iso", c0_pt, c0_sha_ok), ("BoxLive_O2O", bx_pt, bx_sha_ok)):
            arm_ev: Dict[str, Any] = {"checkpoint_sha_verified": bool(sha_ok)}
            if hasattr(cp, "EVAL"):
                cp.EVAL["imgsz"] = 800
                cp.EVAL["max_det"] = 12000
            for head in ("e2e", "nms"):
                st = cp.predict_and_eval(
                    pt, val_labels, val_images, eval_dir / f"official_{arm}_{head}_12k.json",
                    head=head, version="oc", exclude_stems=exclude, save_dota_dir=None,
                )
                arm_ev[f"{head}_maxdet12000_official"] = {k: float(st[k]) for k in METRICS_7 if k in st}

            if hasattr(cp, "EVAL"):
                cp.EVAL["max_det"] = 300
            st300 = cp.predict_and_eval(
                pt, val_labels, val_images, eval_dir / f"official_{arm}_e2e_300.json",
                head="e2e", version="oc", exclude_stems=exclude, save_dota_dir=None,
            )
            arm_ev["e2e_maxdet300_official"] = {k: float(st300[k]) for k in METRICS_7 if k in st300}

            pools = _extract_standard_pools(pt, paths, stems, device="cuda:0", batch=8)
            p_e2e_12k, _ = _pool_to_preds_and_decompose(pools["o2o_boxes"], pools["o2o_scores"], infos, gt_by_stem, apply_nms=False, conf_thr=0.001, max_det=12000)
            m_e2e_12k, c_e2e_12k = _eval_preds_official(p_e2e_12k, infos, ek, cb)
            caches_12k_e2e[arm] = c_e2e_12k

            p_nms_12k, _ = _pool_to_preds_and_decompose(pools["o2m_boxes"], pools["o2m_scores"], infos, gt_by_stem, apply_nms=True, conf_thr=0.001, max_det=12000, iou_nms=0.7)
            m_nms_12k, c_nms_12k = _eval_preds_official(p_nms_12k, infos, ek, cb)
            caches_12k_nms[arm] = c_nms_12k

            p_e2e_300, _ = _pool_to_preds_and_decompose(pools["o2o_boxes"], pools["o2o_scores"], infos, gt_by_stem, apply_nms=False, conf_thr=0.001, max_det=300)
            m_e2e_300, c_e2e_300 = _eval_preds_official(p_e2e_300, infos, ek, cb)
            caches_300_e2e[arm] = c_e2e_300

            arm_ev["pool_parity_abs_diff_e2e_12k"] = _max_finite_abs_diff(m_e2e_12k, arm_ev["e2e_maxdet12000_official"], METRICS_7)
            arm_ev["pool_parity_abs_diff_nms_12k"] = _max_finite_abs_diff(m_nms_12k, arm_ev["nms_maxdet12000_official"], METRICS_7)
            arm_ev["pool_parity_abs_diff_e2e_300"] = _max_finite_abs_diff(m_e2e_300, arm_ev["e2e_maxdet300_official"], METRICS_7)
            arm_ev["pool_e2e_maxdet12000"] = m_e2e_12k
            arm_ev["pool_nms_maxdet12000"] = m_nms_12k
            arm_ev["pool_e2e_maxdet300"] = m_e2e_300

            cov = compute_vt_coverage_75(pools["o2o_boxes"], pools["o2o_scores"], infos, gt_by_stem)
            per_img = cov.pop("per_img")
            if vt_total_ref is None:
                vt_total_ref = per_img["vt_total"]
            np.savez_compressed(cache_dir / f"{arm}_vt_cov_per_img.npz", **per_img)
            arm_ev["vt_coverage_75"] = cov
            eval_res[arm] = arm_ev

            del pools, p_e2e_12k, p_nms_12k, p_e2e_300
            gc.collect()
    finally:
        if hasattr(cp, "EVAL"):
            cp.EVAL["imgsz"] = orig_imgsz
            cp.EVAL["max_det"] = orig_max_det

    # 3. Save caches to disk BEFORE running bootstrap so CPU replay never depends on GPU runtime
    scene_keys = [ad.scene_key(s) for s in stems]
    n_scenes_with_vt = len({sk for sk, vt_n in zip(scene_keys, vt_total_ref) if vt_n > 0})
    with open(cache_dir / "eval_caches.pkl", "wb") as fh:
        pickle.dump(
            {
                "stems": stems,
                "scene_keys": scene_keys,
                "caches_12k_e2e": caches_12k_e2e,
                "caches_12k_nms": caches_12k_nms,
                "caches_300_e2e": caches_300_e2e,
            },
            fh,
        )
    write_json_strict(
        cache_dir / "bootstrap_meta.json",
        {
            "stems": stems,
            "scene_keys": scene_keys,
            "n_scenes_total": len(set(scene_keys)),
            "n_scenes_with_vt": n_scenes_with_vt,
            "n_vt_gt": int(vt_total_ref.sum()) if vt_total_ref is not None else 0,
            "n_boot": int(args.bootstrap),
            "seed": 2026,
        },
    )

    if not getattr(args, "skip_bootstrap", False):
        paired_boot = run_bootstrap_from_cache_dir(cache_dir, repo, n_boot=int(args.bootstrap), seed=2026)
    else:
        paired_boot = {"meta": {"n_boot": 0, "skipped_for_cpu_replay": True}}

    summary = {
        "protocol": "Step-5 Paired T4 Gate (C0_Iso vs BoxLive_O2O exported to standard OBB26, seed=42, 24ep, val woX ONLY)",
        "hardware": hw,
        "preflight": {
            "preflight_pass": bool((preflight_report or {}).get("preflight_pass", False)),
            "within_session_fence": bool((preflight_report or {}).get("within_session_fence", False)),
        },
        "arms": {"C0_Iso": c0_comp, "BoxLive_O2O": bx_comp},
        "eval": eval_res,
        "paired_scene_bootstrap": paired_boot,
        "latency_deploy_maxdet300": lat_deploy,
        "latency_matched_eval": lat_matched,
    }
    summary["step5_gate"] = evaluate_step5_gate(summary)
    cleaned = sanitize_json(summary)
    write_json_strict(out_root / "STEP5_GATE_SUMMARY.json", cleaned)
    return cleaned


def self_test():
    # 1. Routing, GradScaler clip/skip/EMA + 2-epoch dynamic diag_box foreground observer check
    torch.manual_seed(0)
    ctrl, boxlive, fulllive = build_matched_mock_trio(seed=3)
    for init_e2e in (False, True):
        ctrl.model[-1].end2end = init_e2e
        boxlive.model[-1].end2end = init_e2e
        fulllive.model[-1].end2end = init_e2e
        res_r = verify_single_execution_and_routing(ctrl, boxlive, fulllive, torch.randn(2, 3, 64, 64))
        assert res_r["preflight_pass"] is True
        assert bool(ctrl.model[-1].end2end) is init_e2e
        assert bool(boxlive.model[-1].end2end) is init_e2e
        assert bool(fulllive.model[-1].end2end) is init_e2e

    opt = torch.optim.SGD([p for p in boxlive.parameters() if p.requires_grad], lr=1e-2)
    counter = {"taken": 0}
    ep_d = _new_epoch_diag_state()
    x_in = torch.randn(2, 3, 64, 64)
    out = boxlive(x_in)
    (out["one2one"]["boxes"].square().mean() + out["one2many"]["boxes"].square().mean()).backward()
    st_ok = execute_instrumented_optimizer_step(boxlive, opt, None, None, counter, ep_d, max_norm=0.05)
    assert st_ok["did_step"] is True and ep_d["opt_steps_taken"] == 1

    out2 = boxlive(x_in)
    out2["one2one"]["boxes"].square().mean().backward()
    next(boxlive.parameters()).grad.fill_(float("nan"))
    st_skip = execute_instrumented_optimizer_step(boxlive, opt, None, None, counter, ep_d, max_norm=0.05)
    assert st_skip["did_step"] is False and ep_d["opt_steps_skipped"] == 1 and ep_d["nonfinite_steps"] == 1

    # Two-epoch dynamic diag_box check (verifies criterion does NOT hold stale epoch-1 dict!)
    diag_box: Dict[str, Any] = {"current": _new_epoch_diag_state()}
    class _MiniBranch:
        def assigner(self, fg_mask, tgt):
            return None, None, tgt, fg_mask, None
        def loss(self, preds, _b):
            fg = torch.zeros((1, 21), dtype=torch.bool); fg[0, 2] = True; fg[0, 17] = True
            tgt = torch.zeros((1, 21, 8)); tgt[0, 2, 0] = 0.75; tgt[0, 17, 1] = 0.5
            self.assigner(fg, tgt)
            return torch.zeros(4), {}
    mini = _MiniBranch()
    _attach_branch_observer(mini, "o2o", diag_box)
    fake_preds = {"feats": [torch.zeros((1, 4, 4, 4)), torch.zeros((1, 4, 2, 2)), torch.zeros((1, 4, 1, 1))]}
    mini.loss(fake_preds, None)
    assert diag_box["current"]["fg_by_level"]["o2o"] == [1, 1, 0]
    diag_box["current"] = _new_epoch_diag_state()  # Rotate epoch dict cleanly
    mini.loss(fake_preds, None)
    assert diag_box["current"]["fg_by_level"]["o2o"] == [1, 1, 0], "Dynamic diag_box rotation failed!"

    # 2. Raw vs FP32 post-filter vt coverage @ IoU 0.75 (0.050001 must NOT quantize below 0.05!)
    infos = [{"stem": "sc1__0_0"}, {"stem": "sc2__0_0"}]
    gt_by_stem = {
        "sc1__0_0": (
            np.array([[47, 47, 53, 47, 53, 53, 47, 53], [84, 84, 96, 84, 96, 96, 84, 96]], dtype=np.float32),
            np.array([0, 0], dtype=np.int64),
        ),
        "sc2__0_0": (
            np.array([[37, 37, 43, 37, 43, 43, 37, 43]], dtype=np.float32),
            np.array([0], dtype=np.int64),
        ),
    }
    bx0 = np.array([[50, 50, 6, 6, 0], [90, 90, 12, 12, 0]], dtype=np.float32)
    sc0 = np.zeros((2, 8), dtype=np.float32); sc0[0, 1] = 0.0002
    bx1 = np.array([[40, 40, 6, 6, 0]], dtype=np.float32)
    sc1 = np.zeros((1, 8), dtype=np.float32); sc1[0, 0] = 0.050001
    cov = compute_vt_coverage_75({"sc1__0_0": bx0, "sc2__0_0": bx1}, {"sc1__0_0": sc0, "sc2__0_0": sc1}, infos, gt_by_stem)
    assert cov["n_vt_gt"] == 2 and abs(cov["raw_vt_cov_75"] - 1.0) < 1e-9
    assert abs(cov["post05_vt_cov_75_cls"] - 0.5) < 1e-9

    # 3. G2 mutation & boundary tests on evaluate_step5_gate()
    valid_pass = {
        "preflight": {"preflight_pass": True, "within_session_fence": True},
        "arms": {
            "C0_Iso": {
                "train_complete": True, "seed": LOCKED_SEED, "epochs": LOCKED_EPOCHS,
                "diag_epochs_logged": LOCKED_EPOCHS,
                "fpn_probe_keys": ["epoch_0_init", "epoch_12", "epoch_24"],
                "pre_attach_full_state_sha256": "abc123",
                "n_params": 2500000,
                "export_standard": {"std_pt": "a.pt"},
            },
            "BoxLive_O2O": {
                "train_complete": True, "seed": LOCKED_SEED, "epochs": LOCKED_EPOCHS,
                "diag_epochs_logged": LOCKED_EPOCHS,
                "fpn_probe_keys": ["epoch_0_init", "epoch_12", "epoch_24"],
                "pre_attach_full_state_sha256": "abc123",
                "n_params": 2500000,
                "export_standard": {"exported": True, "head_class_after": "OBB26", "n_params_after": 2500000, "parity_exact": True},
            },
        },
        "eval": {
            an: {
                "checkpoint_sha_verified": True,
                "pool_parity_abs_diff_e2e_12k": 1e-6,
                "pool_parity_abs_diff_nms_12k": 1e-6,
                "pool_parity_abs_diff_e2e_300": 1e-6,
            }
            for an in ("C0_Iso", "BoxLive_O2O")
        },
        "paired_scene_bootstrap": {
            "meta": {"n_boot": 2000},
            "e2e_maxdet12000": {
                "AP_vt": {"point": 0.0065, "ci_lo": 0.0010, "ci_hi": 0.0120},
                "AP":    {"point": 0.0035, "ci_lo": 0.0005, "ci_hi": 0.0070},
                "AP_t":  {"point": 0.0005, "ci_lo": -0.0010, "ci_hi": 0.0020},
                "AP_s":  {"point": 0.0010, "ci_lo": -0.0005, "ci_hi": 0.0025},
                "AP_m":  {"point": 0.0020, "ci_lo": -0.0015, "ci_hi": 0.0050},
            },
            "nms_maxdet12000": {
                "AP":    {"point": 0.0005, "ci_lo": -0.0010, "ci_hi": 0.0020},
                "AP_vt": {"point": 0.0008, "ci_lo": -0.0008, "ci_hi": 0.0024},
            },
            "e2e_maxdet300": {
                "AP":    {"point": 0.0020, "ci_lo": 0.0000, "ci_hi": 0.0040},
                "AP_vt": {"point": 0.0055, "ci_lo": 0.0008, "ci_hi": 0.0100},
            },
            "vt_coverage_75": {"raw_vt_cov_75": {"point": 0.0320, "ci_lo": 0.0110, "ci_hi": 0.0530}},
        },
        "latency_deploy_maxdet300": {"predict_pipeline_ms": {"C0_Iso_e2e": {"p95_ms": 15.0}, "BoxLive_std_e2e": {"p95_ms": 15.4}}},
        "latency_matched_eval": {"predict_pipeline_ms": {"C0_Iso_e2e": {"mean_ms": 14.2}, "BoxLive_std_e2e": {"mean_ms": 14.3}}},
    }
    assert evaluate_step5_gate(valid_pass)["status"] == "PASS_GO_FULLLIVE_AND_MULTISEED"

    # Unrounded threshold boundaries + kill conditions
    kill_mutations = [
        ("boundary_049996", lambda d: d["paired_scene_bootstrap"]["e2e_maxdet12000"]["AP_vt"].__setitem__("point", 0.0049996)),
        ("boundary_105004", lambda d: d["latency_deploy_maxdet300"]["predict_pipeline_ms"]["BoxLive_std_e2e"].__setitem__("p95_ms", 15.0 * 1.05004)),
        ("ci_zero_vt", lambda d: d["paired_scene_bootstrap"]["e2e_maxdet12000"]["AP_vt"].__setitem__("ci_lo", -0.0001)),
        ("low_ap", lambda d: d["paired_scene_bootstrap"]["e2e_maxdet12000"]["AP"].__setitem__("point", 0.0015)),
        ("low_raw_cov", lambda d: d["paired_scene_bootstrap"]["vt_coverage_75"]["raw_vt_cov_75"].__setitem__("point", 0.015)),
        ("ci_zero_cov", lambda d: d["paired_scene_bootstrap"]["vt_coverage_75"]["raw_vt_cov_75"].__setitem__("ci_lo", 0.0)),
        ("harm_ap_t", lambda d: d["paired_scene_bootstrap"]["e2e_maxdet12000"]["AP_t"].__setitem__("ci_lo", -0.0025)),
        ("harm_nms_ap", lambda d: d["paired_scene_bootstrap"]["nms_maxdet12000"]["AP"].__setitem__("ci_lo", -0.0025)),
        ("harm_nms_vt", lambda d: d["paired_scene_bootstrap"]["nms_maxdet12000"]["AP_vt"].__setitem__("ci_lo", -0.0025)),
        ("fail_300_vt", lambda d: d["paired_scene_bootstrap"]["e2e_maxdet300"]["AP_vt"].__setitem__("ci_lo", 0.0)),
        ("fail_300_ap", lambda d: d["paired_scene_bootstrap"]["e2e_maxdet300"]["AP"].__setitem__("point", -0.0001)),
        ("slow_12k_mean", lambda d: d["latency_matched_eval"]["predict_pipeline_ms"]["BoxLive_std_e2e"].__setitem__("mean_ms", 15.0)),
    ]
    for name, fn in kill_mutations:
        m = copy.deepcopy(valid_pass)
        fn(m)
        g = evaluate_step5_gate(m)
        assert g["status"] == "KILL_BOXLIVE_SHIFT_TO_SECOND_FAMILY_AND_SODA" and not g["gate_pass"], (name, g)

    inc_mutations = [
        ("no_preflight", lambda d: d["preflight"].__setitem__("preflight_pass", False)),
        ("no_fence", lambda d: d["preflight"].__setitem__("within_session_fence", False)),
        ("incomplete_arm", lambda d: d["arms"]["BoxLive_O2O"].__setitem__("train_complete", False)),
        ("missing_fpn_probe", lambda d: d["arms"]["BoxLive_O2O"].__setitem__("fpn_probe_keys", ["epoch_12", "epoch_24"])),
        ("init_hash_diff", lambda d: d["arms"]["BoxLive_O2O"].__setitem__("pre_attach_full_state_sha256", "xyz999")),
        ("pool_drift_e2e", lambda d: d["eval"]["C0_Iso"].__setitem__("pool_parity_abs_diff_e2e_12k", 0.01)),
        ("pool_drift_nms", lambda d: d["eval"]["BoxLive_O2O"].__setitem__("pool_parity_abs_diff_nms_12k", 0.01)),
        ("low_n_boot", lambda d: d["paired_scene_bootstrap"]["meta"].__setitem__("n_boot", 1)),
        ("bad_export_head", lambda d: d["arms"]["BoxLive_O2O"]["export_standard"].__setitem__("head_class_after", "BoxLiveOBB26")),
        ("bad_export_parity", lambda d: d["arms"]["BoxLive_O2O"]["export_standard"].__setitem__("parity_exact", False)),
        ("param_mismatch", lambda d: d["arms"]["BoxLive_O2O"]["export_standard"].__setitem__("n_params_after", 2500001)),
    ]
    for name, fn in inc_mutations:
        m = copy.deepcopy(valid_pass)
        fn(m)
        g = evaluate_step5_gate(m)
        assert g["status"] == "INCONCLUSIVE" and not g["gate_pass"], (name, g)

    # Verify _max_finite_abs_diff catches NaN in later metric keys
    d_ok = {m: 0.1 for m in METRICS_7}
    d_nan = dict(d_ok); d_nan["AP_vt"] = float("nan")
    assert _max_finite_abs_diff(d_ok, d_nan, METRICS_7) == float("inf")

    print("STEP5_TRAIN_GATE SELF-TEST PASSED: clip_skip_accounting, dynamic_diag_box, fp32_vt_cov75, evaluate_step5_gate(PASS+12_KILL+11_INCONCLUSIVE)")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--repo", default="/content/stage_repo")
    p.add_argument("--data", default="/content/aitodr/yolo_woX/aitodr.yaml")
    p.add_argument("--val-images", default="/content/aitodr/yolo_woX/images/val")
    p.add_argument("--val-labels", default="/content/aitodr/labels_dota_val")
    p.add_argument("--out", default="/content/q1_step5_boxlive_t4")
    p.add_argument("--arm", choices=list(STEP5_ARMS), default=None)
    p.add_argument("--seed", type=int, default=LOCKED_SEED)
    p.add_argument("--epochs", type=int, default=LOCKED_EPOCHS)
    p.add_argument("--bootstrap", type=int, default=LOCKED_N_BOOT)
    p.add_argument("--max-session-seconds", type=int, default=19800)
    p.add_argument("--require-gpu-substr", default="T4")
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--smoke-cuda", action="store_true")
    p.add_argument("--eval-paired-gate", action="store_true")
    p.add_argument("--skip-bootstrap", action="store_true")
    p.add_argument("--eval-bootstrap-from-cache", action="store_true")
    a = p.parse_args()

    if a.self_test:
        self_test()
        return
    if a.smoke_cuda:
        smoke_cuda(a)
        return
    if a.eval_bootstrap_from_cache:
        cache_dir = Path(a.out) / "paired_eval" / "eval_caches"
        boot = run_bootstrap_from_cache_dir(cache_dir, Path(a.repo), n_boot=int(a.bootstrap), seed=2026)
        sum_p = Path(a.out) / "STEP5_GATE_SUMMARY.json"
        if sum_p.exists():
            summary = json.loads(sum_p.read_text(encoding="utf-8"))
            summary["paired_scene_bootstrap"] = boot
            summary["step5_gate"] = evaluate_step5_gate(summary)
            write_json_strict(sum_p, summary)
        print("BOOTSTRAP_FROM_CACHE DONE", flush=True)
        return
    if a.eval_paired_gate:
        res = eval_paired_gate(a)
        print("STEP5 GATE VERDICT:", json.dumps(res["step5_gate"], indent=2), flush=True)
        return
    if a.arm:
        res = train_step5_arm(a, a.arm)
        print("STEP5 ARM DONE:", json.dumps(res, indent=2), flush=True)
        return
    raise ValueError("Specify --self-test, --smoke-cuda, --eval-paired-gate, --eval-bootstrap-from-cache, or --arm")


if __name__ == "__main__":
    main()
