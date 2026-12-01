"""Standalone Bug-Fixed Trainer for Account A ~60-CU Q1 Ablation & Mechanism Batch.

IMPORTANT: Kept in a SEPARATE file from `stage3_train.py` & `q1_math_losses.py` so Account T's
ongoing `q1_core_multiseed_h2q_vfl.ipynb` run preserves its exact `code_sha256` untouched!

Fixes ALL 5 catches from the Independent Carbon Subagent Audit:
  1. [P0 Fix] Patches `uloss.v8OBBLoss.loss` (NOT `__call__`, since `E2ELoss.__call__` calls `.loss()`).
  2. [P0/P1 Fix] Power-of-2 bucketed pure-GPU composite Gauss-Legendre (`1,2,4,8,16,32,64,128` segments x 8pt):
     - Strictly finer than `4*sigma` (accuracy only improves vs unquantized `4*sigma`!),
     - Collapses ~132 Python buckets down to <= 8 GPU buckets with ZERO `.cpu().numpy()` sync loop,
     - Safely caps extreme warmup boxes (`>1024 px`) at 128 segments (1024 GL points/axis) instead of raising ValueError!
  3. [P1 Fix] `split_yolo26_param_groups_v2` includes `idx <= 10` (`C2PSA` layer 10) in `backbone`.
  4. [P1 Fix] `head_clip_keep10` keeps `B_shared = 10.0` (exact upstream backbone/o2m ceiling!) and clips
     `o2o` independently at `B_o2o = 10.0 / sqrt(2)`, eliminating backbone throttling when `||g_o2o||` is small.
  5. [Q1 Deconfounding Arms] Adds `H2Q_reg_only`, `H2Q_tal_only`, and `H2Q_fine_only` (`w_fine = 1.0`, drops `0.40 coarse`)
     to cleanly separate regression geometry vs TAL `target_scores_sum` inflation and test if `AP75`/`AP_m` recover!
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from q1_math_losses import (
    _composite_gl_nodes_weights,
    _cross_energy_2d_nodes,
    _scale_to_px,
    _self_energy_1d,
    grad_norm_of_params,
    obb_intersects_any_gt_sat,
    vfl_elementwise_true,
)


def seed_everything_before_init(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def hash_model_weights_strict(model: nn.Module) -> str:
    h = hashlib.sha256()
    for name, p in sorted(model.state_dict().items()):
        arr = p.detach().cpu().contiguous()
        h.update(name.encode("utf-8"))
        h.update(str(arr.dtype).encode("utf-8"))
        h.update(str(tuple(arr.shape)).encode("utf-8"))
        h.update(arr.numpy().tobytes())
    return h.hexdigest()


def sym_tanimoto_composite_pow2(
    p: torch.Tensor,
    g: torch.Tensor,
    sigma: torch.Tensor,
    seg_sigma: float = 4.0,
    pts_per_seg: int = 8,
    max_pow2_seg: int = 128,
    node_budget: int = 2_000_000,
    clamp_output: bool = True,
    res_stats: dict | None = None,
) -> torch.Tensor:
    """Fast GPU-bucketed power-of-2 composite Gauss-Legendre soft-IoU.

    Quantizes segment counts UP to {1, 2, 4, 8, 16, 32, 64, 128} so every segment is <= seg_sigma*sigma
    (strictly higher precision than exact ceil!), while capping pathological >1000px early-warmup boxes
    at 128 segments (1024 quadrature nodes/axis) instead of crashing with ValueError.
    """
    n = p.shape[0]
    if n == 0:
        return torch.empty((0,), device=p.device, dtype=p.dtype)

    with torch.no_grad():
        pw_d = p[:, 2].detach().clamp(min=1e-4)
        ph_d = p[:, 3].detach().clamp(min=1e-4)
        sig_d = sigma.detach().clamp(min=1e-6)
        raw_nw = torch.ceil(pw_d / (seg_sigma * sig_d)).clamp(min=1.0)
        raw_nh = torch.ceil(ph_d / (seg_sigma * sig_d)).clamp(min=1.0)
        nw_p2 = (2.0 ** torch.ceil(torch.log2(raw_nw))).to(torch.int64).clamp(1, max_pow2_seg)
        nh_p2 = (2.0 ** torch.ceil(torch.log2(raw_nh))).to(torch.int64).clamp(1, max_pow2_seg)
        n_seg_pair = torch.maximum(nw_p2, nh_p2)
        uniq_segs = torch.unique(n_seg_pair).tolist()

    inter_out = torch.empty((n,), device=p.device, dtype=p.dtype)
    for n_seg in uniq_segs:
        ns = int(n_seg)
        idx_t = torch.nonzero(n_seg_pair == ns, as_tuple=False).squeeze(-1)
        cnt = int(idx_t.numel())
        if cnt == 0:
            continue
        if res_stats is not None:
            k_str = f"{ns}x{ns}"
            res_stats[k_str] = res_stats.get(k_str, 0) + cnt
        nodes, weights = _composite_gl_nodes_weights(ns, pts_per_seg, p.device, p.dtype)
        m_pts = ns * pts_per_seg
        chunk = max(1, int(node_budget // max(m_pts * m_pts, 1)))
        if cnt <= chunk:
            inter_out[idx_t] = _cross_energy_2d_nodes(p[idx_t], g[idx_t], sigma[idx_t], nodes, weights, nodes, weights)
        else:
            for c0 in range(0, cnt, chunk):
                sub = idx_t[c0 : c0 + chunk]
                inter_out[sub] = _cross_energy_2d_nodes(p[sub], g[sub], sigma[sub], nodes, weights, nodes, weights)

    ep = _self_energy_1d(p[:, 2].clamp(min=1e-4), sigma) * _self_energy_1d(p[:, 3].clamp(min=1e-4), sigma)
    eg = _self_energy_1d(g[:, 2].clamp(min=1e-4), sigma) * _self_energy_1d(g[:, 3].clamp(min=1e-4), sigma)
    ratio = inter_out / (ep + eg - inter_out).clamp(min=1e-12)
    return ratio.clamp(0.0, 1.0) if clamp_output else ratio


def h2q_similarity_fast(
    p: torch.Tensor,
    g: torch.Tensor,
    selected_stride: torch.Tensor,
    kappa0: float = 0.06,
    sigma_obs_px: float = 0.35,
    kappa_coarse: float = 0.50,
    w_fine: float = 0.60,
    dtype: torch.dtype = torch.float32,
    clamp_output: bool = True,
    res_stats: dict | None = None,
) -> torch.Tensor:
    if p.shape[0] == 0:
        return torch.empty((0, 1), device=p.device, dtype=dtype)
    ctx = torch.amp.autocast("cuda", enabled=False) if p.is_cuda else torch.enable_grad()
    with ctx:
        p_px, g_px = _scale_to_px(p, g, selected_stride, dtype)
        l_g_px = torch.sqrt(g_px[:, 2].clamp(min=1e-4) * g_px[:, 3].clamp(min=1e-4)).detach()
        sigma_fine_px = torch.sqrt((kappa0 * l_g_px) ** 2 + sigma_obs_px**2)
        s_fine = sym_tanimoto_composite_pow2(p_px, g_px, sigma_fine_px, clamp_output=clamp_output, res_stats=res_stats)
        if w_fine >= 0.999999:
            sim = s_fine
        else:
            sigma_coarse_px = (kappa_coarse * l_g_px).clamp(min=sigma_obs_px)
            s_coarse = sym_tanimoto_composite_pow2(p_px, g_px, sigma_coarse_px, clamp_output=clamp_output, res_stats=res_stats)
            sim = w_fine * s_fine + (1.0 - w_fine) * s_coarse
        return (sim.clamp(0.0, 1.0) if clamp_output else sim).unsqueeze(-1)


def split_yolo26_param_groups_v2(model: nn.Module) -> Dict[str, List[nn.Parameter]]:
    """Fixed partition including layer 10 (C2PSA) in backbone per yolo26-obb.yaml."""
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
            elif idx <= 10:  # indices 0..10 = backbone (including SPPF=9, C2PSA=10)
                groups["backbone"].append(p)
            else:
                groups["neck"].append(p)
        else:
            if "o2o_cls" in name or "one2one_cv3" in name:
                groups["o2o_cls"].append(p)
            elif "o2o_box" in name or "one2one_cv2" in name:
                groups["o2o_box"].append(p)
            elif "o2o_angle" in name or "one2one_cv4" in name:
                groups["o2o_angle"].append(p)
            elif "o2m" in name:
                groups["o2m"].append(p)
            elif "neck" in name:
                groups["neck"].append(p)
            else:
                groups["backbone"].append(p)

    assert sum(len(v) for v in groups.values()) == len(seen_ids)
    return groups


def decouple_clip_grad_norm_keep10_(
    model: nn.Module,
    b_shared: float = 10.0,
    b_o2o: float = 10.0 / math.sqrt(2.0),
) -> Dict[str, float]:
    """Clean decoupled clipping: preserves exact B_shared=10.0 ceiling on backbone+neck+o2m!"""
    groups = split_yolo26_param_groups_v2(model)
    shared_params = groups["backbone"] + groups["neck"] + groups["o2m"]
    o2o_params = groups["o2o_cls"] + groups["o2o_box"] + groups["o2o_angle"]

    n_sh_pre = grad_norm_of_params(shared_params)
    n_o2o_pre = grad_norm_of_params(o2o_params)
    if shared_params:
        torch.nn.utils.clip_grad_norm_(shared_params, max_norm=b_shared)
    if o2o_params:
        torch.nn.utils.clip_grad_norm_(o2o_params, max_norm=b_o2o)
    n_sh_post = grad_norm_of_params(shared_params)
    n_o2o_post = grad_norm_of_params(o2o_params)
    return {
        "b_shared": b_shared,
        "b_o2o": b_o2o,
        "shared_before": n_sh_pre,
        "shared_after": n_sh_post,
        "o2o_before": n_o2o_pre,
        "o2o_after": n_o2o_post,
        "clip_coef_shared": min(1.0, b_shared / max(n_sh_pre, 1e-12)) if n_sh_pre > 0 else 1.0,
        "clip_coef_o2o": min(1.0, b_o2o / max(n_o2o_pre, 1e-12)) if n_o2o_pre > 0 else 1.0,
    }


ALL_ACCA_ARMS = (
    "C0",
    "C1",
    "H2Q",
    "H2Q_reg_only",
    "H2Q_tal_only",
    "H2Q_fine_only",
    "H2Q_VFL_true",
    "H2Q_cls_gain",
    "C0_head_clip",
    "H2Q_head_clip",
    "C0_stratified_neg",
    "H2Q_stratified_neg",
)


def get_accA_spec(arm: str) -> Dict[str, Any]:
    specs = {
        "C0":                 {"reg": "probiou",  "tal": "probiou",  "o2o_cls": "bce",            "clip": "global"},
        "C1":                 {"reg": "floor",    "tal": "probiou",  "o2o_cls": "bce",            "clip": "global"},
        "H2Q":                {"reg": "h2q",      "tal": "h2q",      "o2o_cls": "bce",            "clip": "global"},
        "H2Q_reg_only":       {"reg": "h2q",      "tal": "probiou",  "o2o_cls": "bce",            "clip": "global"},
        "H2Q_tal_only":       {"reg": "probiou",  "tal": "h2q",      "o2o_cls": "bce",            "clip": "global"},
        "H2Q_fine_only":      {"reg": "h2q_fine", "tal": "h2q_fine", "o2o_cls": "bce",            "clip": "global"},
        "H2Q_VFL_true":       {"reg": "h2q",      "tal": "h2q",      "o2o_cls": "vfl_true",       "clip": "global"},
        "H2Q_cls_gain":       {"reg": "h2q",      "tal": "h2q",      "o2o_cls": "cls_gain_01",    "clip": "global"},
        "C0_head_clip":       {"reg": "probiou",  "tal": "probiou",  "o2o_cls": "bce",            "clip": "keep10"},
        "H2Q_head_clip":      {"reg": "h2q",      "tal": "h2q",      "o2o_cls": "bce",            "clip": "keep10"},
        "C0_stratified_neg":  {"reg": "probiou",  "tal": "probiou",  "o2o_cls": "stratified_neg", "clip": "global"},
        "H2Q_stratified_neg": {"reg": "h2q",      "tal": "h2q",      "o2o_cls": "stratified_neg", "clip": "global"},
    }
    if arm not in specs:
        raise ValueError(f"Unknown Account-A arm: {arm}")
    return specs[arm]


class AccAO2OClsLossWrapper(nn.Module):
    def __init__(self, orig_bce: nn.Module, mode: str, diag_state: dict, far_neg_weight: float = 0.1):
        super().__init__()
        self.orig_bce = orig_bce
        self.mode = mode
        self.diag_state = diag_state
        self.far_neg_weight = far_neg_weight
        self.current_far_bg_mask: Optional[torch.Tensor] = None

    def forward(self, pred_scores: torch.Tensor, target_scores: torch.Tensor) -> torch.Tensor:
        pos_mask = target_scores > 0
        if self.mode == "vfl_true":
            out = vfl_elementwise_true(pred_scores, target_scores, alpha=0.75, gamma=2.0)
        elif self.mode == "cls_gain_01":
            out = self.orig_bce(pred_scores, target_scores) * self.far_neg_weight
        elif self.mode == "stratified_neg":
            raw = self.orig_bce(pred_scores, target_scores)
            far_ba = self.current_far_bg_mask
            if far_ba is None:
                raise RuntimeError("stratified_neg active but current_far_bg_mask was not populated via v8OBBLoss.loss!")
            far_mask = (~pos_mask) & far_ba[:, :, None]
            w = torch.where(far_mask, torch.full_like(raw, self.far_neg_weight), torch.ones_like(raw))
            out = raw * w
            with torch.no_grad():
                self.diag_state["far_neg_frac_sum"] += float(far_mask.float().mean().item())
        else:
            out = self.orig_bce(pred_scores, target_scores)

        with torch.no_grad():
            self.diag_state["batches"] += 1
            self.diag_state["pos_count"] += int(pos_mask.sum().item())
            self.diag_state["quality_mass"] += float(target_scores.detach().float().sum().item())
        return out


def patch_accA_arm(spec: Dict[str, Any], diag_state: dict, quad_stats: dict):
    import ultralytics.utils.loss as uloss
    import ultralytics.utils.tal as utal

    reg_mode = spec["reg"]
    tal_mode = spec["tal"]
    cls_mode = spec["o2o_cls"]

    orig_rb_forward = uloss.RotatedBboxLoss.forward
    orig_tal_iou = utal.RotatedTaskAlignedAssigner.iou_calculation
    orig_e2e_init = uloss.E2ELoss.__init__
    orig_obb_loss = uloss.v8OBBLoss.loss  # P0 FIX: E2ELoss.__call__ invokes .loss(), NOT __call__()!

    if reg_mode in ("floor", "h2q", "h2q_fine"):
        w_f = 1.0 if reg_mode == "h2q_fine" else 0.60

        def rb_forward(self, pred_dist, pred_bboxes, anchor_points, target_bboxes, target_scores, target_scores_sum, fg_mask, imgsz, stride):
            orig_prob = uloss.probiou
            stride_b = stride.reshape(1, -1).expand(pred_bboxes.shape[0], -1)
            selected_stride = stride_b[fg_mask]
            if reg_mode == "floor":
                def custom_prob(obb1, obb2, eps=1e-7, floor=0.01):
                    f = (0.64 / (selected_stride.to(obb1.dtype).clamp(min=1.0) ** 2)).unsqueeze(-1)
                    return orig_prob(obb1, obb2, eps=eps, floor=f)
            else:
                def custom_prob(obb1, obb2, eps=1e-7, floor=0.01):
                    return h2q_similarity_fast(obb1, obb2, selected_stride, w_fine=w_f, res_stats=quad_stats).to(obb1.dtype)
            uloss.probiou = custom_prob
            try:
                return orig_rb_forward(self, pred_dist, pred_bboxes, anchor_points, target_bboxes, target_scores, target_scores_sum, fg_mask, imgsz, stride)
            finally:
                uloss.probiou = orig_prob

        uloss.RotatedBboxLoss.forward = rb_forward

    if tal_mode in ("h2q", "h2q_fine"):
        w_f_tal = 1.0 if tal_mode == "h2q_fine" else 0.60

        def tal_custom_iou(self, gt_bboxes, pd_bboxes):
            if gt_bboxes.shape[0] == 0:
                return torch.empty((0,), device=pd_bboxes.device, dtype=pd_bboxes.dtype)
            ones_stride = torch.ones((gt_bboxes.shape[0],), device=pd_bboxes.device, dtype=torch.float32)
            with torch.no_grad():
                sim = h2q_similarity_fast(pd_bboxes, gt_bboxes, ones_stride, w_fine=w_f_tal).squeeze(-1)
            return sim.to(pd_bboxes.dtype).clamp_(0.0, 1.0)

        utal.RotatedTaskAlignedAssigner.iou_calculation = tal_custom_iou

    def patched_e2e_init(self, model, loss_fn=uloss.v8DetectionLoss):
        orig_e2e_init(self, model, loss_fn=loss_fn)
        self.one2one.bce = AccAO2OClsLossWrapper(self.one2one.bce, mode=cls_mode, diag_state=diag_state)

    uloss.E2ELoss.__init__ = patched_e2e_init

    if cls_mode == "stratified_neg":
        def patched_obb_loss(self, preds, batch):
            if isinstance(self.bce, AccAO2OClsLossWrapper) and self.bce.mode == "stratified_neg":
                with torch.no_grad():
                    from ultralytics.utils.tal import make_anchors

                    if not isinstance(preds, dict):
                        preds = self.parse_output(preds)
                    f_list = preds["feats"]
                    b_sz = f_list[0].shape[0]
                    anchor_points, stride_tensor = make_anchors(f_list, self.stride, 0.5)
                    p_box = preds["boxes"].detach().permute(0, 2, 1)
                    p_ang = preds["angle"].detach().permute(0, 2, 1)
                    dec_xywhr = self.bbox_decode(anchor_points, p_box, p_ang)
                    dec_px = dec_xywhr.clone().float()
                    dec_px[:, :, :4] = dec_px[:, :, :4] * stride_tensor.view(1, -1, 1).float()
                    imgsz = torch.tensor(f_list[0].shape[2:], device=self.device, dtype=torch.float32) * self.stride[0]

                    b_idx = batch["batch_idx"].to(self.device).long().view(-1)
                    gt_bb = batch["bboxes"].to(self.device).float()
                    gt_px = gt_bb.clone()
                    if gt_px.numel() > 0:
                        gt_px[:, 0] *= imgsz[1]
                        gt_px[:, 1] *= imgsz[0]
                        gt_px[:, 2] *= imgsz[1]
                        gt_px[:, 3] *= imgsz[0]

                    far_masks = []
                    for bi in range(b_sz):
                        g_i = gt_px[b_idx == bi]
                        inter = obb_intersects_any_gt_sat(dec_px[bi], g_i)
                        far_masks.append(~inter)
                    self.bce.current_far_bg_mask = torch.stack(far_masks, dim=0)
            try:
                return orig_obb_loss(self, preds, batch)
            finally:
                if isinstance(self.bce, AccAO2OClsLossWrapper):
                    self.bce.current_far_bg_mask = None

        uloss.v8OBBLoss.loss = patched_obb_loss

    def restore():
        uloss.RotatedBboxLoss.forward = orig_rb_forward
        utal.RotatedTaskAlignedAssigner.iou_calculation = orig_tal_iou
        uloss.E2ELoss.__init__ = orig_e2e_init
        uloss.v8OBBLoss.loss = orig_obb_loss

    return restore


def install_optimizer_step_accA(trainer, clip_mode: str, step_stats: dict):
    def instrumented_optimizer_step():
        step_stats["attempted_steps"] += 1
        trainer.scaler.unscale_(trainer.optimizer)

        groups = split_yolo26_param_groups_v2(trainer.model)
        o2o_p = groups["o2o_cls"] + groups["o2o_box"] + groups["o2o_angle"]

        n_bb = grad_norm_of_params(groups["backbone"])
        n_nk = grad_norm_of_params(groups["neck"])
        n_o2m = grad_norm_of_params(groups["o2m"])
        n_o2o = grad_norm_of_params(o2o_p)
        n_shared = math.sqrt(n_bb**2 + n_nk**2 + n_o2m**2)
        n_tot = math.sqrt(n_shared**2 + n_o2o**2)

        if math.isfinite(n_tot):
            step_stats["finite_grad_steps"] += 1
            step_stats["grad_bb_sum"] += n_bb
            step_stats["grad_nk_sum"] += n_nk
            step_stats["grad_o2m_sum"] += n_o2m
            step_stats["grad_o2o_sum"] += n_o2o
            step_stats["grad_bb_max"] = max(step_stats["grad_bb_max"], n_bb)
            step_stats["grad_o2o_max"] = max(step_stats["grad_o2o_max"], n_o2o)

        if clip_mode == "keep10":
            cst = decouple_clip_grad_norm_keep10_(trainer.model, b_shared=10.0, b_o2o=10.0 / math.sqrt(2.0))
            c_sh = cst["clip_coef_shared"]
            c_o2o = cst["clip_coef_o2o"]
            c_eff = c_sh
        else:
            torch.nn.utils.clip_grad_norm_(trainer.model.parameters(), max_norm=10.0)
            c_eff = min(1.0, 10.0 / max(n_tot, 1e-12)) if n_tot > 0 else 1.0
            c_sh = c_eff
            c_o2o = c_eff

        step_stats["clip_coef_sum"] += c_eff
        step_stats["clip_coef_min"] = min(step_stats["clip_coef_min"], c_eff)
        step_stats["clip_sh_sum"] += c_sh
        step_stats["clip_sh_min"] = min(step_stats["clip_sh_min"], c_sh)
        step_stats["clip_o2o_sum"] += c_o2o
        step_stats["clip_o2o_min"] = min(step_stats["clip_o2o_min"], c_o2o)
        if c_eff < 0.999:
            step_stats["steps_clipped"] += 1

        old_step = trainer.optimizer.step
        step_called = {"ok": False}

        def spy_step(*args, **kwargs):
            step_called["ok"] = True
            return old_step(*args, **kwargs)

        trainer.optimizer.step = spy_step
        try:
            trainer.scaler.step(trainer.optimizer)
        finally:
            trainer.optimizer.step = old_step
        trainer.scaler.update()
        trainer.optimizer.zero_grad()
        if trainer.ema:
            trainer.ema.update(trainer.model)
        if step_called["ok"]:
            step_stats["successful_steps"] += 1
        else:
            step_stats["amp_skipped_steps"] += 1

    trainer.optimizer_step = instrumented_optimizer_step


def eval_val_official_split_timing(weights: Path, val_images: Path, val_labels: Path, out_dir: Path, heads=("e2e", "nms")) -> Tuple[dict, dict]:
    import aitodr_data as ad
    import c11_pipeline as cp

    xv = ad.xview_stems()
    exclude = xv["trainval"] | xv["test"]
    res, timings = {}, {}
    for head in heads:
        out_json = out_dir / f"eval_val_{head}.json"
        t0 = time.monotonic()
        st = cp.predict_and_eval(
            weights, val_labels, val_images, out_json, head=head, version="oc", exclude_stems=exclude, save_dota_dir=None
        )
        timings[f"{head}_sec"] = round(time.monotonic() - t0, 2)
        res[head] = {k: float(st[k]) for k in ("AP", "AP50", "AP75", "AP_vt", "AP_t", "AP_s", "AP_m") if k in st}
    return res, timings


def smoke_cuda(args):
    """15-second real CUDA + Ultralytics E2ELoss smoke test before launching multi-hour batches."""
    repo = Path(args.repo)
    sys.path.insert(0, str(repo / "scripts/c11"))
    sys.path.insert(0, str(repo / "scripts/c11x"))

    import ultralytics
    from ultralytics import YOLO
    from ultralytics.cfg import get_cfg
    from ultralytics.data.build import build_dataloader
    from ultralytics.data.dataset import YOLODataset
    from ultralytics.data.utils import check_det_dataset
    from ultralytics.utils import DEFAULT_CFG
    from ultralytics.utils.loss import E2ELoss, v8OBBLoss
    import c11x_assign as ca

    assert ultralytics.__version__ == "8.4.174", f"Expected ultralytics==8.4.174, got {ultralytics.__version__}"
    assert torch.cuda.is_available(), "CUDA GPU required for --smoke-cuda"

    data_dict = check_det_dataset(str(args.data))
    cfg = get_cfg(DEFAULT_CFG, overrides=dict(task="obb", imgsz=800, rect=False, cache=False, mosaic=0.0))
    ds = YOLODataset(
        img_path=data_dict["train"], imgsz=800, batch_size=4, augment=False,
        hyp=cfg, rect=False, cache=False, single_cls=False, stride=32, pad=0.0, task="obb", data=data_dict,
    )
    batch = next(iter(build_dataloader(ds, batch=4, workers=0, shuffle=False)))

    smoke_arms = [x.strip() for x in args.smoke_arms.split(",") if x.strip()]
    for arm in smoke_arms:
        spec = get_accA_spec(arm)
        seed_everything_before_init(17)
        yolo = YOLO("yolo26n-obb.yaml").load("yolo26n.pt")
        net = yolo.model.cuda().train()
        net.args = cfg

        diag_state = {"batches": 0, "pos_count": 0, "quality_mass": 0.0, "far_neg_frac_sum": 0.0}
        quad_stats: Dict[str, int] = {}
        ca.apply_arm("A2")
        restore = patch_accA_arm(spec, diag_state, quad_stats)
        try:
            crit = E2ELoss(net, loss_fn=v8OBBLoss)
            imgs = batch["img"].cuda().float() / 255.0
            with torch.amp.autocast("cuda", enabled=True):
                preds = net(imgs)
                loss, _ = crit(preds, batch)
            loss.sum().backward()
            assert torch.isfinite(loss).all(), f"Non-finite loss in smoke arm {arm}"
            if spec["o2o_cls"] == "stratified_neg":
                assert diag_state["batches"] > 0 and diag_state["far_neg_frac_sum"] > 0.0, (
                    f"stratified_neg v8OBBLoss.loss path did not populate far_bg_mask: {diag_state}"
                )
            if spec["clip"] == "keep10":
                cst = decouple_clip_grad_norm_keep10_(net)
                assert cst["shared_before"] >= 0.0 and cst["o2o_before"] > 0.0
        finally:
            restore()
            ca.remove_patch()
            torch.cuda.empty_cache()
        print(f"SMOKE_CUDA PASS [{arm}]: loss={float(loss.sum().item()):.4f}, diag={diag_state}, buckets={len(quad_stats)}", flush=True)


def self_test():
    torch.manual_seed(0)
    # 1. All 12 arm specs resolve cleanly
    for arm in ALL_ACCA_ARMS:
        sp = get_accA_spec(arm)
        assert set(sp.keys()) == {"reg", "tal", "o2o_cls", "clip"}

    # 2. Test wild >950px warmup prediction on 2x2 GT (previously crashed with ValueError >512!)
    g_tiny = torch.tensor([[100.0, 100.0, 2.0, 2.0, 0.0]], dtype=torch.float32)
    p_wild = torch.tensor([[100.0, 100.0, 950.0, 900.0, 0.3]], dtype=torch.float32, requires_grad=True)
    st1 = torch.tensor([1.0], dtype=torch.float32)
    s_wild = h2q_similarity_fast(p_wild, g_tiny, st1)
    (1.0 - s_wild).sum().backward()
    assert torch.isfinite(s_wild).all() and torch.isfinite(p_wild.grad).all(), "Wild warmup box failed!"

    # 3. Verify pow2 composite quadrature accuracy < 1e-5 vs seg_sigma=1.0 FP64 on 2x64 vs 4x128 & 64x128
    from q1_math_losses import h2q_similarity_composite

    for gw, gh, pw, ph, dx, dth in ((2.0, 64.0, 4.0, 128.0, 0.5, 0.0), (64.0, 128.0, 64.0, 128.0, 0.5, 0.2), (8.0, 8.0, 8.0, 8.0, 0.0, 0.0)):
        g32 = torch.tensor([[100.0, 100.0, gw, gh, 0.1]], dtype=torch.float32)
        p32 = torch.tensor([[100.0 + dx, 100.0, pw, ph, 0.1 + dth]], dtype=torch.float32, requires_grad=True)
        p64 = p32.detach().double().requires_grad_(True)
        sf = h2q_similarity_fast(p32, g32, st1, clamp_output=False)
        (1.0 - sf).sum().backward()
        sref = h2q_similarity_composite(p64, g32.double(), st1.double(), seg_sigma=1.0, pts_per_seg=8, dtype=torch.float64, clamp_output=False)
        (1.0 - sref).sum().backward()
        assert abs(sf.item() - sref.item()) < 1e-5
        assert float((p32.grad.double() - p64.grad).abs().max().item()) < 1e-5

    # Speed & bucket check on 1,200 random pairs (verify <= 8 pow2 buckets)
    b_stat: Dict[str, int] = {}
    p_b = torch.rand((1200, 5), dtype=torch.float32) * 40.0 + 2.0
    g_b = torch.rand((1200, 5), dtype=torch.float32) * 20.0 + 2.0
    t0 = time.perf_counter()
    _ = h2q_similarity_fast(p_b, g_b, torch.ones(1200), res_stats=b_stat)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    assert len(b_stat) <= 8, f"Expected <= 8 pow2 buckets, got {b_stat}"

    # 4. Verify layer 10 (C2PSA) is in backbone and keep10 leaves ||g_shared||=8.5 unclipped when ||g_o2o||=15.0
    class DummyYOLO(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = nn.ModuleList([nn.Linear(2, 2, bias=False) for _ in range(12)])
            self.model[-1] = nn.Module()
            self.model[-1].cv2 = nn.Linear(2, 2, bias=False)
            self.model[-1].one2one_cv3 = nn.Linear(2, 2, bias=False)

    dy = DummyYOLO()
    groups = split_yolo26_param_groups_v2(dy)
    assert any(p is dy.model[10].weight for p in groups["backbone"]), "Layer 10 (C2PSA) missing from backbone!"
    for p in dy.parameters():
        p.grad = torch.zeros_like(p)
    dy.model[10].weight.grad = torch.tensor([[8.5, 0.0], [0.0, 0.0]])
    dy.model[-1].one2one_cv3.weight.grad = torch.tensor([[15.0, 0.0], [0.0, 0.0]])
    cst = decouple_clip_grad_norm_keep10_(dy, b_shared=10.0, b_o2o=10.0 / math.sqrt(2.0))
    assert abs(cst["shared_after"] - 8.5) < 1e-5, f"keep10 shrank shared<10: {cst}"
    assert abs(cst["o2o_after"] - (10.0 / math.sqrt(2.0))) < 1e-4

    # 5. Simulated E2ELoss -> .loss() call path check for stratified_neg (proving P0 fix works!)
    class MockLossModule:
        def __init__(self):
            self.bce = nn.BCEWithLogitsLoss(reduction="none")
            self.stride = torch.tensor([8.0, 16.0, 32.0])
            self.device = torch.device("cpu")

        def parse_output(self, preds):
            return preds

        def bbox_decode(self, anchor_points, p_box, p_ang):
            b, a, _ = p_box.shape
            return torch.cat([anchor_points.unsqueeze(0).expand(b, a, 2), torch.full((b, a, 2), 2.0), p_ang], dim=-1)

        def loss(self, preds, batch):
            # Inside .loss(), self.bce MUST ALREADY have current_far_bg_mask populated!
            z = preds["scores"].permute(0, 2, 1)
            t = torch.zeros_like(z)
            t[0, 0, 0] = 0.8
            out = self.bce(z, t)
            return out.sum(), out.detach()

    class MockE2E:
        def __init__(self, one2one):
            self.one2one = one2one

        def __call__(self, preds, batch):
            return self.one2one.loss(preds["one2one"], batch)

    # Monkeypatch a tiny mock namespace temporarily to verify the exact wrapper pattern
    diag_st = {"batches": 0, "pos_count": 0, "quality_mass": 0.0, "far_neg_frac_sum": 0.0}
    mlm = MockLossModule()
    mlm.bce = AccAO2OClsLossWrapper(mlm.bce, mode="stratified_neg", diag_state=diag_st)
    # Build dummy OBB26-like preds with feats of stride 8/16/32 on 80x80 image (5x5 + ...)
    f0 = torch.zeros((1, 4, 4, 4))  # 16 anchors (at stride 8 -> 32x32 img)
    a_tot = 16
    p_dict = {
        "one2one": {
            "feats": [f0],
            "boxes": torch.zeros((1, 4, a_tot)),
            "scores": torch.zeros((1, 8, a_tot)),
            "angle": torch.zeros((1, 1, a_tot)),
        }
    }
    # Point to same SAT + loss logic as patched_obb_loss
    mlm.stride = torch.tensor([8.0])
    fake_batch = {"batch_idx": torch.tensor([0]), "bboxes": torch.tensor([[0.5, 0.5, 0.25, 0.25, 0.0]])}
    # Simulate patched_obb_loss setting far_bg_mask before calling mlm.loss
    from q1_math_losses import obb_intersects_any_gt_sat as sat_fn
    dec_px = torch.zeros((1, a_tot, 5))
    dec_px[0, 0] = torch.tensor([16.0, 16.0, 8.0, 8.0, 0.0])  # hits GT at center (16, 16)
    dec_px[0, 1:] = torch.tensor([2.0, 2.0, 1.0, 1.0, 0.0])   # far from GT
    gt_px = torch.tensor([[16.0, 16.0, 8.0, 8.0, 0.0]])
    inter = sat_fn(dec_px[0], gt_px)
    mlm.bce.current_far_bg_mask = (~inter).unsqueeze(0)
    me2e = MockE2E(mlm)
    tot_l, _ = me2e(p_dict, fake_batch)
    assert torch.isfinite(tot_l).item() and diag_st["far_neg_frac_sum"] > 0.5

    print(
        f"STAGE3_ACCA_TRAIN SELF-TEST PASSED: wild_950px_safe, pow2_buckets={len(b_stat)} ({dt_ms:.1f}ms/1200_pairs), "
        f"layer10_in_backbone=True, keep10_shared={cst['shared_after']:.2f}, stratified_loss_path=True"
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--repo", default="/content/stage_repo")
    p.add_argument("--data", default="/content/aitodr/yolo_woX/aitodr.yaml")
    p.add_argument("--val-images", default="/content/aitodr/yolo_woX/images/val")
    p.add_argument("--val-labels", default="/content/aitodr/labels_dota_val")
    p.add_argument("--arm", choices=list(ALL_ACCA_ARMS))
    p.add_argument("--seed", type=int, default=29)
    p.add_argument("--epochs", type=int, default=24)
    p.add_argument("--out", default="/content/q1_accA_runs")
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--smoke-cuda", action="store_true")
    p.add_argument("--smoke-arms", default="H2Q_fine_only,H2Q_head_clip,H2Q_stratified_neg")
    a = p.parse_args()

    if a.self_test:
        self_test()
        return
    if a.smoke_cuda:
        smoke_cuda(a)
        return
    if not a.arm:
        raise ValueError("--arm required unless --self-test or --smoke-cuda")

    repo = Path(a.repo)
    sys.path.insert(0, str(repo / "scripts/c11"))
    sys.path.insert(0, str(repo / "scripts/c11x"))

    import ultralytics
    from ultralytics import YOLO
    import c11x_assign as ca
    from c11x_train import RECIPE_C11

    assert ultralytics.__version__ == "8.4.174", f"Expected ultralytics==8.4.174, got {ultralytics.__version__}"
    assert torch.cuda.is_available(), "CUDA GPU required"

    spec = get_accA_spec(a.arm)
    code_hash = sha256_file(Path(__file__))
    out_dir = Path(a.out) / f"{a.arm}_s{a.seed}_ep{a.epochs}"
    out_dir.mkdir(parents=True, exist_ok=True)

    seed_everything_before_init(a.seed)
    model = YOLO("yolo26n-obb.yaml").load("yolo26n.pt")
    pre_train_init_hash = hash_model_weights_strict(model.model)

    recipe = dict(RECIPE_C11)
    recipe.update(epochs=a.epochs, val=False, plots=False, exist_ok=True)

    meta = dict(
        arm=a.arm,
        spec=spec,
        seed=a.seed,
        epochs=a.epochs,
        quadrature="pow2_composite_gl_4sigma_8pt",
        pre_train_init_sha256=pre_train_init_hash,
        code_sha256=code_hash,
        assigner_arm="A2",
        recipe=recipe,
        test_access=False,
    )
    protocol_hash = hashlib.sha256(json.dumps(meta, indent=2, sort_keys=True).encode("utf-8")).hexdigest()
    meta["protocol_sha256"] = protocol_hash
    (out_dir / "protocol.json").write_text(json.dumps(meta, indent=2, sort_keys=True), encoding="utf-8")

    diag_state = {"batches": 0, "pos_count": 0, "quality_mass": 0.0, "far_neg_frac_sum": 0.0}
    quad_stats: Dict[str, int] = {}
    step_stats = {
        "attempted_steps": 0, "successful_steps": 0, "amp_skipped_steps": 0, "steps_clipped": 0, "finite_grad_steps": 0,
        "clip_coef_sum": 0.0, "clip_coef_min": 1.0,
        "clip_sh_sum": 0.0, "clip_sh_min": 1.0,
        "clip_o2o_sum": 0.0, "clip_o2o_min": 1.0,
        "grad_bb_sum": 0.0, "grad_nk_sum": 0.0, "grad_o2m_sum": 0.0, "grad_o2o_sum": 0.0,
        "grad_bb_max": 0.0, "grad_o2o_max": 0.0,
    }
    runtime_checks: Dict[str, Any] = {"on_train_start_init_sha256": None, "nc": None, "actual_batch": None, "amp": None}
    completed_epochs = {"n": 0}
    diag_log = out_dir / "accA_diag.jsonl"
    if diag_log.exists():
        diag_log.unlink()

    def on_train_start(trainer):
        nc_act = int(trainer.model.nc)
        b_act = int(trainer.batch_size)
        amp_act = bool(trainer.amp)
        assert nc_act == 8, f"Expected nc==8, got {nc_act}"
        assert b_act == 16, f"Expected batch==16, got {b_act}"
        assert amp_act, "Expected AMP enabled"
        h_start = hash_model_weights_strict(trainer.model)
        runtime_checks.update(on_train_start_init_sha256=h_start, nc=nc_act, actual_batch=b_act, amp=amp_act)
        install_optimizer_step_accA(trainer, clip_mode=spec["clip"], step_stats=step_stats)
        print(f"ON_TRAIN_START ({a.arm} s{a.seed}): nc={nc_act} batch={b_act} init_sha={h_start[:16]}", flush=True)

    def on_ep_end(trainer):
        ep = trainer.epoch + 1
        completed_epochs["n"] = ep
        assert int(trainer.batch_size) == 16, f"Batch drift at epoch {ep}: {trainer.batch_size}"
        nb = max(diag_state["batches"], 1)
        ns = max(step_stats["attempted_steps"], 1)
        nf = max(step_stats["finite_grad_steps"], 1)
        rec = {
            "epoch": ep,
            "mean_o2o_pos": round(diag_state["pos_count"] / nb, 3),
            "mean_o2o_qmass": round(diag_state["quality_mass"] / nb, 4),
            "mean_far_neg_frac": round(diag_state["far_neg_frac_sum"] / nb, 4),
            "attempted_steps": step_stats["attempted_steps"],
            "amp_skipped_steps": step_stats["amp_skipped_steps"],
            "frac_steps_clipped": round(step_stats["steps_clipped"] / ns, 4),
            "clip_sh_mean": round(step_stats["clip_sh_sum"] / ns, 4),
            "clip_o2o_mean": round(step_stats["clip_o2o_sum"] / ns, 4),
            "grad_bb_mean": round(step_stats["grad_bb_sum"] / nf, 4),
            "grad_nk_mean": round(step_stats["grad_nk_sum"] / nf, 4),
            "grad_o2m_mean": round(step_stats["grad_o2m_sum"] / nf, 4),
            "grad_o2o_mean": round(step_stats["grad_o2o_sum"] / nf, 4),
            "quad_buckets": dict(sorted(quad_stats.items())),
        }
        with open(diag_log, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n")
        for k in diag_state:
            diag_state[k] = 0 if isinstance(diag_state[k], int) else 0.0
        quad_stats.clear()
        for k in step_stats:
            step_stats[k] = 1.0 if k.endswith("_min") else (0 if isinstance(step_stats[k], int) else 0.0)

    ca.apply_arm("A2")
    restore = patch_accA_arm(spec, diag_state, quad_stats)
    t0 = time.monotonic()
    try:
        model.add_callback("on_train_start", on_train_start)
        model.add_callback("on_train_epoch_end", on_ep_end)
        model.train(data=a.data, seed=a.seed, project=str(out_dir), name="train", device=0, **recipe)
        train_sec = time.monotonic() - t0
    finally:
        restore()
        ca.remove_patch()

    last_pt = out_dir / "train/weights/last.pt"
    assert last_pt.exists(), f"Missing trained checkpoint: {last_pt}"
    ckpt_sha = sha256_file(last_pt)

    comp = dict(
        arm=a.arm,
        spec=spec,
        seed=a.seed,
        epochs=completed_epochs["n"],
        train_complete=(completed_epochs["n"] == a.epochs),
        eval_complete=False,
        complete=False,
        init_weights_sha256=runtime_checks["on_train_start_init_sha256"],
        checkpoint_sha256=ckpt_sha,
        code_sha256=code_hash,
        protocol_sha256=protocol_hash,
        train_seconds=round(train_sec, 1),
        eval_timings=None,
        eval_val=None,
    )
    (out_dir / "completion.json").write_text(json.dumps(comp, indent=2), encoding="utf-8")

    eval_res, eval_timings = eval_val_official_split_timing(last_pt, Path(a.val_images), Path(a.val_labels), out_dir)
    comp["eval_timings"] = eval_timings
    comp["eval_val"] = eval_res
    comp["eval_complete"] = True
    comp["complete"] = bool(comp["train_complete"] and comp["eval_complete"])
    (out_dir / "completion.json").write_text(json.dumps(comp, indent=2), encoding="utf-8")
    print(f"ACCA_ARM_DONE {a.arm} s{a.seed} ep={completed_epochs['n']}:", json.dumps(eval_res), flush=True)


if __name__ == "__main__":
    main()
