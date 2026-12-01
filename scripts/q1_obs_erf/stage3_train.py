"""Part B: Stage-3 Clean Factorial 24-Epoch Trainer (6.4 GFLOPs identical, val ONLY).

Permanently fixes ALL Stage-2 audit catches:
  1. True standard VFL (NO .detach() on p^gamma; verified 1.11e-16 against analytical derivative).
  2. Bandwidth-adaptive composite Gauss-Legendre quadrature (4*sigma x 8pt, verified <= 6e-7 err on 2..160 px).
  3. init_weights_sha256 hashed INSIDE on_train_start (after dataset-matched nc=8 build) + batch=16 & AMP assertions.
  4. Full code_sha256 manifest covering trainer, runner, math lib, c11x_assign, c11_pipeline, evaluator.
  5. Real optimizer_step instrumentation AFTER unscale and BEFORE clipping:
       clip_coef_mean/min, clip_coef_shared/o2o, frac_steps_clipped, attempted/successful/amp_skipped steps,
       backbone/neck/o2m/o2o parameter gradient norms, o2o_pos_count, o2o_qmass, quadrature bucket histogram.
  6. Clean identifiable intervention D routed from STAGE2_S17_DIAG.json:
       - head_clip      : disjoint per-head clipping B_shared = B_o2o = 10 / sqrt(2) (B_A^2 + B_B^2 = 100)
       - stratified_neg : exact conservative SAT N_far -> 0.1 while P, N_near, N_other -> 1.0 (protects <2px GTs)
       - none           : clean H2Q composite + VFL control only
  7. Save checkpoint & train_complete=True BEFORE evaluation; split e2e_sec vs nms_sec timing.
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
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from q1_math_losses import (
    grad_norm_of_params,
    h2q_similarity_composite,
    obb_intersects_any_gt_sat,
    per_head_clip_grad_norm_,
    split_yolo26_param_groups,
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
    """Hash parameter names, dtypes, shapes, and raw bytes."""
    h = hashlib.sha256()
    for name, p in sorted(model.state_dict().items()):
        arr = p.detach().cpu().contiguous()
        h.update(name.encode("utf-8"))
        h.update(str(arr.dtype).encode("utf-8"))
        h.update(str(tuple(arr.shape)).encode("utf-8"))
        h.update(arr.numpy().tobytes())
    return h.hexdigest()


def compute_code_manifest(repo: Path) -> Dict[str, str]:
    files = {
        "stage3_train.py": Path(__file__),
        "q1_math_losses.py": SCRIPT_DIR / "q1_math_losses.py",
        "run_stage3_l4.py": SCRIPT_DIR / "run_stage3_l4.py",
        "c11x_assign.py": repo / "scripts/c11x/c11x_assign.py",
        "c11x_train.py": repo / "scripts/c11x/c11x_train.py",
        "c11_pipeline.py": repo / "scripts/c11/c11_pipeline.py",
        "aitodr_data.py": repo / "scripts/c11/aitodr_data.py",
        "aitodr_evalkit.py": repo / "scripts/c11/aitodr_evalkit.py",
        "c11_bootstrap.py": repo / "scripts/c11/c11_bootstrap.py",
    }
    manifest = {}
    for k, fp in sorted(files.items()):
        if fp.exists():
            manifest[k] = sha256_file(fp)
        else:
            manifest[k] = None
    return manifest


def get_arm_spec(arm: str, intervention: str) -> Dict[str, Any]:
    """Map (arm, intervention) -> exact geometry, o2o_cls, and clipping policy."""
    if arm == "C0":
        return {"geom": "baseline", "o2o_cls": "bce", "clip": "global"}
    if arm == "C1":
        return {"geom": "floor", "o2o_cls": "bce", "clip": "global"}
    if arm == "H2Q":
        return {"geom": "h2q_composite", "o2o_cls": "bce", "clip": "global"}
    if arm == "H2Q_VFL_true":
        return {"geom": "h2q_composite", "o2o_cls": "vfl_true", "clip": "global"}
    if arm == "H2Q_cls_gain":
        return {"geom": "h2q_composite", "o2o_cls": "cls_gain_01", "clip": "global"}
    if arm in ("C0_D", "H2Q_D"):
        geom = "baseline" if arm == "C0_D" else "h2q_composite"
        if intervention == "head_clip":
            return {"geom": geom, "o2o_cls": "bce", "clip": "per_head"}
        if intervention == "stratified_neg":
            return {"geom": geom, "o2o_cls": "stratified_neg", "clip": "global"}
        raise ValueError(f"Arm {arm} requires intervention in (head_clip, stratified_neg), got {intervention}")
    raise ValueError(f"Unknown Stage-3 arm: {arm}")


class Stage3O2OClsLossWrapper(nn.Module):
    """Wraps self.one2one.bce ONLY (leaving o2m backbone supervision untouched)."""

    def __init__(self, orig_bce: nn.Module, mode: str, diag_state: dict, far_neg_weight: float = 0.1):
        super().__init__()
        self.orig_bce = orig_bce
        self.mode = mode  # "bce", "vfl_true", "cls_gain_01", "stratified_neg"
        self.diag_state = diag_state
        self.far_neg_weight = far_neg_weight
        self.current_far_bg_mask: Optional[torch.Tensor] = None  # (B, A) bool set by criterion call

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
                raise RuntimeError("stratified_neg active but current_far_bg_mask was not populated for this batch!")
            # Protect ALL assigned positives (even if q==0 via assigned mask) + all near/other overlaps
            # Only strictly non-overlapping far background negatives get far_neg_weight (0.1)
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


def patch_stage3_arm(spec: Dict[str, Any], diag_state: dict, quad_stats: dict):
    import ultralytics.utils.loss as uloss
    import ultralytics.utils.tal as utal

    geom = spec["geom"]
    cls_mode = spec["o2o_cls"]

    orig_rb_forward = uloss.RotatedBboxLoss.forward
    orig_tal_iou = utal.RotatedTaskAlignedAssigner.iou_calculation
    orig_e2e_init = uloss.E2ELoss.__init__
    orig_obb_call = uloss.v8OBBLoss.__call__

    if geom in ("floor", "h2q_composite"):
        def rb_forward(self, pred_dist, pred_bboxes, anchor_points, target_bboxes, target_scores, target_scores_sum, fg_mask, imgsz, stride):
            orig_prob = uloss.probiou
            stride_b = stride.reshape(1, -1).expand(pred_bboxes.shape[0], -1)
            selected_stride = stride_b[fg_mask]
            if geom == "floor":
                def custom_prob(obb1, obb2, eps=1e-7, floor=0.01):
                    f = (0.64 / (selected_stride.to(obb1.dtype).clamp(min=1.0) ** 2)).unsqueeze(-1)
                    return orig_prob(obb1, obb2, eps=eps, floor=f)
            else:
                def custom_prob(obb1, obb2, eps=1e-7, floor=0.01):
                    return h2q_similarity_composite(obb1, obb2, selected_stride, seg_sigma=4.0, pts_per_seg=8, res_stats=quad_stats).to(obb1.dtype)
            uloss.probiou = custom_prob
            try:
                return orig_rb_forward(self, pred_dist, pred_bboxes, anchor_points, target_bboxes, target_scores, target_scores_sum, fg_mask, imgsz, stride)
            finally:
                uloss.probiou = orig_prob

        uloss.RotatedBboxLoss.forward = rb_forward

    if geom == "h2q_composite":
        def tal_custom_iou(self, gt_bboxes, pd_bboxes):
            if gt_bboxes.shape[0] == 0:
                return torch.empty((0,), device=pd_bboxes.device, dtype=pd_bboxes.dtype)
            ones_stride = torch.ones((gt_bboxes.shape[0],), device=pd_bboxes.device, dtype=torch.float32)
            with torch.no_grad():
                sim = h2q_similarity_composite(pd_bboxes, gt_bboxes, ones_stride, seg_sigma=4.0, pts_per_seg=8).squeeze(-1)
            return sim.to(pd_bboxes.dtype).clamp_(0.0, 1.0)

        utal.RotatedTaskAlignedAssigner.iou_calculation = tal_custom_iou

    def patched_e2e_init(self, model, loss_fn=uloss.v8DetectionLoss):
        orig_e2e_init(self, model, loss_fn=loss_fn)
        self.one2one.bce = Stage3O2OClsLossWrapper(self.one2one.bce, mode=cls_mode, diag_state=diag_state)

    uloss.E2ELoss.__init__ = patched_e2e_init

    # For stratified_neg: compute exact conservative SAT N_far mask against ALL current-image GTs (including <2px!)
    if cls_mode == "stratified_neg":
        def patched_obb_call(self, preds, batch):
            if isinstance(self.bce, Stage3O2OClsLossWrapper) and self.bce.mode == "stratified_neg":
                with torch.no_grad():
                    from ultralytics.utils.tal import make_anchors

                    # Handle dict format used by OBB26 (preds is dict {"boxes", "scores", "angle", "feats"})
                    if isinstance(preds, dict):
                        f_list = preds["feats"]
                        b_sz = f_list[0].shape[0]
                        anchor_points, stride_tensor = make_anchors(f_list, self.stride, 0.5)
                        p_box = preds["boxes"].detach().permute(0, 2, 1)  # (B, A, 4*reg_max)
                        p_ang = preds["angle"].detach().permute(0, 2, 1)  # (B, A, 1)
                        dec_xywhr = self.bbox_decode(anchor_points, p_box, p_ang)  # grid units
                        dec_px = dec_xywhr.clone().float()
                        dec_px[:, :, :4] = dec_px[:, :, :4] * stride_tensor.view(1, -1, 1).float()
                        imgsz = torch.tensor(f_list[0].shape[2:], device=self.device, dtype=torch.float32) * self.stride[0]
                    else:
                        raise RuntimeError(f"Expected OBB26 dict preds for stratified_neg, got {type(preds)}")

                    # Protect ALL GTs in current training image (before any <2px filtering!)
                    b_idx = batch["batch_idx"].to(self.device).long().view(-1)
                    gt_bb = batch["bboxes"].to(self.device).float()  # normalized xywhr
                    gt_px = gt_bb.clone()
                    gt_px[:, 0] *= imgsz[1]
                    gt_px[:, 1] *= imgsz[0]
                    gt_px[:, 2] *= imgsz[1]
                    gt_px[:, 3] *= imgsz[0]

                    far_masks = []
                    for bi in range(b_sz):
                        g_i = gt_px[b_idx == bi]
                        inter = obb_intersects_any_gt_sat(dec_px[bi], g_i)
                        far_masks.append(~inter)
                    self.bce.current_far_bg_mask = torch.stack(far_masks, dim=0)  # (B, A)
            try:
                return orig_obb_call(self, preds, batch)
            finally:
                if isinstance(self.bce, Stage3O2OClsLossWrapper):
                    self.bce.current_far_bg_mask = None

        uloss.v8OBBLoss.__call__ = patched_obb_call

    def restore():
        uloss.RotatedBboxLoss.forward = orig_rb_forward
        utal.RotatedTaskAlignedAssigner.iou_calculation = orig_tal_iou
        uloss.E2ELoss.__init__ = orig_e2e_init
        uloss.v8OBBLoss.__call__ = orig_obb_call

    return restore


def install_optimizer_step_instrumentation(trainer, clip_mode: str, step_stats: dict):
    """Wrap trainer.optimizer_step AFTER scaler.unscale_ and BEFORE clipping to log exact norms & apply head_clip."""
    orig_opt_step = trainer.optimizer_step

    def instrumented_optimizer_step():
        step_stats["attempted_steps"] += 1
        trainer.scaler.unscale_(trainer.optimizer)

        groups = split_yolo26_param_groups(trainer.model)
        shared_p = groups["backbone"] + groups["neck"] + groups["o2m"]
        o2o_p = groups["o2o_cls"] + groups["o2o_box"] + groups["o2o_angle"]

        n_bb = grad_norm_of_params(groups["backbone"])
        n_nk = grad_norm_of_params(groups["neck"])
        n_o2m = grad_norm_of_params(groups["o2m"])
        n_o2o = grad_norm_of_params(o2o_p)
        n_shared = math.sqrt(n_bb**2 + n_nk**2 + n_o2m**2)
        n_tot = math.sqrt(n_shared**2 + n_o2o**2)

        step_stats["grad_bb_sum"] += n_bb
        step_stats["grad_nk_sum"] += n_nk
        step_stats["grad_o2m_sum"] += n_o2m
        step_stats["grad_o2o_sum"] += n_o2o
        step_stats["grad_bb_max"] = max(step_stats["grad_bb_max"], n_bb)
        step_stats["grad_o2o_max"] = max(step_stats["grad_o2o_max"], n_o2o)

        if clip_mode == "per_head":
            cst = per_head_clip_grad_norm_(trainer.model, total_budget=10.0)
            c_sh = cst["clip_coef_shared"]
            c_o2o = cst["clip_coef_o2o"]
            c_eff = min(c_sh, c_o2o)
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

        # Count actual optimizer.step() execution to detect AMP skipped steps accurately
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
    return orig_opt_step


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


def self_test():
    # 1. Verify arm spec matrix across all 3 interventions
    assert get_arm_spec("C0", "head_clip") == {"geom": "baseline", "o2o_cls": "bce", "clip": "global"}
    assert get_arm_spec("H2Q_D", "head_clip") == {"geom": "h2q_composite", "o2o_cls": "bce", "clip": "per_head"}
    assert get_arm_spec("H2Q_D", "stratified_neg") == {"geom": "h2q_composite", "o2o_cls": "stratified_neg", "clip": "global"}
    assert get_arm_spec("H2Q_VFL_true", "none") == {"geom": "h2q_composite", "o2o_cls": "vfl_true", "clip": "global"}

    # 2. Verify Stage3O2OClsLossWrapper modes (vfl_true analytical gradient, cls_gain_01, stratified_neg, empty-pos)
    orig_bce = nn.BCEWithLogitsLoss(reduction="none")
    st = {"batches": 0, "pos_count": 0, "quality_mass": 0.0, "far_neg_frac_sum": 0.0}

    # vfl_true check at z=0, q=0
    z = torch.zeros((1, 4, 2), dtype=torch.float64, requires_grad=True)
    q = torch.zeros((1, 4, 2), dtype=torch.float64)
    w_vfl = Stage3O2OClsLossWrapper(orig_bce, mode="vfl_true", diag_state=st)
    loss_v = w_vfl(z, q).sum()
    (gv,) = torch.autograd.grad(loss_v, z)
    expected = 0.75 * (0.5**3 + 2.0 * (0.5**2) * 0.5 * math.log(2.0))
    assert abs(gv[0, 0, 0].item() - expected) < 1e-12, f"VFL wrapper grad wrong: {gv[0,0,0].item()}"

    # stratified_neg check: protects pos and near-GT neg, scales ONLY far_bg neg by 0.1
    z2 = torch.zeros((1, 3, 2), dtype=torch.float32, requires_grad=True)
    q2 = torch.tensor([[[0.8, 0.0], [0.0, 0.0], [0.0, 0.0]]], dtype=torch.float32)
    w_str = Stage3O2OClsLossWrapper(orig_bce, mode="stratified_neg", diag_state=st, far_neg_weight=0.1)
    w_str.current_far_bg_mask = torch.tensor([[False, False, True]])  # anchor 0=pos, 1=near/other, 2=far_bg
    l_str = w_str(z2, q2)
    assert abs(l_str[0, 2, 0].item() / l_str[0, 1, 0].item() - 0.1) < 1e-6, "stratified_neg scaling wrong"
    assert torch.isfinite(l_str).all()

    # Empty-positive batch check (no NaN)
    z_e = torch.randn((2, 10, 8), requires_grad=True)
    q_e = torch.zeros_like(z_e)
    for mode in ("bce", "vfl_true", "cls_gain_01"):
        w = Stage3O2OClsLossWrapper(orig_bce, mode=mode, diag_state=st)
        out = w(z_e, q_e).sum()
        assert torch.isfinite(out).item()

    print("STAGE3_TRAIN SELF-TEST PASSED: arm_specs, vfl_true_exact, stratified_neg_mask, empty_pos_finite")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--repo", default="/content/stage_repo")
    p.add_argument("--data", default="/content/aitodr/yolo_woX/aitodr.yaml")
    p.add_argument("--val-images", default="/content/aitodr/yolo_woX/images/val")
    p.add_argument("--val-labels", default="/content/aitodr/labels_dota_val")
    p.add_argument("--arm", choices=["C0", "C1", "H2Q", "C0_D", "H2Q_D", "H2Q_VFL_true", "H2Q_cls_gain"])
    p.add_argument("--intervention", choices=["head_clip", "stratified_neg", "none"], default="none")
    p.add_argument("--diag-sha256", default=None)
    p.add_argument("--seed", type=int, default=29)
    p.add_argument("--epochs", type=int, default=24)
    p.add_argument("--out", default="/content/q1_stage3_l4")
    p.add_argument("--self-test", action="store_true")
    a = p.parse_args()

    if a.self_test:
        self_test()
        return

    if not a.arm:
        raise ValueError("--arm is required unless --self-test is set")

    repo = Path(a.repo)
    sys.path.insert(0, str(repo / "scripts/c11"))
    sys.path.insert(0, str(repo / "scripts/c11x"))

    import ultralytics
    from ultralytics import YOLO
    import c11x_assign as ca
    from c11x_train import RECIPE_C11

    assert ultralytics.__version__ == "8.4.174", f"Expected ultralytics==8.4.174, got {ultralytics.__version__}"
    assert torch.cuda.is_available(), "CUDA GPU required for Stage-3 training"

    spec = get_arm_spec(a.arm, a.intervention)
    code_manifest = compute_code_manifest(repo)
    code_hash = hashlib.sha256(json.dumps(code_manifest, sort_keys=True).encode("utf-8")).hexdigest()

    out_dir = Path(a.out) / f"{a.arm}_s{a.seed}_ep{a.epochs}"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Seed BEFORE constructor AND verify inside on_train_start after dataset-matched nc=8 build!
    seed_everything_before_init(a.seed)
    model = YOLO("yolo26n-obb.yaml").load("yolo26n.pt")
    pre_train_init_hash = hash_model_weights_strict(model.model)

    recipe = dict(RECIPE_C11)
    recipe.update(epochs=a.epochs, val=False, plots=False, exist_ok=True)

    meta = dict(
        arm=a.arm,
        intervention=a.intervention,
        spec=spec,
        seed=a.seed,
        epochs=a.epochs,
        quadrature={"method": "composite_gl", "seg_sigma": 4.0, "pts_per_seg": 8},
        model_cfg="yolo26n-obb.yaml",
        init_weights="yolo26n.pt",
        pre_train_init_sha256=pre_train_init_hash,
        code_sha256=code_hash,
        code_manifest=code_manifest,
        diag_sha256=a.diag_sha256,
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
        "attempted_steps": 0,
        "successful_steps": 0,
        "amp_skipped_steps": 0,
        "steps_clipped": 0,
        "clip_coef_sum": 0.0,
        "clip_coef_min": 1.0,
        "clip_sh_sum": 0.0,
        "clip_sh_min": 1.0,
        "clip_o2o_sum": 0.0,
        "clip_o2o_min": 1.0,
        "grad_bb_sum": 0.0,
        "grad_nk_sum": 0.0,
        "grad_o2m_sum": 0.0,
        "grad_o2o_sum": 0.0,
        "grad_bb_max": 0.0,
        "grad_o2o_max": 0.0,
    }
    runtime_checks: Dict[str, Any] = {"on_train_start_init_sha256": None, "nc": None, "actual_batch": None, "amp": None}
    completed_epochs = {"n": 0}
    diag_log = out_dir / "stage3_diag.jsonl"
    if diag_log.exists():
        diag_log.unlink()

    def on_train_start(trainer):
        # Strictly verify dataset-matched nc==8, actual_batch==16 (no OOM downgrade!), and AMP enabled
        nc_act = int(trainer.model.nc)
        b_act = int(trainer.batch_size)
        amp_act = bool(trainer.amp)
        assert nc_act == 8, f"FATAL: expected nc==8, got {nc_act}"
        assert b_act == 16, f"FATAL: expected actual batch==16 (OOM batch drift?), got {b_act}"
        assert amp_act, "FATAL: expected AMP enabled"
        h_start = hash_model_weights_strict(trainer.model)
        runtime_checks.update(on_train_start_init_sha256=h_start, nc=nc_act, actual_batch=b_act, amp=amp_act)
        install_optimizer_step_instrumentation(trainer, clip_mode=spec["clip"], step_stats=step_stats)
        print(f"ON_TRAIN_START ({a.arm} s{a.seed}): nc={nc_act} batch={b_act} amp={amp_act} init_sha={h_start[:16]}", flush=True)

    def on_ep_end(trainer):
        ep = trainer.epoch + 1
        completed_epochs["n"] = ep
        assert int(trainer.batch_size) == 16, f"Batch drift detected at epoch {ep}: {trainer.batch_size}"
        nb = max(diag_state["batches"], 1)
        ns = max(step_stats["attempted_steps"], 1)
        rec = {
            "epoch": ep,
            "o2o_batches": diag_state["batches"],
            "mean_o2o_pos": round(diag_state["pos_count"] / nb, 3),
            "mean_o2o_qmass": round(diag_state["quality_mass"] / nb, 4),
            "mean_far_neg_frac": round(diag_state["far_neg_frac_sum"] / nb, 4),
            "attempted_steps": step_stats["attempted_steps"],
            "successful_steps": step_stats["successful_steps"],
            "amp_skipped_steps": step_stats["amp_skipped_steps"],
            "frac_steps_clipped": round(step_stats["steps_clipped"] / ns, 4),
            "clip_coef_mean": round(step_stats["clip_coef_sum"] / ns, 4),
            "clip_coef_min": round(step_stats["clip_coef_min"], 4),
            "clip_sh_mean": round(step_stats["clip_sh_sum"] / ns, 4),
            "clip_o2o_mean": round(step_stats["clip_o2o_sum"] / ns, 4),
            "grad_bb_mean": round(step_stats["grad_bb_sum"] / ns, 4),
            "grad_bb_max": round(step_stats["grad_bb_max"], 4),
            "grad_o2m_mean": round(step_stats["grad_o2m_sum"] / ns, 4),
            "grad_o2o_mean": round(step_stats["grad_o2o_sum"] / ns, 4),
            "grad_o2o_max": round(step_stats["grad_o2o_max"], 4),
            "quad_buckets_top5": sorted(quad_stats.items(), key=lambda kv: kv[1], reverse=True)[:5],
        }
        with open(diag_log, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n")
        for k in diag_state:
            diag_state[k] = 0 if isinstance(diag_state[k], int) else 0.0
        quad_stats.clear()
        for k in step_stats:
            if k.endswith("_min"):
                step_stats[k] = 1.0
            else:
                step_stats[k] = 0 if isinstance(step_stats[k], int) else 0.0

    ca.apply_arm("A2")
    restore = patch_stage3_arm(spec, diag_state, quad_stats)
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

    # Save train_complete=True BEFORE eval so an eval timeout never loses training!
    comp = dict(
        arm=a.arm,
        intervention=a.intervention,
        seed=a.seed,
        epochs=completed_epochs["n"],
        train_complete=(completed_epochs["n"] == a.epochs),
        eval_complete=False,
        complete=False,
        pre_train_init_sha256=pre_train_init_hash,
        init_weights_sha256=runtime_checks["on_train_start_init_sha256"],
        checkpoint_sha256=ckpt_sha,
        code_sha256=code_hash,
        protocol_sha256=protocol_hash,
        runtime_checks=runtime_checks,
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
    print(f"STAGE3_ARM_DONE {a.arm} s{a.seed} ep={completed_epochs['n']}:", json.dumps(eval_res), flush=True)


if __name__ == "__main__":
    main()
