"""Step-2 Standalone Trainer for Structural Sparse High-Res `SRO2O` Pilot & Controls.

IMPORTANT provenance invariant: leaves `stage3_train.py`, `q1_math_losses.py`, and
`stage3_accA_train.py` completely untouched.

Arms:
  - `C0`: Vanilla YOLO26n-OBB baseline (P3-P5, 13,125 anchors, imgsz=800, batch=16).
  - `P2_feat`: P2->P3 PixelUnshuffle residual enrichment (13,125 anchors, imgsz=800, batch=16).
  - `Dense_P2`: Full 4-scale P2-P5 OBB26 head (53,125 anchors, imgsz=800, batch=16, pinned A2 floor=16).
  - `C0_hires1120`: High-resolution C0 (P3-P5 @ imgsz=1120, batch=8, effective nbs=64, ~12.5 GFLOPs control).
  - `SRO2O_k768`: Split-Routed Sparse Stride-4 One-to-One Head (K=768 parents -> 3,072 P2 + 13,125 P3-P5 = 16,197 anchors).
  - `SRO2O_k512`: Budget ablation (K=512 parents -> 2,048 P2 + 13,125 P3-P5 = 15,173 anchors).

All runs use pinned `A2` candidate floor (`16 px`) and identical `yolo26n.pt` COCO initialization on `backbone[0..10]`+`neck`.
Evaluation uses `val` ONLY (`exclude xView`, never touches `test`).
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import math
import random
import shutil
import sys
import tempfile
import time
import types
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from q1_step2_modules import (
    DenseP2OBB26,
    P2FeatOBB26,
    SplitRoutedOBB26,
    clone_obb26_to_4scale,
    points_in_rboxes_3d_safe,
    register_step2_modules_in_ultralytics,
)


ALL_STEP2_ARMS = (
    "C0",
    "P2_feat",
    "Dense_P2",
    "C0_hires1120",
    "SRO2O_k768",
    "SRO2O_k512",
)


def get_step2_spec(arm: str) -> Dict[str, Any]:
    specs = {
        "C0":           {"arch": "c0",       "imgsz": 800,  "batch": 16, "top_k": 0,   "lambda_split": 0.0, "n_anchors": 13125},
        "P2_feat":      {"arch": "p2_feat",  "imgsz": 800,  "batch": 16, "top_k": 0,   "lambda_split": 0.0, "n_anchors": 13125},
        "Dense_P2":     {"arch": "dense_p2", "imgsz": 800,  "batch": 16, "top_k": 0,   "lambda_split": 0.0, "n_anchors": 53125},
        "C0_hires1120": {"arch": "c0",       "imgsz": 1120, "batch": 8,  "top_k": 0,   "lambda_split": 0.0, "n_anchors": 25725},
        "SRO2O_k768":   {"arch": "sro2o",    "imgsz": 800,  "batch": 16, "top_k": 768, "lambda_split": 1.0, "n_anchors": 16197},
        "SRO2O_k512":   {"arch": "sro2o",    "imgsz": 800,  "batch": 16, "top_k": 512, "lambda_split": 1.0, "n_anchors": 15173},
    }
    if arm not in specs:
        raise ValueError(f"Unknown Step-2 arm: {arm}")
    return specs[arm]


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


def hash_named_tensors(named_params) -> str:
    h = hashlib.sha256()
    for name, p in sorted(named_params):
        arr = p.detach().cpu().contiguous()
        h.update(name.encode("utf-8"))
        h.update(str(arr.dtype).encode("utf-8"))
        h.update(str(tuple(arr.shape)).encode("utf-8"))
        h.update(arr.numpy().tobytes())
    return h.hexdigest()


def hash_backbone_0_to_10(model: nn.Module) -> str:
    """Hash parameters of layers 0..10 (backbone incl. SPPF & C2PSA) for matched-init verification."""
    items = []
    for name, p in model.named_parameters():
        parts = name.split(".")
        if parts[0] == "model" and len(parts) >= 2 and parts[1].isdigit() and int(parts[1]) <= 10:
            items.append((name, p))
    return hash_named_tensors(items)


def compute_split_targets_and_recall(
    gt_bboxes_px: torch.Tensor,
    mask_gt: torch.Tensor,
    h_p3: int,
    w_p3: int,
    stride_p3: float = 8.0,
    idx_k: Optional[torch.Tensor] = None,
    tiny_max_side_px: float = 24.0,
) -> Tuple[torch.Tensor, float]:
    """Compute binary P3 split-presence target `(B, 1, h_p3, w_p3)` and router GT recall.

    A P3 cell `(iy, ix)` has `t_split = 1` iff its center `(ix+0.5, iy+0.5)*stride_p3` lies
    within the A2-floored (`>=16px`) rotated box of any valid GT whose original `max(w, h) < tiny_max_side_px`.
    """
    b, n_gt, _ = gt_bboxes_px.shape
    device = gt_bboxes_px.device
    if n_gt == 0:
        return torch.zeros((b, 1, h_p3, w_p3), device=device, dtype=torch.float32), 1.0

    wh_orig = gt_bboxes_px[..., 2:4]
    small_mask = (wh_orig.max(dim=-1, keepdim=True).values < tiny_max_side_px) & mask_gt.bool()

    # Floored GT for P3 parent coverage (same A2 floor=16 rule)
    gt_fl = gt_bboxes_px.clone()
    small_s = (gt_fl[..., 2:4] < 16.0) & small_mask
    gt_fl[..., 2:4] = torch.where(small_s, torch.full_like(gt_fl[..., 2:4], 16.0), gt_fl[..., 2:4])

    sy = (torch.arange(h_p3, device=device, dtype=torch.float32) + 0.5) * stride_p3
    sx = (torch.arange(w_p3, device=device, dtype=torch.float32) + 0.5) * stride_p3
    gy, gx = torch.meshgrid(sy, sx, indexing="ij")
    anc_p3 = torch.stack([gx, gy], dim=-1).reshape(-1, 2)  # (h_p3*w_p3, 2)

    in_rbox = points_in_rboxes_3d_safe(anc_p3, gt_fl.float())  # (B, n_gt, h_p3*w_p3)
    in_rbox = in_rbox & small_mask.bool()  # filter invalid & large GTs
    t_flat = in_rbox.any(dim=1).float()  # (B, h_p3*w_p3)
    t_grid = t_flat.view(b, 1, h_p3, w_p3)

    router_rec = 1.0
    if idx_k is not None:
        # Check center P3 cell of each tiny GT against top-k selected indices
        cx_cell = torch.clamp((gt_bboxes_px[..., 0] / stride_p3).long(), 0, w_p3 - 1)
        cy_cell = torch.clamp((gt_bboxes_px[..., 1] / stride_p3).long(), 0, h_p3 - 1)
        gt_cell_flat = cy_cell * w_p3 + cx_cell  # (B, n_gt)
        n_small = int(small_mask.sum().item())
        if n_small > 0:
            hits = (gt_cell_flat.unsqueeze(-1) == idx_k.unsqueeze(1)).any(dim=-1) & small_mask.squeeze(-1)
            router_rec = float(hits.sum().item()) / float(n_small)

    return t_grid, router_rec


def install_step2_assigner_patch():
    """Patch RotatedTaskAlignedAssigner.select_candidates_in_gts with 3D-safe + fixed A2 floor (16px)."""
    import ultralytics.utils.tal as utal
    from ultralytics.utils.tal import RotatedTaskAlignedAssigner

    orig_fn = RotatedTaskAlignedAssigner.select_candidates_in_gts

    def patched_select(self, xy_centers, gt_bboxes, mask_gt):
        gt = gt_bboxes.clone()
        small = (gt[..., 2:4] < 16.0) & mask_gt.bool()
        gt[..., 2:4] = torch.where(small, torch.full_like(gt[..., 2:4], 16.0), gt[..., 2:4])
        return points_in_rboxes_3d_safe(xy_centers, gt)

    RotatedTaskAlignedAssigner.select_candidates_in_gts = patched_select

    def restore():
        RotatedTaskAlignedAssigner.select_candidates_in_gts = orig_fn

    return restore


def _build_step2_loss_classes():
    import ultralytics.utils.loss as uloss

    class Step2OBBLoss(uloss.v8OBBLoss):
        """Extension of v8OBBLoss supporting per-image sparse anchors (`custom_anchors`) + split router loss."""

        def __init__(self, model, tal_topk=10, tal_topk2=None, lambda_split: float = 0.0, diag_state: Optional[dict] = None):
            super().__init__(model, tal_topk=tal_topk, tal_topk2=tal_topk2)
            self.lambda_split = float(lambda_split)
            self.diag_state = diag_state
            self.branch_role = "o2o" if tal_topk2 is not None else "o2m"

        def _angle_loss_eq15(
            self,
            pred_angle_fg: torch.Tensor,
            target_gt_fg: torch.Tensor,
            weight_fg: torch.Tensor,
            target_scores_sum: torch.Tensor,
        ) -> torch.Tensor:
            """YOLO26 Eq.15 angle loss matching `v8OBBLoss.calculate_angle_loss`."""
            gt_w = target_gt_fg[:, 2].clamp(min=1e-4)
            gt_h = target_gt_fg[:, 3].clamp(min=1e-4)
            gt_theta = target_gt_fg[:, 4]
            pred_theta = pred_angle_fg.squeeze(-1)
            dtheta = pred_theta - gt_theta
            dtheta = dtheta - torch.round(dtheta / math.pi) * math.pi
            log_ratio = torch.log(gt_w / gt_h)
            omega = torch.exp(-(log_ratio ** 2) / 9.0)  # lambda = 3
            per_pos = omega * (torch.sin(2.0 * dtheta) ** 2)
            return (per_pos * weight_fg).sum() / target_scores_sum

        def loss(self, preds, batch):
            if not isinstance(preds, dict) or "custom_anchors" not in preds:
                return super().loss(preds, batch)

            loss = torch.zeros(4, device=self.device)  # box, cls, dfl, angle
            feats = preds["feats"]
            pred_distri = preds["boxes"].permute(0, 2, 1).contiguous()  # (B, N_tot, 4*reg_max)
            pred_scores = preds["scores"].permute(0, 2, 1).contiguous()  # (B, N_tot, nc)
            pred_angle = preds["angle"].permute(0, 2, 1).contiguous()  # (B, N_tot, 1)

            dtype = pred_scores.dtype
            batch_size = pred_scores.shape[0]
            # feats[0] is P3 (stride[0]=8) -> imgsz = h3 * 8
            imgsz = torch.tensor(feats[0].shape[2:], device=self.device, dtype=dtype) * self.stride[0]
            anchor_points = preds["custom_anchors"].to(device=self.device, dtype=dtype)  # (B, N_tot, 2) or (N_tot, 2)
            stride_tensor = preds["custom_strides"].to(device=self.device, dtype=dtype)  # (N_tot, 1)

            # Decode predictions in grid units
            pred_bboxes = self.bbox_decode(anchor_points, pred_distri, pred_angle)  # (B, N_tot, 4)

            # Scale GT to pixels (preserving col 4 angle in radians!)
            targets = torch.cat((batch["batch_idx"].view(-1, 1), batch["cls"].view(-1, 1), batch["bboxes"]), 1)
            targets = self.preprocess(targets.to(self.device), batch_size, scale_tensor=imgsz[[1, 0, 1, 0]])
            gt_labels, gt_bboxes = targets.split((1, 5), 2)  # gt_bboxes: (B, M, 5) px xywhr
            mask_gt = gt_bboxes.sum(2, keepdim=True).gt_(0.0)

            pred_xyxy = torch.cat([pred_bboxes * stride_tensor.view(1, -1, 1), pred_angle], dim=-1)
            anc_px = (anchor_points * stride_tensor.view(1, -1, 1)) if anchor_points.ndim == 3 else (anchor_points * stride_tensor)

            _, target_bboxes, target_scores, fg_mask, _ = self.assigner(
                pred_scores.detach().sigmoid(),
                pred_xyxy.detach().type(gt_bboxes.dtype),
                anc_px.type(gt_bboxes.dtype),
                gt_labels,
                gt_bboxes,
                mask_gt,
            )

            target_scores_sum = max(target_scores.sum(), 1)
            loss[1] = self.bce(pred_scores, target_scores.to(dtype)).sum() / target_scores_sum

            if fg_mask.sum():
                target_bboxes_grid = target_bboxes.clone()
                target_bboxes_grid[..., :4] = target_bboxes_grid[..., :4] / stride_tensor.view(1, -1, 1)
                if anchor_points.ndim == 2:
                    loss[0], loss[2] = self.bbox_loss(
                        pred_distri,
                        pred_bboxes,
                        anchor_points,
                        target_bboxes_grid,
                        target_scores,
                        target_scores_sum,
                        fg_mask,
                        imgsz,
                        stride_tensor,
                    )
                else:
                    # Run exact upstream RotatedBboxLoss per batch slice so anchor_points is 2D `(N_tot, 2)`
                    for bi in range(batch_size):
                        fg_b = fg_mask[bi : bi + 1]
                        if not bool(fg_b.any()):
                            continue
                        lb, ld = self.bbox_loss(
                            pred_distri[bi : bi + 1],
                            pred_bboxes[bi : bi + 1],
                            anchor_points[bi],
                            target_bboxes_grid[bi : bi + 1],
                            target_scores[bi : bi + 1],
                            target_scores_sum,
                            fg_b,
                            imgsz,
                            stride_tensor,
                        )
                        loss[0] = loss[0] + lb
                        loss[2] = loss[2] + ld

                if hasattr(self, "calculate_angle_loss"):
                    # Support exact upstream helper if available, else Eq.15
                    try:
                        weight_fg = target_scores.sum(-1)[fg_mask].unsqueeze(-1)
                        loss[3] = self.calculate_angle_loss(
                            pred_angle[fg_mask],
                            target_bboxes[fg_mask],
                            weight_fg,
                            target_scores_sum,
                        )
                    except TypeError:
                        loss[3] = self._angle_loss_eq15(
                            pred_angle[fg_mask],
                            target_bboxes[fg_mask],
                            target_scores.sum(-1)[fg_mask],
                            target_scores_sum,
                        )
                else:
                    loss[3] = self._angle_loss_eq15(
                        pred_angle[fg_mask],
                        target_bboxes[fg_mask],
                        target_scores.sum(-1)[fg_mask],
                        target_scores_sum,
                    )

            loss[0] *= self.hyp.box
            loss[1] *= self.hyp.cls
            loss[2] *= self.hyp.dfl
            loss[3] *= self.hyp.angle

            # Decoupled split-presence router loss on one2many branch ONLY
            split_loss = torch.zeros((), device=self.device, dtype=loss.dtype)
            router_rec = None
            if "z_split" in preds and self.lambda_split > 0.0:
                z_split = preds["z_split"]
                idx_k = preds.get("idx_k")
                h3, w3 = int(z_split.shape[2]), int(z_split.shape[3])
                with torch.no_grad():
                    t_split, router_rec = compute_split_targets_and_recall(
                        gt_bboxes.float(), mask_gt, h3, w3, stride_p3=float(self.stride[0].item()), idx_k=idx_k
                    )
                split_loss = self.lambda_split * F.binary_cross_entropy_with_logits(
                    z_split.float(), t_split.to(z_split.device), reduction="mean"
                )

            if self.diag_state is not None:
                with torch.no_grad():
                    if self.branch_role == "o2o":
                        self.diag_state["batches"] += 1
                        n_fg = int(fg_mask.sum().item())
                        self.diag_state["o2o_pos"] += n_fg
                        n_p2 = int(fg_mask[:, : max(int((stride_tensor[:, 0] < float(self.stride[0].item())).sum().item()), 0)].sum().item())
                        self.diag_state["o2o_p2_pos"] += n_p2
                    if router_rec is not None:
                        self.diag_state["router_batches"] += 1
                        self.diag_state["router_rec_sum"] += float(router_rec)

            return (loss.sum() + split_loss) * batch_size, loss.detach()

    class Step2E2ELoss(uloss.E2ELoss):
        """E2ELoss using Step2OBBLoss with explicit split router gain and Step-2 diagnostics."""

        def __init__(self, model, lambda_split: float = 0.0, diag_state: Optional[dict] = None):
            nn.Module.__init__(self)
            self.one2many = Step2OBBLoss(model, tal_topk=10, lambda_split=lambda_split, diag_state=diag_state)
            self.one2one = Step2OBBLoss(model, tal_topk=7, tal_topk2=1, lambda_split=0.0, diag_state=diag_state)
            self.o2m = 0.8
            self.o2o = 0.2
            self.decay_steps = model.args.epochs - 1

    return Step2OBBLoss, Step2E2ELoss


def attach_step2_architecture(model: nn.Module, arm: str, spec: Dict[str, Any]):
    """Replace `model.model[-1]` cleanly AFTER loading `yolo26n.pt` weights."""
    register_step2_modules_in_ultralytics()
    arch = spec["arch"]
    if arch == "c0":
        return

    # Probe exact channel dimensions via a dry CPU pass on 1x3x64x64
    was_tr = model.training
    model.eval()
    feats = {}
    hooks = []
    for li in (2, 16, 19, 22):
        def _mk(idx):
            def _hk(_m, _in, out):
                feats[idx] = out.shape[1]
            return _hk
        hooks.append(model.model[li].register_forward_hook(_mk(li)))
    try:
        with torch.no_grad():
            _ = model(torch.zeros((1, 3, 64, 64), dtype=torch.float32))
    finally:
        for h in hooks:
            h.remove()
        model.train(was_tr)

    c_p2, c_p3 = int(feats[2]), int(feats[16])
    base_head = model.model[-1]
    if arch == "p2_feat":
        new_head = P2FeatOBB26(base_head, c_p2=c_p2, c_p3=c_p3)
    elif arch == "dense_p2":
        head4 = clone_obb26_to_4scale(base_head, c_p3=c_p3)
        new_head = DenseP2OBB26(head4, c_p2=c_p2, c_p3=c_p3)
    elif arch == "sro2o":
        new_head = SplitRoutedOBB26(base_head, c_p2=c_p2, c_p3=c_p3, c_stem=32, top_k_parents=spec["top_k"])
    else:
        raise ValueError(f"Unsupported arch {arch} for {arm}")

    model.model[-1] = new_head
    model.stride = new_head.stride
    # Ensure BaseModel._predict_once caches layer 2 (`b_p2`) alongside [16, 19, 22]
    model.save = sorted(set(getattr(model, "save", [])) | {2})


def measure_model_cost(model: nn.Module, imgsz: int) -> Dict[str, Any]:
    """Measure parameter count & GFLOPs (e2e deployed mode) using Ultralytics/thop or fallback."""
    n_params = sum(p.numel() for p in model.parameters())
    gflops = None
    try:
        from ultralytics.utils.torch_utils import get_flops

        was_tr = model.training
        head = model.model[-1]
        was_e2e = getattr(head, "end2end", True)
        model.eval()
        head.end2end = True
        gflops = float(get_flops(model, imgsz=imgsz))
        head.end2end = was_e2e
        model.train(was_tr)
    except Exception:
        gflops = None
    return {"n_params": int(n_params), "gflops_e2e": gflops}


def eval_val_step2(
    weights: Path,
    val_images: Path,
    val_labels: Path,
    out_dir: Path,
    eval_imgsz: int = 800,
    heads: Tuple[str, ...] = ("e2e", "nms"),
) -> Tuple[dict, dict]:
    """Evaluate checkpoint on `val` ONLY via `c11_pipeline.predict_and_eval`, restoring `cp.EVAL` cleanly."""
    import aitodr_data as ad
    import c11_pipeline as cp

    register_step2_modules_in_ultralytics()
    xv = ad.xview_stems()
    exclude = xv["trainval"] | xv["test"]
    res, timings = {}, {}
    orig_imgsz = cp.EVAL.get("imgsz", 800) if hasattr(cp, "EVAL") else 800
    try:
        if hasattr(cp, "EVAL"):
            cp.EVAL["imgsz"] = int(eval_imgsz)
        for head in heads:
            out_json = out_dir / f"eval_val_{head}.json"
            t0 = time.monotonic()
            st = cp.predict_and_eval(
                weights, val_labels, val_images, out_json, head=head, version="oc", exclude_stems=exclude, save_dota_dir=None
            )
            timings[f"{head}_sec"] = round(time.monotonic() - t0, 2)
            res[head] = {k: float(st[k]) for k in ("AP", "AP50", "AP75", "AP_vt", "AP_t", "AP_s", "AP_m") if k in st}
    finally:
        if hasattr(cp, "EVAL"):
            cp.EVAL["imgsz"] = orig_imgsz
    return res, timings


def smoke_cuda(args):
    """G4 Live CUDA Preflight: Step2OBBLoss vs upstream v8OBBLoss parity + save/reload/eval on all Step-2 arms."""
    repo = Path(args.repo)
    sys.path.insert(0, str(repo / "scripts/c11"))
    sys.path.insert(0, str(repo / "scripts/c11x"))

    import aitodr_data as ad
    import c11_pipeline as cp
    import c11x_assign as ca
    import ultralytics
    from ultralytics import YOLO
    from ultralytics.cfg import get_cfg
    from ultralytics.data.build import build_dataloader
    from ultralytics.data.dataset import YOLODataset
    from ultralytics.data.utils import check_det_dataset
    from ultralytics.utils import DEFAULT_CFG
    from ultralytics.utils.loss import v8OBBLoss
    from ultralytics.utils.tal import make_anchors

    register_step2_modules_in_ultralytics()
    assert ultralytics.__version__ == "8.4.174", f"Expected ultralytics==8.4.174, got {ultralytics.__version__}"
    assert torch.cuda.is_available(), "CUDA GPU required for --smoke-cuda"

    Step2OBBLoss, Step2E2ELoss = _build_step2_loss_classes()

    data_dict = check_det_dataset(str(args.data))
    cfg800 = get_cfg(DEFAULT_CFG, overrides=dict(task="obb", imgsz=800, rect=False, cache=False, mosaic=0.0))
    ds800 = YOLODataset(
        img_path=data_dict["train"], imgsz=800, batch_size=2, augment=False,
        hyp=cfg800, rect=False, cache=False, single_cls=False, stride=32, pad=0.0, task="obb", data=data_dict,
    )
    batch800 = next(iter(build_dataloader(ds800, batch=2, workers=0, shuffle=False)))

    # Parity gate: Step2OBBLoss (explicit 3D custom_anchors) vs upstream v8OBBLoss on C0
    ca.apply_arm("A2")
    restore_sel = install_step2_assigner_patch()
    try:
        seed_everything_before_init(29)
        y_ref = YOLO("yolo26n-obb.yaml").load("yolo26n.pt").model.cuda().train()
        y_ref.args = cfg800
        for p in y_ref.parameters():
            p.requires_grad_(True)
        imgs = batch800["img"].cuda().float() / 255.0

        crit_up = v8OBBLoss(y_ref, tal_topk=10)
        y_ref.zero_grad(set_to_none=True)
        p_up = y_ref(imgs)["one2many"]
        l_up, _ = crit_up.loss(p_up, batch800)
        l_up.backward()
        g_up = [p.grad.detach().clone() for p in y_ref.parameters() if p.grad is not None]

        crit_s2 = Step2OBBLoss(y_ref, tal_topk=10, lambda_split=0.0)
        y_ref.zero_grad(set_to_none=True)
        p_s2 = y_ref(imgs)["one2many"]
        ap_pts, st_ten = make_anchors(p_s2["feats"], crit_s2.stride, 0.5)
        p_s2_mod = dict(p_s2)
        p_s2_mod["custom_anchors"] = ap_pts.unsqueeze(0).expand(imgs.shape[0], -1, -1)
        p_s2_mod["custom_strides"] = st_ten
        l_s2, _ = crit_s2.loss(p_s2_mod, batch800)
        l_s2.backward()
        g_s2 = [p.grad.detach().clone() for p in y_ref.parameters() if p.grad is not None]

        loss_diff = abs(float(l_up.item()) - float(l_s2.item()))
        max_g_diff = max(float((a - b).abs().max().item()) for a, b in zip(g_up, g_s2))
        assert loss_diff < 1e-4, f"Step2OBBLoss vs upstream loss parity failed: {loss_diff}"
        assert max_g_diff < 1e-4, f"Step2OBBLoss vs upstream grad parity failed: {max_g_diff}"
        print(f"SMOKE_CUDA PARITY PASS: loss_diff={loss_diff:.2e}, max_grad_diff={max_g_diff:.2e}", flush=True)
    finally:
        restore_sel()
        ca.remove_patch()
        torch.cuda.empty_cache()

    # Build a 2-image mini-val directory for live save -> reload -> predict_and_eval smoke check
    val_imgs = sorted(Path(args.val_images).glob("*.png"))[:2]
    assert len(val_imgs) == 2, f"Need >=2 val PNGs under {args.val_images}"
    xv = ad.xview_stems()
    exclude = xv["trainval"] | xv["test"]

    smoke_arms = [x.strip() for x in args.smoke_arms.split(",") if x.strip()]
    for arm in smoke_arms:
        spec = get_step2_spec(arm)
        imgsz = spec["imgsz"]
        cfg_a = get_cfg(DEFAULT_CFG, overrides=dict(task="obb", imgsz=imgsz, rect=False, cache=False, mosaic=0.0))
        ds_a = YOLODataset(
            img_path=data_dict["train"], imgsz=imgsz, batch_size=2, augment=False,
            hyp=cfg_a, rect=False, cache=False, single_cls=False, stride=32, pad=0.0, task="obb", data=data_dict,
        )
        b_a = next(iter(build_dataloader(ds_a, batch=2, workers=0, shuffle=False)))

        seed_everything_before_init(29)
        yolo = YOLO("yolo26n-obb.yaml").load("yolo26n.pt")
        net = yolo.model
        bb_sha = hash_backbone_0_to_10(net)
        attach_step2_architecture(net, arm, spec)
        assert hash_backbone_0_to_10(net) == bb_sha, f"attach altered backbone[0..10] init on {arm}!"
        net = net.cuda().train()
        net.args = cfg_a
        for p in net.parameters():
            p.requires_grad_(True)
        cost = measure_model_cost(net, imgsz=imgsz)

        ca.apply_arm("A2")
        restore_sel = install_step2_assigner_patch()
        diag_st = {"batches": 0, "o2o_pos": 0, "o2o_p2_pos": 0, "router_batches": 0, "router_rec_sum": 0.0}
        try:
            opt = torch.optim.SGD([p for p in net.parameters() if p.requires_grad], lr=1e-4)
            opt.zero_grad(set_to_none=True)
            crit = Step2E2ELoss(net, lambda_split=spec["lambda_split"], diag_state=diag_st)
            im_a = b_a["img"].cuda().float() / 255.0
            with torch.amp.autocast("cuda", enabled=True):
                preds = net(im_a)
                loss, _ = crit(preds, b_a)
            loss.sum().backward()
            assert torch.isfinite(loss).all(), f"Non-finite loss on {arm}"
            opt.step()

            # Save -> fresh YOLO(ckpt) reload -> predict_and_eval on 2-image mini-val
            with tempfile.TemporaryDirectory() as td:
                td_p = Path(td)
                mini_img = td_p / "imgs"
                mini_img.mkdir()
                for vp in val_imgs:
                    shutil.copy2(vp, mini_img / vp.name)
                ckpt_p = td_p / "smoke.pt"
                torch.save({"model": net.eval().cpu().half(), "train_args": vars(cfg_a)}, ckpt_p)

                orig_eval_sz = cp.EVAL.get("imgsz", 800) if hasattr(cp, "EVAL") else 800
                try:
                    if hasattr(cp, "EVAL"):
                        cp.EVAL["imgsz"] = imgsz
                    for head_name in ("e2e", "nms"):
                        out_j = td_p / f"out_{head_name}.json"
                        dota_d = td_p / f"dota_{head_name}"
                        st = cp.predict_and_eval(
                            ckpt_p,
                            Path(args.val_labels),
                            mini_img,
                            out_j,
                            head=head_name,
                            version="oc",
                            exclude_stems=exclude,
                            save_dota_dir=dota_d,
                        )
                        assert math.isfinite(float(st["AP"])), f"Non-finite AP on {arm} {head_name}"
                        for txt_p in dota_d.glob("*.txt"):
                            for ln in txt_p.read_text(encoding="utf-8", errors="ignore").splitlines():
                                vals = [float(v) for v in ln.split()[:8]]
                                if vals:
                                    assert min(vals) >= -64.0 and max(vals) <= 864.0, (
                                        f"Coord out of [0,800] range on {arm} {head_name}: {vals}"
                                    )
                finally:
                    if hasattr(cp, "EVAL"):
                        cp.EVAL["imgsz"] = orig_eval_sz
        finally:
            restore_sel()
            ca.remove_patch()
            torch.cuda.empty_cache()

        print(
            f"SMOKE_CUDA PASS [{arm}]: imgsz={imgsz}, params={cost['n_params']}, gflops={cost['gflops_e2e']}, "
            f"loss={float(loss.sum().item()):.4f}, bb_sha={bb_sha[:12]}, diag={diag_st}",
            flush=True,
        )


def self_test():
    # 1. Verify all Step-2 arm specs
    for arm in ALL_STEP2_ARMS:
        sp = get_step2_spec(arm)
        assert sp["imgsz"] in (800, 1120) and sp["batch"] in (8, 16)

    # 2. Verify router split target + recall math
    # 2x2 image, 1 tiny GT at (x=12, y=12, w=6, h=6) -> P3 cell (ix=1, iy=1) in 4x4 grid (32x32 img)
    gt = torch.tensor([[[12.0, 12.0, 6.0, 6.0, 0.0]], [[20.0, 20.0, 40.0, 40.0, 0.0]]], dtype=torch.float32)
    mgt = torch.tensor([[[True]], [[True]]])
    idx_hit = torch.tensor([[1 * 4 + 1, 0], [0, 1]], dtype=torch.long)  # img0 hits cell (1,1); img1 has large GT ignored
    t_grid, rec = compute_split_targets_and_recall(gt, mgt, h_p3=4, w_p3=4, stride_p3=8.0, idx_k=idx_hit)
    assert t_grid.shape == (2, 1, 4, 4) and float(t_grid[0].sum().item()) >= 1.0 and float(t_grid[1].sum().item()) == 0.0
    assert abs(rec - 1.0) < 1e-9, f"Expected router recall=1.0, got {rec}"

    idx_miss = torch.tensor([[0, 2], [0, 1]], dtype=torch.long)
    _, rec0 = compute_split_targets_and_recall(gt, mgt, h_p3=4, w_p3=4, stride_p3=8.0, idx_k=idx_miss)
    assert abs(rec0 - 0.0) < 1e-9, f"Expected router recall=0.0, got {rec0}"

    print("STAGE4_STEP2_TRAIN SELF-TEST PASSED: specs(6), split_target_large_ignored, router_recall_hit_and_miss")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--repo", default="/content/stage_repo")
    p.add_argument("--data", default="/content/aitodr/yolo_woX/aitodr.yaml")
    p.add_argument("--val-images", default="/content/aitodr/yolo_woX/images/val")
    p.add_argument("--val-labels", default="/content/aitodr/labels_dota_val")
    p.add_argument("--arm", choices=list(ALL_STEP2_ARMS))
    p.add_argument("--seed", type=int, default=29)
    p.add_argument("--epochs", type=int, default=24)
    p.add_argument("--out", default="/content/q1_step2_runs")
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--smoke-cuda", action="store_true")
    p.add_argument("--smoke-arms", default="P2_feat,SRO2O_k768,Dense_P2,C0_hires1120")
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

    import c11x_assign as ca
    import ultralytics
    from c11x_train import RECIPE_C11
    from ultralytics.models.yolo.obb import OBBTrainer
    from ultralytics.nn.tasks import OBBModel
    from ultralytics.utils import DEFAULT_CFG

    register_step2_modules_in_ultralytics()
    assert ultralytics.__version__ == "8.4.174", f"Expected ultralytics==8.4.174, got {ultralytics.__version__}"
    assert torch.cuda.is_available(), "CUDA GPU required"

    spec = get_step2_spec(a.arm)
    Step2OBBLoss, Step2E2ELoss = _build_step2_loss_classes()
    code_hash = sha256_file(Path(__file__))
    mod_hash = sha256_file(SCRIPT_DIR / "q1_step2_modules.py")
    out_dir = Path(a.out) / f"{a.arm}_s{a.seed}_ep{a.epochs}"
    out_dir.mkdir(parents=True, exist_ok=True)

    recipe = dict(RECIPE_C11)
    recipe.update(
        imgsz=spec["imgsz"],
        batch=spec["batch"],
        epochs=a.epochs,
        val=False,
        plots=False,
        exist_ok=True,
        project=str(out_dir),
        name="train",
        data=a.data,
        seed=a.seed,
        device=0,
        model="yolo26n-obb.yaml",
    )

    diag_state = {"batches": 0, "o2o_pos": 0, "o2o_p2_pos": 0, "router_batches": 0, "router_rec_sum": 0.0}
    runtime_checks: Dict[str, Any] = {
        "backbone_0_10_pre_sha256": None,
        "backbone_0_10_post_sha256": None,
        "nc": None,
        "actual_batch": None,
        "amp": None,
        "n_params": None,
        "gflops_e2e": None,
    }
    completed_epochs = {"n": 0}
    diag_log = out_dir / "step2_diag.jsonl"
    if diag_log.exists():
        diag_log.unlink()

    class Step2OBBTrainer(OBBTrainer):
        def get_model(self, cfg=None, weights=None, verbose=True):
            seed_everything_before_init(a.seed)
            from ultralytics import YOLO

            coco_src = YOLO("yolo26n.pt")  # ensures automatic download/cache on Colab
            model = super().get_model(cfg=cfg, weights=None, verbose=verbose)
            model.load(coco_src.model)
            bb_pre = hash_backbone_0_to_10(model)
            attach_step2_architecture(model, a.arm, spec)
            bb_post = hash_backbone_0_to_10(model)
            assert bb_pre == bb_post, f"Backbone[0..10] init mismatch after attach on {a.arm}!"
            runtime_checks["backbone_0_10_pre_sha256"] = bb_pre
            runtime_checks["backbone_0_10_post_sha256"] = bb_post
            cost = measure_model_cost(model, imgsz=spec["imgsz"])
            runtime_checks.update(cost)
            model.init_criterion = types.MethodType(
                lambda m: Step2E2ELoss(m, lambda_split=spec["lambda_split"], diag_state=diag_state),
                model,
            )
            return model

    def on_train_start(trainer):
        nc_act = int(trainer.model.nc)
        b_act = int(trainer.batch_size)
        amp_act = bool(trainer.amp)
        assert nc_act == 8, f"Expected nc==8, got {nc_act}"
        assert b_act == spec["batch"], f"Expected batch=={spec['batch']}, got {b_act}"
        assert amp_act, "Expected AMP enabled"
        runtime_checks.update(nc=nc_act, actual_batch=b_act, amp=amp_act)
        print(
            f"STEP2_ON_TRAIN_START ({a.arm} s{a.seed}): imgsz={spec['imgsz']} batch={b_act} "
            f"gflops={runtime_checks['gflops_e2e']} bb_sha={runtime_checks['backbone_0_10_post_sha256'][:12]}",
            flush=True,
        )

    def on_ep_end(trainer):
        ep = trainer.epoch + 1
        completed_epochs["n"] = ep
        nb = max(diag_state["batches"], 1)
        rb = max(diag_state["router_batches"], 1)
        n_pos = diag_state["o2o_pos"]
        rec = {
            "epoch": ep,
            "mean_o2o_pos": round(n_pos / nb, 3),
            "frac_p2_o2o_pos": round(diag_state["o2o_p2_pos"] / max(n_pos, 1), 4),
            "router_gt_recall_train": round(diag_state["router_rec_sum"] / rb, 4) if diag_state["router_batches"] else None,
        }
        with open(diag_log, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n")
        for k in diag_state:
            diag_state[k] = 0 if isinstance(diag_state[k], int) else 0.0

    meta = dict(
        arm=a.arm,
        spec=spec,
        seed=a.seed,
        epochs=a.epochs,
        code_sha256=code_hash,
        modules_sha256=mod_hash,
        assigner_arm="A2_pinned_16",
        recipe=recipe,
        test_access=False,
    )
    protocol_hash = hashlib.sha256(json.dumps(meta, indent=2, sort_keys=True, default=str).encode("utf-8")).hexdigest()
    meta["protocol_sha256"] = protocol_hash
    (out_dir / "protocol.json").write_text(json.dumps(meta, indent=2, sort_keys=True, default=str), encoding="utf-8")

    ca.apply_arm("A2")
    restore_sel = install_step2_assigner_patch()
    trainer = Step2OBBTrainer(overrides=recipe)
    trainer.add_callback("on_train_start", on_train_start)
    trainer.add_callback("on_train_epoch_end", on_ep_end)
    t0 = time.monotonic()
    try:
        trainer.train()
        train_sec = time.monotonic() - t0
    finally:
        restore_sel()
        ca.remove_patch()

    last_pt = out_dir / "train" / "weights" / "last.pt"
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
        backbone_0_10_init_sha256=runtime_checks["backbone_0_10_post_sha256"],
        n_params=runtime_checks["n_params"],
        gflops_e2e=runtime_checks["gflops_e2e"],
        checkpoint_sha256=ckpt_sha,
        code_sha256=code_hash,
        modules_sha256=mod_hash,
        protocol_sha256=protocol_hash,
        train_seconds=round(train_sec, 1),
        eval_timings=None,
        eval_val=None,
    )
    (out_dir / "completion.json").write_text(json.dumps(comp, indent=2), encoding="utf-8")

    eval_res, eval_timings = eval_val_step2(
        last_pt, Path(a.val_images), Path(a.val_labels), out_dir, eval_imgsz=spec["imgsz"]
    )
    comp["eval_timings"] = eval_timings
    comp["eval_val"] = eval_res
    comp["eval_complete"] = True
    comp["complete"] = bool(comp["train_complete"] and comp["eval_complete"])
    (out_dir / "completion.json").write_text(json.dumps(comp, indent=2), encoding="utf-8")
    print(f"STEP2_ARM_DONE {a.arm} s{a.seed} ep={completed_epochs['n']}:", json.dumps(eval_res), flush=True)


if __name__ == "__main__":
    main()
