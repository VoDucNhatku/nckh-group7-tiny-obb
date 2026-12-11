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
import copy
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
    DeFCN3DMFOBB26,
    DenseP2OBB26,
    OGCOBB26,
    P2FeatOBB26,
    ScaleConditionedOGCOBB26,
    SplitRoutedOBB26,
    clone_obb26_to_4scale,
    points_in_rboxes_3d_safe,
    register_step2_modules_in_ultralytics,
)


ALL_STEP2_ARMS = (
    "C0",
    "C0_std_aug",
    "P2_feat",
    "Dense_P2",
    "C0_hires1120",
    "SRO2O_k768",
    "SRO2O_k512",
    "DeFCN_3DMF",
    "OGC_O2O",
    "C0_NearSoft",
    "OGC_NearSoft",
    "OGC_NearSoft_Iso",
    "OGC_ScaleNS_Iso",
    "SCOGC_ScaleNS_Iso",
    "C0_ScaleNS_Iso",
    "C0_Iso",
    "OGC_O2O_Iso",
)


def get_step2_spec(arm: str) -> Dict[str, Any]:
    specs = {
        "C0":           {"arch": "c0",         "imgsz": 800,  "batch": 16, "top_k": 0,   "lambda_split": 0.0, "near_neg_weight": 1.0, "n_anchors": 13125, "recipe_overrides": {}},
        "C0_std_aug":   {
            "arch": "c0",
            "imgsz": 800,
            "batch": 16,
            "top_k": 0,
            "lambda_split": 0.0,
            "near_neg_weight": 1.0,
            "n_anchors": 13125,
            "recipe_overrides": {
                "mosaic": 1.0,
                "close_mosaic": 10,
                "scale": 0.5,
                "translate": 0.1,
                "hsv_h": 0.015,
                "hsv_s": 0.7,
                "hsv_v": 0.4,
            },
        },
        "P2_feat":           {"arch": "p2_feat",    "imgsz": 800,  "batch": 16, "top_k": 0,   "lambda_split": 0.0, "near_neg_weight": 1.0, "n_anchors": 13125, "recipe_overrides": {}},
        "Dense_P2":          {"arch": "dense_p2",   "imgsz": 800,  "batch": 16, "top_k": 0,   "lambda_split": 0.0, "near_neg_weight": 1.0, "n_anchors": 53125, "recipe_overrides": {}},
        "C0_hires1120":      {"arch": "c0",         "imgsz": 1120, "batch": 8,  "top_k": 0,   "lambda_split": 0.0, "near_neg_weight": 1.0, "n_anchors": 25725, "recipe_overrides": {}},
        "SRO2O_k768":        {"arch": "sro2o",      "imgsz": 800,  "batch": 16, "top_k": 768, "lambda_split": 1.0, "near_neg_weight": 1.0, "n_anchors": 16197, "recipe_overrides": {}},
        "SRO2O_k512":        {"arch": "sro2o",      "imgsz": 800,  "batch": 16, "top_k": 512, "lambda_split": 1.0, "near_neg_weight": 1.0, "n_anchors": 15173, "recipe_overrides": {}},
        "DeFCN_3DMF":        {"arch": "defcn_3dmf", "imgsz": 800,  "batch": 16, "top_k": 0,   "lambda_split": 0.0, "near_neg_weight": 1.0, "n_anchors": 13125, "recipe_overrides": {}},
        "OGC_O2O":           {"arch": "ogc_o2o",    "imgsz": 800,  "batch": 16, "top_k": 0,   "lambda_split": 0.0, "near_neg_weight": 1.0, "n_anchors": 13125, "recipe_overrides": {}},
        "C0_NearSoft":       {"arch": "c0",         "imgsz": 800,  "batch": 16, "top_k": 0,   "lambda_split": 0.0, "near_neg_weight": 0.5, "n_anchors": 13125, "recipe_overrides": {}},
        "OGC_NearSoft":      {"arch": "ogc_o2o",    "imgsz": 800,  "batch": 16, "top_k": 0,   "lambda_split": 0.0, "near_neg_weight": 0.5, "n_anchors": 13125, "recipe_overrides": {}},
        "OGC_NearSoft_Iso":  {"arch": "ogc_o2o",    "imgsz": 800,  "batch": 16, "top_k": 0,   "lambda_split": 0.0, "near_neg_weight": 0.5, "near_soft_mode": "fixed16",     "iso_trunk": True, "n_anchors": 13125, "recipe_overrides": {}},
        "OGC_ScaleNS_Iso":   {"arch": "ogc_o2o",    "imgsz": 800,  "batch": 16, "top_k": 0,   "lambda_split": 0.0, "near_neg_weight": 0.5, "near_soft_mode": "scale_clamp", "iso_trunk": True, "n_anchors": 13125, "recipe_overrides": {}},
        "SCOGC_ScaleNS_Iso": {"arch": "sc_ogc_o2o", "imgsz": 800,  "batch": 16, "top_k": 0,   "lambda_split": 0.0, "near_neg_weight": 0.5, "near_soft_mode": "scale_clamp", "iso_trunk": True, "n_anchors": 13125, "recipe_overrides": {}},
        "C0_ScaleNS_Iso":    {"arch": "c0",         "imgsz": 800,  "batch": 16, "top_k": 0,   "lambda_split": 0.0, "near_neg_weight": 0.5, "near_soft_mode": "scale_clamp", "iso_trunk": True, "n_anchors": 13125, "recipe_overrides": {}},
        "C0_Iso":            {"arch": "c0",         "imgsz": 800,  "batch": 16, "top_k": 0,   "lambda_split": 0.0, "near_neg_weight": 1.0, "near_soft_mode": "fixed16",     "iso_trunk": True, "n_anchors": 13125, "recipe_overrides": {}},
        "OGC_O2O_Iso":       {"arch": "ogc_o2o",    "imgsz": 800,  "batch": 16, "top_k": 0,   "lambda_split": 0.0, "near_neg_weight": 1.0, "near_soft_mode": "fixed16",     "iso_trunk": True, "n_anchors": 13125, "recipe_overrides": {}},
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


def split_step2_shared_vs_o2o_params(model: nn.Module) -> Tuple[List[nn.Parameter], List[nn.Parameter]]:
    """Partition unique model parameters into shared trunk+o2m vs isolated one2one+competition heads."""
    shared_params: List[nn.Parameter] = []
    o2o_params: List[nn.Parameter] = []
    seen = set()
    o2o_Exact = ("geom_mlp", "comp_mlp", "alpha_raw", "refiners", "sparse_o2o")
    for name, p in model.named_parameters():
        pid = id(p)
        if pid in seen:
            continue
        seen.add(pid)
        segs = name.split(".")
        if any(seg.startswith("one2one_") or seg in o2o_Exact for seg in segs):
            o2o_params.append(p)
        else:
            shared_params.append(p)
    assert len(shared_params) + len(o2o_params) == len(seen)
    return shared_params, o2o_params


def clip_step2_decoupled_grad_norm_(model: nn.Module, max_norm: float = 10.0) -> Tuple[float, float]:
    """Clip shared trunk+o2m gradients and o2o gradients independently so o2o never throttles trunk."""
    sh_p, o2o_p = split_step2_shared_vs_o2o_params(model)
    sh_n = float(torch.nn.utils.clip_grad_norm_(sh_p, max_norm=max_norm).item()) if sh_p else 0.0
    o2o_n = float(torch.nn.utils.clip_grad_norm_(o2o_p, max_norm=max_norm).item()) if o2o_p else 0.0
    return sh_n, o2o_n


def install_step2_criterion_patch(
    step2_e2e_cls,
    lambda_split: float,
    diag_state: Optional[dict],
    near_neg_weight: float = 1.0,
    near_soft_mode: str = "fixed16",
):
    """Patch OBBModel.init_criterion at class level so ModelEMA/checkpoint serialization holds zero lambdas."""
    from ultralytics.nn.tasks import OBBModel

    orig_init = OBBModel.init_criterion

    def patched_init_criterion(self):
        return step2_e2e_cls(
            self,
            lambda_split=lambda_split,
            diag_state=diag_state,
            near_neg_weight=near_neg_weight,
            near_soft_mode=near_soft_mode,
        )

    OBBModel.init_criterion = patched_init_criterion

    def restore():
        OBBModel.init_criterion = orig_init

    return restore


def _build_step2_loss_classes():
    import ultralytics.utils.loss as uloss

    class Step2OBBLoss(uloss.v8OBBLoss):
        """Extension of v8OBBLoss supporting sparse anchors, split router loss & NearSoft o2o negative weighting."""

        def __init__(
            self,
            model,
            tal_topk=10,
            tal_topk2=None,
            lambda_split: float = 0.0,
            diag_state: Optional[dict] = None,
            near_neg_weight: float = 1.0,
            near_soft_mode: str = "fixed16",
        ):
            super().__init__(model, tal_topk=tal_topk, tal_topk2=tal_topk2)
            self.lambda_split = float(lambda_split)
            self.diag_state = diag_state
            self.near_neg_weight = float(near_neg_weight)
            self.near_soft_mode = str(near_soft_mode)
            self.branch_role = "o2o" if tal_topk2 is not None else "o2m"
            self.last_split_loss_scaled: Optional[torch.Tensor] = None

        def _record_diag(self, fg_mask: torch.Tensor, stride_tensor: torch.Tensor, router_rec: Optional[float], split_loss: Optional[torch.Tensor]):
            if self.diag_state is None:
                return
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
                if split_loss is not None:
                    self.diag_state["split_loss_sum"] = self.diag_state.get("split_loss_sum", 0.0) + float(split_loss.item())

        def loss(self, preds, batch):
            self.last_split_loss_scaled = None
            has_custom = isinstance(preds, dict) and ("custom_anchors" in preds)
            if not isinstance(preds, dict) or (not has_custom and self.near_neg_weight >= 1.0):
                return super().loss(preds, batch)

            loss = torch.zeros(4, device=self.device)  # box, cls, dfl, angle
            pred_distri, pred_scores, pred_angle = (
                preds["boxes"].permute(0, 2, 1).contiguous(),
                preds["scores"].permute(0, 2, 1).contiguous(),
                preds["angle"].permute(0, 2, 1).contiguous(),
            )
            batch_size = pred_angle.shape[0]
            dtype = pred_scores.dtype
            if has_custom:
                anchor_points = preds["custom_anchors"].to(device=self.device, dtype=dtype)
                stride_tensor = preds["custom_strides"].to(device=self.device, dtype=dtype)
            else:
                from ultralytics.utils.tal import make_anchors

                ap_pts, st_ten = make_anchors(preds["feats"], self.stride, 0.5)
                anchor_points = ap_pts.to(device=self.device, dtype=dtype).unsqueeze(0).expand(batch_size, -1, -1)
                stride_tensor = st_ten.to(device=self.device, dtype=dtype)

            imgsz = torch.tensor(preds["feats"][0].shape[2:], device=self.device, dtype=dtype) * self.stride[0]

            # Targets (mirroring Ultralytics 8.4.174 v8OBBLoss.loss including >=2px GT filter!)
            batch_idx = batch["batch_idx"].view(-1, 1)
            targets = torch.cat((batch_idx, batch["cls"].view(-1, 1), batch["bboxes"].view(-1, 5)), 1)
            rw, rh = targets[:, 4] * float(imgsz[1]), targets[:, 5] * float(imgsz[0])
            targets = targets[(rw >= 2) & (rh >= 2)]
            targets = self.preprocess(targets.to(self.device), batch_size, scale_tensor=imgsz[[1, 0, 1, 0]])
            gt_labels, gt_bboxes = targets.split((1, 5), 2)  # cls, xywhr (px)
            mask_gt = gt_bboxes.sum(2, keepdim=True).gt_(0.0)

            # bbox_decode ALREADY returns 5 columns (B, N_tot, 5): [x, y, w, h, theta]
            pred_bboxes = self.bbox_decode(anchor_points, pred_distri, pred_angle)
            bboxes_for_assigner = pred_bboxes.clone().detach()
            bboxes_for_assigner[..., :4] *= stride_tensor
            anc_px = (anchor_points * stride_tensor).type(gt_bboxes.dtype)

            try:
                _, target_bboxes, target_scores, fg_mask, _ = self.assigner(
                    pred_scores.detach().sigmoid(),
                    bboxes_for_assigner.type(gt_bboxes.dtype),
                    anc_px,
                    gt_labels,
                    gt_bboxes,
                    mask_gt,
                )
            except RuntimeError as e:
                if "out of memory" not in str(e).lower() or anc_px.ndim != 3:
                    raise
                res_list = []
                for bi in range(batch_size):
                    res_list.append(
                        self.assigner(
                            pred_scores[bi : bi + 1].detach().sigmoid(),
                            bboxes_for_assigner[bi : bi + 1].type(gt_bboxes.dtype),
                            anc_px[bi : bi + 1],
                            gt_labels[bi : bi + 1],
                            gt_bboxes[bi : bi + 1],
                            mask_gt[bi : bi + 1],
                        )
                    )
                target_bboxes = torch.cat([r[1] for r in res_list], dim=0)
                target_scores = torch.cat([r[2] for r in res_list], dim=0)
                fg_mask = torch.cat([r[3] for r in res_list], dim=0)

            target_scores_sum = max(target_scores.sum(), 1)

            # Cls loss (with optional same-class near-GT negative softening on one2one + class_weights)
            bce_loss = self.bce(pred_scores, target_scores.to(dtype))
            if self.near_neg_weight < 1.0 and mask_gt.any():
                with torch.no_grad():
                    gt_a2 = gt_bboxes.clone()
                    small_m = (gt_a2[..., 2:4] < 16.0) & mask_gt.bool()
                    if self.near_soft_mode == "scale_clamp":
                        soft_wh = (2.0 * gt_a2[..., 2:4]).clamp(min=8.0, max=16.0)
                    elif self.near_soft_mode == "fixed16":
                        soft_wh = torch.full_like(gt_a2[..., 2:4], 16.0)
                    else:
                        raise ValueError(f"Unknown near_soft_mode: {self.near_soft_mode}")
                    gt_a2[..., 2:4] = torch.where(small_m, soft_wh, gt_a2[..., 2:4])
                    in_a2 = points_in_rboxes_3d_safe(anc_px, gt_a2) & mask_gt.squeeze(-1).bool().unsqueeze(-1)
                    cls_long = gt_labels.squeeze(-1).long()
                    valid_m = mask_gt.squeeze(-1).bool()
                    near_same_cls = torch.stack(
                        [(in_a2 & ((cls_long == ci) & valid_m).unsqueeze(-1)).any(dim=1) for ci in range(self.nc)],
                        dim=-1,
                    )
                    is_near_neg = near_same_cls & (target_scores <= 0)
                    w_bce = torch.where(is_near_neg, float(self.near_neg_weight), 1.0).to(bce_loss.dtype)
                bce_loss = bce_loss * w_bce
            if getattr(self, "class_weights", None) is not None:
                bce_loss *= self.class_weights
            loss[1] = bce_loss.sum() / target_scores_sum

            # Bbox + angle loss (RotatedBboxLoss + calculate_angle_loss natively broadcast 3D anchor_points)
            if fg_mask.sum():
                target_bboxes[..., :4] /= stride_tensor
                loss[0], loss[2] = self.bbox_loss(
                    pred_distri,
                    pred_bboxes,
                    anchor_points,
                    target_bboxes,
                    target_scores,
                    target_scores_sum,
                    fg_mask,
                    imgsz,
                    stride_tensor,
                )
                weight = target_scores[fg_mask].sum(-1)
                loss[3] = self.calculate_angle_loss(
                    pred_bboxes, target_bboxes, fg_mask, weight, target_scores_sum
                )
            else:
                loss[0] += (pred_angle * 0).sum() + pred_distri[..., :0].sum()

            loss[0] *= self.hyp.box
            loss[1] *= self.hyp.cls
            loss[2] *= self.hyp.dfl
            loss[3] *= self.hyp.angle

            # Decoupled split-presence router loss on one2many branch ONLY (kept in loss_vec[4] -> scalar sum)
            split_loss = None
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
                self.last_split_loss_scaled = (split_loss * batch_size).to(loss.dtype)

            self._record_diag(fg_mask, stride_tensor, router_rec, split_loss)
            return loss * batch_size, dict(zip(self.loss_names, loss.detach()))

    class Step2E2ELoss(uloss.E2ELoss):
        """E2ELoss wrapping Step2OBBLoss while preserving upstream updates/decay schedule."""

        def __init__(
            self,
            model,
            lambda_split: float = 0.0,
            diag_state: Optional[dict] = None,
            near_neg_weight: float = 1.0,
            near_soft_mode: str = "fixed16",
        ):
            super().__init__(model, loss_fn=Step2OBBLoss)
            self.lambda_split = float(lambda_split)
            self.near_neg_weight = float(near_neg_weight)
            self.one2many.lambda_split = float(lambda_split)
            self.one2many.near_neg_weight = 1.0
            self.one2many.near_soft_mode = "fixed16"
            self.one2many.diag_state = diag_state
            self.one2one.lambda_split = 0.0
            self.one2one.near_neg_weight = float(near_neg_weight)
            self.one2one.near_soft_mode = str(near_soft_mode)
            self.one2one.diag_state = diag_state

        def __call__(self, preds, batch):
            self.one2many.last_split_loss_scaled = None
            loss_vec, loss_items = super().__call__(preds, batch)
            if self.one2many.last_split_loss_scaled is not None:
                sp_scaled = self.one2many.last_split_loss_scaled
                loss_vec = torch.cat([loss_vec, sp_scaled.view(1)])
                loss_items = dict(loss_items)
                bs = max(int(batch["img"].shape[0]), 1) if isinstance(batch, dict) and "img" in batch else 1
                loss_items["split_loss"] = (sp_scaled.detach() / float(bs)).squeeze()
            return loss_vec, loss_items

    return Step2OBBLoss, Step2E2ELoss


def attach_step2_architecture(model: nn.Module, arm: str, spec: Dict[str, Any]):
    """Replace `model.model[-1]` cleanly AFTER loading `yolo26n.pt` weights."""
    register_step2_modules_in_ultralytics()
    arch = spec["arch"]
    if arch == "c0":
        return

    base_head = model.model[-1]
    if arch == "defcn_3dmf":
        new_head = DeFCN3DMFOBB26(base_head)
        model.model[-1] = new_head
        model.stride = new_head.stride
        return
    if arch == "ogc_o2o":
        new_head = OGCOBB26(base_head)
        model.model[-1] = new_head
        model.stride = new_head.stride
        return
    if arch == "sc_ogc_o2o":
        new_head = ScaleConditionedOGCOBB26(base_head)
        model.model[-1] = new_head
        model.stride = new_head.stride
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
    """Measure parameter count & deployed fused GFLOPs (e2e mode) safely on a CPU deepcopy."""
    n_params = sum(p.numel() for p in model.parameters())
    gflops = None
    try:
        from ultralytics.utils.torch_utils import get_flops

        m_eval = copy.deepcopy(model).cpu().float().to(memory_format=torch.contiguous_format).eval()
        m_eval.end2end = True
        if hasattr(m_eval, "fuse"):
            m_eval.fuse(verbose=False)
        gflops = float(get_flops(m_eval, imgsz=imgsz))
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


def collect_hardware_provenance() -> Dict[str, Any]:
    """Capture exact runtime hardware and library versions so cross-GPU runs are never conflated."""
    gpu_name: Optional[str] = None
    gpu_vram_gb: Optional[float] = None
    if torch.cuda.is_available():
        try:
            gpu_name = str(torch.cuda.get_device_name(0))
            gpu_vram_gb = round(float(torch.cuda.get_device_properties(0).total_memory) / 1e9, 2)
        except Exception:
            gpu_name = None
            gpu_vram_gb = None
    try:
        import ultralytics

        ultra_ver = str(getattr(ultralytics, "__version__", None))
    except Exception:
        ultra_ver = None
    try:
        cudnn_ver = int(torch.backends.cudnn.version()) if torch.backends.cudnn.is_available() else None
    except Exception:
        cudnn_ver = None
    return {
        "gpu_name": gpu_name,
        "gpu_vram_gb": gpu_vram_gb,
        "torch_version": str(torch.__version__),
        "cuda_version": str(torch.version.cuda) if getattr(torch.version, "cuda", None) is not None else None,
        "cudnn_version": cudnn_ver,
        "ultralytics_version": ultra_ver,
    }


def validate_gpu_name_guard(gpu_name: Optional[str], require_substr: str) -> None:
    """Fail fast if `--require-gpu-substr` is set and the attached CUDA device does not match."""
    req = str(require_substr or "").strip()
    if not req:
        return
    if not gpu_name or req.lower() not in gpu_name.lower():
        raise RuntimeError(f"GPU mismatch: expected device containing {req!r}, got {gpu_name!r}")


def benchmark_latency_step2(
    weights: Path,
    val_images: Path,
    eval_imgsz: int,
    exclude_stems: set,
    warmup: int = 15,
    timed: int = 60,
) -> Dict[str, Any]:
    """Measure batch=1 CUDA inference + postprocess latency (mean/p50/p95 ms and FPS) on real val images."""
    from PIL import Image
    from ultralytics import YOLO

    register_step2_modules_in_ultralytics()
    assert torch.cuda.is_available(), "CUDA GPU required for latency benchmark"
    cand_paths = [vp for vp in sorted(Path(val_images).glob("*.png")) if vp.stem not in exclude_stems]
    assert len(cand_paths) > 0, f"No non-excluded val PNGs found in {val_images}"
    max_load = min(len(cand_paths), max(int(warmup), int(timed), 1))
    imgs_bgr = [np.asarray(Image.open(vp).convert("RGB"))[:, :, ::-1].copy() for vp in cand_paths[:max_load]]

    out: Dict[str, Any] = {}
    for head in ("e2e", "nms"):
        nms_flag = head == "nms"
        y_lat = YOLO(str(weights))
        with torch.no_grad():
            for wi in range(int(warmup)):
                im = imgs_bgr[wi % len(imgs_bgr)]
                y_lat.predict(im, imgsz=int(eval_imgsz), conf=0.001, nms=nms_flag, device=0, verbose=False)
            torch.cuda.synchronize()
            times_ms: List[float] = []
            for ti in range(int(timed)):
                im = imgs_bgr[ti % len(imgs_bgr)]
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                y_lat.predict(im, imgsz=int(eval_imgsz), conf=0.001, nms=nms_flag, device=0, verbose=False)
                torch.cuda.synchronize()
                times_ms.append((time.perf_counter() - t0) * 1000.0)
        arr = np.asarray(times_ms, dtype=np.float64)
        mean_ms = float(arr.mean())
        out[head] = {
            "mean_ms": round(mean_ms, 3),
            "p50_ms": round(float(np.percentile(arr, 50.0)), 3),
            "p95_ms": round(float(np.percentile(arr, 95.0)), 3),
            "fps": round(1000.0 / max(mean_ms, 1e-6), 2),
            "n_warmup": int(warmup),
            "n_timed": int(timed),
        }
        del y_lat
        torch.cuda.empty_cache()
    return out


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
    from ultralytics.nn.tasks import OBBModel
    from ultralytics.utils import DEFAULT_CFG
    from ultralytics.utils.loss import v8OBBLoss
    from ultralytics.utils.tal import make_anchors
    from ultralytics.utils.torch_utils import ModelEMA

    register_step2_modules_in_ultralytics()
    assert ultralytics.__version__ == "8.4.174", f"Expected ultralytics==8.4.174, got {ultralytics.__version__}"
    assert torch.cuda.is_available(), "CUDA GPU required for --smoke-cuda"
    hw = collect_hardware_provenance()
    validate_gpu_name_guard(hw["gpu_name"], getattr(args, "require_gpu_substr", ""))
    print("SMOKE_CUDA HARDWARE:", json.dumps(hw), flush=True)

    Step2OBBLoss, Step2E2ELoss = _build_step2_loss_classes()
    coco_src = YOLO("yolo26n.pt")

    data_dict = check_det_dataset(str(args.data))
    nc_ds = int(data_dict["nc"])
    names_ds = dict(data_dict["names"])
    assert nc_ds == 8, f"Expected AI-TOD-R nc==8, got {nc_ds}"
    cfg800 = get_cfg(DEFAULT_CFG, overrides=dict(task="obb", imgsz=800, rect=False, cache=False, mosaic=0.0))
    ds800 = YOLODataset(
        img_path=data_dict["train"], imgsz=800, batch_size=2, augment=False,
        hyp=cfg800, rect=False, cache=False, single_cls=False, stride=32, pad=0.0, task="obb", data=data_dict,
    )
    batch800 = next(iter(build_dataloader(ds800, batch=2, workers=0, shuffle=False)))

    # Parity gate: Step2OBBLoss (explicit 3D custom_anchors) vs upstream v8OBBLoss on C0 (nc=8)
    ca.apply_arm("A2")
    restore_sel = install_step2_assigner_patch()
    prev_det = torch.backends.cudnn.deterministic
    prev_bench = torch.backends.cudnn.benchmark
    try:
        seed_everything_before_init(29)
        y_ref = OBBModel("yolo26n-obb.yaml", ch=3, nc=nc_ds, verbose=False)
        y_ref.nc = nc_ds
        y_ref.names = names_ds
        y_ref.load(coco_src.model, verbose=False)
        y_ref = y_ref.cuda().train()
        y_ref.args = cfg800
        for p in y_ref.parameters():
            p.requires_grad_(True)
        imgs = batch800["img"].cuda().float() / 255.0

        crit_up = v8OBBLoss(y_ref, tal_topk=10)
        crit_s2 = Step2OBBLoss(y_ref, tal_topk=10, lambda_split=0.0)

        # Tier 1: Exact head-leaf loss & autograd parity (zero cuDNN wgrad jitter)
        with torch.no_grad():
            p_raw = y_ref(imgs)["one2many"]
        ap_pts, st_ten = make_anchors(p_raw["feats"], crit_s2.stride, 0.5)
        feats_det = [f.detach() for f in p_raw["feats"]]

        bx_up = p_raw["boxes"].detach().clone().requires_grad_(True)
        sc_up = p_raw["scores"].detach().clone().requires_grad_(True)
        an_up = p_raw["angle"].detach().clone().requires_grad_(True)
        l_up, items_up = crit_up.loss({"boxes": bx_up, "scores": sc_up, "angle": an_up, "feats": feats_det}, batch800)
        assert l_up.shape == (4,) and isinstance(items_up, dict), f"Unexpected upstream contract: {l_up.shape}, {type(items_up)}"
        l_up.sum().backward()

        bx_s2 = p_raw["boxes"].detach().clone().requires_grad_(True)
        sc_s2 = p_raw["scores"].detach().clone().requires_grad_(True)
        an_s2 = p_raw["angle"].detach().clone().requires_grad_(True)
        l_s2, items_s2 = crit_s2.loss(
            {
                "boxes": bx_s2,
                "scores": sc_s2,
                "angle": an_s2,
                "feats": feats_det,
                "custom_anchors": ap_pts.unsqueeze(0).expand(imgs.shape[0], -1, -1),
                "custom_strides": st_ten,
            },
            batch800,
        )
        assert l_s2.shape == (4,) and tuple(items_s2.keys()) == tuple(items_up.keys()), (
            f"Step2OBBLoss contract mismatch: {l_s2.shape}, {tuple(items_s2.keys())}"
        )
        l_s2.sum().backward()

        loss_diff = float((l_up - l_s2).abs().max().item())
        leaf_g_diff = max(
            float((a.grad - b.grad).abs().max().item()) for a, b in ((bx_up, bx_s2), (sc_up, sc_s2), (an_up, an_s2))
        )
        assert loss_diff < 1e-5, f"Step2OBBLoss vs upstream loss parity failed: {loss_diff}"
        assert leaf_g_diff < 1e-5, f"Step2OBBLoss vs upstream head-leaf grad parity failed: {leaf_g_diff}"

        # Tier 2: Full 23-layer backbone backward under cudnn.deterministic=True + relative tolerance
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

        y_ref.zero_grad(set_to_none=True)
        p_up = y_ref(imgs)["one2many"]
        l_up_bb, _ = crit_up.loss(p_up, batch800)
        l_up_bb.sum().backward()
        g_up = [p.grad.detach().clone() for p in y_ref.parameters() if p.grad is not None]

        y_ref.zero_grad(set_to_none=True)
        p_s2 = y_ref(imgs)["one2many"]
        ap_pts2, st_ten2 = make_anchors(p_s2["feats"], crit_s2.stride, 0.5)
        p_s2_mod = dict(p_s2)
        p_s2_mod["custom_anchors"] = ap_pts2.unsqueeze(0).expand(imgs.shape[0], -1, -1)
        p_s2_mod["custom_strides"] = st_ten2
        l_s2_bb, _ = crit_s2.loss(p_s2_mod, batch800)
        l_s2_bb.sum().backward()
        g_s2 = [p.grad.detach().clone() for p in y_ref.parameters() if p.grad is not None]

        rel_bb_g_diff = max(float(((a - b).abs() / a.abs().clamp(min=1.0)).max().item()) for a, b in zip(g_up, g_s2))
        assert rel_bb_g_diff < 1e-3, f"Step2OBBLoss vs upstream backbone rel grad parity failed: {rel_bb_g_diff}"
        print(
            f"SMOKE_CUDA PARITY PASS: loss_diff={loss_diff:.2e}, leaf_grad_diff={leaf_g_diff:.2e}, "
            f"rel_backbone_grad_diff={rel_bb_g_diff:.2e}",
            flush=True,
        )
    finally:
        torch.backends.cudnn.deterministic = prev_det
        torch.backends.cudnn.benchmark = prev_bench
        restore_sel()
        ca.remove_patch()
        torch.cuda.empty_cache()

    # Build a matched 2-image/2-label mini-val directory for live save -> reload -> predict_and_eval smoke check
    xv = ad.xview_stems()
    exclude = xv["trainval"] | xv["test"]
    val_lbl_root = Path(args.val_labels)
    cands_nonempty = [
        vp for vp in sorted(Path(args.val_images).glob("*.png"))
        if vp.stem not in exclude and (val_lbl_root / f"{vp.stem}.txt").is_file() and (val_lbl_root / f"{vp.stem}.txt").stat().st_size > 0
    ]
    if len(cands_nonempty) >= 2:
        val_imgs = cands_nonempty[:2]
    else:
        val_imgs = [
            vp for vp in sorted(Path(args.val_images).glob("*.png"))
            if vp.stem not in exclude and (val_lbl_root / f"{vp.stem}.txt").is_file()
        ][:2]
    assert len(val_imgs) == 2, f"Need >=2 matched val PNG+TXT pairs under {args.val_images} & {val_lbl_root}"

    smoke_arms = [x.strip() for x in args.smoke_arms.split(",") if x.strip()]
    for arm in smoke_arms:
        spec = get_step2_spec(arm)
        imgsz = spec["imgsz"]
        aug_ov = dict(task="obb", imgsz=imgsz, epochs=24, rect=False, cache=False, mosaic=0.0)
        aug_ov.update(spec.get("recipe_overrides", {}))
        cfg_a = get_cfg(DEFAULT_CFG, overrides=aug_ov)
        ds_a = YOLODataset(
            img_path=data_dict["train"], imgsz=imgsz, batch_size=2, augment=bool(aug_ov.get("mosaic", 0.0) > 0.0),
            hyp=cfg_a, rect=False, cache=False, single_cls=False, stride=32, pad=0.0, task="obb", data=data_dict,
        )
        b_a = next(iter(build_dataloader(ds_a, batch=2, workers=0, shuffle=False)))

        seed_everything_before_init(29)
        net = OBBModel("yolo26n-obb.yaml", ch=3, nc=nc_ds, verbose=False)
        net.nc = nc_ds
        net.names = names_ds
        net.load(coco_src.model, verbose=False)
        assert int(net.nc) == 8 and int(net.model[-1].nc) == 8, f"Expected nc=8, got {net.nc}/{net.model[-1].nc}"
        bb_sha = hash_backbone_0_to_10(net)
        attach_step2_architecture(net, arm, spec)
        assert hash_backbone_0_to_10(net) == bb_sha, f"attach altered backbone[0..10] init on {arm}!"
        net = net.cuda().to(memory_format=torch.channels_last).train()
        net.args = cfg_a
        for p in net.parameters():
            p.requires_grad_(True)
        cost = measure_model_cost(net, imgsz=imgsz)

        ca.apply_arm("A2")
        restore_sel = install_step2_assigner_patch()
        diag_st = {"batches": 0, "o2o_pos": 0, "o2o_p2_pos": 0, "router_batches": 0, "router_rec_sum": 0.0, "split_loss_sum": 0.0}
        restore_crit = install_step2_criterion_patch(
            Step2E2ELoss,
            spec["lambda_split"],
            diag_st,
            near_neg_weight=float(spec.get("near_neg_weight", 1.0)),
            near_soft_mode=str(spec.get("near_soft_mode", "fixed16")),
        )
        try:
            opt = torch.optim.SGD([p for p in net.parameters() if p.requires_grad], lr=1e-4)
            ema = ModelEMA(net)
            opt.zero_grad(set_to_none=True)
            im_a = (b_a["img"].cuda().float() / 255.0).to(memory_format=torch.channels_last)
            b_a_proc = {"img": im_a, "batch_idx": b_a["batch_idx"], "cls": b_a["cls"], "bboxes": b_a["bboxes"]}
            with torch.amp.autocast("cuda", enabled=True):
                loss, loss_items = net(b_a_proc)
            assert isinstance(loss_items, dict) and loss.ndim == 1, f"Bad loss tuple on {arm}: {loss.shape}, {type(loss_items)}"
            assert torch.isfinite(loss).all(), f"Non-finite loss on {arm}"
            loss.sum().backward()
            if spec.get("iso_trunk", False):
                sh_n, o2o_n = clip_step2_decoupled_grad_norm_(net, max_norm=10.0)
                assert math.isfinite(sh_n) and math.isfinite(o2o_n), f"Non-finite clipped norms on {arm}: {sh_n}, {o2o_n}"
            opt.step()
            ema.update(net)

            # Check unfused EMA validator forward + net.loss (mirrors final_epoch self.validate())
            ema.ema.eval()
            with torch.no_grad(), torch.amp.autocast("cuda", enabled=True):
                preds_val = ema.ema(im_a)
                _, val_loss_items = net.loss(b_a_proc, preds_val)
            assert set(val_loss_items.keys()) == set(loss_items.keys()), (
                f"Validator loss keys mismatch on {arm}: {val_loss_items.keys()} vs {loss_items.keys()}"
            )

            # Check 0-GT empty tile safety + E2ELoss.update() decay schedule across 24 epochs
            opt.zero_grad(set_to_none=True)
            b_empty = {
                "img": im_a,
                "batch_idx": torch.zeros((0,), dtype=b_a["batch_idx"].dtype),
                "cls": torch.zeros((0, 1), dtype=b_a["cls"].dtype),
                "bboxes": torch.zeros((0, 5), dtype=b_a["bboxes"].dtype),
            }
            with torch.amp.autocast("cuda", enabled=True):
                l_emp, _ = net(b_empty)
            assert torch.isfinite(l_emp).all(), f"Non-finite 0-GT loss on {arm}"
            l_emp.sum().backward()
            for _ in range(23):
                net.criterion.update()
            assert abs(net.criterion.o2m - 0.1) < 1e-6 and abs(net.criterion.o2o - 0.9) < 1e-6, (
                f"Bad E2ELoss decay on {arm}: {net.criterion.o2m}, {net.criterion.o2o}"
            )

            # Mirror BaseTrainer.save_model() EMA serialization, restore training patches, then eval via YOLO & cp
            with tempfile.TemporaryDirectory() as td:
                td_p = Path(td)
                mini_img = td_p / "imgs"
                mini_lbl = td_p / "lbls"
                mini_img.mkdir()
                mini_lbl.mkdir()
                for vp in val_imgs:
                    shutil.copy2(vp, mini_img / vp.name)
                    shutil.copy2(val_lbl_root / f"{vp.stem}.txt", mini_lbl / f"{vp.stem}.txt")
                ckpt_p = td_p / "smoke.pt"
                ema.update_attr(net, include=["yaml", "nc", "args", "names", "stride"])
                ema_snap = copy.deepcopy(ema.ema).half().to(memory_format=torch.contiguous_format)
                if hasattr(ema_snap, "criterion"):
                    ema_snap.criterion = None
                torch.save({"epoch": 0, "model": None, "ema": ema_snap, "updates": ema.updates, "train_args": vars(cfg_a)}, ckpt_p)

                # Unpatch before inference reload check so ckpt unpickling/inference uses pure deployed code
                restore_crit()
                restore_crit = lambda: None
                restore_sel()
                restore_sel = lambda: None
                ca.remove_patch()

                y_chk = YOLO(str(ckpt_p))
                y_chk.model.end2end = False
                assert y_chk.model.end2end is False, f"{arm}: model.end2end = False failed (isinstance Detect check)"
                y_chk.model.end2end = True
                assert y_chk.model.end2end is True, f"{arm}: model.end2end = True failed"
                del y_chk

                for nms_flag in (False, True):
                    r0 = YOLO(str(ckpt_p)).predict(
                        str(mini_img / val_imgs[0].name), imgsz=imgsz, conf=0.001, nms=nms_flag, verbose=False
                    )[0]
                    assert r0.obb is not None, f"Missing obb output on {arm} nms={nms_flag}"
                    xywhr = r0.obb.xywhr
                    if len(xywhr) > 0:
                        assert torch.isfinite(xywhr).all(), f"Non-finite xywhr on {arm} nms={nms_flag}"
                        assert float(xywhr[:, :2].min().item()) >= -64.0 and float(xywhr[:, :2].max().item()) <= max(864.0, float(imgsz) + 64.0), (
                            f"Center coord out of range on {arm} nms={nms_flag}: {xywhr[:3, :2]}"
                        )
                        assert float(xywhr[:, 2:4].min().item()) >= 0.0 and float(xywhr[:, 2:4].max().item()) <= max(1600.0, float(imgsz) * 2.0), (
                            f"WH size out of range on {arm} nms={nms_flag}: {xywhr[:3, 2:4]}"
                        )

                orig_eval_sz = cp.EVAL.get("imgsz", 800) if hasattr(cp, "EVAL") else 800
                try:
                    if hasattr(cp, "EVAL"):
                        cp.EVAL["imgsz"] = imgsz
                    for head_name in ("e2e", "nms"):
                        out_j = td_p / f"out_{head_name}.json"
                        st = cp.predict_and_eval(
                            ckpt_p,
                            mini_lbl,
                            mini_img,
                            out_j,
                            head=head_name,
                            version="oc",
                            exclude_stems=exclude,
                            save_dota_dir=None,
                        )
                        assert out_j.exists(), f"Missing eval json on {arm} {head_name}"
                        assert math.isfinite(float(st["AP"])), f"Non-finite AP on {arm} {head_name}"
                finally:
                    if hasattr(cp, "EVAL"):
                        cp.EVAL["imgsz"] = orig_eval_sz
        finally:
            restore_crit()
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
    assert get_step2_spec("C0_std_aug")["recipe_overrides"]["mosaic"] == 1.0
    assert get_step2_spec("C0").get("recipe_overrides", {}) == {}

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

    # 3. CPU contract test mimicking Ultralytics 8.4.174 v8OBBLoss + E2ELoss without requiring ultralytics
    mock_uloss = types.ModuleType("ultralytics.utils.loss")

    class _MockV8OBBLoss:
        def __init__(self, model, tal_topk=10, tal_topk2=None):
            self.device = torch.device("cpu")
            self.nc = 8
            self.stride = torch.tensor([8.0, 16.0, 32.0])
            self.loss_names = ("box_loss", "cls_loss", "dfl_loss", "angle_loss")
            self.hyp = types.SimpleNamespace(box=7.5, cls=0.5, dfl=1.5, angle=1.0, epochs=24)
            self.bce = nn.BCEWithLogitsLoss(reduction="none")
            self.class_weights = None

        def preprocess(self, targets, batch_size, scale_tensor):
            if targets.shape[0] == 0:
                return torch.zeros((batch_size, 0, 6))
            out = torch.zeros((batch_size, 1, 6))
            out[0, 0, 0] = targets[0, 1]
            out[0, 0, 1:5] = targets[0, 2:6] * scale_tensor
            out[0, 0, 5] = targets[0, 6]
            return out

        def bbox_decode(self, anchor_points, pred_distri, pred_angle):
            # Strict 5-column xywhr output matching v8OBBLoss.bbox_decode
            b_sz, n_anc, _ = pred_distri.shape
            xywh = torch.cat([anchor_points[..., :2] if anchor_points.ndim == 3 else anchor_points.unsqueeze(0).expand(b_sz, -1, -1), torch.ones((b_sz, n_anc, 2))], dim=-1)
            return torch.cat([xywh, pred_angle], dim=-1)

        def assigner(self, pd_scores, pd_bboxes, anc_points, gt_labels, gt_bboxes, mask_gt):
            assert pd_bboxes.shape[-1] == 5, f"Expected 5-col xywhr in assigner, got {pd_bboxes.shape}"
            b_sz, n_anc, _ = pd_bboxes.shape
            tgt_b = torch.ones((b_sz, n_anc, 5)) * 16.0
            tgt_s = torch.zeros_like(pd_scores)
            fg = torch.zeros((b_sz, n_anc), dtype=torch.bool)
            if gt_bboxes.shape[1] > 0:
                tgt_s[0, 0, 0] = 1.0
                fg[0, 0] = True
            return None, tgt_b, tgt_s, fg, None

        def bbox_loss(self, pred_distri, pred_bboxes, anchor_points, target_bboxes, target_scores, target_scores_sum, fg_mask, imgsz, stride):
            assert pred_bboxes.shape[-1] == 5 and target_bboxes.shape[-1] == 5
            return pred_distri[fg_mask].square().sum() / target_scores_sum, torch.tensor(0.0)

        def calculate_angle_loss(self, pred_bboxes, target_bboxes, fg_mask, weight, target_scores_sum):
            assert pred_bboxes.ndim == 3 and target_bboxes.ndim == 3 and weight.ndim == 1
            return (pred_bboxes[fg_mask, 4] - target_bboxes[fg_mask, 4]).square().sum() / target_scores_sum

    class _MockE2ELoss:
        def __init__(self, model, loss_fn=None):
            self.one2many = loss_fn(model, tal_topk=10)
            self.one2one = loss_fn(model, tal_topk=7, tal_topk2=1)
            self.updates = 0
            self.total = 1.0
            self.o2m = 0.8
            self.o2o = 0.2
            self.o2m_copy = 0.8
            self.final_o2m = 0.1

        def __call__(self, preds, batch):
            l1 = self.one2many.loss(preds["one2many"], batch)
            l2 = self.one2one.loss(preds["one2one"], batch)
            return l1[0] * self.o2m + l2[0] * self.o2o, l2[1]

        def update(self):
            self.updates += 1
            self.o2m = self.decay(self.updates)
            self.o2o = max(self.total - self.o2m, 0)

        def decay(self, x):
            return max(1 - x / max(self.one2one.hyp.epochs - 1, 1), 0) * (self.o2m_copy - self.final_o2m) + self.final_o2m

    mock_uloss.v8OBBLoss = _MockV8OBBLoss
    mock_uloss.E2ELoss = _MockE2ELoss
    saved_mods = {k: sys.modules.get(k) for k in ("ultralytics", "ultralytics.utils", "ultralytics.utils.loss")}
    try:
        for k in saved_mods:
            sys.modules[k] = types.ModuleType(k)
        sys.modules["ultralytics.utils.loss"] = mock_uloss
        S2Loss, S2E2E = _build_step2_loss_classes()
        diag_cpu = {"batches": 0, "o2o_pos": 0, "o2o_p2_pos": 0, "router_batches": 0, "router_rec_sum": 0.0, "split_loss_sum": 0.0}
        crit = S2E2E(nn.Linear(1, 1), lambda_split=1.0, diag_state=diag_cpu)
        n_tot, n_sp = 20, 8
        anc = torch.rand((2, n_tot, 2)) * 4.0
        st = torch.cat([torch.full((n_sp, 1), 4.0), torch.full((n_tot - n_sp, 1), 8.0)], dim=0)
        z_sp = torch.zeros((2, 1, 4, 4), requires_grad=True)
        bx1 = torch.randn((2, 4, n_tot), requires_grad=True)
        sc1 = torch.randn((2, 8, n_tot), requires_grad=True)
        an1 = torch.randn((2, 1, n_tot), requires_grad=True)
        bx2 = torch.randn((2, 4, n_tot), requires_grad=True)
        sc2 = torch.randn((2, 8, n_tot), requires_grad=True)
        an2 = torch.randn((2, 1, n_tot), requires_grad=True)
        fake_preds = {
            "one2many": {"boxes": bx1, "scores": sc1, "angle": an1, "feats": [torch.zeros((2, 64, 4, 4))], "custom_anchors": anc, "custom_strides": st, "z_split": z_sp, "idx_k": torch.zeros((2, 2), dtype=torch.long)},
            "one2one": {"boxes": bx2, "scores": sc2, "angle": an2, "feats": [torch.zeros((2, 64, 4, 4))], "custom_anchors": anc, "custom_strides": st},
        }
        fake_batch = {
            "img": torch.zeros((2, 3, 32, 32)),
            "batch_idx": torch.tensor([0.0]),
            "cls": torch.tensor([[0.0]]),
            "bboxes": torch.tensor([[0.5, 0.5, 0.2, 0.2, 0.1]]),
        }
        lv, li = crit(fake_preds, fake_batch)
        assert lv.shape == (5,) and isinstance(li, dict) and "split_loss" in li and "angle_loss" in li
        lv.sum().backward()
        assert z_sp.grad is not None and float(z_sp.grad.abs().sum().item()) > 0.0
        for _ in range(23):
            crit.update()
        assert abs(crit.o2m - 0.1) < 1e-6 and abs(crit.o2o - 0.9) < 1e-6
    finally:
        for k, prev in saved_mods.items():
            if prev is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = prev

    # 4. NearSoft loss unit check (pos=1.0, far_bg=1.0, same-class inside-A2 neg=0.5)
    saved_mods2 = {k: sys.modules.get(k) for k in ("ultralytics", "ultralytics.utils", "ultralytics.utils.loss")}
    try:
        for k in saved_mods2:
            sys.modules[k] = types.ModuleType(k)
        sys.modules["ultralytics.utils.loss"] = mock_uloss
        S2Loss_n, _ = _build_step2_loss_classes()
        l_full = S2Loss_n(nn.Linear(1, 1), tal_topk=7, tal_topk2=1, near_neg_weight=1.0)
        l_soft = S2Loss_n(nn.Linear(1, 1), tal_topk=7, tal_topk2=1, near_neg_weight=0.5)
        # Anchor 0: at GT center (16, 16) -> fg pos=1.0; Anchor 1: near twin (20, 20) inside A2 16x16 -> same-class neg; Anchor 2: far (200, 200)
        anc3 = torch.tensor([[[16.0, 16.0], [20.0, 20.0], [200.0, 200.0]]], dtype=torch.float32)
        st3 = torch.ones((3, 1), dtype=torch.float32)
        bx_n = torch.zeros((1, 4, 3))
        an_n = torch.zeros((1, 1, 3))
        sc_near = torch.full((1, 8, 3), -30.0)
        sc_near[0, 0, 0] = 30.0  # positive anchor 0 (~0 BCE loss)
        sc_near[0, 0, 1] = 2.0   # near same-class neg at anchor 1, class 0
        sc_far = torch.full((1, 8, 3), -30.0)
        sc_far[0, 0, 0] = 30.0   # positive anchor 0 (~0 BCE loss)
        sc_far[0, 0, 2] = 2.0    # far neg at anchor 2, class 0
        fb = {"img": torch.zeros((1, 3, 32, 32)), "batch_idx": torch.tensor([0.0]), "cls": torch.tensor([[0.0]]), "bboxes": torch.tensor([[0.5, 0.5, 0.2, 0.2, 0.0]])}
        fp_near = {"boxes": bx_n, "scores": sc_near, "angle": an_n, "feats": [torch.zeros((1, 8, 4, 4))], "custom_anchors": anc3, "custom_strides": st3}
        fp_far = {"boxes": bx_n, "scores": sc_far, "angle": an_n, "feats": [torch.zeros((1, 8, 4, 4))], "custom_anchors": anc3, "custom_strides": st3}
        cls_near_10 = float(l_full.loss(fp_near, fb)[0][1].item())
        cls_near_05 = float(l_soft.loss(fp_near, fb)[0][1].item())
        cls_far_10 = float(l_full.loss(fp_far, fb)[0][1].item())
        cls_far_05 = float(l_soft.loss(fp_far, fb)[0][1].item())
        assert abs(cls_far_10 - cls_far_05) < 1e-6, (cls_far_10, cls_far_05)
        assert abs(cls_near_05 - 0.5 * cls_near_10) < 1e-5, (cls_near_10, cls_near_05)

        # 5. ScaleNearSoft check: 4x4 vt GT softens |dx|=3 (inside 8x8) while keeping |dx|=6 at weight 1.0; 10x10 t GT softens |dx|=6
        l_sc = S2Loss_n(nn.Linear(1, 1), tal_topk=7, tal_topk2=1, near_neg_weight=0.5, near_soft_mode="scale_clamp")
        anc_vt = torch.tensor([[[16.0, 16.0], [19.0, 16.0], [22.0, 16.0]]], dtype=torch.float32)  # dx=0, dx=3, dx=6
        fb_vt = {"img": torch.zeros((1, 3, 32, 32)), "batch_idx": torch.tensor([0.0]), "cls": torch.tensor([[0.0]]), "bboxes": torch.tensor([[0.5, 0.5, 0.125, 0.125, 0.0]])}  # 4x4 px
        fb_t = {"img": torch.zeros((1, 3, 32, 32)), "batch_idx": torch.tensor([0.0]), "cls": torch.tensor([[0.0]]), "bboxes": torch.tensor([[0.5, 0.5, 0.3125, 0.3125, 0.0]])}  # 10x10 px
        sc_d3 = torch.full((1, 8, 3), -30.0); sc_d3[0, 0, 0] = 30.0; sc_d3[0, 0, 1] = 2.0
        sc_d6 = torch.full((1, 8, 3), -30.0); sc_d6[0, 0, 0] = 30.0; sc_d6[0, 0, 2] = 2.0
        fp_vt_d3 = {"boxes": bx_n, "scores": sc_d3, "angle": an_n, "feats": [torch.zeros((1, 8, 4, 4))], "custom_anchors": anc_vt, "custom_strides": st3}
        fp_vt_d6 = {"boxes": bx_n, "scores": sc_d6, "angle": an_n, "feats": [torch.zeros((1, 8, 4, 4))], "custom_anchors": anc_vt, "custom_strides": st3}
        vt_d3_10 = float(l_full.loss(fp_vt_d3, fb_vt)[0][1].item())
        vt_d3_sc = float(l_sc.loss(fp_vt_d3, fb_vt)[0][1].item())
        vt_d6_10 = float(l_full.loss(fp_vt_d6, fb_vt)[0][1].item())
        vt_d6_sc = float(l_sc.loss(fp_vt_d6, fb_vt)[0][1].item())
        vt_d6_fx = float(l_soft.loss(fp_vt_d6, fb_vt)[0][1].item())
        t_d6_sc = float(l_sc.loss(fp_vt_d6, fb_t)[0][1].item())
        assert abs(vt_d3_sc - 0.5 * vt_d3_10) < 1e-5, (vt_d3_sc, vt_d3_10)
        assert abs(vt_d6_sc - vt_d6_10) < 1e-6 and abs(vt_d6_fx - 0.5 * vt_d6_10) < 1e-5, (vt_d6_sc, vt_d6_fx, vt_d6_10)
        assert abs(t_d6_sc - 0.5 * vt_d6_10) < 1e-5, (t_d6_sc, vt_d6_10)

        # 6. Decoupled clipping invariance: scaling o2o grads by 1000x leaves clipped shared_params grads bit-exact
        from q1_step2_modules import _MockBaseOBB26
        m_clip_a = nn.ModuleDict({"trunk": nn.Conv2d(3, 64, 1), "head": ScaleConditionedOGCOBB26(_MockBaseOBB26(nc=8, c3=64))})
        m_clip_b = copy.deepcopy(m_clip_a)
        sh_a, o2o_a = split_step2_shared_vs_o2o_params(m_clip_a)
        sh_b, o2o_b = split_step2_shared_vs_o2o_params(m_clip_b)
        assert len(sh_a) > 0 and len(o2o_a) > 0
        torch.manual_seed(7)
        for pa, pb in zip(sh_a, sh_b):
            g = torch.randn_like(pa) * 5.0
            pa.grad = g.clone()
            pb.grad = g.clone()
        for pa, pb in zip(o2o_a, o2o_b):
            g = torch.randn_like(pa) * 0.2
            pa.grad = g.clone()
            pb.grad = (g * 1000.0).clone()
        clip_step2_decoupled_grad_norm_(m_clip_a, max_norm=10.0)
        clip_step2_decoupled_grad_norm_(m_clip_b, max_norm=10.0)
        assert all(torch.equal(pa.grad, pb.grad) for pa, pb in zip(sh_a, sh_b)), "Decoupled clipping leaked o2o grad scaling into shared trunk!"

        # 7. G1/G2 hardware provenance & GPU guard verifier checks
        for iso_arm in ("C0_Iso", "OGC_O2O_Iso"):
            sp_iso = get_step2_spec(iso_arm)
            assert sp_iso["iso_trunk"] is True and sp_iso["near_neg_weight"] == 1.0, (iso_arm, sp_iso)
        hw_cpu = collect_hardware_provenance()
        assert {"gpu_name", "gpu_vram_gb", "torch_version", "cuda_version", "cudnn_version", "ultralytics_version"}.issubset(hw_cpu.keys())
        validate_gpu_name_guard("Tesla T4", "T4")
        for bad_gpu in ("NVIDIA L4", None):
            raised = False
            try:
                validate_gpu_name_guard(bad_gpu, "T4")
            except RuntimeError:
                raised = True
            assert raised, f"validate_gpu_name_guard failed to reject {bad_gpu!r} for 'T4'"
    finally:
        for k, prev in saved_mods2.items():
            if prev is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = prev

    print(f"STAGE4_STEP2_TRAIN SELF-TEST PASSED: specs({len(ALL_STEP2_ARMS)}), split_target_large_ignored, router_recall_hit_and_miss, loss_contract_cpu, nearsoft_ok, scalens_ok, decoupled_clip_bit_exact")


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
    p.add_argument("--require-gpu-substr", default="")
    p.add_argument("--bench-latency", action="store_true")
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
    hw = collect_hardware_provenance()
    validate_gpu_name_guard(hw["gpu_name"], a.require_gpu_substr)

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
    recipe.update(spec.get("recipe_overrides", {}))

    diag_state = {
        "batches": 0,
        "o2o_pos": 0,
        "o2o_p2_pos": 0,
        "router_batches": 0,
        "router_rec_sum": 0.0,
        "split_loss_sum": 0.0,
        "clip_steps": 0,
        "clip_sh_sum": 0.0,
        "clip_o2o_sum": 0.0,
    }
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

    from ultralytics import YOLO

    coco_src_shared = YOLO("yolo26n.pt")

    class Step2OBBTrainer(OBBTrainer):
        def get_model(self, cfg=None, weights=None, verbose=True):
            seed_everything_before_init(a.seed)
            model = super().get_model(cfg=cfg, weights=None, verbose=verbose)
            model.load(coco_src_shared.model)
            bb_pre = hash_backbone_0_to_10(model)
            if spec.get("iso_trunk", False):
                rng_devs = [0] if torch.cuda.is_available() else []
                with torch.random.fork_rng(devices=rng_devs):
                    attach_step2_architecture(model, a.arm, spec)
                    cost = measure_model_cost(model, imgsz=spec["imgsz"])
            else:
                attach_step2_architecture(model, a.arm, spec)
                cost = measure_model_cost(model, imgsz=spec["imgsz"])
            bb_post = hash_backbone_0_to_10(model)
            assert bb_pre == bb_post, f"Backbone[0..10] init mismatch after attach on {a.arm}!"
            runtime_checks["backbone_0_10_pre_sha256"] = bb_pre
            runtime_checks["backbone_0_10_post_sha256"] = bb_post
            runtime_checks.update(cost)
            return model

        def optimizer_step(self):
            if not spec.get("iso_trunk", False):
                return super().optimizer_step()
            self.scaler.unscale_(self.optimizer)
            sh_n, o2o_n = clip_step2_decoupled_grad_norm_(self.model, max_norm=10.0)
            diag_state["clip_steps"] += 1
            diag_state["clip_sh_sum"] += sh_n
            diag_state["clip_o2o_sum"] += o2o_n
            self.scaler.step(self.optimizer)
            self.scaler.update()
            self.optimizer.zero_grad()
            if self.ema:
                self.ema.update(self.model)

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
        nb = diag_state["batches"]
        rb = max(diag_state["router_batches"], 1)
        n_pos = diag_state["o2o_pos"]
        cs = diag_state["clip_steps"]
        rec = {
            "epoch": ep,
            "mean_o2o_pos": round(n_pos / nb, 3) if nb > 0 else None,
            "frac_p2_o2o_pos": round(diag_state["o2o_p2_pos"] / max(n_pos, 1), 4) if nb > 0 else None,
            "router_gt_recall_train": round(diag_state["router_rec_sum"] / rb, 4) if diag_state["router_batches"] else None,
            "mean_split_loss": round(diag_state.get("split_loss_sum", 0.0) / rb, 5) if diag_state["router_batches"] else None,
            "mean_clip_sh": round(diag_state["clip_sh_sum"] / cs, 4) if cs > 0 else None,
            "mean_clip_o2o": round(diag_state["clip_o2o_sum"] / cs, 4) if cs > 0 else None,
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
        hardware=hw,
        test_access=False,
    )
    protocol_hash = hashlib.sha256(json.dumps(meta, indent=2, sort_keys=True, default=str).encode("utf-8")).hexdigest()
    meta["protocol_sha256"] = protocol_hash
    (out_dir / "protocol.json").write_text(json.dumps(meta, indent=2, sort_keys=True, default=str), encoding="utf-8")

    ca.apply_arm("A2")
    restore_sel = install_step2_assigner_patch()
    restore_crit = install_step2_criterion_patch(
        Step2E2ELoss,
        spec["lambda_split"],
        diag_state,
        near_neg_weight=float(spec.get("near_neg_weight", 1.0)),
        near_soft_mode=str(spec.get("near_soft_mode", "fixed16")),
    )
    trainer = Step2OBBTrainer(overrides=recipe)
    trainer.add_callback("on_train_start", on_train_start)
    trainer.add_callback("on_train_epoch_end", on_ep_end)
    t0 = time.monotonic()
    try:
        trainer.train()
        train_sec = time.monotonic() - t0
    finally:
        restore_crit()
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
        hardware=hw,
        train_seconds=round(train_sec, 1),
        eval_timings=None,
        eval_val=None,
        latency_ms=None,
    )
    (out_dir / "completion.json").write_text(json.dumps(comp, indent=2), encoding="utf-8")

    eval_res, eval_timings = eval_val_step2(
        last_pt, Path(a.val_images), Path(a.val_labels), out_dir, eval_imgsz=spec["imgsz"]
    )
    lat_res = None
    if a.bench_latency:
        import aitodr_data as ad

        xv = ad.xview_stems()
        lat_res = benchmark_latency_step2(
            last_pt, Path(a.val_images), eval_imgsz=spec["imgsz"], exclude_stems=(xv["trainval"] | xv["test"])
        )
    comp["eval_timings"] = eval_timings
    comp["eval_val"] = eval_res
    comp["latency_ms"] = lat_res
    comp["eval_complete"] = True
    comp["complete"] = bool(comp["train_complete"] and comp["eval_complete"])
    (out_dir / "completion.json").write_text(json.dumps(comp, indent=2), encoding="utf-8")
    print(f"STEP2_ARM_DONE {a.arm} s{a.seed} ep={completed_epochs['n']}:", json.dumps(eval_res), flush=True)


if __name__ == "__main__":
    main()
