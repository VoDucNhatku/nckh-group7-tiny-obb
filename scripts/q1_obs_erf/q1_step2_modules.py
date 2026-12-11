"""Architectural Step-2 Modules for NMS-Free Tiny OBB (`SRO2O` + Matched Controls).

All nn.Module classes live in this importable module (never `__main__`) so PyTorch
checkpoint serialization (`torch.save` / `YOLO(weights)`) unpickles cleanly during
both training and external evaluation.

Includes:
  1. `points_in_rboxes_3d_safe`: bit-identical extension of `c11x_assign.points_in_rboxes`
     supporting both shared `(N, 2)` and per-image `(B, N, 2)` anchor grids.
  2. `P2FeatOBB26`: P2 -> P3 PixelUnshuffle residual enrichment with unchanged P3-P5 anchors (13,125).
  3. `DenseP2OBB26`: Full dense 4-scale (P2-P5) OBB26 head (53,125 anchors), cloning initialized
     P3-P5 head towers from `base_head` for matched-init comparison.
  4. `SplitRoutedOBB26` (`SRO2O`): Lightweight P2 stem + decoupled P3 split-presence router
     + exact 4x4->2x2 sparse patch gather + detached sparse stride-4 o2o head, merged into
     cross-level {P2_sparse, P3, P4, P5} NMS-free one-to-one competition.
"""

from __future__ import annotations

import copy
import math
import pickle
from typing import Any, Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from ultralytics.nn.modules.head import Detect as _UltraDetect
except ImportError:
    _UltraDetect = nn.Module


def _xywhr_to_corners_cpu_or_gpu(boxes: torch.Tensor) -> torch.Tensor:
    """Convert `(..., 5)` xywhr boxes to `(..., 4, 2)` corners without importing external helpers if missing."""
    try:
        from ultralytics.utils.ops import xywhr2xyxyxyxy

        return xywhr2xyxyxyxy(boxes)
    except Exception:
        cx, cy, w, h, r = boxes.unbind(-1)
        cos_r = torch.cos(r)
        sin_r = torch.sin(r)
        hw = w * 0.5
        hh = h * 0.5
        # Local corners: (-hw,-hh), (hw,-hh), (hw,hh), (-hw,hh)
        lx = torch.stack([-hw, hw, hw, -hw], dim=-1)
        ly = torch.stack([-hh, -hh, hh, hh], dim=-1)
        gx = cx.unsqueeze(-1) + lx * cos_r.unsqueeze(-1) - ly * sin_r.unsqueeze(-1)
        gy = cy.unsqueeze(-1) + lx * sin_r.unsqueeze(-1) + ly * cos_r.unsqueeze(-1)
        return torch.stack([gx, gy], dim=-1)


def points_in_rboxes_3d_safe(xy_centers: torch.Tensor, boxes: torch.Tensor) -> torch.Tensor:
    """Point-in-rotated-box test matching Ultralytics 8.4.174 RotatedTaskAlignedAssigner.

    Args:
        xy_centers: `(N, 2)` shared grid OR `(B, N, 2)` per-image grid (pixel coords).
        boxes: `(B, M, 5)` xywhr ground-truth boxes (pixel coords).

    Returns:
        Boolean mask of shape `(B, M, N)`.
    """
    corners = _xywhr_to_corners_cpu_or_gpu(boxes)  # (B, M, 4, 2)
    a, b, _, d = corners.split(1, dim=-2)  # each (B, M, 1, 2)
    ab = b - a
    ad = d - a
    if xy_centers.ndim == 2:
        # (N, 2) -> broadcast against (B, M, 1)
        cx = xy_centers[:, 0].view(1, 1, -1)
        cy = xy_centers[:, 1].view(1, 1, -1)
    elif xy_centers.ndim == 3:
        # (B, N, 2) -> (B, 1, N)
        cx = xy_centers[:, None, :, 0]
        cy = xy_centers[:, None, :, 1]
    else:
        raise ValueError(f"Expected xy_centers ndim 2 or 3, got {xy_centers.shape}")

    apx = cx - a[..., 0]
    apy = cy - a[..., 1]
    norm_ab = (ab * ab).sum(dim=-1)
    norm_ad = (ad * ad).sum(dim=-1)
    ap_dot_ab = apx * ab[..., 0] + apy * ab[..., 1]
    ap_dot_ad = apx * ad[..., 0] + apy * ad[..., 1]
    return (ap_dot_ab >= 0) & (ap_dot_ab <= norm_ab) & (ap_dot_ad >= 0) & (ap_dot_ad <= norm_ad)


def decode_obb_dist_fallback(pred_dist: torch.Tensor, pred_ang: torch.Tensor, anchors: torch.Tensor) -> torch.Tensor:
    """Decode `(B, A, 4)` ltrb distances, `(B, A, 1)` angles, `(A, 2)` or `(B, A, 2)` anchors -> `(B, A, 4)` xywh (grid units)."""
    try:
        from ultralytics.utils.tal import dist2rbox

        if anchors.ndim == 2:
            return dist2rbox(pred_dist, pred_ang, anchors, dim=-1)
        # dist2rbox expects anchor_points to broadcast cleanly with (B, A, 2)
        return dist2rbox(pred_dist, pred_ang, anchors, dim=-1)
    except Exception:
        lt, rb = pred_dist.chunk(2, dim=-1)
        x1y1 = (rb - lt) * 0.5
        cos_t = torch.cos(pred_ang)
        sin_t = torch.sin(pred_ang)
        dx = x1y1[..., :1] * cos_t - x1y1[..., 1:2] * sin_t
        dy = x1y1[..., :1] * sin_t + x1y1[..., 1:2] * cos_t
        xy = anchors + torch.cat([dx, dy], dim=-1)
        wh = lt + rb
        return torch.cat([xy, wh], dim=-1)


def _conv_bn_silu(c_in: int, c_out: int, k: int = 3, s: int = 1, p: int = 1) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, kernel_size=k, stride=s, padding=p, bias=False),
        nn.BatchNorm2d(c_out),
        nn.SiLU(inplace=True),
    )


def _make_obb_single_branch_output(
    branch_dict: Dict[str, Any],
    base_head: nn.Module,
    end2end: bool,
    nc: int,
    max_det: int,
    export: bool = False,
) -> Union[torch.Tensor, Tuple[torch.Tensor, Dict[str, Any]]]:
    """Decode a single Step-2 prediction branch for eval/predict identically to Ultralytics OBB26."""
    anchors = branch_dict["custom_anchors"]  # (B, N_tot, 2)
    strides = branch_dict["custom_strides"]  # (N_tot, 1)

    p_box = branch_dict["boxes"].permute(0, 2, 1)  # (B, N_tot, 4)
    p_ang = branch_dict["angle"].permute(0, 2, 1)  # (B, N_tot, 1)
    p_cls = branch_dict["scores"].sigmoid()  # (B, nc, N_tot)

    xywh_grid = decode_obb_dist_fallback(p_box, p_ang, anchors)  # (B, N_tot, 4)
    xywh_px = (xywh_grid * strides.view(1, -1, 1)).permute(0, 2, 1)  # (B, 4, N_tot)
    ang_ch = branch_dict["angle"]  # (B, 1, N_tot)
    decoded = torch.cat([xywh_px, p_cls, ang_ch], dim=1)  # (B, 4 + nc + 1, N_tot)

    if end2end:
        if hasattr(base_head, "postprocess"):
            y = base_head.postprocess(decoded.permute(0, 2, 1).contiguous())
        else:
            # Exact fallback top-k matching Detect.postprocess / Detect.get_topk_index -> (B, k, 7)
            b_sz, _, n_anc = decoded.shape
            k = min(max_det, n_anc)
            sc_m = p_cls.permute(0, 2, 1)  # (B, N_tot, nc)
            b_idx = torch.arange(b_sz, device=decoded.device)[:, None]
            if getattr(base_head, "agnostic_nms", False):
                cls_conf, cls_id = sc_m.max(dim=-1)
                top_conf, anc_idx = torch.topk(cls_conf, k=k, dim=1)
                top_cls = cls_id[b_idx, anc_idx].to(decoded.dtype).unsqueeze(-1)
            else:
                top_conf, flat_idx = torch.topk(sc_m.flatten(1), k=k, dim=1)
                top_cls = (flat_idx % nc).to(decoded.dtype).unsqueeze(-1)
                anc_idx = torch.div(flat_idx, nc, rounding_mode="floor")
            top_xywh = xywh_px.permute(0, 2, 1)[b_idx, anc_idx]
            top_ang = ang_ch.permute(0, 2, 1)[b_idx, anc_idx]
            y = torch.cat([top_xywh, top_conf.unsqueeze(-1), top_cls, top_ang], dim=-1)
        return y if export else (y, branch_dict)
    return decoded if export else (decoded, branch_dict)


def _concat_branch_dicts(sparse_d: Dict[str, torch.Tensor], p35_d: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """Concatenate sparse stride-4 tokens BEFORE P3-P5 anchor dimension."""
    return {
        "boxes": torch.cat([sparse_d["boxes"], p35_d["boxes"]], dim=2),
        "scores": torch.cat([sparse_d["scores"], p35_d["scores"]], dim=2),
        "angle": torch.cat([sparse_d["angle"], p35_d["angle"]], dim=2),
        "feats": p35_d["feats"],
        "custom_anchors": torch.cat([sparse_d["anchors"], p35_d["anchors"]], dim=1),
        "custom_strides": torch.cat([sparse_d["strides"], p35_d["strides"]], dim=0),
    }


def _compute_p35_anchors_and_strides(feats_3: List[torch.Tensor], stride_3: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    pts_list, str_list = [], []
    for f, s in zip(feats_3, stride_3.tolist()):
        h, w = int(f.shape[2]), int(f.shape[3])
        sy = torch.arange(h, device=f.device, dtype=f.dtype) + 0.5
        sx = torch.arange(w, device=f.device, dtype=f.dtype) + 0.5
        gy, gx = torch.meshgrid(sy, sx, indexing="ij")
        pts_list.append(torch.stack([gx, gy], dim=-1).reshape(-1, 2))
        str_list.append(torch.full((h * w, 1), float(s), device=f.device, dtype=f.dtype))
    return torch.cat(pts_list, dim=0), torch.cat(str_list, dim=0)


class P2FeatOBB26(_UltraDetect):
    """P2->P3 PixelUnshuffle residual enrichment with unchanged P3-P5 anchors (13,125).

    Expects inputs `[b_p2, f_p3, f_p4, f_p5]` from layers `[2, 16, 19, 22]`.
    """

    def __init__(self, base_head: nn.Module, c_p2: int, c_p3: int):
        nn.Module.__init__(self)
        self.base_head = base_head
        self.proj = nn.Sequential(
            _conv_bn_silu(4 * c_p2, c_p3, k=1, s=1, p=0),
            nn.Conv2d(c_p3, c_p3, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(c_p3),
        )
        self.gamma = nn.Parameter(torch.tensor(0.1))
        self.stride = base_head.stride
        self.nc = int(base_head.nc)
        self.no = int(base_head.no)
        self.nl = int(base_head.nl)
        self.reg_max = int(getattr(base_head, "reg_max", 1))
        self.cv2 = None
        self.cv3 = ()
        self.one2one_cv3 = ()
        self.anchors = torch.empty(0)
        self.strides = torch.empty(0)
        self.f = [2, 16, 19, 22]
        self.i = int(getattr(base_head, "i", 23))
        self.type = getattr(base_head, "type", "P2FeatOBB26")

    def _apply(self, fn):
        nn.Module._apply(self, fn)
        if isinstance(getattr(self.base_head, "stride", None), torch.Tensor):
            self.base_head.stride = fn(self.base_head.stride)
            self.stride = self.base_head.stride
        if hasattr(self.base_head, "anchors") and isinstance(self.base_head.anchors, torch.Tensor):
            self.base_head.anchors = fn(self.base_head.anchors)
            self.anchors = self.base_head.anchors
        if hasattr(self.base_head, "strides") and isinstance(self.base_head.strides, torch.Tensor):
            self.base_head.strides = fn(self.base_head.strides)
            self.strides = self.base_head.strides
        return self

    @property
    def one2one_cv2(self):
        return getattr(self.base_head, "one2one_cv2", None)

    @property
    def end2end(self) -> bool:
        return bool(getattr(self.base_head, "end2end", False))

    @end2end.setter
    def end2end(self, v: bool):
        self.base_head.end2end = v

    @property
    def max_det(self) -> int:
        return int(getattr(self.base_head, "max_det", 300))

    @max_det.setter
    def max_det(self, v: int):
        self.base_head.max_det = v

    @property
    def names(self):
        return getattr(self.base_head, "names", None)

    @names.setter
    def names(self, v):
        self.base_head.names = v

    @property
    def agnostic_nms(self) -> bool:
        return bool(getattr(self.base_head, "agnostic_nms", False))

    @agnostic_nms.setter
    def agnostic_nms(self, v: bool):
        self.base_head.agnostic_nms = v

    @property
    def export(self) -> bool:
        return bool(getattr(self.base_head, "export", False))

    @export.setter
    def export(self, v: bool):
        self.base_head.export = v

    @property
    def format(self):
        return getattr(self.base_head, "format", None)

    @format.setter
    def format(self, v):
        self.base_head.format = v

    @property
    def dynamic(self) -> bool:
        return bool(getattr(self.base_head, "dynamic", False))

    @dynamic.setter
    def dynamic(self, v: bool):
        self.base_head.dynamic = v

    def fuse(self):
        return self

    def forward(self, x: List[torch.Tensor]):
        b_p2, f_p3, f_p4, f_p5 = x[0], x[1], x[2], x[3]
        p2_down = F.pixel_unshuffle(b_p2, 2)
        f_p3_enh = f_p3 + self.gamma * self.proj(p2_down)
        return self.base_head([f_p3_enh, f_p4, f_p5])


class DenseP2OBB26(_UltraDetect):
    """Dense 4-scale (P2/4, P3/8, P4/16, P5/32) OBB26 wrapper cloning P3-P5 weights from `base_head`."""

    def __init__(self, base_head_4: nn.Module, c_p2: int, c_p3: int):
        nn.Module.__init__(self)
        self.head4 = base_head_4
        self.lat_p3 = _conv_bn_silu(c_p3, c_p3, k=1, s=1, p=0)
        self.lat_p2 = _conv_bn_silu(c_p2, c_p3, k=1, s=1, p=0)
        self.fuse_p2 = nn.Sequential(
            _conv_bn_silu(2 * c_p3, c_p3, k=3, s=1, p=1),
            _conv_bn_silu(c_p3, c_p3, k=3, s=1, p=1),
        )
        self.stride = base_head_4.stride
        self.nc = int(base_head_4.nc)
        self.no = int(base_head_4.no)
        self.nl = int(base_head_4.nl)
        self.reg_max = int(getattr(base_head_4, "reg_max", 1))
        self.cv2 = None
        self.cv3 = ()
        self.one2one_cv3 = ()
        self.anchors = torch.empty(0)
        self.strides = torch.empty(0)
        self.f = [2, 16, 19, 22]
        self.i = int(getattr(base_head_4, "i", 23))
        self.type = getattr(base_head_4, "type", "DenseP2OBB26")

    def _apply(self, fn):
        nn.Module._apply(self, fn)
        if isinstance(getattr(self.head4, "stride", None), torch.Tensor):
            self.head4.stride = fn(self.head4.stride)
            self.stride = self.head4.stride
        if hasattr(self.head4, "anchors") and isinstance(self.head4.anchors, torch.Tensor):
            self.head4.anchors = fn(self.head4.anchors)
            self.anchors = self.head4.anchors
        if hasattr(self.head4, "strides") and isinstance(self.head4.strides, torch.Tensor):
            self.head4.strides = fn(self.head4.strides)
            self.strides = self.head4.strides
        return self

    @property
    def one2one_cv2(self):
        return getattr(self.head4, "one2one_cv2", None)

    @property
    def end2end(self) -> bool:
        return bool(getattr(self.head4, "end2end", False))

    @end2end.setter
    def end2end(self, v: bool):
        self.head4.end2end = v

    @property
    def max_det(self) -> int:
        return int(getattr(self.head4, "max_det", 300))

    @max_det.setter
    def max_det(self, v: int):
        self.head4.max_det = v

    @property
    def names(self):
        return getattr(self.head4, "names", None)

    @names.setter
    def names(self, v):
        self.head4.names = v

    @property
    def agnostic_nms(self) -> bool:
        return bool(getattr(self.head4, "agnostic_nms", False))

    @agnostic_nms.setter
    def agnostic_nms(self, v: bool):
        self.head4.agnostic_nms = v

    @property
    def export(self) -> bool:
        return bool(getattr(self.head4, "export", False))

    @export.setter
    def export(self, v: bool):
        self.head4.export = v

    @property
    def format(self):
        return getattr(self.head4, "format", None)

    @format.setter
    def format(self, v):
        self.head4.format = v

    @property
    def dynamic(self) -> bool:
        return bool(getattr(self.head4, "dynamic", False))

    @dynamic.setter
    def dynamic(self, v: bool):
        self.head4.dynamic = v

    def fuse(self):
        return self

    def forward(self, x: List[torch.Tensor]):
        b_p2, f_p3, f_p4, f_p5 = x[0], x[1], x[2], x[3]
        up_p3 = F.interpolate(self.lat_p3(f_p3), size=b_p2.shape[2:], mode="nearest")
        f_p2 = self.fuse_p2(torch.cat([self.lat_p2(b_p2), up_p3], dim=1))
        return self.head4([f_p2, f_p3, f_p4, f_p5])


def clone_obb26_to_4scale(base_head_3: nn.Module, c_p3: int) -> nn.Module:
    """Create a 4-scale OBB26 with stride [4,8,16,32] copying initialized P3-P5 towers."""
    head4 = copy.deepcopy(base_head_3)
    nc = int(base_head_3.nc)
    # Build scale-0 (P2/4) tower cleanly from scale-1 (P3/8) tower when channel widths match
    # Scale-1 expects c_p3 channels, which DenseP2OBB26 outputs for f_p2!
    for attr in ("cv2", "cv3", "cv4", "one2one_cv2", "one2one_cv3", "one2one_cv4"):
        ml = getattr(head4, attr, None)
        if isinstance(ml, nn.ModuleList) and len(ml) == 3:
            p2_mod = copy.deepcopy(ml[0])
            # Re-init P2 head leaf biases properly for stride 4
            for sub in p2_mod.modules():
                if isinstance(sub, nn.Conv2d) and sub.bias is not None:
                    if attr.endswith("cv2"):
                        sub.bias.data.fill_(2.0)
                    elif attr.endswith("cv3"):
                        sub.bias.data.fill_(math.log(5.0 / max(nc, 1) / (640.0 / 4.0) ** 2))
                    elif attr.endswith("cv4"):
                        sub.bias.data.zero_()
            head4.__setattr__(attr, nn.ModuleList([p2_mod, ml[0], ml[1], ml[2]]))
    head4.nl = 4
    s0 = float(base_head_3.stride[0].item())
    head4.stride = torch.cat([torch.tensor([s0 * 0.5], dtype=base_head_3.stride.dtype, device=base_head_3.stride.device), base_head_3.stride])
    return head4


class _SparseBranchTower(nn.Module):
    """Lightweight Conv-BN-SiLU + 1x1 predictors on gathered 2x2 stride-4 sub-cells."""

    def __init__(self, c_in: int, nc: int):
        super().__init__()
        self.stem_box = _conv_bn_silu(c_in, c_in, k=1, s=1, p=0)
        self.pred_box = nn.Conv2d(c_in, 4, kernel_size=1, bias=True)
        self.pred_box.bias.data.fill_(2.0)

        self.stem_cls = _conv_bn_silu(c_in, c_in, k=1, s=1, p=0)
        self.pred_cls = nn.Conv2d(c_in, nc, kernel_size=1, bias=True)
        self.pred_cls.bias.data.fill_(math.log(5.0 / max(nc, 1) / (640.0 / 4.0) ** 2))

        self.stem_ang = _conv_bn_silu(c_in, max(c_in // 2, 16), k=1, s=1, p=0)
        self.pred_ang = nn.Conv2d(max(c_in // 2, 16), 1, kernel_size=1, bias=True)
        self.pred_ang.bias.data.zero_()

    def forward(self, feat_2x2: torch.Tensor, batch_sz: int, k_sel: int) -> Dict[str, torch.Tensor]:
        b = batch_sz
        n_tok = 4 * k_sel
        bx = self.pred_box(self.stem_box(feat_2x2)).contiguous().view(b, k_sel, 4, 4).permute(0, 2, 1, 3).reshape(b, 4, n_tok)
        sc = self.pred_cls(self.stem_cls(feat_2x2)).contiguous().view(b, k_sel, -1, 4).permute(0, 2, 1, 3).reshape(b, -1, n_tok)
        an = self.pred_ang(self.stem_ang(feat_2x2)).contiguous().view(b, k_sel, 1, 4).permute(0, 2, 1, 3).reshape(b, 1, n_tok)
        return {"boxes": bx, "scores": sc, "angle": an}


class SplitRoutedOBB26(_UltraDetect):
    """Split-Routed Sparse Stride-4 One-to-One OBB Head (`SRO2O`).

    Architecture:
      1. Lightweight stride-4 P2 stem merging `b_p2` and `2x` upsampled `f_p3` into `c_stem=32` ch.
      2. Decoupled P3 Split-Presence Router predicting logits `z_split` `(B, 1, H_p3, W_p3)`, selecting
         top-K parent cells `idx_k` `(B, K)`.
      3. Pure-tensor 4x4 patch gather on padded `f_p2_stem` -> valid 3x3 Conv2d (`padding=0`) -> exact
         2x2 stride-4 child features (`feat_2x2`). (Mathematically bit-identical to full dense 3x3 conv
         when `K = H_p3 * W_p3`!).
      4. `o2m` sparse stride-4 head sees live `feat_2x2`; `o2o` sparse stride-4 head sees
         **`feat_2x2.detach()`** (preserving the Ultralytics detached-feature invariant!).
      5. Merges sparse `4*K` stride-4 tokens with standard `P3-P5` tokens for joint cross-scale
         `one2one` competition (`N_tot = 4*K + N_P35`).
    """

    def __init__(self, base_head: nn.Module, c_p2: int, c_p3: int, c_stem: int = 32, top_k_parents: int = 768):
        nn.Module.__init__(self)
        self.base_head = base_head
        self.c_stem = int(c_stem)
        self.top_k_parents = int(top_k_parents)
        self.nc = int(base_head.nc)
        self.no = int(base_head.no)
        self.nl = int(base_head.nl)
        self.reg_max = int(getattr(base_head, "reg_max", 1))
        self.stride = base_head.stride
        self.cv2 = None
        self.cv3 = ()
        self.one2one_cv3 = ()
        self.anchors = torch.empty(0)
        self.strides = torch.empty(0)
        self.f = [2, 16, 19, 22]
        self.i = int(getattr(base_head, "i", 23))
        self.type = getattr(base_head, "type", "SplitRoutedOBB26")

        # 1. P2 lightweight fusion stem -> (B, c_stem, H/4, W/4)
        self.stem_p2_proj = nn.Conv2d(c_p2, c_stem, kernel_size=1, bias=False)
        self.stem_p3_proj = nn.Conv2d(c_p3, c_stem, kernel_size=1, bias=False)
        self.stem_bn = nn.BatchNorm2d(c_stem)
        self.stem_act = nn.SiLU(inplace=True)

        # 2. Decoupled P3 Split-Presence Router -> (B, 1, H/8, W/8)
        self.router = nn.Sequential(
            _conv_bn_silu(c_p3, 32, k=1, s=1, p=0),
            nn.Conv2d(32, 1, kernel_size=1, bias=True),
        )
        self.router[-1].bias.data.fill_(math.log(0.05 / 0.95))

        # 3. Sparse 4x4 -> 2x2 valid 3x3 Conv
        self.patch_conv = nn.Sequential(
            nn.Conv2d(c_stem, c_p3, kernel_size=3, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(c_p3),
            nn.SiLU(inplace=True),
        )

        # 4. Sparse stride-4 predictors (o2m live, o2o detached!)
        self.sparse_o2m = _SparseBranchTower(c_p3, self.nc)
        self.sparse_o2o = _SparseBranchTower(c_p3, self.nc)

        # Precompute fixed 4x4 patch offset grids as buffers
        oy = torch.arange(4, dtype=torch.long).view(4, 1).expand(4, 4)
        ox = torch.arange(4, dtype=torch.long).view(1, 4).expand(4, 4)
        self.register_buffer("_off_y", oy, persistent=False)
        self.register_buffer("_off_x", ox, persistent=False)

        sub_dy = torch.tensor([0.5, 0.5, 1.5, 1.5], dtype=torch.float32)
        sub_dx = torch.tensor([0.5, 1.5, 0.5, 1.5], dtype=torch.float32)
        self.register_buffer("_sub_dy", sub_dy, persistent=False)
        self.register_buffer("_sub_dx", sub_dx, persistent=False)

    def _apply(self, fn):
        nn.Module._apply(self, fn)
        if isinstance(getattr(self.base_head, "stride", None), torch.Tensor):
            self.base_head.stride = fn(self.base_head.stride)
            self.stride = self.base_head.stride
        if hasattr(self.base_head, "anchors") and isinstance(self.base_head.anchors, torch.Tensor):
            self.base_head.anchors = fn(self.base_head.anchors)
            self.anchors = self.base_head.anchors
        if hasattr(self.base_head, "strides") and isinstance(self.base_head.strides, torch.Tensor):
            self.base_head.strides = fn(self.base_head.strides)
            self.strides = self.base_head.strides
        return self

    @property
    def one2one_cv2(self):
        return getattr(self.base_head, "one2one_cv2", None)

    @property
    def end2end(self) -> bool:
        return bool(getattr(self.base_head, "end2end", False))

    @end2end.setter
    def end2end(self, v: bool):
        self.base_head.end2end = v

    @property
    def max_det(self) -> int:
        return int(getattr(self.base_head, "max_det", 300))

    @max_det.setter
    def max_det(self, v: int):
        self.base_head.max_det = v

    @property
    def names(self):
        return getattr(self.base_head, "names", None)

    @names.setter
    def names(self, v):
        self.base_head.names = v

    @property
    def agnostic_nms(self) -> bool:
        return bool(getattr(self.base_head, "agnostic_nms", False))

    @agnostic_nms.setter
    def agnostic_nms(self, v: bool):
        self.base_head.agnostic_nms = v

    @property
    def export(self) -> bool:
        return bool(getattr(self.base_head, "export", False))

    @export.setter
    def export(self, v: bool):
        self.base_head.export = v

    @property
    def format(self):
        return getattr(self.base_head, "format", None)

    @format.setter
    def format(self, v):
        self.base_head.format = v

    @property
    def dynamic(self) -> bool:
        return bool(getattr(self.base_head, "dynamic", False))

    @dynamic.setter
    def dynamic(self, v: bool):
        self.base_head.dynamic = v

    def fuse(self):
        if self.end2end:
            self.sparse_o2m = None
        else:
            self.sparse_o2o = None
        return self

    def gather_4x4_patches(self, feat_p2: torch.Tensor, iy: torch.Tensor, ix: torch.Tensor) -> torch.Tensor:
        """Gather exact 4x4 neighborhoods around (2*iy, 2*ix) from 1-px padded `feat_p2`.

        Returns `(B * K, C, 4, 4)` without any Python loops.
        """
        b, c, _, _ = feat_p2.shape
        k = iy.shape[1]
        pad = F.pad(feat_p2, (1, 1, 1, 1))
        # In padded coords, cell (2*iy + sy, 2*ix + sx) for sy,sx in {0,1} needs patch starting at (2*iy, 2*ix)
        gy = (2 * iy).unsqueeze(-1).unsqueeze(-1) + self._off_y.view(1, 1, 4, 4)  # (B, K, 4, 4)
        gx = (2 * ix).unsqueeze(-1).unsqueeze(-1) + self._off_x.view(1, 1, 4, 4)  # (B, K, 4, 4)
        gb = torch.arange(b, device=feat_p2.device, dtype=torch.long).view(b, 1, 1, 1).expand(b, k, 4, 4)
        # pad[gb, :, gy, gx] -> (B, K, 4, 4, C) -> (B*K, C, 4, 4)
        patches = pad.permute(0, 2, 3, 1)[gb, gy, gx].permute(0, 1, 4, 2, 3).reshape(b * k, c, 4, 4)
        return patches

    def forward_sparse_features_only(self, f_p2_stem: torch.Tensor, idx_k: torch.Tensor, w_p3: int) -> torch.Tensor:
        """Helper exposed for unit-testing exact patch-vs-dense 3x3 conv equivalence."""
        iy = torch.div(idx_k, w_p3, rounding_mode="floor")
        ix = idx_k % w_p3
        patches = self.gather_4x4_patches(f_p2_stem, iy, ix)
        return self.patch_conv(patches)

    def _run_base_raw(self, feats_3: List[torch.Tensor]) -> Dict[str, Any]:
        """Run wrapped OBB26 in dual-branch training dict mode cleanly."""
        bh = self.base_head
        if self.training:
            return bh(feats_3)
        was_tr = bh.training
        try:
            bh.train()
            return bh(feats_3)
        finally:
            bh.train(was_tr)

    def _forward_base_single_branch(self, feats_3: List[torch.Tensor], use_o2o: bool) -> Dict[str, torch.Tensor]:
        """Run the active P3-P5 branch cleanly even after Detect.fuse() deletes the unused branch."""
        bh = self.base_head
        if hasattr(bh, "forward_head") and hasattr(bh, "one2one") and hasattr(bh, "one2many"):
            heads = bh.one2one if use_o2o else bh.one2many
            if heads.get("box_head") is None:
                alt = bh.one2many if use_o2o else bh.one2one
                if alt.get("box_head") is None:
                    raise RuntimeError("Both one2one and one2many branches on base_head are None")
                heads = alt
            return bh.forward_head(feats_3, **heads)
        raw = self._run_base_raw(feats_3)
        return raw["one2one" if use_o2o else "one2many"]

    def forward(self, x: List[torch.Tensor]):
        b_p2, f_p3, f_p4, f_p5 = x[0], x[1], x[2], x[3]
        b, _, h3, w3 = f_p3.shape

        # 1. P2 stem & P3 split router
        up_p3 = F.interpolate(self.stem_p3_proj(f_p3), size=b_p2.shape[2:], mode="nearest")
        f_p2_stem = self.stem_act(self.stem_bn(self.stem_p2_proj(b_p2) + up_p3))

        z_split = self.router(f_p3)  # (B, 1, h3, w3)
        k_eff = min(self.top_k_parents, h3 * w3)
        _, idx_k = torch.topk(z_split.flatten(1), k=k_eff, dim=1, largest=True, sorted=True)  # (B, k_eff)

        iy = torch.div(idx_k, w3, rounding_mode="floor")  # (B, k_eff)
        ix = idx_k % w3  # (B, k_eff)
        patches = self.gather_4x4_patches(f_p2_stem, iy, ix)
        feat_2x2 = self.patch_conv(patches)  # (B*k_eff, c_p3, 2, 2)

        # Sub-cell grid coords in stride-4 units -> (B, 4*k_eff, 2)
        cx_4 = (2.0 * ix.unsqueeze(-1).to(f_p3.dtype) + self._sub_dx.view(1, 1, 4)).reshape(b, 4 * k_eff)
        cy_4 = (2.0 * iy.unsqueeze(-1).to(f_p3.dtype) + self._sub_dy.view(1, 1, 4)).reshape(b, 4 * k_eff)
        anc_sp = torch.stack([cx_4, cy_4], dim=-1)  # (B, 4*k_eff, 2)
        s0 = float(self.base_head.stride[0].item())
        str_sp = torch.full((4 * k_eff, 1), s0 * 0.5, device=f_p3.device, dtype=f_p3.dtype)

        anc_35, str_35 = _compute_p35_anchors_and_strides([f_p3, f_p4, f_p5], self.base_head.stride)
        anc_35_b = anc_35.unsqueeze(0).expand(b, -1, -1)

        is_fused_single = (
            self.sparse_o2m is None
            or self.sparse_o2o is None
            or getattr(self.base_head, "cv2", ()) is None
            or getattr(self.base_head, "one2one_cv2", ()) is None
        )

        if self.training or not is_fused_single:
            sp_o2m = self.sparse_o2m(feat_2x2, b, k_eff)
            sp_o2o = self.sparse_o2o(feat_2x2.detach() if self.training else feat_2x2, b, k_eff)
            sp_o2m["anchors"], sp_o2m["strides"] = anc_sp, str_sp
            sp_o2o["anchors"], sp_o2o["strides"] = anc_sp, str_sp

            raw_p35 = self._run_base_raw([f_p3, f_p4, f_p5])
            for br in ("one2many", "one2one"):
                raw_p35[br]["anchors"] = anc_35_b
                raw_p35[br]["strides"] = str_35

            merged = {
                "one2many": _concat_branch_dicts(sp_o2m, raw_p35["one2many"]),
                "one2one": _concat_branch_dicts(sp_o2o, raw_p35["one2one"]),
            }
            merged["one2many"]["z_split"] = z_split
            merged["one2many"]["idx_k"] = idx_k
            if self.training:
                return merged
            use_o2o = self.end2end
            act = merged["one2one" if use_o2o else "one2many"]
            is_export = bool(getattr(self, "export", False))
            out_single = _make_obb_single_branch_output(
                act,
                self.base_head,
                use_o2o,
                self.nc,
                self.max_det,
                export=is_export,
            )
            return out_single if is_export else (out_single[0], merged)

        use_o2o = self.end2end
        tower = self.sparse_o2o if use_o2o else self.sparse_o2m
        if tower is None:
            tower = self.sparse_o2o or self.sparse_o2m
        if tower is None:
            raise RuntimeError("Both sparse_o2o and sparse_o2m branches are None")
        sp = tower(feat_2x2, b, k_eff)
        sp["anchors"], sp["strides"] = anc_sp, str_sp

        p35 = self._forward_base_single_branch([f_p3, f_p4, f_p5], use_o2o=use_o2o)
        p35["anchors"], p35["strides"] = anc_35_b, str_35
        act = _concat_branch_dicts(sp, p35)
        return _make_obb_single_branch_output(
            act,
            self.base_head,
            use_o2o,
            self.nc,
            self.max_det,
            export=bool(getattr(self, "export", False)),
        )


def aligned_probiou_fp32(obb1: torch.Tensor, obb2: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    """Elementwise aligned ProbIoU in explicit FP32 for same-shape `(..., 5)` pixel [cx, cy, w, h, theta] tensors."""
    with torch.amp.autocast(device_type=obb1.device.type, enabled=False):
        b1 = obb1.float()
        b2 = obb2.float()
        x1, y1, w1, h1, r1 = b1.unbind(-1)
        x2, y2, w2, h2, r2 = b2.unbind(-1)
        w1 = w1.clamp(min=0.5)
        h1 = h1.clamp(min=0.5)
        w2 = w2.clamp(min=0.5)
        h2 = h2.clamp(min=0.5)

        v1w = (w1 * w1) / 12.0
        v1h = (h1 * h1) / 12.0
        c1, s1 = torch.cos(r1), torch.sin(r1)
        a1 = v1w * c1 * c1 + v1h * s1 * s1
        b1_c = v1w * s1 * s1 + v1h * c1 * c1
        c1_c = (v1w - v1h) * c1 * s1

        v2w = (w2 * w2) / 12.0
        v2h = (h2 * h2) / 12.0
        c2, s2 = torch.cos(r2), torch.sin(r2)
        a2 = v2w * c2 * c2 + v2h * s2 * s2
        b2_c = v2w * s2 * s2 + v2h * c2 * c2
        c2_c = (v2w - v2h) * c2 * s2

        sa = a1 + a2
        sb = b1_c + b2_c
        sc = c1_c + c2_c
        denom = sa * sb - sc * sc + eps
        dx = x1 - x2
        dy = y1 - y2
        t1 = ((sa * dy * dy + sb * dx * dx) / denom) * 0.25
        t2 = ((sc * (-dx) * dy) / denom) * 0.5
        det1 = (a1 * b1_c - c1_c * c1_c).clamp(min=0.0)
        det2 = (a2 * b2_c - c2_c * c2_c).clamp(min=0.0)
        t3 = (denom / (4.0 * torch.sqrt(det1 * det2 + eps) + eps)).clamp(min=eps).log() * 0.5
        bd = (t1 + t2 + t3).clamp(eps, 100.0)
        hd = torch.sqrt((1.0 - torch.exp(-bd) + eps).clamp(min=0.0))
        return (1.0 - hd).clamp(0.0, 1.0)


def d4_self_geom_features_fp32(box_px: torch.Tensor, anc_px: torch.Tensor, stride_val: float) -> torch.Tensor:
    """Compute OBB-swap-invariant directional self-geometry descriptor `(B, 6, H, W)` from detached `(B, H, W, 5)` pixel boxes."""
    with torch.amp.autocast(device_type=box_px.device.type, enabled=False):
        b = box_px.detach().float()
        anc = anc_px.float()
        s = max(float(stride_val), 1.0)
        dx = ((b[..., 0] - anc[..., 0]) / s).clamp(-8.0, 8.0)
        dy = ((b[..., 1] - anc[..., 1]) / s).clamp(-8.0, 8.0)
        wc = b[..., 2].clamp(min=0.5)
        hc = b[..., 3].clamp(min=0.5)
        log_area = 0.5 * torch.log((wc * hc) / (s * s))
        log_ar = torch.log(torch.maximum(wc, hc) / torch.minimum(wc, hc))
        w2, h2 = wc * wc, hc * hc
        aniso = (w2 - h2) / (w2 + h2 + 1e-6)
        ang2 = 2.0 * b[..., 4]
        q_cos = aniso * torch.cos(ang2)
        q_sin = aniso * torch.sin(ang2)
        return torch.stack([dx, dy, log_area, log_ar, q_cos, q_sin], dim=1)


def true_d4_self_geom_features_fp32(box_px: torch.Tensor, anc_px: torch.Tensor, stride_val: float) -> torch.Tensor:
    """Compute exact D_4- and OBB-swap-invariant self-geometry `(B, 6, H, W)` in FP32."""
    with torch.amp.autocast(device_type=box_px.device.type, enabled=False):
        b = box_px.detach().float()
        anc = anc_px.float()
        s = max(float(stride_val), 1.0)
        dx_px = (b[..., 0] - anc[..., 0]).clamp(-64.0, 64.0)
        dy_px = (b[..., 1] - anc[..., 1]).clamp(-64.0, 64.0)
        r_stride = torch.sqrt(dx_px * dx_px + dy_px * dy_px + 1e-8) / s

        wc = b[..., 2].clamp(min=0.5)
        hc = b[..., 3].clamp(min=0.5)
        th = b[..., 4]
        ct, st = torch.cos(th), torch.sin(th)
        u_par = (dx_px * ct + dy_px * st) / (0.5 * wc)
        u_perp = (-dx_px * st + dy_px * ct) / (0.5 * hc)
        log_mahal = 0.5 * torch.log1p(u_par * u_par + u_perp * u_perp)

        log_area = 0.5 * torch.log((wc * hc) / (s * s))
        log_ar = torch.log(torch.maximum(wc, hc) / torch.minimum(wc, hc))

        w2, h2 = wc * wc, hc * hc
        aniso = (w2 - h2) / (w2 + h2 + 1e-6)
        denom = dx_px * dx_px + dy_px * dy_px + s * s
        q_coupled = aniso * (
            (dx_px * dx_px - dy_px * dy_px) * torch.cos(2.0 * th)
            + 2.0 * dx_px * dy_px * torch.sin(2.0 * th)
        ) / denom
        q_lattice = (aniso * aniso) * torch.cos(4.0 * th)
        return torch.stack([r_stride, log_mahal, log_area, log_ar, q_coupled, q_lattice], dim=1)


def _decode_level_boxes_detached(
    base_head: nn.Module,
    box_l: torch.Tensor,
    ang_l: torch.Tensor,
    stride_val: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Decode one pyramid level's detached `(B, 4*reg_max, H, W)` & `(B, 1, H, W)` -> `(B, H, W, 5)` & `(H, W, 2)`."""
    bs, _, h, w = box_l.shape
    dev = box_l.device
    with torch.amp.autocast(device_type=dev.type, enabled=False):
        sy = torch.arange(h, device=dev, dtype=torch.float32) + 0.5
        sx = torch.arange(w, device=dev, dtype=torch.float32) + 0.5
        gy, gx = torch.meshgrid(sy, sx, indexing="ij")
        anc_grid = torch.stack([gx, gy], dim=-1).reshape(-1, 2)  # (H*W, 2)
        anc_px = (anc_grid * float(stride_val)).view(h, w, 2)

        bx_det = box_l.detach().float().reshape(bs, -1, h * w)
        dfl = getattr(base_head, "dfl", None)
        if dfl is not None and int(getattr(base_head, "reg_max", 1)) > 1:
            bx_det = dfl(bx_det)
        bx_det = bx_det[:, :4, :].permute(0, 2, 1).contiguous()  # (B, H*W, 4)
        an_det = ang_l.detach().float().reshape(bs, 1, h * w).permute(0, 2, 1).contiguous()  # (B, H*W, 1)
        xywh_grid = decode_obb_dist_fallback(bx_det, an_det, anc_grid)
        xywh_px = xywh_grid * float(stride_val)
        obb_px = torch.cat([xywh_px, an_det], dim=-1).view(bs, h, w, 5)
        return obb_px, anc_px


class _BaseThreeScaleOBB26Wrapper(_UltraDetect):
    """Shared Ultralytics OBB26 lifecycle wrapper operating on standard P3-P5 inputs."""

    def __init__(self, base_head: nn.Module):
        nn.Module.__init__(self)
        self.base_head = base_head
        self.stride = base_head.stride
        self.nc = int(base_head.nc)
        self.no = int(base_head.no)
        self.nl = int(base_head.nl)
        self.reg_max = int(getattr(base_head, "reg_max", 1))
        self.cv2 = None
        self.cv3 = ()
        self.one2one_cv3 = ()
        self.anchors = torch.empty(0)
        self.strides = torch.empty(0)
        self.f = list(getattr(base_head, "f", [16, 19, 22]))
        self.i = int(getattr(base_head, "i", 23))
        self.type = type(self).__name__

    def _apply(self, fn):
        nn.Module._apply(self, fn)
        if isinstance(getattr(self.base_head, "stride", None), torch.Tensor):
            self.base_head.stride = fn(self.base_head.stride)
            self.stride = self.base_head.stride
        if hasattr(self.base_head, "anchors") and isinstance(self.base_head.anchors, torch.Tensor):
            self.base_head.anchors = fn(self.base_head.anchors)
            self.anchors = self.base_head.anchors
        if hasattr(self.base_head, "strides") and isinstance(self.base_head.strides, torch.Tensor):
            self.base_head.strides = fn(self.base_head.strides)
            self.strides = self.base_head.strides
        return self

    @property
    def one2one_cv2(self):
        return getattr(self.base_head, "one2one_cv2", None)

    @property
    def end2end(self) -> bool:
        return bool(getattr(self.base_head, "end2end", False))

    @end2end.setter
    def end2end(self, v: bool):
        self.base_head.end2end = v

    @property
    def max_det(self) -> int:
        return int(getattr(self.base_head, "max_det", 300))

    @max_det.setter
    def max_det(self, v: int):
        self.base_head.max_det = v

    @property
    def names(self):
        return getattr(self.base_head, "names", None)

    @names.setter
    def names(self, v):
        self.base_head.names = v

    @property
    def agnostic_nms(self) -> bool:
        return bool(getattr(self.base_head, "agnostic_nms", False))

    @agnostic_nms.setter
    def agnostic_nms(self, v: bool):
        self.base_head.agnostic_nms = v

    @property
    def export(self) -> bool:
        return bool(getattr(self.base_head, "export", False))

    @export.setter
    def export(self, v: bool):
        self.base_head.export = v

    @property
    def format(self):
        return getattr(self.base_head, "format", None)

    @format.setter
    def format(self, v):
        self.base_head.format = v

    @property
    def dynamic(self) -> bool:
        return bool(getattr(self.base_head, "dynamic", False))

    @dynamic.setter
    def dynamic(self, v: bool):
        self.base_head.dynamic = v

    def fuse(self):
        return self

    def _refine_one2one(self, o2o: Dict[str, Any], feats: List[torch.Tensor]) -> Dict[str, Any]:
        raise NotImplementedError

    def forward(self, x: List[torch.Tensor]):
        has_o2m = getattr(self.base_head, "cv2", None) is not None
        has_o2o = getattr(self.base_head, "one2one_cv2", None) is not None

        preds_o2m = self.base_head.forward_head(x, **self.base_head.one2many) if has_o2m else None
        preds_o2o = None
        if has_o2o:
            x_det = [xi.detach() for xi in x] if self.training else x
            preds_o2o = self._refine_one2one(self.base_head.forward_head(x_det, **self.base_head.one2one), x_det)

        if preds_o2m is not None and preds_o2o is not None:
            preds: Dict[str, Any] = {"one2many": preds_o2m, "one2one": preds_o2o}
        elif preds_o2o is not None:
            preds = preds_o2o
        elif preds_o2m is not None:
            preds = preds_o2m
        else:
            raise RuntimeError("Both one2many and one2one branches are None")

        if self.training:
            return preds
        act = preds["one2one" if self.end2end else "one2many"] if "one2one" in preds else preds
        y = self.base_head._inference(act)
        if self.end2end:
            y = self.base_head.postprocess(y.permute(0, 2, 1))
        return y if self.export else (y, preds)


class DeFCN3DMFOBB26(_BaseThreeScaleOBB26Wrapper):
    """DeFCN-style isotropic 3D Max Filtering prior-art baseline on OBB26's detached one2one branch."""

    def __init__(self, base_head: nn.Module):
        super().__init__(base_head)
        c2 = 2 * self.nc
        gn_groups = math.gcd(c2, 4) or 1
        self.refiners = nn.ModuleList()
        for _ in range(self.nl):
            last = nn.Conv2d(c2, self.nc, kernel_size=1, bias=True)
            nn.init.zeros_(last.weight)
            nn.init.zeros_(last.bias)
            self.refiners.append(
                nn.Sequential(
                    nn.Conv2d(c2, c2, kernel_size=3, stride=1, padding=1, bias=False),
                    nn.GroupNorm(gn_groups, c2),
                    nn.SiLU(inplace=True),
                    last,
                )
            )

    def _refine_one2one(self, o2o: Dict[str, Any], feats: List[torch.Tensor]) -> Dict[str, Any]:
        bs = feats[0].shape[0]
        sizes = [(int(f.shape[2]), int(f.shape[3])) for f in feats]
        counts = [h * w for h, w in sizes]
        z_chunks = o2o["scores"].split(counts, dim=2)
        z_maps = [zc.view(bs, self.nc, h, w) for zc, (h, w) in zip(z_chunks, sizes)]

        out_scores = []
        for i, z_i in enumerate(z_maps):
            h, w = sizes[i]
            m_3d = torch.maximum(z_i, F.max_pool2d(z_i, kernel_size=3, stride=1, padding=1))
            if i + 1 < len(z_maps):
                m_up = F.interpolate(z_maps[i + 1], size=(h, w), mode="nearest")
                m_3d = torch.maximum(m_3d, m_up)
            if i > 0:
                zf = z_maps[i - 1]
                if zf.shape[2] == 2 * h and zf.shape[3] == 2 * w:
                    m_dn = F.max_pool2d(zf, kernel_size=2, stride=2)
                else:
                    m_dn = F.adaptive_max_pool2d(zf, (h, w))
                m_3d = torch.maximum(m_3d, m_dn)
            delta = self.refiners[i](torch.cat([z_i, m_3d - z_i], dim=1))
            out_scores.append((z_i + delta).reshape(bs, self.nc, h * w))

        refined = dict(o2o)
        refined["scores"] = torch.cat(out_scores, dim=2)
        return refined


class OGCOBB26(_BaseThreeScaleOBB26Wrapper):
    """Oriented-Geometry-Conditioned 3D Competition (OGC-O2O) on OBB26's detached one2one branch."""

    def __init__(self, base_head: nn.Module, init_alpha: float = 0.15):
        super().__init__(base_head)
        # D_4 self-geometry residual: 6 -> 16 -> nc (zero-init final layer)
        geom_out = nn.Conv2d(16, self.nc, kernel_size=1, bias=True)
        nn.init.zeros_(geom_out.weight)
        nn.init.zeros_(geom_out.bias)
        self.geom_mlp = nn.Sequential(
            nn.Conv2d(6, 16, kernel_size=1, bias=True),
            nn.SiLU(inplace=True),
            geom_out,
        )
        # Shared per-class competition modulator over [p_self, M_dom, M_peer] -> scalar delta_logit
        comp_out = nn.Conv2d(16, 1, kernel_size=1, bias=True)
        nn.init.zeros_(comp_out.weight)
        nn.init.zeros_(comp_out.bias)
        self.comp_mlp = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=1, bias=True),
            nn.SiLU(inplace=True),
            comp_out,
        )
        # Positive twin-inhibition coefficient softplus(alpha_raw) ~ init_alpha
        init_raw = math.log(math.expm1(max(float(init_alpha), 1e-3)))
        self.alpha_raw = nn.Parameter(torch.tensor(init_raw, dtype=torch.float32))

    @staticmethod
    def _gather_nbrs(
        z_maps: List[torch.Tensor],
        box_maps: List[torch.Tensor],
        lvl: int,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Collect 8 boundary-masked intra-scale + 1-2 cross-scale neighbor logits, boxes & valid masks."""
        z_u = z_maps[lvl]
        b_u = box_maps[lvl]
        bs, c, h, w = z_u.shape
        dev = z_u.device

        z_zp = F.pad(z_u, (1, 1, 1, 1))
        b_zp = F.pad(b_u.permute(0, 3, 1, 2), (1, 1, 1, 1)).permute(0, 2, 3, 1)
        valid_base = torch.ones((1, 1, h, w), device=dev, dtype=torch.float32)
        v_zp = F.pad(valid_base, (1, 1, 1, 1))

        nbr_z, nbr_b, nbr_v = [], [], []
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy == 0 and dx == 0:
                    continue
                y0, x0 = 1 + dy, 1 + dx
                nbr_z.append(z_zp[:, :, y0 : y0 + h, x0 : x0 + w])
                nbr_b.append(b_zp[:, y0 : y0 + h, x0 : x0 + w, :])
                nbr_v.append(v_zp[:, :, y0 : y0 + h, x0 : x0 + w].expand(bs, -1, -1, -1))

        if lvl + 1 < len(z_maps):
            z_up = F.interpolate(z_maps[lvl + 1], size=(h, w), mode="nearest")
            b_up = F.interpolate(box_maps[lvl + 1].permute(0, 3, 1, 2), size=(h, w), mode="nearest").permute(0, 2, 3, 1)
            nbr_z.append(z_up)
            nbr_b.append(b_up)
            nbr_v.append(torch.ones((bs, 1, h, w), device=dev, dtype=torch.float32))

        if lvl > 0:
            z_f = z_maps[lvl - 1]
            b_f = box_maps[lvl - 1]
            hf, wf = z_f.shape[2], z_f.shape[3]
            if hf >= 2 * h and wf >= 2 * w:
                z_blk = z_f[:, :, : 2 * h, : 2 * w].view(bs, c, h, 2, w, 2).permute(0, 1, 2, 4, 3, 5).reshape(bs, c, h, w, 4)
                b_blk = b_f[:, : 2 * h, : 2 * w, :].view(bs, h, 2, w, 2, 5).permute(0, 1, 3, 5, 2, 4).reshape(bs, h, w, 5, 4)
                pk = z_blk.sigmoid().amax(dim=1).argmax(dim=-1)  # (B, H, W) in 0..3
                z_pk = z_blk.gather(-1, pk[:, None, :, :, None].expand(bs, c, h, w, 1)).squeeze(-1)
                b_pk = b_blk.gather(-1, pk[:, :, :, None, None].expand(bs, h, w, 5, 1)).squeeze(-1)
                nbr_z.append(z_pk)
                nbr_b.append(b_pk)
                nbr_v.append(torch.ones((bs, 1, h, w), device=dev, dtype=torch.float32))

        return torch.stack(nbr_z, dim=2), torch.stack(nbr_b, dim=1), torch.stack(nbr_v, dim=2)

    def _refine_one2one(self, o2o: Dict[str, Any], feats: List[torch.Tensor]) -> Dict[str, Any]:
        bs = feats[0].shape[0]
        sizes = [(int(f.shape[2]), int(f.shape[3])) for f in feats]
        counts = [h * w for h, w in sizes]

        bx_chunks = o2o["boxes"].split(counts, dim=2)
        z_chunks = o2o["scores"].split(counts, dim=2)
        an_chunks = o2o["angle"].split(counts, dim=2)

        z_maps = [zc.float().view(bs, self.nc, h, w) for zc, (h, w) in zip(z_chunks, sizes)]
        box_maps, anc_maps = [], []
        for lvl, ((h, w), bc, ac) in enumerate(zip(sizes, bx_chunks, an_chunks)):
            s_val = float(self.stride[lvl].item()) if torch.is_tensor(self.stride) else float(8 * (2 ** lvl))
            obb_px, anc_px = _decode_level_boxes_detached(
                self.base_head, bc.view(bs, -1, h, w), ac.view(bs, 1, h, w), s_val
            )
            box_maps.append(obb_px)
            anc_maps.append((anc_px, s_val))

        alpha = F.softplus(self.alpha_raw).to(device=z_maps[0].device, dtype=torch.float32)
        out_scores = []
        orig_dtype = o2o["scores"].dtype
        for lvl, ((h, w), z_u, b_u) in enumerate(zip(sizes, z_maps, box_maps)):
            z_nbrs, b_nbrs, v_nbrs = self._gather_nbrs(z_maps, box_maps, lvl)  # (B,C,K,H,W), (B,K,H,W,5), (B,1,K,H,W)
            w_uv = aligned_probiou_fp32(b_u.unsqueeze(1).expand_as(b_nbrs), b_nbrs) * v_nbrs.squeeze(1)  # (B, K, H, W)
            w_c = w_uv.unsqueeze(1)
            m_dom = (w_c * F.relu(z_nbrs - z_u.unsqueeze(2))).amax(dim=2)  # (B, C, H, W)
            m_peer = (w_c * z_nbrs.sigmoid()).amax(dim=2)  # (B, C, H, W)

            anc_px, s_val = anc_maps[lvl]
            phi = d4_self_geom_features_fp32(b_u, anc_px, s_val)  # (B, 6, H, W)
            with torch.amp.autocast(device_type=z_u.device.type, enabled=False):
                delta_geom = self.geom_mlp(phi)
                comp_in = torch.stack([z_u.sigmoid(), m_dom, m_peer], dim=2).reshape(bs * self.nc, 3, h, w)
                delta_comp = self.comp_mlp(comp_in).view(bs, self.nc, h, w)
                z_ref = z_u - alpha * m_dom + delta_comp + delta_geom
            out_scores.append(z_ref.to(orig_dtype).reshape(bs, self.nc, h * w))

        refined = dict(o2o)
        refined["scores"] = torch.cat(out_scores, dim=2)
        return refined


class ScaleConditionedOGCOBB26(_BaseThreeScaleOBB26Wrapper):
    """Scale-Conditioned True-D4 OGC-O2O on OBB26's detached one2one branch."""

    def __init__(self, base_head: nn.Module, init_alpha: float = 0.15):
        super().__init__(base_head)
        geom_out = nn.Conv2d(16, self.nc, kernel_size=1, bias=True)
        nn.init.zeros_(geom_out.weight)
        nn.init.zeros_(geom_out.bias)
        self.geom_mlp = nn.Sequential(
            nn.Conv2d(6, 16, kernel_size=1, bias=True),
            nn.SiLU(inplace=True),
            geom_out,
        )
        comp_out = nn.Conv2d(16, 1, kernel_size=1, bias=True)
        nn.init.zeros_(comp_out.weight)
        nn.init.zeros_(comp_out.bias)
        self.comp_mlp = nn.Sequential(
            nn.Conv2d(4, 16, kernel_size=1, bias=True),
            nn.SiLU(inplace=True),
            comp_out,
        )
        init_raw = math.log(math.expm1(max(float(init_alpha), 1e-3)))
        self.alpha_raw = nn.Parameter(torch.tensor(init_raw, dtype=torch.float32))

    def _refine_one2one(self, o2o: Dict[str, Any], feats: List[torch.Tensor]) -> Dict[str, Any]:
        bs = feats[0].shape[0]
        sizes = [(int(f.shape[2]), int(f.shape[3])) for f in feats]
        counts = [h * w for h, w in sizes]

        bx_chunks = o2o["boxes"].split(counts, dim=2)
        z_chunks = o2o["scores"].split(counts, dim=2)
        an_chunks = o2o["angle"].split(counts, dim=2)

        z_maps = [zc.float().view(bs, self.nc, h, w) for zc, (h, w) in zip(z_chunks, sizes)]
        box_maps, anc_maps = [], []
        for lvl, ((h, w), bc, ac) in enumerate(zip(sizes, bx_chunks, an_chunks)):
            s_val = float(self.stride[lvl].item()) if torch.is_tensor(self.stride) else float(8 * (2 ** lvl))
            obb_px, anc_px = _decode_level_boxes_detached(
                self.base_head, bc.view(bs, -1, h, w), ac.view(bs, 1, h, w), s_val
            )
            box_maps.append(obb_px)
            anc_maps.append((anc_px, s_val))

        alpha = F.softplus(self.alpha_raw).to(device=z_maps[0].device, dtype=torch.float32)
        out_scores = []
        orig_dtype = o2o["scores"].dtype
        for lvl, ((h, w), z_u, b_u) in enumerate(zip(sizes, z_maps, box_maps)):
            z_nbrs, b_nbrs, v_nbrs = OGCOBB26._gather_nbrs(z_maps, box_maps, lvl)
            w_uv = aligned_probiou_fp32(b_u.unsqueeze(1).expand_as(b_nbrs), b_nbrs) * v_nbrs.squeeze(1)
            w_c = w_uv.unsqueeze(1)
            m_dom = (w_c * F.relu(z_nbrs - z_u.unsqueeze(2))).amax(dim=2)
            m_peer = (w_c * z_nbrs.sigmoid()).amax(dim=2)

            anc_px, s_val = anc_maps[lvl]
            phi = true_d4_self_geom_features_fp32(b_u, anc_px, s_val)
            log_a = phi[:, 2:3].expand(bs, self.nc, h, w)
            with torch.amp.autocast(device_type=z_u.device.type, enabled=False):
                delta_geom = self.geom_mlp(phi)
                comp_in = torch.stack([z_u.sigmoid(), m_dom, m_peer, log_a], dim=2).reshape(bs * self.nc, 4, h, w)
                delta_comp = self.comp_mlp(comp_in).view(bs, self.nc, h, w)
                z_ref = z_u - alpha * m_dom + delta_comp + delta_geom
            out_scores.append(z_ref.to(orig_dtype).reshape(bs, self.nc, h * w))

        refined = dict(o2o)
        refined["scores"] = torch.cat(out_scores, dim=2)
        return refined


def register_step2_modules_in_ultralytics():
    """Expose Step-2/3 wrapper classes to ultralytics namespaces for safe checkpoint unpickling."""
    try:
        import ultralytics.nn.modules as um
        import ultralytics.nn.tasks as ut

        for cls in (
            P2FeatOBB26,
            DenseP2OBB26,
            SplitRoutedOBB26,
            _SparseBranchTower,
            _BaseThreeScaleOBB26Wrapper,
            DeFCN3DMFOBB26,
            OGCOBB26,
            ScaleConditionedOGCOBB26,
        ):
            setattr(um, cls.__name__, cls)
            ut.__dict__[cls.__name__] = cls
    except ImportError:
        pass


class _MockBaseOBB26(nn.Module):
    """CPU test double mimicking Ultralytics 8.4.174 OBB26 interface (incl. postprocess & fuse)."""

    def __init__(self, nc: int = 8, c3: int = 64):
        super().__init__()
        self.nc = nc
        self.no = nc + 5
        self.nl = 3
        self.reg_max = 1
        self._end2end = True
        self.max_det = 300
        self.agnostic_nms = False
        self.export = False
        self.format = None
        self.dynamic = False
        self.stride = torch.tensor([8.0, 16.0, 32.0])
        self.anchors = torch.empty(0)
        self.strides = torch.empty(0)
        self.i = 23
        self.cv2 = nn.ModuleList([nn.Conv2d(c3, 4, 1) for _ in range(3)])
        self.cv3 = nn.ModuleList([nn.Conv2d(c3, nc, 1) for _ in range(3)])
        self.cv4 = nn.ModuleList([nn.Conv2d(c3, 1, 1) for _ in range(3)])
        self.one2one_cv2 = nn.ModuleList([nn.Conv2d(c3, 4, 1) for _ in range(3)])
        self.one2one_cv3 = nn.ModuleList([nn.Conv2d(c3, nc, 1) for _ in range(3)])
        self.one2one_cv4 = nn.ModuleList([nn.Conv2d(c3, 1, 1) for _ in range(3)])

    @property
    def one2many(self):
        return {"box_head": self.cv2, "cls_head": self.cv3, "angle_head": self.cv4}

    @property
    def one2one(self):
        return {"box_head": self.one2one_cv2, "cls_head": self.one2one_cv3, "angle_head": self.one2one_cv4}

    @property
    def end2end(self) -> bool:
        return getattr(self, "one2one_cv2", None) is not None and (getattr(self, "_end2end", False) or self.cv2 is None)

    @end2end.setter
    def end2end(self, value: bool):
        self._end2end = value

    def fuse(self):
        end2end = self.end2end
        for name in tuple(self._modules):
            if name.startswith("one2one_"):
                setattr(self, name[8:] if end2end else name, None)
        return self

    def postprocess(self, preds: torch.Tensor) -> torch.Tensor:
        # Strict Detect.postprocess contract: (B, num_anchors, 4 + nc + 1) -> (B, min(max_det, num_anchors), 7)
        assert preds.ndim == 3 and preds.shape[-1] == 4 + self.nc + 1, (
            f"Expected (B, N, {4 + self.nc + 1}), got {preds.shape}"
        )
        boxes, scores, angle = preds.split((4, self.nc, 1), dim=-1)
        b_sz, n_anc, _ = scores.shape
        k = min(self.max_det, n_anc)
        top_conf, flat_idx = torch.topk(scores.flatten(1), k=k, dim=1)
        anc_idx = torch.div(flat_idx, self.nc, rounding_mode="floor")
        cls_id = (flat_idx % self.nc).to(preds.dtype).unsqueeze(-1)
        b_idx = torch.arange(b_sz, device=preds.device)[:, None]
        return torch.cat([boxes[b_idx, anc_idx], top_conf.unsqueeze(-1), cls_id, angle[b_idx, anc_idx]], dim=-1)

    def forward_head(self, feats, box_head=None, cls_head=None, angle_head=None):
        if box_head is None or cls_head is None or angle_head is None:
            return {}
        return {
            "boxes": torch.cat([m(f).flatten(2) for m, f in zip(box_head, feats)], dim=2),
            "scores": torch.cat([m(f).flatten(2) for m, f in zip(cls_head, feats)], dim=2),
            "angle": torch.cat([m(f).flatten(2) for m, f in zip(angle_head, feats)], dim=2),
            "feats": feats,
        }

    def _inference(self, act: dict) -> torch.Tensor:
        n_tot = act["boxes"].shape[2]
        return torch.cat(
            [
                torch.zeros((act["boxes"].shape[0], 4, n_tot), dtype=act["boxes"].dtype, device=act["boxes"].device),
                act["scores"].sigmoid(),
                act["angle"],
            ],
            dim=1,
        )

    def forward(self, feats):
        o2m = self.forward_head(feats, **self.one2many)
        df = [f.detach() for f in feats]
        o2o = self.forward_head(df, **self.one2one)
        preds = {"one2many": o2m, "one2one": o2o}
        if self.training:
            return preds
        act = o2o if self.end2end else o2m
        y_dec = self._inference(act)
        y = self.postprocess(y_dec.permute(0, 2, 1)) if self.end2end else y_dec
        return (y, preds)


def self_test():
    torch.manual_seed(0)
    b, c2, c3, h2, w2 = 2, 32, 64, 16, 16  # 64x64 image -> P2 is 16x16, P3 is 8x8
    h3, w3 = h2 // 2, w2 // 2

    base = _MockBaseOBB26(nc=8, c3=c3)
    sro = SplitRoutedOBB26(copy.deepcopy(base), c_p2=c2, c_p3=c3, c_stem=32, top_k_parents=16).eval()

    # 1. Exact Patch-vs-Dense 3x3 Conv Equivalence Theorem (K = h3*w3 -> max diff < 1e-5)
    f_stem = torch.randn((b, 32, h2, w2), dtype=torch.float32)
    dense_conv = nn.Sequential(
        nn.Conv2d(32, c3, kernel_size=3, stride=1, padding=1, bias=False),
        copy.deepcopy(sro.patch_conv[1]),
        nn.SiLU(inplace=True),
    ).eval()
    dense_conv[0].weight.data.copy_(sro.patch_conv[0].weight.data)
    with torch.no_grad():
        y_dense = dense_conv(f_stem)  # (B, c3, h2, w2)
        all_idx = torch.arange(h3 * w3, dtype=torch.long).unsqueeze(0).expand(b, -1)
        y_patch = sro.forward_sparse_features_only(f_stem, all_idx, w_p3=w3)  # (B*h3*w3, c3, 2, 2)
        # Reshape y_dense into parent-cell 2x2 sub-blocks matching idx = iy*w3 + ix
        y_d_blk = y_dense.view(b, c3, h3, 2, w3, 2).permute(0, 2, 4, 1, 3, 5).reshape(b * h3 * w3, c3, 2, 2)
        max_eq_err = float((y_patch - y_d_blk).abs().max().item())
    assert max_eq_err < 1e-5, f"Patch-vs-dense equiv failed: {max_eq_err}"

    # 2. 3D vs 2D points_in_rboxes_3d_safe bit-identity + genuine per-image grid separation
    anc_2d = torch.rand((20, 2)) * 100.0
    anc_3d = anc_2d.unsqueeze(0).expand(2, -1, -1)
    boxes = torch.tensor([[[50.0, 50.0, 24.0, 12.0, 0.3]], [[30.0, 40.0, 16.0, 8.0, 1.1]]], dtype=torch.float32)
    m2 = points_in_rboxes_3d_safe(anc_2d, boxes)
    m3 = points_in_rboxes_3d_safe(anc_3d, boxes)
    assert torch.equal(m2, m3), "3D vs 2D points_in_rboxes mismatch!"
    anc_diff = torch.stack([anc_2d, anc_2d + 500.0], dim=0)
    m_diff = points_in_rboxes_3d_safe(anc_diff, boxes)
    assert not bool(m_diff[1].any()), "Image-1 anchors shifted by +500 should hit 0 boxes!"

    # 3. Detach isolation check: backward from one2one ONLY leaves 0.0 grad on P2 stem / router / backbone
    sro.train()
    bp2 = torch.randn((b, c2, h2, w2), requires_grad=True)
    fp3 = torch.randn((b, c3, h3, w3), requires_grad=True)
    fp4 = torch.randn((b, c3, h3 // 2, w3 // 2), requires_grad=True)
    fp5 = torch.randn((b, c3, h3 // 4, w3 // 4), requires_grad=True)
    out_d = sro([bp2, fp3, fp4, fp5])
    loss_o2o_only = (
        out_d["one2one"]["boxes"].square().sum()
        + out_d["one2one"]["scores"].square().sum()
        + out_d["one2one"]["angle"].square().sum()
    )
    loss_o2o_only.backward()
    assert bp2.grad is None or float(bp2.grad.abs().sum().item()) == 0.0, "o2o leaked grad to P2!"
    assert fp3.grad is None or float(fp3.grad.abs().sum().item()) == 0.0, "o2o leaked grad to P3!"
    router_grad = sum(float(p.grad.abs().sum().item()) for p in sro.router.parameters() if p.grad is not None)
    assert router_grad == 0.0, f"o2o leaked grad to router: {router_grad}"
    o2o_sp_grad = sum(float(p.grad.abs().sum().item()) for p in sro.sparse_o2o.parameters() if p.grad is not None)
    assert o2o_sp_grad > 0.0, "sparse_o2o got zero gradient!"

    # 4. Pickle round-trip + eval e2e/nms + Detect.fuse() + _apply dtype propagation across all 3 wrappers
    p2f = P2FeatOBB26(copy.deepcopy(base), c_p2=c2, c_p3=c3)
    h4 = clone_obb26_to_4scale(base, c_p3=c3)
    dp2 = DenseP2OBB26(h4, c_p2=c2, c_p3=c3)
    n_p35 = h3 * w3 + (h3 // 2) * (w3 // 2) + (h3 // 4) * (w3 // 4)
    n_sro = 4 * 16 + n_p35
    for idx, mod in enumerate((p2f, dp2, sro)):
        mod.zero_grad(set_to_none=True)
        reloaded = pickle.loads(pickle.dumps(mod))
        reloaded.eval()
        for e2e_mode in (True, False):
            reloaded.end2end = e2e_mode
            assert reloaded.end2end is e2e_mode
            out_ev = reloaded([bp2.detach(), fp3.detach(), fp4.detach(), fp5.detach()])
            assert isinstance(out_ev, tuple) and len(out_ev) == 2
            if idx == 2:
                exp_shape = (b, min(reloaded.max_det, n_sro), 7) if e2e_mode else (b, 4 + 8 + 1, n_sro)
                assert out_ev[0].shape == exp_shape, f"SRO2O e2e={e2e_mode} shape {out_ev[0].shape} != {exp_shape}"
                assert isinstance(out_ev[1], dict) and "one2many" in out_ev[1] and "one2one" in out_ev[1], (
                    "Unfused eval SRO2O must preserve dual-branch dict with z_split for OBBValidator.loss"
                )
                assert "z_split" in out_ev[1]["one2many"]

        # Simulate BaseModel.fuse() hitting both child base_head/head4 AND wrapper
        for e2e_mode in (True, False):
            fused = copy.deepcopy(reloaded).eval()
            fused.end2end = e2e_mode
            for m in fused.modules():
                if hasattr(m, "fuse") and m is not fused:
                    m.fuse()
            fused.fuse()
            out_f = fused([bp2.detach(), fp3.detach(), fp4.detach(), fp5.detach()])
            assert isinstance(out_f, tuple) and len(out_f) == 2
            if idx == 2:
                exp_shape = (b, min(fused.max_det, n_sro), 7) if e2e_mode else (b, 4 + 8 + 1, n_sro)
                assert out_f[0].shape == exp_shape, f"Fused SRO2O e2e={e2e_mode} shape {out_f[0].shape} != {exp_shape}"
                assert isinstance(out_f[1], dict) and "boxes" in out_f[1]

        # Simulate BaseModel._apply(half) propagating dtype to inner.stride & self.stride
        half_m = copy.deepcopy(mod).eval().half()
        assert half_m.stride.dtype == torch.float16

    # 5. Step-3A checks: D4 symmetry, ProbIoU twin suppression vs adjacent separation, detach isolation, pickle+fuse
    b_a = torch.tensor([100.0, 120.0, 14.0, 4.0, 0.4], dtype=torch.float32)
    b_b = torch.tensor([100.0, 120.0, 4.0, 14.0, 0.4 + math.pi * 0.5], dtype=torch.float32)
    b_c = torch.tensor([100.0, 120.0, 14.0, 4.0, 0.4 + math.pi], dtype=torch.float32)
    p_aa = float(aligned_probiou_fp32(b_a, b_a).item())
    p_ab = float(aligned_probiou_fp32(b_a, b_b).item())
    p_ac = float(aligned_probiou_fp32(b_a, b_c).item())
    assert p_aa > 0.999 and abs(p_aa - p_ab) < 1e-6 and abs(p_aa - p_ac) < 1e-6, (p_aa, p_ab, p_ac)

    anc_one = torch.tensor([[100.0, 120.0]], dtype=torch.float32)
    phi_a = d4_self_geom_features_fp32(b_a.view(1, 1, 1, 5), anc_one.view(1, 1, 2), 8.0)
    phi_b = d4_self_geom_features_fp32(b_b.view(1, 1, 1, 5), anc_one.view(1, 1, 2), 8.0)
    phi_c = d4_self_geom_features_fp32(b_c.view(1, 1, 1, 5), anc_one.view(1, 1, 2), 8.0)
    assert float((phi_a - phi_b).abs().max().item()) < 1e-5, "D4 w/h swap symmetry failed!"
    assert float((phi_a - phi_c).abs().max().item()) < 1e-5, "D4 pi symmetry failed!"

    defcn = DeFCN3DMFOBB26(copy.deepcopy(base)).train()
    ogc = OGCOBB26(copy.deepcopy(base)).train()
    sc_ogc = ScaleConditionedOGCOBB26(copy.deepcopy(base)).train()
    fp3_s = torch.randn((b, c3, h3, w3), requires_grad=True)
    fp4_s = torch.randn((b, c3, h3 // 2, w3 // 2), requires_grad=True)
    fp5_s = torch.randn((b, c3, h3 // 4, w3 // 4), requires_grad=True)
    for m_w in (defcn, ogc, sc_ogc):
        fp3_s.grad = fp4_s.grad = fp5_s.grad = None
        m_w.zero_grad(set_to_none=True)
        out_w = m_w([fp3_s, fp4_s, fp5_s])
        loss_w = out_w["one2one"]["scores"].square().sum()
        loss_w.backward()
        assert fp3_s.grad is None or float(fp3_s.grad.abs().sum().item()) == 0.0
        o2m_g = sum(float(p.grad.abs().sum().item()) for ml in m_w.base_head.one2many.values() for p in ml.parameters() if p.grad is not None)
        assert o2m_g == 0.0, f"{type(m_w).__name__} leaked o2o grad to o2m!"
        box_g = sum(float(p.grad.abs().sum().item()) for p in m_w.base_head.one2one_cv2.parameters() if p.grad is not None)
        assert box_g == 0.0, f"{type(m_w).__name__} leaked competition grad to one2one_cv2!"

        rel_w = pickle.loads(pickle.dumps(m_w)).eval()
        for e2e_mode in (True, False):
            rel_w.end2end = e2e_mode
            ev_w = rel_w([fp3_s.detach(), fp4_s.detach(), fp5_s.detach()])
            assert ev_w[0].shape == ((b, min(rel_w.max_det, n_p35), 7) if e2e_mode else (b, 13, n_p35))
            fz_w = copy.deepcopy(rel_w).eval()
            fz_w.end2end = e2e_mode
            for sm in fz_w.modules():
                if hasattr(sm, "fuse") and sm is not fz_w:
                    sm.fuse()
            fz_w.fuse()
            ev_fz = fz_w([fp3_s.detach(), fp4_s.detach(), fp5_s.detach()])
            assert ev_fz[0].shape == ((b, min(fz_w.max_det, n_p35), 7) if e2e_mode else (b, 13, n_p35))

    # Exact 32/32 D_4 x OBB-swap invariance at non-zero offset (dx=3.5, dy=-2.1)
    dx0, dy0, w0, h0, th0 = 3.5, -2.1, 14.0, 4.0, 0.37
    phi_ref = true_d4_self_geom_features_fp32(
        torch.tensor([[[[100.0 + dx0, 120.0 + dy0, w0, h0, th0]]]], dtype=torch.float32),
        anc_one.view(1, 1, 2),
        8.0,
    )
    max_d4_err = 0.0
    for flip_x in (False, True):
        dx_f = -dx0 if flip_x else dx0
        dy_f = dy0
        th_f = -th0 if flip_x else th0
        for k_rot in range(4):
            dx_r, dy_r, th_r = dx_f, dy_f, th_f
            for _ in range(k_rot):
                dx_r, dy_r, th_r = -dy_r, dx_r, th_r + math.pi * 0.5
            for sw_w, sw_h, d_th in (
                (w0, h0, 0.0),
                (h0, w0, math.pi * 0.5),
                (w0, h0, math.pi),
                (h0, w0, -math.pi * 0.5),
            ):
                phi_t = true_d4_self_geom_features_fp32(
                    torch.tensor([[[[100.0 + dx_r, 120.0 + dy_r, sw_w, sw_h, th_r + d_th]]]], dtype=torch.float32),
                    anc_one.view(1, 1, 2),
                    8.0,
                )
                err = float((phi_t - phi_ref).abs().max().item())
                max_d4_err = max(max_d4_err, err)
                assert err < 1e-5, f"D4xOBB symmetry failed flip={flip_x}, rot={k_rot}, dth={d_th}: err={err}"

    # Neighbor geometry selectivity check on OGCOBB26: twin (same box) suppressed, adjacent distinct box preserved
    ogc.eval()
    z_syn = [torch.full((1, 8, 4, 4), -2.0), torch.full((1, 8, 2, 2), -2.0), torch.full((1, 8, 1, 1), -2.0)]
    z_syn[0][0, 0, 1, 1] = 1.0  # anchor u
    z_syn[0][0, 0, 1, 2] = 4.0  # dominant neighbor v
    b_twin = [torch.zeros((1, 4, 4, 5)), torch.zeros((1, 2, 2, 5)), torch.zeros((1, 1, 1, 5))]
    b_twin[0][0, 1, 1] = torch.tensor([12.0, 12.0, 6.0, 6.0, 0.0])
    b_twin[0][0, 1, 2] = torch.tensor([12.0, 12.0, 6.0, 6.0, 0.0])  # exact overlap -> twin
    with torch.no_grad():
        zn_tw, bn_tw, vn_tw = ogc._gather_nbrs(z_syn, b_twin, 0)
        w_tw = (aligned_probiou_fp32(b_twin[0].unsqueeze(1).expand_as(bn_tw), bn_tw) * vn_tw.squeeze(1)).unsqueeze(1)
        dom_tw = float((w_tw * F.relu(zn_tw - z_syn[0].unsqueeze(2))).amax(dim=2)[0, 0, 1, 1].item())
        b_adj = [torch.zeros((1, 4, 4, 5)), torch.zeros((1, 2, 2, 5)), torch.zeros((1, 1, 1, 5))]
        b_adj[0][0, 1, 1] = torch.tensor([12.0, 12.0, 3.0, 3.0, 0.0])
        b_adj[0][0, 1, 2] = torch.tensor([20.0, 12.0, 3.0, 3.0, 0.0])  # disjoint 8px away
        zn_ad, bn_ad, vn_ad = ogc._gather_nbrs(z_syn, b_adj, 0)
        w_ad = (aligned_probiou_fp32(b_adj[0].unsqueeze(1).expand_as(bn_ad), bn_ad) * vn_ad.squeeze(1)).unsqueeze(1)
        dom_ad = float((w_ad * F.relu(zn_ad - z_syn[0].unsqueeze(2))).amax(dim=2)[0, 0, 1, 1].item())
    assert dom_tw > 2.9 and dom_ad < 1e-3, f"Expected twin dom>2.9 & adjacent <1e-3, got {dom_tw}, {dom_ad}"

    print(
        f"Q1_STEP2_MODULES SELF-TEST PASSED: patch_dense_max_err={max_eq_err:.2e}, "
        f"rbox_3d_bit_exact=True, o2o_detach_isolated=True, pickle+fuse+e2e/nms=6/6, "
        f"d4_32way_max_err={max_d4_err:.2e}, ogc_twin_dom={dom_tw:.2f}_vs_adj={dom_ad:.2e}"
    )


if __name__ == "__main__":
    self_test()
