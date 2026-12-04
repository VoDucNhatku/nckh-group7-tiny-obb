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


def _make_obb_branch_output(
    feat_dict: Dict[str, Any],
    base_head: nn.Module,
    end2end: bool,
    nc: int,
    max_det: int,
) -> Union[torch.Tensor, Tuple[torch.Tensor, Dict[str, Any]]]:
    """Decode custom Step-2 prediction dicts for eval/predict identically to Ultralytics OBB26."""
    branch_name = "one2one" if end2end else "one2many"
    d = feat_dict[branch_name]
    anchors = d["custom_anchors"]  # (B, N_tot, 2)
    strides = d["custom_strides"]  # (N_tot, 1)

    p_box = d["boxes"].permute(0, 2, 1)  # (B, N_tot, 4)
    p_ang = d["angle"].permute(0, 2, 1)  # (B, N_tot, 1)
    p_cls = d["scores"].sigmoid()  # (B, nc, N_tot)

    xywh_grid = decode_obb_dist_fallback(p_box, p_ang, anchors)  # (B, N_tot, 4)
    xywh_px = (xywh_grid * strides.view(1, -1, 1)).permute(0, 2, 1)  # (B, 4, N_tot)
    ang_ch = p_ang.permute(0, 2, 1)  # (B, 1, N_tot)
    decoded = torch.cat([xywh_px, p_cls, ang_ch], dim=1)  # (B, 4 + nc + 1, N_tot)

    if end2end:
        if hasattr(base_head, "postprocess"):
            y = base_head.postprocess(decoded)
        else:
            # Pure fallback top-k postprocess matching (B, max_det, 7): [cx, cy, w, h, conf, cls, angle]
            b_sz, _, n_anc = decoded.shape
            k = min(max_det, n_anc)
            sc_m = p_cls.permute(0, 2, 1)  # (B, N_tot, nc)
            cls_conf, cls_id = sc_m.max(dim=-1)  # (B, N_tot)
            top_conf, top_idx = torch.topk(cls_conf, k=k, dim=1)
            b_idx = torch.arange(b_sz, device=decoded.device)[:, None]
            top_xywh = xywh_px.permute(0, 2, 1)[b_idx, top_idx]
            top_cls = cls_id[b_idx, top_idx].to(decoded.dtype).unsqueeze(-1)
            top_ang = ang_ch.permute(0, 2, 1)[b_idx, top_idx]
            y = torch.cat([top_xywh, top_conf.unsqueeze(-1), top_cls, top_ang], dim=-1)
        return y, feat_dict
    return decoded, d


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


class P2FeatOBB26(nn.Module):
    """P2->P3 PixelUnshuffle residual enrichment with unchanged P3-P5 anchors (13,125).

    Expects inputs `[b_p2, f_p3, f_p4, f_p5]` from layers `[2, 16, 19, 22]`.
    """

    def __init__(self, base_head: nn.Module, c_p2: int, c_p3: int):
        super().__init__()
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
        self.f = [2, 16, 19, 22]
        self.i = int(getattr(base_head, "i", 23))
        self.type = getattr(base_head, "type", "P2FeatOBB26")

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

    def fuse(self):
        if hasattr(self.base_head, "fuse"):
            # Do not destroy dual head structure if end2end toggle is needed
            pass
        return self

    def forward(self, x: List[torch.Tensor]):
        b_p2, f_p3, f_p4, f_p5 = x[0], x[1], x[2], x[3]
        p2_down = F.pixel_unshuffle(b_p2, 2)
        f_p3_enh = f_p3 + self.gamma * self.proj(p2_down)
        return self.base_head([f_p3_enh, f_p4, f_p5])


class DenseP2OBB26(nn.Module):
    """Dense 4-scale (P2/4, P3/8, P4/16, P5/32) OBB26 wrapper cloning P3-P5 weights from `base_head`."""

    def __init__(self, base_head_4: nn.Module, c_p2: int, c_p3: int):
        super().__init__()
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
        self.f = [2, 16, 19, 22]
        self.i = int(getattr(base_head_4, "i", 23))
        self.type = getattr(base_head_4, "type", "DenseP2OBB26")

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
        bx = self.pred_box(self.stem_box(feat_2x2)).view(b, k_sel, 4, 4).permute(0, 2, 1, 3).reshape(b, 4, n_tok)
        sc = self.pred_cls(self.stem_cls(feat_2x2)).view(b, k_sel, -1, 4).permute(0, 2, 1, 3).reshape(b, -1, n_tok)
        an = self.pred_ang(self.stem_ang(feat_2x2)).view(b, k_sel, 1, 4).permute(0, 2, 1, 3).reshape(b, 1, n_tok)
        return {"boxes": bx, "scores": sc, "angle": an}


class SplitRoutedOBB26(nn.Module):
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
        super().__init__()
        self.base_head = base_head
        self.c_stem = int(c_stem)
        self.top_k_parents = int(top_k_parents)
        self.nc = int(base_head.nc)
        self.no = int(base_head.no)
        self.nl = int(base_head.nl)
        self.reg_max = int(getattr(base_head, "reg_max", 1))
        self.stride = base_head.stride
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

    def fuse(self):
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

        # 2. Sparse stride-4 branches (CRITICAL: o2o detaches shared feat_2x2!)
        sp_o2m = self.sparse_o2m(feat_2x2, b, k_eff)
        sp_o2o = self.sparse_o2o(feat_2x2.detach(), b, k_eff)

        # Sub-cell grid coords in stride-4 units -> (B, 4*k_eff, 2)
        cx_4 = (2.0 * ix.unsqueeze(-1).to(f_p3.dtype) + self._sub_dx.view(1, 1, 4)).reshape(b, 4 * k_eff)
        cy_4 = (2.0 * iy.unsqueeze(-1).to(f_p3.dtype) + self._sub_dy.view(1, 1, 4)).reshape(b, 4 * k_eff)
        anc_sp = torch.stack([cx_4, cy_4], dim=-1)  # (B, 4*k_eff, 2)
        s0 = float(self.base_head.stride[0].item())
        str_sp = torch.full((4 * k_eff, 1), s0 * 0.5, device=f_p3.device, dtype=f_p3.dtype)
        sp_o2m["anchors"], sp_o2m["strides"] = anc_sp, str_sp
        sp_o2o["anchors"], sp_o2o["strides"] = anc_sp, str_sp

        # 3. Standard P3-P5 forward from base_head
        raw_p35 = self._run_base_raw([f_p3, f_p4, f_p5])
        anc_35, str_35 = _compute_p35_anchors_and_strides(raw_p35["one2many"]["feats"], self.base_head.stride)
        anc_35_b = anc_35.unsqueeze(0).expand(b, -1, -1)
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
        return _make_obb_branch_output(merged, self.base_head, self.end2end, self.nc, self.max_det)


def register_step2_modules_in_ultralytics():
    """Expose Step-2 wrapper classes to ultralytics namespaces for safe checkpoint unpickling."""
    try:
        import ultralytics.nn.modules as um
        import ultralytics.nn.tasks as ut

        for cls in (P2FeatOBB26, DenseP2OBB26, SplitRoutedOBB26, _SparseBranchTower):
            setattr(um, cls.__name__, cls)
            ut.__dict__[cls.__name__] = cls
    except ImportError:
        pass


class _MockBaseOBB26(nn.Module):
    """Lightweight CPU test double mimicking OBB26 interface for self_test."""

    def __init__(self, nc: int = 8, c3: int = 64):
        super().__init__()
        self.nc = nc
        self.no = nc + 5
        self.nl = 3
        self.reg_max = 1
        self.end2end = True
        self.max_det = 300
        self.register_buffer("stride", torch.tensor([8.0, 16.0, 32.0]))
        self.i = 23
        self.cv2 = nn.ModuleList([nn.Conv2d(c3, 4, 1) for _ in range(3)])
        self.cv3 = nn.ModuleList([nn.Conv2d(c3, nc, 1) for _ in range(3)])
        self.cv4 = nn.ModuleList([nn.Conv2d(c3, 1, 1) for _ in range(3)])
        self.one2one_cv2 = nn.ModuleList([nn.Conv2d(c3, 4, 1) for _ in range(3)])
        self.one2one_cv3 = nn.ModuleList([nn.Conv2d(c3, nc, 1) for _ in range(3)])
        self.one2one_cv4 = nn.ModuleList([nn.Conv2d(c3, 1, 1) for _ in range(3)])

    def forward(self, feats):
        o2m = {
            "boxes": torch.cat([m(f).flatten(2) for m, f in zip(self.cv2, feats)], dim=2),
            "scores": torch.cat([m(f).flatten(2) for m, f in zip(self.cv3, feats)], dim=2),
            "angle": torch.cat([m(f).flatten(2) for m, f in zip(self.cv4, feats)], dim=2),
            "feats": feats,
        }
        df = [f.detach() for f in feats]
        o2o = {
            "boxes": torch.cat([m(f).flatten(2) for m, f in zip(self.one2one_cv2, df)], dim=2),
            "scores": torch.cat([m(f).flatten(2) for m, f in zip(self.one2one_cv3, df)], dim=2),
            "angle": torch.cat([m(f).flatten(2) for m, f in zip(self.one2one_cv4, df)], dim=2),
            "feats": df,
        }
        if self.training:
            return {"one2many": o2m, "one2one": o2o}
        return torch.zeros((feats[0].shape[0], 10, 7), dtype=feats[0].dtype), {"one2many": o2m, "one2one": o2o}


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

    # 4. Pickle round-trip + eval dual-head shape checks across all 3 wrappers
    p2f = P2FeatOBB26(copy.deepcopy(base), c_p2=c2, c_p3=c3)
    h4 = clone_obb26_to_4scale(base, c_p3=c3)
    dp2 = DenseP2OBB26(h4, c_p2=c2, c_p3=c3)
    for mod in (p2f, dp2, sro):
        mod.zero_grad(set_to_none=True)
        raw_bytes = pickle.dumps(mod)
        reloaded = pickle.loads(raw_bytes)
        reloaded.eval()
        out_ev = reloaded([bp2.detach(), fp3.detach(), fp4.detach(), fp5.detach()])
        assert isinstance(out_ev, tuple) and len(out_ev) == 2

    print(
        f"Q1_STEP2_MODULES SELF-TEST PASSED: patch_dense_max_err={max_eq_err:.2e}, "
        f"rbox_3d_bit_exact=True, o2o_detach_isolated=True, pickle_roundtrip=3/3"
    )


if __name__ == "__main__":
    self_test()
