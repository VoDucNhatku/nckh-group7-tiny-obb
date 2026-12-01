"""Shared verified math, quadrature, loss kernels, SAT overlap, and matching utilities.

Used by both Part A (stage2_s17_diag.py) and Part B (stage3_train.py) so every numerical
kernel is tested once and guaranteed identical between diagnostics and training.
"""

from __future__ import annotations

import math
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SIGMA_DELTA_PX = 1.0 / math.sqrt(6.0)  # 0.4082482904638631 px (unit pixel footprint U_1)
_GL_CACHE: Dict[Tuple[int, torch.device, torch.dtype], Tuple[torch.Tensor, torch.Tensor]] = {}
_COMP_GL_CACHE: Dict[Tuple[int, int, torch.device, torch.dtype], Tuple[torch.Tensor, torch.Tensor]] = {}


def _gl_nodes_weights(m: int, device: torch.device, dtype: torch.dtype) -> Tuple[torch.Tensor, torch.Tensor]:
    key = (int(m), device, dtype)
    if key not in _GL_CACHE:
        nodes, weights = np.polynomial.legendre.leggauss(int(m))
        t_nodes = torch.tensor(0.5 * nodes, device=device, dtype=dtype)
        t_weights = torch.tensor(0.5 * weights, device=device, dtype=dtype)
        _GL_CACHE[key] = (t_nodes, t_weights)
    return _GL_CACHE[key]


def _composite_gl_nodes_weights(
    n_seg: int, pts_per_seg: int, device: torch.device, dtype: torch.dtype
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Composite Gauss-Legendre on [-0.5, +0.5] split into n_seg equal segments x pts_per_seg."""
    n_seg = max(int(n_seg), 1)
    pts_per_seg = int(pts_per_seg)
    key = (n_seg, pts_per_seg, device, dtype)
    if key not in _COMP_GL_CACHE:
        base_x, base_w = np.polynomial.legendre.leggauss(pts_per_seg)  # on [-1, 1]
        h = 1.0 / n_seg
        xs = []
        ws = []
        for s in range(n_seg):
            center = -0.5 + (s + 0.5) * h
            xs.append(center + 0.5 * h * base_x)
            ws.append(0.5 * h * base_w)
        all_x = np.concatenate(xs, axis=0)
        all_w = np.concatenate(ws, axis=0)
        _COMP_GL_CACHE[key] = (
            torch.tensor(all_x, device=device, dtype=dtype),
            torch.tensor(all_w, device=device, dtype=dtype),
        )
    return _COMP_GL_CACHE[key]


def _self_energy_1d(length: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
    s = sigma.clamp(min=1e-6)
    a = length / (math.sqrt(2.0) * s)
    return (length * torch.erf(a) + math.sqrt(2.0 / math.pi) * s * (torch.exp(-a * a) - 1.0)).clamp(min=1e-12)


def _cross_energy_2d_nodes(
    p: torch.Tensor,
    g: torch.Tensor,
    sigma: torch.Tensor,
    nodes_w: torch.Tensor,
    weights_w: torch.Tensor,
    nodes_h: torch.Tensor,
    weights_h: torch.Tensor,
) -> torch.Tensor:
    mw = nodes_w.shape[0]
    mh = nodes_h.shape[0]
    px, py, pw, ph, pt = p[:, 0], p[:, 1], p[:, 2].clamp(min=1e-4), p[:, 3].clamp(min=1e-4), p[:, 4]
    gx, gy, gw, gh, gt = g[:, 0], g[:, 1], g[:, 2].clamp(min=1e-4), g[:, 3].clamp(min=1e-4), g[:, 4]

    dx = px - gx
    dy = py - gy
    cg, sg = torch.cos(gt), torch.sin(gt)
    cx = dx * cg + dy * sg
    cy = -dx * sg + dy * cg

    dth = pt - gt
    cd, sd = torch.cos(dth), torch.sin(dth)

    u = nodes_w.view(1, mw, 1) * pw.view(-1, 1, 1)
    v = nodes_h.view(1, 1, mh) * ph.view(-1, 1, 1)
    xg = cx.view(-1, 1, 1) + u * cd.view(-1, 1, 1) - v * sd.view(-1, 1, 1)
    yg = cy.view(-1, 1, 1) + u * sd.view(-1, 1, 1) + v * cd.view(-1, 1, 1)

    denom = (math.sqrt(2.0) * sigma.clamp(min=1e-6)).view(-1, 1, 1)
    hw = 0.5 * gw.view(-1, 1, 1)
    hh = 0.5 * gh.view(-1, 1, 1)
    kx = 0.5 * (torch.erf((hw - xg) / denom) + torch.erf((hw + xg) / denom))
    ky = 0.5 * (torch.erf((hh - yg) / denom) + torch.erf((hh + yg) / denom))

    w2d = weights_w.view(1, mw, 1) * weights_h.view(1, 1, mh)
    return (w2d * kx * ky).sum(dim=(1, 2)) * (pw * ph)


def sym_tanimoto_legacy_m(
    p: torch.Tensor,
    g: torch.Tensor,
    sigma: torch.Tensor,
    m: int = 24,
    node_budget: int = 4096 * 24 * 24,
    clamp_output: bool = True,
) -> torch.Tensor:
    """Fixed m-point global Gauss-Legendre (kept ONLY for M5 Stage-2 audit/comparison)."""
    n = p.shape[0]
    if n == 0:
        return torch.empty((0,), device=p.device, dtype=p.dtype)
    nodes, weights = _gl_nodes_weights(m, p.device, p.dtype)
    chunk = max(1, int(node_budget // max(m * m, 1)))
    if n <= chunk:
        inter = _cross_energy_2d_nodes(p, g, sigma, nodes, weights, nodes, weights)
    else:
        parts = [
            _cross_energy_2d_nodes(p[i : i + chunk], g[i : i + chunk], sigma[i : i + chunk], nodes, weights, nodes, weights)
            for i in range(0, n, chunk)
        ]
        inter = torch.cat(parts, dim=0)
    ep = _self_energy_1d(p[:, 2].clamp(min=1e-4), sigma) * _self_energy_1d(p[:, 3].clamp(min=1e-4), sigma)
    eg = _self_energy_1d(g[:, 2].clamp(min=1e-4), sigma) * _self_energy_1d(g[:, 3].clamp(min=1e-4), sigma)
    ratio = inter / (ep + eg - inter).clamp(min=1e-12)
    return ratio.clamp(0.0, 1.0) if clamp_output else ratio


def sym_tanimoto_composite(
    p: torch.Tensor,
    g: torch.Tensor,
    sigma: torch.Tensor,
    seg_sigma: float = 4.0,
    pts_per_seg: int = 8,
    max_segs_per_axis: int = 512,
    node_budget: int = 2_000_000,
    clamp_output: bool = True,
    res_stats: dict | None = None,
) -> torch.Tensor:
    """Bandwidth-adaptive composite Gauss-Legendre soft-IoU (verified <= 1e-4 across 2..128+ px).

    Sub-interval counts (nw, nh) are chosen from detached dimensions so each segment has
    physical length <= seg_sigma * sigma, while autograd flows cleanly through physical
    quadrature coordinates and area scaling.
    """
    n = p.shape[0]
    if n == 0:
        return torch.empty((0,), device=p.device, dtype=p.dtype)

    with torch.no_grad():
        pw_d = p[:, 2].detach().clamp(min=1e-4)
        ph_d = p[:, 3].detach().clamp(min=1e-4)
        sig_d = sigma.detach().clamp(min=1e-6)
        nw_all = torch.ceil(pw_d / (seg_sigma * sig_d)).to(torch.int64).clamp(min=1)
        nh_all = torch.ceil(ph_d / (seg_sigma * sig_d)).to(torch.int64).clamp(min=1)
        over_cap = int(((nw_all > max_segs_per_axis) | (nh_all > max_segs_per_axis)).sum().item())
        if over_cap > 0 and res_stats is not None:
            res_stats["over_cap_count"] = res_stats.get("over_cap_count", 0) + over_cap
        # Do NOT silently fall back to coarse resolution; raise if absurdly large unless caller sets huge cap
        if int(nw_all.max().item()) > max_segs_per_axis or int(nh_all.max().item()) > max_segs_per_axis:
            raise ValueError(
                f"Composite quadrature segment count exceeded max_segs_per_axis={max_segs_per_axis}: "
                f"max_nw={int(nw_all.max().item())}, max_nh={int(nh_all.max().item())}"
            )
        nw_np = nw_all.cpu().numpy()
        nh_np = nh_all.cpu().numpy()

    # Bucket pairs by (nw, nh)
    buckets: Dict[Tuple[int, int], List[int]] = {}
    for idx in range(n):
        key = (int(nw_np[idx]), int(nh_np[idx]))
        buckets.setdefault(key, []).append(idx)

    inter_out = torch.empty((n,), device=p.device, dtype=p.dtype)
    for (nw, nh), idxs in buckets.items():
        if res_stats is not None:
            k_str = f"{nw}x{nh}"
            res_stats[k_str] = res_stats.get(k_str, 0) + len(idxs)
        idx_t = torch.tensor(idxs, device=p.device, dtype=torch.long)
        nodes_w, weights_w = _composite_gl_nodes_weights(nw, pts_per_seg, p.device, p.dtype)
        nodes_h, weights_h = _composite_gl_nodes_weights(nh, pts_per_seg, p.device, p.dtype)
        mw = nw * pts_per_seg
        mh = nh * pts_per_seg
        chunk = max(1, int(node_budget // max(mw * mh, 1)))
        if len(idxs) <= chunk:
            val = _cross_energy_2d_nodes(p[idx_t], g[idx_t], sigma[idx_t], nodes_w, weights_w, nodes_h, weights_h)
            inter_out[idx_t] = val
        else:
            for c0 in range(0, len(idxs), chunk):
                sub = idx_t[c0 : c0 + chunk]
                val = _cross_energy_2d_nodes(p[sub], g[sub], sigma[sub], nodes_w, weights_w, nodes_h, weights_h)
                inter_out[sub] = val

    ep = _self_energy_1d(p[:, 2].clamp(min=1e-4), sigma) * _self_energy_1d(p[:, 3].clamp(min=1e-4), sigma)
    eg = _self_energy_1d(g[:, 2].clamp(min=1e-4), sigma) * _self_energy_1d(g[:, 3].clamp(min=1e-4), sigma)
    ratio = inter_out / (ep + eg - inter_out).clamp(min=1e-12)
    return ratio.clamp(0.0, 1.0) if clamp_output else ratio


def _scale_to_px(p: torch.Tensor, g: torch.Tensor, selected_stride: torch.Tensor, dtype: torch.dtype):
    pf = p.to(dtype)
    gf = g.to(dtype)
    st = selected_stride.to(dtype).reshape(-1)
    p_px = pf.clone()
    g_px = gf.clone()
    p_px[:, :4] = pf[:, :4] * st[:, None]
    g_px[:, :4] = gf[:, :4] * st[:, None]
    return p_px, g_px


def h2q_similarity_composite(
    p: torch.Tensor,
    g: torch.Tensor,
    selected_stride: torch.Tensor,
    kappa0: float = 0.06,
    sigma_obs_px: float = 0.35,
    kappa_coarse: float = 0.50,
    w_fine: float = 0.60,
    seg_sigma: float = 4.0,
    pts_per_seg: int = 8,
    dtype: torch.dtype = torch.float32,
    clamp_output: bool = True,
    res_stats: dict | None = None,
) -> torch.Tensor:
    """GT-anchored multi-scale support similarity (H2Q) using verified composite Gauss-Legendre.

    NOTE: Bandwidths are anchored to GT area L_g = sqrt(gw*gh), so H2Q is directional
    (not globally symmetric under pred<->GT swap when areas differ), while stationary
    with similarity == 1 and grad == 0 at p == g.
    """
    if p.shape[0] == 0:
        return torch.empty((0, 1), device=p.device, dtype=dtype)
    ctx = torch.amp.autocast("cuda", enabled=False) if p.is_cuda else torch.enable_grad()
    with ctx:
        p_px, g_px = _scale_to_px(p, g, selected_stride, dtype)
        l_g_px = torch.sqrt(g_px[:, 2].clamp(min=1e-4) * g_px[:, 3].clamp(min=1e-4)).detach()
        sigma_fine_px = torch.sqrt((kappa0 * l_g_px) ** 2 + sigma_obs_px**2)
        sigma_coarse_px = (kappa_coarse * l_g_px).clamp(min=sigma_obs_px)
        s_fine = sym_tanimoto_composite(
            p_px, g_px, sigma_fine_px, seg_sigma=seg_sigma, pts_per_seg=pts_per_seg,
            clamp_output=clamp_output, res_stats=res_stats,
        )
        s_coarse = sym_tanimoto_composite(
            p_px, g_px, sigma_coarse_px, seg_sigma=seg_sigma, pts_per_seg=pts_per_seg,
            clamp_output=clamp_output, res_stats=res_stats,
        )
        sim = w_fine * s_fine + (1.0 - w_fine) * s_coarse
        return (sim.clamp(0.0, 1.0) if clamp_output else sim).unsqueeze(-1)


def pixel_footprint_similarity_composite(
    p: torch.Tensor,
    g: torch.Tensor,
    selected_stride: torch.Tensor,
    seg_sigma: float = 4.0,
    pts_per_seg: int = 8,
    dtype: torch.dtype = torch.float32,
    clamp_output: bool = True,
    res_stats: dict | None = None,
) -> torch.Tensor:
    """Symmetric fixed-bandwidth pixel-footprint overlap S_delta with composite Gauss-Legendre."""
    if p.shape[0] == 0:
        return torch.empty((0, 1), device=p.device, dtype=dtype)
    ctx = torch.amp.autocast("cuda", enabled=False) if p.is_cuda else torch.enable_grad()
    with ctx:
        p_px, g_px = _scale_to_px(p, g, selected_stride, dtype)
        sigma = torch.full((p_px.shape[0],), SIGMA_DELTA_PX, device=p_px.device, dtype=dtype)
        sim = sym_tanimoto_composite(
            p_px, g_px, sigma, seg_sigma=seg_sigma, pts_per_seg=pts_per_seg,
            max_segs_per_axis=512, clamp_output=clamp_output, res_stats=res_stats,
        )
        return sim.unsqueeze(-1)


def h2q_similarity_legacy_m(
    p: torch.Tensor,
    g: torch.Tensor,
    selected_stride: torch.Tensor,
    m: int = 24,
    dtype: torch.dtype = torch.float32,
    clamp_output: bool = True,
) -> torch.Tensor:
    if p.shape[0] == 0:
        return torch.empty((0, 1), device=p.device, dtype=dtype)
    ctx = torch.amp.autocast("cuda", enabled=False) if p.is_cuda else torch.enable_grad()
    with ctx:
        p_px, g_px = _scale_to_px(p, g, selected_stride, dtype)
        l_g_px = torch.sqrt(g_px[:, 2].clamp(min=1e-4) * g_px[:, 3].clamp(min=1e-4)).detach()
        sigma_fine_px = torch.sqrt((0.06 * l_g_px) ** 2 + 0.35**2)
        sigma_coarse_px = (0.50 * l_g_px).clamp(min=0.35)
        sim = 0.60 * sym_tanimoto_legacy_m(p_px, g_px, sigma_fine_px, m=m, clamp_output=clamp_output) + 0.40 * sym_tanimoto_legacy_m(
            p_px, g_px, sigma_coarse_px, m=m, clamp_output=clamp_output
        )
        return (sim.clamp(0.0, 1.0) if clamp_output else sim).unsqueeze(-1)


def pixel_footprint_similarity_legacy_m(
    p: torch.Tensor,
    g: torch.Tensor,
    selected_stride: torch.Tensor,
    m: int = 24,
    dtype: torch.dtype = torch.float32,
    clamp_output: bool = True,
) -> torch.Tensor:
    if p.shape[0] == 0:
        return torch.empty((0, 1), device=p.device, dtype=dtype)
    ctx = torch.amp.autocast("cuda", enabled=False) if p.is_cuda else torch.enable_grad()
    with ctx:
        p_px, g_px = _scale_to_px(p, g, selected_stride, dtype)
        sigma = torch.full((p_px.shape[0],), SIGMA_DELTA_PX, device=p_px.device, dtype=dtype)
        sim = sym_tanimoto_legacy_m(p_px, g_px, sigma, m=m, clamp_output=clamp_output)
        return sim.unsqueeze(-1)


def vfl_elementwise_true(
    logits: torch.Tensor,
    quality: torch.Tensor,
    alpha: float = 0.75,
    gamma: float = 2.0,
) -> torch.Tensor:
    """True VarifocalNet elementwise loss: NO .detach() on p^gamma; quality target is stop-grad."""
    calc_dtype = torch.float64 if logits.dtype == torch.float64 else torch.float32
    z = logits.to(calc_dtype)
    q = quality.detach().to(calc_dtype)
    p = z.sigmoid()
    weight = torch.where(q > 0, q, alpha * p.pow(gamma))
    loss = F.binary_cross_entropy_with_logits(z, q, reduction="none") * weight
    return loss.to(logits.dtype)


def vfl_elementwise_legacy_detached(
    logits: torch.Tensor,
    quality: torch.Tensor,
    alpha: float = 0.75,
    gamma: float = 2.0,
) -> torch.Tensor:
    """Legacy Stage-2 detached VFL (kept ONLY for M2 gradient replay audit of s17)."""
    calc_dtype = torch.float64 if logits.dtype == torch.float64 else torch.float32
    z = logits.to(calc_dtype)
    q = quality.detach().to(calc_dtype)
    p_det = z.detach().sigmoid()
    weight = torch.where(q > 0, q, alpha * p_det.pow(gamma))
    loss = F.binary_cross_entropy_with_logits(z, q, reduction="none") * weight
    return loss.to(logits.dtype)


def obb_xywhr_to_corners(xywhr: torch.Tensor) -> torch.Tensor:
    """Convert (N, 5) [cx, cy, w, h, rad] to (N, 4, 2) corners."""
    cx, cy = xywhr[:, 0:1], xywhr[:, 1:2]
    hw, hh = 0.5 * xywhr[:, 2:3].clamp(min=1e-4), 0.5 * xywhr[:, 3:4].clamp(min=1e-4)
    c, s = torch.cos(xywhr[:, 4:5]), torch.sin(xywhr[:, 4:5])
    dx = torch.cat([-hw, hw, hw, -hw], dim=1)
    dy = torch.cat([-hh, -hh, hh, hh], dim=1)
    x = cx + dx * c - dy * s
    y = cy + dx * s + dy * c
    return torch.stack([x, y], dim=-1)


@torch.no_grad()
def obb_intersects_any_gt_sat(
    pred_xywhr: torch.Tensor,
    gt_xywhr: torch.Tensor,
    eps: float = 1e-4,
    chunk_a: int = 2048,
) -> torch.Tensor:
    """Exact conservative Separating-Axis Test (SAT) between (A, 5) preds and (G, 5) protected GTs.

    Returns bool tensor (A,) where True means pred_a intersects or touches (within eps) at least
    one GT box, and False guarantees a strict separating axis exists from ALL GT boxes (safe N_far).
    """
    a_n = pred_xywhr.shape[0]
    g_n = gt_xywhr.shape[0]
    if a_n == 0:
        return torch.zeros((0,), dtype=torch.bool, device=pred_xywhr.device)
    if g_n == 0:
        return torch.zeros((a_n,), dtype=torch.bool, device=pred_xywhr.device)

    pf = pred_xywhr.detach().float()
    gf = gt_xywhr.detach().float()
    g_corners = obb_xywhr_to_corners(gf)  # (G, 4, 2)
    g_axes_x = torch.stack([torch.cos(gf[:, 4]), torch.sin(gf[:, 4])], dim=-1)  # (G, 2)
    g_axes_y = torch.stack([-torch.sin(gf[:, 4]), torch.cos(gf[:, 4])], dim=-1)  # (G, 2)
    g_min_x = g_corners[:, :, 0].min(dim=1).values
    g_max_x = g_corners[:, :, 0].max(dim=1).values
    g_min_y = g_corners[:, :, 1].min(dim=1).values
    g_max_y = g_corners[:, :, 1].max(dim=1).values

    out = torch.zeros((a_n,), dtype=torch.bool, device=pred_xywhr.device)
    for a0 in range(0, a_n, chunk_a):
        p_sub = pf[a0 : a0 + chunk_a]
        p_corners = obb_xywhr_to_corners(p_sub)  # (B, 4, 2)

        # Fast AABB rejection first (conservative by eps)
        p_min_x = p_corners[:, :, 0].min(dim=1).values[:, None]
        p_max_x = p_corners[:, :, 0].max(dim=1).values[:, None]
        p_min_y = p_corners[:, :, 1].min(dim=1).values[:, None]
        p_max_y = p_corners[:, :, 1].max(dim=1).values[:, None]
        aabb_hit = (
            (p_max_x + eps >= g_min_x[None, :])
            & (g_max_x[None, :] + eps >= p_min_x)
            & (p_max_y + eps >= g_min_y[None, :])
            & (g_max_y[None, :] + eps >= p_min_y)
        )  # (B, G)
        if not aabb_hit.any():
            continue

        # 4 candidate separating axes per (B, G) pair: 2 from pred, 2 from GT
        p_axes_x = torch.stack([torch.cos(p_sub[:, 4]), torch.sin(p_sub[:, 4])], dim=-1)  # (B, 2)
        p_axes_y = torch.stack([-torch.sin(p_sub[:, 4]), torch.cos(p_sub[:, 4])], dim=-1)  # (B, 2)

        # Project corners onto all 4 axes
        # Axes shape: (B, G, 4, 2)
        b_n = p_sub.shape[0]
        axes = torch.stack(
            [
                p_axes_x[:, None, :].expand(b_n, g_n, 2),
                p_axes_y[:, None, :].expand(b_n, g_n, 2),
                g_axes_x[None, :, :].expand(b_n, g_n, 2),
                g_axes_y[None, :, :].expand(b_n, g_n, 2),
            ],
            dim=2,
        )  # (B, G, 4, 2)

        # p_proj: (B, G, 4_axes, 4_corners)
        p_proj = torch.einsum("bck,bgak->bgac", p_corners, axes)
        g_proj = torch.einsum("gck,bgak->bgac", g_corners, axes)

        p_lo = p_proj.min(dim=-1).values
        p_hi = p_proj.max(dim=-1).values
        g_lo = g_proj.min(dim=-1).values
        g_hi = g_proj.max(dim=-1).values

        # Separated on an axis if strictly disjoint by > eps
        separated = ((p_hi + eps < g_lo) | (g_hi + eps < p_lo)).any(dim=-1)  # (B, G)
        intersects = aabb_hit & (~separated)
        out[a0 : a0 + chunk_a] = intersects.any(dim=1)
    return out


def split_yolo26_param_groups(model: nn.Module) -> Dict[str, List[nn.Parameter]]:
    """Disjoint & exhaustive parameter partition for YOLO26n-OBB (OBB26 head).

    Groups: backbone, neck, o2m, o2o_cls, o2o_box, o2o_angle.
    Assumes standard Ultralytics DetectionModel/OBBModel module list `model.model` where
    the final module (index last_idx) is OBB26 and backbone is indices 0..9, neck is 10..last_idx-1.
    """
    groups: Dict[str, List[nn.Parameter]] = {
        "backbone": [],
        "neck": [],
        "o2m": [],
        "o2o_cls": [],
        "o2o_box": [],
        "o2o_angle": [],
    }
    trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    # Detect final head layer index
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
                elif sub.startswith("cv2") or sub.startswith("cv3") or sub.startswith("cv4"):
                    groups["o2m"].append(p)
                elif "one2one" in name:
                    groups["o2o_box"].append(p)
                else:
                    groups["o2m"].append(p)
            elif idx <= 9:
                groups["backbone"].append(p)
            else:
                groups["neck"].append(p)
        else:
            # Generic fallback for synthetic test modules
            if "one2one_cv3" in name or "o2o_cls" in name:
                groups["o2o_cls"].append(p)
            elif "one2one_cv2" in name or "o2o_box" in name:
                groups["o2o_box"].append(p)
            elif "one2one_cv4" in name or "o2o_angle" in name:
                groups["o2o_angle"].append(p)
            elif "o2m" in name or ".cv2." in name or ".cv3." in name or ".cv4." in name:
                groups["o2m"].append(p)
            elif "neck" in name:
                groups["neck"].append(p)
            else:
                groups["backbone"].append(p)

    # Assert disjoint and exhaustive
    total_grouped = sum(len(v) for v in groups.values())
    assert total_grouped == len(seen_ids), f"Partition mismatch: {total_grouped} vs {len(seen_ids)}"
    return groups


def grad_norm_of_params(params: List[nn.Parameter]) -> float:
    grads = [p.grad.detach().float() for p in params if p.grad is not None]
    if not grads:
        return 0.0
    sq = sum(float(g.square().sum().item()) for g in grads)
    return math.sqrt(max(sq, 0.0))


def per_head_clip_grad_norm_(
    model: nn.Module,
    total_budget: float = 10.0,
) -> Dict[str, float]:
    """Per-head gradient clipping: B_shared = B_o2o = total_budget / sqrt(2), so B_A^2 + B_B^2 = total_budget^2."""
    groups = split_yolo26_param_groups(model)
    shared_params = groups["backbone"] + groups["neck"] + groups["o2m"]
    o2o_params = groups["o2o_cls"] + groups["o2o_box"] + groups["o2o_angle"]
    b_each = total_budget / math.sqrt(2.0)

    n_shared_before = grad_norm_of_params(shared_params)
    n_o2o_before = grad_norm_of_params(o2o_params)
    if shared_params:
        torch.nn.utils.clip_grad_norm_(shared_params, max_norm=b_each)
    if o2o_params:
        torch.nn.utils.clip_grad_norm_(o2o_params, max_norm=b_each)
    n_shared_after = grad_norm_of_params(shared_params)
    n_o2o_after = grad_norm_of_params(o2o_params)

    return {
        "budget_each": b_each,
        "shared_before": n_shared_before,
        "shared_after": n_shared_after,
        "o2o_before": n_o2o_before,
        "o2o_after": n_o2o_after,
        "clip_coef_shared": min(1.0, b_each / max(n_shared_before, 1e-12)) if n_shared_before > 0 else 1.0,
        "clip_coef_o2o": min(1.0, b_each / max(n_o2o_before, 1e-12)) if n_o2o_before > 0 else 1.0,
    }


def max_cardinality_max_iou_matching(iou_mat: np.ndarray, thr: float = 0.5) -> Tuple[int, float, List[Tuple[int, int]]]:
    """Exact maximum-cardinality then maximum-total-IoU bipartite matching for edges with IoU >= thr.

    Fixes the 10+IoU counterexample on large graphs by using exact M = max(N, M) + 2 scaling
    (guaranteed exact because max possible total IoU <= min(N, M) < M_scale).
    """
    from scipy.optimize import linear_sum_assignment

    n_pred, n_gt = iou_mat.shape
    if n_pred == 0 or n_gt == 0:
        return 0, 0.0, []
    valid = iou_mat >= thr
    if not valid.any():
        return 0, 0.0, []

    # Prune zero rows/cols for speed
    r_idx = np.flatnonzero(valid.any(axis=1))
    c_idx = np.flatnonzero(valid.any(axis=0))
    sub = iou_mat[np.ix_(r_idx, c_idx)].astype(np.float64)
    sub_valid = sub >= thr
    k = max(sub.shape[0], sub.shape[1])
    m_scale = float(k + 2)

    # Pad to square (n_r + n_c) or use rectangular cost where unmatched edges have cost 0
    # Minimizing cost: valid edge gets -(m_scale + iou), invalid edge gets 0 (unmatched dummy option!)
    nr, nc = sub.shape
    cost = np.zeros((nr + nc, nr + nc), dtype=np.float64)
    cost[:nr, :nc] = np.where(sub_valid, -(m_scale + sub), 0.0)
    # Note: bottom-right and off-blocks stay 0.0, representing leaving rows/cols unmatched for free!
    row_ind, col_ind = linear_sum_assignment(cost)
    pairs = []
    total_iou = 0.0
    for r, c in zip(row_ind, col_ind):
        if r < nr and c < nc and sub_valid[r, c]:
            pairs.append((int(r_idx[r]), int(c_idx[c])))
            total_iou += float(sub[r, c])
    return len(pairs), total_iou, pairs


def self_test():
    torch.manual_seed(0)
    # 1. Exact VFL analytical derivative & finite-difference suite (20 combos + extremes + empty pos)
    z0 = torch.tensor([0.0], dtype=torch.float64, requires_grad=True)
    q0 = torch.zeros_like(z0)
    l0 = vfl_elementwise_true(z0, q0)
    (g0,) = torch.autograd.grad(l0.sum(), z0)
    expected0 = 0.75 * (0.5**3 + 2.0 * (0.5**2) * 0.5 * math.log(2.0))
    assert abs(g0.item() - expected0) < 1e-12, f"VFL grad at 0 wrong: {g0.item()} vs {expected0}"

    # Verify legacy detached gives 0.09375 (confirming bug detection)
    z0_b = torch.tensor([0.0], dtype=torch.float64, requires_grad=True)
    (g0_b,) = torch.autograd.grad(vfl_elementwise_legacy_detached(z0_b, q0).sum(), z0_b)
    assert abs(g0_b.item() - 0.09375) < 1e-12

    max_vfl_err = 0.0
    for z_val in (-20.0, -3.0, 0.0, 2.0, 20.0):
        for q_val in (0.0, 0.1, 0.7, 1.0):
            zt = torch.tensor([z_val], dtype=torch.float64, requires_grad=True)
            qt = torch.tensor([q_val], dtype=torch.float64)
            loss = vfl_elementwise_true(zt, qt)
            assert torch.isfinite(loss).all()
            (gz,) = torch.autograd.grad(loss.sum(), zt)
            assert torch.isfinite(gz).all()
            p = 1.0 / (1.0 + math.exp(-z_val))
            if q_val > 0:
                ana = q_val * (p - q_val)
            else:
                sp = math.log1p(math.exp(z_val)) if z_val < 20 else z_val + math.exp(-z_val)
                ana = 0.75 * (p**2) * (p + 2.0 * (1.0 - p) * sp)
            max_vfl_err = max(max_vfl_err, abs(gz.item() - ana))
    assert max_vfl_err < 1e-11, f"VFL analytical max err too high: {max_vfl_err}"

    # 2. Composite Quadrature Full-Domain Stress Suite (2..128 + extreme 2x64 vs 4x128 + 160x160 out-of-range)
    # Compare seg_sigma=4.0 (FP32, unclamped) against converged seg_sigma=1.0 (FP64, unclamped)
    stress_cases = [
        # (gw, gh, pw, ph, dx, dy, dth)
        (2.0, 2.0, 2.0, 2.0, 0.0, 0.0, 0.0),
        (4.0, 4.0, 4.0, 4.0, 0.0, 0.0, 0.0),
        (4.0, 24.0, 4.0, 24.0, 0.0, 0.0, 0.0),
        (2.0, 64.0, 4.0, 128.0, 0.5, 0.0, 0.0),
        (2.0, 128.0, 2.0, 128.0, 2.0, 0.0, 0.02),
        (4.0, 128.0, 4.0, 128.0, 2.0, 0.0, math.pi / 2),
        (32.0, 64.0, 32.0, 64.0, 0.5, 0.0, 0.2),
        (64.0, 128.0, 64.0, 128.0, 0.5, 0.0, 0.2),
        (128.0, 128.0, 128.0, 128.0, 2.0, 0.0, math.pi / 4),
        (160.0, 160.0, 160.0, 160.0, 1.5, -1.0, 0.35),
        (8.0, 8.0, 24.0, 12.0, 6.0, 3.0, 0.7),  # containment / scale mismatch
        (12.0, 6.0, 12.0, 6.0, 12.5, 0.0, 0.0),  # near-touching
    ]
    st1 = torch.tensor([1.0], dtype=torch.float32)
    st1_64 = torch.tensor([1.0], dtype=torch.float64)
    max_h2q_sim_err = 0.0
    max_h2q_grad_err = 0.0
    max_s_sim_err = 0.0
    max_s_grad_err = 0.0
    res_stats = {}

    for gw, gh, pw, ph, dx, dy, dth in stress_cases:
        g32 = torch.tensor([[100.0, 100.0, gw, gh, 0.1]], dtype=torch.float32)
        p32 = torch.tensor([[100.0 + dx, 100.0 + dy, pw, ph, 0.1 + dth]], dtype=torch.float32, requires_grad=True)
        g64 = g32.double()
        p64 = p32.detach().double().requires_grad_(True)

        # H2Q FP32 seg_sigma=4 vs FP64 seg_sigma=1 (unclamped!)
        s32 = h2q_similarity_composite(p32, g32, st1, seg_sigma=4.0, pts_per_seg=8, dtype=torch.float32, clamp_output=False, res_stats=res_stats)
        (1.0 - s32).sum().backward()
        s64 = h2q_similarity_composite(p64, g64, st1_64, seg_sigma=1.0, pts_per_seg=8, dtype=torch.float64, clamp_output=False)
        (1.0 - s64).sum().backward()
        max_h2q_sim_err = max(max_h2q_sim_err, abs(s32.item() - s64.item()))
        max_h2q_grad_err = max(max_h2q_grad_err, float((p32.grad.double() - p64.grad).abs().max().item()))

        # Identity & stationarity check when p == g
        if (gw, gh) == (pw, ph) and dx == 0.0 and dy == 0.0 and dth == 0.0:
            assert abs(s32.item() - 1.0) < 1e-5, f"H2Q identity fail: {s32.item()}"
            assert p32.grad.abs().max().item() < 1e-5, f"H2Q non-stationary: {p32.grad}"

        # S_delta composite check on subset up to 64x128 (fast CPU test)
        if max(pw, ph) <= 128.0:
            p32_s = p32.detach().clone().requires_grad_(True)
            p64_s = p32.detach().double().requires_grad_(True)
            ss32 = pixel_footprint_similarity_composite(p32_s, g32, st1, seg_sigma=4.0, pts_per_seg=8, dtype=torch.float32, clamp_output=False)
            (1.0 - ss32).sum().backward()
            ss64 = pixel_footprint_similarity_composite(p64_s, g64, st1_64, seg_sigma=2.0, pts_per_seg=8, dtype=torch.float64, clamp_output=False)
            (1.0 - ss64).sum().backward()
            max_s_sim_err = max(max_s_sim_err, abs(ss32.item() - ss64.item()))
            max_s_grad_err = max(max_s_grad_err, float((p32_s.grad.double() - p64_s.grad).abs().max().item()))

    assert max_h2q_sim_err < 1e-4 and max_h2q_grad_err < 1e-4, (max_h2q_sim_err, max_h2q_grad_err)
    assert max_s_sim_err < 1e-4 and max_s_grad_err < 1e-4, (max_s_sim_err, max_s_grad_err)

    # 3. SAT exactness check (touching, rotated overlap, disjoint, empty GT)
    gts = torch.tensor([[10.0, 10.0, 4.0, 4.0, 0.0], [50.0, 50.0, 10.0, 2.0, math.pi / 4]], dtype=torch.float32)
    preds = torch.tensor(
        [
            [10.0, 10.0, 4.0, 4.0, 0.2],       # overlap GT0 -> True
            [14.0, 10.0, 4.0, 4.0, 0.0],       # exact edge touch GT0 -> True (conservative)
            [14.05, 10.0, 4.0, 4.0, 0.0],      # disjoint by 0.05px -> False
            [50.0, 50.0, 2.0, 10.0, -math.pi / 4],  # crossing GT1 -> True
            [55.0, 55.0, 2.0, 2.0, 0.0],       # corner outside rotated GT1 -> False
        ],
        dtype=torch.float32,
    )
    sat = obb_intersects_any_gt_sat(preds, gts).tolist()
    assert sat == [True, True, False, True, False], f"SAT mismatch: {sat}"
    assert obb_intersects_any_gt_sat(preds, torch.zeros((0, 5))).sum().item() == 0

    # 4. Exact 30x30 adversarial matching counterexample (where 10+IoU fails and yields 29 instead of 30!)
    n_adv = 30
    iou_adv = np.zeros((n_adv, n_adv), dtype=np.float64)
    # Chain: pred i matches gt i with 0.51; pred i also matches gt (i+1) with 0.99 for i=0..28
    # Wait: make pred 0..28 match gt 1..29 with 0.99, and pred 0..29 match gt 0..29 with 0.51
    # Optimal cardinality = 30 (diagonal, total IoU = 30*0.51 = 15.3)
    # If scale=10: taking 29 edges of 0.99 gives 29*10.99=318.71 > 30*10.51=315.30 (WRONG!)
    for i in range(n_adv):
        iou_adv[i, i] = 0.51
        if i + 1 < n_adv:
            iou_adv[i, i + 1] = 0.99
    card, tot_iou, _ = max_cardinality_max_iou_matching(iou_adv, thr=0.5)
    assert card == 30, f"Matching failed 30x30 counterexample: got {card}"

    # 5. Per-head clipping budget check (B_A^2 + B_B^2 == 100)
    class DummyModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = nn.Linear(4, 4)
            self.neck = nn.Linear(4, 4)
            self.o2m = nn.Linear(4, 4)
            self.o2o_cls = nn.Linear(4, 4)
            self.o2o_box = nn.Linear(4, 4)
            self.o2o_angle = nn.Linear(4, 4)

    dm = DummyModel()
    for p in dm.parameters():
        p.grad = torch.ones_like(p) * 5.0
    st = per_head_clip_grad_norm_(dm, total_budget=10.0)
    tot_after = math.sqrt(st["shared_after"] ** 2 + st["o2o_after"] ** 2)
    assert abs(tot_after - 10.0) < 1e-4, f"Per-head clip total norm wrong: {tot_after}"

    print(
        f"Q1_MATH_LOSSES SELF-TEST PASSED: "
        f"vfl_err={max_vfl_err:.2e}, "
        f"h2q_sim_err={max_h2q_sim_err:.2e}, h2q_grad_err={max_h2q_grad_err:.2e}, "
        f"s_sim_err={max_s_sim_err:.2e}, s_grad_err={max_s_grad_err:.2e}, "
        f"sat={sat}, match30={card}, clip_tot={tot_after:.4f}, buckets={len(res_stats)}"
    )


if __name__ == "__main__":
    self_test()
