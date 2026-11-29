"""Round-1 L4 5-Arm From-Scratch Tournament (6.4 GFLOPs identical, val ONLY).

Arms (all share identical COCO init yolo26n.pt, RECIPE_C11, A2 assigner, seed=4):
  - C0_baseline          : ProbIoU(floor=0.01)
  - C1_floor             : ProbIoU(floor=0.64 / stride^2)  [1-line strong control]
  - H1_erf_sym           : Symmetric observability Tanimoto Soft-IoU (proven S(g,g)=1, grad=0)
  - H2_tal_sym_aligned   : H1_erf_sym synchronized in BOTH TAL (align_metric + target_scores) and regression
  - H3_o2m_to_o2o_distill: Baseline + sparse 3x3 local-peak self-distillation o2m -> o2o (+0 FLOPs inference)

Strict integrity:
  - Test-set firewall: NEVER touches test images/labels; evaluates ONLY on val (936 imgs, 12,003 GT)
    via official scripts/c11/c11_pipeline.py (aitodr_evalkit.py) for both e2e and nms heads.
"""

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

_GL_CACHE = {}


def _gl_nodes_weights(m: int, device: torch.device, dtype: torch.dtype):
    key = (m, device, dtype)
    if key not in _GL_CACHE:
        nodes, weights = np.polynomial.legendre.leggauss(m)
        t_nodes = torch.tensor(0.5 * nodes, device=device, dtype=dtype)
        t_weights = torch.tensor(0.5 * weights, device=device, dtype=dtype)
        _GL_CACHE[key] = (t_nodes, t_weights)
    return _GL_CACHE[key]


def _self_energy_1d(length: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
    """Exact 1D self-convolution energy int_{-L/2}^{L/2} (1_[-L/2,L/2] * N(0, sigma^2))(u) du."""
    s = sigma.clamp(min=1e-6)
    a = length / (math.sqrt(2.0) * s)
    return (length * torch.erf(a) + math.sqrt(2.0 / math.pi) * s * (torch.exp(-a * a) - 1.0)).clamp(min=1e-12)


def _cross_energy_2d(p: torch.Tensor, g: torch.Tensor, sigma: torch.Tensor, m: int = 8) -> torch.Tensor:
    """Gauss-Legendre 2D cross-energy int_{x in P} (1_G * N(0, sigma^2 I))(x) dx.

    p, g: (N, 5) in isotropic coordinates (same unit as sigma: either stride units or pixel units).
    sigma: (N,) bandwidth in the exact same coordinate units as p, g.
    """
    nodes, weights = _gl_nodes_weights(m, p.device, p.dtype)
    px, py, pw, ph, pt = p[:, 0], p[:, 1], p[:, 2].clamp(min=1e-4), p[:, 3].clamp(min=1e-4), p[:, 4]
    gx, gy, gw, gh, gt = g[:, 0], g[:, 1], g[:, 2].clamp(min=1e-4), g[:, 3].clamp(min=1e-4), g[:, 4]

    dx = px - gx
    dy = py - gy
    cg, sg = torch.cos(gt), torch.sin(gt)
    cx = dx * cg + dy * sg
    cy = -dx * sg + dy * cg

    dth = pt - gt
    cd, sd = torch.cos(dth), torch.sin(dth)

    u = nodes.view(1, m, 1) * pw.view(-1, 1, 1)
    v = nodes.view(1, 1, m) * ph.view(-1, 1, 1)
    xg = cx.view(-1, 1, 1) + u * cd.view(-1, 1, 1) - v * sd.view(-1, 1, 1)
    yg = cy.view(-1, 1, 1) + u * sd.view(-1, 1, 1) + v * cd.view(-1, 1, 1)

    denom = (math.sqrt(2.0) * sigma.clamp(min=1e-6)).view(-1, 1, 1)
    hw = 0.5 * gw.view(-1, 1, 1)
    hh = 0.5 * gh.view(-1, 1, 1)
    kx = 0.5 * (torch.erf((hw - xg) / denom) + torch.erf((hw + xg) / denom))
    ky = 0.5 * (torch.erf((hh - yg) / denom) + torch.erf((hh + yg) / denom))

    w2d = weights.view(1, m, 1) * weights.view(1, 1, m)
    return (w2d * kx * ky).sum(dim=(1, 2)) * (pw * ph)


def sym_tanimoto_soft_iou(p: torch.Tensor, g: torch.Tensor, sigma: torch.Tensor, m: int = 8) -> torch.Tensor:
    """Symmetric Gaussian-smoothed Tanimoto Soft-IoU in [0, 1] with exact optimum S(g, g) = 1, grad = 0."""
    inter = _cross_energy_2d(p, g, sigma, m=m)
    ep = _self_energy_1d(p[:, 2].clamp(min=1e-4), sigma) * _self_energy_1d(p[:, 3].clamp(min=1e-4), sigma)
    eg = _self_energy_1d(g[:, 2].clamp(min=1e-4), sigma) * _self_energy_1d(g[:, 3].clamp(min=1e-4), sigma)
    union = (ep + eg - inter).clamp(min=1e-12)
    return (inter / union).clamp(0.0, 1.0)


def sym_erf_obs_similarity(
    p: torch.Tensor,
    g: torch.Tensor,
    selected_stride: torch.Tensor,
    kappa0: float = 0.06,
    sigma_obs_px: float = 0.35,
    kappa_coarse: float = 0.50,
    w_fine: float = 0.60,
    m: int = 8,
) -> torch.Tensor:
    """Observability-regulated symmetric multi-scale Soft-IoU.

    Invariant to coordinate scaling: if (p, g) are in stride units, selected_stride is the cell stride (e.g. 8/16/32);
    if (p, g) are already in pixel units (as in TAL), pass selected_stride = ones_like(g[:, 0]).
    Returns shape (N, 1) in float32.
    """
    if p.shape[0] == 0:
        return torch.empty((0, 1), device=p.device, dtype=torch.float32)

    with torch.amp.autocast("cuda", enabled=False) if p.is_cuda else torch.no_grad() if not p.requires_grad else torch.enable_grad():
        pf = p.float()
        gf = g.float()
        st = selected_stride.float().reshape(-1)
        # Convert to physical pixel units for exact scale invariance
        p_px = pf.clone()
        g_px = gf.clone()
        p_px[:, :4] = pf[:, :4] * st[:, None]
        g_px[:, :4] = gf[:, :4] * st[:, None]

        # Characteristic GT scale in pixels (detached so sigma does not game GT scale)
        l_g_px = torch.sqrt((g_px[:, 2].clamp(min=1e-4) * g_px[:, 3].clamp(min=1e-4))).detach()
        sigma_fine_px = torch.sqrt((kappa0 * l_g_px) ** 2 + sigma_obs_px**2)
        sigma_coarse_px = (kappa_coarse * l_g_px).clamp(min=sigma_obs_px)

        sim_fine = sym_tanimoto_soft_iou(p_px, g_px, sigma_fine_px, m=m)
        sim_coarse = sym_tanimoto_soft_iou(p_px, g_px, sigma_coarse_px, m=m)
        sim = w_fine * sim_fine + (1.0 - w_fine) * sim_coarse
        return sim.clamp(0.0, 1.0).unsqueeze(-1)


def compute_o2m_to_o2o_peak_distill(
    one2many: dict,
    one2one: dict,
    o2o_weight: float,
    conf_thr: float = 0.20,
    lambda_distill: float = 0.25,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sparse 3x3 local-peak self-distillation from detached o2m teacher -> o2o student.

    Only distills at 3x3 local spatial maxima of o2m class probability so 1-to-1 sparsity is preserved.
    Weights higher on tiny-object P3 stride-8 level (1.0, 0.5, 0.25).
    Returns (distill_box, distill_cls, distill_ang) scalar tensors.
    """
    feats = one2many["feats"]
    s_t_all = one2many["scores"].detach()  # (B, nc, A)
    b_t_all = one2many["boxes"].detach()   # (B, 4*reg_max, A)
    a_t_all = one2many["angle"].detach()   # (B, 1, A)

    s_s_all = one2one["scores"]
    b_s_all = one2one["boxes"]
    a_s_all = one2one["angle"]

    device = s_s_all.device
    zero = s_s_all.sum() * 0.0
    lvl_weights = (1.0, 0.5, 0.25)

    d_box_sum = zero
    d_cls_sum = zero
    d_ang_sum = zero
    w_norm = 0.0

    offset = 0
    for idx, f in enumerate(feats):
        bsz, _, h, w = f.shape
        n_a = h * w
        lw = lvl_weights[idx] if idx < len(lvl_weights) else 0.25

        s_t = s_t_all[:, :, offset : offset + n_a]
        b_t = b_t_all[:, :, offset : offset + n_a]
        a_t = a_t_all[:, :, offset : offset + n_a]
        s_s = s_s_all[:, :, offset : offset + n_a]
        b_s = b_s_all[:, :, offset : offset + n_a]
        a_s = a_s_all[:, :, offset : offset + n_a]
        offset += n_a

        p_t_cls = s_t.sigmoid()
        p_max = p_t_cls.max(dim=1, keepdim=True).values.view(bsz, 1, h, w)
        pooled = F.max_pool2d(p_max, kernel_size=3, stride=1, padding=1)
        is_peak = ((p_max >= pooled - 1e-7) & (p_max > conf_thr)).view(bsz, n_a)

        if not is_peak.any():
            continue

        # Gather peak positions: (K, C)
        pw = p_max.view(bsz, n_a)[is_peak].detach() * lw  # (K,)
        w_sum = pw.sum().clamp(min=1e-6)

        # Classification soft-target BCE at sparse peaks
        st_pk = s_t.permute(0, 2, 1)[is_peak]  # (K, nc)
        ss_pk = s_s.permute(0, 2, 1)[is_peak]  # (K, nc)
        cls_l = F.binary_cross_entropy_with_logits(ss_pk, st_pk.sigmoid(), reduction="none").mean(dim=-1)
        d_cls_sum = d_cls_sum + (cls_l * pw).sum() / w_sum

        # Box distribution SmoothL1 at sparse peaks
        bt_pk = b_t.permute(0, 2, 1)[is_peak]
        bs_pk = b_s.permute(0, 2, 1)[is_peak]
        box_l = F.smooth_l1_loss(bs_pk, bt_pk, reduction="none", beta=0.5).mean(dim=-1)
        d_box_sum = d_box_sum + (box_l * pw).sum() / w_sum

        # Angle periodic alignment sin^2(2*dtheta) at sparse peaks
        at_pk = a_t.permute(0, 2, 1)[is_peak].squeeze(-1)
        as_pk = a_s.permute(0, 2, 1)[is_peak].squeeze(-1)
        dth = as_pk - at_pk
        dth = dth - torch.round(dth / math.pi) * math.pi
        ang_l = torch.sin(2.0 * dth) ** 2
        d_ang_sum = d_ang_sum + (ang_l * pw).sum() / w_sum

        w_norm += 1.0

    if w_norm == 0.0:
        return zero, zero, zero

    scale = lambda_distill * float(o2o_weight) / w_norm
    return d_box_sum * scale, d_cls_sum * scale, d_ang_sum * scale


def patch_round1_arm(arm: str):
    """Apply clean monkey-patches for Round-1 arms; returns restore() callable."""
    import ultralytics.utils.loss as uloss
    import ultralytics.utils.tal as utal

    orig_rb_forward = uloss.RotatedBboxLoss.forward
    orig_tal_iou = utal.RotatedTaskAlignedAssigner.iou_calculation
    orig_e2e_call = uloss.E2ELoss.__call__

    if arm in ("C1_floor", "H1_erf_sym", "H2_tal_sym_aligned"):
        def rb_forward(self, pred_dist, pred_bboxes, anchor_points, target_bboxes, target_scores, target_scores_sum, fg_mask, imgsz, stride):
            orig_prob = uloss.probiou
            stride_b = stride.reshape(1, -1).expand(pred_bboxes.shape[0], -1)
            selected_stride = stride_b[fg_mask]
            if arm == "C1_floor":
                def custom_prob(obb1, obb2, eps=1e-7, floor=0.01):
                    f = (0.64 / (selected_stride.to(obb1.dtype).clamp(min=1.0) ** 2)).unsqueeze(-1)
                    return orig_prob(obb1, obb2, eps=eps, floor=f)
            else:
                def custom_prob(obb1, obb2, eps=1e-7, floor=0.01):
                    return sym_erf_obs_similarity(obb1, obb2, selected_stride).to(obb1.dtype)
            uloss.probiou = custom_prob
            try:
                return orig_rb_forward(self, pred_dist, pred_bboxes, anchor_points, target_bboxes, target_scores, target_scores_sum, fg_mask, imgsz, stride)
            finally:
                uloss.probiou = orig_prob

        uloss.RotatedBboxLoss.forward = rb_forward

    if arm == "H2_tal_sym_aligned":
        def tal_sym_iou(self, gt_bboxes, pd_bboxes):
            if gt_bboxes.shape[0] == 0:
                return torch.empty((0,), device=pd_bboxes.device, dtype=pd_bboxes.dtype)
            ones_stride = torch.ones((gt_bboxes.shape[0],), device=pd_bboxes.device, dtype=torch.float32)
            with torch.no_grad():
                sim = sym_erf_obs_similarity(pd_bboxes, gt_bboxes, ones_stride).squeeze(-1)
            return sim.to(pd_bboxes.dtype).clamp_(0.0, 1.0)

        utal.RotatedTaskAlignedAssigner.iou_calculation = tal_sym_iou

    if arm == "H3_o2m_to_o2o_distill":
        def e2e_call_distill(self, preds, batch):
            parsed = self.one2many.parse_output(preds)
            one2many, one2one = parsed["one2many"], parsed["one2one"]
            loss_o2m = self.one2many.loss(one2many, batch)
            loss_o2o = self.one2one.loss(one2one, batch)
            total = loss_o2m[0] * self.o2m + loss_o2o[0] * self.o2o
            d_box, d_cls, d_ang = compute_o2m_to_o2o_peak_distill(one2many, one2one, self.o2o)
            bsz = one2one["angle"].shape[0]
            distill_vec = torch.stack([
                d_box * self.one2one.hyp.box,
                d_cls * self.one2one.hyp.cls,
                d_box * 0.0,
                d_ang * self.one2one.hyp.angle,
            ]) * bsz
            return total + distill_vec, loss_o2o[1]

        uloss.E2ELoss.__call__ = e2e_call_distill

    def restore():
        uloss.RotatedBboxLoss.forward = orig_rb_forward
        utal.RotatedTaskAlignedAssigner.iou_calculation = orig_tal_iou
        uloss.E2ELoss.__call__ = orig_e2e_call

    return restore


def eval_val_official(weights: Path, val_images: Path, val_labels: Path, out_dir: Path, heads=("e2e", "nms")) -> dict:
    """Official AI-TOD-R val-only evaluation via scripts/c11/c11_pipeline.py."""
    import aitodr_data as ad
    import c11_pipeline as cp

    xv = ad.xview_stems()
    exclude = xv["trainval"] | xv["test"]
    res = {}
    for head in heads:
        out_json = out_dir / f"eval_val_{head}.json"
        st = cp.predict_and_eval(
            weights,
            val_labels,
            val_images,
            out_json,
            head=head,
            version="oc",
            exclude_stems=exclude,
            save_dota_dir=None,
        )
        res[head] = {k: float(st[k]) for k in ("AP", "AP50", "AP75", "AP_vt", "AP_t", "AP_s", "AP_m") if k in st}
    return res


def self_test():
    torch.manual_seed(0)
    # 1. Exact GT stationarity at 4x4 px (stride 8 -> 0.5x0.5 stride units)
    g = torch.tensor([[12.5, 12.5, 0.5, 0.5, 0.3]], dtype=torch.float32)
    p = g.clone().detach().requires_grad_(True)
    st = torch.tensor([8.0], dtype=torch.float32)
    sim = sym_erf_obs_similarity(p, g, st)
    assert sim.shape == (1, 1), sim.shape
    assert sim.item() > 0.9998, f"Expected ~1.0 at exact 4x4 GT, got {sim.item()}"
    (1.0 - sim).sum().backward()
    assert torch.isfinite(p.grad).all() and p.grad.abs().max().item() < 2e-3, f"Non-stationary at 4x4 GT: {p.grad}"

    # 2. Stride / pixel invariance (critical for H2 TAL=pixel vs loss=stride)
    g_px = g.clone(); g_px[:, :4] *= 8.0
    p_off = torch.tensor([[12.625, 12.4375, 0.625, 0.375, 0.5]], dtype=torch.float32)
    p_off_px = p_off.clone(); p_off_px[:, :4] *= 8.0
    s_stride = sym_erf_obs_similarity(p_off, g, torch.tensor([8.0]))
    s_pixel = sym_erf_obs_similarity(p_off_px, g_px, torch.tensor([1.0]))
    assert torch.allclose(s_stride, s_pixel, atol=1e-5), (s_stride, s_pixel)

    # 3. Off-GT gradient signs all point toward GT
    p2 = p_off.clone().detach().requires_grad_(True)
    (1.0 - sym_erf_obs_similarity(p2, g, torch.tensor([8.0]))).sum().backward()
    gr = p2.grad[0].tolist()
    assert gr[0] > 0 and gr[1] < 0 and gr[2] > 0 and gr[3] < 0 and gr[4] > 0, f"Wrong grad signs: {gr}"

    # 4. Empty tensor safety (for TAL empty candidates)
    s_empty = sym_erf_obs_similarity(torch.zeros((0, 5)), torch.zeros((0, 5)), torch.zeros((0,)))
    assert s_empty.shape == (0, 1)

    # 5. H3 sparse 3x3 peak distillation forward + backward
    feats = [torch.zeros((2, 64, 10, 10)), torch.zeros((2, 128, 5, 5)), torch.zeros((2, 256, 3, 3))]
    n_a = 100 + 25 + 9
    o2m = {
        "feats": feats,
        "scores": torch.randn((2, 8, n_a)) * 2.0,
        "boxes": torch.randn((2, 4, n_a)),
        "angle": torch.randn((2, 1, n_a)),
    }
    o2o = {
        "feats": feats,
        "scores": torch.randn((2, 8, n_a), requires_grad=True),
        "boxes": torch.randn((2, 4, n_a), requires_grad=True),
        "angle": torch.randn((2, 1, n_a), requires_grad=True),
    }
    db, dc, da = compute_o2m_to_o2o_peak_distill(o2m, o2o, o2o_weight=0.5)
    (db + dc + da).backward()
    assert torch.isfinite(db) and torch.isfinite(dc) and torch.isfinite(da)
    assert torch.isfinite(o2o["scores"].grad).all() and o2o["scores"].grad.abs().sum() > 0
    assert torch.isfinite(o2o["boxes"].grad).all() and o2o["boxes"].grad.abs().sum() > 0
    assert torch.isfinite(o2o["angle"].grad).all() and o2o["angle"].grad.abs().sum() > 0
    print(f"ROUND1 self-test PASSED: 4x4_GT_sim={sim.item():.6f}, max|grad|={p.grad.abs().max().item():.2e}, stride_inv=OK, H3_distill=OK")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--repo", default="/content/stage_repo")
    p.add_argument("--data", default="/content/aitodr/yolo_woX/aitodr.yaml")
    p.add_argument("--val-images", default="/content/aitodr/yolo_woX/images/val")
    p.add_argument("--val-labels", default="/content/aitodr/labels_dota_val")
    p.add_argument(
        "--arm",
        choices=["C0_baseline", "C1_floor", "H1_erf_sym", "H2_tal_sym_aligned", "H3_o2m_to_o2o_distill"],
    )
    p.add_argument("--seed", type=int, default=4)
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--out", default="/content/q1_round1_l4")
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

    if ultralytics.__version__ != "8.4.174":
        raise RuntimeError(f"Expected ultralytics==8.4.174, got {ultralytics.__version__}")

    out_dir = Path(a.out) / f"{a.arm}_s{a.seed}_ep{a.epochs}"
    out_dir.mkdir(parents=True, exist_ok=True)

    recipe = dict(RECIPE_C11)
    recipe.update(epochs=a.epochs, val=False, plots=False, exist_ok=True)
    meta = dict(
        arm=a.arm,
        seed=a.seed,
        epochs=a.epochs,
        model_cfg="yolo26n-obb.yaml",
        init_weights="yolo26n.pt",
        assigner_arm="A2",
        recipe=recipe,
        test_access=False,
    )
    (out_dir / "protocol.json").write_text(json.dumps(meta, indent=2))

    ca.apply_arm("A2")
    restore = patch_round1_arm(a.arm)
    t0 = time.monotonic()
    completed_epochs = {"n": 0}

    def on_ep_end(trainer):
        completed_epochs["n"] = trainer.epoch + 1

    try:
        model = YOLO("yolo26n-obb.yaml").load("yolo26n.pt")
        model.add_callback("on_train_epoch_end", on_ep_end)
        model.train(data=a.data, seed=a.seed, project=str(out_dir), name="train", device=0, **recipe)
        train_sec = time.monotonic() - t0
    finally:
        restore()
        ca.remove_patch()

    last_pt = out_dir / "train/weights/last.pt"
    t_eval = time.monotonic()
    eval_res = eval_val_official(last_pt, Path(a.val_images), Path(a.val_labels), out_dir)
    eval_sec = time.monotonic() - t_eval

    comp = dict(
        arm=a.arm,
        seed=a.seed,
        epochs=completed_epochs["n"],
        complete=completed_epochs["n"] == a.epochs,
        train_seconds=round(train_sec, 1),
        eval_seconds=round(eval_sec, 1),
        eval_val=eval_res,
    )
    (out_dir / "completion.json").write_text(json.dumps(comp, indent=2))
    print(f"ROUND1_ARM_DONE {a.arm} s{a.seed} ep={completed_epochs['n']}:", json.dumps(eval_res), flush=True)


if __name__ == "__main__":
    main()
