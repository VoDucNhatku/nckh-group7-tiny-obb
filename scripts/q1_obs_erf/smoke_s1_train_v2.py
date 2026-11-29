"""Stage S1: Single-variable causal comparison on val ONLY (test never accessed).

Compares four arms from identical initialization (c11_A2_s{seed}/weights/last.pt),
identical assignment (A2), identical optimizer/batches, and fixed e2e weights (o2m=0.1, o2o=0.9):
  - baseline: original Ultralytics ProbIoU (floor=0.01) + angle=1.0
  - floor:    dimensionally consistent ProbIoU (floor=0.64/stride^2) + angle=1.0
  - angle3:   original ProbIoU (floor=0.01) + angle=3.0
  - erf_obs:  observability-regulated rectangular-support overlap (0.6*fine(kappa_obs) + 0.4*coarse) + angle=1.0

Evaluates every finished checkpoint on val using official scripts/c11/aitodr_evalkit.py.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch


def erf_soft_iou_torch(
    p: torch.Tensor,
    g: torch.Tensor,
    kappa: torch.Tensor | float,
    m: int = 8,
    _cache: dict = {},
) -> torch.Tensor:
    """Closed-form Gaussian-smoothed rectangular intersection/union in GT-normalized frame.

    Inputs p, g have shape (N, 5) in any common linear unit (e.g. feature cells pred/target
    after stride normalization) and angle in radians. Normalization by scale=sqrt(g_w*g_h)
    cancels stride exactly while preserving aspect ratio and angle.
    """
    key = (m, p.dtype, p.device)
    if key not in _cache:
        u1d, w1d = np.polynomial.legendre.leggauss(m)
        u1t = torch.tensor(u1d * 0.5, dtype=p.dtype, device=p.device)
        w1t = torch.tensor(w1d * 0.5, dtype=p.dtype, device=p.device)
        uu, vv = torch.meshgrid(u1t, u1t, indexing="ij")
        _cache[key] = (
            uu.reshape(1, -1),
            vv.reshape(1, -1),
            torch.outer(w1t, w1t).reshape(1, -1),
        )
    uu, vv, ww = _cache[key]

    scale = (g[:, 2].clamp_min(1e-6) * g[:, 3].clamp_min(1e-6)).sqrt().detach()
    wg = (g[:, 2].clamp_min(1e-6) / scale).detach()
    hg = (g[:, 3].clamp_min(1e-6) / scale).detach()
    wp = (p[:, 2] / scale).clamp(min=1e-4, max=100.0)
    hp = (p[:, 3] / scale).clamp(min=1e-4, max=100.0)

    c, s = g[:, 4].cos(), g[:, 4].sin()
    dx = (p[:, 0] - g[:, 0]) / scale
    dy = (p[:, 1] - g[:, 1]) / scale
    cx = c * dx + s * dy
    cy = -s * dx + c * dy
    dth = p[:, 4] - g[:, 4]
    ct, st = dth.cos(), dth.sin()

    px = cx[:, None] + (uu * wp[:, None]) * ct[:, None] - (vv * hp[:, None]) * st[:, None]
    py = cy[:, None] + (uu * wp[:, None]) * st[:, None] + (vv * hp[:, None]) * ct[:, None]

    if isinstance(kappa, torch.Tensor):
        rt2k = (math.sqrt(2.0) * kappa).clamp_min(1e-4)[:, None]
    else:
        rt2k = math.sqrt(2.0) * max(float(kappa), 1e-4)

    ix = 0.5 * (torch.erf((wg[:, None] * 0.5 - px) / rt2k) + torch.erf((wg[:, None] * 0.5 + px) / rt2k))
    iy = 0.5 * (torch.erf((hg[:, None] * 0.5 - py) / rt2k) + torch.erf((hg[:, None] * 0.5 + py) / rt2k))
    inter = (wp * hp) * (ww * ix * iy).sum(-1)
    union = (wp * hp) + (wg * hg) - inter
    return (inter / union.clamp_min(1e-9)).clamp(0.0, 1.0)


def erf_obs_similarity(
    p: torch.Tensor,
    g: torch.Tensor,
    selected_stride: torch.Tensor,
    kappa0: float = 0.06,
    sigma_obs_px: float = 0.35,
    kappa_coarse: float = 0.50,
    w_fine: float = 0.60,
) -> torch.Tensor:
    """Multi-scale observability-regulated rectangular-support IoU in [0, 1]."""
    with torch.autocast(device_type=p.device.type, enabled=False):
        pf = p.float()
        gf = g.float()
        sf = selected_stride.float().reshape(-1)
        scale_px = (gf[:, 2].clamp_min(1e-6) * gf[:, 3].clamp_min(1e-6)).sqrt() * sf
        kappa_fine = torch.sqrt(
            torch.as_tensor(kappa0 * kappa0, dtype=pf.dtype, device=pf.device)
            + (sigma_obs_px / scale_px.clamp_min(1.0)).square()
        ).detach()
        sim_fine = erf_soft_iou_torch(pf, gf, kappa_fine, m=8)
        sim_coarse = erf_soft_iou_torch(pf, gf, kappa_coarse, m=8)
        return (w_fine * sim_fine + (1.0 - w_fine) * sim_coarse).unsqueeze(-1)


def patch_loss(arm: str):
    import ultralytics.utils.loss as uloss

    original_forward = uloss.RotatedBboxLoss.forward
    original_prob = uloss.probiou
    original_init = uloss.E2ELoss.__init__

    def fixed_continuation_init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        self.o2m = self.o2m_copy = self.final_o2m = 0.1
        self.o2o = 0.9

    def forward(
        self,
        pred_dist,
        pred_bboxes,
        anchor_points,
        target_bboxes,
        target_scores,
        target_scores_sum,
        fg_mask,
        imgsz,
        stride,
    ):
        # stride shape is (1, anchors, 1); broadcast to (bs, anchors) then index by fg_mask (bs, anchors)
        stride_b = stride.reshape(1, -1).expand(pred_bboxes.shape[0], -1)
        selected_stride = stride_b[fg_mask]

        def similarity(p, g, *args, **kwargs):
            if arm == "floor":
                kwargs["floor"] = (0.64 / selected_stride.square()).unsqueeze(-1)
                return original_prob(p, g, *args, **kwargs)
            if arm == "erf_obs":
                return erf_obs_similarity(p, g, selected_stride)
            return original_prob(p, g, *args, **kwargs)

        uloss.probiou = similarity
        try:
            return original_forward(
                self,
                pred_dist,
                pred_bboxes,
                anchor_points,
                target_bboxes,
                target_scores,
                target_scores_sum,
                fg_mask,
                imgsz,
                stride,
            )
        finally:
            uloss.probiou = original_prob

    uloss.E2ELoss.__init__ = fixed_continuation_init
    uloss.RotatedBboxLoss.forward = forward
    return lambda: (
        setattr(uloss.E2ELoss, "__init__", original_init),
        setattr(uloss.RotatedBboxLoss, "forward", original_forward),
    )


def eval_val_official(weights: Path, val_images: Path, val_labels: Path, out_dir: Path, heads=("e2e", "nms")) -> dict:
    """Evaluate weights on val ONLY using official scripts/c11/c11_pipeline.py + aitodr_evalkit.py."""
    import c11_pipeline as cp
    import aitodr_data as ad

    # Ensure we ONLY exclude xView and evaluate purely on val_images / val_labels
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
    p = torch.tensor([[10.0, 12.0, 1.0, 0.5, 0.3], [20.0, 15.0, 2.0, 2.0, 0.8]], dtype=torch.float64, requires_grad=True)
    g = torch.tensor([[10.2, 11.9, 1.1, 0.4, 0.1], [20.0, 15.0, 2.0, 2.0, 0.0]], dtype=torch.float64)
    st = torch.tensor([8.0, 16.0], dtype=torch.float64)
    sim = erf_obs_similarity(p.float(), g.float(), st.float())
    assert sim.shape == (2, 1), sim.shape
    assert torch.isfinite(sim).all() and (sim >= 0).all() and (sim <= 1).all(), sim
    # Check stride invariance when pixel size s_px is held constant
    p2 = p.clone().detach(); p2[:, :4] /= 2.0; p2.requires_grad_(True)
    g2 = g.clone(); g2[:, :4] /= 2.0
    st2 = st * 2.0
    s1 = erf_obs_similarity(p.float(), g.float(), st.float())
    s2 = erf_obs_similarity(p2.float(), g2.float(), st2.float())
    assert torch.allclose(s1, s2, atol=1e-6), (s1, s2)
    # Check backward finiteness
    (1.0 - s1).sum().backward()
    assert torch.isfinite(p.grad).all() and (p.grad.abs().sum() > 0)
    print("S1 self-test passed: shape, [0,1] bounds, stride/pixel invariance, finite gradients.")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--repo", default="/content/stage_repo")
    p.add_argument("--data", default="/content/aitodr/yolo_woX/aitodr.yaml")
    p.add_argument("--val-images", default="/content/aitodr/yolo_woX/images/val")
    p.add_argument("--val-labels", default="/content/aitodr/labels_dota_val")
    p.add_argument("--arm", choices=["baseline", "floor", "angle3", "erf_obs"])
    p.add_argument("--seed", type=int, choices=[4, 5], default=4)
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--lr0", type=float, default=0.002)
    p.add_argument("--lrf", type=float, default=0.2)
    p.add_argument("--out", default="/content/q1_smoke_s1")
    p.add_argument("--blind-code")
    p.add_argument("--eval-only", action="store_true")
    p.add_argument("--eval-weights")
    p.add_argument("--max-seconds", type=float, default=1800)
    p.add_argument("--self-test", action="store_true")
    a = p.parse_args()

    if a.self_test:
        self_test()
        return

    repo = Path(a.repo)
    sys.path.insert(0, str(repo / "scripts/c11"))
    sys.path.insert(0, str(repo / "scripts/c11x"))

    import ultralytics
    from ultralytics import YOLO
    import c11x_assign as ca
    from c11x_train import RECIPE_C11

    if ultralytics.__version__ != "8.4.174":
        raise RuntimeError(f"Expected ultralytics==8.4.174, got {ultralytics.__version__}")

    if a.eval_only:
        w = Path(a.eval_weights)
        od = Path(a.out)
        od.mkdir(parents=True, exist_ok=True)
        res = eval_val_official(w, Path(a.val_images), Path(a.val_labels), od)
        (od / "eval_summary.json").write_text(json.dumps(res, indent=2))
        print("EVAL_ONLY:", json.dumps(res), flush=True)
        return

    if not a.arm or not a.blind_code:
        raise ValueError("--arm and --blind-code are required for training")

    initial = repo / f"experiments/runs-woX/c11_A2_s{a.seed}/weights/last.pt"
    if not initial.exists():
        raise FileNotFoundError(initial)

    output = Path(a.out) / f"{a.blind_code}_s{a.seed}"
    if output.exists():
        raise FileExistsError(f"Fresh output dir required: {output}")
    output.mkdir(parents=True)

    recipe = dict(RECIPE_C11)
    recipe.update(
        epochs=a.epochs,
        lr0=a.lr0,
        lrf=a.lrf,
        warmup_epochs=0.5,
        cos_lr=True,
        val=False,
        save_period=-1,
        plots=False,
        angle=3.0 if a.arm == "angle3" else 1.0,
        exist_ok=False,
    )
    meta = dict(
        arm=a.arm,
        seed=a.seed,
        initial=str(initial),
        initial_sha256=hashlib.sha256(initial.read_bytes()).hexdigest(),
        recipe=recipe,
        prog_loss=dict(o2m=0.1, o2o=0.9),
        test_access=False,
    )
    (output / "protocol.json").write_text(json.dumps(meta, indent=2))

    ca.apply_arm("A2")
    restore = patch_loss(a.arm)
    t0 = time.monotonic()
    complete = {"epochs": 0}

    def budget(trainer):
        complete["epochs"] = trainer.epoch + 1
        if time.monotonic() - t0 > a.max_seconds:
            trainer.stop = True

    try:
        model = YOLO(str(initial))
        model.add_callback("on_train_epoch_end", budget)
        model.train(data=a.data, seed=a.seed, project=str(output), name="train", device=0, **recipe)
        train_sec = time.monotonic() - t0
    finally:
        restore()
        ca.remove_patch()

    last_pt = output / "train/weights/last.pt"
    t_eval = time.monotonic()
    eval_res = eval_val_official(last_pt, Path(a.val_images), Path(a.val_labels), output)
    eval_sec = time.monotonic() - t_eval

    comp = dict(
        arm=a.arm,
        seed=a.seed,
        blind_code=a.blind_code,
        complete=complete["epochs"] == a.epochs,
        epochs=complete["epochs"],
        train_seconds=round(train_sec, 1),
        eval_seconds=round(eval_sec, 1),
        eval_val=eval_res,
    )
    (output / "completion.json").write_text(json.dumps(comp, indent=2))
    print(f"ARM_DONE {a.blind_code} ({a.arm}) s{a.seed} ep={complete['epochs']}:", json.dumps(eval_res), flush=True)


if __name__ == "__main__":
    main()
