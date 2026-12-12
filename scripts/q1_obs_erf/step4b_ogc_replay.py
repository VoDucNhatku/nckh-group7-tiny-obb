"""Step-4B Decision 1 Zero-Training OGC Checkpoint Audit, Ablation & Latency Replay (`T4`).

Strict invariants:
- Read-only with respect to frozen files, `Step-4A` training scripts (`q1_step2_modules.py`,
  `stage4_step2_train.py`), and `test` split (`val woX` ONLY).
- Zero model training: evaluates saved `Step-4A` `seed=29` checkpoints on Colab `Tesla T4`
  (`<= 0.5h` budget) before authorizing any Decision 2 fresh-seed training.

Covers Codex Astra Decision 1:
1. Full shared-trunk (`backbone 0..10`, `neck 11..22`, `o2m_head`) parameter + BN-buffer + EMA
   state comparison across `C0_Iso`, `C0_ScaleNS_Iso`, and `OGC_ScaleNS_Iso`.
2. External evaluator provenance (`c11` SHA256s + `cp.EVAL`) & runtime active-branch hook checks.
3. Exact `<1e-4` parity replay on `C0_Iso`, `C0_ScaleNS_Iso`, `OGC_ScaleNS_Iso`.
4. Fixed-pool 4-condition ablation on `OGC_ScaleNS_Iso` (`full`, `full_repeat` self-swap,
   `geom_only` 248-param `delta_geom`, `comp_only`, `bypass`) + `geom_only` pruned-branch parity.
5. Same-pool `o2o` raw vs rotated-NMS (`0.7`) decomposition & scene-clustered bootstrap CIs.
6. Symmetric alternating (`A/B/B/A`) CUDA latency benchmark at matched evaluator operating
   point (`max_det=cp.EVAL['max_det']`), deployment operating point (`max_det=300`), and
   isolated device forward (`torch.cuda.Event`).
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import hashlib
import json
import sys
import time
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
    OGCOBB26,
    _BaseThreeScaleOBB26Wrapper,
    _MockBaseOBB26,
    _decode_level_boxes_detached,
    aligned_probiou_fp32,
    d4_self_geom_features_fp32,
    register_step2_modules_in_ultralytics,
)
from stage2_s17_diag import (
    _bootstrap_cache_diff,
    _eval_preds_official,
    _extract_poly8_gt,
    _load_gt_safe,
    _pool_to_preds_and_decompose,
    sanitize_json,
)
from stage4_step2_train import (
    collect_hardware_provenance,
    sha256_file,
    validate_gpu_name_guard,
)


OGC_ABLATION_MODES = ("full", "geom_only", "comp_only", "bypass")


def make_ogc_refine_fn(mode: str):
    """Build a standalone `_refine_one2one(self, o2o, feats)` function for `OGCOBB26`."""
    if mode not in OGC_ABLATION_MODES:
        raise ValueError(f"Unknown OGC ablation mode: {mode!r}")

    def _refine(self: OGCOBB26, o2o: Dict[str, Any], feats: List[torch.Tensor]) -> Dict[str, Any]:
        if mode == "bypass":
            return dict(o2o)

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

        orig_dtype = o2o["scores"].dtype
        out_scores = []

        if mode == "geom_only":
            for lvl, ((h, w), z_u, b_u) in enumerate(zip(sizes, z_maps, box_maps)):
                anc_px, s_val = anc_maps[lvl]
                phi = d4_self_geom_features_fp32(b_u, anc_px, s_val)
                with torch.amp.autocast(device_type=z_u.device.type, enabled=False):
                    z_ref = z_u + self.geom_mlp(phi)
                out_scores.append(z_ref.to(orig_dtype).reshape(bs, self.nc, h * w))
            refined = dict(o2o)
            refined["scores"] = torch.cat(out_scores, dim=2)
            return refined

        alpha = F.softplus(self.alpha_raw).to(device=z_maps[0].device, dtype=torch.float32)
        for lvl, ((h, w), z_u, b_u) in enumerate(zip(sizes, z_maps, box_maps)):
            z_nbrs, b_nbrs, v_nbrs = self._gather_nbrs(z_maps, box_maps, lvl)
            w_uv = aligned_probiou_fp32(b_u.unsqueeze(1).expand_as(b_nbrs), b_nbrs) * v_nbrs.squeeze(1)
            w_c = w_uv.unsqueeze(1)
            m_dom = (w_c * F.relu(z_nbrs - z_u.unsqueeze(2))).amax(dim=2)
            m_peer = (w_c * z_nbrs.sigmoid()).amax(dim=2)

            if mode == "comp_only":
                with torch.amp.autocast(device_type=z_u.device.type, enabled=False):
                    comp_in = torch.stack([z_u.sigmoid(), m_dom, m_peer], dim=2).reshape(bs * self.nc, 3, h, w)
                    delta_comp = self.comp_mlp(comp_in).view(bs, self.nc, h, w)
                    z_ref = z_u - alpha * m_dom + delta_comp
            else:
                anc_px, s_val = anc_maps[lvl]
                phi = d4_self_geom_features_fp32(b_u, anc_px, s_val)
                with torch.amp.autocast(device_type=z_u.device.type, enabled=False):
                    delta_geom = self.geom_mlp(phi)
                    comp_in = torch.stack([z_u.sigmoid(), m_dom, m_peer], dim=2).reshape(bs * self.nc, 3, h, w)
                    delta_comp = self.comp_mlp(comp_in).view(bs, self.nc, h, w)
                    z_ref = z_u - alpha * m_dom + delta_comp + delta_geom
            out_scores.append(z_ref.to(orig_dtype).reshape(bs, self.nc, h * w))

        refined = dict(o2o)
        refined["scores"] = torch.cat(out_scores, dim=2)
        return refined

    return _refine


def make_wrapper_forward_fn(skip_unused_branch: bool):
    """Build `_BaseThreeScaleOBB26Wrapper.forward` optionally skipping the inactive eval branch."""
    orig_forward = _BaseThreeScaleOBB26Wrapper.forward

    def _forward(self: _BaseThreeScaleOBB26Wrapper, x: List[torch.Tensor]):
        if not skip_unused_branch or self.training:
            return orig_forward(self, x)
        has_o2m = getattr(self.base_head, "cv2", None) is not None
        has_o2o = getattr(self.base_head, "one2one_cv2", None) is not None
        if self.end2end and has_o2o:
            preds_o2o = self._refine_one2one(self.base_head.forward_head(x, **self.base_head.one2one), x)
            preds: Dict[str, Any] = {"one2one": preds_o2o}
            act = preds_o2o
        elif (not self.end2end) and has_o2m:
            preds_o2m = self.base_head.forward_head(x, **self.base_head.one2many)
            preds = preds_o2m
            act = preds_o2m
        else:
            return orig_forward(self, x)

        y = self.base_head._inference(act)
        if self.end2end:
            y = self.base_head.postprocess(y.permute(0, 2, 1))
        return y if self.export else (y, preds)

    return _forward


@contextlib.contextmanager
def patch_ogc_class(mode: str = "full", skip_unused_branch: bool = False):
    """Temporarily patch `OGCOBB26._refine_one2one` and wrapper eval forward, restoring on exit."""
    orig_refine = OGCOBB26._refine_one2one
    orig_fwd = _BaseThreeScaleOBB26Wrapper.forward
    OGCOBB26._refine_one2one = make_ogc_refine_fn(mode)
    if skip_unused_branch:
        _BaseThreeScaleOBB26Wrapper.forward = make_wrapper_forward_fn(skip_unused_branch=True)
    try:
        yield
    finally:
        OGCOBB26._refine_one2one = orig_refine
        _BaseThreeScaleOBB26Wrapper.forward = orig_fwd


def extract_shared_state_dict(module: nn.Module) -> Dict[str, Dict[str, torch.Tensor]]:
    """Extract normalized `backbone`, `neck`, and `o2m_head` tensors (params + BN buffers)."""
    sd = module.state_dict()
    parts: Dict[str, Dict[str, torch.Tensor]] = {"backbone": {}, "neck": {}, "o2m_head": {}}
    for k, v in sd.items():
        if not torch.is_tensor(v):
            continue
        norm_k = k.replace("model.23.base_head.", "model.23.")
        if norm_k.startswith("model."):
            rest = norm_k.split(".", 2)
            if len(rest) >= 2 and rest[1].isdigit():
                layer_idx = int(rest[1])
                ten = v.detach().cpu()
                if 0 <= layer_idx <= 10:
                    parts["backbone"][norm_k] = ten
                elif 11 <= layer_idx <= 22:
                    parts["neck"][norm_k] = ten
                elif layer_idx == 23 and any(
                    norm_k.startswith(f"model.23.{p}.") for p in ("cv2", "cv3", "cv4")
                ):
                    parts["o2m_head"][norm_k] = ten
    return parts


def hash_state_dict_bucket(tensors: Dict[str, torch.Tensor]) -> str:
    """Deterministic SHA256 over sorted key names, shapes, dtypes, and raw CPU bytes."""
    h = hashlib.sha256()
    for k in sorted(tensors):
        t = tensors[k].detach().cpu().contiguous()
        h.update(k.encode("utf-8"))
        h.update(str(tuple(t.shape)).encode("utf-8"))
        h.update(str(t.dtype).encode("utf-8"))
        h.update(t.numpy().tobytes())
    return h.hexdigest()


def compare_shared_state_dicts(mod_a: nn.Module, mod_b: nn.Module) -> Dict[str, Any]:
    """Compare parameters + buffers across shared `backbone`, `neck`, and `o2m_head`."""
    sa = extract_shared_state_dict(mod_a)
    sb = extract_shared_state_dict(mod_b)
    out: Dict[str, Any] = {}
    all_exact = True
    for group in ("backbone", "neck", "o2m_head"):
        da, db = sa[group], sb[group]
        keys_a, keys_b = sorted(da.keys()), sorted(db.keys())
        keys_match = keys_a == keys_b
        mismatched = []
        max_abs_diff = 0.0
        if keys_match:
            for k in keys_a:
                ta, tb = da[k], db[k]
                if ta.shape != tb.shape or ta.dtype != tb.dtype or not torch.equal(ta, tb):
                    mismatched.append(k)
                    if ta.shape == tb.shape:
                        diff = float((ta.float() - tb.float()).abs().max().item())
                        max_abs_diff = max(max_abs_diff, diff)
                    else:
                        max_abs_diff = float("inf")
        else:
            mismatched = sorted(set(keys_a) ^ set(keys_b))
            max_abs_diff = float("inf")
        exact = keys_match and len(mismatched) == 0
        all_exact = all_exact and exact
        out[group] = {
            "n_tensors": len(keys_a),
            "keys_match": keys_match,
            "bit_exact": exact,
            "n_mismatched": len(mismatched),
            "max_abs_diff": max_abs_diff,
            "mismatched_keys_sample": mismatched[:15],
            "hash_a": hash_state_dict_bucket(da),
            "hash_b": hash_state_dict_bucket(db),
        }
    out["all_shared_bit_exact"] = all_exact
    return out


def audit_step4a_checkpoints(step4a_dir: Path, recorded_summary: Dict[str, Any]) -> Dict[str, Any]:
    """Load Step-4A seed=29 checkpoints on CPU and verify hashes + shared/EMA/BN parity."""
    register_step2_modules_in_ultralytics()
    arms = ("C0_Iso", "C0_ScaleNS_Iso", "OGC_ScaleNS_Iso")
    ckpts: Dict[str, Dict[str, Any]] = {}
    ckpt_meta: Dict[str, Any] = {}

    for arm in arms:
        key = f"{arm}_s29_ep24"
        pt_path = step4a_dir / key / "last.pt"
        assert pt_path.exists(), f"Missing checkpoint: {pt_path}"
        pt_hash = sha256_file(pt_path)
        rec_run = (recorded_summary.get("runs") or {}).get(key) or {}
        rec_hash = rec_run.get("checkpoint_sha256")
        ckpt = torch.load(pt_path, map_location="cpu", weights_only=False)
        ckpts[arm] = ckpt
        ckpt_meta[arm] = {
            "checkpoint_path": str(pt_path),
            "checkpoint_sha256": pt_hash,
            "matches_summary_sha256": (pt_hash == rec_hash),
            "epoch": int(ckpt.get("epoch", -1)),
            "has_model": ckpt.get("model") is not None,
            "has_ema": ckpt.get("ema") is not None,
            "has_optimizer": ckpt.get("optimizer") is not None,
            "has_scaler": ckpt.get("scaler") is not None,
        }

    pairwise: Dict[str, Any] = {}
    for a_name, b_name in (
        ("C0_Iso", "C0_ScaleNS_Iso"),
        ("C0_ScaleNS_Iso", "OGC_ScaleNS_Iso"),
        ("C0_Iso", "OGC_ScaleNS_Iso"),
    ):
        pair_key = f"{a_name}__vs__{b_name}"
        pair_res: Dict[str, Any] = {}
        for slot in ("model", "ema"):
            ma, mb = ckpts[a_name].get(slot), ckpts[b_name].get(slot)
            if ma is not None and mb is not None:
                pair_res[slot] = compare_shared_state_dicts(ma, mb)
            else:
                pair_res[slot] = {"available": False, "a_present": ma is not None, "b_present": mb is not None}
        pairwise[pair_key] = pair_res

    return {"checkpoints": ckpt_meta, "pairwise_shared_state": pairwise}


def verify_wrapper_branch_hooks(weights: Path, sample_img: Path, is_wrapper: bool) -> Dict[str, Any]:
    """Attach forward hooks confirming active inference branch (`e2e` -> `one2one`, `nms` -> `one2many`)."""
    from ultralytics import YOLO

    register_step2_modules_in_ultralytics()
    out: Dict[str, Any] = {}
    for head_name, nms_arg in (("e2e", False), ("nms", None)):
        yolo = YOLO(str(weights))
        head_mod = yolo.model.model[-1]
        base_head = getattr(head_mod, "base_head", head_mod)
        events: Dict[str, Any] = {
            "nms_arg": nms_arg,
            "is_wrapper": is_wrapper,
            "end2end_at_forward": None,
            "inference_keys_matched": None,
            "infer_input_keys": None,
            "raw_dict_keys": None,
            "output_shape": None,
        }
        orig_infer = base_head._inference

        def spy_infer(x_dict, _orig=orig_infer, _ev=events):
            _ev["infer_input_id"] = id(x_dict)
            if isinstance(x_dict, dict):
                _ev["infer_input_keys"] = sorted(x_dict.keys())
            res = _orig(x_dict)
            _ev["infer_tensor_shape"] = list(res.shape)
            return res

        def fwd_hook(mod, _inp, output, _ev=events):
            _ev["end2end_at_forward"] = bool(getattr(mod, "end2end", False))
            if isinstance(output, tuple) and len(output) == 2:
                _ev["output_shape"] = list(output[0].shape) if hasattr(output[0], "shape") else None
                raw_d = output[1]
                if isinstance(raw_d, dict):
                    _ev["raw_dict_keys"] = sorted(raw_d.keys())
                    for k in ("one2one", "one2many"):
                        if k in raw_d and id(raw_d[k]) == _ev.get("infer_input_id"):
                            _ev["inference_keys_matched"] = k
                    if _ev["inference_keys_matched"] is None and id(raw_d) == _ev.get("infer_input_id"):
                        _ev["inference_keys_matched"] = "single_branch_dict"

        base_head._inference = spy_infer
        handle = head_mod.register_forward_hook(fwd_hook)
        try:
            yolo.predict([str(sample_img)], imgsz=800, conf=0.001, max_det=12000, nms=nms_arg, verbose=False)
        finally:
            handle.remove()
            base_head._inference = orig_infer
        events.pop("infer_input_id", None)
        out[head_name] = events
    return out


def extract_o2o_pool_wrapper_safe(
    weights: Path,
    paths: List[str],
    stems: List[str],
    ogc_mode: Optional[str] = None,
    device: str = "cuda:0",
    batch: int = 8,
) -> Dict[str, Any]:
    """Decode all 13,125 `one2one` raw boxes & scores cleanly on both `OBB26` and `OGCOBB26`."""
    import cv2
    from ultralytics import YOLO

    register_step2_modules_in_ultralytics()
    ctx = patch_ogc_class(ogc_mode, skip_unused_branch=False) if ogc_mode else contextlib.nullcontext()
    with ctx:
        t0 = time.monotonic()
        yolo = YOLO(str(weights))
        net = yolo.model.to(device).eval()
        head = net.model[-1]
        base_head = getattr(head, "base_head", head)
        nc = int(head.nc)
        load_sec = time.monotonic() - t0

        o2o_boxes, o2o_scores = {}, {}
        n_anchors_seen = None
        io_sec, fwd_sec, dec_sec = 0.0, 0.0, 0.0

        orig_infer = base_head._inference
        base_head._inference = lambda d: orig_infer(dict(d) if isinstance(d, dict) else d)
        try:
            with torch.no_grad():
                for i0 in range(0, len(paths), batch):
                    t_io = time.monotonic()
                    b_paths = paths[i0 : i0 + batch]
                    b_stems = stems[i0 : i0 + batch]
                    imgs = []
                    for fp in b_paths:
                        im = cv2.imread(fp)
                        if im.shape[0] != 800 or im.shape[1] != 800:
                            im = cv2.resize(im, (800, 800))
                        imgs.append(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
                    x = torch.from_numpy(np.stack(imgs)).permute(0, 3, 1, 2).to(device=device, dtype=torch.float32) / 255.0
                    io_sec += time.monotonic() - t_io

                    torch.cuda.synchronize()
                    t_f = time.monotonic()
                    out = net(x)
                    torch.cuda.synchronize()
                    fwd_sec += time.monotonic() - t_f

                    t_d = time.monotonic()
                    raw_dict = out[1] if isinstance(out, tuple) else out
                    y_o2o = orig_infer(dict(raw_dict["one2one"])).permute(0, 2, 1)
                    if n_anchors_seen is None:
                        n_anchors_seen = int(y_o2o.shape[1])
                    o2o_b = torch.cat([y_o2o[:, :, :4], y_o2o[:, :, 4 + nc : 5 + nc]], dim=-1).cpu().numpy().astype(np.float32)
                    o2o_s = y_o2o[:, :, 4 : 4 + nc].cpu().numpy().astype(np.float16)
                    for bi, stem in enumerate(b_stems):
                        o2o_boxes[stem] = o2o_b[bi]
                        o2o_scores[stem] = o2o_s[bi]
                    dec_sec += time.monotonic() - t_d
        finally:
            base_head._inference = orig_infer

    return {
        "n_anchors": n_anchors_seen,
        "o2o_boxes": o2o_boxes,
        "o2o_scores": o2o_scores,
        "timings": {
            "load_sec": round(load_sec, 2),
            "io_sec": round(io_sec, 2),
            "fwd_sec": round(fwd_sec, 2),
            "dec_sec": round(dec_sec, 2),
        },
    }


def benchmark_alternating_latency(
    cases: List[Dict[str, Any]],
    imgs_bgr: List[np.ndarray],
    imgsz: int,
    conf: float,
    max_det: int,
    warmup: int = 15,
    timed: int = 60,
) -> Dict[str, Any]:
    """Measure full `predict()` + isolated GPU forward latency in symmetric `A/B/B/A` order."""
    from ultralytics import YOLO

    register_step2_modules_in_ultralytics()
    assert torch.cuda.is_available(), "CUDA GPU required for latency benchmark"
    schedule = list(cases) + list(reversed(cases))
    per_case_predict: Dict[str, List[float]] = {c["name"]: [] for c in cases}
    per_case_device: Dict[str, List[float]] = {c["name"]: [] for c in cases}
    sample_x = (
        torch.from_numpy(imgs_bgr[0][:, :, ::-1].copy())
        .permute(2, 0, 1)
        .unsqueeze(0)
        .to(device="cuda:0", dtype=torch.float32)
        / 255.0
    )

    for spec in schedule:
        mode = spec.get("ogc_mode")
        skip_unused = bool(spec.get("skip_unused_branch", False))
        nms_flag = bool(spec.get("nms", False))
        ctx = patch_ogc_class(mode or "full", skip_unused_branch=skip_unused) if mode else contextlib.nullcontext()
        with ctx:
            y_lat = YOLO(str(spec["weights"]))
            with torch.no_grad():
                for wi in range(warmup):
                    im = imgs_bgr[wi % len(imgs_bgr)]
                    y_lat.predict(im, imgsz=imgsz, conf=conf, max_det=max_det, nms=nms_flag, device=0, verbose=False)
                torch.cuda.synchronize()
                for ti in range(timed):
                    im = imgs_bgr[ti % len(imgs_bgr)]
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    y_lat.predict(im, imgsz=imgsz, conf=conf, max_det=max_det, nms=nms_flag, device=0, verbose=False)
                    torch.cuda.synchronize()
                    per_case_predict[spec["name"]].append((time.perf_counter() - t0) * 1000.0)

                # Isolated device forward (`model.model`) after AutoBackend predictor setup
                net_eval = y_lat.predictor.model if getattr(y_lat, "predictor", None) is not None else y_lat.model
                x_in = sample_x.half() if getattr(y_lat.predictor, "model", None) and getattr(y_lat.predictor.model, "fp16", False) else sample_x
                ev_s = torch.cuda.Event(enable_timing=True)
                ev_e = torch.cuda.Event(enable_timing=True)
                for _ in range(warmup):
                    _ = net_eval(x_in)
                torch.cuda.synchronize()
                for _ in range(timed):
                    ev_s.record()
                    _ = net_eval(x_in)
                    ev_e.record()
                    torch.cuda.synchronize()
                    per_case_device[spec["name"]].append(float(ev_s.elapsed_time(ev_e)))
            del y_lat
            torch.cuda.empty_cache()

    def _stats(vals: List[float]) -> Dict[str, Any]:
        arr = np.asarray(vals, dtype=np.float64)
        mean_ms = float(arr.mean())
        return {
            "mean_ms": round(mean_ms, 3),
            "p50_ms": round(float(np.percentile(arr, 50.0)), 3),
            "p95_ms": round(float(np.percentile(arr, 95.0)), 3),
            "fps": round(1000.0 / max(mean_ms, 1e-6), 2),
            "n_samples": len(vals),
        }

    return {
        "operating_point": {"imgsz": imgsz, "conf": conf, "max_det": max_det, "order": "ABBA_symmetric", "warmup_per_pass": warmup, "timed_per_pass": timed},
        "predict_pipeline_ms": {k: _stats(v) for k, v in per_case_predict.items()},
        "pure_device_forward_ms": {k: _stats(v) for k, v in per_case_device.items()},
    }


def evaluate_decision1_gate(summary: Dict[str, Any]) -> Dict[str, Any]:
    """Apply Codex Astra Decision 1 continuation rule (`>= +0.20 pp AP`, `dAP_vt >= 0`, `<= 1.10x` latency)."""
    parity_ok = bool((summary.get("parity_replay") or {}).get("all_pass_1e4", False))
    ablation = summary.get("ogc_ablation_eval") or {}
    full_ap = ((ablation.get("full") or {}).get("AP"))
    repeat_ap = ((ablation.get("full_repeat") or {}).get("AP"))
    geom_m = ablation.get("geom_only") or {}
    bypass_m = ablation.get("bypass") or {}
    pruned_m = ablation.get("geom_only_pruned") or {}

    self_swap_diff = abs(float(full_ap) - float(repeat_ap)) if (full_ap is not None and repeat_ap is not None) else float("inf")
    self_swap_exact = self_swap_diff < 1e-12

    pruned_ap_diff = (
        abs(float(geom_m["AP"]) - float(pruned_m["AP"]))
        if ("AP" in geom_m and "AP" in pruned_m)
        else float("inf")
    )
    pruned_parity_ok = pruned_ap_diff < 1e-9

    d_ap_pp = round((float(geom_m["AP"]) - float(bypass_m["AP"])) * 100.0, 4) if ("AP" in geom_m and "AP" in bypass_m) else None
    d_ap_vt_pp = round((float(geom_m["AP_vt"]) - float(bypass_m["AP_vt"])) * 100.0, 4) if ("AP_vt" in geom_m and "AP_vt" in bypass_m) else None

    lat_matched = (summary.get("latency_matched_eval") or {}).get("predict_pipeline_ms") or {}
    c0_lat = lat_matched.get("C0_Iso_e2e") or {}
    geom_lat = lat_matched.get("OGC_geom_only_pruned_e2e") or {}
    mean_ratio = round(float(geom_lat["mean_ms"]) / float(c0_lat["mean_ms"]), 4) if ("mean_ms" in c0_lat and "mean_ms" in geom_lat) else None
    p95_ratio = round(float(geom_lat["p95_ms"]) / float(c0_lat["p95_ms"]), 4) if ("p95_ms" in c0_lat and "p95_ms" in geom_lat) else None

    ap_gain_ok = d_ap_pp is not None and d_ap_pp >= 0.20
    ap_vt_ok = d_ap_vt_pp is not None and d_ap_vt_pp >= 0.0
    lat_ok = mean_ratio is not None and p95_ratio is not None and mean_ratio <= 1.10 and p95_ratio <= 1.10

    passed = bool(parity_ok and self_swap_exact and pruned_parity_ok and ap_gain_ok and ap_vt_ok and lat_ok)
    return {
        "parity_pass": parity_ok,
        "self_swap_exact": self_swap_exact,
        "self_swap_ap_diff": self_swap_diff,
        "pruned_parity_ok": pruned_parity_ok,
        "pruned_ap_diff": pruned_ap_diff,
        "geom_only_vs_bypass_ap_pp": d_ap_pp,
        "geom_only_vs_bypass_ap_vt_pp": d_ap_vt_pp,
        "geom_only_latency_ratio_mean": mean_ratio,
        "geom_only_latency_ratio_p95": p95_ratio,
        "ap_gain_ok_ge_0_20pp": ap_gain_ok,
        "ap_vt_non_negative": ap_vt_ok,
        "latency_ok_le_1_10x": lat_ok,
        "decision1_pass": passed,
        "verdict": "GO_DECISION2_GEOMONLY_S42" if passed else "STOP_OGC_BRANCH_PIVOT_ZERO_OVERHEAD",
    }


def run_step4b_replay(args) -> Dict[str, Any]:
    t0 = time.monotonic()
    repo = Path(args.repo)
    sys.path.insert(0, str(repo / "scripts/c11"))
    sys.path.insert(0, str(repo / "scripts/c11x"))

    import aitodr_data as ad
    import aitodr_evalkit as ek
    import c11_bootstrap as cb
    import c11_pipeline as cp
    import ultralytics
    from PIL import Image

    assert ultralytics.__version__ == "8.4.174", f"Expected ultralytics==8.4.174, got {ultralytics.__version__}"
    assert torch.cuda.is_available(), "CUDA GPU required"
    hw = collect_hardware_provenance()
    validate_gpu_name_guard(hw["gpu_name"], args.require_gpu_substr)

    step4a_dir = Path(args.step4a_dir)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = step4a_dir / "STEP4A_T4_MULTISEED_SUMMARY.json"
    assert summary_path.exists(), f"Missing Step-4A summary JSON: {summary_path}"
    recorded_summary = json.loads(summary_path.read_text(encoding="utf-8"))

    # 1. CPU Checkpoint Shared/EMA/BN Audit
    print("=== 1. Checkpoint Shared/EMA/BN Audit ===", flush=True)
    ckpt_audit = audit_step4a_checkpoints(step4a_dir, recorded_summary)

    # 2. Evaluator Provenance & Branch-Hook Checks
    print("=== 2. Evaluator Provenance & Branch Hooks ===", flush=True)
    c11_hashes = {}
    for fname in ("c11_pipeline.py", "aitodr_data.py", "aitodr_evalkit.py", "c11_bootstrap.py"):
        fp = repo / "scripts" / "c11" / fname
        if fp.exists():
            c11_hashes[fname] = sha256_file(fp)
    eval_cfg_snapshot = dict(cp.EVAL) if hasattr(cp, "EVAL") else {}

    xv = ad.xview_stems()
    exclude = xv["trainval"] | xv["test"]
    val_images = Path(args.val_images)
    val_labels = Path(args.val_labels)
    infos = _load_gt_safe(ek, val_labels, val_images, exclude)
    stems = [i["stem"] for i in infos]
    paths = [str(val_images / f"{s}.png") for s in stems]
    class_to_id = {c: idx for idx, c in enumerate(ek.CLASSES)}
    gt_by_stem = {info["stem"]: _extract_poly8_gt(info, val_labels, class_to_id) for info in infos}

    c0_iso_pt = step4a_dir / "C0_Iso_s29_ep24" / "last.pt"
    c0_ns_pt = step4a_dir / "C0_ScaleNS_Iso_s29_ep24" / "last.pt"
    ogc_pt = step4a_dir / "OGC_ScaleNS_Iso_s29_ep24" / "last.pt"
    sample_img = Path(paths[0])

    branch_hooks = {
        "C0_Iso": verify_wrapper_branch_hooks(c0_iso_pt, sample_img, is_wrapper=False),
        "OGC_ScaleNS_Iso": verify_wrapper_branch_hooks(ogc_pt, sample_img, is_wrapper=True),
    }

    # 3. <1e-4 Parity Replay of Step-4A Arms
    print("=== 3. Parity Replay of Step-4A Arms (<1e-4) ===", flush=True)
    orig_eval_imgsz = cp.EVAL.get("imgsz", 800) if hasattr(cp, "EVAL") else 800
    parity_arms = {}
    all_pass = True
    try:
        if hasattr(cp, "EVAL"):
            cp.EVAL["imgsz"] = 800
        for arm_name, pt_path in (("C0_Iso", c0_iso_pt), ("C0_ScaleNS_Iso", c0_ns_pt), ("OGC_ScaleNS_Iso", ogc_pt)):
            rec_eval = ((recorded_summary.get("runs") or {}).get(f"{arm_name}_s29_ep24") or {}).get("eval_val") or {}
            arm_res = {}
            for head in ("e2e", "nms"):
                st = cp.predict_and_eval(
                    pt_path,
                    val_labels,
                    val_images,
                    out_dir / f"parity_{arm_name}_{head}.json",
                    head=head,
                    version="oc",
                    exclude_stems=exclude,
                    save_dota_dir=None,
                )
                rep = {k: float(st[k]) for k in ("AP", "AP50", "AP75", "AP_vt", "AP_t", "AP_s", "AP_m") if k in st}
                rec_h = rec_eval.get(head) or {}
                diffs = {k: abs(rep[k] - float(rec_h[k])) for k in rep if k in rec_h}
                max_d = max(diffs.values()) if diffs else float("inf")
                ok = max_d < 1e-4
                all_pass = all_pass and ok
                arm_res[head] = {"replayed": rep, "max_abs_diff": max_d, "pass_1e4": ok}
            parity_arms[arm_name] = arm_res

        # 4. Official Evaluator 4-Condition OGC Ablation + Self-Swap + Pruned Parity
        print("=== 4. Official Evaluator 4-Condition OGC Ablation ===", flush=True)
        ablation_specs = (
            ("full", "full", False),
            ("full_repeat", "full", False),
            ("geom_only", "geom_only", False),
            ("geom_only_pruned", "geom_only", True),
            ("comp_only", "comp_only", False),
            ("bypass", "bypass", False),
        )
        ogc_ablation_eval: Dict[str, Any] = {}
        for cond_name, mode, skip_unused in ablation_specs:
            with patch_ogc_class(mode=mode, skip_unused_branch=skip_unused):
                st = cp.predict_and_eval(
                    ogc_pt,
                    val_labels,
                    val_images,
                    out_dir / f"ogc_ablation_{cond_name}.json",
                    head="e2e",
                    version="oc",
                    exclude_stems=exclude,
                    save_dota_dir=None,
                )
            ogc_ablation_eval[cond_name] = {k: float(st[k]) for k in ("AP", "AP50", "AP75", "AP_vt", "AP_t", "AP_s", "AP_m") if k in st}
    finally:
        if hasattr(cp, "EVAL"):
            cp.EVAL["imgsz"] = orig_eval_imgsz

    # 5. Same-Pool o2o Raw vs Rotated-NMS & Paired Scene-Clustered Bootstrap CI
    print("=== 5. Same-Pool o2o Raw vs NMS + Scene-Clustered Bootstrap ===", flush=True)
    eval_conf = float(eval_cfg_snapshot.get("conf", 0.001))
    eval_max_det = int(eval_cfg_snapshot.get("max_det", 12000))
    pool_configs = (
        ("C0_Iso", c0_iso_pt, None),
        ("OGC_full", ogc_pt, "full"),
        ("OGC_geom_only", ogc_pt, "geom_only"),
        ("OGC_comp_only", ogc_pt, "comp_only"),
        ("OGC_bypass", ogc_pt, "bypass"),
    )
    same_pool_res: Dict[str, Any] = {}
    raw_caches: Dict[str, Any] = {}
    for pname, pt_path, mode in pool_configs:
        pool = extract_o2o_pool_wrapper_safe(pt_path, paths, stems, ogc_mode=mode, device="cuda:0", batch=args.batch)
        p_raw, d_raw = _pool_to_preds_and_decompose(
            pool["o2o_boxes"], pool["o2o_scores"], infos, gt_by_stem, apply_nms=False, conf_thr=eval_conf, max_det=eval_max_det
        )
        m_raw, cache_raw = _eval_preds_official(p_raw, infos, ek, cb)
        p_nms, d_nms = _pool_to_preds_and_decompose(
            pool["o2o_boxes"], pool["o2o_scores"], infos, gt_by_stem, apply_nms=True, conf_thr=eval_conf, max_det=eval_max_det, iou_nms=0.7
        )
        m_nms, _ = _eval_preds_official(p_nms, infos, ek, cb)
        raw_caches[pname] = cache_raw
        same_pool_res[pname] = {
            "pool_timings": pool["timings"],
            "o2o_raw": {"metrics": m_raw, "diag": d_raw},
            "o2o_nms_07": {"metrics": m_nms, "diag": d_nms},
        }

    paired_bootstraps: Dict[str, Any] = {}
    for cname, b_name, a_name in (
        ("OGC_geom_only_vs_OGC_bypass", "OGC_geom_only", "OGC_bypass"),
        ("OGC_full_vs_OGC_bypass", "OGC_full", "OGC_bypass"),
        ("OGC_geom_only_vs_C0_Iso", "OGC_geom_only", "C0_Iso"),
        ("OGC_full_vs_C0_Iso", "OGC_full", "C0_Iso"),
    ):
        paired_bootstraps[cname] = {
            m: _bootstrap_cache_diff(raw_caches[a_name], raw_caches[b_name], infos, cb, ad, metric=m, n_boot=args.bootstrap, seed=2026)
            for m in ("AP", "AP75", "AP_vt", "AP_t")
        }

    # 6. Symmetric Alternating (A/B/B/A) Matched Latency Benchmark
    print("=== 6. Symmetric Alternating Latency Benchmark (T4) ===", flush=True)
    imgs_bgr = [np.asarray(Image.open(p).convert("RGB"))[:, :, ::-1].copy() for p in paths[:60]]
    lat_cases = [
        {"name": "C0_Iso_e2e", "weights": c0_iso_pt, "ogc_mode": None, "skip_unused_branch": False, "nms": False},
        {"name": "C0_Iso_nms", "weights": c0_iso_pt, "ogc_mode": None, "skip_unused_branch": False, "nms": True},
        {"name": "OGC_full_as_saved_e2e", "weights": ogc_pt, "ogc_mode": "full", "skip_unused_branch": False, "nms": False},
        {"name": "OGC_full_pruned_e2e", "weights": ogc_pt, "ogc_mode": "full", "skip_unused_branch": True, "nms": False},
        {"name": "OGC_geom_only_pruned_e2e", "weights": ogc_pt, "ogc_mode": "geom_only", "skip_unused_branch": True, "nms": False},
        {"name": "OGC_bypass_pruned_e2e", "weights": ogc_pt, "ogc_mode": "bypass", "skip_unused_branch": True, "nms": False},
    ]
    lat_matched = benchmark_alternating_latency(lat_cases, imgs_bgr, imgsz=800, conf=eval_conf, max_det=eval_max_det, warmup=15, timed=60)
    lat_deploy = benchmark_alternating_latency(lat_cases, imgs_bgr, imgsz=800, conf=0.001, max_det=300, warmup=15, timed=60)

    result: Dict[str, Any] = {
        "protocol": "Step-4B Decision 1 Zero-Training OGC Checkpoint Replay & Ablation (val woX ONLY, Tesla T4)",
        "hardware": hw,
        "step4a_summary_sha256": sha256_file(summary_path),
        "c11_hashes": c11_hashes,
        "eval_cfg_snapshot": eval_cfg_snapshot,
        "checkpoint_audit": ckpt_audit,
        "branch_hooks": branch_hooks,
        "parity_replay": {"all_pass_1e4": all_pass, "arms": parity_arms},
        "ogc_ablation_eval": ogc_ablation_eval,
        "same_pool_o2o": same_pool_res,
        "paired_scene_bootstrap": paired_bootstraps,
        "latency_matched_eval": lat_matched,
        "latency_deploy_maxdet300": lat_deploy,
        "elapsed_sec": round(time.monotonic() - t0, 2),
    }
    result["decision1_gate"] = evaluate_decision1_gate(result)
    cleaned = sanitize_json(result)
    (out_dir / "STEP4B_REPLAY_SUMMARY.json").write_text(json.dumps(cleaned, indent=2, allow_nan=False), encoding="utf-8")
    return cleaned


def self_test():
    torch.manual_seed(0)
    base = _MockBaseOBB26(nc=8, c3=64)
    ogc = OGCOBB26(copy.deepcopy(base), init_alpha=0.15).eval()
    with torch.no_grad():
        for p in ogc.geom_mlp.parameters():
            p.normal_(mean=0.0, std=0.25)
        for p in ogc.comp_mlp.parameters():
            p.normal_(mean=0.0, std=0.25)

    feats = [torch.randn(2, 64, 10, 10), torch.randn(2, 64, 5, 5), torch.randn(2, 64, 3, 3)]
    orig_ref = ogc.forward(feats)

    # 1. Exactness of all 4 ablation modes + zero neighbor gather in geom_only
    ogc.end2end = True
    with torch.no_grad():
        with patch_ogc_class("full", skip_unused_branch=False):
            y_full, d_full = ogc.forward(feats)
        assert torch.allclose(y_full, orig_ref[0], atol=0.0, rtol=0.0), "full mode drifted from original!"

        # Check geom_only never invokes _gather_nbrs and equals bypass + delta_geom
        called_gather = {"n": 0}
        orig_gather_desc = OGCOBB26.__dict__["_gather_nbrs"]
        orig_gather_fn = OGCOBB26._gather_nbrs
        OGCOBB26._gather_nbrs = staticmethod(lambda *a, **kw: (called_gather.__setitem__("n", called_gather["n"] + 1) or orig_gather_fn(*a, **kw)))
        try:
            with patch_ogc_class("geom_only", skip_unused_branch=False):
                y_geom, d_geom = ogc.forward(feats)
            with patch_ogc_class("geom_only", skip_unused_branch=True):
                y_geom_p, d_geom_p = ogc.forward(feats)
        finally:
            OGCOBB26._gather_nbrs = orig_gather_desc
        assert called_gather["n"] == 0, "geom_only must NOT gather neighbor boxes!"
        assert torch.equal(y_geom, y_geom_p), "skip_unused_branch altered e2e predictions!"
        assert "one2many" not in d_geom_p and "one2one" in d_geom_p

        with patch_ogc_class("bypass", skip_unused_branch=False):
            _y_byp, d_byp = ogc.forward(feats)
        assert float((d_byp["one2one"]["scores"] - ogc.base_head.forward_head(feats, **ogc.base_head.one2one)["scores"]).abs().max().item()) == 0.0

        with patch_ogc_class("comp_only", skip_unused_branch=False):
            _y_cmp, d_cmp = ogc.forward(feats)
        # full - comp_only must equal geom_only - bypass in logit space
        diff_geom_identity = (
            (d_full["one2one"]["scores"] - d_cmp["one2one"]["scores"])
            - (d_geom["one2one"]["scores"] - d_byp["one2one"]["scores"])
        ).abs().max().item()
        assert diff_geom_identity < 1e-5, f"Additive decomposition mismatch: {diff_geom_identity}"

    # 2. Context manager restores originals even on exception
    ref_before = OGCOBB26._refine_one2one
    fwd_before = _BaseThreeScaleOBB26Wrapper.forward
    try:
        with patch_ogc_class("geom_only", skip_unused_branch=True):
            raise RuntimeError("boom")
    except RuntimeError:
        pass
    assert OGCOBB26._refine_one2one is ref_before and _BaseThreeScaleOBB26Wrapper.forward is fwd_before

    # 3. Shared-state comparator detects 1e-6 BN buffer perturbation
    class _ToyModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = nn.ModuleList([nn.Sequential(nn.Conv2d(3, 4, 1), nn.BatchNorm2d(4)) for _ in range(24)])

    m1, m2 = _ToyModel(), _ToyModel()
    m2.load_state_dict(m1.state_dict())
    assert compare_shared_state_dicts(m1, m2)["all_shared_bit_exact"] is True
    m2.model[2].state_dict()["1.running_mean"].add_(1e-6)
    cmp_pert = compare_shared_state_dicts(m1, m2)
    assert cmp_pert["all_shared_bit_exact"] is False and cmp_pert["backbone"]["n_mismatched"] == 1

    # 4. Decision 1 gate logic pass & per-condition rejection
    valid = {
        "parity_replay": {"all_pass_1e4": True},
        "ogc_ablation_eval": {
            "full": {"AP": 0.1412, "AP_vt": 0.0565},
            "full_repeat": {"AP": 0.1412, "AP_vt": 0.0565},
            "geom_only": {"AP": 0.1435, "AP_vt": 0.0580},
            "geom_only_pruned": {"AP": 0.1435, "AP_vt": 0.0580},
            "bypass": {"AP": 0.1400, "AP_vt": 0.0570},
        },
        "latency_matched_eval": {
            "predict_pipeline_ms": {
                "C0_Iso_e2e": {"mean_ms": 17.0, "p95_ms": 22.0},
                "OGC_geom_only_pruned_e2e": {"mean_ms": 18.0, "p95_ms": 23.0},
            }
        },
    }
    assert evaluate_decision1_gate(valid)["decision1_pass"] is True
    for bad_key in ("low_ap", "neg_vt", "slow_p95", "bad_parity", "bad_pruned"):
        v_bad = copy.deepcopy(valid)
        if bad_key == "low_ap":
            v_bad["ogc_ablation_eval"]["geom_only"]["AP"] = 0.1410
        elif bad_key == "neg_vt":
            v_bad["ogc_ablation_eval"]["geom_only"]["AP_vt"] = 0.0560
        elif bad_key == "slow_p95":
            v_bad["latency_matched_eval"]["predict_pipeline_ms"]["OGC_geom_only_pruned_e2e"]["p95_ms"] = 25.0
        elif bad_key == "bad_parity":
            v_bad["parity_replay"]["all_pass_1e4"] = False
        elif bad_key == "bad_pruned":
            v_bad["ogc_ablation_eval"]["geom_only_pruned"]["AP"] = 0.1430
        assert evaluate_decision1_gate(v_bad)["decision1_pass"] is False, f"Gate failed to reject {bad_key}"

    print("STEP4B_OGC_REPLAY SELF-TEST PASSED: 4_ablation_modes, gather_zero_geom, skip_unused_pruned, exception_restore, bn_buffer_audit, decision1_gate")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--repo", default="/content/stage_repo")
    p.add_argument("--val-images", default="/content/aitodr/yolo_woX/images/val")
    p.add_argument("--val-labels", default="/content/aitodr/labels_dota_val")
    p.add_argument("--step4a-dir", default="/content/drive/MyDrive/NCKH/repo/NCKH/experiments/q1_step4a_t4_multiseed")
    p.add_argument("--out", default="/content/q1_step4b_ogc_replay")
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--bootstrap", type=int, default=2000)
    p.add_argument("--require-gpu-substr", default="T4")
    p.add_argument("--self-test", action="store_true")
    args = p.parse_args()

    if args.self_test:
        self_test()
        return

    res = run_step4b_replay(args)
    print("DECISION1 GATE:", json.dumps(res["decision1_gate"], indent=2), flush=True)


if __name__ == "__main__":
    main()
