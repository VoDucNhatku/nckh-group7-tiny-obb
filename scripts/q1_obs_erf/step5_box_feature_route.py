"""Step-5 Single-Execution Selective Feature Routing (`BoxLiveOBB26`) for YOLO26n-OBB.

Motivation (Step-4B & Two-Round Pivot Audit):
  In Ultralytics `OBB26`, `forward()` calls `self.forward_head([xi.detach() for xi in x], **self.one2one)`,
  cutting ALL gradient flow from the `one2one` branch into shared `backbone` + `neck` features.
  `BoxLiveOBB26` feeds live (non-detached) shared pyramid features `[P3, P4, P5]` strictly to
  `one2one_cv2` (box localization tower) during training while keeping inputs to `one2one_cv3`
  (classification) and `one2one_cv4` (angle) detached.

Key Invariants:
  1. Single-Execution Tower Routing: Each sub-tower (`cv2/3/4`, `one2one_cv2/3/4`) runs ONCE per forward
     (no second pass overwriting `boxes`, zero BatchNorm double-update).
  2. Zero Added Inference Cost: Unwraps cleanly back to stock `OBB26` via `unwrap_to_standard_obb26`
     and `export_checkpoint_to_standard_obb26` with identical `n_params` and bit-exact inference parity.
  3. Reuses `_BaseThreeScaleOBB26Wrapper` from `q1_step2_modules.py` without mutating any frozen file.
"""

from __future__ import annotations

import copy
import hashlib
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn

from q1_step2_modules import _BaseThreeScaleOBB26Wrapper, _MockBaseOBB26

VALID_ROUTE_MODES = ("detached", "box_live", "full_live")


def sha256_file_bytes(path: Path) -> str:
    """Compute SHA256 hex digest of a file on disk."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class _DetachedInputTower:
    """Stateless non-Module callable proxy that detaches feature input before calling a tower."""

    __slots__ = ("_mod",)

    def __init__(self, mod: nn.Module):
        self._mod = mod

    def __call__(self, x: torch.Tensor, *args, **kwargs):
        return self._mod(x.detach(), *args, **kwargs)


class BoxLiveOBB26(_BaseThreeScaleOBB26Wrapper):
    """Training-only selective gradient-routing wrapper over `OBB26`.

    Modes:
      - `detached`: matches stock `OBB26` (`[xi.detach() for xi in x]` to all 3 `one2one` towers).
      - `box_live`: live `x` into `one2one_cv2` ONLY; detached `x` into `one2one_cv3` & `one2one_cv4`.
      - `full_live`: live `x` into all 3 `one2one` towers (`one2one_cv2/3/4`).
    """

    def __init__(self, base_head: nn.Module, route_mode: str = "box_live"):
        if route_mode not in VALID_ROUTE_MODES:
            raise ValueError(f"Unknown route_mode={route_mode!r}; expected one of {VALID_ROUTE_MODES}")
        if getattr(base_head, "one2one_cv2", None) is None:
            raise RuntimeError("BoxLiveOBB26 requires base_head.one2one_cv2 to exist")
        if getattr(base_head, "one2one_cv3", None) is None:
            raise RuntimeError("BoxLiveOBB26 requires base_head.one2one_cv3 to exist")
        if getattr(base_head, "one2one_cv4", None) is None:
            raise RuntimeError("BoxLiveOBB26 requires base_head.one2one_cv4 to exist")
        super().__init__(base_head)
        self.route_mode = str(route_mode)

    def _build_routed_o2o_heads(self) -> Dict[str, Any]:
        """Build `one2one` head kwargs by module identity, detaching cls/angle tower inputs for `box_live`."""
        bh = self.base_head
        orig_o2o = dict(bh.one2one)
        box_ml = bh.one2one_cv2
        cls_ml = bh.one2one_cv3
        ang_ml = bh.one2one_cv4

        routed: Dict[str, Any] = {}
        saw_box = False
        saw_cls = False
        saw_ang = False
        for k, val in orig_o2o.items():
            if val is box_ml:
                if saw_box:
                    raise RuntimeError(f"Duplicate box tower in base_head.one2one key={k!r}")
                routed[k] = val
                saw_box = True
            elif val is cls_ml:
                if saw_cls:
                    raise RuntimeError(f"Duplicate cls tower in base_head.one2one key={k!r}")
                routed[k] = [_DetachedInputTower(m) for m in val]
                saw_cls = True
            elif val is ang_ml:
                if saw_ang:
                    raise RuntimeError(f"Duplicate angle tower in base_head.one2one key={k!r}")
                routed[k] = [_DetachedInputTower(m) for m in val]
                saw_ang = True
            else:
                raise RuntimeError(
                    f"Unexpected entry in base_head.one2one key={k!r}; refusing unverified routing bypass."
                )
        if not (saw_box and saw_cls and saw_ang):
            raise RuntimeError(
                f"Incomplete one2one towers found (box={saw_box}, cls={saw_cls}, ang={saw_ang}); keys={list(orig_o2o)}"
            )
        return routed

    def _refine_one2one(self, o2o: Dict[str, Any], feats: List[torch.Tensor]) -> Dict[str, Any]:
        return o2o

    def forward(self, x: List[torch.Tensor]):
        has_o2m = getattr(self.base_head, "cv2", None) is not None
        has_o2o = getattr(self.base_head, "one2one_cv2", None) is not None

        preds_o2m = self.base_head.forward_head(x, **self.base_head.one2many) if has_o2m else None
        preds_o2o = None
        if has_o2o:
            if not self.training or self.route_mode == "full_live":
                preds_o2o = self.base_head.forward_head(x, **self.base_head.one2one)
            elif self.route_mode == "detached":
                x_det = [xi.detach() for xi in x]
                preds_o2o = self.base_head.forward_head(x_det, **self.base_head.one2one)
            elif self.route_mode == "box_live":
                routed = self._build_routed_o2o_heads()
                preds_o2o = self.base_head.forward_head(x, **routed)
                if isinstance(preds_o2o, dict) and "feats" in preds_o2o:
                    preds_o2o["feats"] = [f.detach() for f in preds_o2o["feats"]]
            else:
                raise RuntimeError(f"Unsupported route_mode={self.route_mode!r}")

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


def register_step5_modules_in_ultralytics():
    """Expose `BoxLiveOBB26` to Ultralytics namespaces for safe torch.load / checkpoint unpickling."""
    try:
        import ultralytics.nn.modules as um
        import ultralytics.nn.tasks as ut

        setattr(um, BoxLiveOBB26.__name__, BoxLiveOBB26)
        ut.__dict__[BoxLiveOBB26.__name__] = BoxLiveOBB26
    except ImportError:
        pass


def attach_boxlive_head(model: nn.Module, route_mode: str = "box_live") -> BoxLiveOBB26:
    """Wrap `model.model[-1]` in `BoxLiveOBB26` cleanly AFTER loading init weights."""
    register_step5_modules_in_ultralytics()
    base_head = model.model[-1]
    if isinstance(base_head, BoxLiveOBB26):
        raise RuntimeError("model.model[-1] is already wrapped in BoxLiveOBB26")
    wrapped = BoxLiveOBB26(base_head, route_mode=route_mode)
    model.model[-1] = wrapped
    model.stride = wrapped.stride
    return wrapped


def unwrap_to_standard_obb26(model: nn.Module) -> nn.Module:
    """Unwrap `BoxLiveOBB26` back to standard `OBB26` (`base_head`) in-place with zero graph overhead."""
    if hasattr(model, "model") and isinstance(model.model, (nn.ModuleList, nn.Sequential)) and len(model.model) > 0:
        head = model.model[-1]
        if isinstance(head, BoxLiveOBB26):
            base = head.base_head
            model.model[-1] = base
            if hasattr(base, "stride"):
                model.stride = base.stride
    remaining = [type(m).__name__ for m in model.modules() if isinstance(m, BoxLiveOBB26)]
    if remaining:
        raise RuntimeError(f"BoxLiveOBB26 still present after unwrap: {remaining}")
    return model


def export_checkpoint_to_standard_obb26(src_pt: Path, dst_pt: Path) -> Dict[str, Any]:
    """Export a Step-5 checkpoint to an ordinary `OBB26` checkpoint and verify zero parameter delta."""
    register_step5_modules_in_ultralytics()
    ckpt = torch.load(src_pt, map_location="cpu", weights_only=False)
    head_types_before: Dict[str, Optional[str]] = {}
    head_types_after: Dict[str, Optional[str]] = {}
    param_counts: Dict[str, Optional[int]] = {}

    for slot in ("model", "ema"):
        mod = ckpt.get(slot)
        if mod is None:
            head_types_before[slot] = None
            head_types_after[slot] = None
            param_counts[slot] = None
            continue
        n_before = sum(p.numel() for p in mod.parameters())
        head_types_before[slot] = type(mod.model[-1]).__name__ if hasattr(mod, "model") else None
        unwrap_to_standard_obb26(mod)
        n_after = sum(p.numel() for p in mod.parameters())
        if n_before != n_after:
            raise RuntimeError(f"Parameter count changed on unwrap for slot={slot}: {n_before} -> {n_after}")
        head_types_after[slot] = type(mod.model[-1]).__name__ if hasattr(mod, "model") else None
        if head_types_after[slot] == BoxLiveOBB26.__name__:
            raise RuntimeError(f"Failed to unwrap slot={slot} from BoxLiveOBB26")
        param_counts[slot] = int(n_after)

    dst_pt.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst_pt.with_suffix(dst_pt.suffix + ".tmp")
    torch.save(ckpt, tmp)
    tmp.replace(dst_pt)
    return {
        "src_pt": str(src_pt),
        "dst_pt": str(dst_pt),
        "dst_sha256": sha256_file_bytes(dst_pt),
        "head_types_before": head_types_before,
        "head_types_after": head_types_after,
        "param_counts": param_counts,
    }


def partition_shared_vs_o2o_params(model: nn.Module) -> Tuple[List[nn.Parameter], Dict[str, List[nn.Parameter]]]:
    """Partition parameters exhaustively into shared (`backbone+neck+o2m`) vs `one2one` sub-towers."""
    shared: List[nn.Parameter] = []
    o2o: Dict[str, List[nn.Parameter]] = {"box": [], "cls": [], "angle": [], "other": []}
    seen = set()
    for name, p in model.named_parameters():
        pid = id(p)
        if pid in seen:
            continue
        seen.add(pid)
        segs = name.split(".")
        if any(s.startswith("one2one_cv2") for s in segs):
            o2o["box"].append(p)
        elif any(s.startswith("one2one_cv3") for s in segs):
            o2o["cls"].append(p)
        elif any(s.startswith("one2one_cv4") for s in segs):
            o2o["angle"].append(p)
        elif any(s.startswith("one2one_") for s in segs):
            o2o["other"].append(p)
        else:
            shared.append(p)
    assert len(shared) + sum(len(v) for v in o2o.values()) == len(seen)
    return shared, o2o


def compare_obb_predictions_bit_exact(
    xywhr_a: torch.Tensor,
    conf_a: torch.Tensor,
    cls_a: torch.Tensor,
    xywhr_b: torch.Tensor,
    conf_b: torch.Tensor,
    cls_b: torch.Tensor,
) -> Dict[str, Any]:
    """Compare two OBB prediction sets with raw-byte bit-exact equality on boxes, confidences, and classes."""
    na, nb = int(xywhr_a.shape[0]), int(xywhr_b.shape[0])
    if na != nb or xywhr_a.shape != xywhr_b.shape or conf_a.shape != conf_b.shape or cls_a.shape != cls_b.shape:
        return {
            "exact": False,
            "reason": "shape_mismatch",
            "n_a": na,
            "n_b": nb,
            "max_xywhr_diff": float("inf"),
            "max_conf_diff": float("inf"),
            "cls_exact": False,
        }
    if (xywhr_a.dtype != xywhr_b.dtype) or (conf_a.dtype != conf_b.dtype) or (cls_a.dtype != cls_b.dtype):
        return {
            "exact": False,
            "reason": "dtype_mismatch",
            "n_a": na,
            "n_b": nb,
            "max_xywhr_diff": float("inf"),
            "max_conf_diff": float("inf"),
            "cls_exact": False,
        }
    if na == 0:
        return {
            "exact": True,
            "reason": "both_empty",
            "n_a": 0,
            "n_b": 0,
            "max_xywhr_diff": 0.0,
            "max_conf_diff": 0.0,
            "cls_exact": True,
        }
    xa, xb = xywhr_a.detach().cpu().contiguous(), xywhr_b.detach().cpu().contiguous()
    fa, fb = conf_a.detach().cpu().contiguous(), conf_b.detach().cpu().contiguous()
    ca, cb = cls_a.detach().cpu().contiguous(), cls_b.detach().cpu().contiguous()

    # Byte-level equality catches +0.0 vs -0.0, NaNs, and fractional class IDs (e.g. 1.0 vs 1.5)
    eq_x = xa.numpy().tobytes() == xb.numpy().tobytes()
    eq_f = fa.numpy().tobytes() == fb.numpy().tobytes()
    eq_c = ca.numpy().tobytes() == cb.numpy().tobytes()
    return {
        "exact": bool(eq_x and eq_f and eq_c),
        "reason": "ok" if (eq_x and eq_f and eq_c) else "bit_mismatch",
        "n_a": na,
        "n_b": nb,
        "max_xywhr_diff": float((xa.float() - xb.float()).abs().max().item()),
        "max_conf_diff": float((fa.float() - fb.float()).abs().max().item()),
        "cls_exact": bool(eq_c),
    }


def _grad_l2_norm(params: Sequence[nn.Parameter]) -> float:
    sq = 0.0
    for p in params:
        if p.grad is not None:
            g = p.grad.detach().float()
            sq += float((g * g).sum().item())
    return float(sq ** 0.5)


def _count_tower_calls_and_check_bn(
    ctrl_model: nn.Module,
    test_model: nn.Module,
    sample_input: torch.Tensor,
) -> Dict[str, Any]:
    """Run one matched training forward on both models, asserting identical tower counts, BN stats, and outputs."""
    def _run_counted(net: nn.Module) -> Tuple[Dict[str, Any], Dict[str, int]]:
        head = net.model[-1]
        base = getattr(head, "base_head", head)
        counts: Dict[str, int] = {}
        handles = []
        for tname in ("cv2", "cv3", "cv4", "one2one_cv2", "one2one_cv3", "one2one_cv4"):
            ml = getattr(base, tname, None)
            if isinstance(ml, nn.ModuleList):
                for idx, mod in enumerate(ml):
                    key = f"{tname}.{idx}"
                    counts[key] = 0

                    def _mk(k=key):
                        def _hk(_m, _in, _out):
                            counts[k] += 1

                        return _hk

                    handles.append(mod.register_forward_hook(_mk()))
        try:
            net.train()
            with torch.no_grad():
                out = net(sample_input)
        finally:
            for h in handles:
                h.remove()
        return out, counts

    out_c, cnt_c = _run_counted(ctrl_model)
    out_t, cnt_t = _run_counted(test_model)

    if cnt_c != cnt_t:
        raise AssertionError(f"Tower call count mismatch: ctrl={cnt_c} vs test={cnt_t}")
    bad_cnt = {k: v for k, v in cnt_t.items() if v != 1}
    if bad_cnt:
        raise AssertionError(f"Double/zero tower execution detected (expected 1 per tower): {bad_cnt}")

    # Verify identical BN buffers (`num_batches_tracked`, `running_mean`, `running_var`)
    sd_c = {k.replace("model.23.base_head.", "model.23.").replace(".base_head.", "."): v for k, v in ctrl_model.state_dict().items()}
    sd_t = {k.replace("model.23.base_head.", "model.23.").replace(".base_head.", "."): v for k, v in test_model.state_dict().items()}
    if sorted(sd_c.keys()) != sorted(sd_t.keys()):
        raise AssertionError("State dict keys mismatch between control and routed model")
    max_bn_diff = 0.0
    for k in sd_c:
        if any(suf in k for suf in ("num_batches_tracked", "running_mean", "running_var")):
            diff = float((sd_c[k].float() - sd_t[k].float()).abs().max().item())
            max_bn_diff = max(max_bn_diff, diff)
            if diff > 1e-6:
                raise AssertionError(f"BatchNorm buffer mismatch on {k}: diff={diff}")

    # Verify identical forward predictions on both branches
    max_fwd_diff = 0.0
    for br in ("one2many", "one2one"):
        for tk in ("boxes", "scores", "angle"):
            d = float((out_c[br][tk].float() - out_t[br][tk].float()).abs().max().item())
            max_fwd_diff = max(max_fwd_diff, d)
            if d > 1e-5:
                raise AssertionError(f"Forward output mismatch on {br}.{tk}: max_abs_diff={d}")

    return {"tower_calls": cnt_t, "max_bn_diff": max_bn_diff, "max_fwd_diff": max_fwd_diff}


def verify_single_execution_and_routing(
    ctrl_model: nn.Module,
    boxlive_model: nn.Module,
    fulllive_model: nn.Module,
    sample_input: torch.Tensor,
    o2o_criterion: Optional[Callable[[Dict[str, Any]], Tuple[torch.Tensor, Optional[Any]]]] = None,
) -> Dict[str, Any]:
    """Verify Red-Team Mod #1 invariants end-to-end on matched-weight models without mutating weights.

    Checks:
      1. Forward parity, single-call tower counts (`== 1`), identical BN buffers (`num_batches_tracked`, etc.).
      2. Optional matched E2E criterion loss parity BEFORE backward (`loss_diff < 1e-5`).
      3. Gradient isolation probes:
         - control (`o2o` full) -> `shared_grad == 0.0`, `o2o_grad > 0.0`
         - box_live (`o2o` cls+angle ONLY) -> `shared_grad == 0.0`, `cls/ang > 0.0`, `box == 0.0`
         - box_live (`o2o` boxes ONLY) -> `shared_grad > 0.0`, `box > 0.0`
         - box_live (`o2o` full vs `o2o` boxes ONLY) -> identical shared grads (`< 1e-6`)
         - full_live (`o2o` cls+angle ONLY) -> `shared_grad > 0.0` (counter-test proving probe catches leaks!)
      4. Unwrap to standard `OBB26` inference parity (`end2end=True` and `end2end=False`).
    """
    orig_states = []
    for m in (ctrl_model, boxlive_model, fulllive_model):
        head_m = m.model[-1]
        req_map = {id(p): bool(p.requires_grad) for p in m.parameters()}
        orig_states.append((bool(m.training), getattr(head_m, "end2end", None), req_map))

    snapshots: List[Optional[Dict[str, torch.Tensor]]] = [None, None, None]
    try:
        for idx_m, m in enumerate((ctrl_model, boxlive_model, fulllive_model)):
            for p in m.parameters():
                p.requires_grad_(True)
            snapshots[idx_m] = {k: v.detach().clone() for k, v in m.state_dict().items()}
        fwd_box = _count_tower_calls_and_check_bn(ctrl_model, boxlive_model, sample_input)
        # Restore BN buffers touched during _count_tower_calls_and_check_bn before testing fulllive
        ctrl_model.load_state_dict(snapshots[0], strict=True)
        boxlive_model.load_state_dict(snapshots[1], strict=True)
        fulllive_model.load_state_dict(snapshots[2], strict=True)
        fwd_full = _count_tower_calls_and_check_bn(ctrl_model, fulllive_model, sample_input)

        # Freeze BN running stats during gradient probes so zero-state mismatch stays exact
        def _freeze_bn_stats(net: nn.Module, flag: bool):
            for mod in net.modules():
                if isinstance(mod, nn.BatchNorm2d):
                    mod.track_running_stats = flag

        ctrl_model.load_state_dict(snapshots[0], strict=True)
        boxlive_model.load_state_dict(snapshots[1], strict=True)
        fulllive_model.load_state_dict(snapshots[2], strict=True)

        # Criterion pre-backward parity check (matched loss on identical o2o inputs)
        crit_loss_diff = None
        if o2o_criterion is not None:
            with torch.no_grad():
                ctrl_model.train()
                boxlive_model.train()
                _freeze_bn_stats(ctrl_model, False)
                _freeze_bn_stats(boxlive_model, False)
                p_c = ctrl_model(sample_input)
                p_b = boxlive_model(sample_input)
                l_c = o2o_criterion(p_c)
                l_b = o2o_criterion(p_b)
                t_c = l_c[0] if isinstance(l_c, tuple) else l_c
                t_b = l_b[0] if isinstance(l_b, tuple) else l_b
                crit_loss_diff = float((t_c.float() - t_b.float()).abs().max().item())
                if crit_loss_diff > 1e-5:
                    raise AssertionError(f"Matched pre-backward criterion loss diff too large: {crit_loss_diff}")

        def _probe_o2o_grads(net: nn.Module, loss_kind: str) -> Tuple[float, Dict[str, float], List[torch.Tensor]]:
            _freeze_bn_stats(net, False)
            net.train()
            net.zero_grad(set_to_none=True)
            out = net(sample_input)
            o2o = out["one2one"]
            if loss_kind == "full":
                lv = o2o["boxes"].square().mean() + o2o["scores"].square().mean() + o2o["angle"].square().mean()
            elif loss_kind == "boxes_only":
                lv = o2o["boxes"].square().mean()
            elif loss_kind == "cls_ang_only":
                lv = o2o["scores"].square().mean() + o2o["angle"].square().mean()
            else:
                raise ValueError(loss_kind)
            lv.backward()
            sh_p, o2o_p = partition_shared_vs_o2o_params(net)
            sh_norm = _grad_l2_norm(sh_p)
            o2o_norms = {k: _grad_l2_norm(v) for k, v in o2o_p.items() if v}
            sh_vecs = [p.grad.detach().float().clone() if p.grad is not None else torch.zeros_like(p, dtype=torch.float32) for p in sh_p]
            net.zero_grad(set_to_none=True)
            return sh_norm, o2o_norms, sh_vecs

        g_ctrl_full, o2o_ctrl_full, _ = _probe_o2o_grads(ctrl_model, "full")
        if g_ctrl_full != 0.0:
            raise AssertionError(f"Control leaked one2one grad to shared params: {g_ctrl_full}")
        if o2o_ctrl_full.get("box", 0.0) <= 0.0 or o2o_ctrl_full.get("cls", 0.0) <= 0.0 or o2o_ctrl_full.get("angle", 0.0) <= 0.0:
            raise AssertionError(f"Control o2o heads received zero grad: {o2o_ctrl_full}")

        g_box_ca, o2o_box_ca, _ = _probe_o2o_grads(boxlive_model, "cls_ang_only")
        if g_box_ca != 0.0:
            raise AssertionError(f"BoxLive leaked cls/angle grad to shared params: {g_box_ca}")
        if o2o_box_ca.get("cls", 0.0) <= 0.0 or o2o_box_ca.get("angle", 0.0) <= 0.0 or o2o_box_ca.get("box", 0.0) != 0.0:
            raise AssertionError(f"Unexpected BoxLive cls_ang_only head grads: {o2o_box_ca}")

        g_box_bx, o2o_box_bx, vec_bx = _probe_o2o_grads(boxlive_model, "boxes_only")
        if g_box_bx <= 0.0 or o2o_box_bx.get("box", 0.0) <= 0.0:
            raise AssertionError(f"BoxLive failed to propagate box grad to shared params: sh={g_box_bx}, {o2o_box_bx}")

        g_box_full, _, vec_full = _probe_o2o_grads(boxlive_model, "full")
        full_vs_box_diff = max(float((va - vb).abs().max().item()) for va, vb in zip(vec_full, vec_bx))
        if full_vs_box_diff > 1e-5:
            raise AssertionError(
                f"BoxLive full-o2o shared grads differ from boxes_only shared grads (leak!): {full_vs_box_diff}"
            )

        g_full_ca, o2o_full_ca, _ = _probe_o2o_grads(fulllive_model, "cls_ang_only")
        if g_full_ca <= 0.0:
            raise AssertionError(f"FullLive counter-test failed: expected >0 shared grad on cls_ang_only, got {g_full_ca}")

        # 4. Unwrap parity check on eval inputs (`end2end=True` and `end2end=False`) using clones so ctrl is untouched
        ctrl_model.load_state_dict(snapshots[0], strict=True)
        boxlive_model.load_state_dict(snapshots[1], strict=True)
        ctrl_copy = copy.deepcopy(ctrl_model).eval()
        box_copy = copy.deepcopy(boxlive_model).eval()
        unwrap_to_standard_obb26(box_copy)
        if type(box_copy.model[-1]) is not type(ctrl_copy.model[-1]):
            raise AssertionError(
                f"Unwrapped head class {type(box_copy.model[-1])} != control {type(ctrl_copy.model[-1])}"
            )
        n_params_ctrl = sum(p.numel() for p in ctrl_copy.parameters())
        n_params_unw = sum(p.numel() for p in box_copy.parameters())
        if n_params_ctrl != n_params_unw:
            raise AssertionError(f"Param count mismatch after unwrap: {n_params_ctrl} vs {n_params_unw}")

        unwrap_diffs: Dict[str, float] = {}
        x_ev = sample_input.detach()
        for e2e_flag in (True, False):
            ctrl_copy.model[-1].end2end = e2e_flag
            box_copy.model[-1].end2end = e2e_flag
            with torch.no_grad():
                yc = ctrl_copy(x_ev)
                yu = box_copy(x_ev)
                tc = yc[0] if isinstance(yc, tuple) else yc
                tu = yu[0] if isinstance(yu, tuple) else yu
                diff = float((tc.float() - tu.float()).abs().max().item())
                unwrap_diffs[f"end2end_{e2e_flag}"] = diff
                if diff > 1e-5:
                    raise AssertionError(f"Unwrap eval parity failed (end2end={e2e_flag}): diff={diff}")

        return {
            "preflight_pass": True,
            "fwd_boxlive": fwd_box,
            "fwd_fulllive": fwd_full,
            "criterion_loss_diff": crit_loss_diff,
            "grad_ctrl_o2o_full_shared": g_ctrl_full,
            "grad_boxlive_cls_ang_shared": g_box_ca,
            "grad_boxlive_boxes_only_shared": g_box_bx,
            "grad_boxlive_full_shared": g_box_full,
            "grad_boxlive_full_vs_box_max_diff": full_vs_box_diff,
            "grad_fulllive_cls_ang_shared": g_full_ca,
            "unwrap_param_count": n_params_unw,
            "unwrap_eval_diffs": unwrap_diffs,
        }
    finally:
        for mod, snap, (was_tr, orig_e2e, req_map) in zip((ctrl_model, boxlive_model, fulllive_model), snapshots, orig_states):
            for sub in mod.modules():
                if isinstance(sub, nn.BatchNorm2d):
                    sub.track_running_stats = True
            if snap is not None:
                mod.load_state_dict(snap, strict=True)
            mod.train(was_tr)
            if orig_e2e is not None and hasattr(mod.model[-1], "end2end"):
                mod.model[-1].end2end = orig_e2e
            for p in mod.parameters():
                if id(p) in req_map:
                    p.requires_grad_(req_map[id(p)])


class _MockBNBaseOBB26(_MockBaseOBB26):
    """CPU mock with BatchNorm2d inside all 6 towers so BN double-execution bugs are genuinely caught."""

    def __init__(self, nc: int = 8, c3: int = 32):
        super().__init__(nc=nc, c3=c3)
        def _tower(c_out: int) -> nn.ModuleList:
            return nn.ModuleList(
                [
                    nn.Sequential(
                        nn.Conv2d(c3, c3, 3, padding=1, bias=False),
                        nn.BatchNorm2d(c3),
                        nn.SiLU(inplace=True),
                        nn.Conv2d(c3, c_out, 1),
                    )
                    for _ in range(3)
                ]
            )

        self.cv2 = _tower(4)
        self.cv3 = _tower(nc)
        self.cv4 = _tower(1)
        self.one2one_cv2 = _tower(4)
        self.one2one_cv3 = _tower(nc)
        self.one2one_cv4 = _tower(1)


class _MockNeckPyramid(nn.Module):
    """Module-level 3-scale neck mock so `torch.save` pickles checkpoints cleanly."""

    def __init__(self, ch: int):
        super().__init__()
        self.p3 = nn.Sequential(nn.Conv2d(ch, ch, 3, padding=1, bias=False), nn.BatchNorm2d(ch), nn.SiLU(inplace=True))
        self.p4 = nn.Sequential(nn.Conv2d(ch, ch, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(ch), nn.SiLU(inplace=True))
        self.p5 = nn.Sequential(nn.Conv2d(ch, ch, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(ch), nn.SiLU(inplace=True))

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        f3 = self.p3(x)
        f4 = self.p4(f3)
        f5 = self.p5(f4)
        return [f3, f4, f5]


class _MockFullOBBNet(nn.Module):
    """3-layer `[backbone, neck, head]` CPU test double matching `model.model[-1]` indexing."""

    def __init__(self, nc: int = 8, c3: int = 32):
        super().__init__()
        bb = nn.Sequential(
            nn.Conv2d(3, c3, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(c3),
            nn.SiLU(inplace=True),
            nn.Conv2d(c3, c3, 3, stride=4, padding=1, bias=False),
            nn.BatchNorm2d(c3),
            nn.SiLU(inplace=True),
        )
        head = _MockBNBaseOBB26(nc=nc, c3=c3)
        self.model = nn.ModuleList([bb, _MockNeckPyramid(c3), head])
        self.stride = head.stride

    def forward(self, x: torch.Tensor):
        f = self.model[0](x)
        pyr = self.model[1](f)
        return self.model[2](pyr)


def build_matched_mock_trio(seed: int = 0) -> Tuple[_MockFullOBBNet, _MockFullOBBNet, _MockFullOBBNet]:
    """Create 3 weight-identical `(control, box_live, full_live)` CPU mock networks."""
    torch.manual_seed(seed)
    ctrl = _MockFullOBBNet(nc=8, c3=32)
    boxlive = copy.deepcopy(ctrl)
    fulllive = copy.deepcopy(ctrl)
    attach_boxlive_head(boxlive, route_mode="box_live")
    attach_boxlive_head(fulllive, route_mode="full_live")
    return ctrl, boxlive, fulllive


def self_test():
    ctrl, boxlive, fulllive = build_matched_mock_trio(seed=42)
    x = torch.randn((2, 3, 64, 64), dtype=torch.float32)
    res = verify_single_execution_and_routing(ctrl, boxlive, fulllive, x)
    assert res["preflight_pass"] is True
    assert res["grad_ctrl_o2o_full_shared"] == 0.0
    assert res["grad_boxlive_cls_ang_shared"] == 0.0
    assert res["grad_boxlive_boxes_only_shared"] > 0.0
    assert res["grad_boxlive_full_vs_box_max_diff"] < 1e-6
    assert res["grad_fulllive_cls_ang_shared"] > 0.0
    print(
        f"STEP5_BOX_FEATURE_ROUTE SELF-TEST PASSED: preflight_pass=True, "
        f"bn_diff={res['fwd_boxlive']['max_bn_diff']:.1e}, fwd_diff={res['fwd_boxlive']['max_fwd_diff']:.1e}, "
        f"sh_ca={res['grad_boxlive_cls_ang_shared']:.1f}, sh_box={res['grad_boxlive_boxes_only_shared']:.4f}, "
        f"full_vs_box_diff={res['grad_boxlive_full_vs_box_max_diff']:.2e}, "
        f"countertest_fulllive_ca={res['grad_fulllive_cls_ang_shared']:.4f}"
    )


if __name__ == "__main__":
    self_test()
