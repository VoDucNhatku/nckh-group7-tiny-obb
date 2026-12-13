"""G1/G2 Unit & Mutation Tests for `step5_box_feature_route.py`."""

from __future__ import annotations

import copy
import sys
import tempfile
import unittest
from pathlib import Path

import torch

Q1_DIR = Path(__file__).resolve().parents[1]
if str(Q1_DIR) not in sys.path:
    sys.path.insert(0, str(Q1_DIR))

from step5_box_feature_route import (  # noqa: E402
    BoxLiveOBB26,
    _DetachedInputTower,
    attach_boxlive_head,
    build_matched_mock_trio,
    compare_obb_predictions_bit_exact,
    export_checkpoint_to_standard_obb26,
    unwrap_to_standard_obb26,
    verify_single_execution_and_routing,
)


class _MutatedDoubleCallBoxLive(BoxLiveOBB26):
    """G2 mutation: simulates naive buggy implementation calling `forward_head` then re-calling `one2one_cv2`."""

    def forward(self, x):
        preds_o2m = self.base_head.forward_head(x, **self.base_head.one2many)
        x_det = [xi.detach() for xi in x]
        preds_o2o = self.base_head.forward_head(x_det, **self.base_head.one2one)
        # Bug: calling one2one_cv2 a SECOND time -> double BN update & tower call count == 2!
        preds_o2o["boxes"] = torch.cat(
            [m(f).flatten(2) for m, f in zip(self.base_head.one2one_cv2, x)], dim=2
        )
        return {"one2many": preds_o2m, "one2one": preds_o2o} if self.training else super().forward(x)


class _MutatedClsLeakBoxLive(BoxLiveOBB26):
    """G2 mutation: accidentally leaves `one2one_cv3` (cls) receiving live `x`."""

    def _build_routed_o2o_heads(self):
        d = super()._build_routed_o2o_heads()
        d["cls_head"] = self.base_head.one2one_cv3
        return d


class _MutatedAngLeakBoxLive(BoxLiveOBB26):
    """G2 mutation: accidentally leaves `one2one_cv4` (angle) receiving live `x`."""

    def _build_routed_o2o_heads(self):
        d = super()._build_routed_o2o_heads()
        d["angle_head"] = self.base_head.one2one_cv4
        return d


class _MutatedDetachTower(BoxLiveOBB26):
    """G2 mutation: accidentally detaches ALL three `one2one` towers."""

    def _build_routed_o2o_heads(self):
        d = super()._build_routed_o2o_heads()
        d["box_head"] = [_DetachedInputTower(m) for m in self.base_head.one2one_cv2]
        return d


class Step5BoxFeatureRouteTests(unittest.TestCase):
    def test_clean_trio_passes_all_invariants(self):
        ctrl, boxlive, fulllive = build_matched_mock_trio(seed=7)
        x = torch.randn((2, 3, 64, 64), dtype=torch.float32)
        orig_e2e = bool(ctrl.model[-1].end2end)
        # Freeze one parameter deliberately and confirm preflight restores its original requires_grad=False!
        first_p = next(ctrl.parameters())
        first_p.requires_grad_(False)
        res = verify_single_execution_and_routing(ctrl, boxlive, fulllive, x)
        self.assertEqual(bool(ctrl.model[-1].end2end), orig_e2e)
        self.assertFalse(first_p.requires_grad)
        self.assertTrue(res["preflight_pass"])
        self.assertEqual(res["grad_ctrl_o2o_full_shared"], 0.0)
        self.assertEqual(res["grad_boxlive_cls_ang_shared"], 0.0)
        self.assertGreater(res["grad_boxlive_boxes_only_shared"], 0.0)
        self.assertLess(res["grad_boxlive_full_vs_box_max_diff"], 1e-6)
        self.assertGreater(res["grad_fulllive_cls_ang_shared"], 0.0)
        self.assertLess(res["unwrap_eval_diffs"]["end2end_True"], 1e-6)
        self.assertLess(res["unwrap_eval_diffs"]["end2end_False"], 1e-6)

    def test_compare_obb_predictions_bit_exact_cases(self):
        # Both empty -> exact pass without calling .max() on empty tensor
        empty_r = compare_obb_predictions_bit_exact(
            torch.zeros((0, 5)), torch.zeros((0,)), torch.zeros((0,)),
            torch.zeros((0, 5)), torch.zeros((0,)), torch.zeros((0,)),
        )
        self.assertTrue(empty_r["exact"])

        xy = torch.tensor([[10.0, 20.0, 4.0, 6.0, 0.1]])
        cf = torch.tensor([0.8])
        cl = torch.tensor([2.0])
        self.assertTrue(compare_obb_predictions_bit_exact(xy, cf, cl, xy.clone(), cf.clone(), cl.clone())["exact"])

        # G2: class-ID-only mismatch (1.0 vs 1.5), +0.0 vs -0.0, dtype mismatch, and box delta MUST all fail
        self.assertFalse(compare_obb_predictions_bit_exact(xy, cf, cl, xy.clone(), cf.clone(), torch.tensor([2.5]))["exact"])
        self.assertFalse(compare_obb_predictions_bit_exact(xy, cf, cl, xy.clone(), cf.clone(), cl.double())["exact"])
        z_pos = torch.tensor([[0.0, 20.0, 4.0, 6.0, 0.1]])
        z_neg = torch.tensor([[-0.0, 20.0, 4.0, 6.0, 0.1]])
        self.assertFalse(compare_obb_predictions_bit_exact(z_pos, cf, cl, z_neg, cf, cl)["exact"])
        self.assertFalse(compare_obb_predictions_bit_exact(xy, cf, cl, xy + 1e-6, cf.clone(), cl.clone())["exact"])

    def test_g2_rejects_double_call_double_bn_bug(self):
        ctrl, _box, fulllive = build_matched_mock_trio(seed=11)
        buggy = copy.deepcopy(ctrl)
        buggy.model[-1] = _MutatedDoubleCallBoxLive(buggy.model[-1], route_mode="box_live")
        x = torch.randn((2, 3, 64, 64), dtype=torch.float32)
        with self.assertRaises(AssertionError):
            verify_single_execution_and_routing(ctrl, buggy, fulllive, x)

    def test_g2_rejects_cls_or_angle_grad_leaks(self):
        ctrl, _box, fulllive = build_matched_mock_trio(seed=13)
        x = torch.randn((2, 3, 64, 64), dtype=torch.float32)
        for cls_mut in (_MutatedClsLeakBoxLive, _MutatedAngLeakBoxLive, _MutatedDetachTower):
            buggy = copy.deepcopy(ctrl)
            buggy.model[-1] = cls_mut(buggy.model[-1], route_mode="box_live")
            with self.subTest(mut=cls_mut.__name__):
                with self.assertRaises(AssertionError):
                    verify_single_execution_and_routing(ctrl, buggy, fulllive, x)

    def test_invalid_route_mode_and_unknown_o2o_key_rejected(self):
        ctrl, _, _ = build_matched_mock_trio(seed=17)
        with self.assertRaises(ValueError):
            BoxLiveOBB26(copy.deepcopy(ctrl.model[-1]), route_mode="typo_mode")

        head_clone = copy.deepcopy(ctrl.model[-1])

        class _BadOne2OneHead(type(head_clone)):
            @property
            def one2one(self):
                d = super().one2one
                d["unexpected_tower"] = self.one2one_cv2
                return d

        head_clone.__class__ = _BadOne2OneHead
        wrap = BoxLiveOBB26(head_clone, route_mode="box_live")
        with self.assertRaises(RuntimeError):
            wrap([torch.randn(1, 32, 8, 8), torch.randn(1, 32, 4, 4), torch.randn(1, 32, 2, 2)])

    def test_export_checkpoint_to_standard_obb26_roundtrip_parity(self):
        ctrl, boxlive, _ = build_matched_mock_trio(seed=23)
        x = torch.randn((2, 3, 64, 64), dtype=torch.float32)
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            src_pt = td_p / "boxlive_last.pt"
            dst_pt = td_p / "boxlive_std.pt"
            torch.save({"epoch": 23, "model": copy.deepcopy(boxlive), "ema": copy.deepcopy(boxlive)}, src_pt)
            meta = export_checkpoint_to_standard_obb26(src_pt, dst_pt)
            self.assertEqual(meta["head_types_before"]["model"], "BoxLiveOBB26")
            self.assertEqual(meta["head_types_after"]["model"], type(ctrl.model[-1]).__name__)
            self.assertEqual(meta["head_types_after"]["ema"], type(ctrl.model[-1]).__name__)
            self.assertEqual(meta["param_counts"]["model"], sum(p.numel() for p in ctrl.parameters()))

            loaded = torch.load(dst_pt, map_location="cpu", weights_only=False)
            reloaded_ema = loaded["ema"].eval()
            ctrl.eval()
            for e2e_flag in (True, False):
                reloaded_ema.model[-1].end2end = e2e_flag
                ctrl.model[-1].end2end = e2e_flag
                with torch.no_grad():
                    y_ref = ctrl(x)[0]
                    y_exp = reloaded_ema(x)[0]
                    self.assertLess(float((y_ref - y_exp).abs().max().item()), 1e-6)


if __name__ == "__main__":
    unittest.main()
