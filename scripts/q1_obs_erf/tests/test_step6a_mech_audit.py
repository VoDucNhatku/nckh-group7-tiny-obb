"""G1/G2 Unit & Adversarial Regression Tests for hardened `step6a_mech_audit.py`."""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch

Q1_DIR = Path(__file__).resolve().parents[1]
if str(Q1_DIR) not in sys.path:
    sys.path.insert(0, str(Q1_DIR))

from stage2_s17_diag import block_rotated_nms_probiou, xywhr_to_poly8_np  # noqa: E402
from step5_train_gate import _make_poly_iou_backend  # noqa: E402
from step6a_mech_audit import (  # noqa: E402
    SHIFT_VALS,
    _bootstrap_two_cycle_period8,
    _compare_preds_per_image,
    _o2o_pool_to_topk_preds,
    _resolve_raw_branch_dicts,
    assert_not_test_path,
    build_canonical_val_gt_and_reconcile,
    compute_confounder_stratified_did,
    compute_continuous_errors_only,
    compute_two_cycle_period8_stats,
    eval_coco_vt_official_style,
    evaluate_image_nested_stages,
    evaluate_step6a_gates,
    extract_soda_manifest,
    fast_nms_probiou_keep,
    full_image_oracle_rematch,
    poly8_to_canonical_xywhr,
    rotated_iou_matrix,
    run_drive_preflight,
    shift_bgr_img_integer,
    strict_paired_unit_diff_bootstrap,
)
import step6_smoke  # noqa: E402


class Step6AMechAuditTests(unittest.TestCase):
    def setUp(self):
        self.iou_be = _make_poly_iou_backend()

    def test_6x6_pixel_offset_iou_sensitivity(self):
        gt = np.array([[100.0, 100.0, 6.0, 6.0, 0.0]], dtype=np.float32)
        gp8 = xywhr_to_poly8_np(gt)
        for dx, expected in ((0.0, 1.0), (1.0, 30.0 / 42.0), (2.0, 0.5), (3.0, 1.0 / 3.0)):
            pr = xywhr_to_poly8_np(np.array([[100.0 + dx, 100.0, 6.0, 6.0, 0.0]], dtype=np.float32))
            got = float(rotated_iou_matrix(pr, gp8, iou_backend=self.iou_be)[0, 0])
            self.assertAlmostEqual(got, expected, places=4)

    def test_empty_high_score_keep_and_nested_stages(self):
        # Prediction passes 0.05 floor but NOT 0.25 floor -> must NOT raise IndexError (#2)
        gt_bx = np.array([[100.0, 100.0, 6.0, 6.0, 0.0]], dtype=np.float32)
        gp8 = xywhr_to_poly8_np(gt_bx)
        gt_cls = np.array([0], dtype=np.int64)
        st = evaluate_image_nested_stages(
            gp8, gt_cls, gp8, gp8, np.array([0], dtype=np.int64), np.array([0.12], dtype=np.float32),
            score_thrs=(0.25, 0.05), iou_backend=self.iou_be,
        )
        self.assertEqual(int(st[0.25]["matched_pred_idx_050"][0]), -1)
        self.assertFalse(bool(st[0.25]["matched_050"][0]))
        self.assertTrue(bool(st[0.05]["matched_050"][0]))

        # Monotonic 4-stage nesting + isolated raw_cov never contaminated by post_max_any (Defect #3)
        gt2 = np.array([[100.0, 100.0, 6.0, 6.0, 0.0], [100.4, 100.4, 6.0, 6.0, 0.0]], dtype=np.float32)
        gp2 = xywhr_to_poly8_np(gt2)
        st2 = evaluate_image_nested_stages(
            gp2, np.array([0, 0]), gp2[:1], gp2[:1], np.array([0]), np.array([0.4]),
            score_thrs=(0.25,), iou_backend=self.iou_be,
        )[0.25]
        self.assertEqual(int(st2["cls_cov_050"].sum()), 2)
        self.assertEqual(int(st2["matched_050"].sum()), 1)
        far_p8 = xywhr_to_poly8_np(np.array([[350.0, 350.0, 6.0, 6.0, 0.0]], dtype=np.float32))
        st_iso = evaluate_image_nested_stages(
            gp_bx := gp8, gt_cls, far_p8, gp_bx, np.array([0]), np.array([0.9]),
            score_thrs=(0.25,), iou_backend=self.iou_be,
        )[0.25]
        self.assertFalse(bool(st_iso["raw_cov_050"][0]))
        self.assertTrue(bool(st_iso["post_cov_050"][0]))
        self.assertEqual(int(st_iso["raw_lt_post_violations"]), 1)

    def test_12x4_90deg_angle_error_and_full_image_oracle_rematch(self):
        # Exact Astra #9 regression: 12x4 box rotated by 90 deg MUST have ~90 deg angle error and angle oracle=True (size=False)
        gt = np.array([[200.0, 200.0, 12.0, 4.0, 0.0]], dtype=np.float32)
        pr = np.array([[200.0, 200.0, 12.0, 4.0, math.pi * 0.5]], dtype=np.float32)
        gp8, pp8 = xywhr_to_poly8_np(gt), xywhr_to_poly8_np(pr)
        gcan, pcan = poly8_to_canonical_xywhr(gp8), poly8_to_canonical_xywhr(pp8)
        err = compute_continuous_errors_only(gp8, pp8, gcan, pcan, iou_backend=self.iou_be)
        self.assertAlmostEqual(err["angle_err_180deg_elongated_ge1_5"]["mean"], 90.0, places=2)

        or_res = full_image_oracle_rematch(
            gp8, np.array([0]), gcan, ["vt"], pp8, pcan, np.array([0]), np.array([0.8]),
            score_thr=0.25, target_bin="vt", iou_backend=self.iou_be,
        )
        self.assertFalse(bool(or_res["base"][1][0]))
        self.assertTrue(bool(or_res["oracle_angle"][1][0]))
        self.assertFalse(bool(or_res["oracle_size"][1][0]))
        self.assertFalse(bool(or_res["oracle_center"][1][0]))

    def test_confounder_did_collapse_and_nan_support_guards(self):
        # Pure confounder -> MH DiD ~ 0.0
        rows = []
        for seed in (1, 2):
            for sc in range(30):
                for idx in range(10):
                    subb = "vt_lt5.5" if idx < 5 else "vt_ge6.8"
                    starved = (idx != 4) if subb == "vt_lt5.5" else (idx == 5)
                    gain = 0.40 if subb == "vt_lt5.5" else 0.0
                    for arm, val in (("A0", 0.10), ("A2", 0.10 + gain)):
                        rows.append({"arm": arm, "seed": seed, "stem": f"s{sc}", "gt": idx, "scene": f"sc{sc}", "cls": "vehicle", "vt_subbin": subb, "density": "isolated", "starved_A0": starved, "det_025_0.5": val})
        out = compute_confounder_stratified_did(pd.DataFrame(rows), n_boot=200, seed=11)
        self.assertEqual(out["status"], "EVALUABLE")
        self.assertGreater(out["unadjusted_did_pp"], 20.0)
        self.assertAlmostEqual(out["stratified_mh_did_pp"], 0.0, places=5)

        # Disjoint support (only starved in one stratum, non-starved in another) -> MUST return NOT_EVALUABLE (#11)
        rows_disj = []
        for seed in (1, 2):
            for sc in range(20):
                for idx in range(2):
                    subb = "vt_lt5.5" if idx == 0 else "vt_ge6.8"
                    starved = idx == 0
                    for arm in ("A0", "A2"):
                        rows_disj.append({"arm": arm, "seed": seed, "stem": f"s{sc}", "gt": idx, "scene": f"sc{sc}", "cls": "vehicle", "vt_subbin": subb, "density": "isolated", "starved_A0": starved, "det_025_0.5": 0.2})
        out_disj = compute_confounder_stratified_did(pd.DataFrame(rows_disj), n_boot=200, seed=11)
        self.assertEqual(out_disj["status"], "NOT_EVALUABLE")
        self.assertEqual(out_disj["stratified_mh_ci95_pp"], [None, None])
        self.assertEqual(out_disj["unadjusted_ci95_pp"], [None, None])
        self.assertEqual(out_disj["stratified_att_ci95_pp"], [None, None])

        # Identical delta across 2 seeds -> combine_scene_seed MUST return finite [lo, hi], NEVER [NaN, NaN]!
        sys.path.insert(0, str(Q1_DIR.parent / "c11x"))
        import c11x_results as cr

        u_df = pd.DataFrame(
            [
                {"seed": sd, "stem": f"s{sc}", "gt": 0, "scene": f"sc{sc}", "diff": 0.2 if sc % 2 == 0 else 0.4}
                for sd in (1, 2)
                for sc in range(20)
            ]
        )
        u_boot = strict_paired_unit_diff_bootstrap(u_df, "diff", n_boot=200, seed=5, combine_fn=cr.combine_scene_seed)
        self.assertEqual(u_boot["status"], "EVALUABLE")
        self.assertIsNotNone(u_boot["scene_seed_ci95_pp"][0])
        self.assertTrue(all(math.isfinite(float(x)) for x in u_boot["scene_seed_ci95_pp"]))

    def test_fast_vs_greedy_nms_divergence(self):
        from stage2_s17_diag import _probiou_pair_fallback

        boxes = np.array([[100.0, 100.0, 20.0, 10.0, 0.0], [100.0, 100.0, 20.0, 10.0, 0.0], [100.0, 100.0, 20.0, 10.0, 0.0]], dtype=np.float32)
        for step_d in np.linspace(1.0, 12.0, 45):
            boxes[1, 0] = 100.0 + float(step_d)
            boxes[2, 0] = 100.0 + float(2.0 * step_d)
            ious = _probiou_pair_fallback(torch.as_tensor(boxes), torch.as_tensor(boxes)).numpy()
            if ious[0, 1] > 0.7 and ious[1, 2] > 0.7 and ious[0, 2] < 0.7:
                break
        scores = np.array([0.9, 0.8, 0.7], dtype=np.float32)
        cls_ids = np.array([0, 0, 0], dtype=np.int64)
        self.assertEqual(sorted(block_rotated_nms_probiou(boxes, scores, cls_ids, iou_thr=0.7).tolist()), [0, 2])
        self.assertEqual(sorted(fast_nms_probiou_keep(boxes, scores, cls_ids, iou_thr=0.7).tolist()), [0])

    def test_two_cycle_period8_rejects_oneoff_spike_and_drift(self):
        img = np.random.default_rng(5).integers(0, 255, size=(800, 800, 3), dtype=np.uint8)
        sh = shift_bgr_img_integer(img, 7, 16, pad_val=114)
        self.assertTrue(np.array_equal(sh[16:, 7:], img[:784, :793]))
        self.assertEqual(int(sh[0, 0, 0]), 114)

        scenes = [f"sc{i}" for i in range(40)]
        den = np.ones((40,), dtype=np.float64) * 10.0

        # Case A: True 2-cycle periodic modulation (peaks at shift 3 AND 11!) -> passes
        num_per = {s: np.full((40,), 8.0 if (s % 8 == 3) else 5.0) for s in SHIFT_VALS}
        res_per = _bootstrap_two_cycle_period8(scenes, num_per, den, n_boot=200, seed=1)
        self.assertTrue(res_per["ci_excludes_zero_pos"])
        self.assertGreaterEqual(res_per["cross_cycle_corr"], 0.99)
        self.assertGreaterEqual(res_per["min_cycle_over_drift_ratio"], 1.5)

        # Case B: One-off spike at shift=3 ONLY (disappears at shift=11!) -> MUST fail (#13)!
        num_spike = {s: np.full((40,), 8.0 if s == 3 else 5.0) for s in SHIFT_VALS}
        res_sp = _bootstrap_two_cycle_period8(scenes, num_spike, den, n_boot=200, seed=1)
        self.assertFalse(res_sp["ci_excludes_zero_pos"])
        self.assertEqual(res_sp["min_cycle_range"], 0.0)

    def test_soda_manifest_security_reconcile_and_f3_forged_hold(self):
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            zp = td_p / "soda_a_yolo800_trainval.zip"
            man = {"schema": "soda-a-yolo800/v1", "test_extracted": False, "conversion_stats": {"train": {"tiles_total": 34000}, "val": {"tiles_total": 20000}}}
            with zipfile.ZipFile(zp, "w") as zf:
                zf.writestr("SODA_A_CONVERSION_MANIFEST.json", json.dumps(man))
            res_man = extract_soda_manifest(zp)
            self.assertEqual(res_man["t4_projection"]["train_tiles"], 34000)

            # Reject zip with test/ member BEFORE extracting manifest (#14)
            zp_bad = td_p / "bad_soda.zip"
            with zipfile.ZipFile(zp_bad, "w") as zf:
                zf.writestr("SODA_A_CONVERSION_MANIFEST.json", json.dumps(man))
                zf.writestr("images/test/a.jpg", b"x")
            with self.assertRaises(RuntimeError):
                extract_soda_manifest(zp_bad)

            # Forged GO counterexample from Astra #4 MUST return HOLD_DIAGNOSTIC!
            f_dir = td_p / "forged_gate"
            f_dir.mkdir()
            (f_dir / "STEP6_SMOKE_CACHE.json").write_text(json.dumps({"paired_val": "NOT_RUN: requires --cache"}))
            (f_dir / "SODA_A_CONVERSION_MANIFEST_AUDIT.json").write_text(json.dumps({"test_members_in_zip": 0, "t4_projection": {"train_tiles": 34000}}))
            (f_dir / "GT_RECONCILE.json").write_text(json.dumps({"geometry_kept_min_side_2px": 1, "unexplained_diff_count": 0}))
            (f_dir / "NMS_PARITY_ABLATION.json").write_text(json.dumps({"in_memory_official_parity_lt_1e4": True, "seeded_boot_parity_lt_1e4": True}))
            (f_dir / "STEP6A_C11X_MECH_AUDIT.json").write_text(json.dumps({"seed_groups": {}}))
            (f_dir / "STEP6A_SHIFT_AUDIT.json").write_text(json.dumps({"runs": {"A0_s1": {"axes": {"x": {"vt_R75": {"status": "EVALUABLE", "min_cycle_over_drift_ratio": 2.0, "ci_excludes_zero_pos": True, "cross_cycle_corr": 0.8, "norm_min_cycle_range": 0.2}, "m_R75_control": {"status": "EVALUABLE", "norm_min_cycle_range": 0.1}}}}}}))
            forged_verdict = evaluate_step6a_gates(f_dir)
            self.assertEqual(forged_verdict["verdict"], "HOLD_DIAGNOSTIC")
            self.assertEqual(forged_verdict["scientific_verdict"], "INCOMPLETE_OR_INTEGRITY_HOLD")
            self.assertFalse(forged_verdict["f3_release_gate"]["go_step6b_soda"])
            # Single A0_s1/x hit with missing runs -> F2 MUST be NOT_EVALUABLE (falsified=None), NOT FALSIFIED!
            self.assertEqual(forged_verdict["f2_stride8_grid_phase"]["status"], "NOT_EVALUABLE")
            self.assertIsNone(forged_verdict["f2_stride8_grid_phase"]["falsified"])

            # Verify F3 rejects SODA over-budget even when all other signals are positive (Defect #4)
            with self.assertRaises(ValueError):
                step6_smoke._check_non_test_path(td_p / "images" / "test")

            # Verify COCO vt 10-threshold evaluator works cleanly on toy multi-class data
            gt_bx_v = np.array([[100.0, 100.0, 6.0, 6.0, 0.0]], dtype=np.float32)
            gt_t = {"s0": {"poly8": xywhr_to_poly8_np(gt_bx_v), "cls": np.array([0], dtype=np.int64), "can": poly8_to_canonical_xywhr(xywhr_to_poly8_np(gt_bx_v))}}
            pr_t = {"s0": (xywhr_to_poly8_np(gt_bx_v), np.array([0], dtype=np.int64), np.array([0.9], dtype=np.float32), gt_bx_v)}
            coco_v = eval_coco_vt_official_style(gt_t, pr_t, ["s0"], iou_backend=self.iou_be)
            self.assertAlmostEqual(coco_v["AP50_vt_coco"], 1.0, places=4)
            self.assertAlmostEqual(coco_v["AP75_vt_coco"], 1.0, places=4)
            self.assertAlmostEqual(coco_v["AP_vt_coco10"], 1.0, places=4)

            # Verify F3 parity gates, required smoke means (NO missing-mean bypass!), oracle (> +10 pp & CI > 0), and SODA budget
            go_base = {
                "step6_smoke": {
                    "archived_val": {"vt": {"A0_pct": [28.60, 2.08], "A2_pct": [33.86, 3.13]}},
                    "paired_val": {
                        "manifest": {"verified": True, "val_stems_sha256": "abc"},
                        "0.25": {"det_0.5_all": {"delta_pp": 5.26}, "det_0.75_all": {"delta_pp": 1.05}},
                    },
                },
                "soda_manifest": {"test_members_in_zip": 0, "t4_projection": {"train_tiles": 34000, "fits_single_5_5h_session_single_arm": False}},
                "gt_reconcile": {"geometry_kept_min_side_2px": 12003, "unexplained_diff_count": 0, "val_stems_sha256": "abc"},
                "nms_parity": {
                    "in_memory_official_parity_lt_1e4": True,
                    "txt_roundtrip_parity_lt_1e4": True,
                    "seeded_boot_parity_lt_1e4": True,
                    "cb_multi_pair_parity_lt_1e4": True,
                },
                "c11x_audit": {
                    "seed_groups": {
                        "seeds_1_to_3": {
                            "seeds": [1, 2, 3],
                            "nested_vt": {"025": {"A0_pct": {"det_025_0.5": 28.60, "det_025_0.75": 2.08}, "A2_pct": {"det_025_0.5": 33.86, "det_025_0.75": 3.13}}},
                            "paired_bootstrap": {
                                "det_025_0.5": {"all_vt": {"delta_pp": 5.26}},
                                "det_025_0.75": {"all_vt": {"delta_pp": 1.05}},
                                "gap_025": {"all_vt": {"scene_ci95_pp": [2.0, 6.0]}},
                            },
                        },
                        "seeds_4_to_5": {"seeds": [4, 5], "paired_bootstrap": {"gap_025": {"all_vt": {"scene_ci95_pp": [1.5, 5.5]}}}},
                    }
                },
                "shift_audit": {"runs": {}},
            }
            sb_dir = td_p / "soda_budget"
            sb_dir.mkdir()
            for fname, key in (
                ("STEP6_SMOKE_CACHE.json", "step6_smoke"),
                ("SODA_A_CONVERSION_MANIFEST_AUDIT.json", "soda_manifest"),
                ("GT_RECONCILE.json", "gt_reconcile"),
                ("NMS_PARITY_ABLATION.json", "nms_parity"),
                ("STEP6A_C11X_MECH_AUDIT.json", "c11x_audit"),
                ("STEP6A_SHIFT_AUDIT.json", "shift_audit"),
            ):
                (sb_dir / fname).write_text(json.dumps(go_base[key]))
            v_over = evaluate_step6a_gates(sb_dir)
            self.assertEqual(v_over["scientific_verdict"], "SCIENTIFIC_GO_STEP6B")
            self.assertEqual(v_over["operational_verdict"], "GO_STEP6B_NEEDS_MULTI_SESSION_OR_SUBSET_PLAN")
            self.assertEqual(v_over["verdict"], "GO_STEP6B_NEEDS_MULTI_SESSION_OR_SUBSET_PLAN")
            self.assertFalse(v_over["compute_feasibility"]["soda_fits_single_5_5h_t4_session"])
            self.assertFalse(v_over["m6a1_checks"]["soda_ok"])
            self.assertTrue(v_over["m6a1_checks"]["soda_integrity_ok"])
            # With shift_audit.runs == {} -> F2 MUST be NOT_EVALUABLE (falsified is None)!
            self.assertEqual(v_over["f2_stride8_grid_phase"]["status"], "NOT_EVALUABLE")
            self.assertIsNone(v_over["f2_stride8_grid_phase"]["falsified"])

            # Valid SODA + all 4 parity flags -> GO_STEP6B_SODA_SINGLE_SESSION_T4
            go_base["soda_manifest"]["t4_projection"]["fits_single_5_5h_session_single_arm"] = True
            (sb_dir / "SODA_A_CONVERSION_MANIFEST_AUDIT.json").write_text(json.dumps(go_base["soda_manifest"]))
            v_ok = evaluate_step6a_gates(sb_dir)
            self.assertEqual(v_ok["scientific_verdict"], "SCIENTIFIC_GO_STEP6B")
            self.assertEqual(v_ok["verdict"], "GO_STEP6B_SODA_SINGLE_SESSION_T4")

            # TXT roundtrip False or cb_multi_pair False -> MUST HOLD!
            nms_bad = dict(go_base["nms_parity"], txt_roundtrip_parity_lt_1e4=False, cb_multi_pair_parity_lt_1e4=False)
            (sb_dir / "NMS_PARITY_ABLATION.json").write_text(json.dumps(nms_bad))
            self.assertEqual(evaluate_step6a_gates(sb_dir)["verdict"], "HOLD_DIAGNOSTIC")
            (sb_dir / "NMS_PARITY_ABLATION.json").write_text(json.dumps(go_base["nms_parity"]))

            # Reversed oracle (-12 pp [-14,-10]) or boundary == +10.0 pp -> MUST HOLD; > +10.0 & CI>0 -> GO!
            c_neg = json.loads(json.dumps(go_base["c11x_audit"]))
            for gk in ("seeds_1_to_3", "seeds_4_to_5"):
                c_neg["seed_groups"][gk]["paired_bootstrap"]["gap_025"] = {"all_vt": {"scene_ci95_pp": [-1.0, 2.0]}}
                c_neg["seed_groups"][gk]["full_image_oracle_rematch"] = {
                    "vt_025": {"A2": {"oracle_center_minus_size_r75_boot": {"delta_pp": -12.0, "scene_ci95_pp": [-14.0, -10.0]}}}
                }
            (sb_dir / "STEP6A_C11X_MECH_AUDIT.json").write_text(json.dumps(c_neg))
            self.assertEqual(evaluate_step6a_gates(sb_dir)["verdict"], "HOLD_DIAGNOSTIC")
            for gk in ("seeds_1_to_3", "seeds_4_to_5"):
                c_neg["seed_groups"][gk]["full_image_oracle_rematch"]["vt_025"]["A2"]["oracle_center_minus_size_r75_boot"] = {"delta_pp": 10.0, "scene_ci95_pp": [8.0, 12.0]}
            (sb_dir / "STEP6A_C11X_MECH_AUDIT.json").write_text(json.dumps(c_neg))
            self.assertEqual(evaluate_step6a_gates(sb_dir)["verdict"], "HOLD_DIAGNOSTIC")
            for gk in ("seeds_1_to_3", "seeds_4_to_5"):
                c_neg["seed_groups"][gk]["full_image_oracle_rematch"]["vt_025"]["A2"]["oracle_center_minus_size_r75_boot"] = {"delta_pp": 12.5, "scene_ci95_pp": [8.0, 17.0]}
            (sb_dir / "STEP6A_C11X_MECH_AUDIT.json").write_text(json.dumps(c_neg))
            self.assertEqual(evaluate_step6a_gates(sb_dir)["verdict"], "GO_STEP6B_SODA_SINGLE_SESSION_T4")

            # F2 3-state verification on complete 6-run failed grid vs A2_x replicated grid
            def _mk_shift_run(pass_x: bool = False, status: str = "EVALUABLE"):
                def _ax(p: bool):
                    if status != "EVALUABLE":
                        return {"vt_R75": {"status": "NOT_EVALUABLE"}, "m_R75_control": {"status": "NOT_EVALUABLE"}}
                    return {
                        "vt_R75": {"status": "EVALUABLE", "min_cycle_over_drift_ratio": 2.0 if p else 0.8, "ci_excludes_zero_pos": p, "cross_cycle_corr": 0.9 if p else 0.1, "norm_min_cycle_range": 0.25 if p else 0.05},
                        "m_R75_control": {"status": "EVALUABLE", "norm_min_cycle_range": 0.1},
                    }
                return {"axes": {"x": _ax(pass_x), "y": _ax(False)}}

            for gk in ("seeds_1_to_3", "seeds_4_to_5"):
                c_neg["seed_groups"][gk]["full_image_oracle_rematch"]["vt_025"]["A2"]["oracle_center_minus_size_r75_boot"] = {"delta_pp": 2.0, "scene_ci95_pp": [-1.0, 5.0]}
            (sb_dir / "STEP6A_C11X_MECH_AUDIT.json").write_text(json.dumps(c_neg))

            all_fail_runs = {f"{a}_s{s}": _mk_shift_run(False) for a in ("A0", "A2") for s in (1, 4, 5)}
            (sb_dir / "STEP6A_SHIFT_AUDIT.json").write_text(json.dumps({"runs": all_fail_runs}))
            v_f2_fail = evaluate_step6a_gates(sb_dir)
            self.assertEqual(v_f2_fail["f2_stride8_grid_phase"]["status"], "FALSIFIED")
            self.assertIs(v_f2_fail["f2_stride8_grid_phase"]["falsified"], True)
            self.assertEqual(v_f2_fail["scientific_verdict"], "SCIENTIFIC_HOLD_DIAGNOSTIC")

            partial_runs = dict(all_fail_runs)
            partial_runs.pop("A2_s5")
            (sb_dir / "STEP6A_SHIFT_AUDIT.json").write_text(json.dumps({"runs": partial_runs}))
            v_f2_part = evaluate_step6a_gates(sb_dir)
            self.assertEqual(v_f2_part["f2_stride8_grid_phase"]["status"], "NOT_EVALUABLE")
            self.assertIsNone(v_f2_part["f2_stride8_grid_phase"]["falsified"])

            rep_runs = {f"{a}_s{s}": _mk_shift_run(pass_x=(a == "A2")) for a in ("A0", "A2") for s in (1, 4, 5)}
            (sb_dir / "STEP6A_SHIFT_AUDIT.json").write_text(json.dumps({"runs": rep_runs}))
            v_f2_go = evaluate_step6a_gates(sb_dir)
            self.assertEqual(v_f2_go["f2_stride8_grid_phase"]["status"], "NON_FALSIFIED")
            self.assertIs(v_f2_go["f2_stride8_grid_phase"]["falsified"], False)
            self.assertEqual(v_f2_go["scientific_verdict"], "SCIENTIFIC_GO_STEP6B")
            (sb_dir / "STEP6A_SHIFT_AUDIT.json").write_text(json.dumps(go_base["shift_audit"]))
            (sb_dir / "STEP6A_C11X_MECH_AUDIT.json").write_text(json.dumps(go_base["c11x_audit"]))

            # Missing registered means MUST HOLD (no means_ok=True default bypass!)
            sm_nomean = json.loads(json.dumps(go_base["step6_smoke"]))
            sm_nomean.pop("archived_val")
            (sb_dir / "STEP6_SMOKE_CACHE.json").write_text(json.dumps(sm_nomean))
            self.assertEqual(evaluate_step6a_gates(sb_dir)["verdict"], "HOLD_DIAGNOSTIC")
            (sb_dir / "STEP6_SMOKE_CACHE.json").write_text(json.dumps(go_base["step6_smoke"]))

            # _compare_preds_per_image handles empty-vs-nonempty AND rejects swapped boxes at [0.900, 0.899]
            p_empty = {"s0": (np.zeros((0, 8), np.float32), np.zeros((0,), np.int64), np.zeros((0,), np.float32), np.zeros((0, 5), np.float32))}
            p_one = {"s0": (xywhr_to_poly8_np(gt_bx_v), np.array([0], np.int64), np.array([0.8], np.float32), gt_bx_v)}
            self.assertFalse(_compare_preds_per_image(p_empty, p_one, ["s0"], iou_backend=self.iou_be)["per_image_parity_ok"])

            b_pair_a = np.array([[100.0, 100.0, 6.0, 6.0, 0.0], [200.0, 200.0, 6.0, 6.0, 0.0]], dtype=np.float32)
            b_pair_b = b_pair_a[[1, 0]]
            pa_swap = {"s0": (xywhr_to_poly8_np(b_pair_a), np.array([0, 0], np.int64), np.array([0.900, 0.899], np.float32), b_pair_a)}
            pb_swap = {"s0": (xywhr_to_poly8_np(b_pair_b), np.array([0, 0], np.int64), np.array([0.900, 0.899], np.float32), b_pair_b)}
            self.assertFalse(_compare_preds_per_image(pa_swap, pb_swap, ["s0"], iou_backend=self.iou_be)["per_image_parity_ok"])

            # Verify ek.load_gt mock reconciliation (12,037 vs 12,003 + empty ek_cl rejection!)
            vi, vl = td_p / "imgs", td_p / "lbls"
            vi.mkdir(); vl.mkdir()
            (vi / "s0.png").write_bytes(b"x")
            (vl / "s0.txt").write_text("10 10 16 10 16 16 10 16 vehicle 0\n50 50 51 50 51 51 50 51 vehicle 0\n")
            class _FakeEK:
                @staticmethod
                def load_gt(lb, ver, exclude_stems=None):
                    return [{"stem": "s0", "bboxes": np.array([[13.0, 13.0, 6.0, 6.0, 0.0]], dtype=np.float32), "labels": np.array([5], dtype=np.int64)}]
            gt_rec_t, rec_meta = build_canonical_val_gt_and_reconcile(vi, vl, set(), ek=_FakeEK(), iou_backend=self.iou_be)
            self.assertEqual(rec_meta["raw_valid_diff_lt2"], 2)
            self.assertEqual(rec_meta["geometry_kept_min_side_2px"], 1)
            self.assertEqual(rec_meta["unexplained_diff_count"], 0)
            self.assertEqual(gt_rec_t["s0"]["eval_indices"], [0])

            class _EmptyEK:
                @staticmethod
                def load_gt(lb, ver, exclude_stems=None):
                    return [{"stem": "s0", "bboxes": np.zeros((0, 5), dtype=np.float32), "labels": np.zeros((0,), dtype=np.int64)}]
            with self.assertRaises(AssertionError):
                build_canonical_val_gt_and_reconcile(vi, vl, set(), ek=_EmptyEK(), iou_backend=self.iou_be)

            # Partial ek (s0 valid, s1 empty despite kept GT in s1.txt -> MUST detect unexplained_diff_count=1!)
            (vi / "s1.png").write_bytes(b"x")
            (vl / "s1.txt").write_text("10 10 16 10 16 16 10 16 vehicle 0\n")
            class _PartialEK:
                @staticmethod
                def load_gt(lb, ver, exclude_stems=None):
                    return [
                        {"stem": "s0", "bboxes": np.array([[13.0, 13.0, 6.0, 6.0, 0.0]], dtype=np.float32), "labels": np.array([5], dtype=np.int64)},
                        {"stem": "s1", "bboxes": np.zeros((0, 5), dtype=np.float32), "labels": np.zeros((0,), dtype=np.int64)},
                    ]
            _, rec_partial = build_canonical_val_gt_and_reconcile(vi, vl, set(), ek=_PartialEK(), iou_backend=self.iou_be)
            self.assertEqual(rec_partial["unexplained_diff_count"], 1)

            # Forbidden test path rejected
            with self.assertRaises(RuntimeError):
                assert_not_test_path(td_p / "images" / "test")

    def test_fast_nms_strict_boundary_and_class_offset(self):
        from stage2_s17_diag import _probiou_pair_fallback

        boxes = np.array([[100.0, 100.0, 20.0, 10.0, 0.0], [104.0, 100.0, 20.0, 10.0, 0.0]], dtype=np.float32)
        exact_iou = float(_probiou_pair_fallback(torch.as_tensor(boxes), torch.as_tensor(boxes))[0, 1].item())
        scores = np.array([0.9, 0.8], dtype=np.float32)
        cls_same = np.array([0, 0], dtype=np.int64)
        # Strict `>` boundary: iou == iou_thr MUST KEEP both boxes; slightly below MUST SUPPRESS box 1
        self.assertEqual(fast_nms_probiou_keep(boxes, scores, cls_same, iou_thr=exact_iou).tolist(), [0, 1])
        self.assertEqual(fast_nms_probiou_keep(boxes, scores, cls_same, iou_thr=exact_iou - 1e-4).tolist(), [0])

        # Identical coords on different classes MUST both survive via max_wh class offset
        cls_diff = np.array([0, 1], dtype=np.int64)
        boxes_dup = np.array([[100.0, 100.0, 20.0, 10.0, 0.0], [100.0, 100.0, 20.0, 10.0, 0.0]], dtype=np.float32)
        self.assertEqual(fast_nms_probiou_keep(boxes_dup, scores, cls_diff, iou_thr=0.5).tolist(), [0, 1])

    def test_resolve_raw_branch_dicts_and_o2o_topk_multiclass(self):
        r_unfused = {"one2one": {"boxes": 1}, "one2many": {"boxes": 2}}
        self.assertEqual(_resolve_raw_branch_dicts(r_unfused, True), ({"boxes": 1}, {"boxes": 2}))

        r_fused_o2o = {"one2one": {"boxes": 1}, "one2many": {}}
        self.assertEqual(_resolve_raw_branch_dicts(r_fused_o2o, True, fuse_branch="o2o"), ({"boxes": 1}, None))

        r_fused_o2m_flat = {"boxes": 2, "scores": 3}
        self.assertEqual(_resolve_raw_branch_dicts(r_fused_o2m_flat, False, fuse_branch="o2m"), (None, r_fused_o2m_flat))
        self.assertEqual(_resolve_raw_branch_dicts(r_fused_o2m_flat, True, fuse_branch="o2o"), (r_fused_o2m_flat, None))

        # Single o2o anchor with 2 high-scoring classes > 0.05 must emit BOTH classes like Detect.get_topk_index (k=min(max_det, anchors))
        bx2 = np.array([[100.0, 100.0, 10.0, 10.0, 0.0], [200.0, 200.0, 10.0, 10.0, 0.0]], dtype=np.float32)
        sc2 = np.array([[0.80, 0.70, 0.01], [0.01, 0.02, 0.60]], dtype=np.float32)
        _, cl2, sv2, _ = _o2o_pool_to_topk_preds(bx2, sc2, conf_thr=0.05, max_det=10)
        self.assertEqual(cl2.tolist(), [0, 1])
        self.assertTrue(np.allclose(sv2, [0.80, 0.70], atol=1e-6))

        bx4 = np.vstack([bx2, bx2])
        sc4 = np.vstack([sc2, np.array([[0.01, 0.01, 0.01], [0.01, 0.01, 0.01]], dtype=np.float32)])
        _, cl4, sv4, _ = _o2o_pool_to_topk_preds(bx4, sc4, conf_thr=0.05, max_det=10)
        self.assertEqual(cl4.tolist(), [0, 1, 2])
        self.assertTrue(np.allclose(sv4, [0.80, 0.70, 0.60], atol=1e-6))

    def test_drive_preflight_checks_c11x_explore_val(self):
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            d_root = td_p / "NCKH"
            d_exp = d_root / "repo" / "NCKH" / "experiments"
            out_d = td_p / "out"
            args_pf = argparse.Namespace(drive_root=str(d_root), drive_exp=str(d_exp), out=str(out_d))

            # Missing c11x-explore-val MUST raise FileNotFoundError and write all_ok=False report
            with self.assertRaises(FileNotFoundError):
                run_drive_preflight(args_pf)
            pf_bad = json.loads((out_d / "DRIVE_PREFLIGHT.json").read_text(encoding="utf-8"))
            self.assertFalse(pf_bad["all_ok"])
            self.assertFalse(pf_bad["c11x_explore_val"]["exists"])

            # Populate all required Drive mock artifacts -> must succeed
            c11x_v = d_exp / "c11x-explore-val"
            (c11x_v / "fates").mkdir(parents=True)
            (c11x_v / "fates" / "A0_s1.parquet").write_bytes(b"p")
            (c11x_v / "rq2_trainval").mkdir(parents=True)
            (c11x_v / "rq2_trainval" / "rq2_per_gt.csv.gz").write_bytes(b"g")
            (c11x_v / "decision.json").write_text("{}")
            for arm in ("A0", "A2"):
                for sd in (1, 2, 3, 4, 5):
                    wdir = d_exp / "runs-woX" / f"c11_{arm}_s{sd}" / "weights"
                    wdir.mkdir(parents=True)
                    (wdir / "last.pt").write_bytes(b"w")
            for sub in ("C0_Iso_s42_ep24/train/weights/last.pt", "BoxLive_O2O_s42_ep24/train/weights/last_standard_obb26.pt"):
                p = d_exp / "q1_step5_boxlive_t4" / sub
                p.parent.mkdir(parents=True)
                p.write_bytes(b"w")
            (d_root / "data" / "soda_a").mkdir(parents=True)
            (d_root / "data" / "soda_a" / "soda_a_yolo800_trainval.zip").write_bytes(b"z")
            (d_root / "data" / "soda_a" / "SODA_A_AUDIT_MANIFEST.json").write_text("{}")
            (d_root / "repo" / "NCKH" / "scripts" / "c11").mkdir(parents=True)
            for fn in ("aitodr_data.py", "aitodr_evalkit.py", "c11_bootstrap.py", "c11_pipeline.py"):
                (d_root / "repo" / "NCKH" / "scripts" / "c11" / fn).write_text("# ok")

            pf_ok = run_drive_preflight(args_pf)
            self.assertTrue(pf_ok["all_ok"])
            self.assertTrue(pf_ok["c11x_explore_val"]["exists"])

    def test_real_ultralytics_obb26_fused_unfused_and_fast_nms(self):
        try:
            from ultralytics.nn.modules.head import OBB26
            from ultralytics.utils.metrics import batch_probiou
            from ultralytics.utils.nms import TorchNMS
        except ImportError:
            if os.environ.get("STEP6A_REQUIRE_ULTRALYTICS") == "1":
                self.fail("STEP6A_REQUIRE_ULTRALYTICS=1 but ultralytics could not be imported!")
            self.skipTest("ultralytics not installed in local environment")

        torch.manual_seed(0)
        head = OBB26(nc=8, reg_max=1, end2end=True, ch=(16, 32, 64)).eval()
        head.stride = torch.tensor([8.0, 16.0, 32.0])
        feats = [torch.randn(1, 16, 10, 10), torch.randn(1, 32, 5, 5), torch.randn(1, 64, 3, 3)]

        # 1. Unfused forward + real OBB26 top-k parity
        with torch.no_grad():
            y_un, raw_un = head(feats)
        r_o2o, r_o2m = _resolve_raw_branch_dicts(raw_un, bool(head.end2end))
        self.assertIsNotNone(r_o2o)
        self.assertIsNotNone(r_o2m)
        with torch.no_grad():
            dec_o2o = head._inference(dict(r_o2o)).permute(0, 2, 1)
        b_o2o = torch.cat([dec_o2o[0, :, :4], dec_o2o[0, :, 4 + 8 : 5 + 8]], dim=-1).numpy()
        s_o2o = dec_o2o[0, :, 4 : 4 + 8].numpy()
        _, cl_t, sc_t, bx_t = _o2o_pool_to_topk_preds(b_o2o, s_o2o, conf_thr=0.01, max_det=100)
        ref_post = y_un[0][y_un[0, :, 4] > 0.01][:100]
        self.assertEqual(len(cl_t), len(ref_post))
        self.assertTrue(np.allclose(sc_t, ref_post[:, 4].numpy(), atol=1e-5))
        self.assertEqual(cl_t.tolist(), ref_post[:, 5].long().tolist())

        # 2. Fused o2m -> Ultralytics returns FLAT dict (`one2many` absent, `"boxes"` at root)!
        hm = copy.deepcopy(head).eval()
        hm.end2end = False
        hm.fuse()
        with torch.no_grad():
            ym, raw_fm = hm(feats)
        self.assertNotIn("one2many", raw_fm)
        self.assertIn("boxes", raw_fm)
        ro_m, rm_m = _resolve_raw_branch_dicts(raw_fm, bool(hm.end2end), fuse_branch="o2m")
        self.assertIsNone(ro_m)
        self.assertIsNotNone(rm_m)
        with torch.no_grad():
            self.assertTrue(torch.allclose(hm._inference(dict(rm_m)), ym, atol=1e-5))

        # 3. Fused o2o -> nested with `one2many == {}`
        ho = copy.deepcopy(head).eval()
        ho.end2end = True
        ho.fuse()
        with torch.no_grad():
            _, raw_fo = ho(feats)
        self.assertEqual(raw_fo.get("one2many"), {})
        ro_o, rm_o = _resolve_raw_branch_dicts(raw_fo, bool(ho.end2end), fuse_branch="o2o")
        self.assertIsNotNone(ro_o)
        self.assertIsNone(rm_o)
        with torch.no_grad():
            self.assertEqual(ho._inference(dict(ro_o)).shape[1], 4 + 8 + 1)

        # 4. TorchNMS.fast_nms vs fast_nms_probiou_keep exact parity using `max_wh=7680` class offset (NO `labels=` kwarg!)
        rng = np.random.default_rng(123)
        bx_r = np.column_stack([rng.uniform(20, 400, 60), rng.uniform(20, 400, 60), rng.uniform(4, 30, 60), rng.uniform(4, 30, 60), rng.uniform(-1.5, 1.5, 60)]).astype(np.float32)
        bx_r[1] = bx_r[0]
        sc_r = rng.uniform(0.05, 0.99, 60).astype(np.float32)
        cl_r = rng.integers(0, 8, 60, dtype=np.int64)
        cl_r[0], cl_r[1] = 0, 1
        ours = fast_nms_probiou_keep(bx_r, sc_r, cl_r, iou_thr=0.7, max_det=12000)
        bxt = torch.as_tensor(bx_r, dtype=torch.float32)
        sct = torch.as_tensor(sc_r, dtype=torch.float32)
        clt = torch.as_tensor(cl_r, dtype=torch.float32)
        bxt_off = torch.cat((bxt[:, :2] + clt[:, None] * 7680.0, bxt[:, 2:5]), dim=-1)
        theirs = TorchNMS.fast_nms(bxt_off, sct, iou_threshold=0.7, iou_func=batch_probiou)[:12000].cpu().numpy()
        self.assertEqual(ours.tolist(), theirs.tolist())


if __name__ == "__main__":
    unittest.main()
