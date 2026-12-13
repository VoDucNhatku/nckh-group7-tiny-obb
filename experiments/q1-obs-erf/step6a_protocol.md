# Step-6A Pre-Registered Protocol: Zero-Training Mechanistic Audit & Falsification

**Status:** Pre-registered BEFORE running Step-6A on Colab (`AI-TOD-R woX val` ONLY, zero new model training, `test` splits strictly locked).  
**Branch / Scope:** `exp/q1-obs-erf`, following external audit (`Phan-bien-Tiny-OBB-Step-6.md`), `gpt-6.2-astra` 22-finding audit, and `C-30`.

---

## 1. Core Research Question

After candidate starvation for very-tiny objects (`sqrt(area) < 8 px`, `vt`) is eliminated by candidate-floor STAL-16 (`A0 -> A2`, `0%` zero-candidate GTs vs `19.84%`), how much of the detection gain survives tightening localization from `IoU = 0.50` to `IoU = 0.75`, which continuous geometric error component (`center`, `size`, `angle`, or score/competition) dominates localization failure under full-image 1-to-1 re-matching, and does stride-8 grid phase produce reproducible two-cycle periodic localization modulation beyond same-phase drift?

---

## 2. Hard Methodological & Anti-Leakage Rules

1. **Zero New Training:** Step-6A trains NO new weights and allocates NO `SODA-A` or second-detector GPU training until `F3` returns `GO_STEP6B_SODA_SCREENING`.
2. **Strict Split Lock & Manifest Binding:** All Step-6A evaluations read ONLY `AI-TOD-R woX val` (`/content/aitodr/images/val` & `/content/aitodr/labels_dota_val`) after verifying `dataset_manifest.json` (`test_touched == false` and `val_stems_sha256`). Realpaths resolving into `test/` are strictly rejected before file reads. `SODA-A` inspection reads ONLY `SODA_A_CONVERSION_MANIFEST.json` inside `soda_a_yolo800_trainval.zip` AFTER verifying zero `test/` members exist in the zip central directory.
3. **Cohort Separation (`C11x R0` Rule & Shared-Val Framing):** `seeds 1–3` (exploratory re-analysis of archived `c11x-explore-val` runs on `woX val`) and `seeds 4–5` (cross-seed replication on the same `woX val` scenes) MUST always be computed and reported **separately**, NEVER pooled across cohorts (`pooled_allowed = false`).
4. **Honest Step-5 Reporting (`C-30`):** Step-5 (`C0_Iso` vs `BoxLive_O2O`) keeps protocol status `INCONCLUSIVE` alongside the separate operational decision to stop `BoxLive_O2O` GPU spend; weighted gradient ratios (`5.78x`) and unverified "gradient conflict / Ultralytics detach motive / proven stride-8 ceiling" claims remain retracted.

---

## 3. Four Pre-Registered Audit Modules

### Module `M-6A.1` — Evaluation Integrity, NMS Parity & `SODA-A` Zip Manifest
1. **Step-5 `nms_12k` Parity & Seeded Bootstrap:**
   - Using existing Step-5 checkpoints (`C0_Iso`, `BoxLive_O2O`) on `woX val`, compute official `cp.predict_and_eval(..., head="nms", save_dota_dir=...)`, check per-image TXT round-trip box/class/score/order alignment against in-memory official predictions (`max_abs_diff < 1e-4` across all 7 metrics) BEFORE drawing one deterministic `np.random.default_rng(2026)` multinomial weight matrix `W` (with saved `sha256` checksum) applied identically to both arms & all 7 metrics via `c11_bootstrap.evaluate_from_cache` (plus `cb.multi_pair_bootstrap` parity verification `< 1e-4`).
   - Stepwise pool ablation on identical LetterBox-preprocessed inputs (`conf >= 0.001`, fixed global `max_det=12000`): isolating `(single_label vs multi_label) x (Fast-NMS vs Greedy-NMS)`, plus `FP16 vs FP32` and `fuse() vs unfused` separately against official output.
2. **Exact ID-Level GT Reconciliation (`12,037` vs `12,003`):**
   - Load BOTH raw DOTA `.txt` labels (valid classes, `difficulty < 2`) AND real `aitodr_evalkit.load_gt` + `geometry.read_dota_label`, fail if any `.txt` is missing, catalog EVERY dropped/mismatched GT ID (`raw_side < 2px` vs `edge_clipped_below_2px` vs other), verify `unexplained_diff == 0`, and share one canonical `eval_gt` table across all downstream modules.
3. **External `step6_smoke.py --cache` Gate & `SODA-A` Manifest:**
   - Run `step6_smoke.py --cache --manifest /content/aitodr/dataset_manifest.json` cleanly under watchdog and verify zero `test` stems, manifest stem hash match, `paired_val != "NOT_RUN"`, and exact agreement with `seeds 1–3` cached means.
   - Read `SODA_A_CONVERSION_MANIFEST.json` directly from zip (verifying 0 `test/` members first) and project T4 per-arm runtime + ETA feasibility (`fits_single_5_5h_session_single_arm` required for `SODA-A` gate).

### Module `M-6A.2` — `A0` vs `A2` Recall50/75, Nested Stages & Confounder-Controlled DiD
- Run on all 10 existing `C11x` checkpoints (`A0` and `A2` x `seeds 1,2,3` and `4,5`) on `woX val` (`e2e`, `max_det=12000`, canonical `eval_gt` denominator):
  - **Official metrics (`max_det=12000`):** extract `METRICS_7` plus per-class 10-threshold COCO precision slices `AP50_vt` and `AP75_vt` verified against official `AP_vt` (`|AP_vt_coco10 - official AP_vt| < 0.003`).
  - **Ultralytics-aligned `stage 1` raw & `stages 2–4` official predictions:** `raw_cov` computed strictly from `o2o` LetterBox raw pool (never mixed with post-score outputs), followed by official `YOLO.predict(conf=0.001, max_det=12000, nms=False)` `post >= cls >= matched_1to1`, cross-verified against both `one2one` and `one2many` official predictions for coordinates, classes, scores, and top-k order on sample images before full run.
  - **Primary metrics (reported strictly separately for `seeds 1–3` and `seeds 4–5`):** `dR50`, `dR75`, `gap = dR50 - dR75`, relative gains `(R_A2 / R_A0 - 1)`, paired scene CIs + `combine_scene_seed`.
  - **Confounder-Stratified DiD (`F1`):** Exact `(seed, stem, gt)` pairing asserted across arms; Mantel-Haenszel & ATT weighting over `(cls x vt_subbin x density_bin)` common-support strata; bootstrap draws lacking either `g0` or `g1` masked as `NaN`; requires `common_support_starved_frac >= 0.50` and `>= 95%` valid bootstrap draws to mark `EVALUABLE` (otherwise `NOT_EVALUABLE`).

### Module `M-6A.3` — Continuous Error Decomposition & Full-Image Oracle Counterfactuals
- **Elongated vs Near-Square Angle Separation:** Canonical long-side `(cx, cy, w, h, theta)` modulo `180°` for ALL elongated boxes (`aspect >= 1.2`, NEVER swapping 90° edges on elongated OBBs); modulo `90°` sensitivity reported strictly separately on near-square boxes (`aspect < 1.2`).
- **Full-Image Single-Component Oracle Re-Matching (both `0.25` & `0.05`, bins `vt`, `t`, `s`, `m`):** Fix a unique 1-to-1 initial prediction-to-GT assignment (`IoU >= 0.10`), substitute ONLY center OR ONLY `(w, h)` OR ONLY `theta` on those uniquely assigned predictions, leave all other predictions intact, and re-run COCO greedy 1-to-1 matching across the full image and full GT denominator to measure true `dR50_oracle` and `dR75_oracle`.

### Module `M-6A.4` — Two-Cycle Integer Translation Phase Audit (`0..15, 16, 32 px`)
- On `A0` & `A2` (`seeds 1, 4, 5` = 6 existing checkpoints), run a **1-pass ETA micro-benchmark** first and check remaining watchdog budget; run zero-interpolation integer shifts along X and Y across:
  - Cycle 1: `{0, 1, 2, 3, 4, 5, 6, 7}`
  - Cycle 2 (period-8 replication check): `{8, 9, 10, 11, 12, 13, 14, 15}`
  - Same-phase drift controls: `{0, 8, 16, 32}`
- Fixed interior ROI cohort: all 4 GT corners inside `[48, 752] x [48, 752]`; large-object control: strict `m` bin `sqrt(area) in [32, 64)`.
- **Baseline-Normalized Modulation:** Compare `(max - min) / mean` AND harmonic-1 period-8 amplitude + **cross-cycle correlation `corr(cycle1[0..7], cycle2[8..15])`** against same-phase drift `{0, 8, 16, 32}` via scene bootstrap, AND compute GT-phase-binned anchor-pull correlation `corr(anchor_offset_px, pred_center_err_px)` directly by `gt_phase` bin!

---

## 4. Explicit Pre-Registered Falsification & GO/HOLD Gates

- **`F1` (Candidate-Starvation Specificity):** Evaluated per cohort (`seeds_1_to_3`, `seeds_4_to_5`). A cohort is `FALSIFIED` if `EVALUABLE` (`common_support >= 0.50`, `>= 95%` finite bootstrap draws) AND `mh_did_pp <= 0` or (`mh_over_unadj_ratio < 0.25` with 95% CI covering `0`). Missing cohorts or insufficient support report `NOT_EVALUABLE`. Overall `F1` is `FALSIFIED` only if BOTH cohorts are `EVALUABLE` and `FALSIFIED`.
- **`F2` (Stride-8 Two-Cycle Grid-Phase Hypothesis):** `NON_FALSIFIED` ONLY if the **same `(arm, axis)`** replicates across BOTH Cohort A (`seed 1`) AND BOTH Cohort B runs (`seeds 4` and `5`), showing on BOTH Cycle 1 (`{0..7}`) and Cycle 2 (`{8..15}`) for `vt_R75`: (1) positive cross-cycle phase correlation `r_cycle1_cycle2 >= 0.50`, (2) `min(p8_range_c1, p8_range_c2) >= 1.5 * same_phase_drift_range` (`{0,8,16,32}`), (3) 95% scene CI of `(min(c1, c2) - drift) > 0`, AND (4) baseline-normalized `vt` period-8 modulation exceeds strict `[32, 64)` `m` control (`m_counts > 0`).
- **`F3` (Step-6B `SODA-A` GPU Release Gate):** `GO_STEP6B_SODA_SCREENING` ONLY if:
  1. `M-6A.1` passes ALL integrity checks (`step6_smoke --cache --manifest` ran cleanly & matched `seeds 1–3`, `direct_official_parity < 1e-4` & `cb` seeded bootstrap verified, `GT_RECONCILE` `unexplained_diff == 0`, `SODA_A` manifest valid AND fits single-arm 5.5h T4 session), AND
  2. BOTH cohorts (`{1,2,3}` and `{4,5}`) are complete, AND **the SAME single pre-registered mechanistic contrast** replicates across both cohorts independently:
     - `gap_025 = dR50 - dR75` has 95% scene CI `> 0` in BOTH cohorts, OR
     - **same** dominant full-image `(oracle_center - oracle_size)` R75 contrast exceeds `+10 pp` AND has 95% scene CI `> 0` across BOTH cohorts, OR
     - `F2` two-cycle stride-8 grid-phase passes cross-seed non-falsification.
  Otherwise verdict is strictly **`HOLD_DIAGNOSTIC`**.

---

## 5. Pre-Execution Protocol Amendment A1 (2026-12-13, Pre-Run)

Pre-registered BEFORE running `Step-6A` on Colab or viewing any `Step-6A` results (following independent code review of `b9701df` against Ultralytics `8.4.174` `nms.py` & `head.py`):

1. **Ultralytics `8.4.174` `TorchNMS.fast_nms` Exact Parity (`M-6A.1`):**
   - `TorchNMS.fast_nms` does NOT accept a `labels=` keyword argument (`nms.py:190-197`) and separates classes in rotated OBB NMS via `c = cls * max_wh` (`max_wh = 7680`, `nms.py:146-150`), using strict `iou > iou_threshold` (`nms.py:228`) and strict `conf > conf_thres` (`nms.py:74, 118, 124`).
   - Both `fast_nms_probiou_keep`, `greedy_nms_probiou_global_order`, `_pool_to_preds_ablation`, and the `run_nms_parity_and_bootstrap` parity probe now match this exact class-offset & strict `>` boundary behavior.
2. **Dual-Head `OBB26.fuse()` Flat-Dict & `o2o` Multi-Class Top-k Decode (`M-6A.1`, `M-6A.2`):**
   - In Ultralytics `8.4.174`, `Detect.forward_head(x, **self.one2many)` returns a **flat dict** (`{"boxes", "scores", "feats", "angle"}`) when `end2end=False` + `fuse()` prunes `one2one_cv2`, whereas `end2end=True` + `fuse()` returns nested `{"one2one": {...}, "one2many": {}}` (`head.py:173-198`).
   - `_resolve_raw_branch_dicts` handles all 3 layouts cleanly and asserts non-empty coverage of the requested branch.
   - `_o2o_pool_to_topk_preds` matches `Detect.get_topk_index` (`head.py:278-288`, multi-class top-`k` flattening over top-`k` anchors with `k = min(max_det, anchors)`), and `run_c11x_mech_audit` extracts Conv+BN fused `one2one` (`fuse_branch="o2o"`) so Stage 1 `raw_cov` shares identical weights with `YOLO.predict(nms=False)` while sample-checking fused `one2many` flat-dict output against `YOLO.predict(nms=True)`.
3. **Separation of `scientific_verdict` from `compute_feasibility` (`F3`):**
   - A dataset exceeding one single `5.5h` T4 session (`fits_single_5_5h_session_single_arm == False`) MUST NOT be conflated with falsifying the scientific hypothesis.
   - `STEP6A_SUMMARY.json` now reports `scientific_verdict` (`SCIENTIFIC_GO_STEP6B` / `SCIENTIFIC_HOLD_DIAGNOSTIC` / `INCOMPLETE_OR_INTEGRITY_HOLD`), `compute_feasibility` (`SINGLE_SESSION_T4` vs `MULTI_SESSION_CHECKPOINT_RESUME_OR_SUBSET_REQUIRED`), and `operational_verdict` (`GO_STEP6B_SODA_SINGLE_SESSION_T4` / `GO_STEP6B_NEEDS_MULTI_SESSION_OR_SUBSET_PLAN` / `HOLD_DIAGNOSTIC`) separately.
4. **Three-State `F2` Evaluation (`NON_FALSIFIED` / `FALSIFIED` / `NOT_EVALUABLE`):**
   - `F2` evaluates all 6 required runs (`{"A0", "A2"} x {1, 4, 5}`) x 2 axes (`x`, `y`). Missing shift runs or `NOT_EVALUABLE` axes report `status = "NOT_EVALUABLE"` (`falsified = None`) instead of falsely reporting `F2` as `FALSIFIED`.
5. **Zero-CU CPU Drive Preflight & Real-Data/Real-Checkpoint Integration Smoke (`--preflight-drive`, `--integration-smoke`):**
   - Added `notebooks/q1_step6a_preflight_cpu.ipynb` (`ALLOW_GPU = False`) + `--preflight-drive` to verify `c11x-explore-val` cache (`fates/*.parquet`, `rq2_trainval/rq2_per_gt.csv.gz`, `decision.json`), all 10 `C11x` checkpoints, both Step-5 checkpoints, `SODA-A` archives, and `scripts/c11` BEFORE consuming any GPU CU.
   - Added mandatory `--integration-smoke` (`STEP6A_REQUIRE_ULTRALYTICS=1` in Colab) exercising real `AI-TOD-R woX val` images and real Drive checkpoints across FP32/FP16, unfused, fused `o2m` flat-dict, fused `o2o`, `TorchNMS.fast_nms`, nested stages, oracle rematching (`vt/t/s/m`), and integer shifts `(0, 3, 8)` before launching the full 10-checkpoint T4 audit.
