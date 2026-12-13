# Master Evidence Index (All 7 Phases, Un-Anchored Provenance Map)

- **Repository**: `nckh-group7-tiny-obb` (branch `exp/q1-obs-erf`)
- **Base Detector & Protocol**: `YOLO26n-obb` (`ultralytics==8.4.174`), `AI-TOD-R` without xView (`version="oc"`, `imgsz=800`, `train=8,426`, `val=936` images / `12,003` evaluator-reported GT / `12,037` raw GT, `parent_scene_overlap=0`).
- **Frozen Files**: `scripts/q1_obs_erf/stage3_train.py`, `scripts/q1_obs_erf/q1_math_losses.py`, `scripts/q1_obs_erf/stage3_accA_train.py`, `scripts/q1_obs_erf/q1_step2_modules.py`, `scripts/q1_obs_erf/stage4_step2_train.py`, `scripts/q1_obs_erf/step4b_ogc_replay.py`, branch `main`.
- **Hard Resource & Split Constraints**:
  1. All upcoming Colab runs must execute strictly on **Colab `Tesla T4` GPU** (`~1.8–1.9h` per 24-epoch `YOLO26n-obb` arm; max ~3 arms / `~5.5h` per Colab session).
  2. `AI-TOD-R woX test` split was previously evaluated in `C11/C11x` (`notes/claims-ledger.md` `C-20`, `C-21`) and is **currently frozen** (`val ONLY` until gates pass).
  3. `SODA-A` raw archives (`Annotations.zip`, `Images.zip`) are staged and SHA256-verified on Drive (`experiments/q1-obs-erf/soda_a_manifest.json`), not yet converted or trained on. `xView` (full `AI-TOD-R`) is not staged yet.

---

## 1. Chronological Map of All 7 Evidence Phases

| Phase | Scope & Hardware / Split | Key Artifact Paths (Repo-Relative) |
|---|---|---|
| **0. Governance, Prior Art & Audits** | Claims ledger `C-1 -> C-26`, prior-art gap matrix, 2026-12-05 review loop | `notes/claims-ledger.md`, `notes/10-q1-step2/PRIOR_ART_AND_GAP_MATRIX.md`, `notes/10-q1-step2/q1-review-loop-2026-12-05/README.md`, `notes/08-c11-execution/t07-c11-novelty-plan-2026-10-30.md`, `notes/09-q4-plan/t07-journal-plan-2026-11-06.md` |
| **1. `C11 / C11x` Candidate Floors** | `A0/A1/A8/A2` (`seeds 1–5`), `K`-floor gate, per-GT fate & recall decomposition (`test` scored here historically) | `experiments/2026-10-30-c11x-analysis/c11x-h2-gate.json`, `experiments/2026-11-06-c11x-explore-val/decision.json`, `experiments/2026-11-07-c11x-seeds1to5/summary.json`, `experiments/2026-11-07-c11x-seeds1to5/p1_verdict.json`, `experiments/2026-11-07-c11x-seeds1to5/bootstrap_e2e_B10000.json`, `experiments/2026-11-07-c11x-seeds1to5/mechanism/mech_e2e_score0.05.json` |
| **2. `S0`, `S1`, `Round-1` Diagnostics** | `256`-img counterfactual component/rerank oracles (`S0`), loss diagnostics (`S1`, `Round-1`, `val woX`) | `experiments/q1-obs-erf/s0_results/S0_PART2.json`, `experiments/q1-obs-erf/s1_results/S1_SEED4_FULL_RESULTS.json`, `experiments/q1-obs-erf/s1_results/S1_O2O_REPLAY_DIAG.json`, `experiments/q1-obs-erf/round1_results/ROUND1_L4_SUMMARY.json`, `experiments/q1-obs-erf/round1_results/ROUND1_RAW_REPLAY_DIAG.json` |
| **3. `Stage-2 / Stage-3` 35-Run Lock + `48ep` Horizon** | `35` L4 runs (`seeds 17, 29, 43, 61`), `24ep -> 48ep` `C0` (`29, 43, 61`), `DIAG_V2`, Astra & Carbon audits (`val woX`) | `experiments/q1-obs-erf/stage3_results/STAGE3_35RUN_AUDIT_AND_STEP2_PLAN.md`, `experiments/q1-obs-erf/stage3_results/ACCA_TAB1_SUMMARY.json`, `experiments/q1-obs-erf/stage3_results/ACCA_TAB2_SUMMARY.json`, `experiments/q1-obs-erf/stage3_results/CORE_SUMMARY_s29_s43.json`, `experiments/q1-obs-erf/stage3_results/STEP1_SUMMARY.json`, `experiments/q1-obs-erf/stage2_results/STAGE2_L4_SUMMARY_s17.json`, `experiments/q1-obs-erf/stage2_results/STAGE2_S17_DIAG_V2.json`, `experiments/q1-obs-erf/stage2_results/CODEX_ASTRA_STAGE2_S17_AUDIT.md`, `experiments/q1-obs-erf/stage2_results/CARBON_INDEPENDENT_AUDIT_60CU.md` |
| **4. `Step-2A` & `Step-2B` Structural / Augmentation Gates** | `P2_feat`, `SRO2O_k768`, `C0_std_aug`, `C0_hires1120`, `DIAG_V3`, `L4`, `seed=29`, `val woX` | `experiments/q1-obs-erf/step2a_results/STEP2A_PILOT_SUMMARY_1.json`, `experiments/q1-obs-erf/step2a_results/STAGE2_S17_DIAG_V3.json`, `experiments/q1-obs-erf/step2b_results/STEP2B_GATE_SUMMARY.json` |
| **5. `Step-3A` & `Step-3B` OGC / SCOGC + `SODA-A` Manifest** | `DeFCN_3DMF`, `OGC_O2O`, `C0_NearSoft`, `OGC_NearSoft`, `OGC_NearSoft_Iso`, `OGC_ScaleNS_Iso`, `SCOGC_ScaleNS_Iso`, `C0_ScaleNS_Iso` (`L4` across 2 sessions, `seed=29`) | `experiments/q1-obs-erf/step3a_results/STEP3A_OGC_SUMMARY.json`, `experiments/q1-obs-erf/step3b_results/STEP3B_SCOGC_SUMMARY.json`, `experiments/q1-obs-erf/soda_a_manifest.json` |
| **6. `Step-4A` (`T4` Seed 29) & `Step-4B` Zero-Train Replay** | `T4`-locked `C0_Iso`, `C0_ScaleNS_Iso`, `OGC_ScaleNS_Iso` + full shared-state audit, 4-mode `OGC` ablation, same-pool `o2o` raw/NMS + `B=2000` bootstrap + `A/B/B/A` `T4` latency | `experiments/q1-obs-erf/step4a_results/STEP4A_T4_MULTISEED_SUMMARY.json`, `experiments/q1-obs-erf/step4a_results/CODEX_ASTRA_STEP4A_AUDIT.md`, `experiments/q1-obs-erf/step4b_results/STEP4B_REPLAY_SUMMARY.json`, `scripts/q1_obs_erf/q1_step2_modules.py`, `scripts/q1_obs_erf/stage4_step2_train.py`, `scripts/q1_obs_erf/step4b_ogc_replay.py` |

*(Additional historical context exists on git branch `origin/admin/paper-results` and `origin/admin/journal-diagnostic` if needed read-only via `git show`.)*

---

## 2. Dead-End / Falsified / Closed Intervention Registry (Do Not Duplicate)

All outcomes below are recorded in the archived JSON/MD files above (`val woX` unless noted as `C11/C11x` `test`):

1. **Candidate-floor size sweeps (`A0`, `A1`, `A8`, `A2` across `C11/C11x` `seeds 1–5`)**: Candidate floors lift `AP_vt` by ~`+0.7` to `+0.9 pp` over `A0`, but `A1/A8/A2` are indistinguishable (`0/40` combined `B=10,000` CIs exclude `0` with seed uncertainty; `C-21`).
2. **Count-based candidate `K`-floor (`H2`)**: Failed gate with negative slope coefficient `-0.333`, 95% CI `[-0.502, -0.163]` (`c11x-h2-gate.json`); cancelled.
3. **24->48 epoch horizon (`C0`, `seeds 29, 43, 61`, `ACCA_TAB2_SUMMARY.json`)**: `AP` rises `+1.138 pp` (CI `[+0.103, +2.173]`), `AP75 +0.968 pp`, `AP_t +1.324 pp`, `e2e - nms` shrinks `-0.418 -> -0.195 pp`, but **`AP_vt` stays flat** (`5.568% -> 5.539%`, `-0.029 ± 0.575 pp`).
4. **Gaussian / similarity / reweighting loss variants (`C1`, `H2Q`, `H2Q_fine_only`, `H2Q_head_clip`, `H2Q_cls_gain`, `S`, `S_G`, `S_V`, `C0_head_clip`)**: `0` of these beat `C0` (`ProbIoU + BCE`) consistently across fresh seeds `[29, 43, 61]` (`STAGE3_35RUN_AUDIT_AND_STEP2_PLAN.md`, `H2Q_cls_gain - C0 = -0.969 pp AP`).
5. **Weakening `N_near` BCE negatives (`VFL_true`, `_R` variants)**: Explodes `o2o` duplicate FPs `5.7x–8.6x` (`29k -> 105k–122k` boxes `@0.05`) and eval time `15.4x` (`671s`), collapsing `e2e AP` (`-1.332 pp` for `H2Q_VFL_true`) while leaving `o2m+nms` unaffected.
6. **`C0_stratified_neg` (`N_near=1.0, N_far=0.1`)**: Rescues `e2e_sec` (`671s -> 68.8s`) relative to `VFL_true`, but loses to `C0` (`-0.095 pp AP`, `-1.463 pp AP50`, `-0.866 pp AP_vt`).
7. **Standard YOLO augmentation (`C0_std_aug`: mosaic=1.0, scale=0.5, hsv)**: Drops `e2e AP` by `-2.022 pp` (`13.593% -> 11.571%`, `STEP2B_GATE_SUMMARY.json`).
8. **Higher input resolution (`C0_hires1120`, `imgsz=1120, batch=8`)**: Lifts `AP +0.946 pp` (`14.540%`) at `2.02x` FLOPs, but drops `AP_vt` (`5.729% -> 5.114%`, `-0.615 pp`, `STEP2B_GATE_SUMMARY.json`).
9. **`P2_feat` (`P2->P3` PixelUnshuffle residual, `Step-2A`)**: Failed pilot (`13.800% AP` / `5.096% AP_vt`, `STEP2A_PILOT_SUMMARY_1.json`); dropped.
10. **`SRO2O_k768` (Split-routed sparse `P2` `o2o` head, `Step-2A`)**: Failed pilot (`13.250% AP` / `4.648% AP_vt`, non-detached `f_p3` confound; `STEP2A_PILOT_SUMMARY_1.json`); dropped.
11. **`DeFCN_3DMF` adaptation (`Step-3A`)**: Flat `AP` (`13.664%`, `+0.071 pp`) and drops `AP_vt` (`4.087%`, `-1.642 pp`, `STEP3A_OGC_SUMMARY.json`).
12. **`ScaleNS` (`C0_ScaleNS_Iso` vs `C0_Iso`, `Step-4A`)**: Neutral/negative (`-0.022 pp AP`, `-0.646 pp AP50`, `-0.238 pp AP_t`).
13. **`SCOGC_ScaleNS_Iso` (`Step-3B`)**: Falsified vs paired `C0_ScaleNS_Iso` (`-0.122 pp AP`, `-0.414 pp AP_vt`); dropped.
14. **`OGC_ScaleNS_Iso` & `GeomOnly` (`Step-4A` & `Step-4B`)**: Permanently closed (`decision1_pass=false`). `OGC_full - C0_Iso` scene CI spans 0 on `AP` (`[-0.306, +1.520]`) and `AP_vt` (`[-0.208, +0.185]`), significantly harms `AP_t` (`[-0.530, -0.032]`), and adds `+50%` (`max_det=12000`) to `+79%` (`max_det=300`) `T4` latency; isolated `geom_only` (`248` params) gives `+0.126 pp AP` (CI `[-0.110, +0.281]`), significantly harms `AP_vt` (`-0.081 pp`, CI `[-0.211, -0.029]`), and still adds `+12.9%` to `+28.4%` `T4` latency.
