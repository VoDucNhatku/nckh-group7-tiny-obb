# 35-Run Lock Audit & Step-2 (`SRO2O`) Pre-Registered Plan

- **Date**: 2026-12-04
- **Branch**: `exp/q1-obs-erf`
- **Protocol**: `YOLO26n-obb` (`ultralytics==8.4.174`), `AI-TOD-R` without xView (`version="oc"`, `exclude_xview=True`, `val_frac=0.10`, `seed=0`, `train=8,426`, `val=936`, `parent_scene_overlap=0`, **`val` ONLY — `test` untouched**).
- **Venue Status (`notes/claims-ledger.md` `C-19` / `C-21`)**: **Unassigned**. Q1 consideration remains strictly conditional on Axes A–D after Step-2 multi-seed, `SODA-A`, second NMS-free detector family, and full-text prior-art verification.

---

## 1. Locked 35-Run Provenance (`OBSERVED`, Deterministic G2-Audited)

All `35` runs (`8` exploratory `seed=17` + `27` fresh confirmatory runs across `seeds=[29, 43, 61]`) verified with `complete=true`, `train_complete=true`, `eval_complete=true`, zero duplicates, and bit-identical `init_weights_sha256` within every seed:
- `seed=17` (8 runs): `8b8a67575f037d95...` (STAGE2_L4_SUMMARY_s17.json)
- `seed=29` (11 runs): `2057d2ca5ef56e69...` (ACCA_TAB2_SUMMARY.json, CORE_SUMMARY_s29_s43.json, STEP1_SUMMARY.json)
- `seed=43` (10 runs): `39e6f4f71298d0e7...` (ACCA_TAB2_SUMMARY.json, CORE_SUMMARY_s29_s43.json, STEP1_SUMMARY.json)
- `seed=61` (6 runs): `bc37513401e5ced8...` (ACCA_TAB1_SUMMARY.json, ACCA_TAB2_SUMMARY.json, STEP1_SUMMARY.json)

---

## 2. 24-Epoch Multi-Seed Summary (Fresh Confirmatory Seeds `29, 43, 61` Only)

### 2.1 `e2e` Head (NMS-Free `one2one`, `val woX`, `%`)
| Arm | Seeds | `AP` (mean ± sd) | `AP50` | `AP75` | `AP_vt` | `AP_t` | `AP_s` | `AP_m` | `e2e_sec` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `C0` | `29,43,61` | `13.914 ± 0.195` | `42.225` | `5.528` | `5.568` | `13.525` | `19.423` | `34.875` | `41.9–51.2s` |
| `C0_head_clip` | `29,43,61` | `14.044 ± 0.522` | `41.223` | `5.702` | `5.094` | `13.629` | `19.231` | `36.515` | `40.8–41.5s` |
| `C1` | `29,43,61` | `13.848 ± 0.371` | `41.463` | `5.390` | `5.116` | `13.487` | `19.772` | `34.568` | `40.8–53.9s` |
| `H2Q_head_clip` | `29,43,61` | `13.806 ± 0.330` | `41.340` | `5.335` | `5.292` | `13.382` | `19.611` | `38.513` | `41.0–42.6s` |
| `C0_stratified_neg` | `29,43` | `13.768 ± 0.099` | `41.063` | `5.390` | `4.889` | `13.362` | `20.134` | `33.925` | `68.1–69.4s` |
| `H2Q_fine_only` | `29,43` | `13.711 ± 0.552` | `40.300` | `5.507` | `5.308` | `13.328` | `19.266` | `34.309` | `41.9–42.4s` |
| `H2Q` | `29,43` | `13.526 ± 0.260` | `40.673` | `5.118` | `5.336` | `13.476` | `18.863` | `33.859` | `43.1–44.1s` |
| `H2Q_cls_gain` | `29,43,61` | `12.945 ± 0.133` | `38.541` | `5.109` | `5.843` | `12.918` | `17.949` | `30.518` | `42.0–43.4s` |
| `H2Q_VFL_true` | `29,43` | `12.193 ± 0.675` | `33.996` | `5.652` | `4.822` | `11.605` | `17.516` | `34.390` | `663.4–679.3s` |

### 2.2 Paired Step-1 Closing Contrasts vs `C0` (24ep, Fresh Seeds Only)
| Contrast | Seeds | `e2e ΔAP` (pp) | `e2e ΔAP50` | `e2e ΔAP75` | `e2e ΔAP_vt` | `nms ΔAP` | `e2e_sec` Ratio | Verdict |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `C0_stratified_neg - C0` | `29,43` | `-0.095 ± 0.346` | `-1.463` | `-0.084` | `-0.866` | `-0.649` | `1.45x` | **REFUTED AP** (proves `N_near` rescue: `e2e_sec 68.8s`, `e2e-nms -0.034 pp`) |
| `H2Q_fine_only - C0` | `29,43` | `-0.152 ± 0.799` | `-2.226` | `+0.033` | `-0.447` | `-0.431` | `0.89x` | **REFUTED** (recovers `AP75 +0.388` vs `H2Q`, still `-2.226 AP50` vs `C0`) |
| `H2Q - C0` | `29,43` | `-0.338 ± 0.507` | `-1.853` | `-0.355` | `-0.419` | `-0.739` | `0.92x` | **REFUTED** (`s17` `+0.408` failed replication) |
| `C1 - C0` | `29,43,61` | `-0.066 ± 0.176` | `-0.762` | `-0.138` | `-0.452` | `-0.367` | `1.00x` | **REFUTED** (null vs `C0`) |
| `C0_head_clip - C0` | `29,43,61` | `+0.130 ± 0.717` | `-1.002` | `+0.173` | `-0.474` | `-0.035` | `0.90x` | **NEI** (`AP_vt` `-0.474 pp`, 3/3 neg) |
| `H2Q_cls_gain - C0` | `29,43,61` | `-0.969 ± 0.253` | `-3.685` | `-0.419` | `+0.275` | `-0.541` | `0.93x` | **SUPPORTED harm** (`95% CI [-1.596, -0.341]`) |
| `H2Q_VFL_true - H2Q` | `29,43` | `-1.332 ± 0.415` | `-6.678` | `+0.533` | `-0.513` | `+0.020` | `15.40x` | **SUPPORTED Paradox** (`nms +0.020`, `e2e -1.332`, `15.4x e2e_sec`) |

---

## 3. Complete 3-Seed 48-Epoch `C0` Horizon (`seeds=[29, 43, 61]`, `val woX`, `%`)

| Metric | `24ep` (mean ± sd) | `48ep` (mean ± sd) | Paired `48 - 24` (pp) | 95% $t$-CI (`df=2`) | Per-seed `Δ` (`s29, s43, s61`) |
|---|---:|---:|---:|---|---|
| `e2e AP` | `13.914 ± 0.195` | `15.052 ± 0.291` | `+1.138 ± 0.417` | `[+0.103, +2.173]` | `+1.181, +1.532, +0.702` |
| `e2e AP50` | `42.225 ± 1.375` | `43.778 ± 1.055` | `+1.553 ± 1.733` | `[-2.751, +5.858]` | `+0.145, +3.488, +1.027` |
| `e2e AP75` | `5.528 ± 0.104` | `6.497 ± 0.274` | `+0.968 ± 0.374` | `[+0.040, +1.897]` | `+1.369, +0.908, +0.629` |
| `e2e AP_vt` | `5.568 ± 0.327` | `5.539 ± 0.651` | `-0.029 ± 0.575` | `[-1.458, +1.399]` | `-0.561, +0.581, -0.108` |
| `e2e AP_t` | `13.525 ± 0.145` | `14.849 ± 0.481` | `+1.324 ± 0.545` | `[-0.030, +2.677]` | `+1.410, +1.821, +0.741` |
| `e2e AP_s` | `19.423 ± 0.283` | `19.791 ± 0.336` | `+0.368 ± 0.462` | `[-0.779, +1.515]` | `+0.163, +0.045, +0.897` |
| `e2e AP_m` | `34.875 ± 0.773` | `35.129 ± 0.922` | `+0.254 ± 1.555` | `[-3.610, +4.118]` | `+1.272, +1.026, -1.536` |

- **`e2e - nms` AP gap**: `24ep = -0.418 pp` (`-0.902, -0.274, -0.077`) -> **`48ep = -0.195 pp`** (`-0.372, +0.000, -0.212`).
- **Scale Dichotomy**: Longer convergence unlocks `AP` (`+1.138 pp`), `AP75` (`+0.968 pp`), `AP_t` (`+1.324 pp`), and closes the `o2o` gap, while **`AP_vt` (`< 8 px`) remains dead-flat at `5.539%` (`-0.029 pp`)** — proving sub-stride resolution, not P3–P5 loss, is the binding bottleneck.

---

## 4. `STAGE2_S17_DIAG_V2.json` Extracted Evidence (M1, M3 `6/8` Arms, M5 `PASS`)

- **M1 GT Accounting**: `raw_annotations=12037`, `training_filtered_lt2px=34`, `evaluator_reported_gt=12003` (`12,037 - 34 == 12,003` exact accounting; technical flag bug fixed in `stage2_s17_diag.py` for `DIAG_V3`).
- **M3 FP Decomposition (`conf >= 0.05`, `12,037` val GT)**:
| Arm | `o2o_raw AP` | `o2o_nms AP` | `o2m_nms AP` | `counts@0.05` | `dup_fp` | `loc_near_miss` | `far_bg_fp` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `C0` | `13.89%` | `13.64%` | `13.97%` | `29365` | `2477` | `9514` | `9709` |
| `C1` | `13.42%` | `13.23%` | `13.61%` | `28925` | `2459` | `9351` | `9491` |
| `H2Q` | `14.29%` | `14.09%` | `14.43%` | `30561` | `2764` | `9686` | `10333` |
| `S` | `13.49%` | `13.35%` | `13.85%` | `31898` | `4593` | `10627` | `9047` |
| `C1_R` | `12.78%` | `13.23%` | `14.42%` | `105477` | `14075` | `29843` | `52144` |
| `S_R` | `11.85%` | `12.95%` | `14.79%` | `121978` | `21189` | `34105` | `57242` |
- **Remaining Diagnostic Fixes**: M2 (`requires_grad_(True)` on loaded checkpoints), M4 (`multi_pair_bootstrap` true signature with `cluster_of_stem`), and M3 (`S_V, S_G`) queued in `STAGE2_S17_DIAG_V3.json` with `--resume-from`.

---

## 5. Claim-Discipline Table (`rigor-gate`)

| Claim | Tag | Source | Counter-Test Tried | Scope Limit |
|---|---|---|---|---|
| `P3–P5` loss/reweighting (`C1, H2Q, H2Q_fine_only, C0_stratified_neg, head_clip`) does not beat `ProbIoU+BCE` (`C0`) | `OBSERVED` | `CORE_SUMMARY_s29_s43.json`, `ACCA_TAB2_SUMMARY.json`, `STEP1_SUMMARY.json` | Tested 7 alternative arms across 2–3 fresh seeds + `48ep H2Q` vs `C0` (`-0.336 pp`) | `YOLO26n-obb`, `AI-TOD-R woX val`, `imgsz=800` |
| Weakening negative BCE via `VFL_true` / `R` explodes `o2o` duplicates (`5.7x–8.6x`) & eval time (`15.4x`) while leaving `o2m+nms` intact; protecting `N_near` fixes `e2e_sec` | `OBSERVED` | `CORE_SUMMARY_s29_s43.json`, `STEP1_SUMMARY.json`, `STAGE2_S17_DIAG_V2.json` | Tested `C0_stratified_neg` (`N_near=1.0, N_far=0.1`) -> `e2e_sec` drops `671s -> 68.8s` | Verified on `YOLO26n-obb`; cross-family (`DETR` OBB) untested yet |
| `24 -> 48ep` raises `AP_t +1.324 pp` and closes `e2e-nms` (`-0.195 pp`) while `AP_vt` stagnates (`-0.029 pp`) | `OBSERVED` | `ACCA_TAB2_SUMMARY.json`, `STEP1_SUMMARY.json` | Paired `t`-test across all 3 fresh seeds `[29, 43, 61]` | Holds for `C0` (`P3–P5`, `imgsz=800`) |
| Naive coarse-to-fine `o2o` routing on `P3` conflicts with stride-4 single-positive competition (Routing-Suppression Contradiction); decoupled split router `SRO2O` resolves it | `DERIVED` + `HYPOTHESIS` | `notes/10-q1-step2/PRIOR_ART_AND_GAP_MATRIX.md` | Pilot falsification queued in Step 2A (`P2_feat` vs `SRO2O_k768` vs `Dense_P2` vs `C0_hires1120`) | Awaits live GPU pilot & matched-FLOPs test |

---

## 6. Step-2 Falsification-First Roadmap (Protects ~150+ CU Secondary Budget)

1. **Step 2A (`seed=29, 24ep`, ~10–15 CU, `notebooks/q1_step2a_pilot_s29_diagv3.ipynb`)**:
   - Complete `STAGE2_S17_DIAG_V3.json` (M1–M5 100% `PASS`).
   - Run 4 tightly controlled structural arms from identical `backbone[0..10]` init: `P2_feat` (`~6.8 GFLOPs` control without stride-4 anchors), `SRO2O_k768` (`~7.2–7.6 GFLOPs`, sparse stride-4 `o2o` tokens + decoupled split-presence router), `Dense_P2` (`>12 GFLOPs` dense stride-4 ceiling), and `C0_hires1120` (`~12.5 GFLOPs` high-res control).
   - **Hard Gate After Step 2A**: Proceed to Step 2B ONLY if `SRO2O_k768` beats `C0_s29_ep24` (`14.038% AP`, `5.805% AP_vt`) AND outperforms `P2_feat` on `AP_vt` while keeping `e2e - nms` near 0 and `e2e_sec < 60s`. Otherwise pivot cleanly to **Track 2A (Cross-Architecture Diagnostic Study)** without sinking CU into dead architecture runs.
2. **Step 2B Confirmation (Conditional on Step-2A Gate Pass)**:
   - 3 seeds `[29, 43, 61]` × `48ep` for winning arms (`C0`, `P2_feat`, `SRO2O`, `C0_hires` matched-FLOPs), `K`-budget ablation (`K in {256, 512, 768}`) + coupled vs decoupled router ablation.
   - Source-independent 2nd dataset **`SODA-A`** (Google Earth aerial OBB benchmark, `satellite-image-deep-learning/SODA-A`, check image overlap / scene disjointness).
   - 2nd NMS-free oriented detector family (DETR-based OBB, e.g., `O2-DETR` / `AO2-DETR` / `ARS-DETR`) testing both the **Local Twin-Suppression Law** (`BCE` vs `VFL/MAL` under `N_near` perturbation) and sparse high-res routing transferability.
   - Full-text prior-art audit completion (`DEIM` full ablations, `Focus-DETR`, `MFN-Net`, `ARA`, `CDCEDet`) + single final locked `test` evaluation.
