# Stage-3 Multi-Seed Audit, 48-Epoch Horizon, & Unified Step-1 Gate Plan

- **Date**: 2026-12-02
- **Branch**: `exp/q1-obs-erf`
- **Protocol**: `YOLO26n-obb` (`6.4 GFLOPs`, `ultralytics==8.4.174`), `AI-TOD-R` without xView (`version="oc"`, `exclude_xview=True`, `val_frac=0.10`, `seed=0`, `train=8,426`, `val=936`, `parent_scene_overlap=0`, **`val` ONLY — `test` untouched**).
- **Venue Status (`notes/claims-ledger.md` `C-19` / `C-21`)**: **Unassigned**. No dataset count, module, or formula guarantees Q1 acceptance.

---

## 1. Provenance & Hash Integrity (29 Completed Runs)

Exact `init_weights_sha256` alignment verified from raw JSON outputs (`STAGE2_L4_SUMMARY_s17.json`, `CORE_SUMMARY_s29_s43.json`, `ACCA_TAB1_SUMMARY.json`, `ACCA_TAB2_SUMMARY.json`):
- `seed=17` (`stage2_s17`, 8 runs): `8b8a67575f03` (1 unique hash)
- `seed=29` (`core` + `tab2` 24ep & 48ep, 9 runs): `2057d2ca5ef5` (1 unique hash)
- `seed=43` (`core` + `tab2`, 7 runs): `39e6f4f71298` (1 unique hash)
- `seed=61` (`tab1` + `tab2`, 5 runs): `bc37513401e5` (1 unique hash)

All 21 fresh runs completed with `complete=true`, `nc=8`, `actual_batch=16`, `amp=true`. Optimization in `stage3_accA_train.py` (GPU power-of-2 composite Gauss-Legendre + layer-10 `C2PSA` backbone fix + `keep10` decoupled clip) reduced `H2Q` 24-epoch runtime from `192–196 min` (`stage3_train.py`) to `66–69 min` (**`2.85x` speedup** on Colab T4).

---

## 2. 24-Epoch Multi-Seed Summary (Fresh Seeds `29, 43, 61` Only)

### 2.1 Primary Head: `e2e` (NMS-free `one2one`, `val woX`, `%`)
| Arm | Seeds | `AP` (mean ± sd) | `AP50` | `AP75` | `AP_vt` | `AP_t` | `AP_s` | `AP_m` | Per-seed `AP` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `C0_head_clip` | `29,43,61` | `14.044 ± 0.522` | `41.223` | `5.702` | `5.094` | `13.629` | `19.231` | `36.515` | `13.674, 14.641, 13.817` |
| `C0` (Baseline) | `29,43,61` | `13.914 ± 0.195` | `42.225` | `5.528` | `5.568` | `13.525` | `19.423` | `34.875` | `14.038, 13.689, 14.014` |
| `C1` (`floor`) | `29,43,61` | `13.848 ± 0.371` | `41.463` | `5.390` | `5.116` | `13.487` | `19.772` | `34.568` | `14.092, 13.421, 14.030` |
| `H2Q_head_clip` | `29,43,61` | `13.806 ± 0.330` | `41.340` | `5.335` | `5.292` | `13.382` | `19.611` | `38.513` | `14.139, 13.798, 13.479` |
| `H2Q` | `29,43` | `13.526 ± 0.260` | `40.673` | `5.118` | `5.336` | `13.476` | `18.863` | `33.859` | `13.342, 13.709` |
| `H2Q_cls_gain` | `29,43,61` | `12.945 ± 0.133` | `38.541` | `5.109` | `5.843` | `12.918` | `17.949` | `30.518` | `12.805, 12.959, 13.071` |
| `H2Q_VFL_true` | `29,43` | `12.193 ± 0.675` | `33.996` | `5.652` | `4.822` | `11.605` | `17.516` | `34.390` | `11.716, 12.670` |

### 2.2 Auxiliary Head: `nms` (`one2many + NMS`) & `e2e - nms` Gap
| Arm | Seeds | `nms AP` (mean ± sd) | `nms AP75` | `nms AP_vt` | `e2e - nms` (pp) | `e2e_sec` / `nms_sec` |
|---|---|---:|---:|---:|---:|---|
| `C0` | `29,43,61` | `14.332 ± 0.531` | `5.937` | `5.313` | `-0.418 ± 0.431` | `42–51s` / `39–46s` |
| `C0_head_clip` | `29,43,61` | `14.296 ± 0.223` | `6.245` | `4.788` | `-0.252 ± 0.299` | `41s` / `38s` |
| `H2Q_head_clip` | `29,43,61` | `14.041 ± 0.242` | `5.922` | `5.282` | `-0.236 ± 0.107` | `41–43s` / `38s` |
| `C1` | `29,43,61` | `13.965 ± 0.263` | `5.569` | `4.764` | `-0.118 ± 0.122` | `41–54s` / `39–47s` |
| `H2Q_cls_gain` | `29,43,61` | `13.791 ± 0.311` | `5.920` | `4.853` | `-0.846 ± 0.433` | `42–43s` / `39s` |
| `H2Q_VFL_true` | `29,43` | `13.733 ± 0.260` | `5.739` | `4.915` | **`-1.540 ± 0.415`** | **`663–679s` / `42s`** |
| `H2Q` | `29,43` | `13.713 ± 0.138` | `5.263` | `5.207` | `-0.187 ± 0.398` | `43–44s` / `42s` |

---

## 3. Paired Contrasts (Delta = `B - A`, pp) & Claim Verdicts

| Contrast | Seeds | `e2e AP` (mean ± sd, 95% $t$-CI) | `e2e AP75` | `e2e AP_vt` | `nms AP` | Verdict |
|---|---|---|---:|---:|---:|---|
| `H2Q - C0` (fresh) | `29,43` | `-0.338 ± 0.507` (`[-4.896, +4.220]`) | `-0.355` | `-0.419` | `-0.739` | **REFUTED** |
| `H2Q - C0` (incl s17) | `17,29,43` | `-0.089 ± 0.560` (`[-1.481, +1.303]`) | `-0.318` (3/3 neg) | `+0.144` | `-0.335` | **REFUTED** |
| `C1 - C0` | `29,43,61` | `-0.066 ± 0.176` (`[-0.503, +0.371]`) | `-0.138` | `-0.452` | `-0.367` | **REFUTED** |
| `H2Q_VFL_true - H2Q` | `29,43` | `-1.332 ± 0.415` (`-1.626, -1.039`) | `+0.533` | `-0.513` | `+0.020` | **SUPPORTED (degrades `e2e`, 15x eval)** |
| `H2Q_cls_gain - C0` | `29,43,61` | `-0.969 ± 0.253` (`[-1.596, -0.341]`) | `-0.419` | `+0.275` | `-0.541` | **SUPPORTED (degrades `e2e`, CI < 0)** |
| `H2Q_head_clip - H2Q` | `29,43` | `+0.443 ± 0.501` (`+0.797, +0.089`) | `+0.627` | `-0.149` | `+0.430 ± 0.098` | **NEI / rescues H2Q only** |
| `H2Q_head_clip - H2Q_cls_gain` | `29,43,61` | `+0.861 ± 0.463` (`+1.334, +0.840, +0.409`) | `+0.226` | `-0.551` | `+0.250` | **SUPPORTED** |
| `C0_head_clip - C0` | `29,43,61` | `+0.130 ± 0.717` (`[-1.650, +1.911]`) | `+0.173` | `-0.474` (3/3 neg) | `-0.035` | **NEI / noise** |
| `H2Q_head_clip - C0_head_clip` | `29,43,61` | `-0.239 ± 0.659` (`[-1.876, +1.399]`) | `-0.366` | `+0.198` | `-0.255` | **REFUTED** |

### 48-Epoch Horizon (`seed=29`, `val woX`)
- `C0`: `14.038% -> 15.219%` (`+1.181 pp` `e2e AP`, `AP75: 5.431 -> 6.800`, `AP_t: 13.651 -> 15.061`), while **`AP_vt` drops `-0.562 pp` (`5.805 -> 5.243`)**; `nms AP: 14.941 -> 15.591`.
- `H2Q`: `13.342% -> 14.883%` (`+1.541 pp`), `nms AP: 13.811 -> 15.336`.
- **`H2Q_ep48 - C0_ep48`**: `e2e AP = -0.336 pp`, `AP50 = -0.605 pp`, `AP75 = -0.869 pp`, `AP_vt = -0.303 pp`, `AP_m = -3.051 pp`.
  -> **Refutes slow-convergence defense**: `H2Q` stays behind `C0` and degrades `AP75` across 4/4 comparisons (`s17, s29, s43, s29_ep48`).

---

## 4. Audit of `STAGE2_S17_DIAG.json` Failures & Root Fixes (`stage2_s17_diag.py`)
1. **M1 `gt_reconciliation` (`evaluator_reported_gt=0`) & main `gt_by_stem`**: `stage2_s17_diag.py` called `ek.load_gt(val_labels, val_images, ...)` whereas `aitodr_evalkit.load_gt(label_dir, version, exclude_stems=...)` takes `version="oc"` as the 2nd positional argument. Fixed via `_load_gt_safe()`.
2. **M2 crash**: `net.args = IterableSimpleNamespace(...)` omitted `angle` (plus default `epochs=100` vs `24`). Fixed by using `net.args = cfg` (`epochs=24`) and stepping `crit.update()` 23× (`o2m=0.1, o2o=0.9`).
3. **M3 `_decode_full_raw_arm` risk**: `OBB26._inference(d)` mutates `d` by popping `'feats'`; wrapped `head._inference` to shallow-copy `dict(d)` and wrapped M3/M4/M5 in `try/except` + added `--skip-m1-parity --out-name`.

---

## 5. Unified Step-1 Gate Plan (`notebooks/q1_accA_step1_diag_falsify.ipynb`, ~7.5–8.5h T4, 0% Overlap)

Instead of wasting CU on the obsolete `H2Q_reg_only / H2Q_tal_only / H2Q_VFL_true_s61` grid from Tab 1, Step 1 executes 3 tightly coupled deliverables that directly inform **BOTH Scenario 1 (Method Confirmation) and Scenario 2 (Diagnostic / Structural Pivot)**:
1. **`STAGE2_S17_DIAG_V2.json`** (~8–12 min): Completes M1–M5 (duplicate vs far-bg FP decomposition, GT-oracle closure, bidirectional score swaps, geometry/quadrature audit, Epoch-24 M2 clipping sensitivity).
2. **4 Discriminating Runs (`seeds=[29, 43]`, 24ep)**:
   - `C0_stratified_neg`: Tests whether protecting `N_near` (all SAT-intersecting anchors weight `1.0`) while downweighting `N_far` (`0.1`) avoids the `VFL` / `cls_gain` `e2e` collapse while improving `AP_vt` and keeping `e2e_sec ~ 42s`.
   - `H2Q_fine_only`: Tests whether dropping `0.40 * coarse` (`sigma_coarse = 0.50 * L_g`) restores `AP75` / `AP_m` and beats `C0`.
3. **2 Baseline Horizon Runs (`C0 s43/s61 ep48`)**: Completes 3-seed `48ep` baseline `[29, 43, 61]` to verify whether `24ep -> 48ep` `AP_vt` regression is a systematic multi-seed phenomenon.

**Branching Rule After Step 1**:
- **Scenario 1**: If `C0_stratified_neg` (or `H2Q_fine_only`) beats `C0` on both `s29, s43` without `AP75` regression or `e2e_sec` explosion -> complete 3-seed `48ep`, audit full-text prior art (`MFN-Net`, `ARA`, `CDCEDet`, `NGLA`, `DALA`, `AQE`, `Unc-SOD`, NMS-free tiny OBB 2025–2026), replicate on a source-independent 2nd dataset (e.g. `SODA-A`) and a 2nd NMS-free architecture.
- **Scenario 2**: If both fail to beat `C0` -> stop loss/reweighting tuning on `P3–P5` immediately; leverage complete M1–M5 + 3-seed 48ep `C0` evidence either to pivot toward a targeted structural intervention for `AP_vt` under `48ep` or to frame a rigorous multi-architecture diagnostic study.
