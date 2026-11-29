# Q1 Research Direction: Observability-Regulated Rectangular-Support Overlap (`erf_obs`)

## Status: `CONDITIONAL FIX` (Stage S1 Exploratory + Negative `e2e` Result)
- **Verdict (Codex `gpt-6.1-sol` xhigh audit, `experiments/q1-obs-erf/s1_results/CODEX_S1_AUDIT.md`)**: **NOT GO** for `erf_obs` yet; Q1 novelty is not yet established.
- **Scope & Integrity Rules**:
  - **Repository**: `nckh-group7-tiny-obb` (branched from `main` @ `dff1b65`)
  - **Dataset protocol**: AI-TOD-R without xView (`version="oc"`, `exclude_xview=True`, `val_frac=0.10`, `seed=0`, `train=8,426` imgs / `val=936` imgs / `12,003` GT).
  - **Test-set firewall**: `test` images/labels are **NEVER** extracted or evaluated during S0/S1 screening and diagnosis. All measurements below use `val` ONLY via official `scripts/c11/c11_pipeline.py` (`aitodr_evalkit.py`).

## S0 Counterfactual & Gradient Replay Gate (Exploratory)
Measured on `256` `val` images (`c11_A0_s4`, `c11_A2_s4`, `one2one` head) and `512` real positive pairs (`experiments/q1-obs-erf/s0_results/S0_PART2.json`):
- Counterfactual geometry ceiling: `+26.27` to `+26.57 pp AP_all`, `+35.32` to `+37.66 pp AP_vt`.
- Single-step gradient replay (`mean_delta_IoU`):
  - `erf_fine`: `0.012060` (`A0`, `worsen=0.005859`) / `0.011573` (`A2`, `worsen=0.0`)
  - `erf_multiscale`: `0.011975` (`A0`, `worsen=0.0`) / `0.011431` (`A2`, `worsen=0.0`)
  - `baseline` (`ProbIoU floor=0.01`): `0.011417` (`A0`) / `0.010806` (`A2`)
- Known S0 caveat recorded in `S0_PART2.json` L663–664: evaluator parity helper threw `ImportError` (`AITODReval` class name); S1 switched directly to official `c11_pipeline.predict_and_eval`.

## S1 Blind Single-Variable Micro-Training (`val` ONLY, `seed=4`, `4 epochs`, `lr0=0.002`, `lrf=0.2`)
Full JSON: `experiments/q1-obs-erf/s1_results/S1_SEED4_FULL_RESULTS.json`.
Full independent audit: `experiments/q1-obs-erf/s1_results/CODEX_S1_AUDIT.md`.

| Head | Arm (`blind_code`) | `AP` | `AP50` | `AP75` | `AP_vt` | `AP_t` | `AP_s` | `AP_m` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `nms` | `anchor_A2_s4` (ep 0) | `0.14287` | `0.42587` | `0.06147` | `0.04970` | `0.13728` | `0.20153` | `0.33383` |
| `nms` | `baseline` (`blind_C2`) | `0.14500` | `0.42778` | `0.06041` | `0.05139` | `0.14030` | `0.20148` | `0.34830` |
| `nms` | `erf_obs` (`blind_C1`) | `0.14618` | `0.43170` | `0.05874` | `0.05159` | `0.14198` | `0.20465` | `0.34754` |
| `nms` | `floor` (`blind_C3`) | `0.14615` | `0.42955` | `0.06181` | `0.05180` | `0.14149` | `0.20144` | `0.34189` |
| `nms` | `angle3` (`blind_C4`) | `0.14549` | `0.42988` | `0.05941` | `0.04475` | `0.14062` | `0.20316` | `0.33996` |
| `e2e` | `anchor_A2_s4` (ep 0) | `0.14261` | `0.42180` | `0.06005` | `0.05694` | `0.13992` | `0.19647` | `0.33253` |
| `e2e` | `baseline` (`blind_C2`) | `0.14554` | `0.43170` | `0.06131` | `0.05872` | `0.14255` | `0.19928` | `0.33349` |
| `e2e` | `erf_obs` (`blind_C1`) | `0.13252` | `0.41026` | `0.04852` | `0.04839` | `0.13089` | `0.17703` | `0.34342` |
| `e2e` | `floor` (`blind_C3`) | `0.12400` | `0.39549` | `0.03967` | `0.04918` | `0.12308` | `0.16958` | `0.29257` |
| `e2e` | `angle3` (`blind_C4`) | `0.13664` | `0.42163` | `0.04286` | `0.04659` | `0.13733` | `0.17947` | `0.32174` |

### Key Findings (Honest)
1. **Severe head divergence**: Every modified loss arm beat `baseline` on `nms` (`+0.118 / +0.115 / +0.049 pp AP`), yet **crashed on `e2e`** (`-1.302 / -2.154 / -0.890 pp AP`, `-1.033 / -0.954 / -1.213 pp AP_vt`).
2. **No observed separation between `erf_obs` and 1-line `floor` on `nms`**: `erf_obs - floor = +0.000033 AP` (`+0.0033 pp`), while `floor` leads on `AP_vt` (`+0.021 pp`) and `AP75` (`+0.307 pp`).
3. **Next gated diagnostic (zero training)**: `scripts/q1_obs_erf/s1_o2o_replay_diag.py` replays the 5 saved checkpoints on the exact same `o2o` prediction pool under (1) original `e2e`, (2) rotated NMS on `o2o`, and (3) IoU-oracle reranking on `o2o`, with pre-locked Go/Kill gates (`±0.0001` parity; `≥80%` gap closure & `≤0.002` residual for ranking/duplicate vs `≥0.010` residual killing calibration-only).


## Stage-2 Update (`S1_O2O_REPLAY_DIAG.json` + `CODEX_S1_STAGE2_VERDICT.md`)
- **Zero-Training `o2o` Replay Result (`parity = 0.0000000 AP` on all 5 checkpoints)**:
  - Pre-locked gate verdict: **`KILL_CALIBRATION_ONLY_INVESTIGATE_LOCALIZATION`**.
  - `o2o_rot_nms` closed only **4.23%** of the `erf_obs - baseline` gap (`0.13252 -> 0.13289`), even though `mean_kept_fraction_after_nms` dropped to `79.92%` (`erf_obs`) / `84.29%` (`floor`) vs `92.49%` (`baseline`).
  - `o2o_oracle` (keeping boxes & classes fixed) left a paired residual of **`1.068 pp AP`** (`erf_obs 0.20440` vs `baseline 0.21508`; `AP_vt 0.08206` vs `0.10569`), while `floor` dropped to `0.19042` and `angle3` to `0.20235`.
- **Critical Mathematical Bug Caught by Codex CPU Probe (`CODEX_S1_STAGE2_VERDICT.md:L15`)**:
  - For an **exact match `p == g` (`4x4 px`, stride 8)**, `erf_obs_similarity` returns `0.52381` with `d(1-sim)/d(w,h) = -0.13190` (even at 64-point quadrature): **exact GT is NOT a stationary point — the asymmetric smoothed-GT / sharp-pred objective actively pushes tiny boxes to expand away from GT**.
- **Codex Stage-2 Verdict**: **`C: DUAL_DIAGNOSTIC_FIRST_THEN_LOCK`**
  - **Pause `erf_obs` as primary Q1 thesis** (keep as control; do NOT spend CU on 24-epoch training).
  - **Next Step E1 (Zero-training)**: Extract raw `one2one` outputs BEFORE `head.postprocess()` top-k/cap (using evaluator GT/ignore directly), measure distinct-GT recall@0.50/0.75 + compare `ProbIoU-oracle` vs `exact-IoU-oracle` on the exact same pool (`GO` for narrow metric-target thesis only if `exact - ProbIoU >= +2 pp AP`, `>= +1 pp AP_vt`, positive scene-bootstrap CI).
  - **Next Step E2 (Only if E1 confirms geometry degradation outside selection)**: 3 × 4-epoch paired runs (`baseline`, `floor`, `erf_obs`) with `lr0=0.0002, warmup_bias_lr=0.0` (removing the `warmup_bias_lr=0.1` restart shock).
