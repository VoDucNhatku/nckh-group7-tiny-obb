# Q1 Research Direction: Observability-Regulated Rectangular-Support Overlap (`erf_obs`)

## Scope & Integrity Rules
- **Repository**: `nckh-group7-tiny-obb` (branched from `main` @ `dff1b65`)
- **Dataset protocol**: AI-TOD-R without xView (`version="oc"`, `exclude_xview=True`, `val_frac=0.10`, `seed=0`, `train=8,426` imgs / `val=936` imgs).
- **Test-set firewall**: `test` images/labels are **NEVER** extracted or evaluated during S0/S1 screening and hyperparameter selection. All decisions use `val` ONLY via official `scripts/c11/c11_pipeline.py` (`aitodr_evalkit.py`).

## S0 Counterfactual & Gradient Replay Gate (PASSED)
Measured on `256` `val` images (`c11_A0_s4`, `c11_A2_s4`, `one2one` head) and `512` real positive pairs:
- Counterfactual geometry ceiling: `+26.27` to `+26.57 pp AP_all`, `+35.32` to `+37.66 pp AP_vt`.
- Single-step gradient replay (`mean_delta_IoU`): `erf_fine` (`0.012060` / `0.011573`, `worsen=0.0`) and `erf_multiscale` (`0.011975` / `0.011431`, `worsen=0.0`) outperform `ProbIoU` baseline (`0.011417` / `0.010806`) by `+5.6%` to `+7.1%`.
- Raw numbers: `experiments/q1-obs-erf/s0_results/S0_PART2.json`.

## S1 Blind Single-Variable Micro-Training (`val` ONLY)
- **Anchor (`c11_A2_s4`, epoch 0, `936` val imgs)**:
  - `e2e`: `AP=0.14257`, `AP50=0.42174`, `AP75=0.06002`, `AP_vt=0.05694`, `AP_t=0.13987`, `AP_s=0.19647`, `AP_m=0.33253`
  - `nms`: `AP=0.14277`, `AP50=0.42553`, `AP75=0.06140`, `AP_vt=0.04970`, `AP_t=0.13712`, `AP_s=0.20153`, `AP_m=0.33383`
- **4 Blinded Arms** (`seed=4`, `epochs=4`, `lr0=0.002`, `lrf=0.2`, `o2m=0.1 / o2o=0.9`):
  - `baseline`: ProbIoU (`floor=0.01`)
  - `floor`: ProbIoU with stride-scaled floor (`0.64 / stride^2`)
  - `angle3`: ProbIoU with `angle=3.0`
  - `erf_obs`: Observability-regulated closed-form `8x8` Gauss-Legendre `erf` Soft-IoU (`kappa_fine = sqrt(0.06^2 + (0.35 / l_G_px)^2)`, `kappa_coarse = 0.50`, `w_fine = 0.60`, `0.00` GFLOPs inference overhead).
