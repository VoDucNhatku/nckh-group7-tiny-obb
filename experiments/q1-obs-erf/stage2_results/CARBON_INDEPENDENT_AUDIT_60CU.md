# Independent Carbon Subagent Critique & ~60 CU Strategy (Account A — 48h Expiry)

Archived from native Carbon `research` subagent (`65243b2c-9146-4d7b-ab1b-574f2bf1cc59`, 2026-12-01).

## 0. Scope & Venue Constraint (`notes/claims-ledger.md`)
- Per `C-19` and `C-21` (active), **no venue band is assigned yet**; neither dataset count, module name, nor geometric formula guarantees Q1 acceptance.
- Current evidence (`H2Q` on `seed=17`) still has unresolved methodological, ablation (`Axis C`), and multi-seed causal (`Axis D`) gaps required by IEEE TGRS / CVPR reviewers.

## 1. Five Q1 Reviewer Threats
1. **`H2Q` 4-way confound (`reg` + `tal` + `fine` + `0.40 coarse`) & TAL `target_scores_sum` inflation**:
   - In `ultralytics==8.4.174` (`tal.py:170-177`, `loss.py:1121-1128`), `one2one` (`tal_topk=7, tal_topk2=1`) sets `q_i = s(p_i, g_i)` and divides `sum(BCE)` by `max(sum(q_i), 1)`.
   - On a slightly offset tiny pair (`GT 6x6`, `pred 7x5`, offset `(1.5, 1.0) px`, angle `0.25 rad`), `H2Q` (`0.60 fine + 0.40 coarse`, `sigma_coarse = 0.50 * L_g`) returns `0.6848` vs ProbIoU `0.6461` (`+6.0%`) vs `S_delta` `0.5724` (`+19.6%`). Thus `H2Q` inflates `target_scores_sum` (implicitly downweighting negative BCE), whereas `S_delta` shrinks `target_scores_sum` (matching `S` drop and `S_G` recovery `+0.710 pp`).
   - Must deconfound via 3-seed `2x2` + bandwidth ablation: `H2Q_reg_only`, `H2Q_tal_only`, `H2Q_fine_only`.
2. **`sigma_coarse = 0.50 * L_g` Hessian flattening**:
   - Near `p == g`, `s_coarse` curvature scales as `sigma_coarse^-2`, ~70x flatter than `s_fine`, blurring `IoU 0.55 vs 0.80` and explaining `-0.245 pp e2e AP75`, `-0.490 pp nms AP75`, and `-3.270 pp nms AP_m`.
3. **`C1` (`0.64 / stride^2`) is a P3 no-op vs `C0`**:
   - At `stride=8` (`P3`, where most `vt` positives live), `0.64 / 64 = 0.01`, identical to `C0`'s default `floor=0.01` (`loss.py:225`), and TAL ProbIoU uses `floor=0.0` in both (`tal.py:390`).
4. **Naming discipline**:
   - Do not claim unmeasured sensor PSF/MTF ("Observability-Regulated") for fixed constants (`sigma_obs_px=0.35`, `kappa0=0.06`, `kappa_coarse=0.50`, `w_fine=0.60`); frame rigorously around support geometry, TAL quality-target normalization, and dual-head coupling.
5. **Seed variance (`df=1` vs `df=2`)**:
   - `C11` `A2` spanned `0.92 pp` (`0.1292..0.1384`); 2 seeds (`29, 43`) give `t_{0.975,1} = 12.706`. Adding `seed=61` (`df=2`) drops `t_{0.975,2}` to `4.303`.

## 2. Five Code & Experimental Design Catches
1. **[P0] `stage3_train.py` patched `v8OBBLoss.__call__` instead of `v8OBBLoss.loss` (`stratified_neg`)**:
   - Upstream `E2ELoss.__call__` (`loss.py:1338-1344`) calls `self.one2one.loss(one2one, batch)`, NEVER `self.one2one(one2one, batch)`. Thus `patched_obb_call` never runs and `stratified_neg` crashes on Batch 1 with `RuntimeError: current_far_bg_mask was not populated`.
   - Fix in `stage3_accA_train.py`: patch `uloss.v8OBBLoss.loss`.
2. **[P0/P1] Warmup box `>758 px` `ValueError` & ~800 CPU-GPU syncs/batch in `sym_tanimoto_composite`**:
   - Linear `reg_max=1` `wh` heads can emit `>758 px` during warmup against `2x2` GTs (`4*sigma_fine = 1.48 px -> ceil > 512`), triggering `ValueError`, while exact `(nw, nh)` bucketing creates ~132 buckets/call on CPU.
   - Fix in `stage3_accA_train.py`: power-of-2 GPU bucketing `{1, 2, 4, 8, 16, 32, 64, 128}` via `torch.unique` (`<= 8` buckets, strictly finer than `4*sigma`, safe cap at `128` segments = `1024` GL nodes/axis).
3. **[P1] `split_yolo26_param_groups` misclassified `C2PSA` (`idx == 10`) into `neck`**:
   - `yolo26-obb.yaml:21-32` puts backbone at `0..10` (`SPPF=9`, `C2PSA=10`) and neck starting at `11`. Fix: `idx <= 10` in `split_yolo26_param_groups_v2`.
4. **[P1] `per_head_clip_grad_norm_` (`7.071`) clips `shared` even when `||g_o2o|| == 0`**:
   - When `||g_shared|| = 8.5`, `7.071` throttles backbone by `16.8%` even with zero `o2o` interference. Fix: `decouple_clip_grad_norm_keep10_` (`B_shared = 10.0`, `B_o2o = 10.0 / sqrt(2)`).
5. **[P1] `stage2_s17_diag.py` M2 initialized `E2ELoss` at Epoch-0 weights (`o2m=0.8, o2o=0.2`)**:
   - Without `23` `crit.update()` calls, M2 down-weighted `o2o/o2m` by `36x` relative to Epoch 24 (`o2m=0.1, o2o=0.9`), so Case-1 thresholds in `STAGE2_S17_DIAG.json` must be interpreted with this caveat alongside epoch-wise `stage3_diag.jsonl`.

## 3. Zero-Redundancy ~60 CU Plan for Account A (0% Overlap with Account T)
- **Invariant**: NEVER touch `stage3_train.py` or `q1_math_losses.py` while Account T runs `q1_core_multiseed_h2q_vfl.ipynb` (`C0, C1, H2Q, H2Q_VFL_true` on `seeds=[29, 43]`).
- **Tab 1 (`q1_accA_tab1_ablation_s61.ipynb`, ~29 CU, 13 runs x 24ep, ~14.5h on L4)**:
  - Block A1 (4 runs): `C0, C1, H2Q, H2Q_VFL_true` on `seed=61` (completes 3 seeds `[29, 43, 61]`).
  - Block A2 (9 runs): `H2Q_reg_only`, `H2Q_tal_only`, `H2Q_fine_only` across `seeds=[29, 43, 61]`.
- **Tab 2 (`q1_accA_tab2_mech_horizon.ipynb`, ~29.5 CU, 13 eq-units, ~14.5h on L4)**:
  - Reads & dumps `STAGE2_S17_DIAG.json`, selects `D* in {stratified_neg, head_clip}`.
  - Block B (9 runs x 24ep): `C0_{D*}`, `H2Q_{D*}`, `H2Q_cls_gain` across `seeds=[29, 43, 61]`.
  - Block C (2 runs x 48ep = 4 eq-units): `C0`, `H2Q` on `seed=29` (48-epoch horizon check).
- **No P2 stride-4 or 2nd dataset in 48h window** (P2 changes candidate density 4.05x without tested YAML; `SODA-A`/`xView` not staged and `DOTA-v1.5` shares scenes with `AI-TOD-R`).
