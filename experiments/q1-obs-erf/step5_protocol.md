# Pre-Registered Protocol: Step-5 T4 Paired Gate (`C0_Iso` vs `BoxLive_O2O`, `seed=42`)

**Status:** Locked prior to any Step-5 GPU execution (`rigor-gate` G0–G4).  
**Branch:** `exp/q1-obs-erf`  
**Parent Ledger Entry:** `C-27` (referencing `C-19`, `C-25`, `C-26`, and `CODEX_ASTRA_FULL_REPO_PIVOT_AUDIT.md`).

---

## 1. Hypothesis & Controlled Manipulation
- **Mechanism Question:** Across 30+ prior `Stage-2 -> Step-4B` ablations on `YOLO26n-OBB`, all `one2one` losses sat behind `[xi.detach() for xi in x]` (`M2 detach_checks: shared_norm = 0.0`), preventing `one2one` localization supervision from shaping shared `backbone`/`neck` features. Meanwhile, `Step-4B` showed that `C0_Iso` fails primarily through geometric localization near-misses (`31.2%` of preds `@0.05`) and inferior `AP75` / `AP_m` vs `one2many+NMS`.
- **Single Manipulated Factor:** During training forward only, `BoxLive_O2O` feeds live (non-detached) shared pyramid features `[P3, P4, P5]` **exclusively** to `one2one_cv2` (the `one2one` box tower), while preserving detached inputs (`x.detach()`) into `one2one_cv3` (classification) and `one2one_cv4` (angle).
- **Zero Inference Overhead Export:** At inference / export (`export_checkpoint_to_standard_obb26`), `BoxLiveOBB26` unwraps cleanly back into the stock `OBB26` head with identical parameter count, identical tensor shapes, and identical deployed inference graph (*"zero additional inference computation"*).
- **Nuisance Factors Held Equal Across Arms:**
  - `seed=42`, `epochs=24`, `imgsz=800`, `batch=16`, `amp=True`, `deterministic=True`
  - Shared `RECIPE_C11` (`SGD`, `lr0=0.01`, `momentum=0.937`, `weight_decay=0.0005`, `warmup_epochs=1.0`, `cos_lr=False`, `mosaic=0.0`, `fliplr=0.5`, `flipud=0.5`)
  - Shared COCO detection init (`yolo26n.pt` loaded into `yolo26n-obb.yaml`, verified via `backbone[0..10]` and pre-attach full-state SHA256)
  - Pinned `A2` (`16 px`) assigner candidate floor (`RotatedTaskAlignedAssigner.select_candidates_in_gts`)
  - Identical `E2ELoss(v8OBBLoss)` (`near_neg_weight=1.0`, identical decay schedule) and decoupled gradient clipping (`shared+o2m` clipped at `max_norm=10.0`, `o2o` clipped at `max_norm=10.0`)
  - Final epoch (`last.pt`, exported to ordinary `OBB26` for `BoxLive_O2O`), evaluated strictly on `AI-TOD-R woX val` (`exclude_stems = xview trainval | xview test`; **`test` is strictly untouched**).

---

## 2. Explicit Non-Claims & Scope Limits
1. A `seed=42` `PASS` on `AI-TOD-R woX val` does **NOT** establish `one2one_cv2`-only specificity over opening all 3 `one2one` towers (`FullLive_O2O` MUST be tested as a specificity control before any specificity claim).
2. A single-seed (`seed=42`) pilot does **NOT** establish training stability/generalization across seeds (`seeds 71, 103`), longer schedules (`48ep`), another dataset (`SODA-A`), or another detector family.
3. No venue band is claimed (`unassigned` per `C-19`), and `AI-TOD-R woX test` remains frozen/previously exposed and excluded from this gate. `SODA-A test` remains strictly locked.

---

## 3. Six Mandatory Red-Team Controls (Pre-Locked)

### Control 1 — Single-Execution Tower Routing (Zero Double-BN) & Export Parity
- Each head tower (`cv2`, `cv3`, `cv4`, `one2one_cv2`, `one2one_cv3`, `one2one_cv4`) executes **exactly once** per forward pass (`one2one_cv3` and `one2one_cv4` inputs wrapped with stateless `.detach()`, never re-calling `one2one_cv2` to overwrite `boxes`).
- Live `--smoke-cuda` preflight MUST assert before training:
  1. Matched-weight `C0_Iso` vs `BoxLive_O2O` forward outputs (`boxes`, `scores`, `angle`) and loss are identical pre-backward (`max_abs_diff == 0.0` in eval/matched state), and `num_batches_tracked` + tower call counts (`== 1`) are identical across all `BatchNorm2d` modules.
  2. `o2o` backward isolation:
     - `C0_Iso` (`o2o` full loss) -> `shared_grad_norm == 0.0`.
     - `BoxLive_O2O` (`o2o` `scores + angle` ONLY) -> `shared_grad_norm == 0.0` (proves zero leak via `cv3`/`cv4`).
     - `BoxLive_O2O` (`o2o` `boxes` ONLY) -> `shared_grad_norm > 0.0` (and equals `o2o` full-loss shared grads within `1e-6`).
     - `FullLive_O2O` (`o2o` `scores + angle` ONLY) -> `shared_grad_norm > 0.0` (counter-test proving probe detects live `cv3`/`cv4`).
  3. Standard `OBB26` unwrap/export parity (`last.pt` vs `last_standard_obb26.pt`) is bit-exact (`max_abs_diff == 0.0`) in both `e2e` (`nms=False`) and `nms` (`nms=None`).

### Control 2 — Full AMP, GradScaler, Clip, Skip, EMA & FPN Gradient Telemetry
- Per-epoch (`step5_diag.jsonl`) logs for BOTH arms:
  - `reg_max`, `use_dfl`, exact regression loss branch class, `o2m` / `o2o` loss weights (`start` & `end`), `criterion.updates`
  - Pre-clip norms (`mean`, `p95`, `max`), clip coefficients (`mean`), and clip fraction (`norm > 10.0`) independently for `shared+o2m` and `o2o`
  - `nonfinite_steps`, `nonfinite_shared_tensors`, `nonfinite_o2o_tensors`, `GradScaler` scale (`min`, `max`, `end`), optimizer `opt_step_calls` vs `opt_steps_taken` vs `opt_steps_skipped` (via PyTorch `optimizer.register_step_post_hook`), `ema_updates`, and `ema_updates_on_skipped`
  - Foreground (`fg_mask`) assignment counts and `target_scores` weight sums per FPN level (`P3`, `P4`, `P5`) for both `o2m` and `o2o`
- Matched-minibatch FPN gradient probe (`fpn_grad_probes.json`) at `epoch 0` (init), `epoch 12` (mid), and `epoch 24` (end) on a fixed 4-image train batch with frozen BN stats and exact state restoration (SHA256-verified): measures gradient norms (`P3`, `P4`, `P5`) and cosine similarities between `g_o2m` and `g_o2o_box` (`box_live`) vs `g_o2o_full` (`full_live`).

### Control 3 — Primary Utility & Geometric Mechanism Endpoints (`val woX`, `B=2000` Paired Scene-Clustered Bootstrap)
- **Primary Utility (`max_det=12000`, `e2e`):**
  - `Delta AP_vt >= +0.50 pp` with 95% paired scene-clustered bootstrap CI lower bound `ci_lo > 0.0 pp`.
  - `Delta AP >= +0.20 pp`.
- **Geometric Mechanism (`raw_vt_cov_75`):**
  - Locked definition: Fraction of valid evaluable `vt` GTs (`diff < 2`, official evaluator GT set, exact polygon `sqrt(area) < 8.0 px`, each GT counted once) that have `>= 1` raw decoded `one2one` predicted box across all `13,125` anchors **prior to** confidence thresholding, top-k truncation, or NMS (class-agnostic) with exact polygon `IoU >= 0.75`.
  - Threshold: `Delta raw_vt_cov_75 >= +2.0 pp` with 95% paired scene-clustered bootstrap CI lower bound `ci_lo > 0.0 pp`.
  - Post-filter `vt` coverages (`conf >= 0.001, max_det=12000` and `conf >= 0.05, max_det=12000`, both class-agnostic and class-matched) are logged separately and NEVER substituted for `raw_vt_cov_75`.

### Control 4 — Collateral Guardrails & Deploy Operating Point (`max_det=300`)
- All 5 collateral metrics MUST satisfy 95% paired scene-CI `ci_lo > -0.20 pp`:
  1. `e2e` (`max_det=12000`) `AP_t`
  2. `e2e` (`max_det=12000`) `AP_s`
  3. `e2e` (`max_det=12000`) `AP_m`
  4. `o2m+NMS` (`max_det=12000`) `AP`
  5. `o2m+NMS` (`max_det=12000`) `AP_vt`
- At deployment operating point `e2e` (`max_det=300`, `conf=0.001`):
  - `Delta AP_vt` 95% scene-CI `ci_lo > 0.0 pp`
  - Point `Delta AP >= 0.0 pp`.
- Full CIs, number of parent scenes with `vt`, total `vt` GT count, and `n_boot=2000` (`seed=2026`) MUST be reported. Wide CIs fail the continuation gate rather than proving harm.

### Control 5 — Relative Latency Gate (`A/B/B/A` Symmetric T4 Timing) & Graph Parity
- Same `Tesla T4`, batch=1, real `val woX` images, same warmup (`15`) & timed (`60`) per pass in `A/B/B/A` order; report `mean_ms`, `p50_ms`, `p95_ms`, and `pure_device_forward_ms`:
  - `p95_pipeline(BoxLive_std) / p95_pipeline(C0_Iso) <= 1.05` at `max_det=300` (`e2e`).
  - `mean_pipeline(BoxLive_std) / mean_pipeline(C0_Iso) <= 1.02` at `max_det=12000` (`e2e`).
  - Identical `n_params` and standard `OBB26` head class after export.

### Control 6 — Hard `5.5h` (`19,800s`) T4 Fence & Downstream Routing
- Live `--smoke-cuda` projects total session runtime; aborts before training if projection `> 19,800s`.
- Predictions and per-image caches (`eval_caches/`) are saved immediately so bootstrap/audits can always resume on CPU if needed.
- Missing arm, failed preflight/parity, or incomplete required endpoints => **`INCONCLUSIVE`** (never `PASS`).
- **Decision Tree:**
  - **`PASS_GO_FULLLIVE_AND_MULTISEED`**: Proceed next to `FullLive_O2O` specificity control (`seed=42`) -> fresh seeds (`71, 103`, `48ep`) -> `SODA-A` -> 2nd detector family.
  - **`KILL_BOXLIVE_SHIFT_TO_SECOND_FAMILY_AND_SODA`**: Stop searching for additional YOLO head/loss fixes; pivot Track C to comparative & mechanistic study on `SODA-A` + a 2nd detector family.
