# Codex Astra Independent Audit of Step-4A (seed=29, Tesla T4)

- Model: `gpt-6-astra` (`codex-cli 0.164.0`, `model_reasoning_effort=high`, `read-only`)
- Date: `2026-12-12`

## 1. Independent Audit of `Step-4A` (`seed=29`, `T4`) & Trajectory (`2B -> 3A -> 3B -> 4A`)

**Step-4A fails its declared gate. Do not launch seeds 42 and 71 unchanged.** OGC produces a small overall AP improvement and a larger AP75 improvement, but no improvement in either tiny-object bin, while its measured inference latency increases substantially.

This was a read-only audit. I read the required files, recomputed the supplied Step-4A arithmetic, checked source hashes, and exercised the notebook’s audit function independently. I did not run CUDA inference, inspect the actual Step-4A checkpoints, or independently reproduce their predictions.

**Evidence notation:** **OBSERVED** means recorded in inspected code/artifacts; **DERIVED** means calculated from them; **PROPOSED** identifies future experimental choices; **NOT CHECKED** identifies missing verification. Recorded measurements are not independently reproduced measurements.

**Step-4A numerical reconciliation**

All AP values below are percentages. Source: the supplied verbatim Step-4A JSON; percentage conversion is **DERIVED**.

| Arm / output | AP | AP50 | AP75 | AP_vt | AP_t | AP_s | AP_m |
|---|---:|---:|---:|---:|---:|---:|---:|
| C0_Iso / e2e | 13.9842 | 41.1514 | 5.8882 | 5.7154 | 14.1331 | 20.0224 | 31.7314 |
| C0_Iso / nms | 14.2090 | 40.4220 | 6.6352 | 4.8714 | 13.8312 | 19.7862 | 35.5817 |
| C0_ScaleNS_Iso / e2e | 13.9625 | 40.5054 | 5.7412 | 5.7565 | 13.8951 | 19.9050 | 32.5783 |
| C0_ScaleNS_Iso / nms | 14.2216 | 40.4474 | 6.6453 | 4.8714 | 13.8496 | 19.7862 | 35.5817 |
| OGC_ScaleNS_Iso / e2e | 14.1171 | 41.1650 | 6.3735 | 5.6543 | 13.8518 | 20.1342 | 32.7162 |
| OGC_ScaleNS_Iso / nms | 14.2216 | 40.4474 | 6.6453 | 4.8714 | 13.8496 | 19.7862 | 35.5817 |

Every supplied paired delta and both reported e2e-minus-nms deltas reproduce at the stated rounding precision.

| Comparison, e2e | ΔAP, pp | ΔAP75, pp | ΔAP_vt, pp | ΔAP_t, pp |
|---|---:|---:|---:|---:|
| OGC+ScaleNS − C0_Iso | +0.1329 | +0.4853 | −0.0611 | −0.2812 |
| OGC+ScaleNS − C0+ScaleNS | +0.1546 | +0.6324 | −0.1022 | −0.0433 |
| C0+ScaleNS − C0_Iso | −0.0217 | −0.1471 | +0.0411 | −0.2380 |

**Implementation and experimental findings**

1. **High severity: “bit-exact trunk” is not actually tested.**

   The notebook compares an initialization hash and two aggregate NMS metrics. The hash covers **parameters of backbone layers 0–10**, not the complete shared trunk, neck, one-to-many head, BatchNorm buffers, optimizer state, or final EMA state. See [hash implementation](../../../scripts/q1_obs_erf/stage4_step2_train.py#L147) and [notebook audit](../../../notebooks/q1_step4a_t4_paired_multiseed.ipynb#L157).

   **DERIVED:** the NMS AP difference is `0.00012535466976135168`, or **0.0125355 pp**, exceeding the declared absolute-AP tolerance of `1e-9`. The gate therefore fails correctly.

   However, that failure establishes **metric non-parity**, not its cause. Conversely, identical AP would not establish identical weights. The matching NMS metrics for ScaleNS and OGC+ScaleNS are encouraging negative-control evidence, but do not certify state equality.

2. **High severity: `iso_trunk` removes some coupling, but leaves shared AMP step decisions.**

   The implementation preserves Torch RNG around architecture attachment and cost measurement, and clips shared versus one-to-one parameters separately. Those are meaningful controls. Nevertheless, [the optimizer step](../../../scripts/q1_obs_erf/stage4_step2_train.py#L1369) still uses **one optimizer and one scaler**.

   An overflow attributable to either parameter group can therefore affect whether the shared optimizer updates. Different scaler histories can also change subsequent numerical trajectories. This is a remaining mechanism, **not proof that it caused the observed AP mismatch**.

   The supplied first-epoch `NaN`/`Infinity` diagnostics make this worth investigating. They do not establish corrupted checkpoints: scaler handling may have skipped unsafe updates. The necessary overflow, scaler-history and skipped-step records are absent.

   Also, `clip_grad_norm_` returns the norm **before clipping**. Large later `mean_clip_*` values do not mean the clipping limit was violated.

3. **High severity: the smoke test does not reproduce the risky AMP training path.**

   [The smoke test](../../../scripts/q1_obs_erf/stage4_step2_train.py#L900) uses autocast, ordinary backward and an SGD step, rather than the production scaled backward/unscale/step sequence. It therefore cannot validate production scaler behavior.

   The clipping self-test demonstrates invariance for supplied finite gradients; it does not establish invariance under overflow or across a complete training trajectory.

4. **High severity: the notebook reports the gate but does not enforce it.**

   The notebook computes `g5_gate_pass`, prints it and disconnects. Changing `ACTIVE_SEED` can start the next seed without a programmatic check that the preceding gate passed.

   Further problems in [the resume and aggregation code](../../../notebooks/q1_step4a_t4_paired_multiseed.ipynb#L136):

   - Resume checks the two script hashes, checkpoint hash and GPU name, but not the complete dependency/data/evaluator protocol.
   - Cached runs can come from different sessions sharing the same GPU model name.
   - Cross-seed summaries include completed triplets even if their parity gate failed.
   - The audit function itself does not require valid non-null hashes, completion flags or a T4 device.

   **OBSERVED verifier probe:** calling the extracted audit function with matching NMS metrics, a common non-T4 GPU name, missing initialization hashes and incomplete flags still produced a passing gate. The outer hardware guard protects the normal execution path, but the audit is not a self-contained validator.

5. **High severity: the latency numbers are valid synchronized wall-clock observations, but not a matched accuracy–speed benchmark.**

   [The benchmark](../../../scripts/q1_obs_erf/stage4_step2_train.py#L658) synchronizes CUDA before and after each timed prediction. Thus this is **not** the usual asynchronous-timing mistake.

   It times the full `predict()` call on preloaded images, including preprocessing, transfer, model execution and postprocessing. It is not isolated CUDA kernel time. It also leaves detection cap, NMS threshold and precision implicit instead of explicitly sharing the accuracy evaluator’s configuration.

   The training recipe contains `max_det=300`; the older diagnostic branch probe explicitly uses `max_det=12000`. The actual Step-4A evaluator configuration is **NOT CHECKED**, because `c11_pipeline.py` is staged externally and is absent from this repository. Accuracy and latency must be measured under the same declared operating point.

6. **Moderate severity: source provenance matches, but elapsed-time provenance is incomplete.**

   **OBSERVED:** after normalizing CRLF to LF, the local trainer and module hashes match the supplied `c7777f9a…` and `40f1017c…` hashes exactly. The Windows byte-hash differences are line-ending differences, not evidence of different code.

   **DERIVED:** recorded training times sum to **19,985.2 seconds = 5.5514 hours**, while summary elapsed time is **13,697.7 seconds = 3.8049 hours**. The latter cannot represent all three sequential training runs.

   The notebook starts its timer after loading cached completions. Its behavior therefore explains how this discrepancy can arise. The elapsed time is also compatible with reusing the baseline and running the other arms during the final invocation. **Same-session execution of the complete triplet is not established.**

7. **Moderate severity: several diagnostic fields are easy to misinterpret.**

   `C0_Iso` bypasses the custom loss path and therefore its custom positive-count logger; its null positive counts do **not** mean it received no positives. See [loss dispatch](../../../scripts/q1_obs_erf/stage4_step2_train.py#L326).

   Router and split-loss fields are inapplicable to these arms. The non-finite epoch summaries are emitted through default `json.dumps`, allowing non-standard JSON numeric tokens.

   The zero validation columns in the selected early CSV rows are consistent with `val=False`. They are not measured zero AP. The final CSV AP is a separate validation result and must not be substituted for the supplied official-evaluator AP. Identical rounded CSV metrics are not proof of identical models.

**Trajectory reconciliation**

| Stage | Verified observation | Defensible interpretation |
|---|---|---|
| [2B](../../../experiments/q1-obs-erf/step2b_results/STEP2B_GATE_SUMMARY.json) | Standard augmentation changes AP by −2.0221 pp. Higher resolution changes AP by +0.9463 pp but AP_vt by −0.6149 pp. | These particular short-run recipes do not improve very-tiny detection. They do not establish that augmentation or resolution is generally harmful. Higher resolution also changes batch size. |
| [3A](../../../experiments/q1-obs-erf/step3a_results/STEP3A_OGC_SUMMARY.json) | The arithmetic factorial interaction is +0.6620 pp AP; OGC+NearSoft reaches 14.2115% AP. NMS outputs change between interventions intended for o2o. | An exploratory interaction, not an isolated causal synergy. The reference C0 comes from 2B, with different code hashes and unresolved shared-training effects. |
| [3B](../../../experiments/q1-obs-erf/step3b_results/STEP3B_SCOGC_SUMMARY.json) | ScaleNS versus fixed NearSoft changes AP by −0.0084 pp and AP_vt by +0.0696 pp within the first pair. SCOGC versus its paired control changes AP by −0.1221 pp and AP_vt by −0.4135 pp. | Dropping SCOGC is sensible budget management. Neither comparison establishes a universal result about scale conditioning or symmetry. |
| 4A, supplied artifacts | OGC+ScaleNS improves AP by +0.1329 pp versus C0_Iso, with negative AP_vt and AP_t differences. | The practical effect is considerably narrower than the earlier combined-method narrative. |

The older diagnostics also remain relevant. [DIAG_V2](../../../experiments/q1-obs-erf/stage2_results/STAGE2_S17_DIAG_V2.json) is explicitly incomplete: M1 fails, M2 errors, M3 times out, M4 errors, and M5 passes. Its `all_arms_parity_pass=true` accompanies an **empty checked-arm list**.

I also checked the later [DIAG_V3](../../../experiments/q1-obs-erf/step2a_results/STAGE2_S17_DIAG_V3.json): GT accounting is reconciled, but the overall decision remains blocked; M2 fails, M3 times out and M4 fails. These are not completed mechanistic validation gates. The archived [Codex Astra audit](../../../experiments/q1-obs-erf/stage2_results/CODEX_ASTRA_STAGE2_S17_AUDIT.md) correctly warned about optimizer coupling and overinterpreting aggregate metrics.

**Exact impact on the claims ledger**

Append a new revision of [C-24](../../../notes/claims-ledger.md#L37); do not rewrite historical rows. Its substance should be:

1. Step-4A seed 29 is exploratory and fails the declared parity gate; expansion is suspended.
2. Replace “bit-exact identical shared trunk” with “matching reported NMS metrics; final shared-state equality unverified.”
3. Replace “GPU drift” as a diagnosed cause with “cross-session discrepancy with unresolved causes.” The recorded **+0.2630 pp** NMS shift is real; hardware causation is not isolated.
4. Describe “Iso restores AP_vt” as a cross-run association, not an isolated intervention result.
5. Record the T4 latency penalty alongside parameter/FLOP estimates.
6. Preserve “novelty not established” and “no venue band assigned.”
7. Correct the historical test-holdout description discussed next.

No ledger changes were made during this audit.

## 2. Brutally Honest Q1 Publishability Assessment

**I would recommend rejection if the present evidence were submitted as a validated, efficient tiny-OBB method to the named venues.** That judgment concerns the current claims and evidence; it does not prove that the research direction cannot become publishable. CVPR is a conference, so journal-quartile terminology does not apply to it directly.

The strongest reviewer objections would be:

1. **The claimed target benefit is missing.** Against the proper T4 baseline, the combined method improves overall AP slightly while lowering both AP_vt and AP_t. AP75 improvement is worth investigating, but does not establish improved tiny-object localization: it is an aggregate metric across sizes and is affected by ranking.

2. **The experimental control is not yet reliable enough for causal claims.** Initialization hashes and aggregate metric parity do not certify identical shared training. Shared scaler behavior, incomplete diagnostics and external evaluator provenance remain unresolved.

3. **There is no independent confirmation of the selected method.** Repeated development on seed 29 and the same validation set creates selection effects. A T4 rerun of that seed is useful reproducibility evidence, not an independent statistical confirmation. Step-4A contains no seed uncertainty or scene-clustered confidence interval.

4. **The efficiency argument is contradicted by the measured implementation.** Small parameter and estimated-FLOP increments coexist with substantially higher measured latency. A reviewer will evaluate the actual accuracy–latency trade-off.

5. **Novelty and component necessity remain unestablished.** OGC combines self-geometry scoring, geometry-weighted neighbor competition, learned residuals and negative-loss weighting. The present experiments do not identify which component is necessary. The `DeFCN_3DMF` implementation is explicitly a **DeFCN-style adaptation**, not evidence that a fully reproduced published system loses this comparison. Closest-method full reads and faithful controls remain necessary.

6. **Generality and benchmark comparability are insufficient.** The present result is on the woX validation protocol and one detector family. SODA-A staging is not cross-dataset validation. Adding xView to AI-TOD-R would broaden that benchmark, but would not by itself create an independent second dataset.

7. **The “untouched test” claim conflicts with the repository history.** [C-20](../../../notes/claims-ledger.md#L33), the project README and the [review-loop correction](../../../notes/10-q1-step2/q1-review-loop-2026-12-05/README.md#L22) record earlier C11/C11x test evaluation. Keep the split frozen now, but describe it as **previously evaluated and currently frozen**, not historically untouched. New seeds do not restore dataset blindness.

A further correction is essential: the historical observation of no detected AP_vt improvement with a longer schedule is not proof of a stride-imposed ceiling. The repository itself later narrowed that claim. Likewise, counterfactual geometry oracles demonstrate potential headroom, not attainable performance or a unique causal decomposition.

There is no universal dataset count or module requirement that guarantees Q1 acceptance. The missing elements are a defensible contribution, valid controls, useful effects and evidence matching the breadth of the claims.

## 3. Mechanistic Root-Cause Diagnosis

**What `e2e` versus `nms` actually compares**

The archived runtime branch checks identify `e2e` as **one-to-one prediction with e2e postprocessing**, and `nms` as **one-to-many prediction with NMS**. The current wrapper similarly selects the active branch through `end2end`; see [wrapper forward](../../../scripts/q1_obs_erf/q1_step2_modules.py#L968).

Therefore, these columns do **not** isolate the effect of applying NMS to the same boxes and scores. Step-4A-specific runtime branch verification remains **NOT CHECKED**.

The complete within-checkpoint differences are:

| e2e − nms, pp | AP | AP50 | AP75 | AP_vt | AP_t | AP_s | AP_m |
|---|---:|---:|---:|---:|---:|---:|---:|
| C0_Iso | −0.2248 | +0.7294 | −0.7470 | +0.8440 | +0.3019 | +0.2363 | −3.8504 |
| C0_ScaleNS_Iso | −0.2591 | +0.0580 | −0.9041 | +0.8851 | +0.0455 | +0.1188 | −3.0034 |
| OGC_ScaleNS_Iso | −0.1045 | +0.7176 | −0.2717 | +0.7829 | +0.0022 | +0.3480 | −2.8655 |

**DERIVED from the supplied JSON.**

The pattern is coherent: e2e performs better on very-tiny objects, yet remains worse on overall AP, AP75 and medium objects. OGC reduces the aggregate AP/AP75 deficit but does not produce a tiny-bin gain against the e2e controls.

The archived same-pool diagnostic offers a useful counterexample to “NMS will fix e2e”: in DIAG_V2, C0 `o2o_raw` AP is **13.8908%**, whereas `o2o_nms` is **13.6394%**. That diagnostic has protocol limitations, but it directly cautions against identifying duplicates as the sole bottleneck.

**Separate roles of the interventions**

- **`iso_trunk`: an experimental-control change.** It protects RNG state during module attachment and separates gradient clipping. It is not a new visual representation and does not add spatial information. It does not fully isolate optimizer step decisions.

- **ScaleNS: a training-only classification-loss change.** For selected target-zero entries of the GT class, it halves BCE weight inside a size-dependent neighborhood. For dimensions below the assignment floor, neighborhood dimensions use `clamp(2 × dimension, 8, 16)`; larger dimensions remain unchanged. The assignment floor itself remains fixed. See [ScaleNS implementation](../../../scripts/q1_obs_erf/stage4_step2_train.py#L397). It changes pressure on nearby negative logits; it does not directly sharpen coordinates. Its current isolated point estimate is essentially neutral for overall AP and negative for AP_t.

- **OGC: a score correction using detached predicted geometry.** It decodes boxes, gathers spatial/cross-scale neighbors, weights interactions by ProbIoU, and combines suppression with learned residuals. The implemented score update is `z_ref = z − alpha*M_dom + delta_comp + delta_geom` **[cited: repository code]**. See [OGC refinement](../../../scripts/q1_obs_erf/q1_step2_modules.py#L1123).

  OGC directly changes scores, not output box coordinates. During training, changed scores can subsequently affect assignment and regression targets, so eventual box changes remain possible. AP75 gains alone cannot distinguish better ranking from better regression.

The ordinary OGC self-descriptor is OBB-representation-swap invariant, but directional: it includes signed offsets and orientation components. C-24’s correction from “D4-invariant” is appropriate. The separate SCOGC descriptor’s symmetry property does not make the entire detector rotation-equivariant.

**What is known about latency**

| T4 e2e timing | Mean, ms | Median, ms | p95, ms |
|---|---:|---:|---:|
| C0_Iso | 17.108 | 16.669 | 22.000 |
| C0_ScaleNS_Iso | 16.143 | 15.021 | 23.360 |
| OGC_ScaleNS_Iso | 23.702 | 23.094 | 26.269 |

**DERIVED:** OGC is **38.54%** slower than C0_Iso and **46.83%** slower than C0_ScaleNS_Iso in the recorded benchmark. Against the latter, the increment is **7.559 ms**, despite only **330 additional parameters** and **0.2196% additional reported GFLOPs**.

There are concrete implementation reasons to investigate:

1. Geometry decoding, covariance calculations, trigonometric operations and small learned blocks explicitly execute in FP32.
2. Neighbor construction creates and combines padded, interpolated, gathered and stacked tensors.
3. The refinement performs many small operations across pyramid levels.
4. Reading CUDA stride tensors with `.item()` introduces synchronization points.
5. The wrapper executes every branch still present; actual deployed branch pruning should be verified with hooks.

These are **observed code mechanisms**, not a measured attribution of the latency increase. Kernel-level timing, memory traffic, fusion status and clock behavior are **NOT CHECKED**.

The NMS timings also show substantial variation between baseline runs. Since ScaleNS has no inference-time component, its apparent timing advantage should not be credited to the loss. Its near-identical NMS timing to OGC+ScaleNS is consistent with OGC belonging to the other output branch, but does not replace deployment-path inspection.

**The exact root cause of the tiny-bin regressions is not identifiable from these aggregates.** Plausible explanations include harmful suppression of nearby distinct objects, inadequate geometry-quality ranking, changed assignment dynamics and evaluator sensitivity. Fixed-pool interventions and per-GT error transitions are needed to discriminate among them.

## 4. Go / No-Go Verdict on Scaling `Step-4A` to `seeds 42, 71`

**NO-GO for the unchanged Step-4A batch.**

The original gate’s individual conditions are important:

| Declared condition | Recomputed result | Verdict |
|---|---:|---|
| Matching initialization-hash field | Matching | Pass, limited coverage |
| NMS AP spread below `1e-9` | `0.0001253547` | **Fail** |
| OGC AP greater than C0_Iso | +0.1329 pp | Pass |
| OGC AP at least C0_ScaleNS_Iso | +0.1546 pp | Pass |
| OGC AP_vt no more than 0.2 pp below C0_Iso | −0.0611 pp | Pass |

Thus **parity is the reason the existing gate fails**. The tiny-bin regressions and latency penalty are additional reasons not to spend more budget on the unchanged design; they were not all explicit failure conditions in that gate.

Do not retroactively loosen the parity threshold to make this batch pass. First determine whether the discrepancy originates in model state, resumed-session provenance, prediction determinism, postprocessing or evaluation.

**DERIVED budget consequence:** repeating the recorded three-arm training cost for both remaining seeds requires approximately **11.103 T4 training hours**, before evaluation, staging and smoke tests. A complete three-arm seed already requires **5.551 training hours**, slightly exceeding the nominal session allowance before overhead.

This verdict does not establish that the population-average OGC effect is zero. It establishes that the current batch is an inefficient way to resolve the remaining scientific and implementation questions.

## 5. Best Next Research Direction Under Strict `T4`-Only Budget

**Primary recommendation: test whether inexpensive per-box geometry scoring can retain useful localization-quality ranking without dense neighbor competition or ScaleNS.**

Treat this as a falsifiable research path, not a validated method or novelty claim. It follows the observed AP75 signal while directly testing whether the expensive competition mechanism is necessary.

| Direction | Evidence and budget assessment | Decision |
|---|---|---|
| Continue full OGC+ScaleNS confirmation | Failed control gate, negative tiny-bin point estimates, substantial measured latency overhead | Stop unchanged |
| Extend every arm’s training horizon | Historical longer schedules improve some aggregate metrics; very-tiny benefit remains uncertain | Later robustness check |
| Higher resolution / dense or routed P2 | Higher-resolution control loses AP_vt; earlier structural pilots have unresolved controls and cost | Do not reopen now |
| Revive H2Q, blanket negative reweighting or angle-only changes | Historical replication and audit results do not support an immediate return | Low priority |
| Separate self-geometry scoring from neighbor competition | Existing implementation permits cheap fixed-checkpoint interventions and a small controlled follow-up | **Primary path** |

The historical multi-run evidence supporting these comparisons is recorded in the [35-run audit](../../../experiments/q1-obs-erf/stage3_results/STAGE3_35RUN_AUDIT_AND_STEP2_PLAN.md). Its causal “law” language should not be inherited uncritically.

**Decision 1 — Run a bounded, no-training T4 gate first.**

**PROPOSED:** reserve at most **0.5 T4 GPU-hour** for checkpoint provenance, repeatability and component ablations. This is a spending ceiling, not a measured runtime prediction.

Use the existing OGC checkpoint with four inference conditions:

| Condition | Active score correction |
|---|---|
| Full OGC | Existing complete correction |
| Geometry-only | `delta_geom` only |
| Competition-only | Suppression plus `delta_comp` |
| Bypass | Original o2o logits |

Keep boxes, images, preprocessing, precision, candidate identities and evaluator settings fixed. These interventions identify inference dependence within a trained model; they do not replace retraining ablations.

Before interpreting results:

- Verify actual checkpoints, dependency/data manifests and complete shared/EMA state, including buffers.
- Reproduce recorded metrics within the existing diagnostic tolerance of **`1e-4` absolute AP**. Investigate failures rather than widening the threshold.
- Confirm branch selection and preserve all raw anchor/class identities.
- Compare the same o2o pool with and without NMS, separately from o2m.
- Benchmark the same accuracy configuration, using alternating model order and separate full-pipeline versus device execution measurements.
- Check that an unchanged-score/self-swap control is exactly identical.

**PROPOSED continuation rule:** geometry-only must improve fixed-pool AP over bypass by at least **0.20 pp**, avoid an AP_vt reduction, and satisfy a **10% latency-overhead ceiling** against the matching baseline operating point. These are new resource-allocation thresholds, not established results or Q1 acceptance criteria.

If that gate fails, stop this path. Do not proceed directly to another multi-seed module search.

**Decision 2 — If the replay gate passes, run one fresh paired training experiment.**

| Item | Exact proposed specification |
|---|---|
| GPU | Tesla T4 only |
| Seed | 42 |
| Arms | Audited `C0_Iso`; new `GeomOnly_Iso` |
| Horizon | 24 epochs |
| Input / batch | 800 / 16 |
| Dataset | Existing AI-TOD-R woX train; existing validation protocol only |
| Shared recipe | Same initialization, assignment, augmentations, optimizer schedule and original BCE |
| ScaleNS | Disabled in both arms |
| Candidate change | Zero-initialized self-geometry score residual; no neighbor gathering, competition MLP or suppression coefficient |
| Primary endpoint | e2e AP_vt |
| Secondary endpoints | AP, AP75, AP_t, per-GT transitions and matched T4 latency |

The existing self-geometry MLP contains **248 parameters**, **DERIVED** from its inspected layer dimensions. That is an implementation-size estimate, not a speed claim.

Minimal proposed changes belong only in new experimental code or the non-frozen Step-2 files:

1. Expose the geometry-only variant and remove neighbor work from its forward path.
2. Use explicit, identical evaluation and timing arguments.
3. Add full shared-state comparisons and scaler/overflow/optimizer-step logging.
4. Make failed gates stop execution and exclude invalid runs from aggregation.
5. Smoke the real production training loop, including scaled backward and accumulation.

If shared optimizer/scaler behavior prevents matched shared updates, repair that isolation first—potentially with independent branch update machinery—and rerun the control. Do not assume per-group clipping is sufficient.

The frozen Stage-3 files and `main` remain outside this change proposal.

**PROPOSED training pass criteria, all required:**

- ΔAP_vt **≥ +0.50 pp**.
- ΔAP **≥ +0.20 pp**.
- ΔAP75 and ΔAP_t each **≥ −0.20 pp**.
- A paired scene-clustered confidence interval for the primary validation contrast excludes zero, explicitly interpreted as conditional on this training seed.
- Mean and p95 matched inference latency each **≤ 1.10× baseline**.
- State/provenance controls pass; all numerical skips are recorded and explained.

Use these as a budget screen. One successful seed still does not establish generalization or seed robustness.

**DERIVED planning estimate:** the supplied baseline and full-OGC arm durations bracket roughly **1.81–1.90 hours per arm**. Using that bracket as an unverified proxy, the paired training costs **3.62–3.81 hours**. With bounded diagnostics and evaluation overhead, plan approximately **4.3–4.5 T4 hours**, with a hard session ceiling of **5.5 hours**. Geometry-only runtime remains **NOT CHECKED**.

**Decision 3 — Release additional training budget only after that gate.**

If the fresh pair passes, preregister the unchanged primary contrast on seed 71 and another unused seed. Report individual paired effects, seed variation and scene uncertainty separately. Keep all attempted arms visible.

A longer-horizon baseline/method comparison is then necessary to determine whether the gain survives stronger convergence. Schedule its arms across sessions so the T4 limit is respected; do not compare a newly trained candidate against an unmatched historical baseline.

**Decision 4 — Gate SODA-A preparation separately from SODA-A training.**

The inspected [manifest](../../../experiments/q1-obs-erf/soda_a_manifest.json) records archive sizes, hashes and completion. I did not rehash the archives themselves.

CPU preparation can proceed before another GPU run. Require verified class mapping, polygon/OBB conventions, representation-loss accounting, ignore handling, image dimensions, parent-scene split integrity and overlap checks with AI-TOD-R. Preserve the official evaluation geometry; do not silently replace arbitrary polygons with fitted rectangles without quantifying the change.

Release SODA-A training only after the AI-TOD-R fresh-seed gates pass. Train the same locked baseline/candidate pair with the same method hyperparameters. Estimate its T4 cost from a short throughput smoke: archive size does not determine training time.

**Decision 5 — Keep test evaluation locked and describe its history honestly.**

Do not run new test scoring until:

- the implementation and evaluator audits pass;
- the method and primary endpoints are frozen;
- fresh-seed validation supports the effect;
- the horizon check and SODA-A validation support the intended claims;
- closest-prior reading and benchmark comparability are adequate.

Then evaluate a predeclared final checkpoint set once, without returning to method selection from those results. Report AI-TOD-R test as previously exposed in the project’s history. A genuinely unexposed external holdout is needed for a stronger independent-confirmation claim.

The immediate objective is a trustworthy, inexpensive result that distinguishes useful geometry scoring from costly neighbor competition. A Q1 claim must wait for that mechanism, its practical benefit and its generality to survive these tests.