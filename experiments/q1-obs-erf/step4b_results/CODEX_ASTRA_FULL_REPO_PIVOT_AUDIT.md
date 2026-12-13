# Codex Astra 2-Round Full-Repo Strategic Audit & Adversarial Red-Team Review

- **Round 1 (Full 7-Phase Audit & Pivot Strategy)**: `gpt-6-astra` (`codex-cli 0.164.0`, `model_reasoning_effort=high`, `read-only`, base commit `9cf9747`, `2026-12-13`)
- **Round 2 (Adversarial Red-Team Stress-Test)**: `gpt-6.2-astra` (`codex-cli 0.164.0`, `model_reasoning_effort=high`, `read-only`, `2026-12-13`)

---

# Part I — Round 1 Full-Repo Strategic Audit (`gpt-6-astra`)

## 1. Brutally Honest Q1 Trajectory Verdict

**No—as currently pursued. Conditional yes after a substantive pivot.** The repository supports a useful investigation of tiny-object detection failures. It does **not** yet support a competitive Q1 method paper, a general localization law, or a validated efficient fix.

**My recommendation:** make **Track C—an empirical/mechanistic study with a lightweight verified fix—the primary path**, and permit one bounded test of localization supervision reaching shared features. Stop searching for another score-refinement module.

| Assessment | Evidence | Editorial implication |
|---|---|---|
| The latest method has failed its continuation gate. | [OBSERVED] `experiments/q1-obs-erf/step4b_results/STEP4B_REPLAY_SUMMARY.json`, `decision1_gate.decision1_pass=false`. | OGC and its component variants cannot anchor the paper. |
| There is a reproducible candidate-floor effect, but its novelty and interpretation are limited. | [OBSERVED] `experiments/2026-11-07-c11x-seeds1to5/p1_verdict.json`, `verdict`, `r0_match`, `descriptive_seeds_1to5.pooled_allowed`; `notes/claims-ledger.md`, C-20/C-21. | Useful evidence; insufficient as a new Q1 method. |
| Several purported mechanisms were stated more strongly than the experiments support. | [OBSERVED] `notes/10-q1-step2/q1-review-loop-2026-12-05/README.md:8`, `:9`, `:19`, `:21`. | “Laws” and “ceilings” need narrower wording and causal tests. |
| Generality remains untested. | [OBSERVED] `experiments/q1-obs-erf/soda_a_manifest.json`, `complete`; `notes/claims-ledger.md`, C-26. Archives are staged; cross-dataset detector results are absent from the inspected evidence. | Dataset availability is not validation. |
| The experimental history is valuable, but highly adaptive. | [OBSERVED] `experiments/q1-obs-erf/MASTER_EVIDENCE_INDEX.md`, §§1–2. | Numerous failed interventions strengthen the audit trail, not automatically the contribution. |

[DERIVED—editorial judgment] The project has become trapped in a **restricted intervention space**: repeatedly changing assignment geometry, loss weighting, or detached one-to-one scores while treating that search as progress toward a journal contribution. This is evidence of a research-strategy problem, not proof of a mathematical local optimum.

I inspected the requested primary artifacts across phases **0–6**, relevant implementation, governance, and the historical manuscript review. The checkout remained clean at `9cf9747`; no files were changed. Here, `[OBSERVED]` means recorded in inspected artifacts; `[DERIVED]` means recomputed arithmetic or explicitly identified interpretation. I did not rerun GPU predictions or inspect the externally stored checkpoints. Current journal policies, quartile classifications, and external full texts are `[NOT_CHECKED]`; the acceptance assessments below are qualitative editorial judgments, not probabilities.

## 2. Global 7-Phase Synthesis & Problem-Framing Diagnosis

### What survives across the complete history

| Phase | Supported finding | What does not follow |
|---|---|---|
| **0. Governance and prior art** | [OBSERVED] C-19 rejects coverage-as-optimality, deterministic method-tier-to-quartile mappings, and unsupported causal attribution. C-22 changes the *target* to Q1; C-26 still records novelty as unestablished. Sources: `notes/claims-ledger.md:32`, `:35`, `:39`. | A Q1 target does not upgrade the evidence. |
| **1. C11/C11x** | [OBSERVED] A2–A0 very-tiny gains repeat on the later seeds; candidate-starved GT benefits more in the descriptive recall analysis. Sources: `experiments/2026-11-07-c11x-seeds1to5/summary.json`, `p1` and `e2e_score0.05`; `mechanism/mech_e2e_score0.05.json`, `M1_A2-A0_starved_vs_not`. | This does not establish an optimal floor, independent confirmation, or a unique causal explanation. R0 failed; pooling was explicitly disallowed. |
| **2. S0/S1/Round-1** | [OBSERVED] Geometry replacement and GT-informed reranking expose substantial headroom. S1’s recorded verdict is `KILL_CALIBRATION_ONLY_INVESTIGATE_LOCALIZATION`. Sources: `experiments/q1-obs-erf/s0_results/S0_PART2.json`, `runs`; `experiments/q1-obs-erf/s1_results/S1_O2O_REPLAY_DIAG.json`, `gates.erf_vs_baseline_gate`. | Oracle improvements are not learnable gains. S0 parity failed, and Round-1’s diagnostic pool had restrictions documented in its audit. |
| **3. Stage-2/3 and longer horizon** | [OBSERVED] The tested loss/reweighting variants do not establish a reliable improvement over C0. Longer training improves aggregate accuracy, with no detected very-tiny improvement. Source: `experiments/q1-obs-erf/stage3_results/STAGE3_35RUN_AUDIT_AND_STEP2_PLAN.md:35`, `:48`. | This does not prove that localization losses cannot help or that stride imposes an irreducible ceiling. |
| **4. Step-2A/2B** | [OBSERVED] The tested P2/routing pilots failed their practical objective; the specific augmentation and higher-resolution recipes did not improve very-tiny AP. Sources: `experiments/q1-obs-erf/step2a_results/STEP2A_PILOT_SUMMARY_1.json`, `runs`; `experiments/q1-obs-erf/step2b_results/STEP2B_GATE_SUMMARY.json`, `runs`. | These are not controlled falsifications of representation learning or native-resolution information generally. The higher-resolution arm also changes batch size. |
| **5. Step-3A/3B** | [OBSERVED] Early combined-method improvements coexist with changing auxiliary-head results; paired SCOGC loses to its control. Sources: `experiments/q1-obs-erf/step3a_results/STEP3A_OGC_SUMMARY.json`, `runs.*.eval_val`; `experiments/q1-obs-erf/step3b_results/STEP3B_SCOGC_SUMMARY.json`, corresponding paired runs. | The early factorial arithmetic does not isolate a causal synergy. “Isolation restored tiny detection” is a cross-run association. |
| **6. Step-4A/4B** | [OBSERVED] Saved shared states match, while OGC/GeomOnly fail utility gates. Adding NMS to the same C0 one-to-one pool lowers AP. Source: `experiments/q1-obs-erf/step4b_results/STEP4B_REPLAY_SUMMARY.json`, `checkpoint_audit`, `decision1_gate`, `same_pool_o2o.C0_Iso`. | Failed score refinements do not establish that the shared representation is sufficient—or that a different supervision route will succeed. |

### The principal framing mistake

**The project has repeatedly treated a visible failure mode as the dominant baseline bottleneck, then optimized a nearby surrogate.**

The strongest example is duplicate suppression. Weakening negative supervision creates severe duplicate/background flooding. That demonstrates the importance of retaining effective suppression **under that intervention**. It does not establish that duplicate suppression is the main remaining problem in the healthy C0 baseline.

Similarly:

- A large oracle-ranking gain does not establish that a geometry-conditioned score head can learn the oracle.
- Closing aggregate `e2e − nms` does not establish better very-tiny detection.
- Improving aggregate AP75 does not establish better very-tiny localization.
- A flat mean across two horizons does not establish an information ceiling.
- Failure of specific P2 and upsampling implementations does not eliminate representation or observation quality as explanations.

The source code makes the intervention restriction explicit. OGC receives detached features, decodes detached geometry, and replaces **scores**: `scripts/q1_obs_erf/q1_step2_modules.py:975`, `:1136`, `:1161`. Its latest shared-state equality therefore strengthens the conclusion that the experiment tested scoring on a fixed shared representation.

### Corrections the synthesis must preserve

**The master index is a navigation aid, not an unquestionable numerical source.**

| Discrepancy | Primary-artifact correction |
|---|---|
| Step-2A registry scores differ from the named artifact. | [DERIVED] P2_feat records **13.800% AP / 5.096% AP_vt**; SRO2O records **13.250% / 4.648%**. Source: `experiments/q1-obs-erf/step2a_results/STEP2A_PILOT_SUMMARY_1.json`, `runs.P2_feat_s29_ep24.eval_val.e2e` and `runs.SRO2O_k768_s29_ep24.eval_val.e2e`. |
| The historical “no combined interval excludes zero” statement is easily overextended. | [OBSERVED] It applies to the earlier exploratory table: `experiments/2026-10-30-c11x-analysis/ci_scene_seed.csv`, `comb_excl0`. The later descriptive A2–A0 interval excludes zero, but `pooled_allowed=false`: `experiments/2026-11-07-c11x-seeds1to5/p1_verdict.json`, `descriptive_seeds_1to5`. |
| Step-4B is sometimes described as resolving parity completely. | [OBSERVED] Shared-state equality passes, but `parity_replay.all_pass_1e4=false` remains recorded in `experiments/q1-obs-erf/step4b_results/STEP4B_REPLAY_SUMMARY.json`. |
| Some diagnostic reports imply completed mechanistic validation. | [OBSERVED] `experiments/q1-obs-erf/step2a_results/STAGE2_S17_DIAG_V3.json` records `complete=false`, `M2.status=FAIL`, and `M4.status=FAIL`. |

These corrections **do not reopen any closed intervention**. They narrow what the historical experiments establish.

Prior-art depth also remains a binding limitation. The matrix records YOLO26 as `code+paper tables`, YOLOv10 as `method`, QueryDet as `casebook method`, DEIM as `equation/summary`, and several transformer alternatives as `abstract/summary`: `notes/10-q1-step2/PRIOR_ART_AND_GAP_MATRIX.md:52`. I inspected those notes, not the external papers. Any novelty claim for the proposed path remains **[HYPOTHESIS - requires full-text prior-art audit]**.

## 3. Quantitative Bottleneck Reconciliation

All percentage conversions and differences below are `[DERIVED]` from the specified stored values. “pp” means percentage points.

### C11x: candidate access helps, but substantial geometric failure remains

The later A2–A0 AP_vt effects are **+0.8508 pp** and **+0.8728 pp**, averaging **+0.8618 pp**. However, `r0_match=false`; these cannot be presented as an uncomplicated pooled confirmation.

Source: `experiments/2026-11-07-c11x-seeds1to5/p1_verdict.json`, `s4`, `s5`, `mean_s4_s5`, `r0_match`.

The descriptive very-tiny fate table at score threshold **0.05** shows:

| Quantity | A0 | A2 |
|---|---:|---:|
| Detected at IoU ≥ 0.5 | 39.158% | 45.301% |
| Localization fate | 39.340% | 35.548% |
| Miss fate | 20.559% | 18.247% |
| Detected at IoU ≥ 0.75 | 3.432% | 4.726% |

Sources: `experiments/2026-11-07-c11x-seeds1to5/mechanism/fate_by_arm_bin_e2e_score0.05.csv:8`, `:13`; `experiments/2026-11-07-c11x-seeds1to5/mechanism/recall_iou_by_arm_bin_e2e_score0.05.csv:8`, `:13`.

The starved-versus-not-starved **difference in recall improvements** is **+13.560 pp**, with recorded combined interval **[+10.965, +16.155] pp**. It is not the overall recall gain.

Source: `experiments/2026-11-07-c11x-seeds1to5/mechanism/mech_e2e_score0.05.json`, `M1_A2-A0_starved_vs_not.combined`.

[DERIVED] Coverage matters, but coverage correction leaves poor strict localization and many misses. These score-conditioned fates do not identify whether the remaining geometric failure originates in features, regression, labels, or selection.

For A1/A8/A2, the earlier exploratory comparisons did not distinguish a winning floor. Source: `experiments/2026-10-30-c11x-analysis/ci_scene_seed.csv`, `pair`, `comb_lo`, `comb_hi`. Failure to distinguish them is not equivalence.

### S0: center and size interact; an oracle is not a realizable method

For A2’s one-to-one outputs:

| S0 condition | AP_vt, stored AP scale |
|---|---:|
| Baseline | 0.04018 |
| GT center substituted | 0.07951 |
| GT size substituted | 0.05002 |
| GT angle substituted | 0.04303 |
| GT center + size substituted | 0.23065 |
| All geometry substituted | 0.41674 |

[OBSERVED] Source: `experiments/q1-obs-erf/s0_results/S0_PART2.json`, `runs.c11_A2_s4.one2one.{baseline,m1_xy,m2_wh,m4_theta,m3_xywh,m7_joint_geom}.AP_vt`.

[DERIVED] The center–size interaction is **+14.130 pp**, calculated as `center+size − center − size + baseline`. Thus the component improvements cannot be added or interpreted as independent shares of an error budget.

Angle alone has a small marginal effect here; angle after other geometry has been corrected can have a much larger effect. **“Angle alone is low priority” is supported more strongly than “angle is irrelevant.”**

Crucially, S0 records a parity-helper import failure: `experiments/q1-obs-erf/s0_results/S0_PART2.json`, `parity.error`. Its counterfactuals remain exploratory diagnostic evidence.

There is also a provenance correction:

- [DERIVED] S0 A2 reranking gives **+6.070 pp AP**, from `one2one.score_iou_rerank.AP_all − one2one.baseline.AP_all`.
- [DERIVED] The quoted **+6.248 pp** is Round-1 C0: `0.1791859 − 0.1167028`, multiplied by 100. Source: `experiments/q1-obs-erf/round1_results/ROUND1_RAW_REPLAY_DIAG.json`, `arms.C0_baseline.{raw_pool_probiou_oracle,raw_pool_orig}.AP`.

[DERIVED] GT-informed reranking changes foreground discrimination and localization ordering simultaneously. It is neither a standard calibration measurement nor proof that a score-only intervention can recover that gain.

Round-1’s very-tiny optimal recall drops from **58.256% at IoU 0.5** to **6.383% at IoU 0.75**. Source: the same Round-1 file, `arms.C0_baseline.ownership_matching.vt.{rec50_opt,rec75_opt}`. But this is the **12-epoch** experiment, not the later baseline: `experiments/q1-obs-erf/round1_results/ROUND1_L4_SUMMARY.json`, `epochs`.

Its pool restrictions and matching caveats are documented in `experiments/q1-obs-erf/round1_results/CODEX_ASTRA_POST_REPLAY_VERDICT.md:13`. Therefore, it supports poor strict geometric quality in the measured pool, not a universal geometric ceiling.

### Longer training and higher resolution expose different trade-offs

| Intervention | ΔAP | ΔAP_vt | Interpretation |
|---|---:|---:|---|
| C0, longer horizon | +1.138 pp | −0.029 pp | Aggregate improvement; very-tiny effect unresolved. |
| C0_hires1120 | +0.946 pp | −0.615 pp | This particular higher-resolution recipe sacrifices very-tiny performance. |

For the horizon comparison, the paired seed interval is **[+0.103, +2.173] pp AP**, but **[−1.458, +1.399] pp AP_vt**. AP75 improves **+0.968 pp**; AP_t improves **+1.324 pp**, although its seed interval also crosses zero.

Sources: `experiments/q1-obs-erf/stage3_results/STAGE3_35RUN_AUDIT_AND_STEP2_PLAN.md:52`, `:54`, `:55`, `:56`. I recomputed these from:

- `CORE_SUMMARY_s29_s43.json`, `runs.C0_s{29,43}_ep24`;
- `ACCA_TAB1_SUMMARY.json`, `runs.C0_s61_ep24`;
- `ACCA_TAB2_SUMMARY.json`, `runs.C0_s29_ep48`;
- `STEP1_SUMMARY.json`, `runs.C0_s{43,61}_ep48`;

all under `experiments/q1-obs-erf/stage3_results/`, using `eval_val.e2e`.

[DERIVED] The very-tiny interval is too wide to establish practical equivalence. More training is closed as the **proposed tiny-object fix**, but remains necessary as a robustness control against a short-horizon improvement.

For higher resolution, input size changes **800→1120**, batch **16→8**, and recorded inference FLOPs increase approximately **2.02×**. Source: `experiments/q1-obs-erf/step2b_results/STEP2B_GATE_SUMMARY.json`, `runs.C0_s29_ep24` and `runs.C0_hires1120_s29_ep24`, `spec`, `gflops_e2e`, `eval_val.e2e`.

[DERIVED] This does not isolate information availability. Resizing, optimization, feature scale, assignment statistics, and batch behavior all participate. It also does not establish that native-resolution detail is unavailable.

### Step-4B: duplicate suppression is not the dominant practical opportunity

C0’s diagnostic decomposition is:

| Category | Count | Share of all retained predictions |
|---|---:|---:|
| True positives | 7,565 | 25.574% |
| Duplicate FP | 2,351 | 7.948% |
| Wrong-class FP | 86 | 0.291% |
| Localization near miss | 9,227 | 31.192% |
| Zero-overlap/background FP | 10,352 | 34.995% |

[OBSERVED counts; DERIVED percentages] Source: `experiments/q1-obs-erf/step4b_results/STEP4B_REPLAY_SUMMARY.json`, `same_pool_o2o.C0_Iso.o2o_raw.diag.{counts_by_conf,fp_strata_conf005}`.

The denominator is **29,581 predictions**, not false positives alone. Among false positives, the corresponding duplicate/localization/background shares are **10.679% / 41.910% / 47.020%**, calculated after subtracting true positives from that denominator.

Two implementation details matter:

1. “Near miss” means **any positive overlap below the matching threshold**, not necessarily an almost-correct box.
2. “Far background” means **zero polygon overlap**; it does not prove semantic background or rule out a displaced object prediction.

Source: `scripts/q1_obs_erf/stage2_s17_diag.py:1234`, particularly `:1252`.

The categories also use a diagnostic GT set rather than automatically inheriting every official evaluator rule. The accounting difference is recorded in `experiments/q1-obs-erf/step2a_results/STAGE2_S17_DIAG_V3.json`, `M1.gt_reconciliation`.

[DERIVED] Applying NMS to the **same C0 one-to-one pool** changes AP **13.9907%→13.8423%, −0.1484 pp**. Source: `experiments/q1-obs-erf/step4b_results/STEP4B_REPLAY_SUMMARY.json`, `same_pool_o2o.C0_Iso.{o2o_raw,o2o_nms_07}.metrics.AP`.

This is stronger evidence against further suppression work than simply counting duplicates.

The separate head comparison is different:

| C0 e2e minus o2m+NMS | Step-4A | Step-4B replay |
|---|---:|---:|
| AP_vt | +0.844 pp | +0.844 pp |
| AP75 | −0.747 pp | −0.751 pp |
| AP_m | −3.850 pp | −3.850 pp |

[DERIVED] Sources: `experiments/q1-obs-erf/step4a_results/STEP4A_T4_MULTISEED_SUMMARY.json`, `runs.C0_Iso_s29_ep24.eval_val`; `experiments/q1-obs-erf/step4b_results/STEP4B_REPLAY_SUMMARY.json`, `parity_replay.arms.C0_Iso.*.replayed`.

The requested **−0.747 pp** is the earlier Step-4A value; the replay differs slightly.

[DERIVED] These results are compatible: the one-to-one system performs better on very-tiny AP while the one-to-many system performs better on stricter aggregate localization and medium objects. Different boxes, scores, assignments, and postprocessing are involved. “NMS is better” and “the one-to-many geometry should be distilled everywhere” are both unjustified.

**Reconciled diagnosis:** candidate access is a genuine early-stage issue; precise geometric quality and useful foreground ordering remain important afterward. The evidence does not uniquely identify their upstream cause. The most recent scoring experiments have exhausted their practical case without testing a new route for localization supervision into shared features.

## 4. Head-to-Head Comparison of the Strategic Tracks

The outlooks below are `[DERIVED—editorial judgment]`; feasibility and novelty of unimplemented interventions remain `[HYPOTHESIS]`.

| Track | Concrete version worth considering | T4 economics and main risk | Q1 versus Q2/Q3 outlook |
|---|---|---|---|
| **A. Training-only reformulation** | Keep the existing detector, predictions, assignment, and losses. Change whether the one-to-one **box tower** receives live shared features during training; classification remains detached. | Small implementation surface and unchanged inference graph in principle. Actual training overhead must be profiled. Risk: merely another training interaction with no durable geometric benefit. | **Q1 reject-likely as a standalone tweak**; potentially useful within a strong mechanistic contribution. Q2/Q3 consideration becomes more plausible after robust utility and prior-art differentiation. |
| **B. Distinct architecture/representation** | Use a documented oriented-proposal DETR family, such as O2-DETR, as an alternative system with different representation and matching machinery. | Substantial integration, convergence, and memory uncertainty. T4 throughput, implementation availability, and compatibility are **[NOT_CHECKED]**. A backbone swap or another YOLO P2 variant is not this track. | A materially new architectural result could support Q1, but there is currently no such result or budget-validated implementation. An existing-detector comparison alone is not an architectural contribution. |
| **C. Mechanistic study + verified lightweight fix** | Separate candidate coverage, geometric availability, foreground ordering, and deployment selection; test a specific causal intervention; compare across AI-TOD-R, SODA-A, and a heterogeneous detector. | Best reuse of existing evidence. Still requires new external validation and a competitive baseline recipe. Risk: a lengthy diagnostic catalogue without a transferable finding. | **Best conditional Q1 path among the available options.** Still reject-likely today. A narrower, rigorous study could merit Q2/Q3 consideration if Q1-level generality or utility does not materialize. |

O2-DETR is listed at recorded `method+tables` depth in `notes/10-q1-step2/PRIOR_ART_AND_GAP_MATRIX.md:57`; its size-dependent geometry correction is discussed in `notes/07-audits/t07-q2-audit-2026-10-15/REPORT.md:31`. This is a candidate comparison family, not a claim that its implementation is ready or that it will outperform YOLO here.

For the named journals, my conditional assessment is:

- **TGRS/JPRS:** Track C becomes plausible if it changes understanding or practice for aerial tiny-object detection beyond this particular training stack.
- **TIP:** the current application-specific evidence provides a weaker case; a broader methodological or image-analysis insight would be needed.
- **Q2/Q3:** a defensible narrower contribution is possible, but null results and reproducibility alone do not guarantee acceptance.

The task should also be described honestly as **aerial tiny-object detection** unless UAV-specific provenance and application requirements are established. The repository already warns against equating the composite aerial benchmark with UAV-only observations: `notes/07-audits/t07-q2-audit-2026-10-15/REPORT.md:99`.

## 5. Single Primary Best Path, Fallback, and Next T4 Gate

### Primary path

**Choose Track C, with one Track-A intervention as its next falsification experiment.**

The scientific question is:

> Does preventing one-to-one localization supervision from shaping shared features limit precise tiny-object detection, even when candidate coverage and negative classification supervision are retained?

This is **[HYPOTHESIS]**, not an established diagnosis.

The proposed intervention is narrowly defined:

- During training, feed **live shared features to the existing one-to-one box tower**.
- Keep the one-to-one classification and angle-tower feature inputs detached.
- Retain the existing box/angle objectives, BCE, assignment, candidate floor, and recipe.
- Use the ordinary detector at inference, with no additional scoring or refinement operations.

The current detached path is visible at `scripts/q1_obs_erf/q1_step2_modules.py:975`; direct diagnostic evidence of zero shared gradient is recorded in `experiments/q1-obs-erf/step2a_results/STAGE2_S17_DIAG_V3.json`, `M2.detach_checks`.

[DERIVED] Scalar reweighting of a loss behind a detach cannot create a gradient across that detach. Changing this computational connection is therefore different from changing Gaussian similarity, BCE weights, or clipping magnitudes.

This does **not** prove that the new gradient is useful. It may conflict with one-to-many learning, amplify numerical problems, or leave insufficient image information untouched.

**Fallback:** if the gate fails, stop this method search and develop a narrower comparative diagnostic study for a scope-matched journal, with Q2/Q3 consideration conditional on contribution and external validation. Do not automatically spend the remaining budget on Track B.

### Explicit dead-end non-duplication check

Registry source for every row: `experiments/q1-obs-erf/MASTER_EVIDENCE_INDEX.md`, §2. “Study” means documenting existing evidence, not rerunning closed interventions.

| Closed path | Proposed A/C intervention | Track B / diagnostic fallback |
|---|---|---|
| **1. Candidate-floor sweeps** | Floor remains fixed; no floor search. | Different family is evaluated under its documented protocol; fallback reports existing floor evidence. |
| **2. Count-based K-floor** | No candidate-count target or K intervention. | No K-floor mechanism. |
| **3. Longer horizon as the fix** | Next comparison uses a common horizon. Longer training is only a later robustness control. | No claim that schedule extension itself solves very-tiny detection. |
| **4. Gaussian/similarity/reweighting variants** | Loss formulas and weights remain fixed; the changed variable is the box tower’s connection to shared features. | Different family architecture, or observational synthesis. |
| **5. Weakening near-negative BCE** | Original BCE and negative weights retained. | No negative-softening experiment proposed. |
| **6. Stratified negative weighting** | No near/far weighting. | No stratified-negative variant. |
| **7. Standard augmentation recipe** | Existing control recipe retained. | No reopening of the failed YOLO augmentation package. |
| **8. hires1120** | Input size remains unchanged. | Different detector family, not another upscale of this YOLO configuration. |
| **9. P2_feat** | No P2 feature injection or PixelUnshuffle path. | No reuse of that adapter. |
| **10. SRO2O** | No sparse P2 head or router. The live connection is in the existing box tower, not a router. | No sparse-routing variant. |
| **11. DeFCN_3DMF adaptation** | No local-max filtering. | Alternative family is not another DeFCN-style adaptation. |
| **12. ScaleNS** | Disabled. | Not reused. |
| **13. SCOGC** | No scale-conditioned geometry scorer. | Not reused. |
| **14. OGC/GeomOnly** | No score residual, neighbor competition, geometry MLP, or inference refinement. | Not reused or distilled into a renamed module. |

The historical H3 teacher-distillation direction is also excluded: `scripts/q1_obs_erf/round1_train.py:136` already implements that mechanism class. The proposed route uses supervised gradients through the existing box tower, not teacher outputs.

I found **no reason to reopen a closed path**. The Step-2A numerical discrepancy is not evidence that the corresponding experiment was invalidated.

### Exact next gate

Everything numerical in this proposed protocol is **[HYPOTHESIS—predeclared design threshold or budget allocation]**, not an observed result.

| Arm | Specification |
|---|---|
| **Control** | Fresh `C0_Iso`-equivalent baseline, seed **42**, **24 epochs**, input **800**, batch **16**, original losses/assignment/recipe. |
| **Intervention** | Identical initialization and recipe; only the one-to-one box-tower input changes from detached to live features during training. |
| **Third arm** | None. Reserve the budget for validity checks and evaluation. |

Use the existing train split and **woX validation only**. Evaluate the final scheduled checkpoint, not whichever epoch looks best.

**Preflight must pass before substantive training:**

1. Verify the externally staged evaluator, data, initialization, and dependency hashes. The checkout lacks `scripts/c11`; its absence is a reproducibility dependency, not permission to approximate evaluation.
2. Prove identical forward outputs before training when weights and inputs match.
3. Prove the intended gradient routing: box supervision reaches shared features only in the intervention; classification remains detached.
4. Ensure each tower executes once per training forward, avoiding extra BatchNorm updates.
5. Exercise the production AMP/accumulation/optimizer path; log skipped steps and nonfinite gradients.
6. Require evaluator self-identity and raw-pool/production parity. An invalid measurement gate stops the experiment.

The intervention deliberately changes shared training. **Final shared-state equality and identical one-to-many metrics are therefore not expected.** They were valid controls for a scoring-only intervention, not for this one.

### Budget

[DERIVED] The archived baseline takes **1.810 hours** of training: `experiments/q1-obs-erf/step4a_results/STEP4A_T4_MULTISEED_SUMMARY.json`, `runs.C0_Iso_s29_ep24.train_seconds / 3600`.

Do not extrapolate from summary elapsed time. The archived Step-4A training durations sum to **5.551 hours**, and Step-4B’s supposedly inexpensive replay actually records **1.434 hours**. Sources: the Step-4A file, `runs.*.train_seconds`; `experiments/q1-obs-erf/step4b_results/STEP4B_REPLAY_SUMMARY.json`, `elapsed_sec / 3600`.

[HYPOTHESIS—budget allocation] Reserve:

- **0.2 h** for setup and production smoke;
- **2.1 h maximum per training arm**;
- **0.8 h** for prediction, paired analysis, and latency;
- **0.3 h** reserve;

with a hard **5.5 h T4-session fence**.

The new backward-path cost is `[NOT_CHECKED]`. Profile it during the smoke; do not launch the pair if projected completion exceeds the fence. An incomplete run is inconclusive, not a negative scientific result.

### Minimal proposed code changes

**No existing frozen file needs editing.** The following are proposed new files, not files created during this audit:

| New file | Purpose |
|---|---|
| `scripts/q1_obs_erf/step5_box_feature_route.py` | Training-only feature-routing adapter; export back to the ordinary inference model. |
| `scripts/q1_obs_erf/step5_train_gate.py` | Paired runner, complete provenance, AMP logging, explicit evaluation settings, and enforced runtime/statistical gates. |
| `scripts/q1_obs_erf/tests/test_step5_box_feature_route.py` | Forward/export identity, gradient routing, unchanged parameter inventory, and single-execution checks. |
| `notebooks/q1_step5_t4_gate.ipynb` | T4-only launch with failure enforcement. |
| `experiments/q1-obs-erf/step5_protocol.md` | Locked hypothesis, endpoints, budgets, and stop rules. |

### Hard PASS / KILL criteria

Use a **paired parent-scene bootstrap with 2,000 replicates and 95% intervals**, preserving all images, empty predictions, official ignore rules, and evaluator geometry.

All thresholds below are **[HYPOTHESIS—proposed decision rules]**:

| Gate | PASS requirement |
|---|---|
| **Primary utility** | ΔAP_vt **≥ +0.50 pp**, with scene-CI lower bound **> 0**. |
| **Overall utility** | ΔAP **≥ +0.20 pp**. |
| **Collateral damage** | Scene-CI lower bounds above **−0.20 pp** for AP, AP75, and AP_t; above **−0.50 pp** for AP_m. |
| **Geometric mechanism** | Very-tiny raw-box coverage at polygon IoU **0.75** improves **≥ +2.0 pp**, with scene-CI lower bound **> 0**. Measure over a fixed anchor universe and all evaluable GT, before confidence filtering. |
| **Deployment accuracy** | At deployment `max_det=300`, ΔAP_vt remains positive with CI lower bound **> 0**, and ΔAP is **≥ 0**. |
| **Deployment latency** | Mean full-pipeline T4 latency **≤ 12.3 ms**, with p95 **≤ 1.05×** the paired control, under alternating measurements and identical precision/settings. |
| **Benchmark latency** | At accuracy `max_det=12000`, mean latency **≤ 1.02×** the matched control. |
| **Validity** | All provenance, gradient, export, numerical-health, and evaluator checks pass. |

The geometric endpoint deliberately avoids turning a score-threshold change into an apparent geometry improvement. It still measures candidate geometric availability, not achievable AP.

The latency distinction is essential:

- [OBSERVED] Baseline deployment latency is **12.316 ms** at `max_det=300`.
- [OBSERVED] Baseline accuracy-configuration latency is **14.228 ms** at `max_det=12000`.

Source: `experiments/q1-obs-erf/step4b_results/STEP4B_REPLAY_SUMMARY.json`, `latency_deploy_maxdet300.predict_pipeline_ms.C0_Iso_e2e.mean_ms` and `latency_matched_eval.predict_pipeline_ms.C0_Iso_e2e.mean_ms`.

Thus the repository does not establish a literal **≤12.3 ms** result even for the control. Treat the user’s ceiling as a hard future gate; do not silently round a failing measurement into compliance.

**KILL** means no scaling of this candidate if a valid experiment fails any required gate. An invalid harness or unfinished run is separately classified as **inconclusive**. One seed passing authorizes replication, not a Q1 claim.

### Downstream gates

1. **Independent training replication.**  
   [HYPOTHESIS—protocol] Lock the intervention and repeat the pair on unused seeds **71 and 103**, after checking their run history. Require positive AP_vt effects individually and a combined scene/seed uncertainty analysis supporting the predeclared useful effect. Report seed and scene variation separately.

2. **Longer horizon.**  
   [HYPOTHESIS—protocol] Compare matched baseline/intervention at **48 epochs**, scheduling arms across T4 sessions. Require the very-tiny benefit to survive; otherwise describe an optimization-speed effect and abandon a persistent-bottleneck claim. This is not reopening longer training as the fix.

3. **SODA-A.**  
   First validate conversion, class mapping, polygons, ignored instances, scene splits, and source overlap with AI-TOD-R. The manifest’s `complete=true` does not certify those properties: `experiments/q1-obs-erf/soda_a_manifest.json`. Then run the locked pair without tuning the intervention on SODA-A outcomes. Profile its T4 cost before scheduling training.

4. **Heterogeneous detector family.**  
   Establish a faithful, budget-feasible oriented-detector baseline before comparison. Test whether the localization-versus-selection pattern repeats. If that family lacks a detached branch, do not invent an analogous module merely to claim transfer. It can serve as a mechanistic comparison; the fix’s scope remains the architecture where it was tested.

5. **Previously exposed, currently frozen test.**  
   Keep it frozen until implementation, endpoints, seed replication, horizon checks, external validation, and closest-prior reading are complete. Then perform one predeclared final evaluation without returning to model selection. Disclose historical exposure explicitly: `notes/claims-ledger.md`, C-20/C-21. Fresh seeds do not restore test blindness.

6. **Benchmark comparability.**  
   Keep woX results separate from full AI-TOD-R results. Do not quote cross-protocol leaderboard superiority. xView remains unstaged; its acquisition is not part of this immediate gate.

## 6. Fatal Reviewer Risks & Blind Spots of the Primary Path

### 1. “Your fix is ordinary training engineering, and your study explains one implementation.”

Even if the next gate passes, changing a detach boundary may be a small optimization choice rather than a substantive contribution. The closest dual-assignment, supervision-routing, and training-only auxiliary-supervision work needs full-text review.

**What would answer this:** a precise prediction about when the routing change should help, evidence beyond the development seed, and a heterogeneous architecture comparison that establishes the boundary of the finding. An AP improvement alone would not answer the novelty objection.

### 2. “You optimized a heavily reused validation protocol and an undertrained baseline.”

The candidate is selected after extensive adaptive experimentation. A scene bootstrap on one trained pair does not capture training variability or the selection history. A gain may disappear with a stronger recipe or longer training.

**What would answer this:** frozen hypotheses before new runs, independent training replication, the matched longer-horizon comparison, and genuinely external validation. The current test split cannot supply pristine independent confirmation.

### 3. “Your apparent localization mechanism is an evaluator, annotation, or operating-point effect.”

Tiny polygon geometry, rectangle fitting, ignore/filter rules, confidence thresholds, and detection caps can change the observed error pattern. Even a successful gradient-routing intervention changes representation learning and subsequent assignment trajectories; it does not uniquely prove that detachment caused all prior localization failures.

**What would answer this:** original-polygon evaluation, annotation/conversion audits, fixed-pool geometric measurements, matched deployment accuracy and latency, and explicit competing explanations. If the gain exists only under a permissive detection cap, or only against the short-horizon baseline, the headline claim must narrow accordingly.

**Decision:** preserve the experimental record, close the scoring branches, and authorize only the bounded supervision-routing gate. A successful gate would justify further research; it would not yet justify a Q1 submission.

---

# Part II — Round 2 Adversarial Red-Team Review (`gpt-6.2-astra`)

**APPROVE_WITH_MODIFICATIONS.** Giữ Track C và cặp `C0_Iso`–`BoxLive_O2O` cho một phiên sàng lọc trên `val woX`. Chưa duyệt cách gọi “verified fix”.
[DERIVED] Điểm yếu quyết định: mở `cv2` là can thiệp vào **đường gradient của cả hệ hai nhánh**, không phải phép thử riêng cho sai số tâm hộp. AP tăng vẫn có thể đi cùng `o2m` suy giảm, clipping thay đổi, hoặc thứ hạng điểm tốt hơn dù hình học không tốt hơn.
[OBSERVED] Đã đọc trực tiếp các file được chỉ định trên `exp/q1-obs-erf`. Không viết mã, không chạy GPU.

| Bằng chứng | Ý nghĩa đối với quyết định |
|---|---|
| [OBSERVED] `STAGE2_S17_DIAG_V3.json`, `M2`: `detach_all_pass=true`; ở `C0`, backward riêng `o2o` cho `shared_norm=0`, `o2o_only_norm=62.60`. Nhưng `M2.status=FAIL`, toàn báo cáo `INCOMPLETE`. Cả 70 bản ghi probe dùng `amp_scale=65536` và ghi `would_skip_step=true`; `frac_probes_clipped=0.8333`. | [DERIVED] Có bằng chứng cho detach của **control**. Không có bằng chứng rằng nối lại sẽ có lợi, hay rằng 70 bước train thật đã bị bỏ. Đây là probe trên L4, không phải lịch sử optimizer trên T4. |
| [OBSERVED] `stage4_step2_train.py:326`: không có `custom_anchors` và `near_neg_weight>=1` thì gọi ngay `super().loss(...)`. `C0_Iso` thỏa điều kiện đó; `attach_step2_architecture` trả về ngay cho `arch="c0"` tại `stage4_step2_train.py:506`. | [DERIVED] Sửa khối loss viết lại phía dưới hoặc chỉ sửa wrapper OGC **có thể không tác động gì** đến arm cần thử. Một run hoàn tất không chứng minh can thiệp đã hoạt động. |
| [OBSERVED] `STEP4B_REPLAY_SUMMARY.json`, `same_pool_o2o.C0_Iso`: tại `conf=0.05` có 9.227 FP gần đúng vị trí, 10.352 FP nền xa, 2.351 FP trùng. `covered_recall_75=0.15469` dùng `total_gt=12037`, không phải riêng `vt`. | [DERIVED] Sai số định vị đáng thử nhưng không độc chiếm phần AP có thể cải thiện. Không được lấy 15,469% làm baseline cho ngưỡng **vt** `+2 pp`. |
| [OBSERVED] Cùng replay, `latency_deploy_maxdet300`: pipeline `C0_Iso` có **mean 12,316 ms, p95 15,034 ms**; riêng device forward có **p95 12,274 ms**. Ở `max_det=12000`, pipeline p95 là **19,630 ms**. | [DERIVED] `12,3 ms` không phải p95 của pipeline triển khai. Dùng nó làm ngưỡng tuyệt đối còn có thể đánh trượt chính control theo mean. |
| [OBSERVED] `PRIOR_ART_AND_GAP_MATRIX.md`, Law 2: khi tăng 24→48 epoch trên ba seed, `ΔAP_vt=−0,029 ± 0,575 pp`, CI `[−1,458; +1,399]`. `MASTER_EVIDENCE_INDEX.md` §2 ghi nhận nhiều can thiệp không lặp lại được trên seed mới. | [DERIVED] `+0,50 pp` dùng được làm **mức lợi ích tối thiểu để chi tiếp**, nhưng chưa được hiệu chuẩn như ngưỡng phân biệt tín hiệu với dao động giữa seed. Độ phân tán trên là của một can thiệp khác, không phải sai số chuẩn của BoxLive. |

1. **Va chạm với các hướng đã đóng: có rủi ro thật, chưa có phép thử trùng.** [OBSERVED] Ma trận prior art ghi `o2m` dùng `topk=10`, còn `o2o` dùng `7→1`. Registry §2 cho thấy `C0_head_clip` và `H2Q_fine_only` không thắng nhất quán; `C0_stratified_neg` mất `0,866 pp AP_vt`. `SRO2O_k768` chỉ đạt `4,648% AP_vt` và có nhiễu do đường `f_p3` live. Trong `q1_step2_modules.py:659`, P3 còn cấp cho stem/router, trong khi sparse `o2o` nhận `feat_2x2.detach()`. [DERIVED] Không kết quả nào cô lập đúng can thiệp “chỉ mở box tower”. Đặc biệt, SRO2O không chứng minh rằng box gradient làm hỏng P3. [HYPOTHESIS] Gradient hồi quy tại anchor thắng của `o2o` có thể cùng hướng hoặc ngược hướng với gradient từ nhiều anchor của `o2m`; số positive ít hơn không quyết định dấu hay độ lớn. **Phép bác bỏ:** trên cùng minibatch và cùng trạng thái, đo norm và cosine giữa hai gradient tại đầu ra P3/P4/P5, trước clip, ở đầu–giữa–cuối lịch train; ghi cả số foreground và tổng trọng số target theo mức. Đánh giá `o2m+NMS AP/AP_vt` ở cuối. Cosine âm là dấu hiệu xung đột cục bộ; tuyên bố *gây hại cho o2m* cần kết quả đầu ra. Không đòi final trunk hoặc NMS bit-exact giữa treatment và control: chính can thiệp dự kiến làm chúng khác nhau.

2. **Detach của angle vẫn đúng; “box-only loss” thì sai.** [DERIVED] Với `box=cv2(x)` và `angle=cv4(x.detach())`, ProbIoU có thể cập nhật **cả trọng số `cv2` và `cv4`**. Gradient tới shared features đi qua `cv2`; không có đường đi ngược qua input đã detach của `cv4`. Tuy vậy, giá trị góc vẫn quyết định gradient mà box tower truyền về: phép decode trong `q1_step2_modules.py:89` xoay offset tâm theo góc. `cv3/cv4` cũng sẽ nhận **giá trị feature khác ở bước sau** khi trunk đã đổi. Vì vậy, “không có gradient trực tiếp qua angle/cls input” là claim kiểm được; “đã cô lập tâm, kích thước hoặc góc” thì không.
   
   [OBSERVED] `stage4_step2_train.py:472` giao phép phối hợp hai loss cho `E2ELoss` upstream; M2 ghi `o2m_weight=0.1`, `o2o_weight=0.9` tại probe. [DERIVED] Không dùng `0.9` cố định suốt run hay nhân thêm lần nữa. [NOT_CHECKED] Chưa kiểm thân `v8OBBLoss` của bản cài thật trong phạm vi file cho phép: nhãn `dfl`, giá trị `reg_max=1` trong mock, và `smooth_l1_loss` của arm distill **không xác nhận** control dùng DFL phân phối hay L1 thay thế. Bắt buộc ghi `reg_max`, đường regression thực thi, gain và trọng số hai nhánh theo epoch; probe riêng từng loss trên batch có foreground.
   
   [OBSERVED] `stage4_step2_train.py:1369` unscale một optimizer, clip riêng nhóm `shared+o2m` và `o2o` ở norm 10, rồi `scaler.step/update`; sau đó gọi EMA nếu có. [DERIVED] Khi mở `cv2`, gradient box mới nằm **trong nhóm shared**: nó có thể làm co cả update `o2m`. Một overflow cũng có thể bỏ update của toàn optimizer, trong khi lời gọi EMA vẫn xảy ra. Log mean norm hiện tại không phân biệt được hai hiện tượng này. Bắt buộc ghi norm trước clip, hệ số/tần suất clip từng nhóm, nonfinite, scale trước/sau, số optimizer step **thực hiện** và số lần EMA update. Nếu hai arm khác nhau về skip, vẫn báo kết quả vận hành nhưng không quy toàn bộ chênh lệch cho hình học.

3. **Ngay cả khi seed 42 “đạt”, tôi vẫn bác claim Q1 như đã phát biểu.** [HYPOTHESIS] Giả sử đúng `+0,55 pp AP_vt`, `+0,30 pp AP`, `12,3 ms`, kể cả khi các cổng phụ cũng đạt: đó là một hiệu ứng ghép cặp trên một seed, một họ detector và một validation set đã được dùng chọn hướng nhiều lần. [DERIVED] CI bootstrap theo cảnh trả lời câu hỏi về **các cảnh của cặp checkpoint ấy**, không trả lời câu hỏi “train lần nữa có còn lợi không?”. Hai arm cũng chưa phân biệt “riêng `cv2` là cần thiết” với “mở bất kỳ đường `o2o` nào cũng giúp”. Thay đổi một dòng không phải lý do tự động bác bài; vấn đề là chưa có phát hiện đủ mạnh để giải thích vì sao dòng đó đáng quan tâm.
   
   [OBSERVED] `notes/claims-ledger.md`, C-20/C-21/C-26, ghi `woX test` từng được chấm; C-26 chưa gán band. Index ghi SODA-A mới ở mức archive, chưa chuyển đổi/train; ma trận §3 còn mở kiểm tra độc lập nguồn ảnh. [NOT_CHECKED] Chưa kiểm được ablation **box-live so với cls/angle-live** của YOLO26/YOLOv10 từ các note này. Cũng chưa có đối chiếu SOTA đúng split, recipe và evaluator để gọi “14,5% là thấp hơn SOTA”; [OBSERVED] `14,540%` trong registry là **arm 1120 px**, không phải điểm BoxLive. [DERIVED] Reviewer có cơ sở bác **tính cạnh tranh chưa được chứng minh**, không có cơ sở tự điền khoảng cách đến SOTA. Trước claim tổng quát: cần seed mới, baseline cạnh tranh cùng protocol, SODA-A đã kiểm provenance và một họ detector thứ hai có phép so tương ứng. Test cũ phải công khai lịch sử sử dụng; pilot qua cũng không biến nó thành test nguyên trạng.

4. **Phương án có giá trị nhất trong 5,5 giờ: hai arm train đầy đủ, không nhồi arm thứ ba.** [OBSERVED] Index ước tính `1,8–1,9 h` mỗi arm 24 epoch. [DERIVED] Ba arm đã là `5,4–5,7 h` trước smoke, đo gradient, đánh giá hai nhánh và latency; hai arm là `3,6–3,8 h` theo cùng ước tính. [NOT_CHECKED] Chưa đo thời gian BoxLive thực trên T4. Chọn **fresh `C0_Iso` và `BoxLive_O2O`**; dùng `FullLive_O2O` trong probe backward cùng trọng số, không coi probe là ablation AP. Nếu BoxLive qua cổng, **FullLive phải là đối chứng train trước khi claim tính đặc hiệu của `cv2`**. Nếu FullLive ngang hoặc tốt hơn trong một so sánh đủ chính xác, bỏ claim “chỉ mở box là ưu thế”.
   
   [OBSERVED] `round1_train.py:129` và `:256` đã có teacher `o2m` detach, chọn đỉnh cục bộ 3×3 và distill box, cls, angle sang `o2o`. [NOT_CHECKED] Chưa kiểm hiệu quả của riêng spatial-box hoặc quality distillation; không gọi đó là hướng chưa từng thử, cũng không tuyên bố mọi distillation đều thất bại. [DERIVED] NWD–ProbIoU là một giả thuyết loss khác nhưng gần họ similarity đã tốn nhiều run ở registry §2; không có đối chứng ở đây cho thấy nó đáng ưu tiên. Nâng baseline hoặc đổi họ detector có giá trị cao hơn cho **tính khái quát của Track C**, nhưng đổi ngay trong cặp này sẽ không trả lời được câu hỏi về detach. Nếu pilot hợp lệ thất bại, chuyển ngân sách sang so sánh detector thay vì tiếp tục dò loss.

5. **Khóa trước khi dùng T4:**
   
   - **Arm và tính đúng của can thiệp.** Giữ `seed=42`, `24ep`, `800px`, `batch=16`, cùng init đầy đủ, thứ tự minibatch/augmentation, A2/STAL-16, criterion và lịch optimizer; dùng checkpoint cuối, chỉ `val`. [OBSERVED] Wrapper tại `q1_step2_modules.py:968` truyền cùng `x_det` cho cả nhánh `one2one`. [DERIVED] Thay đúng **input tại lần gọi duy nhất** của từng box tower trong train; không chạy head cũ rồi chạy lại `cv2` để ghi đè `boxes` vì sẽ cập nhật BN lần hai. Trước train: trên các bản sao cùng trạng thái, đòi predictions/loss bằng nhau trước backward; `num_batches_tracked` và số lần forward mỗi tower bằng control; probe `o2o` riêng phải cho shared-gradient bằng 0 ở control, khác 0 qua `cv2` ở BoxLive, bằng 0 qua input `cv3/cv4`. Save/reload sang head chuẩn và kiểm parity inference ở cùng trọng số, cả `e2e` và `nms`. Sai bất kỳ mục nào: **dừng, pilot không hợp lệ**.
   - **Một cổng hiệu quả, một cổng cơ chế.** Giữ `ΔAP_vt≥+0,50 pp` với cận dưới CI ghép cặp theo cảnh 95% `>0`, và `ΔAP≥+0,20 pp` ở `max_det=12000`. Định nghĩa trước **raw vt coverage**: phần GT `vt` hợp lệ có ít nhất một box `o2o` trước score filter/top-k/NMS đạt polygon IoU `≥0,75`, không lọc lớp, mỗi GT đếm một lần; khóa danh sách GT, quy tắc `vt`, và quy tắc ignore trước mở kết quả. Đòi `Δcoverage≥+2,0 pp`, cận dưới `>0`; ghi riêng coverage sau lọc điểm. [DERIVED] Nếu chỉ coverage sau lọc tăng thì chưa xác nhận cơ chế hình học. [NOT_CHECKED] Chưa có hiệu chuẩn power cho `+2,0 pp` trên đúng mẫu số này.
   - **Không cho phép đổi lợi ích giữa nhóm mà không khai báo.** Khóa trước các chỉ số bảo vệ: `e2e AP_t/AP_s/AP_m` và `o2m+NMS AP/AP_vt`, cận dưới CI ghép cặp `>−0,20 pp` cho từng chỉ số. Tại `max_det=300`, yêu cầu cận dưới `ΔAP_vt>0` và điểm `ΔAP≥0`. Báo toàn bộ khoảng, số cảnh có `vt`, số GT và số lần bootstrap; không chọn lại endpoint sau khi thấy số. CI quá rộng là **chưa đạt cổng chi tiếp**, không phải bằng chứng treatment gây hại.
   - **Latency và trần thời gian.** Thay `≤12,3 ms` bằng `p95_pipeline(BoxLive)/p95_pipeline(C0_Iso)≤1,05` ở `max_det=300`, cùng T4, batch, ảnh, warm-up và thứ tự A/B/B/A; báo mean, p95 và device-only riêng. Đòi cùng số tham số và cùng đồ thị inference sau reload. [DERIVED] Khi đó claim hợp lệ là **không thêm phép tính inference**; “đúng 0 ms” không phải đại lượng đã chứng minh. Đặt hard stop `5,5 h`, lưu prediction để bootstrap trên CPU. Hết giờ mà thiếu đối chứng, parity hoặc endpoint bắt buộc: **inconclusive**, không tính PASS.

[DERIVED] **PASS chỉ cho phép chi tiếp cho FullLive và seed mới.** Pilot hợp lệ nhưng không đạt thì dừng tìm “fix”, giữ Track C ở dạng nghiên cứu so sánh/chẩn đoán; không tự gán Q2/Q3. Đã kiểm nguồn và đối chiếu suy luận về đường gradient; hiệu ứng thực của BoxLive, công suất thống kê và novelty upstream vẫn **chưa kiểm**.
