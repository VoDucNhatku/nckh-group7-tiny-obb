# Rectangular Support, Supervision Geometry, and Tiny Aerial Detection

**Closed-loop research blueprint and minimum-cost falsification protocol**  
Project: `nckh-group7-tiny-obb`  
Evidence cut-off: 29 November 2026  
Status: research priority locked; novelty, real-data benefit, and Q1 readiness are **not established**.

## Decision

**#1 Locked Q1 Thesis: test whether replacing Gaussian moment matching with complete rectangular-support matching removes a consequential geometry-surrogate mismatch in tiny oriented detection.** The intervention is one training loss, with unchanged inference. It must beat the existing angle term, dimensionally corrected covariance smoothing, and direct polygon-overlap optimization. A covariance-floor patch alone is explicitly rejected as the flagship.

**#2 Backup Q1 Thesis: observation-conditioned annotation-risk supervision**, activated only after a valid S0/S1 result falsifies #1 and an independent annotation audit supports the backup's premise. This is a different scientific question about the distribution of defensible labels given the observation, not another geometry-loss variant to add to #1.

**Reject C1**, coordinate-consistent Gaussian smoothing as a standalone Q1 proposal: the obvious unit conversion and existing Gaussian metrics consume its present novelty. **Reject C3**, exclusive localization-quality ranking as the proposed standalone contribution: quality-aware scoring/matching is occupied, and naive independent IoU ranking is mathematically insufficient under duplicate competition. Keep both as diagnostics/controls.

The lock selects the next experiment, not a publishable winner. Neither a live search nor a toy derivative can establish an AP gain on unseen images. The requested universal mathematical guarantee of improved detector AP is impossible without assumptions on data, optimization, and prediction ordering; the supplied script explicitly records counterexamples. Calling this direction already novel or already Q1 would repeat the failure that motivated this task.

### Evidence labels and delivered artifacts

- **[verified-code/math]**: inspected source plus executed numerical checks. Numerical examples do not prove universal convergence.
- **[measured-repo]**: measurements recomputed from existing repository outputs; these are not new experiments.
- **[verified-literature]**: paper identity checked against saved arXiv/Crossref responses; the reading depth and locator delimit the substantive claim. An author-reported result is not a reproduction.
- **[hypothesis-requiring-smoke-test]**: proposed causal explanation, method benefit, threshold, or resource estimate. Decision thresholds are design choices, not measured effects.

Files in this directory:

| Artifact | What it establishes |
|---|---|
| `search_prior_art.py`; `prior_art/*.xml`, `*.json`, receipts | Reproducible arXiv/Crossref search and identity verification; no OpenAlex full-text queries |
| `fetch_frontier.py`; `frontier_sources/` | Newly needed method texts, dataset terms, publisher policies, and failed-access receipts |
| `verify_candidates.py`; `verified_math.json` | Floor arithmetic, derivatives, limits, representation/unit invariance, AP invariance, synthetic geometry optimization, and failure cases |
| `repo_results_verified.json` | Recomputed existing-run contrasts with seed groups kept separate |
| `candidate_support_loss.py` | Experimental differentiable implementation of the locked mechanism |
| `smoke_s0_counterfactual.py` | Executable preflight, raw dual-head capture, factorial geometry oracles, score probes, assignment replay, resolution capture, and HBB/OBB triage |
| `verify_evaluator_parity.py`; `evaluator_parity.json` | A new evaluator defect exposed on synthetic data; parity only after explicitly listed compatibility/correctness changes |
| `smoke_s1_train.py` | Executable four-epoch continuation screen, one arm per invocation; no new training was run here |
| `source_inventory.json`; `work_plan.json` | Local evidence paths and workflow record |

The S0 runner is **not a certified end-to-end benchmark**. It writes unresolved gates to `status.json`: real converter/kernel parity, scene bootstrap, common-FOV resolution evaluation, and paired-annotation identity validation. Its raw capture and oracle calculations are executable; checkpoint/data/Colab integration has not been run in this session. A `complete_mandatory_protocol=false` result must never be promoted to a scientific GO.

## Gate 1. Return to the foundation

### 1.1 What the original programmes actually ask

The foundation was broader than an OBB head or an Ultralytics implementation:

| Foundation | Scientific question retained | Consequence for this blueprint |
|---|---|---|
| DEEP-REPORT Programme A; PROBLEM-MAP P1, M01-M03; audit R3 | Does more input detail help independently of scale, context, and training recipe? | Same-source resize is not new sensor evidence. Use controlled downsample/upsample and native-detail comparisons. |
| Programme B; P3, M07-M09 | When does stale or misregistered history hurt discovery/current-time perception? | Valuable but outside the static image endpoint and existing checkpoints. Do not attach a temporal module to the present experiment. |
| Programme C; P2, M04-M06; P5/M12; audit R1 | Is the error in the model, annotation, or chosen target? | Rectangular support and uncertainty about the rectangle are different questions. Preserve the official OBB endpoint. |
| P4, M10-M11/M13 | Does a decision transfer across sensors/scenes and remain reliable? | Replicate a mechanism across scene/source and detector family; do not equate confidence with calibrated probability. |
| Audit R2 | Why do eligible objects still lack effective supervision? | Log the entire candidate-to-detection chain, including filtering, assignment, quality mass, geometry, ranking, cap, and suppression. |

Locators: `DEEP-REPORT.md:105`, `DEEP-REPORT.md:125`, `DEEP-REPORT.md:143`; `PROBLEM-MAP.md:41`, `PROBLEM-MAP.md:65`; audit `REPORT.md:44`, `REPORT.md:67`, `REPORT.md:81`. Full paths are recorded in `source_inventory.json`.

The latest relevant ledger is C-21, with the methodological corrections in C-19 still applicable. C-19 states: **"No dataset count, module or geometric formula guarantees acceptance."** C-21's historical Q3-Q4 publication target is superseded for this new proposal by the current explicit Q1 research mandate; its empirical restrictions are not superseded. The older four-week deadline is not silently renewed.

### 1.2 Recomputed empirical constraints

**[measured-repo]** The inspected `results_long.csv` has **20 rows but 10 distinct checkpoints**: A0/A2, five seeds, two evaluation heads. This file alone does not establish 20 distinct available checkpoints. In particular, **`c11_A8_s4` is absent from this manifest**. Other assets may exist on Drive; preflight must check rather than substitute a different seed without declaration.

| E2E contrast, A2 minus A0 | Seeds 1-3, exploratory | Seeds 4-5, later replication |
|---|---:|---:|
| Overall AP, percentage points | +0.3544 | +0.3887 |
| AP_vt | +0.9015 | +0.8618 |
| AP_t | +0.6248 | +0.6251 |
| AP_m | -0.8264 | -0.8299 |

The R0 check failed validation equivalence: the log records -0.0186 native validation AP discrepancy. Consequently, do not pool seeds 1-3 and 4-5 into a homogeneous five-seed inferential sample. Direction-of-effect descriptions are allowed; a pooled confidence interval is not justified by these files.

The previously starved very-tiny stratum contains 10,056 GTs per seed in the inspected table. A2's detected fraction at score 0.25 is 0.1639817: **83.6018% are not detected**. The table's narrower `miss` category is only **50.8373%**. The rest include localization/classification-related errors. Thus "83.6% missed" must not be translated into "83.6% feature absence." These figures are pooled descriptive summaries, not a new independent confirmation. [CSV `fate_by_arm_bin_starved_e2e_score0.25.csv`; `repo_results_verified.json`]

The prompt's 19.8% initial starvation and A8 replication numbers are inherited context; this session did not recompute those numbers from a complete original manifest. They are not used as a new estimate of validation headroom.

### 1.3 Cross-paradigm bottleneck map

**[verified-code/math]** There is a common geometry issue, but several implementation-specific manifestations:

1. **Surrogate sufficiency.** A rectangle's mean and covariance do not retain every property used by polygon IoU. A rotated square has the same isotropic covariance at every angle, while its polygon changes except under its true symmetries. This affects covariance-only Gaussian losses in either CNN or transformer systems that use them. It does not imply every modern detector has a Gaussian loss.
2. **Coordinate-dependent regularization.** A numerical constant inserted after coordinates are normalized can represent different physical lengths at different pyramid levels. The observed Ultralytics floor is one example. KLD/GWD/ProbIoU implementations must be inspected individually; they do not all have the same floor, dimensions, or invariances.
3. **Exclusive set prediction versus independent quality.** Dense detectors and query detectors both ultimately compete for a finite set of GT matches. Good independent class or overlap scores need not produce the best distinct detections. YOLO's detached dual head is not a property of Oriented R-CNN or O2-DETR.
4. **Annotation versus observation.** A point OBB label can be more precise than independent observers can support from the image. Neither covariance of box shape nor an angle histogram measures that uncertainty. Native support, blur, contrast, object symmetry, and annotation policy have to be separated.
5. **Observation versus learning.** Standard stride-8 models can detect and improve sub-stride objects. DCFL is a direct empirical counterexample to the claimed stride-8 impossibility. Loss, assignment, representations, and image acquisition remain competing explanations.

The chain to measure is:

`native image -> resize/crop -> GT kept by loader -> candidate eligibility -> pre-conflict positives -> ownership -> weighted gradients -> decoded geometry/class scores -> top-k/cutoff -> optional NMS/tile fusion -> official matching/AP`.

A chain stage can fail together with another. A partition into percentages that sum to 100% is a bookkeeping convention, not a unique causal decomposition.

### 1.4 Two corrections to the supplied reusable facts

**[verified-code/math]** In the inspected `ultralytics==8.4.174` source, covariance smoothing is named **`floor`**, while `eps=1e-7` is a separate stabilization argument. `RotatedBboxLoss.floor=0.01`; assignment calls use the default zero floor. It is inaccurate to call the covariance floor `eps=1e-2`.

With feature coordinates divided by stride s, a 0.01 feature-squared floor represents `0.01*s^2` pixel-squared: 0.64, 2.56, and 10.24 at strides 8, 16, and 32. A 4-pixel square has axis variance `16/12=1.3333` pixel-squared. The numerical issue is real, but not proof of real-data AP loss.

For the same 4x4 box displaced by 1.5 pixels, source-extracted ProbIoU produces:

| Calculation | ProbIoU |
|---|---:|
| Pixel assignment, zero floor | 0.563909 |
| P3 regression, default floor | 0.635555 |
| P4 regression, default floor | 0.736118 |
| P5 regression, default floor | 0.845376 |

Even the one-line fixed-pixel floor leaves a **0.0051724** range across coordinate systems in this example because the source adds the same epsilon to determinant-related and dimensionless expressions. A stable solve/log-determinant Bhattacharyya calculation with consistently transformed covariance is invariant to numerical precision in the supplied test. Do not claim the floor patch alone proves exact unit invariance of the whole implementation. [Source `metrics.py:218`, `metrics.py:239`; `loss.py:225`; JSON `C1_*`]

## Gate 2. Adversarial prior-art and horizon search

### 2.1 Search contract

Live arXiv/Crossref metadata queries cover 2023-2026 mechanisms, with older foundational identities explicitly included. Responses, URLs, timestamps, hashes, failures, and query membership are saved. Commands:

```powershell
python search_prior_art.py
python search_prior_art.py --focused
python search_prior_art.py --mechanism
python fetch_frontier.py
```

The base query round uses 12 arXiv topic searches plus an ID batch, eight exact Crossref DOI checks, and seven Crossref bibliographic searches. Focused and mechanism rounds are recorded separately. Search results contain irrelevant hits and duplicate records; they are not a curated count of papers read. Broad queries sometimes miss acronyms because the formal title differs. A zero-result query is not evidence of absence. `DAC-DETR` could not be reliably resolved to an exact paper in the bounded searches; it remains an unresolved search target and is **not cited as a verified method**.

Cached full texts were reused where available. New method downloads were restricted to needed uncached sources. No owner data was sent to an external LLM service. Current novelty remains **not established**: this session read critical method sections, not all supplements/code/full texts in the field.

### 2.2 Closest collisions and refutations

| Prior, verified identity | Depth/locator used | What it occupies or refutes |
|---|---|---|
| ProbIoU, DOI `10.1109/TIP.2023.3348697`; arXiv `2106.06072` | Identity live; source mathematics and cached method | Gaussian/Hellinger box comparison is existing work. DOI year and volume year differ. |
| GWD, arXiv `2101.11952`; KLD, `2106.01883` | Identity live; cached method/equations | Gaussian geometric losses, sensitivity/scale arguments, and non-overlap optimization are established. Do not generalize one Ultralytics floor to these implementations. |
| NWD, `2110.13389`; RFLA, DOI `10.1007/978-3-031-20077-9_31` | Identity live; cached method/audit locators | Tiny-object Gaussian similarity and receptive-field label assignment already exist. NWD is not diagonal covariance smoothing. |
| DCFL/AI-TOD-R, `2412.11582`; DOI `10.1109/TPAMI.2025.3634161` | Cached method and Table II; identity live | Dynamic prior, Gaussian matching and coarse-to-fine filtering; standard strides can yield substantial tiny AP gains. |
| Gaussian assignment, DOI `10.1109/TGRS.2024.3430071` | Live metadata/abstract only | Size-balancing Gaussian assignment is occupied; exact overlap with a new formula requires deeper reading. |
| GauCho, `2502.01565` | Cached introduction, representation, decoding, experiments | Explicitly identifies non-injective square-to-Gaussian mapping and decoding ambiguity. Discovering this fact is not our contribution. It advocates ellipse evaluation; this proposal retains polygon OBB evaluation. |
| PIoU, `2007.09584` | Newly read method Section 3, Eq. 1-14 | Smooth pixel occupancy approximates OBB intersection/union and supplies gradients. "Preserve rectangle geometry" alone is already occupied. |
| PSC/PSCD, `2211.06368` | Identity/abstract and method skim | Periodic and square-like ambiguity through phase coding is prior art. A new sinusoidal angle penalty is not a frontier contribution. |
| H2RBox-v2, `2304.04403`; Point2RBox-v2, `2502.04268` | Identity and methods skim | Symmetry consistency, weak orientation supervision, Gaussian overlap/spatial layout. Paired HBB/OBB is not independent angle truth. |
| AQE, DOI `10.1038/s41598-025-31034-w` | Cached Methods, prior method audit | Mean/std angle prediction, angle-quality NMS, and aspect-adaptive loss. A size/AR gate plus uncertainty head is insufficient differentiation. |
| O2-DETR, `2603.15497` | Cached Section IV-B/D and ablations | Distributional angle/box refinement uses box scale. Calling it unconditionally size-blind is wrong. |
| TOLF, `2601.00617`; DN-TOD, `2401.08056` | Cached TOLF method; newly read DN-TOD methodology | Noise-robust localization, uncertainty-guided gradients, correction/reweighting for noisy tiny labels. Backup must establish observation-conditioned evidence beyond generic robust supervision. |
| GCD, `2510.27649` | Newly read Section III, Eq. 1-9 and protocol | Gaussian metric scale invariance and coupled localization optimization are explicit subjects. Metadata was verified; this does not certify every mathematical assertion in the paper. |
| GFL, `2006.04388`; Rank-DETR, `2310.08854` | GFL identity; Rank-DETR Section 3.3 in full at method level | Quality targets and localization-oriented matching/ranking are established. Rank-DETR explicitly compares quality-aware losses. |
| DEIM, `2412.04234`; D-FINE, `2410.13842` | Cached methods; DEIM MAL equation | MAL uses q^1.5, lowering q in (0,1). Distributional regression refinement is not new. |
| BUTR, `2610.33430` | Cached Section 5.1, Table 3 | Budget and query selection matter; MAL collapse is reported under its tiny-data setting. This does not prove universal MAL failure. |
| Relation DETR, `2407.11699` | Live identity/abstract | Explicit position relations already target interactions among predictions. Exact novelty collision remains unjudged without a full method read. |
| ReDHF, `2611.07994`; SMWG-DETR, DOI `10.1109/TGRS.2026.3655425` | Cached ReDHF method; SMWG metadata/abstract | High-resolution injection/train-only supervision and wavelet-guided fusion are occupied motifs. Exact architectures are not equated from abstracts. |
| IGOFormer, `2602.13728`; CLSC-DETR, `2608.21457` | Cached text and live identities; screening depth | Horizon checks for orientation-aware and tiny end-to-end designs; not used as quantitative causal evidence. |
| SCAHI, `2611.12657` | Cached v4 abstract/protocol screening | Resolution/tiling/fusion already receive dedicated analysis. A resizing gain is not sufficient novelty for R3. |
| TIDE, `2008.08115` | Identity and method screening | Error oracles and counterfactual diagnosis are prior art; our audit must specify its matching, interactions and limitations. |
| Kernel two-sample method, `0805.2368` | Live identity/abstract | Kernel mean discrepancy is classical mathematics. The proposed loss is not a claim to invent MMD or Fourier transforms. |

Additional horizon hits include GSDet (`2611.30602`, Crossref `10.24963/ijcai.2025/101`), Smooth Bounding Box (`2611.00676`), and annotation-uncertainty benchmark work (`2609.21822`). Their identities/abstracts were checked; they are leads rather than full-method exclusions of novelty. Exact titles and evidence files are in the saved results. The GSDet preprint deposit date must not be mistaken for the journal/conference publication date.

The OSCAR correction also matters: the verified DOI is `10.1109/TGRS.2023.3243062`, with preprint `2212.08472`; pseudo-box floors are prior art regardless of the prompt's shorthand year "2024."

## Gate 3. Four distinct candidate theses

All formulations below are proposals unless explicitly labeled as verified properties. They are alternatives, not modules to combine.

### C1. Coordinate-consistent Gaussian geometry

**Thesis.** The same physical localization error receives inconsistent training pressure because coordinate normalization changes the effective covariance regularizer; a common physical coordinate rule should remove this distortion across pyramid levels and detector families.

**Single mechanism.** For a rectangle B=(mu,w,h,theta), define

`Sigma(B)=R(theta) diag(w^2/12,h^2/12) R(theta)^T`,  
`Sigma_reg=Sigma+sigma_px^2 I`,  
`Sigma_feature=Sigma_reg/s^2`.

Use the same dimensionally consistent regularized distance wherever this particular experimental condition says it is used. In the first causal floor experiment, **change regression only**, keeping assignment fixed; otherwise two mechanisms change at once. The trivial control is `floor=0.64/s^2`, which exactly preserves the default P3 floor but is not an empirically estimated observation variance.

**Verified properties.** The ideal Gaussian Bhattacharyya expression uses a quadratic form and a log-determinant ratio, both dimensionless. Positive dimensions near 2 pixels and a nonnegative covariance floor give positive definite matrices. The implemented epsilon can still break coordinate invariance. The angle covariance derivative vanishes at w=h; correcting units cannot recover information discarded by a covariance representation. `verified_math.json` checks the derivative, floor values and coordinate scaling.

**Transfer.** A Gaussian-loss FCOS-O and an O2-DETR variant with the same audited Gaussian term are eligible tests. Standard Oriented R-CNN with a different loss is a negative/generalization control, not an affected implementation by assumption. No inference change.

**Direct AP route and limitation.** It can change learned geometry or relative score-localization alignment. Changing a similarity value alone does not change AP. If almost all relevant positives use P3, preserving the P3 floor gives almost no direct intervention on those examples.

### C2. Complete rectangular-support matching — PRIMARY

**One falsifiable thesis.** Under the unchanged polygon OBB endpoint, loss mismatch caused by collapsing a rectangle to Gaussian moments contributes materially to residual tiny-object localization errors, even after coverage, smoothing units, and the existing angle penalty are controlled. A loss that compares the entire rectangular support should improve geometry across a CNN and an oriented transformer without an inference module.

This is a claim about **the adequacy of a training surrogate for a fixed target**. It is not a claim that images identify all tiny angles or that every object is physically rectangular.

**Single formulation.** Let P_B be the uniform probability measure on the rectangle B, with characteristic function

`phi_B(omega) = exp(i omega^T mu) sinc((w/2) omega^T u_theta) sinc((h/2) omega^T v_theta)`,

where `sinc(z)=sin(z)/z`, including its continuous value 1 at zero. For a matched GT G, transform both boxes into G's translated, rotated frame and divide lengths by `l_G=sqrt(w_G h_G)`. The GT is fixed/detached. Then minimize

`L_support(B,G) = E_{omega ~ N(0, kappa^-2 I)} |phi_B'(omega)-phi_G'(omega)|^2`, with `kappa=0.5`.

This is one Gaussian-kernel discrepancy between **uniform rectangular measures**, computed in normalized coordinates. It is neither a Gaussian box distribution nor a new confidence head. The implementation replaces the regression overlap term, retaining the original assignment, classification, L1/DFL and angle terms in the first experiment. Those inherited terms are controls held fixed, not newly proposed modules.

**Implementation.** Deterministic 24x24 Gauss-Hermite quadrature, 576 frequency points per matched pair; positive pairs are chunked to bound memory. Compute in FP32 outside mixed precision; verify sensitive derivatives in FP64. The independent variables are ordinary decoded OBB parameters, so a YOLO head, FCOS-O head, Oriented R-CNN ROI box, or O2-DETR decoded rectangle can all supply them. No new prediction, decoder, feature map, or postprocessing operation is required at inference. Training overhead remains unprofiled.

**Why the population formulation distinguishes shapes.** With a Gaussian spectral density positive everywhere, a zero integral requires equal continuous characteristic functions, hence the same uniform rectangle measure. This identifies the same rectangle up to its true parameter symmetries: theta+pi, or swapping w/h with theta+pi/2. A square is invariant under pi/2, not arbitrary rotation. This is standard characteristic-function/kernel reasoning, not a new theorem attributed to this project. A finite quadrature does **not** inherit a universal injectivity guarantee.

**Dimension and limit checks.** Frequencies and coordinates are dimensionless after the common GT normalization. Translating, uniformly rescaling, or jointly rotating both boxes leaves the implemented loss unchanged up to numerical precision; the target-frame quadrature avoids arbitrary global-axis dependence. As w,h approach 2 pixels, normalization remains finite. At AR=1 the support remains orientation-sensitive except at its actual symmetries; stationary points still exist. Gradient-check and symmetry tests passed.

**A concrete metric mismatch.** Two coincident 2x2 squares separated by 45 degrees have identical covariance, Gaussian Bhattacharyya distance 0, and polygon IoU **0.7071068**. Thus Gaussian equality does not imply a TP at IoU 0.75. This is already discussed by GauCho and related work; our possible contribution is the prevalence/causal consequence and a better controlled remedy, not discovery of the counterexample.

**Executed checks and self-falsification.**

| Check | Observed result and meaning |
|---|---|
| Unit, joint-rotation, translation, w/h-swap invariance | Passed at approximately machine precision on specified examples |
| Finite derivatives, short side 2-12 and AR in {1, 1.000001, 1.25, 1.6, 3} | Passed; not a global convergence proof |
| Three direct box-optimization examples | Polygon IoU 0.5576 -> 0.9956, 0.7995 -> 0.9994, 0.6432 -> 0.9979 |
| Single-GT AP50:95 on those artificial examples | 0.2/0.6/0.3 -> 1.0; this is explicitly not detector AP |
| Rejected draft implementation | 8x8 quadrature at kappa=0.25 had large integration errors; it was discarded |
| Final 24x24 versus 48x48, 1,000 sampled pairs | Maximum absolute discrepancy 0.00001751; 95th percentile about 9.3e-9 in the declared stress domain |
| Does every descent step improve polygon IoU? | **No. 39/1,000 small steps decreased polygon IoU.** Counterexamples are saved. |
| Exact 45-degree square perturbation | Angle derivative is effectively zero at this symmetric stationary configuration; no claim of nonzero gradient everywhere |

The formula has a direct geometry route to AP, but neither the MMD ordering nor its gradient is identical to polygon IoU. The strongest implementation-independent control is differentiable rotated-IoU/PIoU under the same matching and training budget. If that control is equivalent or better, the proposed loss is not needed.

### C3. Exclusive localization-quality ranking

**Thesis.** A large part of tiny AP loss is incorrect ordering among localized positives, background predictions and duplicates, rather than absent candidates. Training the existing score to reflect distinct valid matches should improve AP without changing geometry or inference complexity.

**Single mechanism proposed for evaluation.** Freeze a one-to-one association for target construction and define an AP-threshold quality target

`q_i = 1[i is the designated representative] * (1/10) sum_{tau=0.50:0.05:0.95} 1[IoU_polygon(B_i,G_i) >= tau]`.

Train the existing class logit with a proper soft-target BCE (or a declared quality-loss control), stop-gradient through q. This is a ranking intervention, not a monotonic post-hoc score transform. The discontinuity of the target is intentional and has no geometric gradient; it must not be advertised as a smooth box loss. It can be applied to selected CNN predictions or Hungarian query matches without additional inference parameters.

**Verified mathematics.** For fixed retained boxes/classes and stable ties, strictly monotonic score transforms preserve AP. The toy rank example improves AP only when relative ordering changes. Duplicate qualities [0.99,0.98,0.70] attached to GT identities [A,A,B] give only one distinct GT in top-2; [A,B] gives two. Naive best-IoU reranking is therefore not an exact AP ceiling. At w,h=2 and AR=1, polygon overlap and soft-target BCE are defined, but infinitesimal threshold crossings can still change targets sharply.

**Fatal issue.** Quality-aware scores, localization-oriented matching and representative selection are substantially occupied by GFL/VFL-style objectives, Rank-DETR, DEIM and relation/de-duplication work. A threshold-averaged target or different exponent alone does not establish a new scientific thesis. The proposed target can also amplify noisy-label discontinuities. Reject as this project's flagship; keep oracle ranking as a diagnostic.

### C4. Observation-conditioned annotation-risk supervision — BACKUP

**Thesis.** Conditional on class, scene, size and aspect ratio, the reliability of an OBB label depends on native visual evidence, and treating all recorded boxes as equally precise induces avoidable localization error. The claim fails if shape/size-only rules or simple annotation cleaning explain the entire effect.

**Single mechanism.** Estimate a distribution Q_j over admissible OBBs from an independent, blinded annotation subset and measured observation variables z_j. Minimize the expected original polygon-localization risk:

`L_obs(B,j)=E_{G~Q_j(. | image, recorded_label,z_j)} [1-IoU_polygon(B,G)]`.

Use a finite mixture `sum_k pi_jk L_rIoU(B,G_jk)`, with nonnegative weights summing to one, and a differentiable rotated-IoU implementation. The distribution belongs to annotation/observation uncertainty, **not** box-shape covariance. No uncertainty head or rejection action is required at inference. Ports are the same matched decoded boxes in CNN/transformer losses, but Q must come from appropriate training data for each domain.

If all reannotations agree, Q collapses to a point and the mechanism reduces to ordinary polygon supervision. The risk lies in [0,1] for positive-area rectangles, including 2x2 and AR=1. Representation symmetries are handled by polygons. Near-square appearance need not be uninformative, so Q must not be artificially isotropized by an AR rule.

**Verified counterexample to overclaiming.** A symmetric two-label translation mixture can have a lower expected IoU risk at one mode than at the coordinate mean. A posterior-risk optimum need not agree with the one arbitrary point label used by the benchmark. The supplied script computes this example; there is no guarantee that marginalization improves official AP. Both original-label and independently adjudicated evaluation are required, with the original benchmark kept primary for comparability.

**Why it remains conditional.** DN-TOD, TOLF, AQE, H2RBox-v2 and Point2RBox-v2 make generic uncertainty/reweighting weak novelty. The remaining possible distinction is independent evidence that observation provenance predicts annotation-risk beyond size/shape, with a corresponding intervention that transfers. Paired AI-TOD-v2/R labels cannot supply that evidence by themselves. A 150-300-object independent reannotation pilot is a new human-data dependency, not an already available asset.

## Gate 4. Hostile review and lock

### 4.1 Five-axis adversarial decision

| Candidate | Closest collision | Trivial/confound attack | Honest AP headroom assessment | Generality / clean data | Colab feasibility | Decision |
|---|---|---|---|---|---|---|
| C1: Gaussian units | ProbIoU/KLD/GWD, GCD, prior audit's fixed-pixel control | One-line floor fix; epsilon; loss/LR rescaling; most positives may be P3 | Unknown. No evidence it reaches +1.5 AP; small affected mass can kill it immediately. | Only audited implementations sharing the mismatch; SODA-A/DOTA valid for matched comparisons | Very cheap causal check | **REJECT flagship**, mandatory control |
| C2: complete support | GauCho square ambiguity, PIoU/rIoU, PSC, classical kernels | Existing angle term may already solve it; loss scale, quadrature, exact overlap may explain everything | No forecast. Require >=3.0 pp overall and >=6.0 pp vt geometry-oracle opportunity before training; these are design gates. | A common decoded-box objective can cross CNN/query families; standard OBB endpoint retained | No inference cost; 576-frequency training cost must be profiled | **LOCK #1 for falsification**, novelty unproven |
| C3: exclusive quality ranking | GFL, Rank-DETR, DEIM, relation methods | q exponent/tuning, query budget, retained-set changes; duplicates invalidate naive oracle ceiling | Could be large in a diagnostic, but a ceiling is not a learnable gain or a new method | Applicable across families; preserves OBB endpoint | Cheap scoring target, but noisy targets/matching can destabilize | **REJECT proposed flagship** on collision + inadequate unique mechanism |
| C4: observation-conditioned risk | DN-TOD, TOLF, AQE, weak supervision | AR/size weighting, cleaned labels, observer bias; Q may hurt official point-label AP | Unknown until independent disagreement and label intervention are measured | Potentially broad; needs source-specific annotation audit, not woX table comparisons | Low model overhead, real annotation/calendar cost | **LOCK #2 conditional pivot only** |

### 4.2 What would actually make #1 interesting at Q1 level

It would require a reproducible finding beyond a new loss name: **the amount and type of Gaussian-to-polygon mismatch predicts which tiny-object errors are recoverable across systems, and a support-preserving intervention wins against strong controls where that prediction says it should.**

Three necessary attacks must fail before making that claim:

1. **Already solved:** vanilla YOLO angle loss, a scalar angle-gain change, or differentiable polygon IoU eliminates the effect. Then reject the method advantage, even if the diagnostic is useful.
2. **Wrong bottleneck:** joint geometry oracle has little headroom, or almost all misses have no useful raw decoded geometry even after score/cap checks. Do not rescue C2 with P2, wavelets, denoising, or an auxiliary teacher.
3. **Wrong generality:** improvement only occurs in the pinned YOLO implementation and disappears in FCOS-O or the oriented transformer. Then report a library-specific optimization result, not a cross-paradigm law.

The suggested +1.5 to +3.5 AP ambition is an eventual **success target**, not an expectation inferred from these checks. Converting half of a 3.0-point geometry opportunity would give 1.5 points arithmetically; nothing establishes that conversion rate. Medium-object noninferiority is a separate constraint, not a gain to average away.

### 4.3 Lock and pivot discipline

The lock is C2 only. Keep assignment, feature resolution, decoder, query count, detach and supervision multiplicity fixed during its causal test. C4 is opened only on valid empirical falsification, not when C2's CI is merely wide or an environment fails. If C4 lacks independent annotation evidence, STOP research expansion and finish the honest C11 diagnostic study. Do not force a Q1 story from a negative screen.
