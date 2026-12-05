# Q1 Direction Proposal v1 (drafted by orchestrator, Claude Opus 5.5) — for independent critique

Project: tiny oriented object detection, YOLO26n-OBB (ultralytics 8.4.174), AI-TOD-R without xView, train 8,426 / val 936, val only, test untouched. COCO-pretrained `yolo26n.pt` init. 24 ep default.
Ledger scope: venue band unassigned (C-19/C-21). C-21 records the user's earlier target "Q3-Q4 journal"; the user now asks for a Q1 direction (scope change, must be recorded).

## A. Reviewer-style assessment of where the project stands

A1. No intervention beats the vanilla baseline C0 (13.914 ± 0.195 % e2e AP, seeds 29/43/61, 24 ep). Seven P3-P5 loss/assignment/clipping arms are null or harmful (STAGE3_35RUN_AUDIT_AND_STEP2_PLAN.md §2). Step-2A pilot (seed 29 only): P2_feat 13.800 % (null), SRO2O_k768 13.250 % (-0.79 pp vs C0_s29 14.038, AP_vt 4.65 vs 5.81, AP_m 29.86 vs 34.74, GFLOPs 11.49 vs ~6.4). Dense_P2 and C0_hires1120 never finished.

A2. Confound found in the pilot (new): pilot arms run in `stage4_step2_train.py`; the C0 reference comes from `stage3_train.py`, which wraps `trainer.optimizer_step` with instrumentation and patches `E2ELoss.__init__` / `v8OBBLoss.__call__` (stage3_train.py L158-L328). C0 train time 6,859.7 s vs P2_feat 2,588.2 s. Init hashes are computed differently (stage3: full model; stage4: backbone[0..10]). `stage4_step2_train.py` has a `C0` arm spec that the pilot did not run. So every pilot delta is cross-pipeline, single seed.

A3. "Law 1" (detached dense o2o needs linear BCE in N_near) is stated too broadly. Counter-examples recalled and checked at summary depth only (needs full read): DeFCN (CVPR 2021, POTO + 3D Max Filtering) and OneNet (ICML 2021, classification cost in matching) train dense one-to-one heads with focal loss (same p^gamma negative form) and are NMS-free. DeFCN needs 3DMF, an explicit local-peak module, which is itself a twin-suppression mechanism. Defensible scope: YOLOv10/YOLO26-style dual assignment with a detached o2o branch and no local-max module. Also, the "causal proof" C0_stratified_neg is not a clean test: it changes far-negative weight on BCE (and makes e2e_sec 1.45x worse, AP -0.095); it never applies VFL selectively to near vs far. The clean test is a 2x2 (near: BCE/VFL) x (far: BCE/VFL).

A4. "Law 2" (AP_vt flat from 24 to 48 ep proves the sub-stride resolution bottleneck) overreaches. Observed: AP_vt -0.029 ± 0.575 pp, 95 % CI [-1.458, +1.399] on 3 seeds, which is "no detected change", not "flat". The alternative explanations are not excluded: (i) IoU sensitivity at < 8 px (AP is averaged over IoU 0.5:0.95; a 1 px offset on a 6 px square gives IoU 0.71) is a known issue that NWD/DotD (AI-TOD authors) already document; (ii) annotation noise at < 8 px; (iii) recall-limited vs localization-limited is not separated (no AP50_vt reported). The pilot also contradicts the naive form of the stride story: both P2 variants lowered AP_vt on seed 29.

A5. Q1-level gaps: one detector (nano), one dataset, short schedule, no positive method, novelty of every claim at abstract/summary depth except OSCAR/MCSA/YOLO26/O2-DETR/AQE. A Q1 journal (e.g. IEEE TGRS, ISPRS JPRS) would see this as a careful negative-result study on one setting.

## B. Proposed direction

Reframe from "find a module that beats C0" to a mechanism paper:
"What limits NMS-free one-to-one detection of tiny oriented objects: duplicate suppression, localization precision, or sampling stride?" with a principled fix only after the decomposition points at one cause.

Three falsifiable hypotheses, each with a cheap decisive test:

H-S (stride): AP_vt is limited by the P3 stride. Test: in-pipeline C0, C0_hires1120, Dense_P2 at seed 29 (then 43). Prediction if true: C0_hires1120 and Dense_P2 raise AP_vt by >= +1 pp over in-pipeline C0 and AP50_vt rises too. If both stay within +-0.5 pp, H-S is rejected.

H-L (localization/metric): AP_vt is limited by IoU-sensitivity of tiny boxes, not detection. Test (no training): re-evaluate existing C0 24 ep and 48 ep checkpoints with per-size AP50, AP75 and an NWD-matched AP; plus a label-only oracle: perturb GT corners by +-0.5/1 px and compute the AP_vt ceiling. Prediction if true: AP50_vt is high and rises with epochs while AP_vt[.5:.95] does not; oracle ceiling is close to observed.

H-T (twin suppression): the e2e penalty of weakened negatives comes from N_near. Test: 2x2 factorial (near BCE/VFL) x (far BCE/VFL), 2 seeds, plus M3 decomposition (dup_fp, far_bg_fp, e2e_sec). Prediction if true: only arms with VFL on near explode dup_fp and e2e_sec.

Generality plan (only after decomposition): second dataset (SODA-A, scene-independence to be verified), a second NMS-free family (YOLOv10-style HBB on AI-TOD-v2 same images, or a DETR OBB), a larger scale (YOLO26s), 3 seeds, scene-clustered bootstrap, one final locked test evaluation.

Possible principled fix (conditional): if H-L holds, a size-aware localization target/metric-consistent loss (but NWD/DotD/KLD/GWD prior art must be beaten); if H-T holds, a learned local-peak suppressor for the detached o2o branch (compare to DeFCN 3DMF); if H-S holds, resolution allocation (compare QueryDet, Dome-DETR, CSCWD).

## C. Budget estimate
H-L: CPU/1 GPU-hour (re-eval only). H-S: 3 runs x ~45-100 min on L4 at seed 29, ~5-6 h; plus seed 43 ~5-6 h. H-T: 4 arms x 2 seeds x ~45 min ~ 6 h. Total first loop ~ 18 GPU-hours.

## D. Venue
Venue band: unassigned (C-19/C-21). A Q1 submission would need, at minimum: the decomposition replicated on >= 2 datasets and >= 2 detector families, a fix that improves the identified bottleneck with CI excluding 0, and full-text reads of DeFCN, OneNet, NWD/DotD, DEIM, QueryDet, Dome-DETR, MFN-Net, ARA, CDCEDet.
