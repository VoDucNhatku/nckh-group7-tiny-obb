# Q1 Direction Proposal v2 (after round-1 critique; orchestrator Claude Opus 5.5, critic Gemini 4 Hydrogen)

## Changes from v1 (verified against files)
- A2 corrected: runtime gap is hardware, not instrumentation (C0 in stage3: 6,859.7 s s29 vs 3,807.2 s s43, CORE_SUMMARY L28/L208). Cross-pipeline confound stays (init hashing scope, seeding point, no in-pipeline C0 in pilot).
- SRO2O design confound confirmed: router reads non-detached f_p3 (q1_step2_modules.py L667), split_loss back-propagates into P3/neck. SRO2O dropped (failed the Step-2A hard gate anyway).
- Dense_P2 prior bias uses 640 not 800 (q1_step2_modules.py L424); Dense_P2 under A2 16 px floor at stride 4; C0_hires1120 changes batch 16->8. H-S runs as designed are not decisive.
- The three-way trichotomy is dropped. Existing evidence already says AP_vt is localization-limited, not detection-limited: C0 round-1 replay vt rec50_opt 0.583 vs rec75_opt 0.064 (ROUND1_RAW_REPLAY_DIAG.json L62/L65); M5 vt (H2Q arm) center error 1.54 px, mean |log wh| error 0.649, angle error 27.1 deg, mean IoU 0.53 (DIAG_V3 M5). Twin suppression explains only replacement failures (C0 dup_fp 8.4 % of detections), not C0's low AP.
- Law 1 kept only as a scoped observation (detached o2o branch in dual assignment, no local-max module) for the discussion section, not the main contribution. Law 2 restated as "no detected change, CI [-1.46, +1.40]".

## Narrowed research question
For one-stage oriented detectors on tiny objects (< 8 px), which component of the box (centre, size, angle) causes the collapse between IoU 0.5 and 0.75, and is the missing precision present in the image (recoverable by resolution) or absent (label/identifiability ceiling)?

Why this can be Q1-relevant if the evidence holds: it decides whether the field should spend effort on resolution/stride (P2 heads, SR, zoom), on size/angle regression, or on metrics/labels for tiny OBB. It ties to C-19 R1 (geometric reliability) and gives a transferable, falsifiable prediction per component.

## Experiment E1 (first, zero training, about 1 GPU-hour)
On existing C0 checkpoints (24 ep and 48 ep, seeds 29/43/61), val woX, e2e and nms heads:
1. AP25/AP50/AP75 per size bin (vt/t/s/m).
2. Component oracle on matched pairs (IoU >= 0.1 to its GT): replace predicted (cx,cy), then (w,h), then theta with GT values, one at a time and pairwise; recompute AP_vt and AP75_vt. Matching recomputed after replacement; duplicates kept.
3. 2x tiled-zoom inference (upsample 400x400 crops to 800, stitch, standard eval; plus crop-only no-upsample control to separate tiling from scale).
4. Report by aspect-ratio bin (near-square vs elongated) because angle error is IoU-irrelevant for squares.

Pre-declared reading (signs):
- If (cx,cy) oracle gives the largest AP75_vt gain AND 2x zoom raises AP_vt by >= +2 pp: stride/quantization is real -> run a corrected H-S (stride-scaled floor, 800 bias, batch-matched, 48 ep).
- If (w,h) or theta oracle dominates and 2x zoom gives <= +0.5 pp: precision is not recoverable by resolution in this setup -> label/identifiability study (angle identifiability vs size and aspect ratio; evaluation sensitivity; C-17/C-19 thread).
- If zoom helps but no single component dominates: interaction; report as such, no single-cause claim.
Known caveat: zoom of a model trained at native scale has a blur/domain shift, so a null zoom result is weaker evidence than a positive one.

## After E1
One targeted fix family chosen by E1, with matched controls and 3 seeds; generality on a second dataset only after verifying scene independence from AI-TOD-R sources; larger model (YOLO26s) to rule out nano capacity; competitive context table (DCFL, Oriented R-CNN numbers on AI-TOD-R from published work, labelled as published).

## Venue
Venue band: unassigned (C-19/C-21); the ledger's recorded user target is Q3-Q4 and the new Q1 request is a scope change to record. A Q1 attempt would need E1's component finding replicated across seeds, a second dataset and a second model size, plus a fix or evaluation change that alters conclusions with CI excluding 0, and full reads of NWD/DotD, DeFCN, OneNet, QueryDet, DCFL.
