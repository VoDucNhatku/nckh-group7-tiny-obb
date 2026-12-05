# Q1 Direction Proposal v4 (after round-3 critique) — candidate for lock

## Round-3 fixes merged (all verified by derivation)
- L1 (axis-aligned envelope) dropped: angle-dependent, not nested with L2.
- L2 redefined in the GT frame (own-axis rotation changed the centre-offset direction).
- L0 redefined with GT shape so thresholds match the protocol.
- GT-switching across levels is reported and checked against Hungarian matching.
- Orientation claims restricted to AR >= 1.5; AR bins < 1.3, 1.3-1.5, >= 1.5 reported.

## E1'' — GT-shape substitution ladder (same detections, same thresholds)
For prediction p = (cx_p, cy_p, w_p, h_p, th_p) and GT g = (cx_g, cy_g, w_g, h_g, th_g), define three IoUs, each fed into the unchanged protocol AP evaluator (same-class, score-ordered greedy, IoU 0.5:0.95, per size bin and AR bin):
- IoU_L0(p,g) = OBB_IoU( (cx_p, cy_p, w_g, h_g, th_g), g ) — centre error only.
- IoU_L2(p,g) = max over k in {0,1} of OBB_IoU( (cx_p, cy_p, w_p', h_p', th_g + k*90deg), g ), where (w_p', h_p') = (w_p, h_p) for k=0 and (h_p, w_p) for k=1 — centre + side lengths, GT angle, 90-degree equivalence handled. By construction L2 >= L3 in the k matching the canonical swap.
- IoU_L3(p,g) = OBB_IoU(p, g) — protocol metric.
Attribution for each bin: centre loss = 1 - AP_L0 (normalised to GT-as-prediction = 1), size loss = AP_L0 - AP_L2, orientation loss = AP_L2 - AP_L3 (claimed only for AR >= 1.5).
Controls: (a) GT-ID switch rate of TPs between levels; recompute with Hungarian matching on IoU matrices and report both; (b) unit tests: GT-as-prediction gives 1 at all levels; synthetic centre-only, size-only and angle-only jitter each appear only in its own term; 90-degree relabelled GT gives identical L2/L3; (c) all canonicalisation done on long edge with angle mod 180.
Inputs: inference from Drive `last.pt` of C0 24/48 ep, seeds 29/43/61, e2e + nms, polygons + scores saved (current code saves none). Smoke on one checkpoint first; measure runtime before scaling.

## Pre-declared reading for vt (AR >= 1.5 for orientation)
- Centre loss dominant -> sampling/stride hypothesis: corrected H-S (stride-scaled floor, 800-based prior, batch-matched, 48 ep).
- Size loss dominant -> size regression/representation track.
- Orientation loss dominant on elongated vt -> size-conditioned orientation track vs ProbIoU, KLD/GWD and AQE-style controls; account for H2RBox-v2 provenance of angles.
- If 24->48 ep changes one term but not others, that term is convergence-limited (report with seed CIs).

## Honest venue reading
As scoped (one detector family, one dataset, metric-style diagnostic) the critic and I agree the ceiling is Q2-Q3 territory, not Q1 (no band assigned; ledger C-19/C-21; ledger target Q3-Q4). A Q1 attempt additionally needs: a heterogeneous second detector family (e.g. Oriented R-CNN or a DETR-OBB via mmrotate), a second dataset with verified scene independence, and a non-trivial fix for the dominant term that beats strong tiny-OBB baselines with CI excluding 0, plus full reads of NWD, DotD, RFLA, GWD, KLD, AQE, O2-DETR.
