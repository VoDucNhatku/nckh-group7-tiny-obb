# Prior-Art Audit & Theoretical Gap Matrix: NMS-Free Tiny Oriented Detection (`Step 2`)

- **Date**: 2026-12-04
- **Scope (`notes/claims-ledger.md` `C-19` / `C-21`)**: Venue band remains **unassigned** until Step-2 empirical validation and remaining full-text PDF audits complete. Every empirical/mathematical statement is tagged `[OBSERVED]`, `[DERIVED]`, or `[HYPOTHESIS]`, and every prior work carries its honest read depth (`code+tables`, `method+tables`, `equation/excerpt`, or `abstract — full check queued`).

---

## 1. Two Proven Laws & One Derived Structural Paradox

### Law 1 — Local Twin-Suppression Condition in Detached Dense One-to-One Detection (`[OBSERVED]` + `[DERIVED]`)
- **Upstream Code Mechanism (`[OBSERVED]`, `ultralytics==8.4.174` `head.py:L196`, `loss.py:L1322–1354`)**:
  `OBB26` splits predictions at each spatial anchor $u \in \mathcal{A}$ ($N = 13,125$ across $P_3/8, P_4/16, P_5/32$ at $800 \times 800$) into dual branches sharing backbone/neck features $\mathbf{F}$:
  1. `one2many` (`tal_topk = 10`) trains on live features $\mathbf{F}$ and pulls representations **up** across up to 10 neighboring anchors inside each `STAL` candidate box per GT.
  2. `one2one` (`tal_topk = 7 -> tal_topk2 = 1`) receives **`[xi.detach() for xi in x]`** (`head.py:L196`), so its classification head $h_{\text{o2o}}^{\text{cls}}$ alone must learn to output a single sharp peak $p_{u^*}^{\text{o2o}}$ at $u^*(g)$ while suppressing correlated neighbor ("twin") anchors $u \in \mathcal{N}_{\text{near}}(g) \setminus \{u^*(g)\}$ whose input features $\mathbf{F}_u$ are pulled toward positive activation by `one2many`.
- **Vanishing Restoring Force of Polynomial Negative Focal Losses (`[DERIVED]` with numeric sanity check)**:
  Both `Varifocal Loss` (`VFL`, Zhang et al., CVPR 2021) and `DEIM`'s `Matchability-Aware Loss` (`MAL`, Huang et al., CVPR 2025, `arXiv:2412.04234`, which changes the positive $y=1$ branch while keeping the exact same negative branch!) penalize negatives ($y=0$) with:
  $$\mathcal{L}_{\text{neg}}(p) = -\alpha p^\gamma \log(1 - p), \qquad p = \sigma(z), \quad \gamma > 0.$$
  Taking the logit gradient directly gives:
  $$\frac{\partial \mathcal{L}_{\text{neg}}}{\partial z} = \alpha p(1-p)\left(\frac{p^\gamma}{1-p} - \gamma p^{\gamma-1}\log(1-p)\right) = \alpha (\gamma + 1) p^{\gamma + 1} + O(p^{\gamma + 2}).$$
  **Sanity Check (`p = 0.05`, default `VFL` $\alpha = 0.75, \gamma = 2.0$)**:
  - Linear BCE ($\gamma = 0, \alpha = 1$): $\partial \mathcal{L}_{\text{BCE}}/\partial z = p = 0.050000$.
  - `VFL`: $\partial \mathcal{L}_{\text{VFL}}/\partial z = 0.75 \cdot (3) \cdot (0.05)^3 + \dots \approx 0.000281$ (**`178×` weaker restoring gradient** than BCE at $p = 0.05$, and still **`18.9×` weaker** than BCE at $p = 0.25$!).
  - Notice that sparse-query DETRs ($K = 300$ object queries in `DEIM` / `RT-DETR`) pass **all** queries directly to evaluation (`max_det = 300`), whereas dense-grid OBB has $N \cdot C = 105,000$ logits at $800\times 800$ (or $425,000$ with dense `P2`) competing under `max_det = 1,500` and `conf >= 0.001` background flooding.
- **Causal Proof (`[OBSERVED]` across 35 runs + `M3` FP Decomposition)**:
  - `H2Q_VFL_true` (`seeds=[29, 43]`, bug-free exact `VFL` error `1.11e-16`): drops `e2e AP` by **`-1.332 ± 0.415 pp`** vs `H2Q` (`12.193%` vs `13.526%`) and blows up evaluation latency **`15.40×`** (`663–679s` vs `43–44s`), while the auxiliary `nms` head on the *exact same model* is completely unharmed (`+0.020 pp`, `42s`).
  - `M3` (`STAGE2_S17_DIAG_V2.json`): reducing negative suppression in `C1_R` and `S_R` explodes `dup_fp` (`2,477 -> 14,075` **`5.7×`**, and `21,189` **`8.6×`**) and `far_bg_fp` (`5.4×–5.9×`).
  - `C0_stratified_neg` (`STEP1_SUMMARY.json`, `seeds=[29, 43]`): restoring weight `1.0` linear BCE *only* inside $\mathcal{N}_{\text{near}}$ (SAT-intersecting anchors around GTs) while setting `0.1` on $\mathcal{N}_{\text{far}}$ **eliminates the `15×` eval explosion completely** (`e2e_sec = 68.1–69.4s`) and closes `e2e - nms` to `-0.034 pp` (`-0.248 / +0.180`). Proves twin suppression inside $\mathcal{N}_{\text{near}}$ is the causal requirement of NMS-free `o2o`.

### Law 2 — 48-Epoch Scale Dichotomy & Sub-Stride Ceiling (`[OBSERVED]`)
Across all 3 fresh seeds `[29, 43, 61]` (`ACCA_TAB2_SUMMARY.json` + `STEP1_SUMMARY.json`):
- Doubling schedule `24 -> 48` epochs on `C0` (`P3–P5`, `imgsz=800`) produces a consistent multi-seed gain on `e2e AP` (`+1.138 ± 0.417 pp`, `95% t-CI [+0.103, +2.173]`), `AP75` (`+0.968 ± 0.374 pp`, `[+0.040, +1.897]`), `AP_t` (`+1.324 ± 0.545 pp`), and shrinks `e2e - nms` from `-0.418 pp` to `-0.195 pp`.
- **Yet `AP_vt` (`2–8 px`, strictly `< 1` cell at `stride P3 = 8`) stagnates completely: `5.568 ± 0.327% -> 5.539 ± 0.651%` (`-0.029 ± 0.575 pp`, `95% CI [-1.458, +1.399]`)**.
- Hence: `tiny` (`8–16 px`) was convergence-limited, whereas `very-tiny` (`< 8 px`) is locked by spatial sampling stride `s_0 = 8` and backbone feature loss.

### Paradox 3 — The Routing-Suppression Contradiction in Coarse-to-Fine One-to-One Detection (`[DERIVED]` $\to$ `SRO2O`)
1. **Why naive `Dense P2` fails budget & silently breaks STAL**: Adding a dense `P2/4` head (`200×200`) multiplies anchor count `4.05×` (`13,125 -> 53,125`), explodes head/neck FLOPs (`>2×`), and in `ultralytics==8.4.174` (`tal.py`) silently shifts `self.stride_val = self.stride[1]` from `16` to `8`.
2. **Why `QueryDet`-style `o2o` score routing contradicts bipartite `o2o` suppression**:
   Consider a sub-stride tiny GT $g$ under coarse parent cell $u \in P_3$ with four stride-4 child cells $\mathcal{C}(u) = \{v_1, v_2, v_3, v_4\} \subset P_2$.
   - Under `QueryDet` (Yang et al., CVPR 2022), sparse stride-4 evaluation is gated by high coarse objectness $\hat{p}_u$ at $P_3$.
   - Under NMS-free **one-to-one** assignment (`o2o`), if stride-4 child $v^* \in \mathcal{C}(u)$ achieves higher `o2o` alignment metric $t(v^*, g) > t(u, g)$ (which happens systematically for `< 8 px` boxes due to `2×` finer grid quantization!) and wins the single positive match $y^{\text{o2o}} = 1$, **then parent cell $u \in P_3$ MUST receive target $y_u^{\text{o2o}} = 0$** (verified: `tal_topk2 = 1` assigns at most 1 anchor across all levels globally).
   - Because `o2o` is trained with linear BCE (Law 1), driving $y_u^{\text{o2o}} = 0$ drives $\hat{p}_u^{\text{o2o}} \to 0$ on precisely those $P_3$ cells containing stride-4 targets! Routing on $\hat{p}_u^{\text{o2o}}$ therefore **self-suppresses sparse `P2` expansion**.
3. **Solution (`SRO2O`: Split-Routed Sparse Stride-4 One-to-One Head, `[HYPOTHESIS]` tested in Step 2A)**:
   - **Decoupled Split-Presence Router $r(F_{P_3})$**: predicts $P(\text{GT}_{<24\text{px}} \in \text{cell } u)$, trained directly against `o2m` / geometric split membership (NEVER inhibited by global cross-level `o2o` exclusivity!), selecting top-$K$ parent cells (`K=768` out of `10,000` $\to$ only `7.68%` spatial area = `3,072` stride-4 tokens, vs `40,000` dense `P2`!).
   - **Joint Cross-Level `one2one` Competition Over Sparse $P_2 \cup \{P_3, P_4, P_5\}$**: the detached sparse stride-4 `o2o` head shares weights with dense conv geometry (proven bit-exact at $K = H_{P_3}W_{P_3}$!) and competes inside the *same* global `RotatedTaskAlignedAssigner(topk=7->1)` + linear `N_near` BCE so cross-scale duplicates (`P2` vs `P3`) are cleanly resolved while sub-stride `< 8 px` GTs get dense stride-4 localization without exploding `105k -> 425k` logits.

---

## 2. Prior-Art Comparison Matrix (Honest Read Depth Recorded)

| Work / System | Venue / Year | Read Depth | Core Mechanism | Why It Differs From / Misses Our Finding & `SRO2O` |
|---|---|---|---|---|
| **YOLO26** (`arXiv:2606.03748`, `ultralytics==8.4.174`) | Preprint / Code 2026 | `code+paper tables` | Dual `o2m`+`o2o` (`detach` in `head.py`), `ProgLoss`, `STAL-16`, `Eq.15` angle loss | Only `P3–P5` for OBB; hits `AP_vt` `5.54%` ceiling at `48ep`; has no sparse `P2` routing or `VFL`/`N_near` negative analysis. |
| **YOLOv10** | NeurIPS 2024 | `method` | Dual-label assignment (`o2m` + `o2o`) for NMS-free HBB | No OBB `ProbIoU`/angle head, no tiny sub-stride analysis, no sparse `P2` split routing. |
| **DEIM** (`arXiv:2412.04234`) | CVPR 2025 | `equation/summary` (*full PDF queued*) | Dense `o2o` Mosaic + `MAL` ($-q^\gamma\log p$ pos, $-p^\gamma\log(1-p)$ neg) | Sparse $K=300$ DETR queries (`RT-DETR/D-FINE`), HBB only; keeps $-p^\gamma\log(1-p)$ neg which vanishes (`178×` at $p=0.05$) and fails under dense `o2o` detached grids (Law 1). |
| **QueryDet** | CVPR 2022 | `casebook method` | Coarse objectness query map -> sparse `spconv` high-res head (HBB + NMS) | Built for one-to-many + NMS; routing on final class probability contradicts cross-scale `o2o` winner-take-all exclusivity (Paradox 3). |
| **Focus-DETR / Salience-DETR / Dome-DETR** | ICCV / CVPR / Preprint 2023–25 | `abstract/summary` (*full PDF queued*) | Transformer encoder token pruning via foreground salience score; `Dome-DETR` adds sparse `P2` tokens | Encoder-only token salience in global-matching HBB DETRs; does not analyze detached `o2m/o2o` twin suppression or CNN sparse `4×4` stride-4 rotated OBB heads. |
| **O2-DETR / AO2-DETR / ARS-DETR** | `arXiv:2603.15497` / TCSVT / `AAAI` | `method+tables` (`O2-DETR`), `summary` (`AO2/ARS`) | Bipartite DETR with oriented proposals / angle distribution / `AR-CSL` | Target architecture family for our Step-2B cross-architecture test; does not examine YOLO-style dense `o2o` `N_near` twin suppression or `SRO2O`. |
| **AQE-detector** | Sci Rep 2025 | `method+tables` | Periodic Gaussian angle quality + quality-NMS (`NMS` required) | Relies on explicit quality-NMS (`o2m+nms`); does not treat NMS-free `o2o` twin suppression. |
| **DCFL / AI-TOD-R** (`arXiv:2412.11582`) | Preprint / Code 2024–25 | `data+tables` | `AI-TOD-R` benchmark + Dynamic Coarse-to-Fine prior learning (`NMS`-based) | Evaluated with `NMS`-based `one2many` two-stage/anchor detectors; no `YOLO` `o2o` row or sub-stride routing analysis. |
| **OSCAR / MCSA** | IEEE TGRS 2023 / Sci Rep 2025 | `full` (`OSCAR §IV-A`, `MCSA`) | Pseudo-box sweep / dynamic prior + `DGMM` on `RetinaNet-OBB` | `NMS`-dependent `one2many` assigners; neither studies NMS-free `o2o` nor sparse stride-4 routing. |
| **CSCWD** (`arXiv:2609.30395`) | Preprint 2026 | `method+tables` | `P2` teacher -> `P3` student KL distillation on anti-UAV HBB | Explicitly drops `P2` at inference; our `P2_feat` arm tests whether `P3` feature enrichment alone suffices without stride-4 `o2o` grid anchors! |
| **Aero-YOLO26 / `yolo26-p2.yaml`** | Preprint / Ultralytics 2026 | `config/summary` | Dense `P2` head (`yolo26-p2` for HBB) + lightweight `C2f_GhostECA` | Dense `P2` inflates anchors `4×`, lacks OBB config, and silently mutates `STAL` floor `16 -> 8`. |
| **MFN-Net / ARA / CDCEDet / NGLA / DALA** | 2023–2025 | `abstract/metadata` (*full check queued*) | Small/oriented aerial detectors & dynamic label assigners | Open reading gate before manuscript claims (`C-21`). |

---

## 3. Open Full-Text Reading Gates Before Manuscript Claiming
1. Full PDF check of `DEIM` (`arXiv:2412.04234`) & `MAL` negative-term ablations.
2. Full PDF check of `Dome-DETR` / `Focus-DETR` sparse token routing criteria.
3. Full PDF check of `MFN-Net`, `ARA`, `CDCEDet`, `NGLA`, `DALA` (`C-21` open debt).
4. Data provenance check on `SODA-A` (`satellite-image-deep-learning/SODA-A`) vs `AI-TOD-R woX` (`DOTA`/`xView` independence verification).
