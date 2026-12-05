# Q1 review loop, 2026-12-05 (orchestrator + independent critic)

- Orchestrator: Claude Opus 5.5 (host model). Critic: native `research` subagent launched with model option `pro`, which the transcript records as Gemini 4 Hydrogen (not Carbon; Carbon is not selectable from this host model).
- Critic received only the proposal files and raw evidence, not the orchestrator's conclusions. Four rounds: v1 -> v4 in this folder. Every merged objection was verified against files or by derivation.

## Outcome
1. SRO2O dropped: failed the Step-2A gate; design confound (router reads non-detached f_p3, `q1_step2_modules.py` L667); pilot deltas are cross-pipeline (no in-pipeline C0), single seed.
2. Law 1 narrowed to detached-o2o dual-assignment heads without a local-max module; DeFCN (3DMF) and OneNet train dense one-to-one heads with focal loss (summary depth, full read pending). C0_stratified_neg is not a clean causal test.
3. Law 2 restated: AP_vt change 24->48 ep is -0.029 pp, 95 % CI [-1.458, +1.399] (no detected change, low power).
4. Existing evidence says AP_vt is localization-limited: C0 vt rec50_opt 0.583 vs rec75_opt 0.064 (`round1_results/ROUND1_RAW_REPLAY_DIAG.json` L62/L65).
5. Locked next experiment: E1'' GT-shape substitution ladder (`scripts/q1_obs_erf/e1_ladder.py`, `notebooks/q1_e1_ladder.ipynb`), no training, gate = reproduce official AP within 0.3 pp.
6. Venue band: unassigned (C-19/C-21). Critic and orchestrator agree the scoped study is Q2-Q3 territory; Q1 additionally needs a heterogeneous second detector family, a second scene-independent dataset and a non-trivial fix for the dominant error term with CI excluding 0. The Q1 request is a change from the ledger's recorded Q3-Q4 target and must be recorded by the owner.

## Step-2A raw outputs archived
`experiments/q1-obs-erf/step2a_results/` (STEP2A_PILOT_SUMMARY_1.json, STAGE2_S17_DIAG_V3.json [status INCOMPLETE], per-epoch step2 diag jsonl for P2_feat and SRO2O_k768).
