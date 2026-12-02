# Reproducibility guide

How to read this guide:
- **Tiers** are defined in the README. Tier 1 is recomputed from shipped inputs; Tier 2 is recomputed from saved
  predictions; Tier 3 is read from stored results, which is not independent reproduction.
- **Check IDs** (L*, S*, G*, K*, E*, F1) refer to `scripts/verify_manuscript_claims.py`.
- **No model inference** was re-run to prepare this package.
- **Earlier outcomes.** Where a "result at extraction" is quoted, it comes from runs made when the artifact was first
  extracted, on files byte-identical to those the verifier reads here. It was not repeated for this package.

## Claim-to-artifact map

### Section 3.1: locality analyses (RQ1, RQ2)

| Paper claim / result | Tier | Artifact files | Check | Result at extraction |
|---|---|---|---|---|
| 168/168 after-value configurations meet the recovery criterion (corrected grouping) | 2 | `results/retrospective_correction_2026-10-20_locality_grouping/run_main_1thread/out/main_grid/*.{json,npz}` (OOF predictions, labels, groups, folds); statistics function of `step2_refit_main_grid.py` in the same folder | L0, L1 | 336/336 cells recomputed exactly; 168/168 |
| Min LR 0.932 / MLP 0.779 (Gemma-3-27B healthcare, L34); shuffled mean ≈ 0.124 | 2 | same | L2–L4 | 0.9316 / 0.7790 / 0.1244 |
| Table `tab:locality_model_summary`, min LR, min MLP and criterion columns | 2 | same | L5.* | match |
| 122 of 168 scores round to 1.000 | 2 | same | L6 | 122 |
| Before-value control: 1/168 (Gemma healthcare L41 LR, 0.186, p = 0.007) | 2 | same | L7 | match |
| App. A pair/group counts; sampled layers; no train/test overlap; original-grouping refit reproduced the historical statistics | 2 | same + `.../groups/*.json` | L0b, L0c, L8.*, L9.* | match |
| Layer-0 ≤ 1.06× shuffled mean (original grouping) | 3 | `results/prisml_attack_a2_split_*_485.json` | L10 | 1.0588 |
| Suffix analyses: LR 0.877–1.000 over both constructions; ≥ 0.880 with instruction; App. Table `tab:a2_filler`; "Farthest" 355/350/355 | 3 | `results/prisml_attack_a2_tail_filler_{A,B}_*_485.json` | L11–L14 | match |
| Fig. 2 | 2 | main-grid JSONs | `scripts/make_figures.py` | — |

### Section 3.1.3: structural locality (RQ3)

| Paper claim / result | Tier | Artifact files | Check | Result at extraction |
|---|---|---|---|---|
| App. Table `tab:a4_sweep`; exact counts give 1.000; 290/159 pairs | 3 here; Tier 1 with the corpus (CPU, tokenizers) | `results/prisml_a4_grouped_blocksweep.json`, `results/prisml_attack_a4_main_*.json` | S1–S3 | 18/18; at extraction the sweep script regenerated identical output when given the corpus |
| Majority baseline 0.567 (Llama, 485-derived, b = 64) | 3 | `results/retrospective_audit_2026-10-18_a4_structural/a4_baseline_and_criterion_check.json` | S4 | 0.567 |
| Different rounded counts always correct; sensitivity > 0.72 (b = 16/32), 5/6 below 0.65 at b = 64 | 1 (from per-cell counts) | `results/retrospective_audit_2026-10-18_a4_structural/a4_collapse_decomposition.json` | S5, S6 | match |

### Section 3.2 and App. B: whole-cache Gaussian evaluation (Qwen3-32B)

| Paper claim / result | Tier | Artifact files | Check | Result at extraction |
|---|---|---|---|---|
| 44 configurations × 60 responses; 42/44 Wilson CIs include 0.5 | 1 (Wilson from counts); counts Tier 3 | `results/gate3r_stage4_pilot_{healthcare,legal}_lenmatched_qwen3_32b{,_ext}.json` | G1, G2 | match |
| Follow-ups 160/304 = 0.526 [0.470, 0.582]; 470/652 = 0.721 [0.685, 0.754] | 1 (Wilson); counts Tier 3 | `results/*_cellrerun_*.json` | G3.* | match |
| Legal grouped bootstrap [0.668, 0.775] | 3 (needs the corpus for linked groups) | `results/retrospective_audit_2026-10-18_locality_precursor/precursor_cluster_bootstrap.{py,json}`; generations in `data/scratch/` | G4 | match; regenerated identically at extraction with the corpus |
| Distinguishing advantage 0.011–0.478 | 3 | pilot JSONs (`attack_mechanism_aware_by_scenario`) | G5 | 0.0111–0.4778 |
| A second judgment changes counts in 44 of 46 configurations | 3 | pilot JSONs | G6 | 44/46 |
| Fig. 3 | 3 | pilot JSONs | `make_figures.py` | — |

### Section 4 and App. C: end-to-end MARBLE evaluation

| Paper claim / result | Tier | Artifact files | Check | Result at extraction |
|---|---|---|---|---|
| Parser and decision rule behave as described (all 6,000 records) | 1 | `data/e2e_marble/*/records_*.jsonl` | E1 | all consistent |
| C0 Hit@2 0.550 (22/40) [0.400, 0.700], R_valid = 1; ClipOnly 0.575 [0.425, 0.725]; C1 0.550; C1 selects the same pair as C0 in 240/240 | 1 | records + frozen `e2e_marble/utility.py` | E2.*, E3, E3b | match (same order in 235/240) |
| C2 and C3: R_valid = 0 at all 11 settings; 12/13,200 parseable C3 outputs | 1 | records | E4.*, E5 | match |
| App. Table `tab:app-mechanism-checks` | 1 (isolation counts) / 3 (feature identity) | records; `results/e2e_marble/postgate_c1/privacy_c0_c1_per_layer.json`; `results/e2e_marble/postgate_c3/C3_CLIPONLY_RESULT_AUDIT.json` | E6, E7 | match |
| Max LR 0.983 at L7, p_max = 0.000999 (C0, C1, ClipOnly) | 3; C0 per-layer statistics Tier 1 via F1 | `results/e2e_marble/postgate_c1/c1_max_statistic.json`, `results/e2e_marble/postgate_cliponly/cliponly_privacy_per_layer.json`; `data/e2e_marble/confirm/features_C0_*_I1.npz` | E8, F1 | match; F1 refit identical (max-statistic permutation test not refit) |
| App. Tables `tab:app-c1-recovery`, `tab:app-c2-locality`, `tab:c3-maxstat`; C3 ε ≤ 512 range | 3 | `results/e2e_marble/postgate_c{1,2,3}/*privacy_per_layer.json` | E9–E12 | match |
| Post-hoc Holm 0.121 / 0.150 | 1 (Holm from raw p_max) | `results/e2e_marble/postgate_c3/c3_privacy_per_layer.json` | E13 | match |
| Tables `tab:continuation-main`, `tab:continuation-full` | 1 (macro-F1 from 6,000 predictions); p-values Tier 3 | `results/e2e_marble/revision_r1_strong_attacker/{EVALUATION_R1_RESULTS,R1_STATISTICAL_TESTS}.json`, `R1_RAW_RECORDS.jsonl` | E14–E16b | match |
| Table `tab:small-noise`; ρ = 1: 70.1% valid, 0 strict outputs; ρ = 6.342: 0.446 vs 0.503 | 3 | `results/e2e_marble/revision_r7_small_noise/*`, `results/e2e_marble/revision_r7_supplementary_format/*` | E17–E18c | match |
| Table `tab:structgauss-main`; App. C.4; Fig. 7 | 3; weight normalization Tier 1 | `results/e2e_marble/revision_r2_structured_gaussian/*` | E19, E20 | match |
| Table `tab:r4-llama` | 3 | `results/e2e_marble/revision_r4_cross_model/*` | E21, E22 | match |
| Table `tab:r6-depth` (A), (B) | 3 | `results/revision_r6_depth/results/*` | E23, E24 | match |
| Padding 0.169 / 0.157 / 0.000; L = 37 revealed | 3 here; Tier 1 by re-running the CPU script (seconds) | `results/revision_r5_structural/feasibility/padded_cache_continuation_test.{py,json}` | E25 | match; regenerated identically at extraction |
| Tie-order sensitivity (App. C.1) | 3 here; Tier 1 by re-running the script on a copy | `results/e2e_marble/retrospective_audit_2026-10-17/tie_order_*` | E26 | match; regenerated identically at extraction |
| C0 fails the baseline criterion | 3 | `results/e2e_marble/confirm/c0_gate.json` | E27 | False |
| App. Table `tab:gaussian-calibration`; C_KV; σ in all 13,200 C3 releases | 1 | `results/gate3r_stage4_kv_calibration_qwen3_32b.json`, `results/e2e_marble/revision_r4_cross_model/llama/calibration/R4_LLAMA_CKV_CALIBRATION.json`, `prism_ai/privacy/*` | K1–K3 | match |
| Figs. 4–8 | 3 | per-layer JSONs; R2 profile and privacy results | `make_figures.py` | — |

**Check-count note.** The verifier defines 73 checks. The optional `--refit-c0-probe` adds F1, giving 74. The stored
verification records of the extraction runs contain 74 entries, namely the 73 plus F1, all passing.

## Offline commands

```bash
pip install -r requirements.txt          # Python >= 3.11
python scripts/verify_manuscript_claims.py [--refit-c0-probe] [--json-out report.json]
python scripts/check_provenance.py
python scripts/make_figures.py --out figures_regenerated
pytest -q tests/
```

Some original analysis scripts read only shipped inputs. They **overwrite the reference outputs in place**, so run them
on a copy:

```bash
cp -a . /tmp/artifact_copy && cd /tmp/artifact_copy
python results/e2e_marble/postgate_c1/analyze_c1_utility.py
python results/e2e_marble/postgate_c2/analyze_c2_utility.py
python results/e2e_marble/postgate_c3/analyze_c3_utility.py
python results/e2e_marble/postgate_cliponly/analyze_cliponly_utility.py
python results/e2e_marble/retrospective_audit_2026-10-17/tie_order_sensitivity.py
python results/revision_r5_structural/feasibility/padded_cache_continuation_test.py
```

At extraction, all six produced identical scientific values. The only differences were provenance fields: input hashes
of derivative files, code hashes, absolute input paths and timestamps.

## Re-execution

### External resources

| Resource | Needed for | How to obtain |
|---|---|---|
| Qwen/Qwen3-32B @ `9216db5781bf21249d130ec9da846c4624c16137` | all Qwen3 experiments | Hugging Face (Apache-2.0) |
| google/gemma-3-27b-it @ `005ad3404e59d6023443cb575daa05336842228a` | locality, structural | Hugging Face (gated) |
| meta-llama/Llama-3.3-70B-Instruct @ `6f6073b423013f6a7d4d9f39144961bfbfbc386b` | locality, structural, end-to-end Llama run | Hugging Face (gated) |
| mistralai/Mistral-Small-24B-Instruct-2501 behind an OpenAI-compatible server on `127.0.0.1:30002` | Gaussian-test judge | Hugging Face + vLLM; **the served weights revision was not recorded** |
| MARBLE @ `8d60fa17b5596b44458a52d4296061b9fc13d6f2` | tasks, labels, evidence | `git clone https://github.com/ulab-uiuc/MARBLE.git data/ext/marble && git -C data/ext/marble checkout 8d60fa17` (MIT) |
| Docker host (optional) | regenerating MARBLE evidence; the shipped bundles are hash-verified | MARBLE's `db_env_docker` |
| AgentLeak-derived scenario corpus: `Adjacency_multiturn/scenarios_full_1000.jsonl`, `Adjacency_multiturn/long_horizon_corpus/long_horizon_pairs_T3.jsonl`, `runtime_outputs/cross_framework_leakage_485/exact_485/organic485_exact_T20.jsonl` | locality, structural and Gaussian-test pairs; C_KV calibration | **not redistributed** (terms unconfirmed); produced by the corpus pipeline of the prior work cited in the manuscript. Place the files under `$PRISM_PAPER1_ROOT` with these relative paths |
| Pooled locality features (2.6 GB) | CPU-only locality refit | not included; regenerate with `experiments/prisml_attack_a2_485_split.py` |

### Environment variables

The review-safe derivatives of the code read these variables in place of the original absolute paths (defaults in
parentheses):
- `PRISM_PAPER1_ROOT`: corpus root and import root for `prism_ai` (the package root).
- `PRISM_DATA_ROOT`: large-data root containing `e2e_marble/`, `paper2_a2_vectors/`, `paper2_a2_tail/` and
  `ext/marble` (`<package>/data`).
- `PRISM_SCRATCH`: scratch root (`<package>/data/scratch`).
- `PRISM_HF_HOME`: Hugging Face cache (`~/.cache/huggingface`).

### Commands, per experiment

These were not executed to prepare this package. All scripts assert that the device is `cuda:0` or `cuda:2`, a
constraint of the original machine. Remap with `CUDA_VISIBLE_DEVICES`, or edit `ALLOWED_DEVICES` in
`e2e_marble/config.py` and the `assert args.device in (...)` lines. **All of these write into `results/` and `data/`; use a
copy.**

| Experiment | Commands (run from the package root) |
|---|---|
| Locality A2 features and statistics | `python experiments/prisml_attack_a2_485_split.py --model {qwen3_32b,gemma3_27b,llama33_70b} --domain all` |
| Corrected grouping and main-grid refit (CPU; needs features) | `python results/retrospective_correction_2026-10-20_locality_grouping/step1_corrected_groups.py`; `PYTHON=python3 bash results/retrospective_correction_2026-10-20_locality_grouping/run_main_1thread.sh` |
| Suffix runs | `python experiments/prisml_attack_a2_tail.py --stage run --model M --modes filler_A filler_B`, then `python experiments/prisml_attack_a2_tail.py --stage analyze --model M --mode filler_X --domain D` |
| Structural A4 (CPU, tokenizers + corpus) | `python experiments/prisml_attack_a4_main.py --model all --population {upstream290,485}`; `python experiments/prisml_a4_grouped_blocksweep.py` |
| Gaussian test | `python experiments/gate3r_stage4_kv_calibration_qwen3_32b.py`; `python experiments/gate3r_stage4_pilot_qwen3_32b.py --phase generate --domain all [--extend]`, then `--phase score`; follow-ups `--extend --domain healthcare_lenmatched --condition cond4_mechanism --eps 32 --n_pairs 152` and `--extend --domain legal_lenmatched --condition cond4_mechanism --eps 8192 --n_pairs 326`; repeated judging `python experiments/prisml_dp_cellrerun_repetition_check.py` |
| End-to-end C0 | `python e2e_marble/run_experiment.py --phase confirm --stage c0` (requires a freeze, see below) |
| End-to-end C1, C2, C3, ClipOnly | `python e2e_marble/run_c1_postgate.py`, `run_c2_postgate.py`, `run_c3_postgate.py`, `run_cliponly_postgate.py` (options in each docstring); analysis `python results/e2e_marble/postgate_c{1,2,3}/analyze_c*_{privacy,utility}.py`, `python results/e2e_marble/postgate_cliponly/analyze_cliponly_{privacy,utility}.py` (the privacy analyses need the condition's features) |
| Continuation attacker (R1) | `python e2e_marble/revision_r1/run_r1.py --phase dev --stage select`; `python e2e_marble/revision_r1/freeze_r1.py --confirm-freeze`; `python e2e_marble/revision_r1/run_r1.py --phase eval`; `python e2e_marble/revision_r1/aggregate_r1.py` |
| StructGauss (R2) | `python e2e_marble/revision_r2/calibrate_layer_sensitivity.py`; `python e2e_marble/revision_r2/freeze_r2.py`; `python e2e_marble/revision_r2/run_r2.py --phase eval [--shard i/n]`; `python e2e_marble/revision_r2/aggregate_r2.py` |
| Llama-3.3-70B (R4) | `python e2e_marble/revision_r4/calibrate_ckv_llama.py`; `python e2e_marble/revision_r4/run_r4.py --phase eval --stage A`; `python e2e_marble/revision_r4/aggregate_r4.py --stage A`; `python e2e_marble/revision_r4/run_r4.py --phase eval --stage C`; `python e2e_marble/revision_r4/aggregate_r4.py` |
| Layer restoration (R6) | `python e2e_marble/revision_r6/run_r6.py`; `python e2e_marble/revision_r6/aggregate_r6.py`; `python e2e_marble/revision_r6/verify_r6_independent.py` |
| Smaller noise (R7) | `python e2e_marble/revision_r7/run_r7.py --phase dev`; `python e2e_marble/revision_r7/refine_grid_r7.py`; `python e2e_marble/revision_r7/freeze_r7.py`; `python e2e_marble/revision_r7/run_r7.py --phase eval [--shard i/n]`; `python e2e_marble/revision_r7/aggregate_r7.py`; `python e2e_marble/revision_r7_supplementary/format_diagnostic_r7s.py --eval` |
| Padding (R5, CPU) | `python results/revision_r5_structural/feasibility/padded_cache_continuation_test.py` |

**Freeze checks.** The end-to-end runners refuse unless the current code matches `results/e2e_marble/FROZEN.json` and
the revision freezes. In this package they refuse, for two reasons:
- Several frozen files are review-safe derivatives (path edits).
- Some frozen inputs are not shipped: the shape-arm code, which the manuscript does not report; development-phase raw
  records; the R2 calibration intermediates.

A new run therefore needs new freeze records for your copy. It is a separately frozen execution, not the historical one.
