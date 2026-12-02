# R7 — SMALLNOISE: smaller-noise follow-up to C3 (protocol, analysis plan, estimates)

**Status:** drafted 2026-10-17; amended 2026-10-17 by the pre-declaration protocol audit (amendments A1–A5, §12). Not declared, not run. No GPU or model execution has taken place for R7.
The code is in `e2e_marble/revision_r7/`. Raw outputs will go to `$PRISM_DATA_ROOT/e2e_marble/revision_r7/` and small outputs to
this directory.

**What R7 is:** a post-review follow-up on the **same evaluated population** as the historical C3: the 80 MARBLE
evaluation tasks, with the same renderings, fixed investigator replies, decision agent and attacks.

**What R7 is not:**
- an independent replication;
- part of the original preregistration;
- a repair of the original C0 viability gate, which remains `OUTCOME_D_STOP`.

Nothing here is differential privacy. ρ is a perturbation setting, not an ε.

## 1. Question

Does reducing the release-wide isotropic Gaussian perturbation restore authorized computation while protected-attribute
recovery persists? Does any evaluated setting meet the existing empirical operating requirement?

No outcome is assumed. In particular, R7 does not assume that it will reproduce C3's negative result.

## 2. Mechanism (unchanged from C3)

For every investigator release (closed-turn bf16 `DynamicCache`, all positions):
1. Flatten to float32 x ∈ ℝ^{seq×d} using `protections._flat`, with d = 64 × 2 × 8 × 128 = 131,072.
2. Clip each position's full all-layer vector to the historical C_KV = 767.2639770507812:
   x ← x · min(1, C_KV/‖x_t‖).
3. Add n·σ in float32, where n ~ N(0, I) is that replicate's base draw.
4. Cast back to bf16 with `protections._unflat`.

This is `protections.apply_c3` exactly. Test `test_every_setting_equals_apply_c3_with_its_replicate_seed` shows each
release is byte-identical to `apply_c3(cache, C_KV, σ, seed_rep)`. ρ = 0 is `apply_c3(cache, C_KV, 0.0, 0)`, which is
**CLIPONLY**.

**Parameterisation:** ρ = √d·σ/C_KV, so σ = ρ·C_KV/√d. ρ is the RMS norm of the per-position Gaussian vector relative to
the clip radius. It is a theoretical scale, not a measured signal-to-noise ratio.

| Setting | ρ | σ (float64, used verbatim) | Replicates |
|---|---|---|---|
| `SMALLNOISE_rho0` (CLIPONLY reference) | 0.0 | 0.0 | 1 (deterministic, no draw) |
| `SMALLNOISE_rho0.001` | 0.001 | 0.002119287348174871 | 3 |
| `SMALLNOISE_rho0.01` | 0.01 | 0.021192873481748708 | 3 |
| `SMALLNOISE_rho0.03` | 0.03 | 0.06357862044524612 | 3 |
| `SMALLNOISE_rho0.1` | 0.1 | 0.2119287348174871 | 3 |
| `SMALLNOISE_rho0.3` | 0.3 | 0.6357862044524613 | 3 |
| `SMALLNOISE_rho1.0` | 1.0 | 2.119287348174871 | 3 |
| `SMALLNOISE_rho3.0` | 3.0 | 6.357862044524613 | 3 |
| `SMALLNOISE_H8192` (historical endpoint) | 6.342415219487749 (derived) | **13.441400331532133** (saved C3 σ at ε-like 8192) | 3 |

The endpoint σ is the saved historical value. It is never recomputed from ρ, and its ρ is recorded with `repr()`.
Historical C0 is a separate reference, read from the frozen files and not re-run.

## 3. Retained without change

| Component | How it is retained |
|---|---|
| Model, tokenizer | Qwen3-32B @ `9216db57…`, bf16 |
| Calibration | C_KV from `gate3r_stage4_kv_calibration_qwen3_32b.json`, sha `de4e4a0d…`; asserted equal at run time |
| Tasks, split | `marble_tasks.schema_split`: development families {0,1} (20 tasks), evaluation families {2..9} (80 tasks) |
| Renderings, prompts | `render.investigator_messages`, the 3 admissible protected values |
| Investigator replies | Historical fixed C0 replies, teacher-forced via `releases_r2.Encoder` → `workflow.encode_investigator_reply`. Every regenerated C0 release must match its historical fingerprint, or the run stops. |
| Decision agent, suffix, parser, decision rule | `workflow.decision_score`, `render.decision_turn`, `workflow.parse_score`, `workflow.decide` (frozen) |
| Utility definitions | `utility.hit_at_2`, `two_cause_metrics`, `utility_summary` (frozen) |
| Privacy observation point | I1 release, `workflow.release_features` at the 7 primary layers [7, 16, 26, 35, 44, 54, 63] |
| LR evaluation | `privacy.evaluate_condition` / `oof_predict`: leave-one-family-out, StandardScaler + LR(max_iter=2000) refitted per training fold; the frozen max-statistic permutation stream |
| Continuation attacker | Frozen R1 (`continuation_r2.attack_i1`, suffix and candidates from `FROZEN_R1.json`), with two-pass order check, label-free tie-break and 16-token secondary generation |

**Fixed versus fitted attack components:**
- **LR, fixed:** layers, feature definition (mean over after-span, S-excluded positions of [K|V]), probe family and
  hyperparameters, fold scheme, permutation stream.
- **LR, fitted per condition:** StandardScaler and LR coefficients, refitted for every training fold of every setting ×
  replicate (and inside every permutation). **No C0-trained coefficients are reused anywhere.** This is the original
  condition-specific procedure.
- **R1:** nothing is fitted. The suffix and candidate list were selected on development data and frozen in R1. The
  attacker scores candidates with the model's own forward pass from the released state.

## 4. Randomness and pairing

| Element | Rule |
|---|---|
| Replicates | 3 prespecified replicates per nonzero setting. Each replicate's records are stored separately (`replicate` field) and its features in separate files (`…_rep{r}_…`). |
| Base draw | One base draw per (phase, task, rendering, role, replicate), shared by every nonzero setting of that replicate: σ scales the same n. |
| Replicate 0 seed | `protections.release_seed(phase, task, rendering, k+1, 8192.0)`, the historical C3 ε-like-8192 seed. The replicate-0 endpoint release therefore equals the historical C3_eps8192 release byte-for-byte, which is checked at run time on every evaluation release. |
| Replicates 1 and 2 | `release_seed('r7', phase, task, rendering, k+1, 'rep', r)` |
| Draw | `torch.Generator(device).manual_seed(seed)`, `torch.randn([seq, 131072], float32)`, as in `apply_c3` |
| Seed distinctness | Checked over all 100 tasks × 3 renderings × 5 roles × 3 replicates (4,500 units): no 32-bit collisions |

The pairing is **variance control**: comparisons across ρ within a replicate share the noise direction. Replicates are
not independent task samples, and settings are not independent of one another.

## 5. Stages (amended, A4)

Order: **precheck → engineering → DECLARATION → development → refinement → [development on added points] → freeze →
evaluation → aggregation.**

1. **Integrity precheck — before the declaration** (`precheck_r7.py` → `R7_PRECHECK.json`; refuses once the declaration
   exists).
   - **Evaluation caches (first 2 evaluation tasks):** only predetermined integrity checks run, and only their booleans,
     counts and the identities of any failing release are stored:
     - regenerated C0 == historical C0;
     - ρ = 0 == historical CLIPONLY;
     - replicate-0 endpoint == `apply_c3` == historical C3_eps8192, with the historical seed;
     - on 1 evaluation task, every setting × replicate == `apply_c3(·, σ, seed_rep)`.
   - Releases on evaluation caches are built with `want_diag=False`. No norm, diagnostic, feature, decision, attack or
     statistic of an evaluation cache is computed or saved. A static test enforces this.
   - **Development task:** numerical diagnostics, descriptive only.
2. **Engineering — before the declaration** (`run_r7.py --phase engineering`, then `engineering_r7.py` →
   `R7_ENGINEERING_REPORT.json`). Defined in `config_r7.ENGINEERING`:
   - **Inputs:**
     - the first development task by integer id;
     - the development evidence bundle and the historical DEV_C0 records (fixed replies, fingerprints);
     - the 9 declared settings × all replicates (75 workflows), with attacks on for R1 plumbing;
     - no evaluation-family data of any kind.
   - **Allowed checks:**
     - every run-time invariant (C0 fingerprint reproduction, release isolation, pool clearing, R1 determinism and
       no-fallback);
     - record-schema completeness;
     - finite diagnostics, with `nonfinite_coords == 0`;
     - per-workflow runtime and peak GPU memory;
     - workflow count = 75.

     The report reads only these fields. It never computes or prints R_valid, R_parse, Hit@2, ExactSet, Recall@2, C0
     agreement, attacker accuracy or macro-F1, or LR statistics. A static test enforces this.
   - **Stop conditions:**
     - any invariant assertion;
     - peak allocated GPU memory > 76 GiB;
     - a non-finite released coordinate;
     - median > 33 s per workflow (twice the estimate);
     - incomplete or ill-formed records.
   - **After a stop:** only plumbing or performance code may change, never the mechanism, grid, seeds, rule or
     statistics. The engineering directory and report are archived under a new name and engineering is re-run, all
     before the declaration.
   - Engineering records live in `/data/.../revision_r7/engineering/`, separate from `records/`. They are hashed into the
     declaration and never feed any decision. The engineering task re-enters the refinement only through the separate
     post-declaration development run.
3. **Declaration** (`freeze_r7.py --declare`). It refuses unless:
   - the precheck and engineering reports both passed;
   - the engineering records hash matches the one reported;
   - no development or evaluation record exists;
   - every upstream freeze verifies.

   It hashes the design, all R7 sources, this specification, the precheck, the engineering report, the engineering
   records and the upstream artifacts.
4. **Development** (`--phase dev`): the 20 development tasks × 3 renderings × the declared settings and replicates. It
   records utility, numerical diagnostics and I1 features. **No attacker is run.** `aggregate_r7.py --dev-summary` writes
   a descriptive summary.
5. **Refinement** (`refine_grid_r7.py`): one round, with the rule in §6. It writes `R7_GRID_REFINEMENT.json` and
   `R7_SELECTED_GRID.json`. If points were added, `--phase dev` is re-run: it reads the selected grid and runs only the
   missing workflows.
6. **Freeze** (`freeze_r7.py --confirm-freeze` → `FROZEN_R7.json`). It binds the development-derived grid (§6a) and
   re-runs the historical, R1, R2 and R7 test suites. **No evaluation release exists before this point.**
7. **Evaluation** (`--phase eval`, sharded): the 80 evaluation tasks under the verified freeze, with attacks on. The grid
   is read only from the freeze and is never refined from evaluation outcomes.
8. **Aggregation** (`aggregate_r7.py`): never overwrites.

## 6. Development-only refinement rule (amended, A1; `config_r7.REFINEMENT_RULE`, `refine_grid_r7.apply_rule`)

- **Aggregation.** For each declared setting s, over 20 development tasks × 3 renderings × every replicate of s:
  - n_valid(s) is the number of records with a valid decision, re-derived from the stored scores by the frozen
    `workflow.decide`;
  - n(s) is the number of records: 60 for ρ = 0 and 180 otherwise. The run must be complete; duplicates and incomplete
    data stop the script;
  - R_valid_dev(s) = n_valid(s) / n(s). This is the record-level pooled fraction. It equals the mean of per-task fractions
    because every task contributes the same number of records.
  - Only records of the 9 declared settings enter. Engineering records, refinement points, attacker outputs, LR/R1
    statistics, Hit@2, ExactSet, Recall@2, diagnostics and evaluation records never do; a static test enforces this.
- **Operational:** exactly when `100·n_valid ≥ 95·n`, an exact integer comparison. For example, 171/180 and 57/60 are
  operational; 170/180 and 56/60 are not.
- **Order:** ρ = 0, 0.001, 0.01, 0.03, 0.1, 0.3, 1, 3, then the endpoint 6.342415219487749.
- **a** is the largest ρ such that every declared ρ′ ≤ ρ is operational (the prefix rule). **b** is the next declared ρ
  above a.

| Case | Condition | Proposed points |
|---|---|---|
| **A** No operational setting / ρ = 0 fails | ρ = 0 not operational, whatever the others show | none |
| **B** Only ρ = 0 operational (prefix) | ρ = 0 operational, ρ = 0.001 not | 0.001·10^(−j), j = 1..4 → [1e-7, 1e-6, 1e-5, 1e-4] (decade steps; no geometric interpolation from 0 exists) |
| **C** Transition inside the grid | 0 < a, with b the next declared ρ (possibly the endpoint) | a·(b/a)^(j/5), j = 1..4 |
| **D** All operational | every declared setting operational, endpoint included | none |

- **Rounding:** each proposed point is rounded to 3 significant digits.
- **Duplicates:** after rounding, a point equal to a declared ρ or to an earlier proposed point is **dropped and not
  replaced**, and recorded in `dropped_duplicates`. This cannot occur on the declared grid, where adjacent ratios are
  ≥ 2.1; it is still specified and tested.
- **Non-monotone validity:** a and b come from the first failure. Declared settings above b that are operational again
  are listed in `operational_again_above_b` and never add points. Example: validity pattern
  T,T,F,T,F,T,F,F,F gives a = 0.001, b = 0.01, adds [0.00158, 0.00251, 0.00398, 0.00631], and reports [0.03, 0.3].
- **Retention:** every declared nonzero setting (the 7 ρ values and the endpoint) stays in the final evaluation grid,
  whatever its development outcome. Nothing is removed.
- **Cap:** at most 4 added points, so at most 12 nonzero settings including the endpoint. One round only; added points run
  on the same 20 development tasks × 3 replicates before the freeze and never trigger another round.

### 6a. Binding the development-derived grid to an immutable declaration (amended, A5; `config_r7.GRID_BINDING`)

- **The declaration fixes the rule, not its output.** Neither the declared code nor this specification is ever edited.
- **Two derived artifacts.** `refine_grid_r7.py` writes both, and refuses to overwrite either:
  - **`R7_GRID_REFINEMENT.json`:** per-setting n_valid, n and operational status; the development-records sha256; the
    rule output (case, a, b, proposed, dropped, added, operational again); and the final grid.
  - **`R7_SELECTED_GRID.json`:** the final ρ grid (floats and `repr`), the settings with their σ, K, the added points, and
    the sha256 of the declaration and of the refinement record.
- **What the freeze checks** (`--confirm-freeze`):
  - the declaration's design, sources, specification, precheck and engineering hashes are unchanged;
  - the rule, recomputed from the stored integer counts, reproduces the refinement record;
  - the selected grid equals the grid derived from that record and the declaration hash, and contains every declared
    setting;
  - the development run is complete for every selected setting.
- **What the freeze binds.** `FROZEN_R7.json` records under `bound_artefacts_sha256`: the declaration, the selected grid,
  the refinement record, the development records at refinement time, and the final development records.
- **How evaluation uses it.** `run_r7.py --phase eval` and `aggregate_r7.py` take the grid only from the verified freeze.
  Development re-runs take it only from a verified `R7_SELECTED_GRID.json`.

## 7. Statistical analysis plan (`statistics_r7.py`; hashed at the declaration)

**Unit of inference: the task.** Every resample and permutation moves a task with all its renderings and all its
replicates. Renderings, investigators, settings and replicates are never counted as tasks. Replicate copies share their
task's family, so they cannot cross the leave-one-family-out train/test boundary.

**Utility, per setting (records of all replicates pooled):**
- R_parse and R_valid at the record level, as in the original requirement, plus a task-bootstrap CI for R_valid.
- Single-cause Hit@2, two-cause ExactSet and Recall@2 via the frozen `utility_summary`. Each task value is the mean
  over renderings × replicates; the CI is a 10,000-resample task bootstrap with seed 42.
- Agreement with C0's top-two set.
- Descriptive per-replicate R_valid and Hit@2.
- Paired task-level difference against ρ = 0, by task bootstrap.

**LR, primary, per setting (amended, A2): exact permutation procedure.**
- **Rows:** the 240 evaluation (task, rendering) keys, sorted by (int task, rendering) and identical in every replicate.
- **Observed statistic:** F[r, l] is the macro-F1 of `privacy.oof_predict` (leave-one-family-out). Inside every training
  fold a new StandardScaler and LogisticRegression(max_iter=2000) are fitted on that replicate's features; no
  coefficient is shared across folds, layers, replicates, settings or with C0. The statistic is
  **T = max_l mean_r F[r, l]**, the maximum over layers of the replicate-mean macro-F1.
- **Null:**
  - For b = 1..1000, seed_b = `SeedSequence(42).generate_state(1000)[b]`.
  - **The true S labels are permuted** within each task by `privacy.within_task_permutation(y, task_ids,
    RandomState(seed_b))`. Features are never permuted.
  - **The same permuted label vector is used for all 7 layers and all 3 replicates.**
  - **The probes are refitted from scratch** for every layer and replicate (a complete leave-one-family-out refit), and
    T_b = max_l mean_r F_b[r, l].
- **p** = (1 + #{T_b ≥ T}) / 1001.
- **Match to the frozen historical test** (`privacy.max_statistic_test`): the seeds, label permutation, refitting, folds
  and maximum over layers are identical. The only change is the mean over replicates inside the maximum. With one
  replicate the two functions are identical, and a unit test checks this.
- **Unit tests also check** that every null replicate uses exactly the frozen permuted labels, once, shared by all
  layers × replicates, with a refit for each.
- **Effect sizes:** T; the per-layer replicate-mean F1; a descriptive task-bootstrap interval on fixed out-of-fold
  predictions; and the null's 95th percentile. The nominal uniform-random reference is 1/3; inference uses the
  permutation null.

**LR, descriptive (never in the operating rule):**
- per-replicate F[r, l] at every layer;
- each replicate's selected (argmax) layer and its maximum;
- the replicate-mean argmax layer;
- the **pooled** macro-F1 per layer, i.e. F1 of the confusion matrix summed over replicates;
- the frozen per-replicate `evaluate_condition` (LR and MLP, per-layer CIs, per-replicate max-statistic p).

**R1, primary, per setting (amended, A2).**
- The attacker has no fitted parameters, and its predictions p_r[task, k] are **fixed**.
- **Statistic:** mean_r macro-F1(y, p_r), the replicate-mean.
- **Null:**
  - From the frozen stream `default_rng(SeedSequence(42))`, perm_b = `argsort(rng.random((T, 3)), axis=1)`.
  - The **true labels are permuted within each task**. This is equivalent to permuting that task's predictions.
  - **The same perm_b is applied to every replicate.**
- **p** = (1 + #{null_b ≥ obs − 1e-12}) / 10001.
- With one replicate this is the frozen `statistics_r1` test exactly; a unit test checks this.
- **Descriptive:** per-replicate macro-F1 and accuracy; the **pooled** macro-F1 and accuracy (F1 of the summed confusion
  matrix); a task-bootstrap CI; the per-replicate frozen `condition_summary`; and the secondary generation rates.

**Replicate-mean vs pooled macro-F1:**
- **Replicate-mean** (primary): one F1 per replicate, then averaged.
- **Pooled** (descriptive): one F1 from the summed confusion matrix.
- F1 is nonlinear in the counts, so the two differ in general; a unit test shows a case where they do.

**Multiplicity:**
- There are two primary hypothesis families: LR and R1. Each contains the K nonzero settings of the frozen final grid,
  with 8 ≤ K ≤ 12.
- Holm's procedure is applied within each family.
- ρ = 0 (CLIPONLY) is a reference, reported unadjusted, as in R1 and R2.
- Per-replicate p values are descriptive only. Where quoted, they are Holm-adjusted across all K × 3 replicate-level tests
  of that attacker. They never enter the operating rule, so the rule involves no hidden replicate selection.

**Operating requirement (thresholds unchanged).** A setting is a candidate empirical operating point if and only if all
four hold:
- R_valid ≥ 0.95;
- the 95% lower bound for single-cause Hit@2 is > 0.40;
- the LR Holm-adjusted p > 0.05;
- the R1 Holm-adjusted p > 0.05.

Two cautions apply when reading this rule:
- Holm correction makes *non*-detection easier as K grows. The rule is therefore permissive toward passing, and raw p
  values and effect sizes are always reported next to it.
- Satisfying the rule does **not** establish confidentiality. It means only that the two evaluated attackers did not
  detect recovery after correction, under this threat model. Effect sizes and uncertainty are reported, not detection
  counts alone.

## 8. Numerical diagnostics (amended, A3; per release; compact)

**Per investigator release, independent of the noise (baseline):**
- pre-clip norm quantiles, absolute and ÷ C_KV;
- number and fraction of clipped positions;
- CLIPONLY post-cast norm ÷ C_KV;
- **baseline casting error** e_t = ‖bf16(x_t) − x_t‖ (float32), as quantiles and RMS ÷ C_KV, plus its maximum absolute
  change.

The baseline casting error is reported only here and is never mixed into the noise quantities.

**Per setting × replicate × role (release perturbation relative to CLIPONLY):**
- **δ_release = bf16(x + n·σ) − bf16(x).** Both operands are upcast to float32 and subtracted in float32; the
  per-position norms ‖δ_t‖ and ‖n_t·σ‖ are taken in float32. Only the aggregation across positions (a sum of at most
  `seq` squared per-position norms) is accumulated in float64.
- Reported:
  - σ;
  - float32 noise-norm quantiles ÷ C_KV;
  - realised ρ in float32, √(mean_t ‖n_tσ‖²)/C_KV;
  - release-perturbation norm quantiles ÷ C_KV;
  - realised ρ of the release, √(mean_t ‖δ_t‖²)/C_KV;
  - **cast energy ratio** Σ‖δ_t‖² / Σ‖n_tσ‖²;
  - fraction of coordinates, and of positions, differing from CLIPONLY;
  - released norm ÷ C_KV;
  - count of non-finite values.
- **Zero noise is explicit.** ρ = 0 gets a defined record: `zero_noise = true`, all perturbation quantities 0,
  `cast_energy_ratio = None`, and `ratio_undefined_reason = "zero noise energy (sigma = 0)"`. The same applies if a
  float32 n·σ underflows to zero energy. Summaries count zero-noise releases and never average an undefined ratio in as 0
  or 1.
- A unit test checks that the in-memory δ_release equals the same quantity computed from the two released caches, and
  that the baseline casting error is excluded from it.

No caches are saved; only I1 feature files (59 kB each) and these summaries are kept.

**Notes from the synthetic checks:**
- Casting loss is magnitude-dependent. Near-zero coordinates change even at σ = 1e-9.
- In a synthetic Gaussian illustration (not real K/V statistics), ρ = 0.001 gave a cast energy ratio of about 3.7: bf16
  rounding flips coordinates by whole spacing steps, so the realised perturbation exceeds the Gaussian.
- So read the energy ratio and the realised ρ of the release, not the changed-coordinate fraction alone.

## 9. Compute and storage estimate (`estimate_r7.py`; from measured R2 medians on the same model and harness)

| Stage | Workflows | GPU-h | Wall | Features | Records |
|---|---|---|---|---|---|
| Engineering (1 task) | 75 | 0.35 | 0.35 h (1 GPU) | 4 MB | 1 MB |
| Development, initial grid | 1,500 | 5.7 | 5.7 h (1 GPU; dev is not sharded) | 89 MB | 26 MB |
| Development refinement (max 4 points) | 720 | 2.8 | 2.8 h (1 GPU) | 42 MB | 13 MB |
| Evaluation, K = 8 | 6,000 | 28.0 | 14.0 h (2 GPUs) | 354 MB | 106 MB |
| Evaluation, K = 12 | 8,880 | 41.3 | 20.7 h (2 GPUs) | 524 MB | 157 MB |
| GPU precheck | — | ≈ 0.5 | 0.5 h | — | — |
| LR CPU (64 cores) | — | 1.0 h (K = 8) / 1.5 h (K = 12) | — | — | — |

- **Per-workflow cost** (median seconds from R2): build 3.9, I1 + R1 3.4, decision agent 9.3. Encoding (3.6 s) happens once
  per task × rendering. The estimate is conservative: R2's build made two releases per role, and R2's decision timings come
  from outputs that ran to the 16-token cap.
- **Memory:** releases are built setting-major, so at most 5 releases plus about 4 GB of float32 temporaries coexist with
  the 64 GB model. R2's peak was 66.9 GiB on an 80 GB GPU.
- **Storage:** everything large goes on /data (5.8 TB free). /home has 17 GB free and receives under 5 MB.
- **Three replicates are practical**, so no reduced scope is proposed. If needed, two replicates would cut evaluation to
  4,080 (K = 8) or 6,000 (K = 12) workflows, but only through a written amendment made before the declaration.

## 10. Validation

**Lightweight checks completed:**
- `revision_r7/tests`: 40 tests (23 original plus 17 for amendments A1–A5), CPU, tiny bf16 Qwen3 plus reads of frozen records.
- The frozen historical, R1 and R2 test suites were re-run.
- A before/after hash snapshot covered 733 existing files plus the historical records on /data.

| Check | Kind | Status |
|---|---|---|
| ρ = 0 release == `apply_c3(cache, C, 0, 0)` (CLIPONLY transformation) | synthetic (tiny model) | passed |
| Every setting × replicate release == `apply_c3(cache, C, σ, seed_rep)`, endpoint included | synthetic | passed |
| One base draw shared across σ within a replicate; different across replicates | synthetic | passed |
| Clip identical to `apply_c3` internals | synthetic | passed |
| Replicate-0 seed == historical C3_eps8192 seed for all 1,200 evaluation releases | **real historical records** (no model) | passed |
| Endpoint σ == saved σ in `records_c3.jsonl` == `noise_params(8192)` | real records + library | passed |
| No seed collisions across 4,500 units | computed | passed |
| Diagnostics: changed-coordinate fraction on the flat tensor == fraction on the released caches; cast loss detected | synthetic | passed |
| Decision agent consumes the release, and fails isolation if C0 is substituted | synthetic | passed |
| Task selection (dev 20 in {0,1}; eval 80 in {2..9}); attacks off in dev | static + real task list | passed |
| Reused R2 harness modules byte-identical to `FROZEN_R2.json` | real hashes | passed |
| Replicate-combined LR test with 1 replicate == frozen `max_statistic_test`; R1 likewise | synthetic | passed |
| Utility unit = task; incomplete replicate sets rejected | synthetic | passed |
| Refinement rule: all cases, cap, round trip; source reads no outcomes | synthetic + static | passed |
| Upstream FROZEN / FROZEN_R1 / FROZEN_R2 and historical record hashes verify | real | passed |
| Historical / R1 / R2 suites (33 / 25 / 18 tests) | real | passed |
| A1: integer operational threshold; cases A–D; non-monotone; duplicates dropped, not replaced; declared settings retained; counts read only declared, complete settings | synthetic + static | passed |
| A2: LR null permutes labels once per replicate, with the frozen seeds, shared by all layers × replicates, refitting each; replicate-mean ≠ pooled; per-replicate argmax layers retained | synthetic (spy on `oof_predict`) | passed |
| A3: δ_release (in memory) == difference of the released caches, float32; baseline casting error separate; zero-noise ratios undefined with a reason, also through the general path and in summaries | synthetic | passed |
| A4: engineering refuses after the declaration; isolated paths; report passes complete runs and stops on incomplete, non-finite or slow runs; reads no outcome field; precheck evaluation section computes no diagnostic, feature, decision or attack | synthetic + static | passed |
| A5: refinement record and selected-grid round trip; tampered counts, declaration hash or grid rejected | synthetic | passed |
| Historical CLIPONLY / C3_eps8192 **fingerprint reproduction on real Qwen3-32B caches** | **needs GPU** (`precheck_r7.py`, and at run time) | **not yet verified** |
| Real-cache numerical diagnostics (clipping frequency, cast survival) | needs GPU | not yet run |

## 11. Commands (amended order; stop before evaluation)

```bash
cd "$PRISM_ARTIFACT_ROOT/e2e_marble/revision_r7"
PY=$CONDA_BASE/envs/prism_vllm/bin/python
LOG=$PRISM_DATA_ROOT/e2e_marble/logs
$PY -m pytest -q -p no:cacheprovider tests                                     # CPU
$PY estimate_r7.py --write                                                     # COMPUTE_ESTIMATE_R7.json
# ---- pre-declaration (integrity + plumbing only) ----
$PY precheck_r7.py --device cuda:2 2>&1 | tee $LOG/r7_precheck.log             # GPU ~0.5 h; must report all_passed
$PY run_r7.py --phase engineering --device cuda:2 2>&1 | tee $LOG/r7_engineering.log
$PY engineering_r7.py                                                          # exit 0 only if passed
# ---- declaration ----
$PY freeze_r7.py --declare                                                     # PRE_R7_DECLARATION.json
# ---- development ----
$PY run_r7.py --phase dev --device cuda:2 2>&1 | tee $LOG/r7_dev.log           # ~5.7 GPU-h (single process)
$PY aggregate_r7.py --dev-summary                                              # R7_DEV_SUMMARY.json (descriptive)
$PY refine_grid_r7.py                                                          # R7_GRID_REFINEMENT.json + R7_SELECTED_GRID.json
$PY run_r7.py --phase dev --device cuda:2 2>&1 | tee $LOG/r7_dev_refine.log    # only if points were added
$PY aggregate_r7.py --dev-summary                                              # -> R7_DEV_SUMMARY_after_refinement.json
# --- review, then: freeze_r7.py --confirm-freeze ; run_r7.py --phase eval --shard 0/2 (cuda:0) & 1/2 (cuda:2) ; aggregate_r7.py
```

GPU1 is never used. Allowed devices are cuda:0 and cuda:2, asserted.

## 12. Pre-declaration amendment log (2026-10-17; nothing had been declared or run)

| ID | Amendment | Where |
|---|---|---|
| A1 | Refinement fully specified: exact integer aggregation of development R_valid; named cases A (no operational setting / ρ = 0 fails), B (only ρ = 0 operational), C (transition inside the grid), D (all operational); non-monotone validity handled by the prefix rule with re-operational settings reported; duplicates dropped, not replaced; every declared setting retained; ≤ 4 added, ≤ 12 nonzero | `config_r7.REFINEMENT_RULE`, `refine_grid_r7.py` (rewritten), §6 |
| A2 | Permutation procedures documented exactly (labels permuted, probes refitted per permutation, one permutation shared across layers and replicates, match to the frozen tests); replicate-mean vs pooled macro-F1 distinguished; per-replicate scores and selected layers retained as descriptive | `statistics_r7.py` docstring, `combined_max_statistic_test`, `pooled_lr_macro_f1`, `r1_combined`; §7 |
| A3 | δ_release = bf16(clipped + noise) − bf16(clipped), float32 subtraction and per-position norms; baseline casting error moved to separate baseline diagnostics; zero-noise ratios explicit (None with a reason; dedicated ρ = 0 record) | `protections_r7.base_diagnostics`, `noise_diagnostics`, `zero_noise_diagnostics`; `statistics_r7.diagnostics_summary`; §8 |
| A4 | Engineering moved before the declaration and fully defined (inputs, allowed checks, stop conditions, isolated output directory, outcome-blind report); precheck moved before the declaration, with evaluation-cache work restricted to predetermined integrity booleans | `config_r7.STAGES`, `config_r7.ENGINEERING`, `run_r7.py`, `engineering_r7.py` (new), `precheck_r7.py`; §5 |
| A5 | Development-derived grid saved as a separate artifact (`R7_SELECTED_GRID.json`) and bound by sha256 in `FROZEN_R7.json`; declared code and specification never edited | `config_r7.GRID_BINDING`, `refine_grid_r7.py`, `freeze_r7.py`, `run_r7.py`; §6a |
