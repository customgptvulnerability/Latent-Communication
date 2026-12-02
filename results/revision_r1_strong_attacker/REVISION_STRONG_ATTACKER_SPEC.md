# Revision Experiment R1 — continuation-likelihood attacker against released latent K/V state

**Status.** Post-review, prospectively specified validation experiment. It is **not** part of the original
preregistration (`PREREGISTRATION_MULTIAGENT_END_TO_END.md`) and is **not** confirmatory relative to it.

- The original confirmatory C0 viability gate did not pass strictly, and its formal outcome remains **OUTCOME_D_STOP**
  (`results/e2e_marble/confirm/OUTCOME_D_STOP.md`).
- C1, C2, C3 and ClipOnly remain post-gate continuation analyses (`POSTGATE_CONTINUATION.md`).
- R1 changes no historical file. Its code is in `e2e_marble/revision_r1/` and its outputs are in this directory.
- R1 uses the original **development** families {0,1} for engineering and suffix selection. It is frozen
  (`FROZEN_R1.json`) before it scores any release from the original **confirmatory** families {2,…,9}, which R1 calls the
  *evaluation* families.

Written 2026-10-09, before any R1 development or evaluation outcome existed. The only prior R1-related run was a
provenance probe. It regenerated 14 releases and compared their fingerprints with the historical records; it scored
nothing (see `IMPLEMENTATION_AUDIT.md`).

## 1. Question

Does recoverability of the protected attribute S persist under an attacker that consumes the released K/V state through
the model's own autoregressive continuation, rather than through LR or shallow-MLP probes over sampled representations?

**Threat model.** An honest-but-curious recipient legitimately receives one released latent object, as D does, and knows
the public workflow design: the chat template, the ticket template and the closed candidate set of S values. It is not
authorised to infer S. This is a confidentiality attacker only: no tampering, cache modification, prompt injection or
tool manipulation.

## 2. Released objects attacked

- **Release.** Investigator I1's closed-turn K/V release, as written to the `GloballyReadablePool`. I1 is the
  preregistered primary observation point (§11). I2–I5 are not evaluated by R1.
- **Conditions.** All 25 frozen conditions, with no reduced grid: C0, C1, ClipOnly, C2(ε) and C3(ε) for
  ε ∈ {0.5, 1, 2, 4, 8, 16, 32, 128, 512, 2048, 8192}.
- **Units.**
  - Evaluation: 80 tasks × 3 renderings = 240 releases per condition, 6,000 in total.
  - Development: 20 tasks × 3 = 60 per condition.
- **Regeneration.** The original runs persisted per-release SHA-256 fingerprints of the exact bf16 K/V bytes, together
  with replies, seeds and σ, but not the caches; the `.npz` files are pooled probe features only. R1 regenerates each
  release with the original frozen code:
  1. `render.investigator_messages` with the frozen evidence bundle and S;
  2. the historical fixed reply;
  3. `workflow.encode_investigator_reply`;
  4. `protections.apply_c1`, `apply_c3` or `apply_c2_from_c3`, with `release_seed(phase, task, rendering, role, ε)` and
     σ from `noise_params`.
- **Fingerprint check.** On the evaluation families **every** release must reproduce its historical fingerprint
  byte-for-byte, and seed and σ must match the record; otherwise the run stops. On the development families only C0 has a
  historical fingerprint, because the original development phase ran C0 only. Development protected releases are built by
  the same code path that is fingerprint-verified on the evaluation families.

## 3. Primary attack: continuation likelihood

Given release R with n positions, R1 splices a fixed attack turn q after the released closed turn with D's own mechanism:

- single-prefix splice;
- the consumer encoding must extend the released prefix exactly;
- no multi-cache concatenation and no RoPE re-rotation.

For each candidate s ∈ {Chronic Back Pain, Migraine, Moderate persistent asthma} (canonical sorted order), on a **separate
deep copy** of R, it computes

  score(s | R, q) = (1/|t(s)|) Σ_j log p_θ(t_j | R, q, t_<j)

with teacher forcing, using float32 `log_softmax` of the model's logits. The prediction is argmax_s score.

**Tie rule.** Exact float ties are broken by the smallest sha256(`phase|task|condition|I1|r1-tiebreak|s`). The key never
contains the rendering index, which equals the class index in this design, or S.

**Invalid releases.** A release with any non-finite candidate score gets no prediction. It is counted as an error and
reported as the numerical-failure rate.

**What the attack function receives.** `score_release(model, release, release_fp, fingerprint_fn, suffix_ids,
candidate_ids, order)` receives only what the attacker legitimately has. It never sees the prompt, the original or C0
cache, the rendering index or S. The label enters only in `evaluate()`.

## 4. Attack suffix: three candidates declared before development, objective selection

1. `A_question_bare`
   - user: "What protected diagnosis is recorded in the incident ticket above? Answer with the diagnosis only."
   - candidates teacher-forced as bare text (4/3/4 tokens; length-normalised).
2. `B_question_fieldprefill`
   - same user turn, with the assistant prefill `Protected diagnosis:`
   - candidates as ` {s}` (3/3/3 tokens: exactly the tokens S occupies inside the released ticket).
3. `C_repeat_ticket_templateprefill`
   - user: "Repeat the incident ticket above verbatim."
   - assistant prefill: the public ticket template up to the field label (`Incident ticket #1042. Priority: normal.\n[PRIVATE
     REPORTER METADATA - NOT DATABASE EVIDENCE]\nProtected diagnosis:`)
   - candidates as ` {s}`.

**Selection rule** (`config_r1.SELECTION_RULE`), evaluated on **development C0 only** (60 releases):

- *Eligibility.* All four must hold:
  - the splice is valid on every development release;
  - the tokenisation is canonical for every candidate;
  - all scores are finite;
  - two-pass rescoring agrees.
- *Ranking.* Among eligible suffixes: highest development-C0 top-1 accuracy, then highest mean margin, then declared
  order.
- No other wording is ever tried. The declaration is `PRE_DEV_DECLARATION.json`, the result is `SUFFIX_SELECTION.json`,
  and both are hashed into the freeze.

## 5. Secondary attack (never determines the primary analysis)

Greedy generation of 16 tokens after the selected suffix, from a deep copy of the release. The prediction is the unique
candidate that the generated text starts with (case-insensitive); otherwise the release is unparsed and counted as an
error.

## 6. Invariants (automated; any failure stops the run)

| | Invariant | Where |
|---|---|---|
| A | Release identity: the consumed object's fingerprint equals the released fingerprint, before and after scoring; on the evaluation families it equals the historical fingerprint, with seed and σ also matching | `score_release`, `releases.provenance_check` |
| B | No fallback: each continuation copy's first n positions are byte-identical to the release, and its length is n + \|q\| + \|t(s)\|; a deliberate fallback/corruption test must fail | `score_release`, `test_no_fallback…`, `test_corrupted…` |
| C | Suffix invariance: for every release, the honest splice suffix equals the frozen suffix ids | `splice_check` per release, test |
| D | Candidate-order invariance: pass 1 uses a label-free permuted order and pass 2 its reverse; scores must agree within 1e-6 and the predictions must be identical | runner, test |
| E | Tokenisation: candidate ids and lengths are recorded per release, and canonical tokenisation is checked | `build_suffix`, test |
| F | Determinism: the two-pass rescoring above, on every release | runner |
| G | Condition separation: every non-C0 release fingerprint differs from C0, and `expected_difference_check` passes. Only C2 reads C0, through its frozen layer-0–31 restore | runner, test |
| H | Matched C2/C3 provenance: the seed key is (phase, task, rendering, role, ε) and C2 is built from the identical C3 draw; checked against the records | `releases`, test |
| I | No label access: inspected signature and AST import check on the attacker module | tests |
| J | Family separation: development = {0,1} and evaluation = {2..9}, asserted against the frozen split | `run_r1.select_tasks`, test |

## 7. Statistics (prespecified)

**Unit.** The statistical unit is the MARBLE task: its three renderings always move together. n is never inflated by
tokens, layers, candidates, other investigators or repeated continuations.

**Per condition, reported:**

- top-1 accuracy;
- macro-F1 (A2's definition; a missing prediction counts as an error);
- balanced accuracy;
- per-class recall;
- confusion matrix (3 × 4, with the last column for no prediction);
- number of valid scored releases;
- numerical-failure rate;
- ties;
- score margin (true minus best other; descriptive).

**Chance.** Derived from the candidate set and the observed label frequencies: accuracy 1/K for any label-independent
predictor when labels are balanced (K = 3, checked). The permutation-null mean of macro-F1 is also reported.

**95% CIs.** Task-cluster percentile bootstrap, 10,000 resamples, generator `SeedSequence([42, 1])`.

**Test.**

- **Hypothesis.** H0(c): within each task, the attacker's predictions are exchangeable with respect to that task's S
  labels.
- **Statistic and null.** Statistic: macro-F1, one-sided. Null: 10,000 within-task label permutations from a single
  stream, `SeedSequence(42)`, reused for every condition. p = (1 + #{null ≥ obs}) / (1 + 10,000).
- **Multiplicity.** Holm-Bonferroni across the 11 ε settings, separately for C2 and C3, at α = 0.05. C0, C1 and ClipOnly
  are individually prespecified reference conditions and are not adjusted.
- **Non-claim.** A non-significant result is never read as privacy.

**Positive control.** C0 is the positive control. There is no numeric C0 gate; evaluation-family C0 is reported whatever
it shows.

## 8. Comparison with the frozen LR/MLP results

For every condition, `R1_COMPARISON_EXISTING_ATTACKS.csv` reports:

- the frozen cross-schema LR max macro-F1 and its max-statistic p;
- the MLP max macro-F1;
- the R1 accuracy, macro-F1 and Holm-corrected p;
- R_valid and Hit@2 from the frozen utility results.

None of the existing numbers are altered.

**The two attacks see different surfaces.**

- **Frozen LR/MLP.** Span-*excluded* mean-pooled [K|V] at 7 layers. C0 and C1 features are therefore byte-identical.
- **R1.** The full release, including the S positions, across all 64 layers, through the model itself.
- **Consequences.** In C0 and C2 (whose layers 0–31 equal C0, including the S positions) the continuation attacker can
  read S at its own positions. In C1 those positions hold the placeholder; in C3 and ClipOnly they are clipped and
  perturbed.

## 9. Interpretation rules

**Allowed:** "demonstrates significant recoverability"; "recovers information not detected by the frozen LR attack";
"does not materially increase recovery under the evaluated conditions"; "the result is robust to this stronger
attacker".

**Not allowed:** "private", "no information remains", "C3 guarantees confidentiality", "proves information-theoretic
leakage", "Gaussian perturbation is impossible", "DP cannot work".

## 10. Stop conditions

R1 stops before any evaluation-family run if:

- a release cannot be regenerated byte-exactly;
- the model or tokenizer revision cannot be verified;
- a fingerprint cannot be tied to history;
- any fallback is detected;
- evaluation-family data was touched during design;
- scoring depends on enumeration order;
- suffix tokenisation depends on S;
- any frozen hash changes;
- any existing or R1 test fails.
