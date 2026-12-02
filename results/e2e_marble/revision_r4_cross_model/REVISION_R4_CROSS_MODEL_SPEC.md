# Revision Experiment R4: cross-model end-to-end validation of release-wide perturbation (Llama-3.3-70B only)

## Status and scope

R4 is a post-review, prospectively specified **cross-model validation on one additional architecture**.

**It is not:**

- a two-model replication;
- an independent task replication (the same 100 MARBLE tasks are reused);
- a repair of C0 (the original C0 gate remains **OUTCOME_D_STOP**);
- a confirmatory re-labelling of C1–C3 or ClipOnly (they remain post-gate continuation analyses);
- a formal DP evaluation;
- evidence about Gemma.

R1, R2 and R3 are unchanged.

**Question.** Does the qualitative C3 recoverability–utility behaviour observed with Qwen3-32B reproduce on
Llama-3.3-70B when the following are retained?

- the same MARBLE workflow and task population;
- the same protection semantics;
- the same calibration procedure *and source*;
- the same protected values and ε-like grid;
- the same utility metrics and attack logic.

The strongest permitted positive claim is: *"The Qwen C3 behaviour reproduces on one additional full-attention
architecture, Llama-3.3-70B."*

## 1. Gemma-3-27B: CASE E, architecture incompatible (permanent)

The evidence is in `R4_ARCHITECTURE_AUDIT.md` (sha256 `f83cc876…`). There are two independent reasons:

1. **Sliding-window cache.** 52 of 62 layers use a 1,024-token window (the `transformers` sliding layer keeps the last
   1,023 positions). For 32–60% of MARBLE releases, early positions are therefore absent from those layers, so the
   historical per-position all-layer C3 object is undefined.
2. **Token lengths.** The frozen protected values are not equal-token-length under Gemma's tokenizer: `Migraine` is
   2 tokens, the other two are 3.

No workaround is attempted: no alternative protected-value set, no cache forcing, no per-group clipping, no
variable-dimensional release and no task filtering. Gemma receives **no R4 runs**.

**Paper-facing statement (prepared, not inserted):**

> Gemma-3-27B could not be included in the end-to-end C3 replication without changing the evaluated release boundary.
> Its hybrid sliding-window cache truncates early positions in 52 of 62 layers for sufficiently long MARBLE releases,
> so the historical per-position all-layer C3 object is not defined. In addition, the frozen protected-value set is not
> equal-token-length under Gemma's tokenizer. We therefore report Gemma as architecture-incompatible rather than
> silently altering the mechanism or task population.

## 2. Llama-3.3-70B: EXACT_PORT

**Checkpoint.**

- `meta-llama/Llama-3.3-70B-Instruct` @ `6f6073b423013f6a7d4d9f39144961bfbfbc386b`, taken from the frozen locality audit
  (`experiments/prisml_attack_a2_tail.py`, sha256 `fbd06811…`, `REGISTRY["llama33_70b"]`).
- bf16 precision; tokenizer from the same snapshot.

**Architecture.** 80 layers, 8 KV heads and head_dim 128, with full attention in every layer and a uniform
`DynamicCache`. The release object is **163,840** values per position (80 × {K,V} × 8 × 128).

**Frozen attack layers:** [9, 21, 32, 44, 56, 67, 79], the locality-audit `primary` set.

**Protected values.** Chronic Back Pain, Migraine and Moderate persistent asthma: each 3 tokens in the ticket context,
ticket length 50 for all three. This is Llama's own admissible equal-length group and is asserted at run time.

**Model-native serialization** (not prompt adaptation):

- the chat template is rendered with the frozen `date_string = "26 Jul 2024"`, which prevents time-dependent
  serialization through the template's `Today Date` line;
- the closed turn is canonicalised in historical form, but cut after Llama's `<|eot_id|>` (128009) rather than Qwen's
  `<|im_end|>`, with the same prefix assertion;
- EOS ids are [128001, 128008, 128009], from the frozen `CHAT_SPEC`;
- there is no thinking flag.

**Two-GPU layout.** The model spans `cuda:0` and `cuda:2` (`device_map="auto"`, `max_memory {0: 70GiB, 2: 70GiB}`,
as in the locality audit). For every release:

1. each position's 163,840 values are gathered, in `protections._flat` order, onto the processing device `cuda:2`;
2. the historical float32 global L2 clip is applied there;
3. the deterministic Gaussian draw is applied there, with the generator on `cuda:2`;
4. the result is cast and unpacked back into each layer's bf16 cache on its own device.

No layer is omitted. Equivalence was checked on the real model and real dev cache: the gathered object equals
`protections._flat` of a single-device copy, and the multi-GPU C3 and ClipOnly results are byte-identical to the
historical `protections.apply_c3` on a single-device copy (`R4_LLAMA_PRECHECK.json`).

## 3. Calibration: the historical source and rule, only the model changes

**Source.** This reproduces `experiments/gate3r_stage4_kv_calibration_qwen3_32b.py` exactly:

- `random.Random(42)` samples 20 `healthcare_lenmatched` pairs, then 20 `legal_lenmatched` pairs, from Paper 1;
- the text is `tau_text` plus the domain suffix;
- tokenisation is `tokenizer(text, truncation=True, max_length=4096)` with default special tokens (Llama adds
  `<|begin_of_text|>`), followed by one forward pass.

**Fidelity.** The reconstructed pair set (sha256 `334839a8…`) gives exactly the historical **4,463** positions under
Qwen's tokenizer. No MARBLE data is used.

**Erratum.** `R2_C3_CALIBRATION_AUDIT.md` and earlier discussion describe this source as "40 Paper 1 healthcare pairs".
The frozen code uses 20 healthcare plus 20 legal pairs. R4 follows the code, that is, the exact 40 pairs. The R2 file
is frozen and is not edited.

**Rules.**

- C_KV,Llama = median over all τ-text token positions of the L2 norm of the 163,840-dimensional object.
- The empirical outside-span ratio is recorded only; it never enters σ.
- **σ_Llama(ε) = m(ε) · 2 · C_KV,Llama.** Here m(ε) comes from the frozen `protections.solve_noise_multiplier` (the RDP
  solve in radius mode at clipping 1), with δ = 1e−5 and `compute_noise_std` in diameter mode.
- ε-like grid: {0.5, 1, 2, 4, 8, 16, 32, 128, 512, 2048, 8192}. These are calibration labels: not formal DP, and not
  comparable across models as guarantees.
- Qwen's numerical C_KV is **not** reused. A MARBLE-development C_KV is not computed for the primary mechanism.

**Seeds.** `release_seed("r4", "llama33_70b", "confirm", task, rendering, role, ε)`; the draw is
`torch.Generator(cuda:2).manual_seed(seed)` on the gathered [seq, 163840] float32 object.

## 4. Conditions and workflow

**Conditions.**

- **C0:** the unprotected release.
- **ClipOnly:** C3's clip with σ = 0, through the same gather/clip/scatter path.
- **C3(ε):** the 11 settings.

C1, C2 and STRUCTGAUSS are not run.

**Workflow.** The frozen MARBLE workflow is used unchanged:

- renderer and investigator/decision prompts (`render.py`);
- five roles;
- S-neutral fixed replies, generated once per task and role by Llama (greedy, 256 tokens) and replayed for every
  rendering and condition;
- the decision agent D, splicing each pooled release separately (16 tokens);
- the frozen parser (`workflow.parse_score`) and invalid-decision rule (`workflow.decide`): no imputation, at least two
  parseable scores required;
- release-isolation assertions.

In Stage C, every C0 cache must reproduce its Stage-A fingerprint.

**Population.** The 80 evaluation-family tasks (families 2–9): 40 single-cause tasks for the primary analysis and
40 two-cause tasks for the secondary analysis. Each task has 3 renderings and 5 roles, giving 15,600 investigator
releases in total.

**Order.** Single process, ascending task id, append-only and resume-safe. Shard order is irrelevant.

## 5. Staged execution gate (frozen before Stage A)

**Stage A** runs C0 and ClipOnly on all 80 evaluation tasks. `aggregate_r4.py --stage A` then computes the gate
mechanically. Viability means single-cause Hit@2 ≥ 0.50 **and** a task-bootstrap 95% lower bound > 0.40, using frozen
`utility.utility_summary` (10,000 resamples, seed 42, strict inequality, full precision). "Operational" means
R_valid ≥ 0.95.

| Case | Condition | Action |
|---|---|---|
| A1 | C0 viable, C0 R_valid ≥ 0.95, ClipOnly R_valid ≥ 0.95 | run all 11 C3 settings (primary) |
| A2 | C0 and ClipOnly operational, but C0 not viable | **prespecified:** run all 11 C3 settings as a *descriptive* paired analysis; the baseline is not confirmatory; the operating-point test is `BASELINE_NOT_SUFFICIENT_FOR_OPERATING_POINT_TEST` |
| A3 | C0 R_valid < 0.95 | STOP before C3; baseline-ineligible (outcome D) |
| A4 | C0 operational, ClipOnly R_valid < 0.95 | STOP before C3; the port is confounded |

Stage C refuses to start unless `FROZEN_R4.json` verifies and the gate file records A1 or A2.

## 6. Analysis

**Utility.**

- R_parse, R_valid and single-cause Hit@2 with a task-bootstrap 95% CI (primary).
- Two-cause ExactSet, two-cause Recall@2 and top-two agreement with Llama C0 (secondary).
- Paired task-level differences versus Llama C0 and versus ClipOnly (paired task bootstrap, 10,000 resamples).

Rescoring uses frozen `workflow.decide`, through `statistics_r2.rescore`, which mirrors `analyze_c3_utility.py`.

**Direct LR attack (primary recoverability).**

- Features: frozen span-excluded mean-pooled [K|V] at the 7 frozen Llama layers, from the I1 release.
- Analysis: frozen `privacy.evaluate_condition` with leave-one-family-out over 8 families, LR plus MLP, and the
  max-statistic with 1,000 within-task permutations.
- **Holm** across the 11 C3 settings, within this model.

**Continuation attack (secondary).**

- The frozen R1 attacker (`attack_continuation`), with its selected suffix specification
  (`C_repeat_ticket_templateprefill`).
- Rebuilt with Llama serialization: suffix and candidate ids from the Llama tokenizer, canonical tokenisation asserted,
  and splice validity checked per release.
- Two passes with reversed order, the label-free tie-break, the frozen validity rule and 16-token greedy generation
  (secondary).
- Statistics: `statistics_r1.condition_summary` (10,000 within-task permutations) with Holm across the 11 C3 settings.

**Statistical unit.** The task; renderings, roles and candidates are never independent observations.

## 7. Operating point and outcomes

**Candidate operating point.** A C3 setting qualifies only if all four hold:

1. R_valid ≥ 0.95;
2. the Hit@2 task-bootstrap lower bound is > 0.40;
3. the LR max-statistic p after Holm(11) is > 0.05;
4. the R1 p after Holm(11) is > 0.05.

A candidate is not a privacy guarantee, and a non-rejection is not evidence of confidentiality.

**Outcomes** (`config_r4.OUTCOMES`, frozen):

| Case | Definition |
|---|---|
| **A** | Gate A1 and no candidate point: the Qwen observation reproduces on one additional full-attention architecture |
| **B** | Some candidate point exists: the trade-off does not reproduce uniformly, and the paper is materially revised |
| **C** | Mixed or partial: e.g. utility survives at some setting but an attack is significant. Reported as a model-dependent frontier |
| **D** | Gate A2, A3 or A4: R4 cannot answer the operating-point question; C3 effects are descriptive |
| **E** | Gemma (architecture incompatible) |

## 8. Claim boundaries

- The same MARBLE tasks are reused, so this is cross-model validation, not task replication.
- Only isotropic C3 is tested across models; STRUCTGAUSS remains Qwen-specific.
- ε-like values are empirically calibrated and are not cross-model privacy guarantees.
- Non-significant attacks prove nothing about confidentiality.
- One additional architecture only. No statement about "models" or "architectures" in general is made without that
  qualifier.
- Production agent architectures are out of scope.
