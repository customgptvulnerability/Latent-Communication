# R4 architecture audit: cross-model portability of historical C3

**Date:** 2026-10-10.

**Status.** Audit only. No R4 specification, declaration, calibration or model execution exists, and no evaluation-family
outcome was generated. R4 is a cross-model validation on the **same** MARBLE task population; it is not an independent
task replication.

## 1. Historical integrity (verified read-only)

| Artifact | sha256 (prefix) | Status |
|---|---|---|
| `FROZEN.json` | `2538dec0…` | verifies (29/29 hashes) |
| `FROZEN_R1.json` | `6fefdae7…` | verifies |
| `FROZEN_R2.json` | `98cb1444…` | verifies |
| `R3_FEASIBILITY_REPORT.md` | `a7d080b0…` | unchanged |
| `confirm/c0_gate.json` | `fcca2fe2…` | unchanged (OUTCOME_D_STOP) |
| C0 records `confirm/records_c0.jsonl` | `a395b965…` | unchanged |
| C1 `records_c1.jsonl` | `da7bbfa1…` | unchanged |
| C2 `records_c2.jsonl` | `025ef2a3…` | unchanged |
| C3 `records_c3.jsonl` | `3b5f1c37…` | unchanged |
| ClipOnly `records_cliponly.jsonl` | `5bf63d91…` | unchanged |
| dev C0 `records_c0.jsonl` | `50ad3778…` | unchanged |

R1 and R2 outputs are covered by their freezes.

## 2. What historical C3 requires (from frozen code)

The release object is defined per sequence position t: z_t = concat over **all** layers of [K_t | V_t] (`_flat`). That
object is then globally clipped to C_KV, perturbed with i.i.d. N(0, σ²) on every coordinate, and unflattened into a
separate cache (`apply_c3`). D continues only from the pooled transformed copy, and release isolation is asserted.

This requires two properties:

- (a) every layer's cache stores the **same set of positions**, so that z_t exists for every t;
- (b) the frozen equal-token-length adjacency of the three protected renderings holds under the model's tokenizer.

## 3. Checkpoints (pinned in the frozen locality audit)

The source is `experiments/prisml_attack_a2_tail.py` (sha256 `fbd06811…`), `REGISTRY`:

| Model | Checkpoint | Revision | Frozen layers (7) | Local snapshot |
|---|---|---|---|---|
| Gemma-3-27B | `google/gemma-3-27b-it` | `005ad3404e59d6023443cb575daa05336842228a` | [5, 16, 23, 34, 41, 52, 59] | present (`$PRISM_DATA_ROOT/paper2_hf_cache`) |
| Llama-3.3-70B | `meta-llama/Llama-3.3-70B-Instruct` | `6f6073b423013f6a7d4d9f39144961bfbfbc386b` | [9, 21, 32, 44, 56, 67, 79] | present |

## 4. Gemma-3-27B

**Architecture** (from config; `transformers` 4.57.6):

- `Gemma3ForConditionalGeneration`; text model with 62 layers, 16 KV heads, head_dim 128.
- Per-layer block [K|V] = 4,096, so the full-stack object would be 62 × 4,096 = 253,952 dimensions.
- **Hybrid attention.** Only 10 layers are full attention (5, 11, 17, 23, 29, 35, 41, 47, 53, 59). The other **52 are
  sliding-window layers with window 1,024**.
- The frozen locality layers mix both types: 5, 23, 41 and 59 are full; 16, 34 and 52 are sliding.

**Cache semantics** (`transformers.cache_utils.DynamicSlidingWindowLayer.update`): sliding layers store only the last
`sliding_window − 1 = 1,023` positions
(`self.keys = full_key_states[:, :, -self.sliding_window + 1:, :]`). Full-attention layers store all positions.

**Measured on the actual MARBLE inputs.** Investigator prompts under Gemma's native template (inputs only, no model run;
500 releases):

- prompt length 461–1,677 tokens (median 796);
- **32% of prompts alone are ≥ 1,023 tokens**;
- **up to 60% of releases reach ≥ 1,023 tokens** once the reply is added. The reply is capped at 256 tokens, so the
  binding fraction is between 32% and 60%, depending on reply lengths.

For these releases, every position older than the last 1,023 is present in only 10 of 62 layers. That includes the
task description and the incident ticket containing S, which precede the evidence.

The frozen locality audit avoided this regime: it asserted `len(ids) < sliding_window` ("sliding window could bind")
and `all layers have equal cache length`. The MARBLE workflow violates that precondition.

**Consequences for C3.**

1. **The object is ill-defined.** A per-position all-layer release vector does not exist for a large fraction (32–60%) of releases.
   The only portable alternatives are new mechanisms:
   - a variable-dimension object (40,960 dimensions for early positions, 253,952 for recent ones), clipped by a single
     radius calibrated on mixed dimensionalities;
   - a per-layer-group clip;
   - forcing a full cache, which changes the model's native computation and the attacker-visible release.

   Each of these changes the security boundary or the clipping semantics. Restricting R4 to releases shorter than the
   window would change the frozen task population.
2. **The frozen adjacency fails.** Under Gemma's tokenizer, `Migraine` occupies 2 tokens in the ticket (ticket 50
   tokens), while `Chronic Back Pain` and `Moderate persistent asthma` occupy 3 (ticket 51). The equal-length,
   differ-only-at-S rendering requirement therefore fails for the frozen S classes. Gemma's own admissible group is
   different: {Chronic Back Pain, Generalized anxiety disorder, Moderate persistent asthma, Rheumatoid arthritis}.
   Adopting it would change the protected attribute.

**Classification: GEMMA — INCOMPATIBLE.** Hybrid sliding-window caching makes the historical per-position full-stack
release object ill-defined for 32–60% of MARBLE releases. In addition, the three frozen protected values do not
satisfy the equal-token-length adjacency under Gemma's tokenizer. Gemma is stopped before any calibration or evaluation,
and no substitute mechanism or population is proposed.

## 5. Llama-3.3-70B

**Architecture:**

- `LlamaForCausalLM`; 80 layers, 64 query heads, **8 KV heads**, head_dim 128, hidden size 8,192.
- `sliding_window = None`: **full attention in every layer**.
- RoPE type `llama3` (factor 8; the original context is 8,192, and every MARBLE release is ≤ about 1,600 tokens).
- The cache is a `DynamicCache` with uniform full layers, so every layer stores the same positions and z_t is
  well-defined for every t.
- **Full-stack object:** D_Llama = 80 × 2 × 8 × 128 = **163,840** coordinates per position. The per-layer block is
  2,048, the same as Qwen.
- The frozen probe features have the same shape as Qwen's: mean-pooled [K|V] of 2,048 dimensions at 7 layers.

**Tokenizer adjacency.** All three frozen values are 3 tokens with an identical ticket length (50). Llama's own
admissible group is exactly {Chronic Back Pain, Migraine, Moderate persistent asthma}. **The frozen renderings carry over
unchanged.**

**Serialization.** Llama's native template keeps the historical-form prefix property: the closed turn ends at
`<|eot_id|>`, and the consumer's encoding extends it exactly (verified on the template). Required model-native
adaptations, none of them prompt rewording:

- **Canonicalisation.** `workflow.canonical_closed_ids` hard-codes Qwen's `<|im_end|>` (151645). The R4 adapter must cut
  after the producer's `<|eot_id|>`, with the same prefix assertion.
- **System header date.** The template injects `Cutting Knowledge Date: December 2023` / `Today Date: 26 Jul 2024`.
  The date is the template default in this environment and **must be frozen explicitly**, so that it cannot drift with
  `strftime_now`.
- **Other settings.** EOS ids [128001, 128008, 128009] (frozen in `CHAT_SPEC`); no thinking flag.

**Compute layout.** About 141 GB of bf16 weights, so the model needs both permitted GPUs: `device_map="auto"`,
`max_memory {0: 70GiB, 2: 70GiB}`, as in the frozen locality audit. GPU1 is not used. The cache layers therefore live on
two devices. A port must gather each position's 163,840 coordinates onto one declared device in layer order (as `_flat`
does), then clip, add noise and scatter back. This does not change semantics, but the generator device for the Gaussian
draw must be frozen.

**Calibration note.** Historical C_KV was the median per-token norm of the full-stack object on **Paper 1 healthcare**
prompts, not on MARBLE (see `R2_C3_CALIBRATION_AUDIT.md`). R4's instruction to calibrate on MARBLE development families
reproduces the *rule* (median per-token full-object norm; σ = m(ε)·2C via the same RDP solver; empirical ratio recorded,
not used in σ) on a different calibration corpus. The R4 specification must state this explicitly.

**Classification: LLAMA — EXACT_PORT** of the historical C3 semantics: uniform full-attention cache, a well-defined
per-position all-layer object, and identical clip/noise/unflatten and isolation semantics. It needs model-native
serialization (eot-based canonicalisation, a frozen date string) and a two-GPU gather/scatter adapter. The mechanism and
security boundary are unchanged.

## 6. Compute and storage estimate (Llama only; the model occupies GPU0 and GPU2 together)

**Workload.**

- Investigator releases: 80 tasks × 3 renderings × 5 roles × 13 conditions (C0, ClipOnly, C3 × 11) = **15,600**.
- Decision workflows: 3,120 (5 decisions each).
- I1 probe releases: 3,120.
- Continuation attacks: 3,120 releases, each two scoring passes plus 16-token generation.

**Per-workflow cost.** Qwen-32B measured about 18 s per workflow in R2 under GPU contention (decisions 10 s, build and
verify 5 s, attacker 4 s). Llama-70B has about 2.2× the parameters and, with `device_map` pipeline placement, no
cross-GPU parallelism, so allow **about 35–45 s per workflow**.

**Totals.**

| Item | Estimate |
|---|---|
| Fixed-reply generation (80 tasks × 5 roles × ≤ 256 tokens) | ≈ 3 h |
| Development work: calibration on 300 dev C0 releases, engineering task, tests | ≈ 2–3 h |
| Evaluation | **≈ 31–39 h wall** |
| **Total** | **≈ 36–45 h exclusive use of both GPUs**; a single shard, since the model spans both GPUs and sharding by task index is not possible |
| CPU (frozen LR/MLP, 13 conditions × ≈ 2–3 min; R1 statistics) | < 1 h |
| Peak GPU memory | ≈ 70 GiB per GPU (weights 141 GB + caches ≈ 0.4 GB per release + float32 flat object ≈ 1 GB) |
| Disk | ≈ 20–25 MB JSONL + ≈ 180 MB I1 features on `/data` |

**Deterministic layout.** One process, tasks in ascending id order, append-only and resume-safe.

## 7. Summary

| Model | Classification | Reason |
|---|---|---|
| **Gemma-3-27B** | **INCOMPATIBLE** | 52/62 layers are sliding-window (1,024). 32–60% of MARBLE releases exceed the window, so the per-position all-layer C3 object is undefined. The frozen protected values are not equal-length under Gemma's tokenizer (Migraine 2 tokens vs 3) |
| **Llama-3.3-70B** | **EXACT_PORT** | Full attention, uniform cache, D = 163,840, frozen renderings equal-length. Needs model-native serialization (eot canonicalisation, frozen date) and a two-GPU gather/scatter |

If R4 proceeds, it would evaluate one additional architecture (Llama), and Gemma would be reported as an
architecture-level limitation (Case E). Proceeding requires the full specification, declaration and freeze, and about
40 h of exclusive use of both permitted GPUs.
