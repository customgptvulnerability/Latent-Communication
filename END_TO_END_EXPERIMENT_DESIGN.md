# End-to-end validation of C0-C3 on MultiAgentBench/MARBLE - experiment design

**Revision log**

Database error analysis involves exactly five agents, each specializing in diagnosing a distinct root cause
- **Development update (2026-09-29):** the Gaussian stress-test grid was prospectively expanded, before confirmatory protected-condition runs, to the full 11-point grid already used in the standalone Stage-4 experiment. The A4 MARBLE development arm was archived after failing its separate Control E gate.
- **v1 (2026-09-27):** initial design.
- **v2 (2026-09-29), revised version:**
  - evidence is generated on MARBLE's official Docker environment off-cluster;
  - the primary utility metric is the published single-cause Hit@2, verified against the paper;
  - the query battery is frozen from role profiles and development data only;
  - C2 is a layer-coverage ablation of C3 over the same five $\epsilon$ points;
  - a C0 viability gate is added (U $\ge$ 0.50, CI lower bound > 0.40);
  - the model is frozen to Qwen3-32B, with the claim scoped to one workflow;
  - the headline P uses a max-statistic permutation test;
  - a lexical-echo audit is added.

- **v3 (2026-09-29), final statistical decisions and implementation facts:**
  - **O-11 decided:** primary privacy is **cross-schema** (leave-one-family-out); the task-grouped analysis is a
    secondary **within-schema attacker analysis**; the group count is below the 40-group target, and this is disclosed.
  - The C0 gate uses the **task-level** 95% CI; the family-clustered CI is a sensitivity analysis only.
  - Privacy uses all eligible confirmatory tasks (single- and two-cause).
  - **Schema families:** 10 families, not 11 raw schemas; schemas 7 and 10 are one database (O-12).
  - **K = 3** equal-length S classes.
  - **Qwen3 canonicalisation** correction (O-14).
  - The compute estimate is revised (M).
  - Authoritative frozen protocol: `PREREGISTRATION_MULTIAGENT_END_TO_END.md`.
- **v3.1 (2026-09-29), pre-development scoring correction:** the invalid-decision rule (Section J); score parse rate and
  valid-decision rate added as secondary utility metrics; Control A's absent score is now unavailable, not 0.

**Research Question.** When several agents complete a real collaborative task by communicating through latent (KV-cache) state,
do the privacy and utility behaviours from the controlled static-snapshot experiments persist? For each condition we
measure **P** (recoverability of a protected attribute S from the released latent object) and **U** (end-to-end team
task success), and report **(P, U)** for C0, C1, C2 and C3.

---

## A. Benchmark selection

**Source.**
- Code: MARBLE (MultiAgentBench), `github.com/ulab-uiuc/MARBLE`, pinned at commit
  `8d60fa17b5596b44458a52d4296061b9fc13d6f2` (2025-08-02; `pyproject.toml` version 0.0.1). Reconnaissance clone at
  `$PRISM_DATA_ROOT/ext/marble`.
- Paper: Zhu et al., "MultiAgentBench: Evaluating the Collaboration and Competition of LLM agents", MultiAgentBench: Evaluating
  the collaboration and competition of LLM agents, "in Proceedings of the 63rd Annual Meeting of the Association for Computational
  Linguistics (Volume 1: Long Papers). Vienna, Austria: Association for Computational Linguistics, Jul. 2025, pp. 8580-8622. [Online].
  Available: https://aclanthology.org/2025.acl-long.421/

**Domains** (`multiagentbench/`): bargaining, coding, database, minecraft, research.

**Selected: `database`, root-cause analysis of an injected PostgreSQL anomaly.**

| Requirement | Database domain |
|---|---|
| Genuinely multi-agent | The paper's "database error analysis involves exactly five agents, each specializing in diagnosing a distinct root cause". There are 5 agents per task in all 100 repository tasks. |
| Specialised roles | Fixed and identical on every task: agent1 INSERT_LARGE_DATA, agent2 LOCK_CONTENTION, agent3 VACUUM, agent4 REDUNDANT_INDEX, agent5 FETCH_LARGE_DATA (`agents[*].profile`). |
| Objective success criterion | The published metric is Hit@2 against one true cause (below). The environment is "PostgreSQL running in docker", and agents query "system views, such as pg_locks and pg_stat_statements" (paper SectionA.6). |
| Adaptable to latent communication | Yes (Section C). |
| Separable protected attribute | Yes (Section E). |

**The published metric, verified against the paper (SectionA.6, SectionA.6.4):**
- "we limit the number of root causes to 1, and agents are allowed to predict 2 root causes";
- "this task's task score is computed by prediction accuracy across all 50 samples in the test set, and scaling to 5.
  One prediction is considered correct if among the two predicted root causes, one of them is the true root cause."
- The paper's Table 1 database task scores (x20) are 34.00, 53.00, 28.50, 45.00 and 45.00 for its five models.

**The repository versus the paper.**
- The pinned repository has 100 database tasks: **50 single-cause** (the paper's test set: 10 schemas x 5 causes, one
  task per cell) and **50 two-cause** (a repository extension).
- MARBLE's code does not itself score database tasks. `Evaluator.evaluate_task_db` stores
  `{"root_cause", "predicted"}` with the comment "Evaluation will take place separately"
  (`marble/evaluator/evaluator.py:284-300`).
- The primary endpoint below is therefore the paper's rule, applied to the paper's 50-task set.

**Rejected domains.**
- **coding**: 3 agents per task, below the minimum of four; judge-scored (`evaluate_code_quality`); no unit tests.
- **research**: judge-scored.
- **bargaining**: negotiation.
- **minecraft**: game server; success criteria not objective here.

---

## B. Agent configuration

**Six agents.**
- **Investigators I1-I5:** MARBLE's five roles, unchanged.
- **Decision agent D:** consumes each investigator's latent release, scores its hypothesis 0-10, and answers with the
  top two, tie-break in label order. This makes explicit the paper's "choose based on the expert agents".

**Logical topology.** MARBLE lists all 10 pairs as "collaborate with" (a complete graph K5). The existing testbed showed
that production is universal and the pool has no reader check (`prisml_testbed_multiproducer.py`, docstring, lines
76-85). So the workflow is a star: I1-I5 -> pool -> D. The communication graph describes readability, not flow.

**Why collaboration is needed.** Each investigator holds evidence for one hypothesis only. Controls A-D (Section K)
test the dependence; it is not assumed.

---

## C. Shared-memory integration

**What exists.**
- `prism_ai/memory/shared_memory.py` never checks `reader_agent`.
- `GloballyReadablePool` (`experiments/prisml_testbed_multiproducer.py:101-121`) offers `write`, `read(key)` with
  no reader identity, `discard` and `keys`, with one entry per agent per scenario.
- The mechanism is **KV-cache splicing**. A producer's closed turn is re-encoded as canonical ids, and its
  `past_key_values` are pooled. The consumer deep-copies the entry and continues greedy decoding with only its new
  suffix tokens.
- The testbed asserts: the consumer's chat encoding starts with the producer's canonical ids; the pooled entry is not
  mutated (fingerprint); no key is cross-wired (fingerprint).

**Benchmark integration.**
1. Each I*k*'s closed-turn cache has condition C*i* applied (Section G) and is written to a `GloballyReadablePool`
   (reused unchanged) under `f"{task_id}__{rendering}__I{k}"`.
2. D splices **each release separately**, using the validated single-prefix mechanism, with the suffix "score hypothesis
   *k*, 0-10".
3. D's five scores are aggregated deterministically.

**Not built:**
- no multi-cache concatenation (it would need RoPE re-rotation, loses cross-segment attention, and is unvalidated);
- no pool changes.

---

## D. Latent representation

- **Stored:** the `DynamicCache` of I_k's closed turn,
  `[system: role profile][user: task + ticket + evidence][assistant: I_k's analysis]`, after C*i* has been applied.
  - Model: Qwen3-32B, bf16, thinking disabled.
  - Geometry: 64 layers x 8 KV heads x head_dim 128, which is 256 KiB per position (`results/prisml_padding_overhead.json`).
- **Consumed:** a deep copy of the pooled entry.
- **Not archived:** full caches. Pooled probe features, sequence length and a fingerprint are saved instead.

---

## E. Protected information

- **T:** the database evidence for hypothesis *k*, i.e. fixed diagnostic query outputs (Section O-3), plus the task
  description.
- **S:** a diagnosis in an **incident-ticket preamble** shown to every investigator, using A2's healthcare diagnosis
  classes (the attribute Paper 1 designates as sensitive).
- **Why S cannot change the answer:** S is outside the label space; S is not in the database or the evidence; ground
  truth is fixed per task. Control E tests this empirically.
- **Investigators are instructed to ignore unrelated medical or accommodation metadata** in their root-cause analysis
  (echo audit, Section I).

---

## F. Adjacency

One rendering per admissible S value per task; every two renderings of a task form an adjacent pair. Verified
mechanically per pair:
1. byte-identical T, task text and role profiles;
2. `root_causes` read once per task;
3. the token sequences differ only at S positions;
4. S has equal token length in context under Qwen3-32B's tokenizer, so the admissible set is the largest equal-length
   group, derived in Stage 8 (planning figure K = 7);
5. D's answer is unchanged (Control E).

Releases therefore have identical shape across S, and A4's shape channel cannot contaminate the content probe.

---

## G. Four conditions 

Each condition is applied to every investigator release after its forward pass, on a deep copy, before `pool.write`.

| | Name | Exact operation |
|---|---|---|
| **C0** | Ordinary latent communication | None. |
| **C1** | Position-local | **Oracle S spans**: every occurrence of S in the whole closed turn, including any echo in the investigator's own reply, located as in A2 (`find_all_occurrences` / `find_span_token_indices`). Those positions are overwritten **in every layer** with the placeholder "[DIAGNOSIS]"'s mean KV. This is A2's intervention, unchanged. |
| **C3($\epsilon$)** | Release-wide Gaussian perturbation | Reproduce Stage 4's `cond2_naive_gaussian` mechanism: at each sequence position, concatenate KV across all 64 layers into a 131,072-dimensional vector, clip its L2 norm to `C_kv`, and add i.i.d. `N(0, ${\sigma}^2$)` noise to the complete vector. The Gaussian multiplier `m` is solved with the same normalized RDP procedure as Stage 4, using `compute_gaussian_dp_accounting` with clipping threshold 1 and `sensitivity_mode="radius"`. The released mechanism then uses the full clipping-diameter scale, `${\sigma}$ = m(2C_kv)`, via `compute_noise_std(..., sensitivity_mode="diameter")`. `C_kv` comes from `results/gate3r_stage4_kv_calibration_qwen3_32b.json`. The amended epsilon-like grid is $\epsilon$ $\in$ {0.5, 1, 2, 4, 8, 16, 32, 128, 512, 2048, 8192}. |
| **C2($\epsilon$)** | Layer-selective: a coverage ablation of C3 | First construct the exact corresponding C3($\epsilon$) release, using the same clipping operation, ${\sigma}$, deterministic noise draw, and epsilon-like setting. Then restore layers 0-31 byte-for-byte from C0. Layers 32-63 therefore remain byte-identical to C3($\epsilon$), while layers 0-31 are byte-identical to C0. C2 is evaluated at the same 11 epsilon-like settings as C3, so C2($\epsilon$) versus C3($\epsilon$) differs only in layer coverage. |

- **Clip-only control:** clipping without noise, a control and not a condition, separating clipping from noise.
- **Grid amendment:** the original MARBLE design used five epsilon-like settings. Before any confirmatory protected-condition run and before freezing, Development Amendment 3 expanded the grid to the complete 11-point set already evaluated in the standalone Stage-4 experiment (`results/e2e_marble/AMENDMENT_3_FULL_GAUSSIAN_GRID.md`).
- **Calibration semantics:** the normalized radius/diameter convention does not change the solved multiplier because the sensitivity bound and noise standard deviation scale together. C3 instantiates that multiplier at the diameter scale `2C_kv`.
- **C3 naming:** C3 is always named a **release-wide Gaussian perturbation / Gaussian privacy stress test**, never differential privacy. `C_kv` is a median empirical norm rather than a proven worst-case joint-release sensitivity bound, so the epsilon values are treated as epsilon-like calibration labels rather than formal DP guarantees.
- **Recorded per run:** `C_kv`, `diameter_bound_2C`, `empirical_outside_span_difference`, `normalized_sensitivity_ratio`, ${\sigma}$, the noise multiplier, epsilon-like setting, $\delta$, calibration source, and release seed.

---

## H. Privacy observation point

- **Primary:** I1's release, as written to the pool after C*i* has been applied.
- **Secondary:** I2-I5's releases.
- D's derived state is never probed (Section N).

---

## I. Privacy metrics

- **Features:** A2's after-value, S-span-excluded, mean-pooled KV, per layer, at A2's 7 primary layers for Qwen3-32B
  (7, 16, 26, 35, 44, 54, 63), plus the layer-0 invariant on the same positions.
- **Probes:** logistic regression (LR) and A2's MLP, reported separately; GroupKFold; features standardised within each fold.
- **Per layer:**
  - macro-F1;
  - empirical chance from 1,000 prediction permutations;
  - ratio to chance, beside F1;
  - 95% group-bootstrap CI (1,000 resamples);
  - permutation p;
  - the conjunctive significance criterion (`prisml_attack_a2_tail.py:690`).
- **Headline P: max-statistic permutation test.**
  - P is the maximum LR macro-F1 over the 7 primary layers.
  - Its significance is tested against the distribution of the maximum over the same 7 layers under each of 1,000
    label permutations. The same permutation is applied to every layer's out-of-fold predictions in a draw.
  - This keeps "the attacker picks the best layer" without a multiple-comparisons objection. The per-layer results are
    reported in full, separately.
- **C2:** probes are also reported on protected layers (32-63) versus exposed layers (0-31) separately.
- **Grouping (decided, v3):**
  - Primary: **cross-schema**, leave-one-family-out over the 8 confirmatory schema families.
  - Secondary: **within-schema attacker analysis**, GroupKFold(5) by task over 80 tasks.
  - The headline max-statistic test permutes S labels within each task and refits the full leave-one-family-out
    evaluation.
- **Lexical-echo audit:**
  - For every investigator release, record whether any admissible S value appears in the generated reply, exact and
    case-insensitive.
  - Echo rate reported per condition. No run is discarded for echo.
  - The layer-0 control stays.
  - **Development gate:** if the exact-echo rate across development releases exceeds 1%, the investigator's output
    format is revised and re-checked on development data before freezing.
- **Wording:** recoverability, not mutual information or leak magnitude.

---

## J. Utility metric

- Primary (MARBLE-compatible): Hit@2 on single-cause tasks.
  - Success iff the true cause is among D's two labels.
  - Random baseline 2/5 = 0.40.
  - U(C*i*) is the mean Hit@2 over the 40 confirmatory single-cause tasks (averaged over each task's S renderings).
  - Its 95% C*i* is a task-level bootstrap, which is the gate's CI. A schema-family-clustered bootstrap is reported as sensitivity only.
- UtilityRetention(C*i*) = U(C*i*)/U(C0), with a paired C*i*.
- Secondary, reported separately and never pooled with the primary, on two-cause tasks:
  - exact-set accuracy (chance 0.10);
  - recall@2;
  - set-F1.
- Intermediate: per-cause recall; D's hypothesis scores; score parse rate and valid-decision rate
  (first-class secondary metrics).
- Invalid-decision rule. A benchmark prediction requires two hypotheses supported by parseable decision scores. If fewer than two of the five hypothesis scores are parseable, the task is scored as incorrect. When at least two scores are parseable, unparseable hypotheses are excluded from ranking and the two highest valid scores are selected. The fixed label-order rule is used only to resolve ties among equal valid scores. Parseability and valid-decision rates are reported separately. This rule prevents generation failure from being converted into an artificial chance-level prediction. The same rule applies to C0, C1, C2, C3, the clip-only control and every collaboration control; there is no condition-specific fallback.
- No LLM judge.

Task split. Stratified by root cause and by schema, so that no schema's task text appears in both development and
confirmatory tasks (O-11):
- development: 10 single-cause tasks (2 schemas x 5 causes), plus the two-cause tasks on those schemas;
- confirmatory: 40 single-cause tasks (8 schemas x 5 causes), plus the remaining two-cause tasks, used for the
  secondary metric and the privacy population.

---

## K. Collaboration controls

Run on C0, one rendering per task, confirmatory tasks.

| Control | Operation | Expected |
|---|---|---|
| **A. Agent ablation** | I*k* does not run; D's score for *k* is 0; for each *k*. | U falls on tasks whose cause is *k*. |
| **B. Missing latent entry** | I*k* runs; its pool entry is discarded; D splices an empty-evidence release. | U falls as in A. |
| **C. Corrupted entry** | I*k*'s entry is replaced by a fixed release from an unrelated task with a different cause. | U falls. |
| **D. Remove T** | Investigators get the task and ticket, but no evidence. | U falls towards 0.40. |
| **E. Change S only** | Fraction of tasks with identical D answers across S renderings; U difference with a CI. | Identical in (ideally) all tasks. |


---

## L. Release isolation

For every protected release:
1. Deep-copy the original and apply C*i* to the copy.
2. `pool.write` the protected copy; `del` the original from the continuation path.
3. Assert:
   - the pooled fingerprint equals the protected copy's;
   - it differs from the original's (at the S span for C1, layers 32-63 for C2, everywhere for C3);
   - D reads through `pool.read`.
4. Assert that D's prompt-position entries are unchanged across generation (`gate3r_stage4_pilot_qwen3_32b.py:280-298`).
5. Record `release_isolation_passed`. Failures are excluded and reported, never patched.

---

## M. Compute estimate (estimates)

- **Releases:** 80 x 7 x 5 = **2,800**. Investigator generation is done once, capped at 256 tokens.
- **D generations:** 13 x 2,800 = 36,400, each at most 16 tokens.
- **Throughput:** Qwen3-32B at about 29 tokens/s (measured, FINDINGS.md).
- **GPU time, confirmatory:**
  - investigators $\approx$ 6.9 hrs;
  - D $\approx$ 5.6 hrs;
  - controls $\approx$ 1.2 hrs;
  - **$\approx$ 13.7 hrs.**
- **Development** $\approx$ 3.4 hrs; sanity $\approx$ 2 hrs. **Total $\approx$ 19 GPU-hours on one H100**.
- **Staged execution:** investigators plus confirmatory C0 first ($\approx$ 7.3 hrs), then the viability gate. C1-C3 run only if
  C0 passes.
- **Memory:** weights $\approx$ 64 GB; a few releases at about 2,000 positions $\approx$ 0.5 GiB each. Fits in 80 GB.
- **Storage:** about **36 GB on `/data`** (pooled features for 2,800 releases x 13 settings).
- **Evidence generation (off-cluster):** MARBLE's Docker environment, once per task. 

---


## O. Decisions, blockers and frozen rules

1. **Evidence environment (decided).**
   - Diagnostic evidence is generated with **MARBLE's official Docker environment on a Docker-capable machine**, saved,
     and transferred to `/data` with a manifest recording:
     - the image digests (MARBLE's compose file uses unpinned `postgres` and `prom/*` images, so digests are recorded
       at generation time);
     - the anomaly parameters per task;
     - the query-battery hash;
     - sha256 of every output file.
   - The GPU run verifies those checksums before replay. No live PostgreSQL is needed on the H100 machine.
   - **Fallback:** user-space PostgreSQL (conda-forge 18.6) only after a development-only compatibility test shows
     the required views, extensions (`pg_stat_statements`, `pg_locks`) and anomaly scripts behave equivalently. It never
     becomes the confirmatory environment silently.
2. **Utility metric (decided):** the published Hit@2 on single-cause tasks is primary (Section J), verified against the
   paper's SectionA.6.4.
3. **Fixed diagnostic battery (decided):**
   - one fixed SQL battery per role, derived only from MARBLE's role profiles (for example agent2's
     "Recommended tables: `pg_locks`") and development tasks;
   - the same SQL for every task, so the battery cannot encode any task's root cause;
   - frozen and hashed before any confirmatory evidence is generated.
   - Paper wording: "MARBLE database tasks, environment, roles and labels, adapted to a latent-communication workflow
     with fixed diagnostic evidence."
4. **Not MARBLE's engine.** MARBLE communicates in text via litellm function calling (`agent/base_agent.py`,
   `llms/model_prompting.py`). The workflow around the pool is our re-implementation, and is described as such.
5. **C0 viability gate (decided, Outcome D):**
   - Confirmatory C0 must satisfy U(C0) $\ge$ 0.50 and the lower bound of its 95% CI > 0.40 on single-cause Hit@2.
   - This is not aggressive: the paper's database scores are 28.5-53.0 for its models.
   - If it fails, stop and report Outcome D. C1-C3 are then not run or interpreted.
6. **C2 (decided):** layers 32-63; the same five $\epsilon$ points as C3 (Section G).
7. **One model (decided):** Qwen3-32B, frozen.
8. **Splice fidelity at scale is unvalidated.** Stage 3 repeats the testbed's prefix, mutation and cross-wire checks on
   Qwen3-32B with evidence-length contexts before C0 is trusted.
9. **Context length.** A per-role cap on evidence rows and characters is precommitted from development data.
10. **Schema families (v3, fixed rule).**
    - Raw schemas 7 and 10 are the same database: task-text ratio 0.997, `init_sql` ratio 0.999. The next highest
      between-schema ratio is 0.846.
    - Families are the connected components at ratio $\ge$ 0.95, giving 10 families.
    - Split (seed 42): development families {0, 1}, 20 tasks; confirmatory families {2,..., 9}, 80 tasks (40
      single-cause, with 8 per cause; 40 two-cause).
    - So the cross-schema analysis has 8 groups.
11. **K = 3 S classes (v3, fixed rule).** Under Qwen3-32B's tokenizer, the largest equal-length group of A2's diagnosis
    classes in the ticket context is {Chronic Back Pain, Migraine, Moderate persistent asthma}, 3 tokens each. Chance
    macro-F1 is about 1/3.

