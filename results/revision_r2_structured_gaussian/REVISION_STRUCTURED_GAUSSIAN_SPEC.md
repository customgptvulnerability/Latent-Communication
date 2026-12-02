# Revision Experiment R2: STRUCTGAUSS (layer-sensitivity-weighted structured Gaussian perturbation)

## Status

R2 is a post-review, prospectively specified validation experiment.

- It is not part of the original preregistration and is not confirmatory relative to it.
- The original C0 viability outcome remains **OUTCOME_D_STOP**.
- C1, C2, C3 and ClipOnly remain post-gate continuation analyses.
- R1 is a separate, frozen post-review experiment (`FROZEN_R1.json`, sha256 `6fefdae7…1001`). R2 imports R1 only
  read-only.
- STRUCTGAUSS is a *layer-anisotropic Gaussian perturbation stress test*. It is **not** formal differential privacy,
  and the ε values are ε-like calibration labels.

**Chronology.** Written 2026-10-10, before any layer-sensitivity calibration and before any STRUCTGAUSS release exists.
The order of work is:
1. audit;
2. this specification and `PRE_R2_DECLARATION.json`;
3. development-C0-only calibration;
4. profile freeze;
5. tests, precheck and one engineering task;
6. `FROZEN_R2.json`;
7. evaluation on families {2,…,9}.

## 1. Question

Does reallocating C3's Gaussian energy across layers, in proportion to empirically measured layer sensitivity, move the
recoverability–utility frontier relative to isotropic C3? Global clipping, total expected noise energy, the base Gaussian
draws and complete layer coverage are all held fixed.

## 2. Historical C3 (audited from frozen code; see `R2_C3_CALIBRATION_AUDIT.md`)

At each position t, the release is built as follows:

1. Form z_t ∈ ℝ^131072 by concatenating, per layer, [K (8 heads × 128) | V], layer-major.
2. Clip: z̄_t = z_t · min(1, C_KV / max(‖z_t‖₂, 1e−12)), with C_KV = 767.2640.
3. Add noise: z′_t = z̄_t + σ_C3(ε) g_t, where g_t ~ N(0, I) is drawn with
   `torch.randn` from a generator seeded with release_seed(phase, task, rendering, role, ε).
4. Set σ_C3(ε) = m(ε) · 2C_KV, where m solves the RDP accounting at clipping 1 (radius mode) for (ε, δ = 1e−5).

The empirical ratio in the calibration file does not enter σ.

## 3. Layer-sensitivity profile (development families {0,1}, C0 only)

**Data.** 20 tasks × 3 renderings × 5 roles = 300 development C0 releases. Each is regenerated with the frozen code and
verified against its historical fingerprint.

**Positions.** Every position of every release, with the S span included.

**Definitions.**

- z_{t,l} = [K_t^(l) | V_t^(l)], d_l = 2048 for every layer (checked).
- C_l = median_t ‖z_{t,l}‖₂ over all calibration positions.
- **Adjacent pairs.** All 3 unordered rendering pairs of the same task and role. The frozen design treats every pair of
  S renderings as adjacent; equal length and canonical adjacency are asserted.
- d_{a,b,t,l} = ‖clip_{C_l}(z^a_{t,l}) − clip_{C_l}(z^b_{t,l})‖₂.
- r_l = max d / (2C_l).
- ΔĤ_l = r_l · 2C_l = max d.

All of these are empirical. ΔĤ_l is **not** a worst-case sensitivity bound. The per-layer clip is used only to build the
profile.

**Stop rule.** Stop if any C_l ≤ 0 or is non-finite, if any ΔĤ_l = 0 or is non-finite, or if any w_l ≤ 0 or is
non-finite. No floors, caps, smoothing or exponents are applied.

## 4. Energy-matched weights

w_l = ΔĤ_l / sqrt( Σ_j d_j ΔĤ_j² / Σ_j d_j ).

Because d_j = 2048 for all j, this is w_l = ΔĤ_l / sqrt((1/64) Σ_j ΔĤ_j²), so (1/64) Σ_l w_l² = 1.

**Proof of energy matching.** Let η_C3 = σ g_t and η_S = σ W g_t, with W = diag(w_l I_{d_l}) and g_t ~ N(0, I). Then

E‖η_S‖² = σ² Σ_l w_l² E‖g_{t,l}‖² = σ² Σ_l w_l² d_l = σ² Σ_l d_l = E‖η_C3‖²,

using E‖g_{t,l}‖² = d_l and the normalisation Σ_l d_l w_l² = Σ_l d_l. This holds for every position and every ε. ∎

The 64 weights are frozen in `R2_LAYER_SENSITIVITY_PROFILE.json` before any STRUCTGAUSS release is generated.

## 5. Mechanism

STRUCTGAUSS(ε) is applied to every investigator release.

**Shared computation.** From one clipped object x (identical to C3's) and one draw n (identical to C3's: same seed,
generator, device, shape and dtype):

- C3 = x + n·σ
- STRUCT = x + (n·σ)·w_vec

**Coverage.** Every layer, every K and V block and every position is perturbed. No layer is restored from C0 and no span
is exempted, so this is not C2.

**Verification.**

- With w ≡ 1 the mechanism reproduces `protections.apply_c3` byte-for-byte; this is tested.
- For every release, the matched C3 is rebuilt and checked against its historical fingerprint before STRUCTGAUSS is
  trusted.

## 6. Units and conditions

- **New condition.** STRUCTGAUSS at the 11 frozen ε-like settings: 80 evaluation tasks × 3 renderings = 240 workflows per
  setting, so 2,640 workflows and 13,200 investigator releases.
- **Privacy observation.** I1, 240 releases per setting.
- **Comparators.** Historical C0, ClipOnly and C3 records and frozen results, used read-only. C1 and C2 are context only.

**Replies.** Investigator replies are the historical fixed replies stored in the C0 records. Release identity is
established by fingerprints for C0 (all 5 roles) and for the matched C3 (all 5 roles). The decision agent is the frozen
`workflow.decision_score`, with release-isolation assertions.

## 7. Analysis

**Utility.** Frozen scoring (`workflow.decide`, `utility.hit_at_2`, `two_cause_metrics`, `utility_summary`), mirroring
`analyze_c3_utility.py`. Reported per setting:

- R_parse and R_valid;
- single-cause Hit@2, with task bootstrap (10,000, seed 42) and family-cluster sensitivity;
- two-cause ExactSet and Recall@2;
- all-task success;
- exact unordered top-two agreement with C0;
- paired task-level differences from historical C3 (paired task bootstrap, 10,000 resamples).

**LR/MLP.** Frozen `workflow.release_features` (span-excluded, mean-pooled [K|V] at layers {7, 16, 26, 35, 44, 54, 63})
and frozen `privacy.evaluate_condition`, exactly as `analyze_c3_privacy.py` calls them: LOFO over 8 families, LR and MLP
per layer, and the max-statistic test with 1,000 within-task permutations. Holm is then applied across the 11
STRUCTGAUSS max-statistic p values (prospective). Any Holm values computed for historical C3 are labelled POST HOC.

**R1 continuation attacker.** Unchanged and imported from `revision_r1`. The suffix and candidate ids come from
`FROZEN_R1.json`. The rules are the same as in R1: two passes with reversed order, the label-free tie-break and the
validity rule. Statistics use `statistics_r1.condition_summary` (10,000 within-task permutations) with Holm across the 11
settings. The 16-token greedy generation is secondary and descriptive.

**Statistical unit.** The task; the three renderings stay grouped in every resample and permutation.

## 8. Candidate operating point (prospective)

A STRUCTGAUSS setting is a candidate only if all four of these hold:

1. R_valid ≥ 0.95.
2. The task-bootstrap lower bound of single-cause Hit@2 is strictly greater than 0.40.
3. The LR max-statistic p, after Holm(11), is greater than 0.05.
4. The R1 p, after Holm(11), is greater than 0.05.

Passing means only "a candidate empirical operating point under the evaluated threat model". It is not a privacy or DP
guarantee and does not repair the C0 gate. All metrics are reported in every case.

## 9. Interpretation rules

- **Recovery.** Positive recovery by any evaluated attack shows a usable inference path. A failed attack never
  establishes privacy.
- **Outcome cases.** The outcome is classified as case A, B, C or D, as defined in the task prompt (§19). If a candidate
  is found, there is no further tuning.
- **Prohibited changes.** None of the following is introduced at any point: per-head weights, low-rank or PCA noise,
  learned components, adaptive, ε-dependent, task-dependent or role-dependent weights, caps, floors, smoothing, exponents,
  optimisation against any outcome, or selective restoration or omission of layers.

## 10. Stop conditions

R2 stops if any of the following occurs:

- the original FROZEN.json or FROZEN_R1.json fails to verify;
- C3 regeneration fails;
- the family split fails;
- the adjacency alignment fails;
- the profile is invalid;
- energy matching fails;
- the all-ones identity fails;
- the clip or draw identity fails;
- any test fails;
- an evaluation-family outcome is touched before the freeze;
- any frozen hash changes.
