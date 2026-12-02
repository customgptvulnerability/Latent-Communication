# MARBLE A4 Shape-Leakage Arm Experiment

Recorded before any MARBLE shape-arm outcome is observed.

## Question

Does content-only protection leave a structural distinguishing channel when the
protected value changes the number of positions in the released KV cache?

This is manuscript A4, the third attack in the three-attack sequence.

## Relationship to the main experiment

The existing main C0-C3 arm is unchanged. It deliberately uses equal-token-length
protected diagnoses so release shape cannot confound A2/A3 content probes.

A4 is a separate parallel arm using length-varying diagnoses.

## Fixed-reply construction

For each task and investigator role, exactly one investigator reply is generated
using the fixed data-independent neutral marker [PRIVATE_DIAGNOSIS].

That exact reply is replayed for every actual protected diagnosis S and the full
closed turn is independently re-encoded.

Therefore task, evidence, role, and downstream reply text are fixed across S.
Only the protected diagnosis changes.

## Shape classes

Starting population: the same healthcare CHOSEN_CLASSES used by the main study.

For every candidate, measure:
1. the number of model-token positions overlapping S inside the ticket; and
2. total ticket token length.

Partition candidates by (S-span token length, ticket token length).
Select the lexicographically first diagnosis from every distinct group.

The pinned tokenizer must yield one selected representative per distinct
S-span length and unique total ticket lengths. Otherwise execution aborts.

No class is selected using attack or utility outcomes.

## Conditions

C0_shape:
ordinary unprotected latent release. Used for shape-specific Control E.

C1_shape:
the exact C1 mechanism from the main experiment is applied to the oracle
S-token positions in the primary I1 release. The numerical K/V contents at
those positions are overwritten, but the number of positions is unchanged.

A4 attacks C1_shape. C0_shape is retained as a structural baseline.

C2 and C3 are not rerun for A4 because their numerical transformations do not
intend to change tensor dimensions. Shape preservation is handled as a
mechanical invariant rather than repeating the same length attack at every
epsilon-like setting.

## Adversary

Primary release: I1, matching the main privacy experiment.

For each task and each unordered pair of candidate diagnoses (Sa, Sb), the
attacker receives only the two released sequence lengths and knows the two
candidate protected values.

The attacker predicts that the longer release corresponds to the candidate
with the larger S token length.

Score:
- correct ordering: 1
- equal observable lengths: 0.5
- reversed ordering: 0

Chance = 0.5.

## Block-rounded observables

In addition to exact length L, evaluate

    L_b = ceil(L / b) * b

for b in {16, 32, 64}.

These are modeled observable-length mitigations only. They are not claimed to
be physically padded caches consumed by D.

## Statistical unit

All candidate renderings belonging to one MARBLE task form one dependent group.

For each task, average attack accuracy across all unordered candidate pairs.
Report:
- mean task-level attack accuracy;
- 95% task bootstrap interval;
- schema-family cluster-bootstrap sensitivity interval;
- per-family means.

Individual within-task pairs are not treated as independent observations.

## Development validation

Before confirmatory use, the shape arm must satisfy:

1. fixed investigator replies across all S values;
2. all text outside S identical after alignment;
3. closed-turn length differences are entirely explained by S-token-count
   differences;
4. C1 preserves release shape exactly;
5. release-isolation assertions pass;
6. no exclusions;
7. shape-specific Control E uses the unchanged main thresholds:
      decision invariance >= 0.95
      max cross-S single-cause Hit@2 difference <= 0.05

Failure is not overridable by discretion.

## Claim boundary

A4 establishes a structural channel for the evaluated release protocol.
It does not establish that differential privacy is impossible and does not
evaluate physical padding overhead. The block-rounded analysis is a modeled
length-observable mitigation.
