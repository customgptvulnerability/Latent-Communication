# R7S-1: supplementary strict score-format diagnostic (descriptive)

**Created:** 2026-10-18.

**Status:** supplementary and development-informed. It is **not** part of `PRE_R7_DECLARATION.json`.
- It was added after the R7 declaration (2026-10-17T12:34:05Z), the dev run, the one-round refinement and the dev run on
  the added points.
- It was added before `FROZEN_R7.json` and before any evaluation-family record existed.
- It changes nothing in R7: not the frozen parser, not the decision rule, not the grid, not the primary metrics, not the
  candidate rule, not the Holm families (K = 12).
- No declared R7 file was edited.

## Definitions

These definitions are recorded in full in `R7S_AMENDMENT.json`.
- **Strict output:** `re.fullmatch(r"(?:10|[0-9])", text.strip())`.
  - `text` is the record's `decision_texts[k]`, the exact string the frozen `workflow.parse_score` receives.
  - `[0-9]` is ASCII only.
  - `str.strip()` also removes Unicode whitespace such as NBSP and EM SPACE.
- **Strict score-format rate:** strict outputs ÷ (5 × workflows).
- **Strict-format decision rate:** workflows with at least 2 strict outputs ÷ workflows.
- These are point estimates and counts only. There are no tests, no intervals and no adjustment.

## Sequence and binding

| UTC | Step | File |
|---|---|---|
| 2026-10-18 | Synthetic validation: 27 cases, all pass | `R7S_SELFTEST.json` |
| 2026-10-18 | Development inspection, plus checks that the primary results are reproduced | `R7S_DEV_FORMAT_INSPECTION.json` |
| 2026-10-18T00:37:38Z | Amendment manifest: hashes of the script, the self-test, the inspection and the R7 artefacts | `R7S_AMENDMENT.json` |
| 2026-10-18T00:39:15Z | `freeze_r7.py --confirm-freeze`, unmodified | `../revision_r7_small_noise/FROZEN_R7.json` (sha 500bbfe0…) |
| 2026-10-18T00:39:48Z | Binding: freeze sha (via `freeze_r7.verify()`), amendment sha and script sha; no evaluation records exist | `R7S_FREEZE_BINDING.json` |
| after aggregation | Evaluation diagnostic; it re-verifies the freeze, the binding and the script hash | `R7S_EVAL_FORMAT_DIAGNOSTIC.json` |

`FROZEN_R7.json` cannot list these files without editing the declared `freeze_r7.py`, so the link is one-directional:
- The binding record names the freeze.
- The `--eval` step refuses to run unless both of these hold:
  - the unmodified R7 verifier passes;
  - the amendment, script and binding hashes still match.

Script: `e2e_marble/revision_r7_supplementary/format_diagnostic_r7s.py`. Hashes are in `SHA256SUMS.txt`.

## Development inspection (20 dev tasks; 3 renderings; 3 replicates per nonzero setting)

| Setting | Candidate outputs | Parser-accepted | Strict | Accepted, not strict | Workflows | Valid (primary) | ≥ 2 strict |
|---|---|---|---|---|---|---|---|
| rho0 | 300 | 300 | 300 | 0 | 60 | 60 | 60 |
| rho0.001 | 900 | 900 | 900 | 0 | 180 | 180 | 180 |
| rho0.01 | 900 | 900 | 900 | 0 | 180 | 180 | 180 |
| rho0.03 | 900 | 900 | 900 | 0 | 180 | 180 | 180 |
| rho0.1 | 900 | 900 | 900 | 0 | 180 | 180 | 180 |
| rho0.125 | 900 | 677 | 614 | 63 | 180 | 179 | 177 |
| rho0.155 | 900 | 64 | 24 | 40 | 180 | 5 | 0 |
| rho0.193 | 900 | 79 | 6 | 73 | 180 | 11 | 0 |
| rho0.241 | 900 | 173 | 6 | 167 | 180 | 40 | 0 |
| rho0.3 | 900 | 129 | 7 | 122 | 180 | 24 | 0 |
| rho1.0 | 900 | 339 | 0 | 339 | 180 | 119 | 0 |
| rho3.0 | 900 | 91 | 0 | 91 | 180 | 16 | 0 |
| H8192 | 900 | 0 | 0 | 0 | 180 | 0 | 0 |

- Strict outputs are always parser-accepted, with the same value. This is asserted for every output.
- Per-replicate counts and parser-accepted, non-strict examples (with record IDs) are in
  `R7S_DEV_FORMAT_INSPECTION.json`.
