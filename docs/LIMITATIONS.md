# Limitations of this package

This file covers the package's limitations. The study's scientific limitations are in the manuscript (Sec. 5.2).
Facts are marked as **[static]** (checked by file comparison or reading when this package was assembled) or
**[earlier run]** (outcomes of executions made when the artifact was first extracted; not repeated for this package).

## 1. Model inference and full reproduction

No experiment, model inference, probe training or evaluation was run while this package was assembled. The package
supports offline verification at three tiers (see README). Tier 3 numbers are compared with stored outputs only.
Re-executing any model-dependent step needs GPUs, gated model weights, a judge server and the scenario corpus, which is
not included.

## 2. Inputs that are not shipped

| Input | Effect |
|---|---|
| AgentLeak-derived scenario corpus | Locality, structural and Gaussian-test pairs, and the C_KV calibration, cannot be rebuilt. Redistribution terms are unconfirmed; only scenario IDs, protected labels and SHA-256 hashes of input texts are shipped. |
| Pooled locality features (2.6 GB), suffix features (20 GB) | Locality probes cannot be refit (the main grid is Tier 2); layer-0 and suffix results are Tier 3. |
| End-to-end features other than C0 investigator I1 | Per-layer and max-statistic probe results for C1, C2, C3, ClipOnly, StructGauss, R4, R6 and R7 are Tier 3. C1 features were byte-identical to C0 outside the span in the original run (E7, Tier 3). |
| StructGauss calibration intermediates (81 MB) | **Genuine reproducibility gap:** the StructGauss layer weights cannot be recomputed from shipped data. Only their normalization can be checked (E20). |
| R2, R4, R7 raw per-workflow records | Their utility and continuation results come from saved aggregates (Tier 3). R1's raw records are shipped. |
| Development-phase raw records, shape-arm code and its archive, R3 and R5 notes, logs | Referenced by some freeze records and freeze tests (sections 4 and 5); not needed for the reported results. |

## 3. Review-safe derivatives **[static]**

135 files contained a personal username inside absolute paths or, in two cases, a person's name. They are shipped as
review-safe derivatives (`docs/RELEASE_PROVENANCE.md`, `docs/release/DERIVATIVE_CHANGES.diff`):
- **Code (50 files).** A path literal becomes an environment-variable lookup with a package-relative default; paths in
  comments become placeholders. In 8 places, `PAPER1_ROOT / "Project 2"` becomes the package root. These are
  configuration edits that change where files are looked up. They do not change any algorithm, parameter, seed or
  prompt.
- **Metadata, documentation and result files (82 files).** Path prefixes become `$PRISM_*` placeholders. This includes
  the two large end-to-end record files `data/e2e_marble/postgate_c2/records_c2.jsonl` and `data/e2e_marble/postgate_c3/records_c3.jsonl`,
  where all 13,200 occurrences per file are in the `calibration_source` metadata field. No score, decoded text or other
  value changed.
- **Author name (2 files).** `results/e2e_marble/FROZEN.json` and `results/e2e_marble/dev/control_E_signoff.json`: the
  name in the `"by"` sign-off field becomes `ANONYMIZED_AUTHOR` (plus one path placeholder each).
- **Shell script (1 file).** `run_main_1thread.sh` uses `${PYTHON:-python3}` instead of a personal conda path.

The packager verified that every derivative is exactly the documented transformation of its original: re-applying the
transformation to the original reproduces the shipped bytes in all 135 cases. The originals are retained by the authors
and will be published unchanged. **Derivatives are not original records**, and their SHA-256 values differ from the
values stored in downstream freeze records.

## 4. Hash-chain coverage of the run-time freeze records **[static]**

Of the 407 hashes in the 14 shipped freeze and manifest records:
- **226 verifiable.** A shipped file has exactly that hash.
- **93 attested only.** The referenced file is a derivative here. The match rests on the packaging manifest's
  `source_sha256`, and becomes verifiable against the public release.
- **88 not shipped.** These are logs, development records, model and tokenizer files, feature manifests, unreported-arm
  files and audit notes.

Per-record counts are in `docs/RELEASE_PROVENANCE.md`. For example, `results/e2e_marble/postgate_c3/C3_RAW_SHA256.txt`
lists the original hash of `records_c3.jsonl` (`3b5f1c37…`), and the shipped derivative does not match it. The original
does; that was checked statically when this package was assembled.

## 5. Scripts written for this artifact

- `scripts/verify_manuscript_claims.py` hard-codes the manuscript's displayed values and compares at displayed
  precision. Known weak spots:
  - E16b accepts either meaning of the stored C1 accuracy field.
  - E26 contains an always-true term.
  - G4, K1, E22 and E27 find values by searching for the first matching key rather than by explicit paths.
- `scripts/check_provenance.py` and `tests/test_artifact.py` were adapted to the packaging manifest after the last
  execution and have **not** been run in their current form.
- `scripts/make_figures.py` reproduces the plotted values, not the camera-ready styling. 

## 6. Environment, non-determinism and portability

- **Python and packages.** Python >= 3.11 is required, per the pinned packages' metadata. The original runs used Python
  3.11.15, torch 2.9.0+cu128, transformers 4.57.6, scikit-learn 1.9.0 and numpy 2.2.6. Other versions are untested.
- **BLAS threading.** The locality refit used 1 BLAS thread. With 4 threads, near-chance before-value cells changed
  macro-F1 without changing any criterion outcome.
- **Judge.** The judge's served weights revision was not recorded. A second judgment changed the correct count in 44 of
  46 configurations (App. B).
- **Device assertions and generated text.** The scripts assert `cuda:0` or `cuda:2`. GPU numerics may change generated
  text on other hardware or library versions.
- **Tie-breaking.** The C0 baseline outcome depends on the fixed candidate order used to break ties (App. C.1).

## 7. Residual anonymity considerations **[static]**

These items were retained deliberately, because removing them would require rewriting original code, raw model outputs
or hash-pinned evidence:
- **Docker hostname.** The MARBLE evidence manifests record the evidence host's name (`"hostname": "nitro"`). It is a
  generic machine name, and the manifests are hash-pinned by the freeze records.
- **Model outputs.** Noise-corrupted generations contain arbitrary word fragments, some of which resemble ordinary words or
  names. They are coincidental and were not edited, because raw model outputs are scientific evidence.
- **Review-history wording.** Some protocol and result status strings say "post-review" or "reviewer decisions",
  describing the order of protocol decisions.
