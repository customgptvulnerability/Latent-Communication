# R2 protocol deviation 1: field-name alias in aggregation

Recorded 2026-10-10T08:40:12Z, after the evaluation run completed and before any R2 result was computed or seen.

**What happened.** The frozen `aggregate_r2.py` (hashed in `FROZEN_R2.json`) merged the two shards into
`R2_RAW_RECORDS.jsonl` (2,640 records), then stopped with `KeyError: 'family_id'` inside the frozen
`utility.utility_summary`. That function was reached through the frozen `statistics_r2.utility_entry`, at the first
utility summary. No result was computed, printed or written. The only output file created was the merged raw-record
file.

**Cause.** An implementation naming mismatch:

- R2 raw records store the schema family as `schema_family`, following the R1 record convention.
- The historical utility code reads `family_id`, following the historical record convention, for its family-cluster
  sensitivity bootstrap.
- The engineering run did not exercise aggregation, because it covers only one task, so the mismatch was not caught
  before the freeze.

**Correction.** A new file, `e2e_marble/revision_r2/aggregate_r2_amendment1.py` (sha256 `58c12893435da6e185e05846cf6ab1ef3986d012f4a3fd4f2e4e5386abd1dc48`):

- wraps the frozen `statistics_r2.rescore` so that each record gets `family_id := schema_family` (asserting
  consistency);
- then calls the frozen `aggregate_r2.main()` unmodified.

**What does not change.**

- The frozen files are not edited, so `FROZEN_R2.json` still verifies, and the aggregation re-verifies it.
- No mechanism, data, metric, test, threshold or multiplicity rule changes.
- The alias affects only which key carries the family label; the values are identical.

**Scope.** This is an implementation correction, not an analysis change. It is disclosed here and in
`IMPLEMENTATION_AUDIT_R2.md`.
