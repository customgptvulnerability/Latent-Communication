#!/usr/bin/env python3
"""R2 PROTOCOL DEVIATION 1 (see results/.../R2_PROTOCOL_DEVIATION_1.md). Written after the evaluation run and after the
frozen aggregate_r2.py stopped with KeyError('family_id') BEFORE computing or displaying any result.

Cause: R2 raw records name the schema family `schema_family` (the R1 convention); the frozen utility.utility_summary used
by the frozen statistics_r2.utility_entry reads `family_id` (the historical convention) for its family-cluster
sensitivity bootstrap. Fix: alias family_id := schema_family inside statistics_r2.rescore. Nothing else changes: the
frozen aggregate_r2.main() runs unmodified (and still verifies FROZEN_R2, whose files are untouched).
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import statistics_r2 as ST  # noqa: E402

_frozen_rescore = ST.rescore


def _rescore_with_family_alias(r: dict) -> dict:
    r = dict(r)
    if "family_id" not in r:
        r["family_id"] = r["schema_family"]
    assert r["family_id"] == r.get("schema_family", r["family_id"])
    return _frozen_rescore(r)


ST.rescore = _rescore_with_family_alias

if __name__ == "__main__":
    import aggregate_r2
    aggregate_r2.main()
