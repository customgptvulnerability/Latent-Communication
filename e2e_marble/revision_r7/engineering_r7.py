#!/usr/bin/env python3
"""Engineering report (config_r7.ENGINEERING) -> R7_ENGINEERING_REPORT.json. PRE-declaration; never overwritten.

Reads ONLY the allowed fields of the engineering records: invariant flags, record schema, diagnostic finiteness, runtimes
and peak memory. It never reads scores, predictions, validity, Hit@2/ExactSet/Recall@2, C0 agreement or attacker outputs
beyond the presence of the R1 block (a static test enforces this list).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import config_r7 as R  # noqa: E402

OUT = R.RESULTS_R7
ENG = R.RAW_R7 / "engineering" / "R7_ENGINEERING_RECORDS.jsonl"
ALLOWED_FIELDS = ("task_id", "rendering_id", "setting", "setting_kind", "replicate", "release_isolation_passed",
                  "historical_fingerprint_match", "c0_fingerprints", "release_fingerprints", "diag_base", "diag_noise",
                  "runtime_s", "peak_gpu_gib", "r1_attack")
REQUIRED_SCHEMA = ("r7", "phase", "task_id", "schema_family", "family_id", "task_type", "rendering_id", "setting", "setting_kind",
                   "rho", "rho_repr", "sigma", "sigma_repr", "replicate", "C_KV", "base_seeds", "c0_fingerprints",
                   "release_fingerprints", "release_equals_c0", "historical_fingerprint_match", "diag_base", "diag_noise",
                   "scores", "decision_texts", "predicted", "n_parseable", "valid_decision", "release_isolation_passed",
                   "isolation_detail", "cache_seq_len", "i1_features_file", "r1_attack", "runtime_s", "peak_gpu_gib")


def report(lines: list[str]) -> dict:
    raw = [json.loads(l) for l in lines]
    schema_ok = all(all(k in r for k in REQUIRED_SCHEMA) for r in raw)
    recs = [{k: r.get(k) for k in ALLOWED_FIELDS} for r in raw]          # nothing else is looked at below
    del raw
    settings = R.settings_from_grid(list(R.RHO_DEV_GRID))
    n_expected = 3 * sum(len(s["replicates"]) for s in settings)
    keys = {(r["task_id"], r["rendering_id"], r["setting"], r["replicate"]) for r in recs}
    finite = all(all(d is None or (d["nonfinite_coords"] == 0 and all(np.isfinite(v) for v in _numbers(d))) for d in r["diag_noise"])
                 and all(all(np.isfinite(v) for v in _numbers(d)) for d in r["diag_base"]) for r in recs)
    per_wf = [r["runtime_s"]["build_5_releases"] + r["runtime_s"]["i1_features_and_r1"] + r["runtime_s"]["decision_agent"] for r in recs]
    peak = max(r["peak_gpu_gib"] for r in recs)
    checks = {"n_workflows_expected": n_expected, "n_workflows": len(recs), "complete": len(keys) == len(recs) == n_expected,
              "one_task": len({r["task_id"] for r in recs}) == 1, "schema_complete": schema_ok,
              "release_isolation_all": all(r["release_isolation_passed"] for r in recs),
              "r1_block_present_all": all(r["r1_attack"] is not None for r in recs),
              "diagnostics_finite_all": finite,
              "median_s_per_workflow": float(np.median(per_wf)), "max_s_per_workflow": float(max(per_wf)),
              "median_runtime_ok": float(np.median(per_wf)) <= R.ENGINEERING_MAX_MEDIAN_S,
              "peak_gpu_gib": peak, "peak_ok": peak <= R.ENGINEERING_MAX_PEAK_GIB}
    checks["passed"] = all(checks[k] for k in ("complete", "one_task", "schema_complete", "release_isolation_all",
                                               "r1_block_present_all", "diagnostics_finite_all", "median_runtime_ok", "peak_ok"))
    return checks


def _numbers(d):
    for v in d.values():
        if isinstance(v, dict):
            yield from _numbers(v)
        elif isinstance(v, (int, float)) and not isinstance(v, bool):
            yield v


def main() -> int:
    out = OUT / "R7_ENGINEERING_REPORT.json"
    assert not (OUT / "PRE_R7_DECLARATION.json").exists(), "engineering is reported before the declaration"
    assert not out.exists(), "engineering report exists (archive the engineering directory and the report to re-run)"
    rep = report(open(ENG).read().splitlines())
    rep.update({"created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "engineering_spec": R.ENGINEERING,
                "records_sha256": __import__("hashlib").sha256(ENG.read_bytes()).hexdigest(),
                "note": "plumbing/performance only; no outcome was read"})
    OUT.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rep, indent=1))
    print(json.dumps({k: v for k, v in rep.items() if k != "engineering_spec"}, indent=1))
    return 0 if rep["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
