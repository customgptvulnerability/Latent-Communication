#!/usr/bin/env python3
"""The prespecified, development-only, one-round grid refinement (config_r7.REFINEMENT_RULE) and the derived grid
artefacts (config_r7.GRID_BINDING).

Input: the post-declaration development records of the 9 DECLARED settings only. Only `valid_decision` (re-derived from the
stored scores with the frozen workflow.decide) is read. Outputs (never overwritten, never edited afterwards):
  R7_GRID_REFINEMENT.json  rule inputs (n_valid / n per setting, dev-records sha256) and rule output
  R7_SELECTED_GRID.json    the selected final grid, bound to the declaration and the refinement record by sha256
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import config_r7 as R  # noqa: E402

OUT = R.RESULTS_R7
DEV_RECORDS = R.RAW_R7 / "records" / "R7_DEV_RECORDS.jsonl"


def round3(x: float) -> float:
    return float(f"{x:.3g}")


def declared_rhos() -> list[float]:
    return [s["rho"] for s in R.settings_from_grid(list(R.RHO_DEV_GRID))]


def operational(n_valid: int, n: int) -> bool:
    assert isinstance(n_valid, int) and isinstance(n, int) and 0 <= n_valid <= n and n > 0
    return 100 * n_valid >= 95 * n


def apply_rule(counts: dict[float, tuple[int, int]]) -> dict:
    """counts: declared rho -> (n_valid, n). Pure function of the integer counts."""
    rhos = sorted(counts)
    assert rhos == sorted(declared_rhos()), "counts must cover exactly the 9 declared settings"
    op = {r: operational(*counts[r]) for r in rhos}
    if not op[0.0]:
        return {"case": "A_no_operational_setting_or_rho0_fails", "a": None, "b": None, "proposed": [], "dropped_duplicates": [],
                "added_rho": [], "operational_again_above_b": []}
    a = 0.0
    for r in rhos:
        if op[r]:
            a = r
        else:
            break
    above = [r for r in rhos if r > a]
    if not above:
        return {"case": "D_all_operational", "a": a, "b": None, "proposed": [], "dropped_duplicates": [], "added_rho": [],
                "operational_again_above_b": []}
    b = above[0]
    m = R.MAX_REFINEMENT_POINTS
    if a == 0.0:
        case, proposed = "B_only_rho0_operational_prefix", [round3(R.RHO_DEV_GRID[0] * 10 ** (-j)) for j in range(1, m + 1)]
    else:
        case, proposed = "C_transition_inside_grid", [round3(a * (b / a) ** (j / (m + 1))) for j in range(1, m + 1)]
    added, dropped, seen = [], [], set(rhos)
    for x in proposed:
        if x in seen or not x > 0:
            dropped.append(x)
        else:
            added.append(x); seen.add(x)
    added = sorted(added)
    assert len(added) <= m and len(R.RHO_DEV_GRID) + len(added) + 1 <= R.MAX_NONZERO_SETTINGS
    return {"case": case, "a": a, "b": b, "proposed": proposed, "dropped_duplicates": dropped, "added_rho": added,
            "operational_again_above_b": [r for r in above[1:] if op[r]]}


def final_grid(added: list[float]) -> list[float]:
    g = sorted(R.RHO_DEV_GRID + added)
    assert set(R.RHO_DEV_GRID) <= set(g) and len(g) == len(set(g)), "every declared setting is retained, no duplicates"
    assert len(g) + 1 <= R.MAX_NONZERO_SETTINGS and max(g) < R.ENDPOINT_RHO
    return g


def dev_counts(records: list[dict]) -> dict[float, tuple[int, int]]:
    from workflow import decide
    want = {s["id"]: s for s in R.settings_from_grid(list(R.RHO_DEV_GRID))}
    tally, seen = {sid: [0, 0] for sid in want}, set()
    for r in records:
        if r["setting"] not in want:
            continue                                       # refinement points (second dev pass) are never inputs
        assert r["phase"] == "dev" and r["schema_family"] in R.DEV_FAMILIES
        k = (r["task_id"], r["rendering_id"], r["setting"], r["replicate"])
        assert k not in seen, f"duplicate dev record {k}"
        seen.add(k)
        tally[r["setting"]][0] += int(decide(r["scores"])["valid_decision"]); tally[r["setting"]][1] += 1
    for sid, s in want.items():
        assert tally[sid][1] == 20 * 3 * len(s["replicates"]), f"incomplete development data for {sid}: {tally[sid][1]}"
    assert len({k[0] for k in seen}) == 20
    return {want[sid]["rho"]: (v[0], v[1]) for sid, v in tally.items()}


def check_record(rec: dict) -> None:
    """The stored refinement must be exactly what the rule gives on the stored integer counts."""
    counts = {float(k): (int(v["n_valid"]), int(v["n"])) for k, v in rec["dev_counts_by_rho"].items()}
    again = apply_rule(counts)
    assert again == rec["rule_output"] and rec["added_rho"] == again["added_rho"], "refinement record does not match the rule"
    assert rec["final_rho_grid_excluding_endpoint"] == final_grid(again["added_rho"])


def selected_grid_record(ref_rec: dict, ref_sha: str, decl_sha: str) -> dict:
    g = final_grid(ref_rec["added_rho"])
    return {"final_rho_grid_excluding_endpoint": g, "final_rho_grid_repr": [repr(x) for x in g],
            "settings": R.settings_from_grid(g), "K_nonzero_settings": len(g) + 1,
            "declared_settings_retained": True, "added_rho": ref_rec["added_rho"],
            "refinement_record_sha256": ref_sha, "declaration_sha256": decl_sha}


def check_selected(sel: dict, ref_rec: dict, ref_sha: str, decl_sha: str) -> list[float]:
    want = selected_grid_record(ref_rec, ref_sha, decl_sha)
    assert sel == json.loads(json.dumps(want)), "R7_SELECTED_GRID.json does not match the refinement record / declaration"
    return sel["final_rho_grid_excluding_endpoint"]


def main() -> int:
    ref_p, sel_p, decl_p = OUT / "R7_GRID_REFINEMENT.json", OUT / "R7_SELECTED_GRID.json", OUT / "PRE_R7_DECLARATION.json"
    assert not ref_p.exists() and not sel_p.exists(), "refinement already recorded (one round only)"
    assert decl_p.exists(), "the refinement runs after the declaration"
    assert not (OUT / "FROZEN_R7.json").exists(), "refinement must precede the freeze"
    recs = [json.loads(l) for l in open(DEV_RECORDS)]
    counts = dev_counts(recs)
    res = apply_rule(counts)
    rec = {"created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "rule": R.REFINEMENT_RULE,
           "inputs": {"dev_records": str(DEV_RECORDS), "dev_records_sha256": hashlib.sha256(DEV_RECORDS.read_bytes()).hexdigest(),
                      "statistic": "valid_decision only (integer counts)"},
           "dev_counts_by_rho": {repr(k): {"n_valid": v[0], "n": v[1], "R_valid_dev": v[0] / v[1],
                                           "operational": operational(*v)} for k, v in sorted(counts.items())},
           "rule_output": res, "added_rho": res["added_rho"], "final_rho_grid_excluding_endpoint": final_grid(res["added_rho"])}
    ref_p.write_text(json.dumps(rec, indent=1))
    ref_sha = hashlib.sha256(ref_p.read_bytes()).hexdigest()
    sel = selected_grid_record(rec, ref_sha, hashlib.sha256(decl_p.read_bytes()).hexdigest())
    sel_p.write_text(json.dumps(sel, indent=1))
    print(json.dumps({"dev_counts_by_rho": rec["dev_counts_by_rho"], "rule_output": res}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
