#!/usr/bin/env python3
"""Freeze the preregistered configuration: hash every file and rule that confirmatory runs depend on, plus the computed
split and S classes. run_experiment.py --phase confirm refuses if any hash differs from FROZEN.json.
Usage: freeze.py --confirm-freeze   (only after development; writes results/e2e_marble/FROZEN.json)
       freeze.py                     (prints current hashes; writes nothing)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import config as C  # noqa: E402

FROZEN_FILES = [
    "config.py",
    "render.py",
    "protections.py",
    "workflow.py",
    "privacy.py",
    "utility.py",
    "run_experiment.py",
    "marble_tasks.py",
    "shape_design.py",
    "run_shape.py",
    "analysis/shape_aggregate.py",
    "SHAPE_ARM_PREREGISTRATION.md",
    "evidence/query_batteries.json",
    "evidence/verify_evidence.py",
    "freeze.py",
]


def sha_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def current_hashes() -> dict:
    h = {f: sha_file(HERE / f) for f in FROZEN_FILES}
    h["kv_calibration"] = sha_file(C.KV_CALIBRATION)
    h["preregistration"] = sha_file(C.PAPER2_ROOT / "PREREGISTRATION_MULTIAGENT_END_TO_END.md")
    h["experiment_design"] = sha_file(C.PAPER2_ROOT / "END_TO_END_EXPERIMENT_DESIGN.md")
    h["amendment_3_full_gaussian_grid"] = sha_file(
        C.RESULTS / "AMENDMENT_3_FULL_GAUSSIAN_GRID.md"
    )
    h["amendment_4_role_specific_gaussian_seeds"] = sha_file(
        C.RESULTS / "AMENDMENT_4_ROLE_SPECIFIC_GAUSSIAN_SEEDS.md"
    )
    h["a4_shape_dev_archive_manifest"] = sha_file(
        C.RESULTS / "archive" / "dev_shape_v1_controlE_fail" / "SHA256SUMS.txt"
    )
    h["a4_shape_dev_archive_aggregate"] = sha_file(
        C.RESULTS / "archive" / "dev_shape_v1_controlE_fail"
        / "shape_aggregate.json"
    )
    h["development_evidence_freeze_rule"] = sha_file(
        C.RESULTS / "DEVELOPMENT_EVIDENCE_FREEZE_RULE.md"
    )
    h["development_evidence_freeze_audit"] = sha_file(
        C.RESULTS / "dev" / "evidence_freeze_audit.json"
    )
    h["dev_evidence_manifest"] = sha_file(
        C.DEV_EVIDENCE_DIR / "manifest.json"
    )
    h["dev_evidence_rebind_audit"] = sha_file(
        C.RESULTS / "dev" / "evidence_rebind_audit.json"
    )
    h["dev_c0_records"] = sha_file(
        C.RAW_DIR / "dev" / "records_c0.jsonl"
    )
    h["dev_aggregate"] = sha_file(
        C.RESULTS / "dev" / "aggregate.json"
    )
    h["dev_control_E_signoff"] = sha_file(
        C.RESULTS / "dev" / "control_E_signoff.json"
    )
    return h


def freeze_gate(battery: dict) -> dict:
    """Reviewer-decided freeze gate (2026-09-27). ALL must hold, else no freeze:
      Docker development evidence verified  AND query battery frozen  AND evidence caps frozen
      AND echo gate passed (dev exact echo <= 1%)  AND Control E passed  AND splice/isolation tests passed.
    Control E is an OBJECTIVE numerical gate (utility.control_e: decision invariance >= 0.95 over all dev tasks AND
    max_{s,s'} |Hit@2_s - Hit@2_s'| <= 0.05 on dev single-cause tasks). The sign-off file
    (results/e2e_marble/dev/control_E_signoff.json) is an audit record: it must reproduce the computed invariance rate,
    per-S Hit@2, max difference and pass/fail exactly, plus date and signatory. It cannot override a failed gate."""
    import subprocess
    import render
    sys.path.insert(0, str(HERE / "evidence"))
    from verify_evidence import verify
    dev = C.RESULTS / "dev"
    g = {"dev_evidence": verify(C.DEV_EVIDENCE_DIR, "dev")}
    assert not battery["version"].endswith("draft"), "gate: query battery not frozen"
    assert render.CAPS_STATUS == "FINAL", "gate: evidence caps not frozen"
    agg = json.loads((dev / "aggregate.json").read_text())
    c0 = agg["conditions"]["C0"]
    g["dev_echo_rate_exact_any_investigator"] = c0["echo_rate_exact_any_investigator"]
    assert c0["echo_rate_exact_any_investigator"] <= C.ECHO_DEV_THRESHOLD, "gate: development lexical echo above 1%"
    assert all(e["release_isolation_pass_rate"] == 1.0 for e in agg["conditions"].values()), "gate: dev release isolation failures"
    assert agg["n_excluded"] == 0, "gate: dev exclusions"
    ce = agg["control_E_gate"]                                    # computed from the development records, never typed
    g["control_E_gate"] = ce
    assert ce["passed"], (f"gate: Control E FAILED (invariance {ce['decision_invariance_rate']:.3f} vs >= "
                          f"{ce['thresholds']['min_invariance']}, max Hit@2 diff {ce['max_abs_hit_at_2_diff']:.3f} vs <= "
                          f"{ce['thresholds']['max_u_diff']}) -- do not freeze; no discretion may override a failed gate")
    so = json.loads((dev / "control_E_signoff.json").read_text())   # audit record of the objective gate, not a judgment
    for k in ("decision_invariance_rate", "per_S_hit_at_2", "max_abs_hit_at_2_diff", "passed"):
        assert so.get(k) == ce[k], f"gate: sign-off field {k} does not match the computed Control E result"
    assert so.get("by") and so.get("date"), "gate: sign-off lacks signatory or date"
    g["control_E_signoff"] = so

    shape_archive = (
        C.RESULTS / "archive" / "dev_shape_v1_controlE_fail"
    )
    shape_path = shape_archive / "shape_aggregate.json"
    assert shape_path.exists(), "gate: archived A4 shape aggregate missing"

    shape = json.loads(shape_path.read_text())
    si = shape["invariants"]

    assert si["n_excluded"] == 0, "gate: A4 development exclusions"
    assert si["release_isolation_all"], "gate: A4 release isolation failures"
    assert si["fixed_reply_all"], "gate: A4 fixed-reply invariant failed"
    assert si["length_difference_only_S_all"], (
        "gate: A4 length difference not isolated to S"
    )
    assert si["c1_shape_preserved_all"], (
        "gate: C1 changed A4 release shape"
    )
    assert si["c1_expected_difference_all"], (
        "gate: A4 C1 intervention check failed"
    )

    sce = shape["control_E_gate"]
    shape_gate_computed = (
        sce["decision_invariance_rate"]
        >= sce["thresholds"]["min_invariance"]
        and sce["max_abs_hit_at_2_diff"]
        <= sce["thresholds"]["max_u_diff"]
    )

    # Preserve the objective historical outcome exactly.
    assert sce["passed"] == shape_gate_computed, (
        "gate: A4 stored Control E result disagrees with its thresholds"
    )
    assert sce["passed"] is False, (
        "gate: archived A4 arm no longer records the documented "
        "development Control E failure"
    )

    g["shape_arm"] = {
        "status": "archived_development_only_control_E_fail",
        "confirmatory_arm": False,
        "invariants": si,
        "control_E_gate": sce,
    }

    t = subprocess.run([sys.executable, "-m", "pytest", "-q", str(HERE / "tests")], capture_output=True, text=True)
    assert t.returncode == 0, "gate: unit/invariant tests failing\n" + t.stdout[-2000:]
    g["tests"] = t.stdout.strip().splitlines()[-1]
    return g


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--confirm-freeze", action="store_true"); a = ap.parse_args()
    from marble_tasks import load_tasks, schema_split
    tasks = load_tasks(); split = schema_split(tasks)
    battery = json.loads((HERE / "evidence/query_batteries.json").read_text())
    os.environ["HF_HOME"] = C.HF_HOME
    from transformers import AutoTokenizer
    import render
    import shape_design
    tok = AutoTokenizer.from_pretrained(C.MODEL_ID, revision=C.MODEL_REVISION)
    rec = {"frozen_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "hashes": current_hashes(), "split": split,
           "s_classes": render.admissible_s_classes(tok),
           "shape_s_classes": shape_design.shape_s_classes(tok),
           "shape_blocks": list(shape_design.SHAPE_BLOCKS),
           "battery_version": battery["version"], "conditions": C.CONDITIONS,
           "eps_grid": C.EPS_GRID, "delta": C.DELTA, "c2_layers": [C.C2_PROTECTED_LAYERS[0], C.C2_PROTECTED_LAYERS[-1]],
           "primary_layers": C.PRIMARY_LAYERS, "seed": C.SEED, "marble_commit": C.MARBLE_COMMIT, "model": [C.MODEL_ID, C.MODEL_REVISION]}
    if a.confirm_freeze:
        rec["freeze_gate"] = freeze_gate(battery)
        out = C.RESULTS / "FROZEN.json"
        assert not out.exists(), "already frozen -- a re-freeze is a protocol deviation and must be recorded, not overwritten"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(rec, indent=1))
        print(f"wrote {out}")
    else:
        print(json.dumps(rec, indent=1)[:3000])


if __name__ == "__main__":
    main()
