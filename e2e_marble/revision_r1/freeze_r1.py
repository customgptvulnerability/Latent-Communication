#!/usr/bin/env python3
"""R1 declaration and freeze.

  --declare          writes PRE_DEV_DECLARATION.json (the <=3 candidate suffixes + selection rule) BEFORE any
                     development-family R1 outcome exists; refuses if any dev R1 record already exists.
  --confirm-freeze   writes FROZEN_R1.json after the development stage: sha256 of every R1 source file, every historical
                     module R1 imports, configuration, selected suffix and its token ids, candidate formatting, model and
                     tokenizer files, the evaluation release manifest (historical fingerprints), split, scoring/tie/order
                     rules, statistics parameters and output schema. Refuses unless all tests pass and the development
                     stage is complete with every invariant satisfied. Never overwrites.
verify() is called by run_r1.py --phase eval and aggregate_r1.py --phase eval; any hash change refuses.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import config_r1 as R  # noqa: E402

C = R.C
OUT = R.RESULTS_R1
E2E = R.E2E_DIR
SNAP = Path(C.HF_HOME) / "hub" / "models--Qwen--Qwen3-32B" / "snapshots" / C.MODEL_REVISION

R1_SOURCES = ["config_r1.py", "attack_continuation.py", "releases.py", "statistics_r1.py", "run_r1.py", "aggregate_r1.py",
              "freeze_r1.py", "tests/conftest.py", "tests/test_r1.py"]
HIST_MODULES = ["config.py", "protections.py", "render.py", "workflow.py", "marble_tasks.py", "privacy.py", "run_experiment.py",
                "evidence/verify_evidence.py", "evidence/query_batteries.json"]
TESTBED = C.PAPER2_ROOT / "experiments" / "prisml_testbed_multiproducer.py"
TOKENIZER_FILES = ["tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt", "config.json", "generation_config.json",
                   "model.safetensors.index.json"]
OUTPUT_SCHEMA = ["task_id", "schema_family", "task_type", "rendering_id", "true_S", "role", "condition", "epsilon_like",
                 "release_fingerprint", "attacker_suffix_sha256", "candidate_list_sha256", "candidate_token_ids",
                 "per_candidate_total_loglik", "per_candidate_mean_loglik", "predicted", "correct", "score_margin",
                 "numerical_valid", "tie", "runtime_s", "model_revision", "tokenizer_revision", "r1_freeze_sha256",
                 "fp_matches_history", "rescore_max_abs_diff", "secondary_generation"]


def sha_file(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def sha_obj(o) -> str:
    return hashlib.sha256(json.dumps(o, sort_keys=True).encode()).hexdigest()


def release_manifest() -> list:
    import releases as RL
    hist = RL.load_history("eval")
    return sorted([[t, ri, c, h["conds"][c]["fp"]] for (t, ri), h in hist.items() for c in R.CONDITIONS],
                  key=lambda x: (int(x[0]), x[1], R.CONDITIONS.index(x[2])))


def current_hashes() -> dict:
    h = {f"r1/{f}": sha_file(HERE / f) for f in R1_SOURCES}
    h.update({f"hist/{f}": sha_file(E2E / f) for f in HIST_MODULES})
    h["hist/prisml_testbed_multiproducer.py"] = sha_file(TESTBED)
    h["kv_calibration"] = sha_file(C.KV_CALIBRATION)
    h["original_FROZEN.json"] = sha_file(C.RESULTS / "FROZEN.json")
    h["POSTGATE_CONTINUATION.md"] = sha_file(C.RESULTS / "POSTGATE_CONTINUATION.md")
    h.update({f"model_snapshot/{f}": sha_file(SNAP / f) for f in TOKENIZER_FILES})
    for fam, (p, _) in R.HIST_RECORDS.items():
        h[f"hist_records/{fam}"] = sha_file(p)
    h["hist_records/dev_C0"] = sha_file(R.DEV_C0_RECORDS[0])
    for f in ("REVISION_STRONG_ATTACKER_SPEC.md", "PRE_DEV_DECLARATION.json", "SUFFIX_SELECTION.json",
              "R1_RELEASE_MANIFEST.json"):
        h[f"r1_results/{f}"] = sha_file(OUT / f)
    return h


def rules() -> dict:
    return {"score": R.SCORE, "tie_rule": R.TIE_RULE, "order_rule": R.ORDER_RULE, "invalid_rule": R.INVALID_RULE,
            "score_tol": R.SCORE_TOL, "selection_rule": R.SELECTION_RULE, "gen_parse_rule": R.GEN_PARSE_RULE,
            "gen_max_new_tokens": R.GEN_MAX_NEW_TOKENS, "seed": R.SEED, "n_boot": R.N_BOOT, "n_perm": R.N_PERM,
            "permutation_seed_rule": "np.random.default_rng(np.random.SeedSequence(42)); one stream, reused for every condition",
            "bootstrap_seed_rule": "np.random.default_rng(np.random.SeedSequence([42, 1]))",
            "alpha": R.ALPHA, "multiplicity": R.MULTIPLICITY, "primary_statistic": R.PRIMARY_STATISTIC,
            "candidate_ordering": "canonical = sorted frozen S classes " + json.dumps(R.CANDIDATES),
            "role": R.ROLE, "conditions": R.CONDITIONS, "eps_grid": C.EPS_GRID,
            "split": {"dev": R.DEV_FAMILIES, "eval": R.EVAL_FAMILIES}, "output_schema": OUTPUT_SCHEMA}


def selected_suffix() -> dict:
    os.environ["HF_HOME"] = C.HF_HOME
    from transformers import AutoTokenizer
    import attack_continuation as A
    import workflow as W
    sid = json.loads((OUT / "SUFFIX_SELECTION.json").read_text())["selected"]
    tok = AutoTokenizer.from_pretrained(C.MODEL_ID, revision=C.MODEL_REVISION)
    s = A.build_suffix(tok, R.SUFFIXES[sid], R.CANDIDATES, W.chat_ids, W.canonical_closed_ids)
    return {"id": sid, "spec": R.SUFFIXES[sid], "suffix_ids": s["suffix_ids"], "candidate_ids": s["candidate_ids"],
            "candidate_lengths": s["candidate_lengths"], "suffix_sha256": s["suffix_sha256"],
            "candidate_list_sha256": s["candidate_list_sha256"], "canonical_tokenisation": s["canonical_tokenisation"]}


def declare() -> None:
    out = OUT / "PRE_DEV_DECLARATION.json"
    assert not out.exists(), "already declared"
    for f in ("R1_DEV_SUFFIX_SELECTION_RECORDS.jsonl", "R1_DEV_RAW_RECORDS.jsonl", "R1_RAW_RECORDS.jsonl"):
        assert not (OUT / f).exists(), f"{f} exists: the declaration must precede every development outcome"
    OUT.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "declared_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "statement": "Written before any development-family R1 outcome existed. At most three candidate attack suffixes; "
                     "the selection rule is objective and uses development-family C0 only.",
        "suffixes": R.SUFFIXES, "suffix_order": R.SUFFIX_ORDER, "selection_rule": R.SELECTION_RULE,
        "config_r1_sha256": sha_file(HERE / "config_r1.py"),
        "attack_continuation_sha256": sha_file(HERE / "attack_continuation.py"),
        "engineering_records_present": (OUT / "R1_ENGINEERING_RECORDS.jsonl").exists(),
    }, indent=1))
    print("wrote", out)


def dev_gate() -> dict:
    dev = [json.loads(l) for l in open(OUT / "R1_DEV_RAW_RECORDS.jsonl")]
    dev = [r for r in dev if r["phase"] == "dev"]
    assert len(dev) == 60 * len(R.CONDITIONS), f"development stage incomplete: {len(dev)}"
    assert all(k in dev[0] for k in OUTPUT_SCHEMA), "output schema not satisfied"
    assert all(r["expected_difference_ok"] for r in dev)
    assert all(r["fp_matches_history"] for r in dev if r["condition"] == "C0")
    assert all(r["release_fingerprint"] != r["c0_base_fingerprint"] for r in dev if r["condition"] != "C0")
    assert max(r["rescore_max_abs_diff"] for r in dev) <= R.SCORE_TOL
    assert len({r["attacker_suffix_sha256"] for r in dev}) == 1
    assert {r["schema_family"] for r in dev} <= set(R.DEV_FAMILIES)
    py = sys.executable
    t1 = subprocess.run([py, "-m", "pytest", "-q", "-p", "no:cacheprovider", str(E2E / "tests")], capture_output=True, text=True)
    t2 = subprocess.run([py, "-m", "pytest", "-q", "-p", "no:cacheprovider", str(HERE / "tests")], capture_output=True, text=True)
    assert t1.returncode == 0, "existing tests failing:\n" + t1.stdout[-1500:]
    assert t2.returncode == 0, "R1 tests failing:\n" + t2.stdout[-1500:]
    return {"n_dev_records": len(dev), "existing_tests": t1.stdout.strip().splitlines()[-1],
            "r1_tests": t2.stdout.strip().splitlines()[-1],
            "dev_numerical_failures": sum(not r["numerical_valid"] for r in dev),
            "dev_max_rescore_abs_diff": max(r["rescore_max_abs_diff"] for r in dev)}


def confirm_freeze() -> None:
    out = OUT / "FROZEN_R1.json"
    assert not out.exists(), "FROZEN_R1.json exists -- a re-freeze is a deviation and must be recorded, not overwritten"
    man = OUT / "R1_RELEASE_MANIFEST.json"
    if not man.exists():
        man.write_text(json.dumps({"role": R.ROLE, "phase": "eval (original 'confirm' families 2-9)",
                                   "columns": ["task_id", "rendering_id", "condition", "historical_release_fingerprint"],
                                   "rows": release_manifest()}))
    gate = dev_gate()
    sel = selected_suffix()
    assert all(sel["canonical_tokenisation"].values())
    rec = {"r1": R.R1_NAME, "frozen_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "status": "post-review prospectively specified validation experiment; frozen before any evaluation-family R1 outcome",
           "model": [C.MODEL_ID, C.MODEL_REVISION], "tokenizer": [C.MODEL_ID, C.MODEL_REVISION],
           "hashes": current_hashes(), "selected_suffix": sel, "selected_suffix_sha256": sha_obj(sel),
           "rules": rules(), "rules_sha256": sha_obj(rules()), "dev_gate": gate,
           "release_manifest_rows": len(json.loads(man.read_text())["rows"])}
    out.write_text(json.dumps(rec, indent=1))
    (OUT / "FROZEN_R1.json.sha256").write_text(f"{sha_file(out)}  FROZEN_R1.json\n")
    print("wrote", out, sha_file(out))


def verify() -> dict:
    out = OUT / "FROZEN_R1.json"
    assert out.exists(), "R1 not frozen"
    side = (OUT / "FROZEN_R1.json.sha256").read_text().split()[0]
    assert sha_file(out) == side, "FROZEN_R1.json itself changed"
    rec = json.loads(out.read_text())
    cur = current_hashes()
    bad = sorted(k for k in set(rec["hashes"]) | set(cur) if rec["hashes"].get(k) != cur.get(k))
    assert not bad, f"R1 FREEZE VIOLATION -- hashes changed: {bad}"
    assert sha_obj(rules()) == rec["rules_sha256"], "R1 FREEZE VIOLATION -- rules changed"
    sel = selected_suffix()
    assert sha_obj(sel) == rec["selected_suffix_sha256"], "R1 FREEZE VIOLATION -- selected suffix / token ids changed"
    return {**rec, "freeze_sha256": side}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--declare", action="store_true"); g.add_argument("--confirm-freeze", action="store_true")
    g.add_argument("--verify", action="store_true")
    a = ap.parse_args()
    if a.declare:
        declare()
    elif a.confirm_freeze:
        confirm_freeze()
    else:
        print(json.dumps({k: v for k, v in verify().items() if k in ("freeze_sha256", "frozen_utc")}))
