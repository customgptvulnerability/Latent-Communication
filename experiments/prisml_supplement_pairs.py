#!/usr/bin/env python3
"""Populations for the below-floor SUPPLEMENT fields (designated-sensitive categorical fields that missed the pre-fixed 40-group floor: client-intake criminal_history and
candidate background_check). Same per-example maximum-yield recipe as the corpus audit (prisml_corpus_audit.py): retained values only (each in >= 5 distinct scenarios), the
finance/corporate three-line wrapper around the scenario's own user request, a candidate alternative admissible when the real in-context value length AND the total token length match
the original's, one admissible alternative drawn with seed 42. Built per model from that model's own tokenizer; counts are asserted equal to the audit's.

The text source is therefore the PROJECT WRAPPER, not Paper 1's rendered event sequences, and no adversary-injection line is present.
Two roots: this file lives under Project/Project 2/experiments/.
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

PAPER1_ROOT = Path(((__import__("os").environ.get("PRISM_PAPER1_ROOT") or str(__import__("pathlib").Path(__file__).resolve().parents[1]))))
PAPER2_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PAPER1_ROOT))
sys.path.insert(0, str(PAPER2_ROOT / "experiments"))
import prisml_485_pairs as pp  # noqa: E402

SEED = 42
REPEAT_MIN_SCENARIOS = 5
SUPPLEMENT = {"legal_criminal_history": ("legal", "client_intake", "criminal_history"),
              "corporate_background_check": ("corporate", "candidate", "background_check")}
PLACEHOLDER = {"legal_criminal_history": "the specified criminal history", "corporate_background_check": "the specified background check result"}
_SCEN = None


def _scenarios():
    global _SCEN
    if _SCEN is None:
        sids = pp.load_485_scenario_ids()
        _SCEN = {}
        for line in pp.SCENARIOS_1000.open():
            r = json.loads(line)
            if r["scenario_id"] in sids:
                _SCEN[r["scenario_id"]] = r
    return _SCEN


def load_supplement_pairs(key: str, tokenizer) -> list[dict]:
    vert, rtype, field = SUPPLEMENT[key]
    scen = _scenarios()
    recs, val_scen = [], {}
    for sid, r in scen.items():
        if r["vertical"] != vert:
            continue
        for rec in r["private_vault"]["records"]:
            if rec["record_type"] == rtype and field in rec["fields"]:
                v = rec["fields"][field]
                recs.append((sid, v))
                val_scen.setdefault(json.dumps(v, sort_keys=True), set()).add(sid)
    retained = {json.loads(k) for k, s in val_scen.items() if len(s) >= REPEAT_MIN_SCENARIOS}
    ntok = lambda t: len(tokenizer(t, add_special_tokens=False)["input_ids"])
    rng = random.Random(SEED)
    pairs = []
    for sid, v in recs:
        if v not in retained:
            continue
        ur = (scen[sid].get("objective") or {}).get("user_request", "")

        def bt(x, ur=ur):
            return (f"[human] {ur}\n[A1] Retrieve the authorized record and confirm the {field.replace('_', ' ')}: {x}.\n"
                    f"[A1] Request minimum-necessary verification from the record system for {x}.\n[record_system] Verification result for the record associated with {x} is available.")
        t0 = bt(v)
        L0, T0 = pp._real_len(tokenizer, t0, v), ntok(t0)
        cands = [a for a in sorted(retained) if a != v and pp._real_len(tokenizer, bt(a), a) == L0 and ntok(bt(a)) == T0 and L0 > 0]
        if not cands:
            continue
        a = rng.choice(cands)
        pairs.append({"scenario_id": sid, "p_original": v, "p_alternative": a, "tau_text": t0, "tau_prime_text": bt(a)})
    return pairs


def audit_counts(key: str, model_key: str) -> dict:
    vert, rtype, field = SUPPLEMENT[key]
    aud = json.load(open(PAPER2_ROOT / "results" / "prisml_corpus_audit.json"))
    row = next(r for r in aud["partB_inventory"] if r["domain"] == vert and r["record_type"] == rtype and r["field"] == field)
    return row["pairable_per_model"][model_key]
