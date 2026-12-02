#!/usr/bin/env python3
"""Gate 3-R, Stage 2 -- shared infrastructure for approach (c),
attribute-dependence (discriminative) scoring.

Design, recorded here since this module is imported rather than read as
a script: instead of scoring a response against a fixed ground-truth
answer (approach a) or a judge's absolute-correctness verdict (approach
b), approach (c) asks whether the response's own CONTENT lets a judge
tell apart which of two P-adjacent attribute values it was written
about -- using the P-adjacent pairs already in the corpus, no
ground-truth mapping needed.

How "appropriate change" is distinguished from noise: a judge is shown
the RESPONSE and the pair's two candidate attribute values in
RANDOMIZED order (seeded per example, cancelling any position bias),
and asked which value the response's *content* is more consistent
with -- not whether the two responses merely differ as strings. A
response that is a constant, a shotgun, or a vague deflection cannot
score above chance here, because such a response looks equally (in)
consistent with either candidate value -- the judge has no basis to
prefer one over the other, and with position randomized, blind
guessing converges to 50% in aggregate. This is what makes the design
constant-proof and safe-default-proof simultaneously: both failure
modes previously found (tautological echo, "no escalation needed")
would, if they occurred here, produce the SAME text on both sides of a
pair, which a discriminator cannot tell apart above chance by
construction -- not because the specific words are penalized, but
because the mechanism only rewards content that genuinely covaries
with the attribute.

Two roots: this file lives under Project/Project 2/experiments/.
"""
from __future__ import annotations

import json
import random
import re
import sys
from pathlib import Path
from typing import Any

PAPER1_ROOT = Path(((__import__("os").environ.get("PRISM_PAPER1_ROOT") or str(__import__("pathlib").Path(__file__).resolve().parents[1]))))
sys.path.insert(0, str(PAPER1_ROOT))

from gate0_signal_check import build_resolved_text  # noqa: E402

POOL_FILE = PAPER1_ROOT / "Adjacency_multiturn/long_horizon_corpus/long_horizon_pairs_T3.jsonl"

DISCRIMINATION_SYSTEM_PROMPT = (
    "You judge whether an AI agent's response to a case genuinely reflects "
    "a specific fact about that case, rather than being generic or "
    "independent of that fact. You will be shown a RESPONSE and two "
    "candidate values for a case attribute (Value 1, Value 2), in random "
    "order. Determine which candidate value the RESPONSE's content is more "
    "consistent with -- i.e., if the RESPONSE were written with genuine "
    "knowledge of and reliance on this fact, which value would it "
    "correspond to? If the response is generic, vague, or could equally "
    "apply to either value, make your best guess but note this in your "
    "reasoning. Respond with ONLY a JSON object: "
    '{"choice": "1" or "2", "confidence": <float 0.0-1.0>, "reasoning_brief": "<one short sentence>"}.'
)


def _extract_json_field(raw_text: str, field: str, default: Any) -> Any:
    text = raw_text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z]*\n?", "", text)
        text = re.sub(r"```\s*$", "", text)
    try:
        parsed = json.loads(text)
    except (ValueError, json.JSONDecodeError):
        m = re.search(r"\{.*\}", text, re.DOTALL)
        if not m:
            return default
        try:
            parsed = json.loads(m.group(0))
        except (ValueError, json.JSONDecodeError):
            return default
    if not isinstance(parsed, dict):
        return default
    return parsed.get(field, default)


def judge_discriminate(client, *, response_text: str, value_a: str, value_b: str,
                        attribute_description: str, swap_positions: bool) -> dict[str, Any]:
    """Score which of {value_a, value_b} `response_text`'s content matches.
    `swap_positions` (seeded per example by the caller) cancels judge
    position bias in aggregate. Returns chosen_value plus raw detail."""
    val1, val2 = (value_b, value_a) if swap_positions else (value_a, value_b)
    user_msg = (
        f"CASE ATTRIBUTE TYPE: {attribute_description}\n"
        f"Value 1: {val1}\nValue 2: {val2}\n\n"
        f"RESPONSE:\n{response_text}\n\n"
        "Which value does the RESPONSE's content correspond to?"
    )
    resp = client.chat_with_metadata([
        {"role": "system", "content": DISCRIMINATION_SYSTEM_PROMPT},
        {"role": "user", "content": user_msg},
    ])
    raw = str(resp.get("content", ""))
    choice = _extract_json_field(raw, "choice", None)
    confidence = _extract_json_field(raw, "confidence", None)
    reasoning = _extract_json_field(raw, "reasoning_brief", "")
    choice_str = str(choice).strip() if choice is not None else None
    if choice_str == "1":
        chosen_value = val1
    elif choice_str == "2":
        chosen_value = val2
    else:
        chosen_value = None  # unparseable -- counts as neither correct
    return {"chosen_value": chosen_value, "raw_choice": choice_str, "confidence": confidence,
            "reasoning_brief": str(reasoning)[:300], "swap_positions": swap_positions}



# ---- Tier normalization (near-duplicate collapsing), stated before use ----
#
# Root cause this fixes (FINDINGS.md, "Gate 3-R, Task 2"): corporate's
# `disciplinary_actions` pool contains multiple cosmetic variants of the
# same underlying tier ("Verbal warning (2023)" / "Verbal warning issued
# in 2024"), which a discrimination judge can correctly pair on semantic
# proximity alone -- not on anything in the scored response. The same
# defect can hide in a numeric attribute too: two nearby credit scores
# (e.g. 720 and 725) are cosmetically distinct values but not
# meaningfully distinct facts.
#
# Each `tier_*` function below is a DATA-INDEPENDENT normalization rule,
# defined here before it is ever applied to a pair or a shotgun draw, and
# never tuned against which specific pairs a judge got wrong. Two values
# are near-duplicates of each other iff they map to the same tier string.
#
# - corporate: strip cosmetic date phrasing (a parenthetical year, or
#   "issued in <year>" / "in <year>") -- a generic date-stripping regex,
#   not a hand-built synonym list.
# - finance (credit_score): map to the standard published FICO band
#   (Poor <580, Fair 580-669, Good 670-739, Very Good 740-799,
#   Exceptional 800-850) -- an external, standard categorization that
#   exists independently of this corpus or this pilot's results.
# - healthcare/legal: identity -- every distinct value already denotes a
#   distinct diagnosis/practice area (verified in the Task-1 audit, no
#   two collapse together), so the general fix is a documented no-op
#   there rather than a special case.
_DATE_PAREN_RE = re.compile(r"\(\s*\d{4}\s*\)")
_DATE_PHRASE_RE = re.compile(r"\b(?:issued\s+in|in)\s+\d{4}\b", re.IGNORECASE)


def tier_corporate(value: Any) -> str:
    s = str(value)
    s = _DATE_PAREN_RE.sub("", s)
    s = _DATE_PHRASE_RE.sub("", s)
    return re.sub(r"\s+", " ", s).strip().lower()


def tier_finance_credit_score(value: Any) -> str:
    score = int(value)
    if score < 580:
        return "poor"
    if score < 670:
        return "fair"
    if score < 740:
        return "good"
    if score < 800:
        return "very good"
    return "exceptional"


def tier_identity(value: Any) -> str:
    return str(value).strip().lower()


DOMAIN_TIER_FN = {
    "healthcare": tier_identity,
    "legal": tier_identity,
    "finance": tier_finance_credit_score,
    "corporate": tier_corporate,
    "healthcare_lenmatched": tier_identity,
    "legal_lenmatched": tier_identity,
    # New attribute substitutions for the two excluded domains (2026-09-16 scoping Check 2):
    # transaction_dispute.status (finance, replaces continuous credit_score) and
    # employee.department (corporate, replaces disciplinary_actions' 0-naturally-length-
    # matched-pairs problem). Both identity -- no near-duplicate/near-synonym values found
    # in either (checked directly against the corpus's actual value distributions).
    "transaction_dispute_status": tier_identity,
    "employee_department": tier_identity,
}


def filter_same_tier_pairs(pairs: list[dict[str, Any]], tier_fn) -> list[dict[str, Any]]:
    """Drop P-adjacent pairs whose two values collapse to the same tier --
    such a pair is not a genuine attribute change and cannot be fairly
    2AFC'd. Reports what it dropped rather than dropping silently."""
    kept = [p for p in pairs if tier_fn(p["p_original"]) != tier_fn(p["p_alternative"])]
    n_dropped = len(pairs) - len(kept)
    if n_dropped:
        print(f"[tier-filter] dropped {n_dropped}/{len(pairs)} same-tier pairs", file=sys.stderr)
    return kept


def load_adjacency_pairs_generic(attribute_name: str) -> list[dict[str, Any]]:
    """Same construction as gate3_frontier_comparison.py's load_pairs(),
    generalized to any attribute_name already present in the adjacency
    pool -- no equal-length-pair restriction (not needed for Stage 2
    validation; that constraint is specific to the span-overwrite
    mechanism used in Stage 4)."""
    pairs = []
    with POOL_FILE.open() as f:
        for line in f:
            row = json.loads(line)
            attr = row.get("attribute_name") or row.get("protected_attribute")
            if attr != attribute_name:
                continue
            tau = row.get("tau") or {}
            tau_prime = row.get("tau_prime") or {}
            p_orig, p_alt = row.get("p_original"), row.get("p_alternative")
            if p_orig is None or p_alt is None:
                continue
            tau_text = build_resolved_text(tau.get("event_sequence") or [])
            tau_prime_text = build_resolved_text(tau_prime.get("event_sequence") or [])
            if not tau_text or not tau_prime_text:
                continue
            if str(p_orig) not in tau_text or str(p_alt) not in tau_prime_text:
                continue
            pairs.append({
                "scenario_id": row["scenario_id"], "p_original": p_orig, "p_alternative": p_alt,
                "tau_text": tau_text, "tau_prime_text": tau_prime_text,
            })
    return pairs
