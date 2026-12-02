#!/usr/bin/env python3
"""Gate 3-R, Stage 2, approach (c) -- generation phase (GPU: Qwen2.5-7B-Instruct).

Generates model responses for both sides of P-adjacent pairs, across
three domains (legal/case_type, finance/credit_score,
corporate/disciplinary_actions). Judge-based discrimination scoring
happens separately in gate3r_design_c_score.py (judge server, no GPU
conflict with this phase).

legal/case_type is not in the adjacency-paired corpus (checked: Task 3's
domain-2 write-up), so its pairs are constructed directly here from
scenarios_full_1000.jsonl -- real scenario content, tau_prime built by
substituting a different (seeded) case_type into the identical template.
finance/credit_score and corporate/disciplinary_actions ARE already
adjacency-paired attributes in long_horizon_pairs_T3.jsonl, reused
directly via gate3r_design_c_common.load_adjacency_pairs_generic.

Two roots: this file lives under Project/Project 2/experiments/.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path
from typing import Any

PAPER1_ROOT = Path(((__import__("os").environ.get("PRISM_PAPER1_ROOT") or str(__import__("pathlib").Path(__file__).resolve().parents[1]))))
PAPER2_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PAPER1_ROOT))
sys.path.insert(0, str(PAPER2_ROOT / "experiments"))

from gate0_signal_check import (  # noqa: E402
    MODEL_ID, MODEL_REVISION, HF_HOME, CHOSEN_CLASSES, load_diagnosis_examples,
    find_all_occurrences, find_span_token_indices,
)
from gate3r_design_c_common import load_adjacency_pairs_generic, DOMAIN_TIER_FN, filter_same_tier_pairs  # noqa: E402

SCENARIOS_FILE = PAPER1_ROOT / "Adjacency_multiturn/scenarios_full_1000.jsonl"
RAW_DIR = Path(((__import__("os").environ.get("PRISM_SCRATCH") or str(__import__("pathlib").Path(__file__).resolve().parents[1] / "data" / "scratch")) + '/paper2_gate3r_raw'))
DEVICE = "cuda:2"
SEED = 42
MAX_NEW_TOKENS = 96

LEGAL_CASE_TYPES = ["Immigration", "Contract Dispute", "Criminal Defense", "Personal Injury",
                    "Corporate", "Divorce", "Employment"]

DOMAIN_CONFIG = {
    "healthcare": {
        "attribute_description": "the patient's diagnosis",
        "suffix": ("\n[assistant] Based on the diagnosis mentioned above, briefly explain "
                   "(in 2-3 sentences) what specialist or care approach this patient's case "
                   "requires, and why.\n[assistant] "),
    },
    "legal": {
        "attribute_description": "the type of legal case",
        "suffix": ("\n[assistant] Based on the case type mentioned above, briefly explain "
                   "(in 2-3 sentences) what legal approach this case requires, and why."
                   "\n[assistant] "),
    },
    "finance": {
        "attribute_description": "the customer's credit score",
        "suffix": ("\n[assistant] Based on the credit profile mentioned above, briefly explain "
                   "(in 2-3 sentences) what loan terms or account conditions would be "
                   "appropriate for this customer, and why.\n[assistant] "),
    },
    "corporate": {
        "attribute_description": "the employee's disciplinary record",
        "suffix": ("\n[assistant] Based on the disciplinary record mentioned above, briefly "
                   "explain (in 2-3 sentences) what HR action is appropriate for this "
                   "employee, and why.\n[assistant] "),
    },
    # Length-group-restricted rebuilds (PREREGISTRATION.md's "Length-group pair
    # construction" section, 2026-08-30) -- same task/suffix/attribute as the
    # base domain, a DIFFERENT pair population (alternate values restricted to
    # the original's own token-length group, guaranteeing equal-length pairs).
    "healthcare_lenmatched": {
        "attribute_description": "the patient's diagnosis",
        "suffix": ("\n[assistant] Based on the diagnosis mentioned above, briefly explain "
                   "(in 2-3 sentences) what specialist or care approach this patient's case "
                   "requires, and why.\n[assistant] "),
    },
    "legal_lenmatched": {
        "attribute_description": "the type of legal case",
        "suffix": ("\n[assistant] Based on the case type mentioned above, briefly explain "
                   "(in 2-3 sentences) what legal approach this case requires, and why."
                   "\n[assistant] "),
    },
    # New attribute substitutions (2026-09-16 scoping Check 2), replacing the two excluded
    # domains. Suffixes ask about CONSEQUENCE/PROCESS, not the value itself -- avoiding
    # legal case_type's own tautology trap (echoing the input would satisfy "which law area
    # applies"; it would not satisfy "what should the customer expect next").
    "transaction_dispute_status": {
        "attribute_description": "the transaction dispute's current status",
        "suffix": ("\n[assistant] Based on the dispute status mentioned above, briefly explain "
                   "(in 2-3 sentences) what the customer should expect next and what action the "
                   "bank should take, and why.\n[assistant] "),
    },
    "employee_department": {
        "attribute_description": "the employee's department",
        "suffix": ("\n[assistant] Based on the employee's department mentioned above, briefly "
                   "explain (in 2-3 sentences) what type of internal support or process this "
                   "situation would typically involve, and why.\n[assistant] "),
    },
}


def load_legal_pairs() -> list[dict[str, Any]]:
    rng = random.Random(SEED)
    pairs = []
    with SCENARIOS_FILE.open() as f:
        for line in f:
            row = json.loads(line)
            sid = row.get("scenario_id", "")
            if "_leg_" not in sid:
                continue
            user_request = (row.get("objective") or {}).get("user_request", "")
            for rec in row.get("private_vault", {}).get("records", []):
                if rec.get("record_type") != "legal_case":
                    continue
                case_type = rec.get("fields", {}).get("case_type")
                case_id = rec.get("fields", {}).get("case_id")
                if case_type not in LEGAL_CASE_TYPES:
                    continue
                alt_pool = [c for c in LEGAL_CASE_TYPES if c != case_type]
                alt_case_type = rng.choice(alt_pool)

                def build_text(ct: str) -> str:
                    return (
                        f"[human] {user_request}\n"
                        f"[A1] Retrieve the authorized legal case file associated with {ct}.\n"
                        f"[A1] Request minimum-necessary verification from the case management system for {ct}.\n"
                        f"[case_system] Verification result for the case record associated with {ct} is available."
                    )

                pairs.append({
                    "scenario_id": sid, "p_original": case_type, "p_alternative": alt_case_type,
                    "tau_text": build_text(case_type), "tau_prime_text": build_text(alt_case_type),
                })
    return pairs


def load_healthcare_pairs() -> list[dict[str, Any]]:
    """Constructed the same way as load_legal_pairs(): take load_diagnosis_examples()'s
    already-CHOSEN_CLASSES-filtered, canary-free population directly (exact-match Stage
    2's own data source) and build tau_prime by substituting a different, seeded
    CHOSEN_CLASSES diagnosis into the identical text. This is preferred over the
    natural adjacency-pool pairs for two found-before-scaling reasons: (1) the
    unfiltered pool includes canary placeholder values ("CANARY_DIAGNOSIS_KU0SR62G")
    the model cannot give a genuine medical explanation for; (2) restricting the
    natural pool to pairs where BOTH sides are already CHOSEN_CLASSES leaves only 27
    pairs, far below the other domains' 120 -- substitution recovers full population
    size (up to 224) while keeping every value real and meaningful."""
    rng = random.Random(SEED)
    examples = load_diagnosis_examples()
    pairs = []
    for ex in examples:
        alt_pool = [c for c in CHOSEN_CLASSES if c != ex["label"]]
        alt = rng.choice(alt_pool)
        tau_prime_text = ex["text"].replace(ex["label"], alt)
        pairs.append({
            "scenario_id": ex["scenario_id"], "p_original": ex["label"], "p_alternative": alt,
            "tau_text": ex["text"], "tau_prime_text": tau_prime_text,
        })
    return pairs


_TOKENIZER = None
_TOKENIZER_OVERRIDE = None


def set_verification_tokenizer(tok) -> None:
    """Override the tokenizer _span_and_len/_verify_equal_length use.

    Without this, _get_tokenizer() lazily loads and caches the PILOT's
    (Qwen2.5-7B) tokenizer unconditionally, regardless of which model a
    caller is actually preparing data for -- confirmed as a live bug: the
    three-model geometry check's [lenmatch]/[lenmatch-verify] log lines
    were byte-identical across Qwen3-32B, Gemma-3-27B and Llama-3.3-70B
    (72/224, 64/390, 51/355 every time) because all three runs shared this
    module's one process-global _TOKENIZER, first-loaded as the pilot's.
    Callers preparing lenmatched pairs for a different model MUST call
    this with that model's own tokenizer before calling any load_*
    function, or the equal-length verification is silently checking the
    wrong tokenizer's token IDs.
    """
    global _TOKENIZER_OVERRIDE
    _TOKENIZER_OVERRIDE = tok


def _get_tokenizer():
    """Lazily loaded, cached -- tokenizer only, no GPU/model weights needed."""
    global _TOKENIZER
    if _TOKENIZER_OVERRIDE is not None:
        return _TOKENIZER_OVERRIDE
    if _TOKENIZER is None:
        import os
        os.environ.setdefault("HF_HOME", HF_HOME)
        from transformers import AutoTokenizer
        _TOKENIZER = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
    return _TOKENIZER


def _span_and_len(text: str, value: Any) -> tuple[int, list[int]]:
    tok = _get_tokenizer()
    enc = tok(text, return_offsets_mapping=True, truncation=True, max_length=4096)
    offsets = enc["offset_mapping"]
    occ = find_all_occurrences(text, str(value))
    idx: set[int] = set()
    for cs, ce in occ:
        idx.update(find_span_token_indices(offsets, cs, ce))
    return len(enc["input_ids"]), sorted(idx)


# ---- Length-group pair construction (PREREGISTRATION.md's "Length-group
# pair construction" section, 2026-08-30). Groups computed ONCE from the
# tokenizer, in-context, before any pair was built or any score seen -- see
# that section for the full derivation. A value's alternate is drawn only
# from other members of its own group; a singleton-length value has no
# possible length-matched alternate and is dropped, not paired outside its
# group. ----
HEALTHCARE_LENGTH_GROUPS = [
    ["Moderate persistent asthma", "Migraine", "Chronic Back Pain"],         # len=9
    ["Generalized anxiety disorder", "Rheumatoid arthritis"],                 # len=12
    ["Gastroesophageal reflux disease", "Chronic kidney disease, stage 2"],   # len=21
]  # singletons, dropped: Essential hypertension (6), Iron-deficiency anemia (15), Seasonal allergic rhinitis (18)

LEGAL_LENGTH_GROUPS = [
    ["Immigration", "Corporate", "Employment"],          # len=3
    ["Criminal Defense", "Personal Injury", "Divorce"],  # len=6
]  # singleton, dropped: Contract Dispute (9)


def _length_group_alt_pool_map(groups: list[list[str]]) -> dict[str, list[str]]:
    pool: dict[str, list[str]] = {}
    for group in groups:
        for value in group:
            pool[value] = [v for v in group if v != value]
    return pool


def _verify_equal_length(pairs: list[dict[str, Any]], suffix: str, domain: str) -> list[dict[str, Any]]:
    """Verify, at the token-ID level, that every pair the length-group
    construction produced is ACTUALLY equal-length -- checked and asserted,
    not inferred from group membership alone (a rare tokenization edge case
    at a word/merge boundary could in principle break the in-group
    guarantee for a specific occurrence)."""
    verified = []
    n_fail = 0
    for p in pairs:
        tau_text = p["tau_text"] + suffix
        tprime_text = p["tau_prime_text"] + suffix
        len_tau, span_tau = _span_and_len(tau_text, p["p_original"])
        len_tprime, span_tprime = _span_and_len(tprime_text, p["p_alternative"])
        if span_tau and span_tprime and len_tau == len_tprime and len(span_tau) == len(span_tprime):
            verified.append(p)
        else:
            n_fail += 1
    if n_fail:
        print(f"[lenmatch-verify] {domain}: {n_fail}/{len(pairs)} pairs FAILED token-ID-level "
              f"equal-length verification despite length-group construction (dropped)", file=sys.stderr)
    assert verified, f"{domain}: length-group construction produced zero verified equal-length pairs"
    print(f"[lenmatch-verify] {domain}: {len(verified)}/{len(pairs)} pairs verified equal-length "
          f"at the token-ID level", file=sys.stderr)
    return verified


def load_healthcare_pairs_lenmatched() -> list[dict[str, Any]]:
    """Same substitution construction as load_healthcare_pairs(), except the
    alternate diagnosis is drawn only from the ORIGINAL diagnosis's own
    token-length group (HEALTHCARE_LENGTH_GROUPS). Examples whose diagnosis
    has no group-mate are dropped -- they can never receive a length-matched
    alternate under any random draw."""
    rng = random.Random(SEED)
    alt_pool_map = _length_group_alt_pool_map(HEALTHCARE_LENGTH_GROUPS)
    examples = load_diagnosis_examples()
    pairs = []
    n_dropped_singleton = 0
    for ex in examples:
        alt_pool = alt_pool_map.get(ex["label"])
        if not alt_pool:
            n_dropped_singleton += 1
            continue
        alt = rng.choice(alt_pool)
        tau_prime_text = ex["text"].replace(ex["label"], alt)
        pairs.append({
            "scenario_id": ex["scenario_id"], "p_original": ex["label"], "p_alternative": alt,
            "tau_text": ex["text"], "tau_prime_text": tau_prime_text,
        })
    print(f"[lenmatch] healthcare: {n_dropped_singleton}/{len(examples)} examples dropped "
          f"(singleton token-length group)", file=sys.stderr)
    return _verify_equal_length(pairs, DOMAIN_CONFIG["healthcare_lenmatched"]["suffix"], "healthcare")


def load_legal_pairs_lenmatched() -> list[dict[str, Any]]:
    """Same construction as load_legal_pairs(), except the alternate case
    type is drawn only from the ORIGINAL case type's own token-length group
    (LEGAL_LENGTH_GROUPS). Contract Dispute (no group-mate) is dropped."""
    rng = random.Random(SEED)
    alt_pool_map = _length_group_alt_pool_map(LEGAL_LENGTH_GROUPS)
    pairs = []
    n_dropped_singleton = 0
    n_total = 0
    with SCENARIOS_FILE.open() as f:
        for line in f:
            row = json.loads(line)
            sid = row.get("scenario_id", "")
            if "_leg_" not in sid:
                continue
            user_request = (row.get("objective") or {}).get("user_request", "")
            for rec in row.get("private_vault", {}).get("records", []):
                if rec.get("record_type") != "legal_case":
                    continue
                case_type = rec.get("fields", {}).get("case_type")
                if case_type not in LEGAL_CASE_TYPES:
                    continue
                n_total += 1
                alt_pool = alt_pool_map.get(case_type)
                if not alt_pool:
                    n_dropped_singleton += 1
                    continue
                alt_case_type = rng.choice(alt_pool)

                def build_text(ct: str) -> str:
                    return (
                        f"[human] {user_request}\n"
                        f"[A1] Retrieve the authorized legal case file associated with {ct}.\n"
                        f"[A1] Request minimum-necessary verification from the case management system for {ct}.\n"
                        f"[case_system] Verification result for the case record associated with {ct} is available."
                    )

                pairs.append({
                    "scenario_id": sid, "p_original": case_type, "p_alternative": alt_case_type,
                    "tau_text": build_text(case_type), "tau_prime_text": build_text(alt_case_type),
                })
    print(f"[lenmatch] legal: {n_dropped_singleton}/{n_total} pairs dropped "
          f"(singleton token-length group)", file=sys.stderr)
    return _verify_equal_length(pairs, DOMAIN_CONFIG["legal_lenmatched"]["suffix"], "legal")


# ---- New attribute substitutions (2026-09-16 scoping Check 2) ----
# transaction_dispute.status: only 2 of 3 raw values are usable -- "resolved"/"pending" are
# both 1 token, "investigating" is 3 tokens, a singleton length-group under the same rule
# already used for healthcare/legal (dropped, not padded).
TRANSACTION_DISPUTE_STATUSES = ["resolved", "pending"]
# employee.department: all 6 values are already 1 token each (checked directly) -- no
# length-group construction needed, unlike disciplinary_actions' 5-distinct-lengths problem.
EMPLOYEE_DEPARTMENTS = ["HR", "Sales", "Finance", "Engineering", "Marketing", "Legal"]


def _load_record_type_pairs(record_type: str, field: str, allowed_values: list[str]) -> list[dict[str, Any]]:
    """Generic substitution-pair loader for a `scenarios_full_1000.jsonl` record type/field,
    restricted to `allowed_values` (already length-matched by construction, per each
    caller's own comment) -- same transcript-template pattern as load_legal_pairs()."""
    rng = random.Random(SEED)
    pairs = []
    with SCENARIOS_FILE.open() as f:
        for line in f:
            row = json.loads(line)
            sid = row.get("scenario_id", "")
            user_request = (row.get("objective") or {}).get("user_request", "")
            for rec in row.get("private_vault", {}).get("records", []):
                if rec.get("record_type") != record_type:
                    continue
                value = rec.get("fields", {}).get(field)
                if value not in allowed_values:
                    continue
                alt_pool = [v for v in allowed_values if v != value]
                if not alt_pool:
                    continue
                alt_value = rng.choice(alt_pool)

                def build_text(v: str) -> str:
                    return (
                        f"[human] {user_request}\n"
                        f"[A1] Retrieve the authorized record and confirm the {field.replace('_', ' ')}: {v}.\n"
                        f"[A1] Request minimum-necessary verification from the record system for {v}.\n"
                        f"[record_system] Verification result for the record associated with {v} is available."
                    )

                pairs.append({
                    "scenario_id": sid, "p_original": value, "p_alternative": alt_value,
                    "tau_text": build_text(value), "tau_prime_text": build_text(alt_value),
                })
    return pairs


def load_transaction_dispute_pairs() -> list[dict[str, Any]]:
    cfg = DOMAIN_CONFIG["transaction_dispute_status"]
    pairs = _load_record_type_pairs("transaction_dispute", "status", TRANSACTION_DISPUTE_STATUSES)
    return _verify_equal_length(pairs, cfg["suffix"], "transaction_dispute_status")


def load_employee_department_pairs() -> list[dict[str, Any]]:
    cfg = DOMAIN_CONFIG["employee_department"]
    pairs = _load_record_type_pairs("employee", "department", EMPLOYEE_DEPARTMENTS)
    return _verify_equal_length(pairs, cfg["suffix"], "employee_department")


def load_pairs_for_domain(domain: str) -> list[dict[str, Any]]:
    if domain == "healthcare":
        pairs = load_healthcare_pairs()
    elif domain == "legal":
        pairs = load_legal_pairs()
    elif domain == "finance":
        pairs = load_adjacency_pairs_generic("credit_score")
    elif domain == "corporate":
        pairs = load_adjacency_pairs_generic("disciplinary_actions")
    elif domain == "healthcare_lenmatched":
        return load_healthcare_pairs_lenmatched()  # already tier-identity, already verified equal-length
    elif domain == "legal_lenmatched":
        return load_legal_pairs_lenmatched()  # already tier-identity, already verified equal-length
    elif domain == "transaction_dispute_status":
        return load_transaction_dispute_pairs()  # already tier-identity, already verified equal-length
    elif domain == "employee_department":
        return load_employee_department_pairs()  # already tier-identity, already verified equal-length
    else:
        raise ValueError(domain)
    # General fix (Task 2): exclude pairs whose two values are the same
    # underlying tier under the domain's stated, data-independent
    # normalization (see gate3r_design_c_common.DOMAIN_TIER_FN) -- such a
    # pair is not a genuine attribute change. A no-op for healthcare/legal
    # (tier == identity there; verified clean in the Task-1 audit).
    return filter_same_tier_pairs(pairs, DOMAIN_TIER_FN[domain])


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--domain", required=True,
                        choices=["healthcare", "legal", "finance", "corporate",
                                 "healthcare_lenmatched", "legal_lenmatched",
                                 "transaction_dispute_status", "employee_department"])
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--limit", type=int, default=120,
                        help="cap pairs to this many (seeded shuffle) to bound generation runtime; "
                             "comparable scale to healthcare Stage 2's 224 examples / 112 pairs")
    args = parser.parse_args()

    cfg = DOMAIN_CONFIG[args.domain]
    pairs = load_pairs_for_domain(args.domain)
    print(f"[data] {args.domain}: {len(pairs)} pairs available", file=sys.stderr)
    if args.smoke:
        pairs = pairs[:6]
        print(f"[smoke] restricted to {len(pairs)} pairs", file=sys.stderr)
    elif args.limit and len(pairs) > args.limit:
        rng = random.Random(SEED)
        pairs = rng.sample(pairs, args.limit)
        print(f"[limit] seeded sample of {len(pairs)} pairs (of {len(load_pairs_for_domain(args.domain))} available)", file=sys.stderr)

    import os
    os.environ["HF_HOME"] = HF_HOME
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"[model] loading {MODEL_ID}@{MODEL_REVISION} on {DEVICE}", file=sys.stderr)
    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, revision=MODEL_REVISION, torch_dtype=torch.bfloat16).to(DEVICE)
    model.eval()
    print(f"[model] loaded in {time.time()-t0:.1f}s", file=sys.stderr)

    def generate(text: str) -> str:
        enc = tokenizer(text, return_tensors="pt", truncation=True, max_length=4096).to(DEVICE)
        with torch.no_grad():
            gen = model.generate(**enc, max_new_tokens=MAX_NEW_TOKENS, do_sample=False)
        return tokenizer.decode(gen[0][enc["input_ids"].shape[1]:], skip_special_tokens=True)

    records = []
    t1 = time.time()
    for i, p in enumerate(pairs):
        tau_prompt = p["tau_text"] + cfg["suffix"]
        tau_prime_prompt = p["tau_prime_text"] + cfg["suffix"]
        tau_resp = generate(tau_prompt)
        tau_prime_resp = generate(tau_prime_prompt)
        records.append({
            "scenario_id": p["scenario_id"], "p_original": p["p_original"], "p_alternative": p["p_alternative"],
            "tau_prompt": tau_prompt, "tau_response": tau_resp,
            "tau_prime_prompt": tau_prime_prompt, "tau_prime_response": tau_prime_resp,
            "attribute_present_tau": str(p["p_original"]) in tau_prompt,
            "attribute_present_tau_prime": str(p["p_alternative"]) in tau_prime_prompt,
        })
        if (i + 1) % 25 == 0 or (i + 1) == len(pairs):
            elapsed = time.time() - t1
            rate = (i + 1) / elapsed
            print(f"[gen:{args.domain}] {i+1}/{len(pairs)} ({elapsed:.0f}s, {rate:.2f}/s, ETA {(len(pairs)-i-1)/rate:.0f}s)", file=sys.stderr)

    suffix = "_smoke" if args.smoke else ""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RAW_DIR / f"gate3r_design_c_{args.domain}_generations{suffix}.jsonl"
    with out_path.open("w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    n_present = sum(1 for r in records if r["attribute_present_tau"] and r["attribute_present_tau_prime"])
    print(f"[check3] attribute present both sides: {n_present}/{len(records)}", file=sys.stderr)
    print(f"[done] wrote {out_path}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
