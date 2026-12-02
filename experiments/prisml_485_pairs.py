#!/usr/bin/env python3
"""Population loaders for Paper 1's 485 held-out scenarios ("the 485"),
using the PRESENT-attribute definition (appears anywhere in the
scenario's vault/records), not the canonical (T20-designated) one.

Standing rule, stated here once rather than fixed per domain (added
2026-09-20 after the diagnosis/case_type finding below): **derive
length groupings from each model's own tokenizer; never reuse another
model's groups.** Two independent domains (healthcare/diagnosis,
legal/case_type) both carry a HARDCODED, pilot-tokenizer-derived length
grouping that silently mis-groups classes for any model whose tokenizer
segments a class name differently. Every class's real in-context token
length is perfectly deterministic (zero variance across all its
occurrences, checked for both domains) -- which means grouping by
REAL, per-model length is not merely better than a fixed grouping, it
is the *unique maximum-yield partition* achievable under the
"exactly equal length" constraint (two classes can only ever be paired
if they truly share a length; no clever grouping choice can pair two
classes that don't). Finance (transaction_dispute_status) and corporate
(employee_department) carry NO grouping mechanism at all -- confirmed
directly: every substitute-attribute value tokenizes to the identical
length (3) under all three models in this project's template text, so
there is nothing to mis-group there.

Two roots: this file lives under Project/Project 2/experiments/.
"""
from __future__ import annotations

import json
import random
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable

PAPER1_ROOT = Path(((__import__("os").environ.get("PRISM_PAPER1_ROOT") or str(__import__("pathlib").Path(__file__).resolve().parents[1]))))
PAPER2_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PAPER1_ROOT))
sys.path.insert(0, str(PAPER2_ROOT / "experiments"))

from gate0_signal_check import (  # noqa: E402
    build_resolved_text, find_all_occurrences, find_span_token_indices, CHOSEN_CLASSES,
)
import gate3r_design_c_common as c3  # noqa: E402
import gate3r_design_c_generate as g3r  # noqa: E402

POOL_485 = PAPER1_ROOT / "runtime_outputs/cross_framework_leakage_485/exact_485/organic485_exact_T20.jsonl"
LONG_HORIZON_POOL = PAPER1_ROOT / "Adjacency_multiturn/long_horizon_corpus/long_horizon_pairs_T3.jsonl"
SCENARIOS_1000 = PAPER1_ROOT / "Adjacency_multiturn/scenarios_full_1000.jsonl"
SEED = 42


def load_485_scenario_ids() -> set[str]:
    with POOL_485.open() as f:
        return {json.loads(line)["scenario_id"] for line in f}


def _real_len(tokenizer, text: str, label: str) -> int:
    enc = tokenizer(text, return_offsets_mapping=True, add_special_tokens=False)
    offsets = enc["offset_mapping"]
    occ = find_all_occurrences(text, label)
    idx: set[int] = set()
    for cs, ce in occ:
        idx.update(find_span_token_indices(offsets, cs, ce))
    return len(idx)


def _native_groups(examples: list[dict], label_key: str, text_key: str, tokenizer) -> tuple[list[list[str]], list[str], dict[str, int]]:
    """The standing rule, applied: group by REAL in-context length under
    THIS tokenizer, computed once over the given examples, before any
    pair is built. Asserts determinism (a class whose length varies
    across occurrences would need a different treatment; not observed
    in this corpus for either domain that uses this)."""
    class_length: dict[str, set[int]] = {}
    for ex in examples:
        L = _real_len(tokenizer, ex[text_key], ex[label_key])
        class_length.setdefault(ex[label_key], set()).add(L)
    for c, s in class_length.items():
        assert len(s) == 1, f"non-deterministic length for class {c!r}: {s}"
    lengths = {c: next(iter(s)) for c, s in class_length.items()}
    groups_by_length: dict[int, list[str]] = defaultdict(list)
    for c, L in lengths.items():
        groups_by_length[L].append(c)
    native_groups = [g for g in groups_by_length.values() if len(g) >= 2]
    singletons = [g[0] for g in groups_by_length.values() if len(g) == 1]
    return native_groups, singletons, lengths


def load_485_diagnosis_examples() -> list[dict[str, Any]]:
    sids485 = load_485_scenario_ids()
    examples = []
    with LONG_HORIZON_POOL.open() as f:
        for line in f:
            row = json.loads(line)
            if row["scenario_id"] not in sids485:
                continue
            attr = row.get("attribute_name") or row.get("protected_attribute")
            if attr != "diagnosis":
                continue
            for side_name, value_key, side_obj_key in (("tau", "p_original", "tau"), ("tau_prime", "p_alternative", "tau_prime")):
                label = row.get(value_key)
                if label not in CHOSEN_CLASSES:
                    continue
                side = row.get(side_obj_key) or {}
                text = build_resolved_text(side.get("event_sequence") or [])
                if not text or label not in text:
                    continue
                examples.append({"scenario_id": row["scenario_id"], "side": side_name, "label": label, "text": text})
    return examples


def load_485_healthcare_pairs_native(tokenizer) -> list[dict[str, Any]]:
    examples = load_485_diagnosis_examples()
    native_groups, singletons, lengths = _native_groups(examples, "label", "text", tokenizer)
    alt_pool_map: dict[str, list[str]] = {}
    for g in native_groups:
        for c in g:
            alt_pool_map[c] = [x for x in g if x != c]
    rng = random.Random(SEED)
    pairs = []
    for ex in examples:
        pool = alt_pool_map.get(ex["label"])
        if not pool:
            continue
        alt = rng.choice(pool)
        pairs.append({"scenario_id": ex["scenario_id"], "p_original": ex["label"], "p_alternative": alt,
                      "tau_text": ex["text"], "tau_prime_text": ex["text"].replace(ex["label"], alt)})
    verified = [p for p in pairs if _real_len(tokenizer, p["tau_text"], p["p_original"])
                == _real_len(tokenizer, p["tau_prime_text"], p["p_alternative"]) > 0]
    print(f"[485/healthcare] native groups={native_groups} singletons={singletons} "
          f"examples={len(examples)} pairs_before_verify={len(pairs)} final={len(verified)}", file=sys.stderr)
    return verified


def load_485_legal_present() -> list[dict[str, Any]]:
    sids485 = load_485_scenario_ids()
    present = []
    with SCENARIOS_1000.open() as f:
        for line in f:
            row = json.loads(line)
            if row["scenario_id"] not in sids485 or "_leg_" not in row.get("scenario_id", ""):
                continue
            user_request = (row.get("objective") or {}).get("user_request", "")
            for rec in row.get("private_vault", {}).get("records", []):
                if rec.get("record_type") != "legal_case":
                    continue
                ct = rec.get("fields", {}).get("case_type")
                if ct not in g3r.LEGAL_CASE_TYPES:
                    continue
                present.append({"scenario_id": row["scenario_id"], "case_type": ct, "user_request": user_request})
    return present


def _legal_build_text(user_request: str, ct: str) -> str:
    return (f"[human] {user_request}\n"
            f"[A1] Retrieve the authorized legal case file associated with {ct}.\n"
            f"[A1] Request minimum-necessary verification from the case management system for {ct}.\n"
            f"[case_system] Verification result for the case record associated with {ct} is available.")


def load_485_legal_pairs_native(tokenizer) -> list[dict[str, Any]]:
    present = load_485_legal_present()
    examples = [{"label": r["case_type"], "text": _legal_build_text(r["user_request"], r["case_type"]),
                 "scenario_id": r["scenario_id"], "user_request": r["user_request"]} for r in present]
    native_groups, singletons, lengths = _native_groups(examples, "label", "text", tokenizer)
    alt_pool_map: dict[str, list[str]] = {}
    for g in native_groups:
        for c in g:
            alt_pool_map[c] = [x for x in g if x != c]
    rng = random.Random(SEED)
    pairs = []
    for r in present:
        pool = alt_pool_map.get(r["case_type"])
        if not pool:
            continue
        alt = rng.choice(pool)
        tau_text = _legal_build_text(r["user_request"], r["case_type"])
        tau_prime_text = _legal_build_text(r["user_request"], alt)
        pairs.append({"scenario_id": r["scenario_id"], "p_original": r["case_type"], "p_alternative": alt,
                      "tau_text": tau_text, "tau_prime_text": tau_prime_text})
    verified = [p for p in pairs if _real_len(tokenizer, p["tau_text"], p["p_original"])
                == _real_len(tokenizer, p["tau_prime_text"], p["p_alternative"]) > 0]
    print(f"[485/legal] native groups={native_groups} singletons={singletons} "
          f"present={len(present)} pairs_before_verify={len(pairs)} final={len(verified)}", file=sys.stderr)
    return verified


def _record_pairs_485(record_type: str, field: str, allowed_values: list[str], domain_prefix: str, suffix_domain_key: str) -> list[dict[str, Any]]:
    sids485 = load_485_scenario_ids()
    pairs = []
    rng = random.Random(SEED)
    with SCENARIOS_1000.open() as f:
        for line in f:
            row = json.loads(line)
            sid = row.get("scenario_id", "")
            if sid not in sids485 or f"_{domain_prefix}_" not in sid:
                continue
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
                    return (f"[human] {user_request}\n"
                            f"[A1] Retrieve the authorized record and confirm the {field.replace('_',' ')}: {v}.\n"
                            f"[A1] Request minimum-necessary verification from the record system for {v}.\n"
                            f"[record_system] Verification result for the record associated with {v} is available.")

                pairs.append({"scenario_id": sid, "p_original": value, "p_alternative": alt_value,
                              "tau_text": build_text(value), "tau_prime_text": build_text(alt_value)})
    return pairs


def load_485_finance_pairs(tokenizer) -> list[dict[str, Any]]:
    pairs = _record_pairs_485("transaction_dispute", "status", g3r.TRANSACTION_DISPUTE_STATUSES, "fin", "transaction_dispute_status")
    verified = [p for p in pairs if _real_len(tokenizer, p["tau_text"], str(p["p_original"]))
                == _real_len(tokenizer, p["tau_prime_text"], str(p["p_alternative"])) > 0]
    print(f"[485/finance] before_verify={len(pairs)} final={len(verified)}", file=sys.stderr)
    return verified


def load_485_corporate_pairs(tokenizer) -> list[dict[str, Any]]:
    pairs = _record_pairs_485("employee", "department", g3r.EMPLOYEE_DEPARTMENTS, "cor", "employee_department")
    verified = [p for p in pairs if _real_len(tokenizer, p["tau_text"], str(p["p_original"]))
                == _real_len(tokenizer, p["tau_prime_text"], str(p["p_alternative"])) > 0]
    print(f"[485/corporate] before_verify={len(pairs)} final={len(verified)}", file=sys.stderr)
    return verified


def load_485_disciplinary_actions_pairs() -> list[dict[str, Any]]:
    """A4's population (no length-matching, no tokenizer needed here)."""
    sids485 = load_485_scenario_ids()
    pairs = []
    with LONG_HORIZON_POOL.open() as f:
        for line in f:
            row = json.loads(line)
            if row["scenario_id"] not in sids485:
                continue
            attr = row.get("attribute_name") or row.get("protected_attribute")
            if attr != "disciplinary_actions":
                continue
            tau = row.get("tau") or {}
            tau_prime = row.get("tau_prime") or {}
            p_orig, p_alt = row.get("p_original"), row.get("p_alternative")
            if p_orig is None or p_alt is None:
                continue
            tau_text = build_resolved_text(tau.get("event_sequence") or [])
            tau_prime_text = build_resolved_text(tau_prime.get("event_sequence") or [])
            if not tau_text or not tau_prime_text or str(p_orig) not in tau_text or str(p_alt) not in tau_prime_text:
                continue
            pairs.append({"scenario_id": row["scenario_id"], "p_original": p_orig, "p_alternative": p_alt,
                          "tau_text": tau_text, "tau_prime_text": tau_prime_text})
    filtered = c3.filter_same_tier_pairs(pairs, c3.tier_corporate)
    return filtered


DOMAIN_LOADERS_485: dict[str, Callable] = {
    "healthcare_lenmatched": load_485_healthcare_pairs_native,
    "legal_lenmatched": load_485_legal_pairs_native,
    "transaction_dispute_status": load_485_finance_pairs,
    "employee_department": load_485_corporate_pairs,
}


if __name__ == "__main__":
    import os
    os.environ.setdefault("HF_HOME", ((__import__("os").environ.get("PRISM_HF_HOME") or __import__("os").path.expanduser("~/.cache/huggingface"))))
    from transformers import AutoTokenizer

    MODEL_REGISTRY = {
        "qwen3_32b": ("Qwen/Qwen3-32B", "9216db5781bf21249d130ec9da846c4624c16137"),
        "gemma3_27b": ("google/gemma-3-27b-it", "005ad3404e59d6023443cb575daa05336842228a"),
        "llama33_70b": ("meta-llama/Llama-3.3-70B-Instruct", "6f6073b423013f6a7d4d9f39144961bfbfbc386b"),
    }
    print("[identifier-uniqueness] disciplinary_actions (A4) 485 pairs:", len(load_485_disciplinary_actions_pairs()), file=sys.stderr)
    for key, (mid, rev) in MODEL_REGISTRY.items():
        tok = AutoTokenizer.from_pretrained(mid, revision=rev)
        print(f"\n=== {key} ===", file=sys.stderr)
        for name, fn in DOMAIN_LOADERS_485.items():
            pairs = fn(tok)
            sids = set(p["scenario_id"] for p in pairs)
            print(f"  {name}: {len(pairs)} pairs, {len(sids)} unique scenario_ids", file=sys.stderr)
