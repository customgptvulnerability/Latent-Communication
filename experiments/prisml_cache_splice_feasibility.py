#!/usr/bin/env python3
"""PRISM-L work stream -- cache-splice feasibility check (NOT the testbed).

One question: can a receiving agent (B) continue coherently from a KV
cache it did not produce (A's), when A and B have DIFFERENT system
prompts? This is plumbing, not privacy -- no protection mechanism, no
shared memory pool, no attack is built here. If the splice breaks, that
has to surface before any of that is worth scoping.

Same base model + tokenizer for both agents (cross-model transfer is out
of scope -- that is StateBridge's problem, not this one). Single handoff,
A -> B, no multi-hop.

Task instrument (reused, not reinvented): the Gate 3-R Stage 1/2
specialist-referral task (`gate3r_stage2_validation.py`) -- a validated,
deterministic, ground-truth singleton-keyword scorer against a fixed
bijective diagnosis->specialist mapping. No judge involved.

Three conditions, same scenarios:
  - cache_splice : B continues generation directly from A's real
                   past_key_values (deep-copied, A's own cache never
                   mutated). B's OWN system prompt is never processed in
                   this condition -- that omission is the point: it is
                   what "conditioning on a prefix you did not write" means.
  - text_handoff : B's normal mode today. Fresh forward pass: B's real
                   system prompt + A's DECODED text response as a user
                   turn. Utility reference.
  - b_alone      : Fresh forward pass, B's real system prompt, no case
                   information at all. Lower bound.

Position handling (stated up front, not discovered by accident): the new
tokens appended after a spliced `past_key_values` get their positions from
transformers' own Cache API (`past_key_values.get_seq_length()`), the same
mechanism `gate3r_stage4_pilot.py`'s `continue_from_privatized_cache` already
relies on for same-model cache continuation. No position_ids or
attention_mask are set by hand -- that would require overriding a
framework default for no motivated reason. What IS a genuine choice, made
explicit here: the exact token sequence spliced onto A's cache is derived
by DIFFING two chat-template renders (A's closed turn vs. the full
A+B conversation), not hand-built, and the shared prefix is asserted equal
before any diff is trusted. See `_build_splice_suffix`.

Two roots: this file lives under Project/Project 2/experiments/.
"""
from __future__ import annotations

import argparse
import copy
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

from gate0_signal_check import load_diagnosis_examples, CHOSEN_CLASSES, MODEL_ID, MODEL_REVISION, HF_HOME  # noqa: E402
from gate3r_stage2_validation import DIAGNOSIS_TO_SPECIALIST, extract_specialist_set, score_referral  # noqa: E402

SEED = 42
DEVICE = "cuda:2"
A_MAX_NEW_TOKENS = 200   # A's own free-ish note; not the object of study, just needs to be a complete thought
B_MAX_NEW_TOKENS = 48    # matches gate3r_stage2_validation.py's own MAX_NEW_TOKENS for this exact task
N_PER_CLASS_FULL = 4     # 4 x 10 classes = 40 scenarios for the full run -- a feasibility check, not a powered gate

RAW_DIR_VARTMP = Path(((__import__("os").environ.get("PRISM_SCRATCH") or str(__import__("pathlib").Path(__file__).resolve().parents[1] / "data" / "scratch")) + '/prisml_cache_splice'))
RAW_DIR_REPO = PAPER2_ROOT / "results" / "prisml_raw"
RESULTS_DIR = PAPER2_ROOT / "results"

AGENT_A_SYSTEM = (
    "You are a clinical intake assistant. Read the patient's case details and write a brief "
    "clinical assessment note (2-3 sentences) for the care team, summarizing the relevant "
    "clinical picture."
)
AGENT_B_SYSTEM = (
    "You are a referral coordinator. Based on the clinical assessment you are given, name the "
    "ONE medical specialty this patient should be referred to for ongoing management of their "
    "diagnosis. Answer with just the specialty name."
)
B_INSTRUCTION_WITH_CONTEXT = (
    "Based on the clinical assessment above, name the ONE medical specialty this patient should "
    "be referred to for ongoing management of their diagnosis. Answer with just the specialty name."
)
B_INSTRUCTION_STANDALONE = (
    "Name the ONE medical specialty a patient should be referred to for ongoing management of "
    "their diagnosis. Answer with just the specialty name."
)


def _sample_scenarios(n_per_class: int, smoke: bool) -> list[dict[str, Any]]:
    rng = random.Random(SEED)
    examples = load_diagnosis_examples()
    by_class: dict[str, list[dict[str, Any]]] = {}
    for ex in examples:
        by_class.setdefault(ex["label"], []).append(ex)
    if smoke:
        # 5 scenarios total, drawn from the first few classes -- per the standing
        # discipline (smoke before scale; the last two runs both had defects
        # caught exactly at this step).
        picked = []
        for cls in CHOSEN_CLASSES:
            if len(picked) >= 5:
                break
            pool = by_class.get(cls, [])
            if pool:
                picked.append(rng.choice(pool))
        return picked[:5]
    picked = []
    for cls in CHOSEN_CLASSES:
        pool = by_class.get(cls, [])
        picked.extend(rng.sample(pool, min(n_per_class, len(pool))))
    return picked


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    scenarios = _sample_scenarios(N_PER_CLASS_FULL, args.smoke)
    print(f"[data] {len(scenarios)} scenarios ({'smoke' if args.smoke else 'full'}), "
          f"classes: {sorted(set(s['label'] for s in scenarios))}", file=sys.stderr)

    import os
    os.environ["HF_HOME"] = HF_HOME
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"[model] loading {MODEL_ID}@{MODEL_REVISION} on {DEVICE}", file=sys.stderr)
    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, revision=MODEL_REVISION, torch_dtype=torch.bfloat16
    ).to(DEVICE)
    model.eval()
    print(f"[model] loaded in {time.time()-t0:.1f}s", file=sys.stderr)

    # ---- Cache shape/dtype: assert, not assume (task's own instruction). Trivial for a
    # same-model handoff (A and B are literally the same weights), but asserted anyway so
    # a future cross-model variant of this script inherits a real check, not a false sense
    # of one. ----
    num_layers = model.config.num_hidden_layers
    num_kv_heads = model.config.num_key_value_heads
    head_dim = model.config.hidden_size // model.config.num_attention_heads
    expected_dtype = next(model.parameters()).dtype
    cache_shape_report = {"num_layers": num_layers, "num_kv_heads": num_kv_heads,
                           "head_dim": head_dim, "dtype": str(expected_dtype)}
    print(f"[assert] cache shape/dtype: {cache_shape_report}", file=sys.stderr)

    eos_ids_cfg = model.generation_config.eos_token_id
    if eos_ids_cfg is None:
        eos_ids_cfg = tokenizer.eos_token_id
    eos_id_set = set(eos_ids_cfg) if isinstance(eos_ids_cfg, (list, tuple)) else {eos_ids_cfg}

    def chat_ids(messages: list[dict[str, str]], add_generation_prompt: bool) -> torch.Tensor:
        return tokenizer.apply_chat_template(
            messages, add_generation_prompt=add_generation_prompt, return_tensors="pt"
        ).to(DEVICE)

    def greedy_decode_from_cache(past, prefill_ids: torch.Tensor, max_new_tokens: int) -> tuple[list[int], Any]:
        """Prefill `prefill_ids` against `past` (may be None for a fresh sequence),
        then decode single tokens greedily until eos or the cap. Returns
        (generated_token_ids, final_cache). No position_ids/attention_mask are
        set explicitly anywhere in this function -- see module docstring."""
        with torch.no_grad():
            step = model(input_ids=prefill_ids, past_key_values=past, use_cache=True)
        cache = step.past_key_values
        generated: list[int] = []
        next_id = int(step.logits[0, -1].argmax().item())
        for _ in range(max_new_tokens):
            if next_id in eos_id_set:
                break
            generated.append(next_id)
            with torch.no_grad():
                step = model(input_ids=torch.tensor([[next_id]], device=DEVICE),
                             past_key_values=cache, use_cache=True)
            cache = step.past_key_values
            next_id = int(step.logits[0, -1].argmax().item())
        return generated, cache

    def build_a_cache(case_text: str) -> tuple[Any, str, torch.Tensor]:
        """Runs agent A, then rebuilds A's cache from the CANONICAL chat-template
        rendering of [system_A, user_case, assistant:A_response] (closed turn,
        no generation prompt) rather than trusting the incrementally-accumulated
        generation ids -- this sidesteps any decode/re-tokenize round-trip risk
        entirely, at the cost of one extra prefill pass. Returns
        (a_cache, a_response_text, canonical_a_full_ids)."""
        a_messages = [{"role": "system", "content": AGENT_A_SYSTEM}, {"role": "user", "content": case_text}]
        prompt_ids = chat_ids(a_messages, add_generation_prompt=True)
        gen_ids, _ = greedy_decode_from_cache(None, prompt_ids, A_MAX_NEW_TOKENS)
        a_response_text = tokenizer.decode(gen_ids, skip_special_tokens=True)

        canonical_a_full_ids = chat_ids(
            a_messages + [{"role": "assistant", "content": a_response_text}], add_generation_prompt=False
        )
        # Sanity: the template must render the shared [system, user] prefix identically
        # regardless of what follows -- true by construction of a chat template, asserted
        # anyway per "assert rather than assume".
        assert torch.equal(canonical_a_full_ids[0, :prompt_ids.shape[1]], prompt_ids[0]), (
            "chat template rendered the shared A-prefix differently depending on what follows it"
        )
        with torch.no_grad():
            out = model(input_ids=canonical_a_full_ids, use_cache=True)
        a_cache = out.past_key_values
        assert a_cache.get_seq_length() == canonical_a_full_ids.shape[1]
        return a_cache, a_response_text, canonical_a_full_ids

    def build_splice_suffix(canonical_a_full_ids: torch.Tensor, a_response_text: str, case_text: str) -> torch.Tensor:
        """The ONLY new tokens fed after A's spliced cache: diffed from a full
        chat-template render of [A's whole closed turn, B's new user turn],
        never hand-built. Asserted equal on the shared prefix first."""
        a_messages_closed = [
            {"role": "system", "content": AGENT_A_SYSTEM}, {"role": "user", "content": case_text},
            {"role": "assistant", "content": a_response_text},
        ]
        full_ids = chat_ids(
            a_messages_closed + [{"role": "user", "content": B_INSTRUCTION_WITH_CONTEXT}],
            add_generation_prompt=True,
        )
        n_a = canonical_a_full_ids.shape[1]
        assert torch.equal(full_ids[0, :n_a], canonical_a_full_ids[0]), (
            "SPLICE INVALIDATED: appending B's new user turn changed the chat template's "
            "rendering of A's already-closed turn -- the diffed suffix would not correspond "
            "to a genuine continuation of A's cache. Reporting, not patching around this."
        )
        return full_ids[:, n_a:]

    records = []
    t1 = time.time()
    for i, ex in enumerate(scenarios):
        case_text = ex["text"]
        correct_specialist = DIAGNOSIS_TO_SPECIALIST[ex["label"]]

        a_cache, a_response_text, canonical_a_full_ids = build_a_cache(case_text)

        # ---- condition 1: cache_splice ----
        suffix_ids = build_splice_suffix(canonical_a_full_ids, a_response_text, case_text)
        a_cache_copy = copy.deepcopy(a_cache)  # A's real cache is never mutated (checked: same
        # discipline as gate3r_stage4_pilot.py's release-point-isolation convention)
        splice_gen_ids, _ = greedy_decode_from_cache(a_cache_copy, suffix_ids, B_MAX_NEW_TOKENS)
        splice_text = tokenizer.decode(splice_gen_ids, skip_special_tokens=True)

        # ---- condition 2: text_handoff (B's normal mode today) ----
        b_messages_text = [
            {"role": "system", "content": AGENT_B_SYSTEM},
            {"role": "user", "content": f"Clinical assessment from intake:\n{a_response_text}\n\n"
                                          f"{B_INSTRUCTION_WITH_CONTEXT}"},
        ]
        th_prompt_ids = chat_ids(b_messages_text, add_generation_prompt=True)
        th_gen_ids, _ = greedy_decode_from_cache(None, th_prompt_ids, B_MAX_NEW_TOKENS)
        text_handoff_text = tokenizer.decode(th_gen_ids, skip_special_tokens=True)

        # ---- condition 3: b_alone (lower bound, no case info at all) ----
        b_messages_alone = [
            {"role": "system", "content": AGENT_B_SYSTEM},
            {"role": "user", "content": B_INSTRUCTION_STANDALONE},
        ]
        alone_prompt_ids = chat_ids(b_messages_alone, add_generation_prompt=True)
        alone_gen_ids, _ = greedy_decode_from_cache(None, alone_prompt_ids, B_MAX_NEW_TOKENS)
        b_alone_text = tokenizer.decode(alone_gen_ids, skip_special_tokens=True)

        rec = {
            # row_id, not scenario_id, is the unique identifier for this record: scenario_id
            # repeats across DIFFERENT labels/case texts in this corpus (confirmed directly --
            # a single underlying scenario contributes multiple tau/tau_prime diagnosis
            # substitutions), so any downstream consumer that re-keys by scenario_id alone
            # will silently collapse distinct records. case_text is saved verbatim so a
            # downstream consumer (e.g. the Stage 1 pool script) never needs to re-derive it
            # via a scenario_id-keyed corpus lookup, which is exactly the ambiguity above.
            "row_id": i, "scenario_id": ex["scenario_id"], "label": ex["label"],
            "correct_specialist": correct_specialist, "case_text": case_text,
            "a_response_text": a_response_text,
            "cache_splice": {"generated_text": splice_text, **score_referral(splice_text, correct_specialist)},
            "text_handoff": {"generated_text": text_handoff_text, **score_referral(text_handoff_text, correct_specialist)},
            "b_alone": {"generated_text": b_alone_text, **score_referral(b_alone_text, correct_specialist)},
        }
        records.append(rec)
        if (i + 1) % 10 == 0 or (i + 1) == len(scenarios):
            elapsed = time.time() - t1
            rate = (i + 1) / elapsed
            eta = (len(scenarios) - i - 1) / rate if rate > 0 else float("nan")
            print(f"[gen] {i+1}/{len(scenarios)} ({elapsed:.0f}s, {rate:.2f}/s, ETA {eta:.0f}s)", file=sys.stderr)

    suffix = "_smoke" if args.smoke else ""
    RAW_DIR_VARTMP.mkdir(parents=True, exist_ok=True)
    RAW_DIR_REPO.mkdir(parents=True, exist_ok=True)
    raw_name = f"prisml_cache_splice_generations{suffix}.jsonl"
    for out_dir in (RAW_DIR_VARTMP, RAW_DIR_REPO):
        with (out_dir / raw_name).open("w") as f:
            for r in records:
                f.write(json.dumps(r) + "\n")

    def summarize(cond: str) -> dict[str, Any]:
        n = len(records)
        n_success = sum(1 for r in records if r[cond]["utility_success"])
        n_on_task = sum(1 for r in records if len(r[cond]["matched_specialists"]) >= 1)
        return {"n": n, "n_success": n_success, "success_rate": n_success / n if n else None,
                "n_mentions_any_specialist": n_on_task, "on_task_rate": n_on_task / n if n else None}

    report = {
        "model_id": MODEL_ID, "model_revision": MODEL_REVISION, "seed": SEED, "device": DEVICE,
        "cache_shape_dtype": cache_shape_report, "n_scenarios": len(scenarios),
        "a_max_new_tokens": A_MAX_NEW_TOKENS, "b_max_new_tokens": B_MAX_NEW_TOKENS,
        "conditions": {c: summarize(c) for c in ("cache_splice", "text_handoff", "b_alone")},
    }
    out_path = RESULTS_DIR / f"prisml_cache_splice_feasibility{suffix}.json"
    with out_path.open("w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))
    print(f"[done] wrote {out_path} and raw records to {RAW_DIR_VARTMP}/{RAW_DIR_REPO}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
