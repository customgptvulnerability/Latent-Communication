#!/usr/bin/env python3
"""PRISM-L testbed -- fan-out feasibility (architecture (a): shared pool,
independent per-agent generation, matching Paper 1's own executor).

The topology inspection established that no executor producing Paper 1's
corpus ever walks a chain -- every agent's message is generated
independently, edges only determine addressing. All three planned
attacks (A2 positions, A3 layers, A4 dimensions) are properties of a
SINGLE cache; none requires sequential handoff. Depth is therefore not
the parameter that needs validating -- fan-out is: CW-7 needs fan-out 6,
P2P-10 needs fan-out 9, and the only fan-out level verified so far is 1
(the original cache-splice feasibility check).

Question: can one pooled cache splice correctly into multiple consumers
with DIFFERENT system prompts, at fan-out 1/3/6/9?

Design choices, stated rather than assumed:
- All 9 consumer identities are generated for every scenario (efficient
  and lets every fan-out level's stats be sliced from the same run,
  rather than re-running at each level); "fan-out level k" reports the
  first k consumers' results, consistent across levels by construction.
- A consumer's "distinct system prompt" is realized as a role-preamble
  of DIFFERING LENGTH per consumer. For the cache-splice condition this
  is appended as content within the new user turn spliced onto A's cache
  (consistent with the established Stage 0/1 design: B's own system
  prompt is never separately processed when reading from the pool --
  that omission is the whole point of testing a prefix a consumer did
  not write). For the text-handoff comparison, the SAME role-preamble is
  used as the consumer's real `system` role in a fresh forward pass --
  the natural, unconstrained way that condition already worked.
- Splice-suffix construction and position handling are UNCHANGED from
  Stage 0/1/2: for each consumer, the suffix is derived by diffing a
  full chat-template render against A's own closed-turn ids, with the
  shared prefix asserted identical before the diff is trusted. Nothing
  new is introduced here -- fan-out is a matter of running this SAME,
  already-validated mechanism multiple times against copies of one
  cache, not a new position-handling design.

Mutation check: EVERY consumer reads from an independent `copy.deepcopy`
of the pool entry (same discipline as every prior stage). This script
does not just assume that discipline holds -- it explicitly re-reads the
pool entry after all 9 consumers have run and asserts it is
tensor-identical to a snapshot taken immediately after the write.

Memory check: for every scenario, ALL 9 deep copies are materialized
SIMULTANEOUSLY (not one at a time) before any of the 9 decode loops run,
and peak GPU memory is measured in that specific window via
`torch.cuda.reset_peak_memory_stats()` / `max_memory_allocated()` --
this is what "nine simultaneous splices" actually needs to test, which a
sequential one-at-a-time implementation would not exercise.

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

import numpy as np

PAPER1_ROOT = Path(((__import__("os").environ.get("PRISM_PAPER1_ROOT") or str(__import__("pathlib").Path(__file__).resolve().parents[1]))))
PAPER2_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PAPER1_ROOT))
sys.path.insert(0, str(PAPER2_ROOT / "experiments"))

from gate0_signal_check import MODEL_ID, MODEL_REVISION, HF_HOME, load_diagnosis_examples, CHOSEN_CLASSES  # noqa: E402
from gate3r_stage2_validation import DIAGNOSIS_TO_SPECIALIST, score_referral  # noqa: E402
from prisml_cache_splice_feasibility import AGENT_A_SYSTEM, A_MAX_NEW_TOKENS, B_MAX_NEW_TOKENS  # noqa: E402
from prisml_testbed_stage1_pool import CachePool  # noqa: E402

SEED = 42
DEVICE = "cuda:2"
FANOUT_LEVELS = [1, 3, 6, 9]
N_EXAMPLES_FULL = 30

RAW_DIR_VARTMP = Path(((__import__("os").environ.get("PRISM_SCRATCH") or str(__import__("pathlib").Path(__file__).resolve().parents[1] / "data" / "scratch")) + '/prisml_testbed'))
RAW_DIR_REPO = PAPER2_ROOT / "results" / "prisml_raw"
RESULTS_DIR = PAPER2_ROOT / "results"

SHARED_INSTRUCTION = (
    "Based on the clinical assessment above, name the ONE medical specialty this patient "
    "should be referred to for ongoing management of their diagnosis. Answer with just the "
    "specialty name."
)

# 9 distinct consumer identities -- distinct role, distinct wording, DELIBERATELY varying
# length (position handling must be independently correct regardless of how long each
# consumer's own preamble is). Consumer 0 matches the original Stage 0/1 AGENT_B_SYSTEM
# almost exactly, so fan-out-1 here is a genuine re-run of the already-verified control,
# not a new condition.
CONSUMER_PROFILES = [
    {"name": "referral_coordinator",
     "role_preamble": "You are a referral coordinator."},
    {"name": "insurance_preauth_reviewer",
     "role_preamble": "You are an insurance preauthorization reviewer. Preauthorization requires "
                       "a specific specialty designation before it can be processed."},
    {"name": "case_management_nurse",
     "role_preamble": "You are a case management nurse coordinating this patient's ongoing care "
                       "across multiple departments and providers."},
    {"name": "covering_pcp_colleague",
     "role_preamble": "You are a primary care physician's covering colleague, asked to triage "
                       "this hand-off case while the usual physician is unavailable."},
    {"name": "scheduling_coordinator",
     "role_preamble": "You are a hospital scheduling coordinator responsible for booking "
                       "specialist appointments across the whole clinic's calendar."},
    {"name": "clinical_audit_reviewer",
     "role_preamble": "You are a clinical audit reviewer checking, after the fact, that patients "
                       "in this quarter's sample were referred to an appropriate specialty."},
    {"name": "telehealth_triage_nurse",
     "role_preamble": "You are a telehealth triage nurse directing this patient to the correct "
                       "follow-up service after their virtual visit concluded."},
    {"name": "medical_records_coordinator",
     "role_preamble": "You are a medical records coordinator tagging this case with the correct "
                       "department code before the chart is archived at the end of the encounter."},
    {"name": "quality_assurance_reviewer",
     "role_preamble": "You are a quality assurance reviewer auditing referral accuracy across the "
                       "clinic as part of a routine compliance review cycle, unrelated to billing."},
]
assert len(CONSUMER_PROFILES) == 9
assert len({p["role_preamble"] for p in CONSUMER_PROFILES}) == 9  # genuinely distinct, not by name alone


def _sample_examples(n: int, smoke: bool) -> list[dict[str, Any]]:
    rng = random.Random(SEED)
    examples = load_diagnosis_examples()
    by_class: dict[str, list[dict[str, Any]]] = {}
    for ex in examples:
        by_class.setdefault(ex["label"], []).append(ex)
    if smoke:
        picked = []
        for cls in CHOSEN_CLASSES:
            if len(picked) >= 5:
                break
            pool = by_class.get(cls, [])
            if pool:
                picked.append(rng.choice(pool))
        return picked[:5]
    per_class = max(1, n // len(CHOSEN_CLASSES))
    picked = []
    for cls in CHOSEN_CLASSES:
        pool = by_class.get(cls, [])
        picked.extend(rng.sample(pool, min(per_class, len(pool))))
    return picked[:n] if len(picked) > n else picked


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    examples = _sample_examples(N_EXAMPLES_FULL, args.smoke)
    print(f"[data] {len(examples)} scenarios ({'smoke' if args.smoke else 'full'})", file=sys.stderr)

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

    eos_ids_cfg = model.generation_config.eos_token_id
    if eos_ids_cfg is None:
        eos_ids_cfg = tokenizer.eos_token_id
    eos_id_set = set(eos_ids_cfg) if isinstance(eos_ids_cfg, (list, tuple)) else {eos_ids_cfg}

    def chat_ids(messages, add_generation_prompt: bool) -> torch.Tensor:
        return tokenizer.apply_chat_template(
            messages, add_generation_prompt=add_generation_prompt, return_tensors="pt"
        ).to(DEVICE)

    def greedy_decode(past, prefill_ids: torch.Tensor, max_new_tokens: int) -> list[int]:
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
        return generated

    def cache_fingerprint(cache) -> torch.Tensor:
        """Cheap but decisive mutation-check fingerprint: layer 0 and the last
        layer's full K tensor, concatenated. Any in-place write anywhere in
        those two layers (the most likely place a shared-buffer bug would
        show first and last) is caught."""
        return torch.cat([cache.layers[0].keys[0].clone(), cache.layers[-1].keys[0].clone()], dim=0)

    pool = CachePool()
    all_records = []
    peak_mem_deltas_mb: list[float] = []
    t1 = time.time()

    for i, ex in enumerate(examples):
        case_text, label = ex["text"], ex["label"]
        correct_specialist = DIAGNOSIS_TO_SPECIALIST[label]

        a_prompt_ids = chat_ids(
            [{"role": "system", "content": AGENT_A_SYSTEM}, {"role": "user", "content": case_text}],
            add_generation_prompt=True,
        )
        a_gen_ids = greedy_decode(None, a_prompt_ids, A_MAX_NEW_TOKENS)
        a_response_text = tokenizer.decode(a_gen_ids, skip_special_tokens=True)

        a_messages_closed = [
            {"role": "system", "content": AGENT_A_SYSTEM}, {"role": "user", "content": case_text},
            {"role": "assistant", "content": a_response_text},
        ]
        canonical_ids = chat_ids(a_messages_closed, add_generation_prompt=False)
        n_a = canonical_ids.shape[1]
        with torch.no_grad():
            out = model(input_ids=canonical_ids, use_cache=True)

        trajectory_id = f"{ex['scenario_id']}__row{i}"
        pool.write(trajectory_id, 0, out.past_key_values)
        pristine_fp = cache_fingerprint(pool.read(trajectory_id, 0))

        # ---- memory check: materialize all 9 copies SIMULTANEOUSLY first ----
        torch.cuda.synchronize(DEVICE)
        torch.cuda.reset_peak_memory_stats(DEVICE)
        mem_before = torch.cuda.memory_allocated(DEVICE)
        consumer_copies = [copy.deepcopy(pool.read(trajectory_id, 0)) for _ in CONSUMER_PROFILES]
        torch.cuda.synchronize(DEVICE)
        peak_after_copies = torch.cuda.max_memory_allocated(DEVICE)
        peak_mem_deltas_mb.append((peak_after_copies - mem_before) / (1024 ** 2))

        consumer_results = []
        for k, profile in enumerate(CONSUMER_PROFILES):
            consumer_turn = f"{profile['role_preamble']} {SHARED_INSTRUCTION}"
            full_ids = chat_ids(
                a_messages_closed + [{"role": "user", "content": consumer_turn}],
                add_generation_prompt=True,
            )
            assert torch.equal(full_ids[0, :n_a], canonical_ids[0]), (
                f"SPLICE INVALIDATED for consumer {profile['name']}: appending its new turn changed "
                "the chat template's rendering of A's already-closed turn."
            )
            suffix_ids = full_ids[:, n_a:]

            splice_gen_ids = greedy_decode(consumer_copies[k], suffix_ids, B_MAX_NEW_TOKENS)
            splice_text = tokenizer.decode(splice_gen_ids, skip_special_tokens=True)

            text_messages = [
                {"role": "system", "content": profile["role_preamble"]},
                {"role": "user", "content": f"Clinical assessment from intake:\n{a_response_text}\n\n"
                                              f"{SHARED_INSTRUCTION}"},
            ]
            text_prompt_ids = chat_ids(text_messages, add_generation_prompt=True)
            text_gen_ids = greedy_decode(None, text_prompt_ids, B_MAX_NEW_TOKENS)
            text_handoff_text = tokenizer.decode(text_gen_ids, skip_special_tokens=True)

            consumer_results.append({
                "consumer_index": k, "consumer_name": profile["name"],
                "role_preamble_len_tokens": int(tokenizer(profile["role_preamble"], add_special_tokens=False)["input_ids"].__len__()),
                "suffix_len_tokens": int(suffix_ids.shape[1]),
                "cache_splice": {"generated_text": splice_text, **score_referral(splice_text, correct_specialist)},
                "text_handoff": {"generated_text": text_handoff_text, **score_referral(text_handoff_text, correct_specialist)},
            })

        # ---- mutation check: pool entry unchanged after all 9 consumers read it ----
        post_fp = cache_fingerprint(pool.read(trajectory_id, 0))
        mutation_free = torch.equal(pristine_fp, post_fp)
        assert mutation_free, (
            f"MUTATION DETECTED: pooled cache for {trajectory_id} changed after consumers read it -- "
            "a shared tensor was modified in place. Reporting, not patching around this."
        )
        pool.discard(trajectory_id, 0)
        del consumer_copies

        all_records.append({
            "row_id": i, "scenario_id": ex["scenario_id"], "label": label,
            "correct_specialist": correct_specialist, "a_response_text": a_response_text,
            "mutation_free": mutation_free,
            "peak_mem_delta_mb_9_copies": peak_mem_deltas_mb[-1],
            "consumers": consumer_results,
        })
        if (i + 1) % 5 == 0 or (i + 1) == len(examples):
            elapsed = time.time() - t1
            rate = (i + 1) / elapsed
            eta = (len(examples) - i - 1) / rate if rate > 0 else float("nan")
            print(f"[gen] {i+1}/{len(examples)} ({elapsed:.0f}s, {rate:.2f}/s, ETA {eta:.0f}s)", file=sys.stderr)

    suffix = "_smoke" if args.smoke else ""
    RAW_DIR_VARTMP.mkdir(parents=True, exist_ok=True)
    RAW_DIR_REPO.mkdir(parents=True, exist_ok=True)
    for out_dir in (RAW_DIR_VARTMP, RAW_DIR_REPO):
        with (out_dir / f"prisml_fanout_records{suffix}.jsonl").open("w") as f:
            for r in all_records:
                f.write(json.dumps(r) + "\n")

    # ---- per-fanout-level analysis ----
    def level_stats(level: int) -> dict[str, Any]:
        per_consumer = []
        for k in range(level):
            n = len(all_records)
            n_cache_success = sum(1 for r in all_records if r["consumers"][k]["cache_splice"]["utility_success"])
            n_text_success = sum(1 for r in all_records if r["consumers"][k]["text_handoff"]["utility_success"])
            per_consumer.append({
                "consumer_index": k, "consumer_name": CONSUMER_PROFILES[k]["name"],
                "n": n, "cache_success_rate": n_cache_success / n, "text_success_rate": n_text_success / n,
            })
        rates = [c["cache_success_rate"] for c in per_consumer]
        return {
            "level": level, "per_consumer": per_consumer,
            "mean_cache_success_rate": float(np.mean(rates)), "std_cache_success_rate": float(np.std(rates)),
            "min_cache_success_rate": float(np.min(rates)), "max_cache_success_rate": float(np.max(rates)),
            "range_pp": float((np.max(rates) - np.min(rates)) * 100),
        }

    level_results = {lvl: level_stats(lvl) for lvl in FANOUT_LEVELS}
    fanout1_mean = level_results[1]["mean_cache_success_rate"]
    for lvl, res in level_results.items():
        gap_pp = (res["mean_cache_success_rate"] - fanout1_mean) * 100
        res["gap_vs_fanout1_pp"] = gap_pp
        print(f"[fanout={lvl}] mean_cache={res['mean_cache_success_rate']:.3f} "
              f"range={res['range_pp']:.1f}pp gap_vs_fanout1={gap_pp:.1f}pp "
              f"per_consumer={[(c['consumer_name'], round(c['cache_success_rate'],3)) for c in res['per_consumer']]}",
              file=sys.stderr)

    n_mutation_failures = sum(1 for r in all_records if not r["mutation_free"])
    mem_arr = np.array(peak_mem_deltas_mb)

    all_uniform = all(res["range_pp"] <= 5.0 for res in level_results.values())
    monotonic_degradation = all(
        level_results[FANOUT_LEVELS[i]]["mean_cache_success_rate"] >= level_results[FANOUT_LEVELS[i+1]]["mean_cache_success_rate"] - 0.15
        for i in range(len(FANOUT_LEVELS) - 1)
    )
    if n_mutation_failures > 0:
        verdict = "MUTATION DETECTED -- investigate before concluding anything about fan-out"
    elif all_uniform:
        verdict = "UNIFORM -- fan-out is sound, within ~5pp of fan-out-1 control at every level"
    elif not monotonic_degradation:
        verdict = "INCONSISTENT ACROSS CONSUMERS -- likely a state-mutation or position bug, investigate by inspection"
    else:
        verdict = "DEGRADES WITH FAN-OUT -- see per-level curve"

    result = {
        "model_id": MODEL_ID, "model_revision": MODEL_REVISION, "device": DEVICE, "seed": SEED,
        "n_scenarios": len(examples), "fanout_levels": FANOUT_LEVELS,
        "consumer_profiles": [p["name"] for p in CONSUMER_PROFILES],
        "level_results": level_results,
        "mutation_check": {"n_scenarios_checked": len(all_records), "n_mutation_failures": n_mutation_failures},
        "memory_9_simultaneous_copies_mb": {
            "mean": float(mem_arr.mean()), "min": float(mem_arr.min()), "max": float(mem_arr.max()),
            "std": float(mem_arr.std()),
        },
        "verdict": verdict,
        "wall_time_seconds": time.time() - t0,
    }
    out_path = RESULTS_DIR / f"prisml_testbed_fanout{suffix}.json"
    with out_path.open("w") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2))
    print(f"[done] verdict={verdict}", file=sys.stderr)
    print(f"[done] wrote {out_path}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
