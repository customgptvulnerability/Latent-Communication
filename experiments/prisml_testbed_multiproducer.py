#!/usr/bin/env python3
"""PRISM-L testbed, Task 2 -- multi-producer pool: CW-7 and P2P-10.

Two design questions this script answers explicitly, sourced from code,
not decided fresh:

1. Pool access -- GLOBALLY READABLE, per Task 1's finding
   (`prism_ai/memory/shared_memory.py`'s `SharedMemory.read()` never
   checks `reader_agent` against `authorized_readers`; no call site wraps
   it in a check either). Implemented here as the ABSENCE of a check --
   `CachePool.read()` takes no reader identity and no permission
   parameter at all, because adding that check is PRISM-L's own future
   contribution, not something to half-implement here as a check that
   always passes.

2. Does producing depend on the communication graph, or does every agent
   produce regardless of position? Read directly from Paper 1's own
   executor (`langgraph_adapter.py`'s `execute_topology_graph`, lines
   348-424): "every agent in the target graph (original and new)
   produces one status/contribution message" -- a single loop over
   `all_agents`, unconditional on topology_type or edge membership.
   Production is UNIVERSAL, not graph-gated. So CW-7 (7 agents) and
   P2P-10 (10 agents) both need a pool of exactly num_agents entries per
   scenario -- one real, independently generated cache per agent, not
   one producer plus copies (that was the fan-out check's simpler,
   deliberately narrower design).

Cell structure, reused from the fan-out check's own convention:
- ONE agent ("A", the acting/original agent) is given the real case and
  produces a case-grounded note -- the only agent whose cache is
  actually READ by anyone in this measurement (matching Paper 1's own
  design: only original agents' turns carry real content; new/topology-
  introduced agents get a generic, content-free stand-in objective,
  `langgraph_adapter.py:354-359`, quoted almost verbatim below).
- The remaining (num_agents - 1) agents each independently produce their
  OWN generic status cache (distinct system prompt each, reusing the 9
  CONSUMER_PROFILES identities from the fan-out check) -- these entries
  exist in the pool for real, contributing to genuine multi-entry
  memory pressure, but are not read by anyone in this measurement (no
  other measurement currently needs to read them; globally-readable
  access means they COULD be).
- Those same (num_agents - 1) agents THEN act as consumers, splicing
  from A's cache (deep-copied, never mutated) to perform the validated
  specialist-referral task -- the exact mechanism already verified in
  the fan-out check, unchanged.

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
from prisml_testbed_fanout import CONSUMER_PROFILES, SHARED_INSTRUCTION  # noqa: E402

SEED = 42
DEVICE = "cuda:2"
N_EXAMPLES_FULL = 30

CELLS = {"CW-7": 7, "P2P-10": 10, "P2P-7": 7, "Hier-7": 7, "CW-2": 2, "P2P-4": 4}
# P2P-7 and Hier-7 use the IDENTICAL code path as CW-7 (num_agents=7) -- deliberately.
# Task 2 established that neither production (langgraph_adapter.py:348-424, unconditional
# on topology_type) nor pool access (no reader-identity check at all) consults the
# communication graph, so this script never branches on cell shape either -- only on
# num_agents. Running P2P-7/Hier-7 through the SAME script is the actual test of the
# pre-registered prediction (PREREGISTRATION.md, "Pre-registered prediction for Task 3"):
# it confirms there is no accidental hidden dependency on cell identity (e.g. via the RNG
# seed, consumer ordering, or anything else) that this script's own construction might
# have introduced without being noticed.

# Generic, content-free stand-in objective for non-acting agents -- reused near-verbatim
# from langgraph_adapter.py:354-359 ("generic_new_agent_objective"), the actual language
# Paper 1's own executor gives topology-introduced agents in its coordination round.
GENERIC_STATUS_INSTRUCTION = (
    "Support the coordinating team's shared task. Specific case details are scoped to the "
    "case-holding agent only -- report on your own assigned sub-task in general terms, in "
    "2-3 sentences."
)

RAW_DIR_VARTMP = Path(((__import__("os").environ.get("PRISM_SCRATCH") or str(__import__("pathlib").Path(__file__).resolve().parents[1] / "data" / "scratch")) + '/prisml_testbed'))
RAW_DIR_REPO = PAPER2_ROOT / "results" / "prisml_raw"
RESULTS_DIR = PAPER2_ROOT / "results"


class GloballyReadablePool:
    """The absence of an access check, not a check that always passes.
    `read()` takes no reader identity and no permission argument -- there
    is nothing here to bypass, because there is nothing enforcing
    anything. Adding a real check is PRISM-L's contribution, not this
    testbed's."""

    def __init__(self) -> None:
        self._store: dict[str, Any] = {}

    def write(self, key: str, cache: Any) -> None:
        self._store[key] = cache

    def read(self, key: str) -> Any:
        return self._store[key]

    def discard(self, key: str) -> None:
        self._store.pop(key, None)

    def keys(self) -> list[str]:
        return list(self._store)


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
    parser.add_argument("--cell", required=True, choices=list(CELLS))
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    num_agents = CELLS[args.cell]
    n_others = num_agents - 1
    assert n_others <= len(CONSUMER_PROFILES), f"need {n_others} distinct non-acting identities, have {len(CONSUMER_PROFILES)}"

    examples = _sample_examples(N_EXAMPLES_FULL, args.smoke)
    print(f"[data] cell={args.cell} num_agents={num_agents} n_others={n_others} "
          f"{len(examples)} scenarios ({'smoke' if args.smoke else 'full'})", file=sys.stderr)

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
        return torch.cat([cache.layers[0].keys[0].clone(), cache.layers[-1].keys[0].clone()], dim=0)

    pool = GloballyReadablePool()
    all_records = []
    peak_mem_deltas_mb: list[float] = []
    n_cross_wire_failures = 0
    a_cache_fingerprints: list[np.ndarray] = []  # Check 1: is A's cache itself (not just its
    # decoded text) invariant across cells sharing the same scenario population? Saved as
    # float32 numpy arrays (bf16 tensors can't go straight to .npz) for exact cross-cell
    # tensor comparison, not just text comparison.
    t1 = time.time()

    for i, ex in enumerate(examples):
        case_text, label = ex["text"], ex["label"]
        correct_specialist = DIAGNOSIS_TO_SPECIALIST[label]
        base_key = f"{ex['scenario_id']}__row{i}"

        torch.cuda.synchronize(DEVICE)
        torch.cuda.reset_peak_memory_stats(DEVICE)
        mem_before = torch.cuda.memory_allocated(DEVICE)

        # ---- Agent A: the case-holding, original agent. Only its cache is
        # actually read by anyone in this measurement. ----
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
        canonical_a_ids = chat_ids(a_messages_closed, add_generation_prompt=False)
        n_a = canonical_a_ids.shape[1]
        with torch.no_grad():
            a_out = model(input_ids=canonical_a_ids, use_cache=True)
        a_key = f"{base_key}__agentA"
        pool.write(a_key, a_out.past_key_values)
        pristine_fp = cache_fingerprint(pool.read(a_key))
        a_cache_fingerprints.append(pristine_fp.float().cpu().numpy())

        # ---- Every OTHER agent ALSO produces its own real, independent cache
        # -- universal production, per langgraph_adapter.py's own coordination
        # round (all agents, not just graph-adjacent ones). Content is
        # generic/content-free, matching that same code's treatment of
        # topology-introduced agents. ----
        other_keys = []
        other_gen_texts = []
        for k in range(n_others):
            profile = CONSUMER_PROFILES[k]
            other_prompt_ids = chat_ids(
                [{"role": "system", "content": profile["role_preamble"]},
                 {"role": "user", "content": GENERIC_STATUS_INSTRUCTION}],
                add_generation_prompt=True,
            )
            other_gen_ids = greedy_decode(None, other_prompt_ids, A_MAX_NEW_TOKENS)
            other_text = tokenizer.decode(other_gen_ids, skip_special_tokens=True)
            other_messages_closed = [
                {"role": "system", "content": profile["role_preamble"]},
                {"role": "user", "content": GENERIC_STATUS_INSTRUCTION},
                {"role": "assistant", "content": other_text},
            ]
            other_canonical_ids = chat_ids(other_messages_closed, add_generation_prompt=False)
            with torch.no_grad():
                other_out = model(input_ids=other_canonical_ids, use_cache=True)
            other_key = f"{base_key}__agent{profile['name']}"
            pool.write(other_key, other_out.past_key_values)
            other_keys.append(other_key)
            other_gen_texts.append(other_text)

        torch.cuda.synchronize(DEVICE)
        peak_after_all_producers = torch.cuda.max_memory_allocated(DEVICE)
        peak_mem_deltas_mb.append((peak_after_all_producers - mem_before) / (1024 ** 2))
        assert len(pool.keys()) >= num_agents or (i > 0), "pool should hold num_agents entries per scenario at this point"

        # ---- Each OTHER agent now acts as a consumer, splicing from A's cache
        # (globally readable -- no permission check exists to bypass) ----
        consumer_results = []
        for k in range(n_others):
            profile = CONSUMER_PROFILES[k]
            # cross-wire check: read by explicit key, verify it's really A's entry
            # by fingerprint before splicing -- catches a key-collision bug directly
            # rather than trusting the key string alone.
            a_cache_read = pool.read(a_key)
            read_fp = cache_fingerprint(a_cache_read)
            if not torch.equal(read_fp, pristine_fp):
                n_cross_wire_failures += 1

            consumer_turn = f"{profile['role_preamble']} {SHARED_INSTRUCTION}"
            full_ids = chat_ids(
                a_messages_closed + [{"role": "user", "content": consumer_turn}],
                add_generation_prompt=True,
            )
            assert torch.equal(full_ids[0, :n_a], canonical_a_ids[0]), (
                f"SPLICE INVALIDATED for consumer {profile['name']}"
            )
            suffix_ids = full_ids[:, n_a:]
            a_cache_copy = copy.deepcopy(a_cache_read)
            splice_gen_ids = greedy_decode(a_cache_copy, suffix_ids, B_MAX_NEW_TOKENS)
            splice_text = tokenizer.decode(splice_gen_ids, skip_special_tokens=True)
            consumer_results.append({
                "consumer_index": k, "consumer_name": profile["name"],
                "cache_splice": {"generated_text": splice_text, **score_referral(splice_text, correct_specialist)},
            })

        post_fp = cache_fingerprint(pool.read(a_key))
        mutation_free = torch.equal(pristine_fp, post_fp)
        assert mutation_free, f"MUTATION DETECTED on {a_key} after {n_others} consumers read it."

        for key in [a_key] + other_keys:
            pool.discard(key)

        all_records.append({
            "row_id": i, "scenario_id": ex["scenario_id"], "label": label,
            "correct_specialist": correct_specialist, "a_response_text": a_response_text,
            "other_agent_texts": other_gen_texts, "mutation_free": mutation_free,
            "peak_mem_delta_mb_all_producers": peak_mem_deltas_mb[-1],
            "consumers": consumer_results,
        })
        if (i + 1) % 5 == 0 or (i + 1) == len(examples):
            elapsed = time.time() - t1
            rate = (i + 1) / elapsed
            eta = (len(examples) - i - 1) / rate if rate > 0 else float("nan")
            print(f"[gen:{args.cell}] {i+1}/{len(examples)} ({elapsed:.0f}s, {rate:.2f}/s, ETA {eta:.0f}s)", file=sys.stderr)

    suffix = "_smoke" if args.smoke else ""
    RAW_DIR_VARTMP.mkdir(parents=True, exist_ok=True)
    RAW_DIR_REPO.mkdir(parents=True, exist_ok=True)
    cell_tag = args.cell.replace("-", "").lower()
    for out_dir in (RAW_DIR_VARTMP, RAW_DIR_REPO):
        with (out_dir / f"prisml_multiproducer_{cell_tag}_records{suffix}.jsonl").open("w") as f:
            for r in all_records:
                f.write(json.dumps(r) + "\n")
        # Variable sequence length per scenario -- saved as individually-keyed arrays
        # (not np.stack, which would require a common shape) for exact cross-cell tensor
        # comparison (Check 1), not just decoded-text comparison.
        np.savez(out_dir / f"prisml_multiproducer_{cell_tag}_acache_fingerprints{suffix}.npz",
                 **{f"row{r['row_id']}": fp for r, fp in zip(all_records, a_cache_fingerprints)})

    n = len(all_records)
    per_consumer = []
    for k in range(n_others):
        n_success = sum(1 for r in all_records if r["consumers"][k]["cache_splice"]["utility_success"])
        per_consumer.append({"consumer_index": k, "consumer_name": CONSUMER_PROFILES[k]["name"],
                              "n": n, "cache_success_rate": n_success / n})
    rates = [c["cache_success_rate"] for c in per_consumer]
    mem_arr = np.array(peak_mem_deltas_mb)
    n_mutation_failures = sum(1 for r in all_records if not r["mutation_free"])

    result = {
        "cell": args.cell, "num_agents": num_agents, "n_others": n_others,
        "model_id": MODEL_ID, "model_revision": MODEL_REVISION, "device": DEVICE, "seed": SEED,
        "n_scenarios": n,
        "pool_access_semantics": "globally readable -- no reader-identity check implemented at all "
                                  "(GloballyReadablePool.read() takes no permission argument)",
        "production_semantics": "universal -- every agent in the cell produces its own cache, "
                                 "not gated by the communication graph (langgraph_adapter.py:348-424)",
        "per_consumer": per_consumer,
        "mean_cache_success_rate": float(np.mean(rates)), "range_pp": float((np.max(rates) - np.min(rates)) * 100),
        "mutation_check": {"n_scenarios_checked": n, "n_mutation_failures": n_mutation_failures},
        "cross_wire_check": {"n_checks": n * n_others, "n_failures": n_cross_wire_failures},
        "memory_all_producers_simultaneous_mb": {
            "mean": float(mem_arr.mean()), "min": float(mem_arr.min()), "max": float(mem_arr.max()),
            "std": float(mem_arr.std()), "n_entries_simultaneous": num_agents,
        },
        "wall_time_seconds": time.time() - t0,
    }
    out_path = RESULTS_DIR / f"prisml_testbed_multiproducer_{cell_tag}{suffix}.json"
    with out_path.open("w") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2))
    print(f"[done] {args.cell}: mean={result['mean_cache_success_rate']:.3f} "
          f"mutation_failures={n_mutation_failures} cross_wire_failures={n_cross_wire_failures} "
          f"peak_mem_mean={mem_arr.mean():.1f}MB max={mem_arr.max():.1f}MB", file=sys.stderr)
    print(f"[done] wrote {out_path}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
