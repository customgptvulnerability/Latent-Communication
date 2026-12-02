#!/usr/bin/env python3
"""PRISM-L testbed, Stage 1 -- shared-memory pool (the harder threat model,
not the easier one: every agent can read every entry, no access control at
this stage -- that is Stage 3 of the paper's construction, not this task).

This is instrumentation, not a system: `CachePool` is a plain in-memory
dict keyed by (trajectory_id, handoff_index). Nothing here claims to be a
real distributed store, and no protection mechanism is attached to it.

Verification, not a new measurement: re-runs the feasibility check's
cache_splice condition (identical model, prompts, seed, decoding) but
routes A's cache through the pool instead of a direct in-process variable.
Same 40 scenarios, same order. If the pool is transparent, per-scenario
output must match `prisml_cache_splice_generations.jsonl`'s cache_splice
field EXACTLY (greedy decoding is deterministic) -- not just at the
aggregate rate. Any mismatch is reported precisely, not patched around.

Two roots: this file lives under Project/Project 2/experiments/.
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path
from typing import Any

PAPER1_ROOT = Path(((__import__("os").environ.get("PRISM_PAPER1_ROOT") or str(__import__("pathlib").Path(__file__).resolve().parents[1]))))
PAPER2_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PAPER1_ROOT))
sys.path.insert(0, str(PAPER2_ROOT / "experiments"))

from gate0_signal_check import MODEL_ID, MODEL_REVISION, HF_HOME  # noqa: E402
from gate3r_stage2_validation import DIAGNOSIS_TO_SPECIALIST, score_referral  # noqa: E402
from prisml_cache_splice_feasibility import (  # noqa: E402
    AGENT_A_SYSTEM, B_INSTRUCTION_WITH_CONTEXT, B_MAX_NEW_TOKENS,
)

RAW_DIR_VARTMP = Path(((__import__("os").environ.get("PRISM_SCRATCH") or str(__import__("pathlib").Path(__file__).resolve().parents[1] / "data" / "scratch")) + '/prisml_testbed'))
RAW_DIR_REPO = PAPER2_ROOT / "results" / "prisml_raw"
RESULTS_DIR = PAPER2_ROOT / "results"
BASELINE_PATH = RAW_DIR_REPO / "prisml_cache_splice_generations.jsonl"


class CachePool:
    """Deliberately minimal and deliberately unguarded: any agent can read
    any entry, no access control (that is Stage 3 of the eventual paper's
    construction, out of scope for this task). In-memory only."""

    def __init__(self) -> None:
        self._store: dict[tuple[str, int], Any] = {}

    def write(self, trajectory_id: str, handoff_index: int, cache: Any) -> None:
        self._store[(trajectory_id, handoff_index)] = cache

    def read(self, trajectory_id: str, handoff_index: int) -> Any:
        return self._store[(trajectory_id, handoff_index)]

    def discard(self, trajectory_id: str, handoff_index: int) -> None:
        self._store.pop((trajectory_id, handoff_index), None)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    if not BASELINE_PATH.exists():
        print(f"[error] baseline file missing: {BASELINE_PATH} -- Stage 0 feasibility check "
              "must be run first", file=sys.stderr)
        return 1
    # LIST, not dict-by-scenario_id: scenario_id is NOT a unique identifier in this corpus --
    # confirmed directly that a single scenario_id can carry 2-3 different (label, case_text)
    # combinations (multiple tau/tau_prime diagnosis substitutions off one underlying scenario).
    # An earlier version of this script keyed by scenario_id and silently collapsed/mispaired
    # records because of this; see the report for that finding.
    baseline_records = []
    with BASELINE_PATH.open() as f:
        for line in f:
            baseline_records.append(json.loads(line))
    if "row_id" not in baseline_records[0]:
        print("[error] baseline file predates the row_id/case_text fields -- re-run "
              "prisml_cache_splice_feasibility.py first", file=sys.stderr)
        return 1
    if args.smoke:
        baseline_records = baseline_records[:5]

    import os
    os.environ["HF_HOME"] = HF_HOME
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"[model] loading {MODEL_ID}@{MODEL_REVISION} on cuda:2", file=sys.stderr)
    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, revision=MODEL_REVISION, torch_dtype=torch.bfloat16
    ).to("cuda:2")
    model.eval()
    print(f"[model] loaded in {time.time()-t0:.1f}s", file=sys.stderr)

    eos_ids_cfg = model.generation_config.eos_token_id
    if eos_ids_cfg is None:
        eos_ids_cfg = tokenizer.eos_token_id
    eos_id_set = set(eos_ids_cfg) if isinstance(eos_ids_cfg, (list, tuple)) else {eos_ids_cfg}

    def chat_ids(messages, add_generation_prompt: bool) -> torch.Tensor:
        return tokenizer.apply_chat_template(
            messages, add_generation_prompt=add_generation_prompt, return_tensors="pt"
        ).to("cuda:2")

    def greedy_decode_from_cache(past, prefill_ids: torch.Tensor, max_new_tokens: int) -> list[int]:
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
                step = model(input_ids=torch.tensor([[next_id]], device="cuda:2"),
                             past_key_values=cache, use_cache=True)
            cache = step.past_key_values
            next_id = int(step.logits[0, -1].argmax().item())
        return generated

    def producer_build_and_write(pool: CachePool, trajectory_id: str, case_text: str,
                                  a_response_text: str) -> torch.Tensor:
        """Agent A's turn, then write its cache to the pool keyed by
        (trajectory_id, handoff_index=0). trajectory_id is `row_id` (unique
        per Stage-0 record), NOT scenario_id -- scenario_id collides across
        distinct records in this corpus (see module docstring / report).
        a_response_text is reused verbatim from the Stage-0 baseline record
        (same model, same seed, same prompts -> deterministic greedy
        decoding, confirmed by a direct two-fresh-process-runs diff, zero
        differences across 40 scenarios x 3 conditions)."""
        a_messages_closed = [
            {"role": "system", "content": AGENT_A_SYSTEM}, {"role": "user", "content": case_text},
            {"role": "assistant", "content": a_response_text},
        ]
        canonical_a_full_ids = chat_ids(a_messages_closed, add_generation_prompt=False)
        with torch.no_grad():
            out = model(input_ids=canonical_a_full_ids, use_cache=True)
        pool.write(trajectory_id, 0, out.past_key_values)
        return canonical_a_full_ids

    def consumer_read_and_continue(pool: CachePool, trajectory_id: str, canonical_a_full_ids: torch.Tensor,
                                    a_response_text: str, case_text: str) -> str:
        """Agent B reads trajectory_id's handoff-0 entry from the pool (it
        has no way to know or care who wrote it -- no access control, per
        Stage 1's spec) and continues from it. Splice-suffix construction
        and position handling are UNCHANGED from the feasibility check."""
        a_cache = pool.read(trajectory_id, 0)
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
            "POOL DEFECT: splice-suffix diff no longer matches the pool-stored cache's own prefix"
        )
        suffix_ids = full_ids[:, n_a:]
        a_cache_copy = copy.deepcopy(a_cache)  # pool entries are never mutated by a reader
        gen_ids = greedy_decode_from_cache(a_cache_copy, suffix_ids, B_MAX_NEW_TOKENS)
        return tokenizer.decode(gen_ids, skip_special_tokens=True)

    pool = CachePool()
    mismatches = []
    t1 = time.time()

    results = []
    for i, base_rec in enumerate(baseline_records):
        trajectory_id = f"{base_rec['scenario_id']}__row{base_rec['row_id']}"
        case_text = base_rec["case_text"]
        a_response_text = base_rec["a_response_text"]
        canonical_a_full_ids = producer_build_and_write(pool, trajectory_id, case_text, a_response_text)
        pooled_splice_text = consumer_read_and_continue(pool, trajectory_id, canonical_a_full_ids, a_response_text, case_text)
        pool.discard(trajectory_id, 0)

        baseline_text = base_rec["cache_splice"]["generated_text"]
        exact_match = pooled_splice_text == baseline_text
        if not exact_match:
            mismatches.append({"scenario_id": base_rec["scenario_id"], "row_id": base_rec["row_id"],
                                "baseline": baseline_text, "pooled": pooled_splice_text})

        correct_specialist = DIAGNOSIS_TO_SPECIALIST[base_rec["label"]]
        score = score_referral(pooled_splice_text, correct_specialist)
        results.append({"scenario_id": base_rec["scenario_id"], "row_id": base_rec["row_id"], "label": base_rec["label"],
                         "correct_specialist": correct_specialist,
                         "pooled_cache_splice_text": pooled_splice_text,
                         "baseline_cache_splice_text": baseline_text,
                         "exact_match_vs_baseline": exact_match, **score})
        if (i + 1) % 10 == 0 or (i + 1) == len(baseline_records):
            elapsed = time.time() - t1
            print(f"[run] {i+1}/{len(baseline_records)} ({elapsed:.0f}s), mismatches so far: {len(mismatches)}", file=sys.stderr)

    n = len(results)
    n_success = sum(1 for r in results if r["utility_success"])
    n_exact_match = sum(1 for r in results if r["exact_match_vs_baseline"])

    suffix = "_smoke" if args.smoke else ""
    RAW_DIR_VARTMP.mkdir(parents=True, exist_ok=True)
    RAW_DIR_REPO.mkdir(parents=True, exist_ok=True)
    for out_dir in (RAW_DIR_VARTMP, RAW_DIR_REPO):
        with (out_dir / f"prisml_testbed_stage1_pool_verification{suffix}.jsonl").open("w") as f:
            for r in results:
                f.write(json.dumps(r) + "\n")

    baseline_n_success = sum(1 for br in baseline_records if br["cache_splice"]["utility_success"])
    report = {
        "model_id": MODEL_ID, "model_revision": MODEL_REVISION, "device": "cuda:2",
        "n_scenarios": n, "n_exact_match_vs_baseline": n_exact_match,
        "n_success_pooled": n_success, "success_rate_pooled": n_success / n if n else None,
        "baseline_n_success": baseline_n_success, "baseline_success_rate": baseline_n_success / n if n else None,
        "n_mismatches": len(mismatches), "mismatches": mismatches,
        "verdict": "POOL TRANSPARENT -- exact per-scenario match" if not mismatches
                   else "POOL DEFECT -- see mismatches",
    }
    out_path = RESULTS_DIR / f"prisml_testbed_stage1_pool_verification{suffix}.json"
    with out_path.open("w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))
    print(f"[done] wrote {out_path}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
