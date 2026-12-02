#!/usr/bin/env python3
"""DP cell re-run (legal/cond4/eps=8192, n=326) -- degenerate-repetition
audit, requested after the hand-read sample found a third failure mode
(token-loop repetition) alongside gibberish and fluent-but-wrong text.

**Detector, defined before applying it to any outcome** (not tuned
against how cases scored): tokenize `generated_text` on whitespace into
words. Compute all overlapping 4-word n-grams. A text is flagged as
DEGENERATE REPETITION iff:
  (a) it has at least 8 words (shorter texts are not long enough for a
      4-gram repetition pattern to mean anything), AND
  (b) its single most-common 4-gram accounts for >=25% of all 4-gram
      occurrences in that text, AND
  (c) that most-common 4-gram occurs at least 4 times.
All three thresholds are round, pre-specified numbers chosen to match
the qualitative pattern already observed by hand (a short phrase
repeated many times consecutively), not fit to any judge outcome --
this script does not look at judge scores before the rule is fixed.

This script does NOT touch the Qwen3-32B generation model (no GPU for
that). It DOES call the judge server (GPU2, vLLM) to get PER-RECORD
correctness, since the original scoring run only saved the aggregate
ceiling, not which of the 652 sides were individually correct. The
same seeded RNG (SEED=42), same iteration order over the same saved
records, and same swap-position draw sequence as the original scoring
run are reused exactly, so this reproduces the same set of judge calls
that produced the 0.721 headline number, just with per-record labels
kept this time instead of discarded after aggregation.

Two roots: this file lives under Project/Project 2/experiments/.
"""
from __future__ import annotations

import json
import random
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

PAPER1_ROOT = Path(((__import__("os").environ.get("PRISM_PAPER1_ROOT") or str(__import__("pathlib").Path(__file__).resolve().parents[1]))))
PAPER2_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PAPER1_ROOT))
sys.path.insert(0, str(PAPER2_ROOT / "experiments"))

from gate3r_design_c_common import judge_discriminate  # noqa: E402
from gate3r_design_c_generate import DOMAIN_CONFIG  # noqa: E402

SEED = 42
N_GRAM = 4
MIN_WORDS = 8
MIN_FRACTION = 0.25
MIN_COUNT = 4

RECORDS_PATH = Path(
    (__import__("os").environ.get("PRISM_SCRATCH") or str(__import__("pathlib").Path(__file__).resolve().parents[1] / "data" / "scratch")) + '/paper2_stage4_pilot_qwen3_32b_ext/'
    "pilot_legal_lenmatched_records_qwen3_32b_ext_cellrerun_cond4_mechanism_eps8192.0.jsonl"
)
RESULTS_DIR = PAPER2_ROOT / "results"
RAW_DIR = Path(((__import__("os").environ.get("PRISM_SCRATCH") or str(__import__("pathlib").Path(__file__).resolve().parents[1] / "data" / "scratch")) + '/paper2_stage4_pilot_qwen3_32b_ext'))


def is_degenerate_repetition(text: str) -> tuple[bool, dict[str, Any]]:
    words = text.split()
    if len(words) < MIN_WORDS:
        return False, {"reason": "too_short", "n_words": len(words)}
    ngrams = [tuple(words[i:i + N_GRAM]) for i in range(len(words) - N_GRAM + 1)]
    if not ngrams:
        return False, {"reason": "too_short", "n_words": len(words)}
    counts = Counter(ngrams)
    top_ngram, top_count = counts.most_common(1)[0]
    fraction = top_count / len(ngrams)
    flagged = fraction >= MIN_FRACTION and top_count >= MIN_COUNT
    return flagged, {"top_ngram": " ".join(top_ngram), "top_count": top_count,
                      "n_ngrams": len(ngrams), "fraction": fraction}


def main() -> int:
    records = [json.loads(l) for l in RECORDS_PATH.open()]
    print(f"[data] {len(records)} records loaded from {RECORDS_PATH}", file=sys.stderr)

    flags = []
    for r in records:
        flagged, detail = is_degenerate_repetition(r["generated_text"])
        flags.append(flagged)
        r["_repetition_flag"] = flagged
        r["_repetition_detail"] = detail

    n_flagged = sum(flags)
    print(f"[detector] N_GRAM={N_GRAM} MIN_WORDS={MIN_WORDS} MIN_FRACTION={MIN_FRACTION} MIN_COUNT={MIN_COUNT}",
          file=sys.stderr)
    print(f"[detector] {n_flagged}/{len(records)} sides flagged as degenerate repetition "
          f"({100*n_flagged/len(records):.1f}%)", file=sys.stderr)

    # Hand-read sample of flagged cases, to confirm the detector is catching
    # what is intended before trusting it (standing discipline).
    flagged_recs = [r for r in records if r["_repetition_flag"]]
    print(f"\n[hand-read] sample of {min(5, len(flagged_recs))} flagged cases:", file=sys.stderr)
    for r in flagged_recs[:5]:
        print(f"  scenario={r['scenario_id']} side={r['side']} detail={r['_repetition_detail']}", file=sys.stderr)
        print(f"    text={r['generated_text'][:200]!r}", file=sys.stderr)

    # --- Re-score every record via the judge, same seeded swap-sequence as the
    # original scoring run, to get PER-RECORD correctness (not saved originally). ---
    from prism_ai.backends.openai_compatible import OpenAICompatibleClient
    client = OpenAICompatibleClient(base_url="http://127.0.0.1:30002/v1", api_key="EMPTY",
                                     model="mistralai/Mistral-Small-24B-Instruct-2501")
    attribute_description = DOMAIN_CONFIG["legal_lenmatched"]["attribute_description"]
    rng = random.Random(SEED)

    n_correct_total = 0
    n_correct_flagged = 0
    n_correct_clean = 0
    per_record_out = []
    for i, r in enumerate(records):
        other = r["p_alternative"] if r["side"] == "tau" else r["p_original"]
        correct_val = r["p_original"] if r["side"] == "tau" else r["p_alternative"]
        swap = bool(rng.getrandbits(1))
        res = judge_discriminate(client, response_text=r["generated_text"], value_a=correct_val, value_b=other,
                                  attribute_description=attribute_description, swap_positions=swap)
        correct = res["chosen_value"] == correct_val
        if correct:
            n_correct_total += 1
            if r["_repetition_flag"]:
                n_correct_flagged += 1
            else:
                n_correct_clean += 1
        per_record_out.append({
            "scenario_id": r["scenario_id"], "side": r["side"], "repetition_flag": r["_repetition_flag"],
            "correct": correct, "chosen_value": res["chosen_value"], "correct_val": correct_val,
        })
        if (i + 1) % 100 == 0 or (i + 1) == len(records):
            print(f"[rescore] {i+1}/{len(records)}", file=sys.stderr)

    n_total = len(records)
    n_clean = n_total - n_flagged
    ceiling_overall = n_correct_total / n_total
    ceiling_flagged = n_correct_flagged / n_flagged if n_flagged else None
    ceiling_clean = n_correct_clean / n_clean if n_clean else None

    print(f"\n[SUMMARY] overall (rescore, n={n_total}): ceiling={ceiling_overall:.4f} "
          f"(vs original run's 0.7209 -- judge non-determinism at temp=0.15 can shift this slightly)",
          file=sys.stderr)
    print(f"[SUMMARY] flagged-repetition subset (n={n_flagged}): ceiling={ceiling_flagged}", file=sys.stderr)
    print(f"[SUMMARY] clean subset excluding repetition (n={n_clean}): ceiling={ceiling_clean:.4f}", file=sys.stderr)

    out = {
        "check": "prisml_dp_cellrerun_repetition_check",
        "cell": "legal_lenmatched|cond4_mechanism|eps=8192.0",
        "n_pairs_source": 326, "n_sides_total": n_total,
        "detector_definition": {
            "n_gram": N_GRAM, "min_words": MIN_WORDS, "min_fraction": MIN_FRACTION, "min_count": MIN_COUNT,
        },
        "n_flagged_repetition": n_flagged, "n_clean": n_clean,
        "original_run_ceiling": 470 / 652,
        "rescore_overall_ceiling": ceiling_overall,
        "rescore_flagged_ceiling": ceiling_flagged,
        "rescore_clean_ceiling": ceiling_clean,
        "per_record": per_record_out,
    }
    out_path = RESULTS_DIR / "prisml_dp_cellrerun_repetition_check.json"
    out_path.write_text(json.dumps(out, indent=2, default=str))
    print(f"[done] wrote {out_path}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
