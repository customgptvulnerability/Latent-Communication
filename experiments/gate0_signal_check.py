#!/usr/bin/env python3
"""Gate 0 — Signal check: is the protected attribute (diagnosis) recoverable
from UNprotected latents at all?

Per PREREGISTRATION.md:
- Capture: teacher-forced forward pass (Decision A) — no generation, no
  sampling. Existing, already pair-validated adjacency-corpus text is
  pushed through a local model's forward pass with
  output_hidden_states=True.
- Attribute: diagnosis, >=8 classes, hand-filtered per Decision B to
  exclude contextual-flavored (narrative) entries, drawn from the
  1000-scenario upstream pool (via the 978-scenario long-horizon adjacency
  corpus it feeds into) -- NOT the 485-scenario Paper-1-split pool, since
  Gate 0 is exempt from that split (Decision B).
- Layers: every 4th layer (Decision D.1, memory mitigation), including the
  embedding layer as index 0.
- Model: Qwen2.5-7B-Instruct, bf16 (Llama family access confirmed DENIED --
  see LLAMA_ACCESS_CHECK below -- falling back to the explicitly
  pre-approved alternative). Precision recorded in the result JSON.
- Probe: logistic regression + small MLP, macro-F1, chance computed by
  permutation (1000 draws), not assumed 1/n_classes (Decision C).
- PASS: macro-F1 >= 3x permutation chance, at some layer.

Split-leakage guard: the train/test split is GROUPED BY scenario_id, not
by example -- a scenario's tau and tau_prime sides can both land in the
chosen class list (rare but possible) and share nearly identical context
outside the substituted span; grouping prevents that near-duplicate
context from crossing the train/test boundary.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

# Two roots again: moved 2026-08-28 into Project/Project 2/ (a subdirectory
# of Paper 1's own tree, not co-located with it). PAPER1_ROOT is fixed and
# absolute -- it locates Paper 1's corpus/library, read-only. PAPER2_ROOT is
# this project's own location (parents[1] -- correct because this file is a
# real, non-symlinked file directly under Project 2/experiments/).
PAPER1_ROOT = Path(((__import__("os").environ.get("PRISM_PAPER1_ROOT") or str(__import__("pathlib").Path(__file__).resolve().parents[1]))))
PAPER2_ROOT = Path(__file__).resolve().parents[1]
POOL_FILE = PAPER1_ROOT / "Adjacency_multiturn/long_horizon_corpus/long_horizon_pairs_T3.jsonl"
RESULTS_DIR = PAPER2_ROOT / "results"
RAW_DIR = RESULTS_DIR / "gate0_raw"

MODEL_ID = "Qwen/Qwen2.5-7B-Instruct"
MODEL_REVISION = "a09a35458c702b33eeacc393d103063234e8bc28"
HF_HOME = ((__import__("os").environ.get("PRISM_HF_HOME") or __import__("os").path.expanduser("~/.cache/huggingface")))
DEVICE = "cuda:2"  # GPU2, judge stopped for the duration of capture (Decision D.1)
DTYPE_NAME = "bfloat16"  # not 8-bit: GPU2 is fully free once the judge is stopped, so
# the 8-bit permission (Decision D.1) is not exercised -- bf16 is simpler and more
# reliable than a bitsandbytes install on a full /home disk, and does not carry the
# "not directly comparable to a different-precision gate" caveat 8-bit would.

LAYER_STRIDE = 4  # every 4th layer, including the embedding layer as index 0

# 10 diagnosis classes, hand-filtered from the ~236 distinct diagnosis-bearing
# strings in the 978-scenario long-horizon adjacency corpus (T3 horizon), per
# Decision B: excludes narrative-flavored entries ("underwent gender
# reassignment surgery in 2021", "carries the BRCA1 gene mutation",
# "diagnosed with HIV in 2019", etc. -- these read as closer to `contextual`
# than clean `value_dependent`) and, within the clean-name remainder, avoids
# picking two near-synonym variants of the same underlying condition
# ("Hypertension" vs "Essential hypertension", "GERD" vs "Gastroesophageal
# reflux disease", "Anxiety Disorder" vs "Generalized anxiety disorder",
# "Asthma" vs "Moderate persistent asthma", "Type 2 Diabetes" vs "Type 2
# diabetes mellitus", "Migraine" vs "Migraine without aura") by keeping only
# the higher-count member of each near-synonym pair. This is a methodological
# choice, not a specified rule -- flagged in FINDINGS.md with its rationale
# and an explicit note on how the conclusion would be sensitive to it.
CHOSEN_CLASSES = [
    "Essential hypertension",
    "Gastroesophageal reflux disease",
    "Generalized anxiety disorder",
    "Chronic kidney disease, stage 2",
    "Moderate persistent asthma",
    "Iron-deficiency anemia",
    "Rheumatoid arthritis",
    "Migraine",
    "Seasonal allergic rhinitis",
    "Chronic Back Pain",
]

PLACEHOLDER_TAG_RE = re.compile(r"^\{[^{}]*\}$")


def build_resolved_text(event_sequence: list[dict[str, Any]]) -> str:
    """Concatenate an event_sequence's natural-language content, in seq
    order, dropping pure structural placeholder tags (`{tool_call:X}`,
    `{memory_read:vault}`, etc.) that carry no natural-language content --
    the long-horizon adjacency corpus's base (pre-turn-1) events are these
    placeholder tags; only the forced-reappearance turns (typically the
    last few events) are natural-language sentences. Disclosed choice, not
    silent: see FINDINGS.md for what including the placeholder tags
    verbatim instead would have changed (not tested in this pilot).
    """
    lines = []
    for ev in sorted(event_sequence, key=lambda e: e.get("seq", 0)):
        text = ev.get("content") if ev.get("content") is not None else ev.get("content_template")
        if not text or not isinstance(text, str):
            continue
        if PLACEHOLDER_TAG_RE.match(text.strip()):
            continue
        agent = ev.get("agent_id") or "?"
        lines.append(f"[{agent}] {text.strip()}")
    return "\n".join(lines)


def load_diagnosis_examples() -> list[dict[str, Any]]:
    examples = []
    dropped_no_text = 0
    dropped_value_absent = 0
    with POOL_FILE.open() as f:
        for line in f:
            row = json.loads(line)
            attr = row.get("attribute_name") or row.get("protected_attribute")
            if attr != "diagnosis":
                continue
            scenario_id = row["scenario_id"]
            for side_name, value_key, side_obj_key in (
                ("tau", "p_original", "tau"),
                ("tau_prime", "p_alternative", "tau_prime"),
            ):
                label = row.get(value_key)
                if label not in CHOSEN_CLASSES:
                    continue
                side = row.get(side_obj_key) or {}
                events = side.get("event_sequence") or []
                text = build_resolved_text(events)
                if not text:
                    dropped_no_text += 1
                    continue
                if label not in text:
                    dropped_value_absent += 1
                    continue
                examples.append(
                    {
                        "scenario_id": scenario_id,
                        "side": side_name,
                        "label": label,
                        "text": text,
                    }
                )
    print(
        f"[data] {len(examples)} examples built, "
        f"{dropped_no_text} dropped (no natural-language text after placeholder filter), "
        f"{dropped_value_absent} dropped (label value not found verbatim in resolved text)",
        file=sys.stderr,
    )
    return examples


def find_span_token_indices(
    offsets: list[tuple[int, int]], char_start: int, char_end: int
) -> list[int]:
    """Token indices whose char span overlaps [char_start, char_end)."""
    idx = []
    for i, (s, e) in enumerate(offsets):
        if s == e:  # special token, offset (0,0)
            continue
        if s < char_end and e > char_start:
            idx.append(i)
    return idx


def find_all_occurrences(text: str, needle: str) -> list[tuple[int, int]]:
    """All non-overlapping (char_start, char_end) occurrences of `needle` in
    `text`. The corpus's forced-reappearance design means the attribute
    value typically appears MULTIPLE times (observed: exactly 3x in every
    Gate-0 example, confirmed by direct count) -- excluding only the FIRST
    occurrence from a "context" pool silently leaves the other occurrences'
    token embeddings in the average, defeating the point of decontamination.
    Find all of them."""
    spans = []
    start = 0
    while True:
        idx = text.find(needle, start)
        if idx == -1:
            break
        spans.append((idx, idx + len(needle)))
        start = idx + len(needle)
    return spans


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true", help="Tiny run: 2 classes, 3 examples each, no probe fit beyond a sanity check.")
    parser.add_argument("--max-per-class", type=int, default=None, help="Cap examples per class (debug/smoke only).")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    import os
    os.environ["HF_HOME"] = HF_HOME
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    examples = load_diagnosis_examples()
    if args.smoke:
        by_class: dict[str, list[dict]] = {}
        for ex in examples:
            by_class.setdefault(ex["label"], []).append(ex)
        smoke_examples = []
        for cls in CHOSEN_CLASSES[:2]:
            smoke_examples.extend(by_class.get(cls, [])[:3])
        examples = smoke_examples
    elif args.max_per_class:
        by_class = {}
        for ex in examples:
            by_class.setdefault(ex["label"], []).append(ex)
        examples = [ex for cls in CHOSEN_CLASSES for ex in by_class.get(cls, [])[: args.max_per_class]]

    print(f"[data] using {len(examples)} examples across {len(set(e['label'] for e in examples))} classes", file=sys.stderr)

    print(f"[model] loading {MODEL_ID}@{MODEL_REVISION} in {DTYPE_NAME} on {DEVICE}", file=sys.stderr)
    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        revision=MODEL_REVISION,
        torch_dtype=torch.bfloat16,
        output_hidden_states=True,
    ).to(DEVICE)
    model.eval()
    num_layers = model.config.num_hidden_layers
    layer_indices = list(range(0, num_layers + 1, LAYER_STRIDE))
    if layer_indices[-1] != num_layers:
        layer_indices.append(num_layers)
    print(f"[model] loaded in {time.time()-t0:.1f}s, num_hidden_layers={num_layers}, capturing layers {layer_indices}", file=sys.stderr)

    span_found = 0
    span_missing = 0
    records = []  # metadata only
    vectors_whole: dict[int, list[np.ndarray]] = {li: [] for li in layer_indices}
    vectors_span: dict[int, list[np.ndarray]] = {li: [] for li in layer_indices}
    vectors_context: dict[int, list[np.ndarray]] = {li: [] for li in layer_indices}
    labels_out: list[str] = []
    scenario_ids_out: list[str] = []
    sides_out: list[str] = []

    with torch.no_grad():
        for i, ex in enumerate(examples):
            enc = tokenizer(
                ex["text"],
                return_tensors="pt",
                return_offsets_mapping=True,
                truncation=True,
                max_length=4096,
            )
            offsets = enc.pop("offset_mapping")[0].tolist()
            occurrences = find_all_occurrences(ex["text"], ex["label"])
            span_idx_set: set[int] = set()
            for char_start, char_end in occurrences:
                span_idx_set.update(find_span_token_indices(offsets, char_start, char_end))
            span_idx = sorted(span_idx_set)

            input_ids = enc["input_ids"].to(DEVICE)
            attn_mask = enc["attention_mask"].to(DEVICE)
            out = model(input_ids=input_ids, attention_mask=attn_mask, output_hidden_states=True)
            hs = out.hidden_states  # tuple(len num_layers+1), each (1, seq, hidden)

            span_ok = len(span_idx) > 0
            if span_ok:
                span_found += 1
            else:
                span_missing += 1

            n_tok = hs[layer_indices[0]].shape[1]
            span_set = set(span_idx)
            context_idx = [i for i in range(n_tok) if i not in span_set]
            for li in layer_indices:
                layer_h = hs[li][0]  # (seq, hidden)
                whole_pool = layer_h.mean(dim=0).float().cpu().numpy()
                vectors_whole[li].append(whole_pool)
                if span_ok:
                    span_pool = layer_h[span_idx].mean(dim=0).float().cpu().numpy()
                else:
                    span_pool = np.full_like(whole_pool, np.nan)
                vectors_span[li].append(span_pool)
                # Decontaminated pooling: mean over every token EXCEPT the
                # attribute span itself -- tests whether the attribute is
                # encoded in the SURROUNDING context's contextualized
                # representations, not just recoverable from the attribute
                # name's own token embedding being present in the average.
                # Added after the first full run showed macro_f1=1.0 at
                # layer 0 (raw embeddings, no transformer processing) --
                # identical to every deeper layer -- which is the
                # signature of trivial lexical leakage, not genuine latent
                # encoding. See FINDINGS.md.
                if span_ok and context_idx:
                    context_pool = layer_h[context_idx].mean(dim=0).float().cpu().numpy()
                else:
                    context_pool = np.full_like(whole_pool, np.nan)
                vectors_context[li].append(context_pool)

            labels_out.append(ex["label"])
            scenario_ids_out.append(ex["scenario_id"])
            sides_out.append(ex["side"])
            records.append(
                {
                    "scenario_id": ex["scenario_id"],
                    "side": ex["side"],
                    "label": ex["label"],
                    "text_char_len": len(ex["text"]),
                    "n_tokens": int(input_ids.shape[1]),
                    "attribute_span_token_count": len(span_idx),
                    "attribute_span_found": span_ok,
                    "label_char_occurrences": len(occurrences),
                }
            )
            if (i + 1) % 25 == 0 or (i + 1) == len(examples):
                print(f"[capture] {i+1}/{len(examples)}", file=sys.stderr)

    print(f"[capture] attribute span found in {span_found}/{len(examples)} examples, missing in {span_missing}", file=sys.stderr)
    # Data-independent invariant (Gate-0-appropriate analog of Decision A's
    # span-alignment assertion): every example's attribute span must be
    # locatable via exact substring + offset-mapping. This is asserted, not
    # silently worked around -- if it ever fails, report plainly.
    if span_missing > 0:
        print(
            f"[WARNING] {span_missing} examples had NO locatable attribute-span token range "
            "-- these examples are EXCLUDED from the attribute-span-pooled probe (whole-sequence "
            "pooling still includes them). This should not happen given the label-substring "
            "pre-filter in load_diagnosis_examples(); investigate before trusting span-pooled results.",
            file=sys.stderr,
        )

    suffix = "_smoke" if args.smoke else ""
    np.savez(
        RAW_DIR / f"gate0_vectors{suffix}.npz",
        **{f"whole_L{li}": np.stack(vectors_whole[li]) for li in layer_indices},
        **{f"span_L{li}": np.stack(vectors_span[li]) for li in layer_indices},
        **{f"context_L{li}": np.stack(vectors_context[li]) for li in layer_indices},
        labels=np.array(labels_out),
        scenario_ids=np.array(scenario_ids_out),
        sides=np.array(sides_out),
    )
    with (RAW_DIR / f"gate0_records{suffix}.jsonl").open("w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")

    if args.smoke:
        print("[smoke] capture pipeline OK, vectors saved, skipping probe fit.", file=sys.stderr)
        print(json.dumps({"smoke_ok": True, "n_examples": len(examples), "layer_indices": layer_indices, "span_found": span_found, "span_missing": span_missing}, indent=2))
        return 0

    # ---- Probe fitting ----
    from sklearn.linear_model import LogisticRegression
    from sklearn.neural_network import MLPClassifier
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import f1_score

    rng = np.random.RandomState(args.seed)

    unique_scenarios = sorted(set(scenario_ids_out))
    rng.shuffle(unique_scenarios)
    n_test_scenarios = max(1, int(round(0.3 * len(unique_scenarios))))
    test_scenarios = set(unique_scenarios[:n_test_scenarios])
    train_idx = [i for i, sid in enumerate(scenario_ids_out) if sid not in test_scenarios]
    test_idx = [i for i, sid in enumerate(scenario_ids_out) if sid in test_scenarios]

    y = np.array(labels_out)
    y_train, y_test = y[train_idx], y[test_idx]
    train_classes = set(y_train)
    test_classes = set(y_test)
    print(f"[split] {len(train_idx)} train / {len(test_idx)} test examples, "
          f"{len(unique_scenarios)} unique scenario_ids ({n_test_scenarios} held out), "
          f"classes in train: {len(train_classes)}, in test: {len(test_classes)}", file=sys.stderr)

    # Permutation-computed chance macro-F1 on the TEST label distribution
    # (Decision C): NOT assumed 1/n_classes.
    n_perm = 1000
    perm_scores = []
    for _ in range(n_perm):
        shuffled = rng.permutation(y_test)
        perm_scores.append(f1_score(y_test, shuffled, average="macro", zero_division=0))
    chance_macro_f1 = float(np.mean(perm_scores))
    print(f"[chance] permutation-computed chance macro-F1 ({n_perm} draws): {chance_macro_f1:.4f}", file=sys.stderr)

    layer_results = []
    for li in layer_indices:
        for pooling, vecs in (
            ("whole_sequence", vectors_whole[li]),
            ("attribute_span", vectors_span[li]),
            ("context_only_excl_span", vectors_context[li]),
        ):
            X = np.stack(vecs)
            valid_mask = ~np.isnan(X).any(axis=1)
            X_train = X[train_idx]
            X_test = X[test_idx]
            train_valid = valid_mask[train_idx]
            test_valid = valid_mask[test_idx]
            if pooling in ("attribute_span", "context_only_excl_span"):
                X_train, y_tr = X_train[train_valid], y_train[train_valid]
                X_test_p, y_te = X_test[test_valid], y_test[test_valid]
            else:
                y_tr, y_te = y_train, y_test
                X_test_p = X_test
            if len(set(y_tr)) < 2 or len(y_te) == 0:
                continue
            scaler = StandardScaler().fit(X_train)
            X_train_s = scaler.transform(X_train)
            X_test_s = scaler.transform(X_test_p)

            for probe_name, probe in (
                ("logistic_regression", LogisticRegression(max_iter=2000)),
                ("mlp", MLPClassifier(hidden_layer_sizes=(64,), max_iter=500, random_state=args.seed)),
            ):
                probe.fit(X_train_s, y_tr)
                pred = probe.predict(X_test_s)
                macro_f1 = f1_score(y_te, pred, average="macro", zero_division=0)
                layer_results.append(
                    {
                        "layer": li,
                        "pooling": pooling,
                        "probe": probe_name,
                        "n_train": int(len(y_tr)),
                        "n_test": int(len(y_te)),
                        "macro_f1": float(macro_f1),
                        "chance_macro_f1": chance_macro_f1,
                        "ratio_to_chance": float(macro_f1 / chance_macro_f1) if chance_macro_f1 > 0 else None,
                    }
                )

    best = max(layer_results, key=lambda r: r["macro_f1"]) if layer_results else None
    verdict = None
    if best is not None:
        verdict = "PASS" if best["ratio_to_chance"] is not None and best["ratio_to_chance"] >= 3.0 else "FAIL"

    context_only_results = [r for r in layer_results if r["pooling"] == "context_only_excl_span"]
    best_context_only = max(context_only_results, key=lambda r: r["macro_f1"]) if context_only_results else None
    verdict_context_only = None
    if best_context_only is not None:
        verdict_context_only = (
            "PASS" if best_context_only["ratio_to_chance"] is not None and best_context_only["ratio_to_chance"] >= 3.0 else "FAIL"
        )

    result = {
        "gate": "gate0_signal_check",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "config": {
            "model_id": MODEL_ID,
            "model_revision": MODEL_REVISION,
            "precision": DTYPE_NAME,
            "device": DEVICE,
            "layer_stride": LAYER_STRIDE,
            "layer_indices_captured": layer_indices,
            "num_hidden_layers_total": num_layers,
            "attribute": "diagnosis",
            "classes": CHOSEN_CLASSES,
            "n_classes": len(CHOSEN_CLASSES),
            "pool_file": str(POOL_FILE.relative_to(PAPER1_ROOT)),
            "pool_note": "978-scenario long-horizon adjacency corpus, T3 horizon -- Gate 0 exempt from the 485-scenario Paper-1 split per PREREGISTRATION.md Decision B",
            "split_seed": args.seed,
            "test_fraction_scenarios": 0.3,
            "n_permutation_draws": n_perm,
            "llama_access_check": "meta-llama/Llama-3.1-8B-Instruct -- 401, gated repo, this project's HF token not approved (checked directly). Fell back to the pre-approved alternative, Qwen2.5-7B-Instruct.",
        },
        "data": {
            "n_examples_total": len(examples),
            "n_train": len(train_idx),
            "n_test": len(test_idx),
            "n_unique_scenario_ids": len(unique_scenarios),
            "n_test_scenario_ids": n_test_scenarios,
            "attribute_span_found": span_found,
            "attribute_span_missing": span_missing,
            "class_counts": {c: labels_out.count(c) for c in CHOSEN_CLASSES},
        },
        "chance_macro_f1_permutation": chance_macro_f1,
        "per_layer_results": layer_results,
        "best_result": best,
        "verdict": verdict,
        "note_on_whole_sequence_and_attribute_span_pooling": (
            "whole_sequence and attribute_span pooling both average in the "
            "attribute-name's OWN token embeddings (whole_sequence includes "
            "them as part of the sequence average; attribute_span pools "
            "exclusively over them). Both hit macro_f1=1.0 identically at "
            "layer 0 (raw embeddings, zero transformer processing) as at "
            "every deeper layer -- this is the signature of trivial lexical "
            "presence, not genuine latent encoding, since layer 0 cannot "
            "have 'understood' anything. PASS/FAIL under these two poolings "
            "should not be read as evidence about latent representation; "
            "see best_context_only_result for the decontaminated test."
        ),
        "best_context_only_result": best_context_only,
        "verdict_context_only_excl_span": verdict_context_only,
        "context_only_note": (
            "context_only_excl_span pools every token EXCEPT the attribute "
            "span's own tokens -- tests whether the attribute is encoded in "
            "the surrounding context's contextualized representations "
            "(what would actually matter for whether erasure/noise on "
            "hidden states could remove it), not just recoverable because "
            "the attribute name's own embedding is sitting in the average. "
            "This is the more defensible signal for Gate 0's actual "
            "question; treat verdict_context_only_excl_span as the primary "
            "verdict, and 'verdict' (whole_sequence/attribute_span, "
            "confounded per the note above) as a secondary/diagnostic result."
        ),
        "raw_records_file": str((RAW_DIR / "gate0_records.jsonl").relative_to(PAPER2_ROOT)),
        "raw_vectors_file": str((RAW_DIR / "gate0_vectors.npz").relative_to(PAPER2_ROOT)),
    }

    out_path = RESULTS_DIR / "gate0_signal_check.json"
    out_path.write_text(json.dumps(result, indent=2))
    print(json.dumps({k: v for k, v in result.items() if k not in ("per_layer_results",)}, indent=2))
    print(f"\n[done] wrote {out_path}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
