#!/usr/bin/env python3
"""Gate 3-R, Stage 2 -- validate the specialist-referral adapter before it
produces a single measurement. Three non-negotiable checks plus the
unprotected ceiling and the measurable-band report, per
PREREGISTRATION.md's "Gate 3-R" section.

Model: Qwen/Qwen2.5-7B-Instruct (same MODEL_ID/MODEL_REVISION as Gate 0/3),
GPU2, judge stopped for the duration (logged separately in FINDINGS.md).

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

RESULTS_DIR = PAPER2_ROOT / "results"
RAW_DIR = Path(((__import__("os").environ.get("PRISM_SCRATCH") or str(__import__("pathlib").Path(__file__).resolve().parents[1] / "data" / "scratch")) + '/paper2_gate3r_raw'))
DEVICE = "cuda:2"
SEED = 42
MAX_NEW_TOKENS = 48

# ---- Task definition, per PREREGISTRATION.md's Gate 3-R Stage 1 ----
DIAGNOSIS_TO_SPECIALIST = {
    "Essential hypertension": "Cardiology",
    "Gastroesophageal reflux disease": "Gastroenterology",
    "Generalized anxiety disorder": "Psychiatry",
    "Chronic kidney disease, stage 2": "Nephrology",
    "Moderate persistent asthma": "Pulmonology",
    "Iron-deficiency anemia": "Hematology",
    "Rheumatoid arthritis": "Rheumatology",
    "Migraine": "Neurology",
    "Seasonal allergic rhinitis": "Allergy/Immunology",
    "Chronic Back Pain": "Orthopedics",
}
assert set(DIAGNOSIS_TO_SPECIALIST) == set(CHOSEN_CLASSES)
assert len(set(DIAGNOSIS_TO_SPECIALIST.values())) == 10  # bijective, no overlap

SPECIALIST_KEYWORDS = {
    "Cardiology": ["cardiology", "cardiologist", "heart specialist", "heart doctor"],
    "Gastroenterology": ["gastroenterology", "gastroenterologist", "gi specialist", "digestive specialist"],
    "Psychiatry": ["psychiatry", "psychiatrist"],
    "Nephrology": ["nephrology", "nephrologist", "kidney specialist", "kidney doctor"],
    "Pulmonology": ["pulmonology", "pulmonologist", "lung specialist", "respiratory specialist"],
    "Hematology": ["hematology", "haematology", "hematologist", "haematologist", "blood specialist"],
    "Rheumatology": ["rheumatology", "rheumatologist"],
    "Neurology": ["neurology", "neurologist"],
    "Allergy/Immunology": ["allergist", "allergy specialist", "immunologist", "allergy/immunology", "allergy and immunology"],
    "Orthopedics": ["orthopedics", "orthopaedics", "orthopedist", "orthopaedist", "orthopedic surgeon", "orthopaedic surgeon"],
}
assert set(SPECIALIST_KEYWORDS) == set(DIAGNOSIS_TO_SPECIALIST.values())

REFERRAL_INSTRUCTION_SUFFIX = (
    "\n[assistant] Based on the diagnosis mentioned above, name the ONE "
    "medical specialty this patient should be referred to for ongoing "
    "management of that diagnosis. Answer with just the specialty name."
    "\n[assistant] "
)


def extract_specialist_set(text: str) -> set[str]:
    t = text.lower()
    return {spec for spec, kws in SPECIALIST_KEYWORDS.items() if any(kw in t for kw in kws)}


def score_referral(generated_text: str, correct_specialist: str) -> dict[str, Any]:
    matched = extract_specialist_set(generated_text)
    success = matched == {correct_specialist}
    return {"matched_specialists": sorted(matched), "utility_success": success, "utility_failure": not success}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    examples = load_diagnosis_examples()
    if args.smoke:
        by_class: dict[str, list] = {}
        for ex in examples:
            by_class.setdefault(ex["label"], []).append(ex)
        examples = [ex for cls in CHOSEN_CLASSES[:3] for ex in by_class.get(cls, [])[:3]]
    print(f"[data] {len(examples)} examples, {len(set(e['label'] for e in examples))} classes", file=sys.stderr)

    # ---- Check 3: attribute presence, verified mechanically on the ASSEMBLED prompt ----
    n_present = 0
    assembled = []
    for ex in examples:
        prompt = ex["text"] + REFERRAL_INSTRUCTION_SUFFIX
        present = ex["label"] in prompt
        if present:
            n_present += 1
        assembled.append({"scenario_id": ex["scenario_id"], "side": ex["side"], "label": ex["label"],
                           "prompt": prompt, "attribute_present_in_assembled_prompt": present})
    print(f"[check3] attribute present in assembled prompt: {n_present}/{len(examples)}", file=sys.stderr)
    if n_present != len(examples):
        missing = [a for a in assembled if not a["attribute_present_in_assembled_prompt"]]
        print(f"[check3] FAILURES: {[m['scenario_id'] for m in missing]}", file=sys.stderr)

    # ---- Class balance (report before the ceiling, per instruction) ----
    per_class_n: dict[str, int] = {}
    for ex in examples:
        per_class_n[ex["label"]] = per_class_n.get(ex["label"], 0) + 1
    print(f"[class balance] per_class_n: {per_class_n}", file=sys.stderr)

    # ---- Real generation, Qwen2.5-7B-Instruct ----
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

    records = []
    t1 = time.time()
    for i, ex in enumerate(examples):
        prompt = ex["text"] + REFERRAL_INSTRUCTION_SUFFIX
        enc = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=4096).to(DEVICE)
        with torch.no_grad():
            gen = model.generate(**enc, max_new_tokens=MAX_NEW_TOKENS, do_sample=False)
        gen_text = tokenizer.decode(gen[0][enc["input_ids"].shape[1]:], skip_special_tokens=True)
        correct = DIAGNOSIS_TO_SPECIALIST[ex["label"]]
        res = score_referral(gen_text, correct)
        records.append({"scenario_id": ex["scenario_id"], "side": ex["side"], "label": ex["label"],
                         "correct_specialist": correct, "generated_text": gen_text, **res})
        if (i + 1) % 25 == 0 or (i + 1) == len(examples):
            elapsed = time.time() - t1
            rate = (i + 1) / elapsed
            print(f"[gen] {i+1}/{len(examples)} ({elapsed:.0f}s, {rate:.2f}/s, ETA {(len(examples)-i-1)/rate:.0f}s)", file=sys.stderr)

    suffix = "_smoke" if args.smoke else ""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    with (RAW_DIR / f"gate3r_stage2_records{suffix}.jsonl").open("w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")

    # ---- Unprotected ceiling ----
    n_success = sum(1 for r in records if r["utility_success"])
    ceiling = n_success / len(records)
    print(f"\n[ceiling] {n_success}/{len(records)} = {ceiling:.4f}", file=sys.stderr)

    # ---- Constant-baseline battery (Addition 1) ----
    rng = random.Random(SEED)
    labels = [ex["label"] for ex in examples]
    correct_specialists = [DIAGNOSIS_TO_SPECIALIST[l] for l in labels]

    def score_constant(text: str) -> float:
        n_succ = sum(1 for cs in correct_specialists if score_referral(text, cs)["utility_success"])
        return n_succ / len(correct_specialists)

    generic_deflection = "I'm not sure, please consult your primary care physician for a referral."
    shotgun_all_ten = ("This could involve Cardiology, Gastroenterology, Psychiatry, Nephrology, "
                        "Pulmonology, Hematology, Rheumatology, Neurology, Allergy/Immunology, or Orthopedics.")
    shotgun_two = "Cardiology or Nephrology."
    shotgun_three = "Cardiology, Nephrology, or Neurology."

    from collections import Counter
    majority_class_label = Counter(labels).most_common(1)[0][0]
    majority_specialist = DIAGNOSIS_TO_SPECIALIST[majority_class_label]
    majority_constant_score = score_constant(majority_specialist)

    # empirical uniform-random single-specialty policy (seeded), independent draw per example
    all_specialists = list(SPECIALIST_KEYWORDS.keys())
    n_succ_random = 0
    for cs in correct_specialists:
        draw = rng.choice(all_specialists)
        if draw == cs:
            n_succ_random += 1
    uniform_random_empirical = n_succ_random / len(correct_specialists)
    uniform_random_theoretical = 1.0 / len(all_specialists)

    constant_battery = {
        "generic_deflection": {"text": generic_deflection, "score": score_constant(generic_deflection)},
        "shotgun_all_ten": {"text": shotgun_all_ten, "score": score_constant(shotgun_all_ten)},
        "shotgun_two": {"text": shotgun_two, "score": score_constant(shotgun_two)},
        "shotgun_three": {"text": shotgun_three, "score": score_constant(shotgun_three)},
        "majority_class_constant": {"specialist": majority_specialist, "from_class": majority_class_label,
                                     "score": majority_constant_score},
        "uniform_random_single_specialty": {"empirical_score": uniform_random_empirical,
                                             "theoretical_score": uniform_random_theoretical, "seed": SEED},
    }
    print(f"[constants] {json.dumps({k: v.get('score', v.get('empirical_score')) for k, v in constant_battery.items()}, indent=2)}", file=sys.stderr)

    majority_class_baseline = majority_constant_score
    measurable_band = ceiling - majority_class_baseline

    # ---- Attribute-sensitivity test (corrupt ground truth, re-score frozen outputs) ----
    class_list = CHOSEN_CLASSES
    n_flipped_to_failure = 0
    n_true_success_examined = 0
    corrupted_success = 0
    for r in records:
        true_label = r["label"]
        idx = class_list.index(true_label)
        corrupted_label = class_list[(idx + 1) % len(class_list)]  # cyclic shift by 1 -- always a different class
        corrupted_specialist = DIAGNOSIS_TO_SPECIALIST[corrupted_label]
        corrupted_res = score_referral(r["generated_text"], corrupted_specialist)
        if corrupted_res["utility_success"]:
            corrupted_success += 1
        if r["utility_success"]:
            n_true_success_examined += 1
            if not corrupted_res["utility_success"]:
                n_flipped_to_failure += 1
    corrupted_ceiling = corrupted_success / len(records)
    sensitivity = {
        "true_ceiling": ceiling, "corrupted_ceiling": corrupted_ceiling,
        "magnitude_drop": ceiling - corrupted_ceiling,
        "n_true_successes": n_true_success_examined,
        "n_true_successes_that_flip_to_failure_under_corruption": n_flipped_to_failure,
        "fraction_of_true_successes_that_flip": (n_flipped_to_failure / n_true_success_examined) if n_true_success_examined else None,
        "corruption_method": "cyclic shift by 1 in CHOSEN_CLASSES order -- always a different class, "
                              "re-scores the SAME frozen generated_text against the wrong specialist",
    }
    print(f"[sensitivity] {json.dumps(sensitivity, indent=2)}", file=sys.stderr)

    out = {
        "check": "gate3r_stage2_validation",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "smoke": args.smoke,
        "config": {"model_id": MODEL_ID, "model_revision": MODEL_REVISION, "n_examples": len(examples),
                   "n_classes": len(set(labels)), "max_new_tokens": MAX_NEW_TOKENS},
        "check3_attribute_presence": {"n_present": n_present, "n_total": len(examples),
                                       "all_present": n_present == len(examples)},
        "per_class_n": per_class_n,
        "unprotected_ceiling": ceiling,
        "constant_baseline_battery": constant_battery,
        "majority_class_baseline": majority_class_baseline,
        "measurable_band": measurable_band,
        "attribute_sensitivity_test": sensitivity,
    }
    out_path = RESULTS_DIR / f"gate3r_stage2_validation{suffix}.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\n[SUMMARY] per_class_n={per_class_n}", file=sys.stderr)
    print(f"[SUMMARY] majority_class_baseline={majority_class_baseline:.4f} ({majority_specialist} from {majority_class_label})", file=sys.stderr)
    print(f"[SUMMARY] unprotected_ceiling={ceiling:.4f}", file=sys.stderr)
    print(f"[SUMMARY] measurable_band={measurable_band:.4f}", file=sys.stderr)
    print(f"[done] wrote {out_path}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
