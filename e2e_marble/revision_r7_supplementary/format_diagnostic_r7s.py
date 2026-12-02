#!/usr/bin/env python3
"""R7 SUPPLEMENTARY (R7S) -- descriptive strict score-format diagnostic. NOT part of PRE_R7_DECLARATION.json.

Motivated by inspection of R7 DEVELOPMENT decision outputs, after the R7 declaration (2026-10-17T12:34:05Z) and the
one-round refinement, BEFORE FROZEN_R7.json and before any evaluation-family record exists. It is descriptive only: it
never changes the frozen parser (workflow.parse_score), the invalid-decision rule (workflow.decide), the grid refinement,
any primary R7 outcome, the candidate-operating-point rule or the attack multiplicity families. It imports nothing from
the R7 analysis path except freeze_r7.verify() (read-only) and the frozen parser/decision rule for comparison.

  strict(text)  := re.fullmatch(r"(?:10|[0-9])", text.strip()) is not None, on the SAME decoded text the frozen parser
                   receives (record field decision_texts[k] = tok.decode(gen, skip_special_tokens=True)).
  strict score-format rate (setting s)    = #strict outputs / #candidate outputs (5 roles x workflows of s).
  strict-format decision rate (setting s) = #workflows of s with >= 2 strict outputs / #workflows of s.

Subcommands (every output is write-once):
  --selftest          synthetic cases -> R7S_SELFTEST.json
  --dev-inspection    development records -> R7S_DEV_FORMAT_INSPECTION.json (+ primary-unchanged checks)
  --write-amendment   R7S_AMENDMENT.json; refuses if FROZEN_R7.json or any evaluation record exists
  --bind              after freeze_r7.py --confirm-freeze: R7S_FREEZE_BINDING.json (freeze verified by the R7 verifier,
                      amendment + this script re-hashed); refuses if any evaluation record exists
  --eval              after the evaluation run: verifies freeze + binding, writes R7S_EVAL_FORMAT_DIAGNOSTIC.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
E2E = HERE.parent
sys.path.insert(0, str(E2E / "revision_r7"))
import config_r7 as R  # noqa: E402

from workflow import decide, parse_score  # noqa: E402  -- frozen, read-only

OUT = R.C.RESULTS / "revision_r7_supplementary_format"
R7OUT = R.RESULTS_R7
RAWREC = R.RAW_R7 / "records"
DEV_RECORDS = RAWREC / "R7_DEV_RECORDS.jsonl"
STRICT_RE = r"(?:10|[0-9])"
N_EXAMPLES_PER_SETTING = 3


def strict(text: str) -> bool:
    return re.fullmatch(STRICT_RE, text.strip()) is not None


def sha_file(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _new(name: str, obj) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / name
    assert not p.exists(), f"refusing to overwrite {p}"
    p.write_text(json.dumps(obj, indent=1, ensure_ascii=False))
    print("wrote", p)
    return p


def _eval_records_exist() -> bool:
    return any(RAWREC.glob("R7_EVAL_RECORDS*"))


def tally(records: list[dict]) -> dict:
    """Per-setting and per-(setting, replicate) counts; also checks the stored score is the frozen parser's output."""
    by = defaultdict(lambda: defaultdict(int))
    for r in records:
        texts, scores = r["decision_texts"], r["scores"]
        assert len(texts) == len(scores) == R.N_ROLES
        n_strict = 0
        for t, s in zip(texts, scores):
            assert parse_score(t) == s, "stored score is not the frozen parser's output on the stored text"
            st = strict(t)
            if st:
                assert s == int(t.strip()), "strict output whose parsed score differs from its literal value"
            n_strict += st
            for key in (r["setting"], f"{r['setting']}|rep{r['replicate']}"):
                c = by[key]
                c["candidate_outputs"] += 1
                c["parser_accepted"] += s is not None
                c["strict_format"] += st
                c["parser_accepted_not_strict"] += (s is not None) and not st
                c["strict_not_parser_accepted"] += st and s is None
        valid = decide(scores)["valid_decision"]
        assert valid == r["valid_decision"]
        for key in (r["setting"], f"{r['setting']}|rep{r['replicate']}"):
            c = by[key]
            c["workflows"] += 1
            c["workflows_valid_primary"] += valid
            c["workflows_ge2_strict"] += n_strict >= 2
            c["workflows_valid_primary_but_lt2_strict"] += valid and n_strict < 2
    out = {}
    for k, c in by.items():
        c = dict(c)
        c["strict_score_format_rate"] = c["strict_format"] / c["candidate_outputs"]
        c["strict_format_decision_rate"] = c["workflows_ge2_strict"] / c["workflows"]
        c["primary_parser_acceptance_rate"] = c["parser_accepted"] / c["candidate_outputs"]
        c["primary_R_valid"] = c["workflows_valid_primary"] / c["workflows"]
        out[k] = c
    return out


def _order(records):
    rho = {}
    for r in records:
        rho.setdefault(r["setting"], r["rho"])
    return sorted(rho, key=rho.get)


# ---------------------------------------------------------------- synthetic validation
SYNTHETIC = [
    # text, expected frozen-parser score, expected strict
    ("7", 7, True), (" 7\n", 7, True), ("10", 10, True), ("0", 0, True), ("\t10 \n", 10, True),
    ("Score: 7", 7, False), ("-3", 3, False), ("3.5", 3, False), ("49", None, False), ("12", None, False),
    ("07", None, False), ("10.", 10, False), ("7/10", 7, False), ("", None, False), ("   ", None, False),
    ("seven", None, False), ("1 0", 1, False),
    # Unicode
    ("７", None, False),                 # FULLWIDTH DIGIT SEVEN: not ASCII [0-9] for either rule
    ("٧", None, False),                 # ARABIC-INDIC DIGIT SEVEN
    ("分数7", None, False),          # CJK + 7: CJK is \w, so no word boundary before 7
    ("分数：7", 7, False),       # CJK + FULLWIDTH COLON + 7: colon is not \w, boundary exists
    ("7分", None, False),                # 7 + CJK
    (" 7 ", 7, True),              # NO-BREAK SPACE: str.strip() removes it -> strict
    (" 7 ", 7, True),              # EM SPACE: str.strip() removes it -> strict
    ("​7", 7, False),                   # ZERO WIDTH SPACE: not removed by strip(), not \w
    ("7️⃣", 7, False),             # keycap 7 emoji sequence
    ("é7", None, False),                # e-acute is \w: no boundary before 7
]


def selftest() -> dict:
    rows, ok = [], True
    for text, want_score, want_strict in SYNTHETIC:
        got_s, got_st = parse_score(text), strict(text)
        good = got_s == want_score and got_st == want_strict
        ok &= good
        rows.append({"text_repr": repr(text), "codepoints": [f"U+{ord(ch):04X}" for ch in text],
                     "frozen_parser_score": got_s, "strict": got_st, "expected_score": want_score,
                     "expected_strict": want_strict, "passed": good})
    # strict implies parser-accepted with the literal value, on every synthetic input
    for text, _, _ in SYNTHETIC:
        if strict(text):
            assert parse_score(text) == int(text.strip())
    return {"all_passed": bool(ok), "strict_regex": STRICT_RE, "n_cases": len(rows), "cases": rows}


def cmd_selftest() -> None:
    res = selftest()
    _new("R7S_SELFTEST.json", {"created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **res})
    assert res["all_passed"], [c for c in res["cases"] if not c["passed"]]


# ---------------------------------------------------------------- development inspection
def cmd_dev_inspection() -> None:
    recs = [json.loads(l) for l in open(DEV_RECORDS)]
    order = _order(recs)
    t = tally(recs)
    examples = defaultdict(list)
    for line_no, r in enumerate(recs, 1):
        for k, (txt, s) in enumerate(zip(r["decision_texts"], r["scores"])):
            if s is not None and not strict(txt) and len(examples[r["setting"]]) < N_EXAMPLES_PER_SETTING:
                m = re.search(r"\b(10|[0-9])\b", txt)
                examples[r["setting"]].append({
                    "record_id": f"{r['task_id']}|r{r['rendering_id']}|{r['setting']}|rep{r['replicate']}|I{k + 1}",
                    "dev_records_line": line_no, "role_index": k, "extracted_score": s,
                    "match_span": [m.start(1), m.end(1)], "context_repr": repr(txt[max(0, m.start(1) - 25):m.end(1) + 25]),
                    "decision_text_repr": repr(txt)})
    # primary-unchanged checks against the saved development artefacts
    ref = json.loads((R7OUT / "R7_GRID_REFINEMENT.json").read_text())
    for rk, v in ref["dev_counts_by_rho"].items():
        sid = next(s for s in order if repr(next(r["rho"] for r in recs if r["setting"] == s)) == rk)
        assert (t[sid]["workflows_valid_primary"], t[sid]["workflows"]) == (v["n_valid"], v["n"]), sid
    summ = json.loads((R7OUT / "R7_DEV_SUMMARY_after_refinement.json").read_text())["settings"]
    for sid in order:
        assert t[sid]["primary_R_valid"] == summ[sid]["utility"]["R_valid"], sid
        assert t[sid]["primary_parser_acceptance_rate"] == summ[sid]["utility"]["R_parse"], sid
    out = {"created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "status": "R7S development inspection (descriptive); motivated the supplementary amendment",
           "dev_records": str(DEV_RECORDS), "dev_records_sha256": sha_file(DEV_RECORDS), "n_records": len(recs),
           "text_field": "decision_texts[k] (exactly the string passed to workflow.parse_score)",
           "strict_regex": STRICT_RE, "settings_order": order,
           "by_setting": {s: t[s] for s in order},
           "by_setting_replicate": {k: v for k, v in sorted(t.items()) if "|rep" in k},
           "examples_parser_accepted_not_strict": dict(examples),
           "primary_unchanged_checks": {
               "stored_scores_equal_frozen_parser_on_stored_text": True,
               "valid_decision_equal_frozen_decide": True,
               "refinement_counts_reproduced": True,
               "dev_summary_after_refinement_R_valid_and_R_parse_reproduced": True}}
    _new("R7S_DEV_FORMAT_INSPECTION.json", out)


# ---------------------------------------------------------------- amendment + binding
DEFINITIONS = {
    "strict_format_output": "re.fullmatch(r'(?:10|[0-9])', text.strip()) is not None, where text is decision_texts[k], the "
                            "decoded decision-agent output (tok.decode(gen, skip_special_tokens=True)) that the frozen "
                            "parser workflow.parse_score receives. [0-9] is ASCII; str.strip() removes Unicode whitespace.",
    "strict_score_format_rate": "per setting (and per setting x replicate): strict-format outputs / candidate outputs, "
                                "candidate outputs = 5 roles x workflows",
    "strict_format_decision_rate": "per setting (and per setting x replicate): workflows with >= 2 strict-format outputs / "
                                   "workflows (mirrors the frozen invalid-decision rule's >= 2 parseable scores)",
    "reported_alongside": "counts of parser-accepted, strict, parser-accepted-but-not-strict outputs, and workflows valid "
                          "under the primary rule but with < 2 strict outputs",
    "inference": "none; point estimates and counts only (no tests, intervals or multiplicity adjustment)",
}
NON_INFLUENCE = [
    "The primary parser (workflow.parse_score), the invalid-decision rule (workflow.decide) and every primary R7 metric "
    "(R_parse, R_valid, Hit@2, ExactSet, Recall@2, C0 agreement) are unchanged and remain primary.",
    "The diagnostic plays no role in the grid refinement (already completed and bound by R7_GRID_REFINEMENT.json / "
    "R7_SELECTED_GRID.json), in candidate-operating-point selection (config_r7.CANDIDATE_RULE, unchanged), or in the LR / "
    "R1 Holm families (K = 12, unchanged).",
    "No declared R7 file (code, specification, declaration, refinement, selected grid) is edited.",
    "No setting, threshold or analysis is changed in response to evaluation outcomes; the diagnostic is reported "
    "separately from the primary metrics.",
]


def r7_artefact_hashes() -> dict:
    h = {f"r7_results/{f}": sha_file(R7OUT / f) for f in ("PRE_R7_DECLARATION.json", "R7_GRID_REFINEMENT.json",
                                                         "R7_SELECTED_GRID.json", "R7_DEV_SUMMARY.json",
                                                         "R7_DEV_SUMMARY_after_refinement.json", "R7_PRECHECK.json",
                                                         "R7_ENGINEERING_REPORT.json", "REVISION_R7_SMALL_NOISE_SPEC.md")}
    h["r7_raw/R7_DEV_RECORDS.jsonl"] = sha_file(DEV_RECORDS)
    h["hist/workflow.py"] = sha_file(E2E / "workflow.py")
    return h


def cmd_write_amendment() -> None:
    assert not (R7OUT / "FROZEN_R7.json").exists(), "the amendment must precede the R7 freeze"
    assert not _eval_records_exist(), "the amendment must precede every evaluation record"
    for f in ("R7S_SELFTEST.json", "R7S_DEV_FORMAT_INSPECTION.json"):
        assert (OUT / f).exists(), f"run the {f} step first"
    st = json.loads((OUT / "R7S_SELFTEST.json").read_text())
    assert st["all_passed"]
    decl = json.loads((R7OUT / "PRE_R7_DECLARATION.json").read_text())
    _new("R7S_AMENDMENT.json", {
        "amendment": "R7S-1 supplementary descriptive format diagnostic",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "timing": {"after_r7_declaration_utc": decl["declared_utc"],
                   "after": "development run, one-round refinement and development run on the added points",
                   "before": "FROZEN_R7.json (freeze_r7.py --confirm-freeze) and any evaluation-family release or scoring",
                   "evaluation_records_exist": False, "frozen_r7_exists": False},
        "motivation": "Inspection of DEVELOPMENT decision outputs after the declaration showed that, at several nonzero "
                      "settings, outputs accepted by the frozen first-match parser were not bare scores (a score digit "
                      "extracted from longer, often degenerate text), so primary R_valid can overstate how often the "
                      "decision agent produced a usable score. See R7S_DEV_FORMAT_INSPECTION.json.",
        "status": "supplementary, descriptive, development-informed; not part of the original declaration",
        "definitions": DEFINITIONS, "non_influence": NON_INFLUENCE,
        "binding": "R7S_FREEZE_BINDING.json, written by --bind after freeze_r7.py --confirm-freeze and before any evaluation "
                   "record, records sha256(FROZEN_R7.json) (verified by freeze_r7.verify(), unmodified) together with the "
                   "sha256 of this amendment and of the analysis script. FROZEN_R7.json itself cannot list these files "
                   "without editing the declared freeze_r7.py, which this amendment does not do.",
        "analysis_script": str(Path(__file__).resolve()), "analysis_script_sha256": sha_file(__file__),
        "selftest_sha256": sha_file(OUT / "R7S_SELFTEST.json"),
        "dev_inspection_sha256": sha_file(OUT / "R7S_DEV_FORMAT_INSPECTION.json"),
        "r7_artefacts_at_amendment": r7_artefact_hashes()})


def _check_amendment() -> dict:
    am = json.loads((OUT / "R7S_AMENDMENT.json").read_text())
    assert am["analysis_script_sha256"] == sha_file(__file__), "analysis script changed since the amendment"
    assert am["selftest_sha256"] == sha_file(OUT / "R7S_SELFTEST.json")
    assert am["dev_inspection_sha256"] == sha_file(OUT / "R7S_DEV_FORMAT_INSPECTION.json")
    assert am["r7_artefacts_at_amendment"] == r7_artefact_hashes(), "an R7 artefact changed since the amendment"
    return am


def cmd_bind() -> None:
    import freeze_r7
    assert not _eval_records_exist(), "the binding must precede every evaluation record"
    fz = freeze_r7.verify()                                  # the existing verifier, unmodified
    _check_amendment()
    assert fz["bound_artefacts_sha256"]["declaration"] == sha_file(R7OUT / "PRE_R7_DECLARATION.json")
    _new("R7S_FREEZE_BINDING.json", {
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "frozen_r7_sha256": fz["freeze_sha256"], "frozen_r7_utc": fz["frozen_utc"],
        "final_rho_grid_repr": fz["final_rho_grid_repr"], "K_nonzero_settings": fz["K_nonzero_settings"],
        "amendment_sha256": sha_file(OUT / "R7S_AMENDMENT.json"), "analysis_script_sha256": sha_file(__file__),
        "evaluation_records_exist": False,
        "statement": "binds the R7S supplementary amendment and script to this R7 freeze; the freeze and its verifier are "
                     "unchanged; the diagnostic is descriptive and does not enter any primary analysis"})


def cmd_eval() -> None:
    import freeze_r7
    fz = freeze_r7.verify()
    _check_amendment()
    b = json.loads((OUT / "R7S_FREEZE_BINDING.json").read_text())
    assert b["frozen_r7_sha256"] == fz["freeze_sha256"] and b["amendment_sha256"] == sha_file(OUT / "R7S_AMENDMENT.json")
    assert b["analysis_script_sha256"] == sha_file(__file__)
    merged = RAWREC / "R7_EVAL_RECORDS.jsonl"
    assert merged.exists(), "run aggregate_r7.py first (it writes the merged evaluation records)"
    recs = [json.loads(l) for l in open(merged)]
    assert {r["frozen_r7_sha256"] for r in recs} == {fz["freeze_sha256"]}
    settings = R.settings_from_grid(fz["final_rho_grid"])
    n_expected = 240 * sum(len(s["replicates"]) for s in settings)
    assert len({(r["task_id"], r["rendering_id"], r["setting"], r["replicate"]) for r in recs}) == len(recs) == n_expected
    t = tally(recs)
    order = [s["id"] for s in settings]
    _new("R7S_EVAL_FORMAT_DIAGNOSTIC.json", {
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "status": "SUPPLEMENTARY, descriptive (R7S-1); reported separately from the primary parser-based metrics, which "
                  "are unchanged and are in R7_UTILITY_RESULTS.json",
        "frozen_r7_sha256": fz["freeze_sha256"], "eval_records_sha256": sha_file(merged), "n_records": len(recs),
        "definitions": DEFINITIONS, "settings_order": order,
        "by_setting": {s: t[s] for s in order},
        "by_setting_replicate": {k: v for k, v in sorted(t.items()) if "|rep" in k}})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    for f in ("selftest", "dev_inspection", "write_amendment", "bind", "eval"):
        g.add_argument("--" + f.replace("_", "-"), action="store_true")
    a = ap.parse_args()
    {"selftest": cmd_selftest, "dev_inspection": cmd_dev_inspection, "write_amendment": cmd_write_amendment,
     "bind": cmd_bind, "eval": cmd_eval}[next(k for k, v in vars(a).items() if v)]()
