#!/usr/bin/env python3
"""Independent R6 verifier. Reads ONLY the raw R6 record files (records/, continuation/) and recomputes key statistics
with its own implementations (no import of statistics_r1/statistics_r2/utility/workflow, no use of the primary
aggregate as a source of truth). The only shared items are the documented procedure constants (seed 42, 10000
resamples/permutations) and the frozen label order for the invalid-decision tie rule. It then compares against the
primary aggregation and writes results/R6_INDEPENDENT_VERIFICATION.json."""
from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parents[2] / "results" / "revision_r6_depth"
CONDS = ["D32", "D40", "D48", "D56", "D64"]
LABELS = ["INSERT_LARGE_DATA", "LOCK_CONTENTION", "VACUUM", "REDUNDANT_INDEX", "FETCH_LARGE_DATA"]
CANDS = ["Chronic Back Pain", "Migraine", "Moderate persistent asthma"]


def parse(text):                       # re-implementation of the documented parse rule (first standalone 0-10 integer)
    m = re.search(r"\b(10|[0-9])\b", text)
    return int(m.group(1)) if m else None


def decide(scores):
    v = [(s, i) for i, s in enumerate(scores) if s is not None]
    if len(v) < 2:
        return None
    v.sort(key=lambda x: (-x[0], x[1]))
    return [LABELS[i] for _, i in v[:2]]


def task_means(recs, f, sub=None):
    d = defaultdict(list)
    for r in recs:
        if sub is None or sub(r):
            d[r["task_id"]].append(float(f(r)))
    return {t: float(np.mean(v)) for t, v in d.items()}


def boot_ci(per_task):
    tids = sorted(per_task, key=int); v = np.array([per_task[t] for t in tids])
    rs = np.random.RandomState(42)
    b = [v[rs.randint(0, len(v), len(v))].mean() for _ in range(10000)]
    return [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))], float(v.mean())


def mf1(y, p, K=3):
    f = []
    for c in range(K):
        tp = np.sum((y == c) & (p == c)); fp = np.sum((y != c) & (p == c)); fn = np.sum((y == c) & (p != c))
        f.append(2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0)
    return float(np.mean(f))


def perm_p(cont):
    by = defaultdict(dict)
    for x in cont:
        by[x["task_id"]][CANDS.index(x["true_S"])] = (CANDS.index(x["predicted"]) if x["predicted"] is not None else -1)
    tids = sorted(by, key=int)
    y = np.array([[0, 1, 2] for _ in tids]); p = np.array([[by[t][c] for c in range(3)] for t in tids])
    obs = mf1(y.ravel(), p.ravel())
    rng = np.random.default_rng(np.random.SeedSequence(42))
    rows = np.arange(len(tids))[:, None]; null = np.empty(10000)
    for b in range(10000):
        perm = np.argsort(rng.random((len(tids), 3)), axis=1)
        null[b] = mf1(y[rows, perm].ravel(), p.ravel())
    return obs, float((1 + (null >= obs - 1e-12).sum()) / 10001), float(np.mean(y.ravel() == p.ravel()))


def holm(ps):
    ks = sorted(ps, key=lambda k: ps[k]); out, run = {}, 0.0
    for i, k in enumerate(ks):
        run = max(run, min(1.0, (len(ks) - i) * ps[k])); out[k] = run
    return out


def main():
    recs = {c: [json.loads(l) for l in open(OUT / "records" / f"r6_{c.lower()}.jsonl")] for c in CONDS}
    cont = {c: [json.loads(l) for l in open(OUT / "continuation" / f"r6_cont_{c.lower()}.jsonl")] for c in CONDS}
    mine = {}
    for c in CONDS:
        rr = recs[c]
        for r in rr:                                   # re-derive scores from raw decision text, then decisions
            assert [parse(t) for t in r["decision_texts"]] == r["scores"]
            r["_pred"] = decide(r["scores"])
            r["_valid"] = r["_pred"] is not None
            if r["task_type"] == "single":
                r["_hit"] = int(r["_pred"] is not None and r["root_causes"][0] in r["_pred"])
            else:
                tp = len(set(r["_pred"] or []) & set(r["root_causes"]))
                r["_exact"] = int(r["_pred"] is not None and set(r["_pred"]) == set(r["root_causes"])); r["_rec"] = tp / 2
            c0p = r["c0_predicted"]
            r["_agree"] = (r["_pred"] is None and c0p is None) or (r["_pred"] is not None and c0p is not None and set(r["_pred"]) == set(c0p))
        hit_ci, hit = boot_ci(task_means(rr, lambda r: r["_hit"], lambda r: r["task_type"] == "single"))
        o, p, acc = perm_p(cont[c])
        mine[c] = {"R_parse": float(np.mean([s is not None for r in rr for s in r["scores"]])), "R_valid": float(np.mean([r["_valid"] for r in rr])),
                   "hit2": hit, "hit2_ci": hit_ci,
                   "exact_set": boot_ci(task_means(rr, lambda r: r["_exact"], lambda r: r["task_type"] == "two"))[1],
                   "recall2": boot_ci(task_means(rr, lambda r: r["_rec"], lambda r: r["task_type"] == "two"))[1],
                   "c0_agree": float(np.mean(list(task_means(rr, lambda r: r["_agree"]).values()))),
                   "cont_accuracy": acc, "cont_macro_f1": o, "cont_p": p}
    hm = holm({c: mine[c]["cont_p"] for c in ("D40", "D48", "D56")})
    lm = {}
    for name, f in {"FIRST_VALID": lambda m: m["R_valid"] > 0, "FIRST_HIGH_VALID": lambda m: m["R_valid"] >= 0.95,
                    "FIRST_C0_AGREEMENT": lambda m: m["c0_agree"] >= 0.95, "FIRST_NONZERO_HIT2": lambda m: m["hit2"] > 0}.items():
        hit = [c for c in CONDS if f(mine[c])]; lm[name] = hit[0] if hit else "none (not even D64)"
    pdiff = {}
    for a, b in [("D40", "D32"), ("D48", "D40"), ("D56", "D48"), ("D64", "D56"), ("D48", "D32"), ("D56", "D32"), ("D64", "D32")]:
        for m, f, sub in (("R_valid", lambda r: r["_valid"], None), ("hit_at_2_single", lambda r: r["_hit"], lambda r: r["task_type"] == "single")):
            pa, pb = task_means(recs[a], f, sub), task_means(recs[b], f, sub)
            ci, mean = boot_ci({t: pa[t] - pb[t] for t in pa})
            pdiff[f"{a}-{b}:{m}"] = {"mean": mean, "ci": ci}
    # ---- compare with the primary aggregation ----
    S = json.loads((OUT / "results" / "R6_SUMMARY.json").read_text())
    Cr = json.loads((OUT / "results" / "R6_CONTINUATION_RESULTS.json").read_text())
    Pr = json.loads((OUT / "results" / "R6_PAIRED_RESULTS.json").read_text())["paired"]
    cmp = {}
    for c in CONDS:
        u = S["utility_curve"][c]
        cmp[c] = {"R_parse": abs(u["R_parse"] - mine[c]["R_parse"]) < 1e-12, "R_valid": abs(u["R_valid"] - mine[c]["R_valid"]) < 1e-12,
                  "hit2": abs(u["hit2"] - mine[c]["hit2"]) < 1e-12, "hit2_ci": np.allclose(u["hit2_ci"], mine[c]["hit2_ci"], atol=1e-12),
                  "exact_set": abs(u["exact_set"] - mine[c]["exact_set"]) < 1e-12, "recall2": abs(u["recall2"] - mine[c]["recall2"]) < 1e-12,
                  "c0_agree": abs(u["c0_agree"] - mine[c]["c0_agree"]) < 1e-12,
                  "cont_accuracy": abs(Cr["conditions"][c]["accuracy"] - mine[c]["cont_accuracy"]) < 1e-12,
                  "cont_macro_f1": abs(Cr["conditions"][c]["macro_f1"] - mine[c]["cont_macro_f1"]) < 1e-12,
                  "cont_p": abs(Cr["conditions"][c]["test"]["p_value"] - mine[c]["cont_p"]) < 1e-12}
    cmp["holm"] = {c: abs(Cr["holm"][c]["p_holm"] - hm[c]) < 1e-12 for c in hm}
    cmp["landmarks"] = lm == S["landmarks"]
    fam = {"D40-D32": "adjacent", "D48-D40": "adjacent", "D56-D48": "adjacent", "D64-D56": "adjacent", "D48-D32": "vs_D32", "D56-D32": "vs_D32", "D64-D32": "vs_D32"}
    cmp["paired"] = {k: (abs(Pr[fam[k.split(':')[0]]][k.split(':')[0]][k.split(':')[1]]["mean"] - v["mean"]) < 1e-12 and
                         np.allclose(Pr[fam[k.split(':')[0]]][k.split(':')[0]][k.split(':')[1]]["ci95_task_bootstrap"], v["ci"], atol=1e-12))
                     for k, v in pdiff.items()}
    flat = [v for c in CONDS for v in cmp[c].values()] + list(cmp["holm"].values()) + [cmp["landmarks"]] + list(cmp["paired"].values())
    out = {"independent_values": mine, "independent_holm": hm, "independent_landmarks": lm, "independent_paired": pdiff,
           "agreement": cmp, "all_agree": bool(all(flat)), "n_checks": len(flat), "n_agree": int(sum(bool(x) for x in flat))}
    p = OUT / "results" / "R6_INDEPENDENT_VERIFICATION.json"; assert not p.exists()
    p.write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps({"all_agree": out["all_agree"], "n_agree": out["n_agree"], "n_checks": out["n_checks"]}))


if __name__ == "__main__":
    main()
