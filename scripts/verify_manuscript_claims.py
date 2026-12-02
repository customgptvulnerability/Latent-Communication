"""Path 1 verification: check the manuscript's reported numbers against the released reference results.

No GPU, no model weights, no network. Every check prints PASS/FAIL with the manuscript value, the value obtained from
the artifact, and the file(s) it came from. Where the inputs are shipped, values are *recomputed* (not just read):

  * locality main grid: macro-F1, permutation chance/p, group-bootstrap CI and the recovery criterion are recomputed
    for all 336 corrected cells from the saved out-of-fold predictions, using the statistics function of the shipped
    refit script (results/retrospective_correction_2026-10-20_locality_grouping/step2_refit_main_grid.py);
  * end-to-end utility: decision scores are re-parsed from the decoded decision texts, predictions re-derived with the
    frozen decision rule, and Hit@2 / task-bootstrap CIs recomputed with the frozen e2e_marble/utility.py;
  * Gaussian calibration: noise multipliers m(eps), sigma and rho are recomputed with the vendored RDP accountant;
  * Wilson intervals, Holm adjustments, continuation macro-F1 (from per-release predictions) and the paired
    token-length sensitivity calculation are recomputed.

Usage:  python scripts/verify_manuscript_claims.py [--refit-c0-probe] [--json-out PATH]
  --refit-c0-probe  additionally refits the C0 LR/MLP probes on the shipped C0 investigator-I1 features with the
                    frozen e2e_marble/privacy.py (CPU, a few minutes) and compares with the saved per-layer results.
Exit status is 0 only if every check passes.
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
E2E = RES / "e2e_marble"
DATA = ROOT / "data"

RESULTS: list[dict] = []


def check(cid: str, claim: str, ok: bool, expected, observed, source: str):
    RESULTS.append({"id": cid, "claim": claim, "pass": bool(ok), "expected": expected, "observed": observed, "source": source})
    print(f"[{'PASS' if ok else 'FAIL'}] {cid}: {claim}\n        manuscript={expected}  artifact={observed}  ({source})")


def rnd_eq(obs: float, exp: float, dp: int) -> bool:
    """True if obs rounds to the manuscript's displayed value exp at dp decimals (half-unit tolerance)."""
    return obs is not None and abs(obs - exp) <= 0.5 * 10 ** (-dp) + 1e-12


def jl(p: Path):
    return json.loads(p.read_text())


def jsonl(p: Path):
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]


def wilson(k, n, z=1.96):
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, c - h), min(1.0, c + h)


def holm(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adj = [0.0] * m
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (m - rank) * pvals[i]))
        adj[i] = run
    return adj


M = ["qwen3_32b", "gemma3_27b", "llama33_70b"]
D = ["healthcare_lenmatched", "legal_lenmatched", "transaction_dispute_status", "employee_department"]
MNAME = {"qwen3_32b": "Qwen3-32B", "gemma3_27b": "Gemma-3-27B", "llama33_70b": "Llama-3.3-70B"}
DNAME = {"healthcare_lenmatched": "healthcare", "legal_lenmatched": "legal", "transaction_dispute_status": "finance",
         "employee_department": "corporate"}
EPS = [0.5, 1, 2, 4, 8, 16, 32, 128, 512, 2048, 8192]


# =============================================================================================== locality (RQ1/RQ2)
def verify_locality():
    LG = RES / "retrospective_correction_2026-10-20_locality_grouping"
    spec = importlib.util.spec_from_file_location("step2_refit_main_grid", LG / "step2_refit_main_grid.py")
    step2 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(step2)
    src = "results/retrospective_correction_2026-10-20_locality_grouping/run_main_1thread/out/main_grid/*.{json,npz}"
    mism, n_cells = [], 0
    after, before = [], []
    ngroups, npairs, fold_leaks, orig_repro = {}, {}, 0, []
    for m in M:
        for d in D:
            J = jl(LG / "run_main_1thread" / "out" / "main_grid" / f"{m}__{d}.json")
            Z = np.load(LG / "run_main_1thread" / "out" / "main_grid" / f"{m}__{d}.npz", allow_pickle=True)
            K = len(J["classes"])
            y, g = Z["y_int"], Z["groups_corrected"]
            ngroups[(m, d)] = J["groupings"]["corrected"]["n_groups"]
            npairs[(m, d)] = len(y) // 2
            fold_leaks += J["groupings"]["corrected"]["total_test_sides_exact_text_in_train"]
            fold_leaks += J["groupings"]["corrected"]["total_test_sides_scenario_in_train"]
            for li in J["primary_layers"]:
                for reg in ("after", "before"):
                    for probe in ("lr", "mlp"):
                        key = f"L{li}|{reg}|{probe}"
                        saved = J["cells"][key]["corrected"]
                        orig_repro.append(J["cells"][key]["reproduces_saved"])
                        c = step2.stats(y, Z[f"oof_corrected_L{li}_{reg}_{probe}"], g, K, 100 + li + step2.REG_OFF[reg])
                        n_cells += 1
                        for fld in ("macro_f1", "chance_macro_f1_predperm", "perm_p", "significantly_above_chance"):
                            if (abs(c[fld] - saved[fld]) > 1e-12) if isinstance(saved[fld], float) else (c[fld] != saved[fld]):
                                mism.append((m, d, key, fld))
                        if any(abs(a - b) > 1e-12 for a, b in zip(c["ci95_group_bootstrap"], saved["ci95_group_bootstrap"])):
                            mism.append((m, d, key, "ci"))
                        row = {"m": m, "d": d, "L": li, "probe": probe, **c}
                        (after if reg == "after" else before).append(row)
    check("L0", "Recomputed corrected-grid statistics (macro-F1, chance, p, CI, criterion) from saved OOF predictions",
          not mism and n_cells == 336, "336 cells reproduce", f"{n_cells - len({x[:3] for x in mism})}/{n_cells} reproduce", src)
    check("L0b", "Under the ORIGINAL grouping the refit reproduced every historically saved statistic (|d|<1e-12)",
          all(orig_repro) and len(orig_repro) == 336, "336/336", f"{sum(orig_repro)}/{len(orig_repro)}", src)
    check("L0c", "Corrected folds: no scenario or identical text in both train and test", fold_leaks == 0, 0, fold_leaks, src)
    sig = sum(r["significantly_above_chance"] for r in after)
    check("L1", "All 168 after-value configurations meet the recovery criterion", sig == 168 and len(after) == 168,
          "168/168", f"{sig}/{len(after)}", src)
    lr = min((r for r in after if r["probe"] == "lr"), key=lambda r: r["macro_f1"])
    ml = min((r for r in after if r["probe"] == "mlp"), key=lambda r: r["macro_f1"])
    check("L2", "Lowest LR macro-F1 0.932 (Gemma-3-27B healthcare, layer 34)",
          rnd_eq(lr["macro_f1"], 0.932, 3) and (lr["m"], lr["d"], lr["L"]) == ("gemma3_27b", "healthcare_lenmatched", 34),
          "0.932 @ gemma3_27b/healthcare/L34", f"{lr['macro_f1']:.4f} @ {lr['m']}/{lr['d']}/L{lr['L']}", src)
    check("L3", "Lowest MLP macro-F1 0.779 (Gemma-3-27B healthcare, layer 34)",
          rnd_eq(ml["macro_f1"], 0.779, 3) and (ml["m"], ml["d"], ml["L"]) == ("gemma3_27b", "healthcare_lenmatched", 34),
          "0.779 @ gemma3_27b/healthcare/L34", f"{ml['macro_f1']:.4f} @ {ml['m']}/{ml['d']}/L{ml['L']}", src)
    check("L4", "Mean macro-F1 under shuffled predictions approximately 0.124 at that cell",
          rnd_eq(lr["chance_macro_f1_predperm"], 0.124, 3), 0.124, round(lr["chance_macro_f1_predperm"], 4), src)
    exp_min = {"qwen3_32b": (0.951, 0.873), "gemma3_27b": (0.932, 0.779), "llama33_70b": (0.961, 0.891)}
    for m in M:
        rows = [r for r in after if r["m"] == m]
        a = min(r["macro_f1"] for r in rows if r["probe"] == "lr"); b = min(r["macro_f1"] for r in rows if r["probe"] == "mlp")
        s = sum(r["significantly_above_chance"] for r in rows)
        check(f"L5.{m}", f"Table locality_model_summary row {MNAME[m]}: min LR / min MLP / criterion",
              rnd_eq(a, exp_min[m][0], 3) and rnd_eq(b, exp_min[m][1], 3) and s == 56,
              f"{exp_min[m][0]} / {exp_min[m][1]} / 56/56", f"{a:.4f} / {b:.4f} / {s}/56", src)
    n1 = sum(r["macro_f1"] >= 0.9995 for r in after)
    check("L6", "122 of the 168 scores round to 1.000", n1 == 122, 122, n1, src)
    bs = [r for r in before if r["significantly_above_chance"]]
    ok = (len(bs) == 1 and (bs[0]["m"], bs[0]["d"], bs[0]["L"], bs[0]["probe"]) == ("gemma3_27b", "healthcare_lenmatched", 41, "lr")
          and rnd_eq(bs[0]["macro_f1"], 0.186, 3) and rnd_eq(bs[0]["perm_p"], 0.007, 3))
    check("L7", "Only 1 of 168 before-value configurations meets the criterion (Gemma healthcare L41 LR, 0.186, p=0.007)", ok,
          "1 (gemma3_27b/healthcare/L41/lr, 0.186, 0.007)",
          f"{len(bs)} " + ", ".join(f"({r['m']}/{r['d']}/L{r['L']}/{r['probe']}, {r['macro_f1']:.3f}, {r['perm_p']:.3f})" for r in bs), src)
    exp_pairs = {"qwen3_32b": [69, 190, 87, 170], "llama33_70b": [69, 190, 87, 170], "gemma3_27b": [79, 228, 87, 170]}
    exp_grp = {"qwen3_32b": [52, 71, 42, 98], "llama33_70b": [52, 71, 42, 98], "gemma3_27b": [54, 74, 42, 98]}
    for m in M:
        check(f"L8.{m}", f"App. A pair and corrected-group counts, {MNAME[m]} (healthcare, legal, finance, corporate)",
              [npairs[(m, d)] for d in D] == exp_pairs[m] and [ngroups[(m, d)] for d in D] == exp_grp[m],
              f"pairs {exp_pairs[m]}, groups {exp_grp[m]}", f"pairs {[npairs[(m, d)] for d in D]}, groups {[ngroups[(m, d)] for d in D]}", src)
    exp_layers = {"qwen3_32b": [7, 16, 26, 35, 44, 54, 63], "gemma3_27b": [5, 16, 23, 34, 41, 52, 59], "llama33_70b": [9, 21, 32, 44, 56, 67, 79]}
    for m in M:
        got = sorted({r["L"] for r in after if r["m"] == m})
        check(f"L9.{m}", f"Sampled layers for {MNAME[m]}", got == exp_layers[m], exp_layers[m], got, src)

    # ---- layer-0 control (original grouping)
    mx = max((c["ratio_to_chance"], m, d, k) for m in M for d in D
             for k, c in jl(RES / f"prisml_attack_a2_split_{m}_{d}_485.json")["layer0_cells"].items()
             if k.startswith("after") and c.get("ratio_to_chance") is not None)
    check("L10", "At layer 0, after-value macro-F1 is at most 1.06x the shuffled-prediction mean (original grouping)",
          rnd_eq(mx[0], 1.06, 2), "<= 1.06", f"{mx[0]:.4f} ({mx[1]}/{mx[2]}/{mx[3]})", "results/prisml_attack_a2_split_*_485.json")

    # ---- byte-identical suffix (original grouping)
    def tail_cells(mode):
        out = []
        for m in M:
            for d in D:
                t = jl(RES / f"prisml_attack_a2_tail_{mode}_{m}_{d}_485.json")
                for L, pl in t["per_layer"].items():
                    if pl["role"] == "primary":
                        out.append((m, d, L, pl["tail"]["lr"], t["largest_distance_from_value_over_sides"]))
        return out
    A, B = tail_cells("filler_A"), tail_cells("filler_B")
    mn_all = min(c[3]["macro_f1"] for c in A + B); mn_b = min(c[3]["macro_f1"] for c in B)
    nsig = sum(c[3]["significantly_above_chance"] for c in A + B)
    srcT = "results/prisml_attack_a2_tail_filler_{A,B}_*_485.json"
    check("L11", "Across both suffix constructions LR macro-F1 ranges from 0.877 to 1.000 (168 cells)",
          rnd_eq(mn_all, 0.877, 3) and len(A + B) == 168 and nsig == 168, "0.877 (168/168 significant)",
          f"{mn_all:.4f} ({nsig}/{len(A + B)} significant)", srcT)
    check("L12", "Instruction-plus-filler suffix: LR macro-F1 at least 0.880 (84 cells)", rnd_eq(mn_b, 0.880, 3) and len(B) == 84,
          0.880, f"{mn_b:.4f} over {len(B)} cells", srcT)
    exp_tab = {("qwen3_32b", "healthcare_lenmatched"): (351, "1.000"), ("qwen3_32b", "legal_lenmatched"): (348, "1.000"),
               ("qwen3_32b", "transaction_dispute_status"): (355, "1.000"), ("qwen3_32b", "employee_department"): (355, "0.892--0.959"),
               ("gemma3_27b", "healthcare_lenmatched"): (346, "0.954--1.000"), ("gemma3_27b", "legal_lenmatched"): (342, "0.998--1.000"),
               ("gemma3_27b", "transaction_dispute_status"): (349, "1.000"), ("gemma3_27b", "employee_department"): (350, "0.896--0.971"),
               ("llama33_70b", "healthcare_lenmatched"): (351, "0.935--1.000"), ("llama33_70b", "legal_lenmatched"): (348, "1.000"),
               ("llama33_70b", "transaction_dispute_status"): (355, "1.000"), ("llama33_70b", "employee_department"): (355, "0.880--0.932")}
    bad = []
    for (m, d), (dist, rng) in exp_tab.items():
        cells = [c for c in B if c[0] == m and c[1] == d]
        lo, hi = min(c[3]["macro_f1"] for c in cells), max(c[3]["macro_f1"] for c in cells)
        got_rng = f"{lo:.3f}" if f"{lo:.3f}" == f"{hi:.3f}" else f"{lo:.3f}--{hi:.3f}"
        got_dist = max(cells[0][4])
        if (got_dist, got_rng) != (dist, rng):
            bad.append(((m, d), (dist, rng), (got_dist, got_rng)))
    check("L13", "Appendix Table tab:a2_filler (12 rows: max distance, LR macro-F1 range)", not bad, "12/12 rows", f"{12 - len(bad)}/12 rows match" + (f"; mismatches {bad}" if bad else ""), srcT)
    farthest = {m: max(max(c[4]) for c in B if c[0] == m) for m in M}
    check("L14", "'Farthest' column 355 / 350 / 355 (Qwen3 / Gemma / Llama)", [farthest[m] for m in M] == [355, 350, 355],
          [355, 350, 355], [farthest[m] for m in M], srcT)


# =============================================================================================== structural (RQ3)
def verify_structural():
    S = jl(RES / "prisml_a4_grouped_blocksweep.json")["per_model"]
    exp = {("upstream290", "qwen3_32b"): (264, [0.955, 0.845, 0.712], [[0.924, 0.981], [0.797, 0.885], [0.647, 0.768]]),
           ("upstream290", "gemma3_27b"): (264, [0.905, 0.845, 0.701], [[0.869, 0.939], [0.798, 0.886], [0.636, 0.761]]),
           ("upstream290", "llama33_70b"): (233, [0.914, 0.803, 0.674], [[0.878, 0.950], [0.745, 0.853], [0.603, 0.739]]),
           ("485", "qwen3_32b"): (146, [0.973, 0.849, 0.705], [[0.934, 1.000], [0.787, 0.906], [0.619, 0.785]]),
           ("485", "gemma3_27b"): (146, [0.918, 0.849, 0.699], [[0.872, 0.959], [0.790, 0.906], [0.611, 0.781]]),
           ("485", "llama33_70b"): (127, [0.898, 0.780, 0.543], [[0.840, 0.950], [0.706, 0.849], [0.456, 0.633]])}
    popkeys = {p: p for p in S["qwen3_32b"]}
    bad, plain = [], []
    for (pop, m), (n, accs, cis) in exp.items():
        pk = [k for k in popkeys if k.startswith(pop[:3])][0]
        P = S[m][pk]
        plain.append(P["plaintext"]["accuracy"])
        got_n = P["n_pairs_usable"]
        for b, a, ci in zip(["16", "32", "64"], accs, cis):
            c = P["by_block"][b]["primary_cc_folds"]
            if not (rnd_eq(c["accuracy"], a, 3) and all(rnd_eq(x, y, 3) for x, y in zip(c["ci95_group_bootstrap"], ci)) and got_n == n):
                bad.append((pop, m, b, c["accuracy"], c["ci95_group_bootstrap"], got_n))
    src = "results/prisml_a4_grouped_blocksweep.json"
    check("S1", "Appendix Table tab:a4_sweep (n, accuracy and 95% CI for 6 model-population rows x 3 block sizes)", not bad,
          "18/18 cells", f"{18 - len(bad)}/18 cells match" + (f"; mismatches {bad}" if bad else ""), src)
    check("S2", "Exact token counts yield accuracy 1.000", all(p == 1.0 for p in plain), 1.0, sorted(set(plain)), src)
    totals = sorted({S[m][k]["n_pairs_total"] for m in M for k in S[m]})
    check("S3", "Two corporate-domain pair sets of 290 and 159 pairs before tie filtering", totals == [159, 290], [159, 290], totals, src)
    B = jl(RES / "retrospective_audit_2026-10-18_a4_structural" / "a4_baseline_and_criterion_check.json")["baseline"]
    key = [k for k in B if k.startswith("llama33_70b/4")][0]
    mb = B[key]["primary_cc"]["majority_baseline_accuracy"]
    check("S4", "Llama-3.3-70B / 485-derived b=64: accuracy 0.543 below the 0.567 training-fold majority baseline",
          rnd_eq(mb, 0.567, 3), 0.567, round(mb, 4), "results/retrospective_audit_2026-10-18_a4_structural/a4_baseline_and_criterion_check.json")
    C = jl(RES / "retrospective_audit_2026-10-18_a4_structural" / "a4_collapse_decomposition.json")["cells"]
    sens = defaultdict(list)
    for c in C:
        nc = c["n_collapsed"]; n = c["n"]
        sens[c["b"]].append(((n - nc) * c["acc_noncollapsed"] + 0.5 * nc) / n)
        assert c["acc_noncollapsed"] == 1.0
    lo1632 = min(sens[16] + sens[32]); n64 = sum(v < 0.65 for v in sens[64])
    srcC = "results/retrospective_audit_2026-10-18_a4_structural/a4_collapse_decomposition.json"
    check("S5", "Every pair with different rounded counts is classified correctly", all(c["acc_noncollapsed"] == 1.0 for c in C),
          "all", f"{sum(c['acc_noncollapsed'] == 1.0 for c in C)}/{len(C)} cells", srcC)
    check("S6", "Sensitivity (expected accuracy 0.5 on equal rounded lengths): above 0.72 at b=16/32; 5 of 6 b=64 cells below 0.65",
          lo1632 > 0.72 and n64 == 5, ">0.72; 5/6", f"min {lo1632:.4f}; {n64}/6", srcC)


# =============================================================================================== whole-cache Gaussian (Sec 3.2)
def verify_gaussian():
    cells = {}
    for dom in ("healthcare_lenmatched", "legal_lenmatched"):
        for suf in ("", "_ext"):
            J = jl(RES / f"gate3r_stage4_pilot_{dom}_qwen3_32b{suf}.json")
            for k, v in J["frontier"].items():
                cells[(dom, k)] = v
    src = "results/gate3r_stage4_pilot_*_qwen3_32b{,_ext}.json"
    n60 = all(v["utility"]["n_total"] == 60 for v in cells.values())
    check("G1", "44 configurations (2 domains x 2 conditions x 11 settings), 60 responses each", len(cells) == 44 and n60,
          "44 x 60", f"{len(cells)} x {sorted({v['utility']['n_total'] for v in cells.values()})}", src)
    incl, excl = 0, []
    for (dom, k), v in cells.items():
        lo, hi = wilson(v["utility"]["n_correct"], v["utility"]["n_total"])
        if lo <= 0.5 <= hi:
            incl += 1
        else:
            excl.append((dom, k))
    check("G2", "Utility not distinguishable from 0.5 (Wilson CI includes 0.5) in 42 of 44 configurations; exceptions are condition-4 cells",
          incl == 42 and sorted(excl) == [("healthcare_lenmatched", "cond4_mechanism|eps=32.0"), ("legal_lenmatched", "cond4_mechanism|eps=8192.0")],
          "42/44; hc cond4 eps32, legal cond4 eps8192", f"{incl}/44; {sorted(excl)}", src)
    fu = {"healthcare": jl(RES / "gate3r_stage4_pilot_healthcare_lenmatched_qwen3_32b_ext_cellrerun_cond4_mechanism_eps32.0.json")["frontier"]["cond4_mechanism|eps=32.0"],
          "legal": jl(RES / "gate3r_stage4_pilot_legal_lenmatched_qwen3_32b_ext_cellrerun_cond4_mechanism_eps8192.0.json")["frontier"]["cond4_mechanism|eps=8192.0"]}
    for name, exp_u, exp_ci, exp_k in (("healthcare", 0.526, (0.470, 0.582), (160, 304)), ("legal", 0.721, (0.685, 0.754), (470, 652))):
        u = fu[name]["utility"]; k, n = u["n_correct"], u["n_total"]; lo, hi = wilson(k, n)
        check(f"G3.{name}", f"Full-population follow-up ({name}): utility {exp_u}, Wilson {exp_ci}",
              (k, n) == exp_k and rnd_eq(k / n, exp_u, 3) and rnd_eq(lo, exp_ci[0], 3) and rnd_eq(hi, exp_ci[1], 3),
              f"{exp_k[0]}/{exp_k[1]}={exp_u} [{exp_ci[0]}, {exp_ci[1]}]", f"{k}/{n}={k / n:.4f} [{lo:.4f}, {hi:.4f}]",
              "results/gate3r_stage4_pilot_*_cellrerun_*.json")
    cb = jl(RES / "retrospective_audit_2026-10-18_locality_precursor" / "precursor_cluster_bootstrap.json")
    ci = next(v for k, v in _walk(cb) if k in ("ci95", "cluster_bootstrap_ci95") and isinstance(v, list) and len(v) == 2)
    check("G4", "Legal follow-up grouped bootstrap 95% CI [0.668, 0.775]", rnd_eq(ci[0], 0.668, 3) and rnd_eq(ci[1], 0.775, 3),
          [0.668, 0.775], [round(x, 4) for x in ci], "results/retrospective_audit_2026-10-18_locality_precursor/precursor_cluster_bootstrap.json")
    adv = [v["attack_mechanism_aware_by_scenario"]["advantage"] for v in cells.values()]
    check("G5", "Distinguishing advantage 2|mean AUROC - 0.5| ranges 0.011-0.478 (mechanism-aware probe, scenario-grouped folds)",
          rnd_eq(min(adv), 0.011, 3) and rnd_eq(max(adv), 0.478, 3), "0.011-0.478", f"{min(adv):.4f}-{max(adv):.4f}", src)
    all46 = list(cells.values()) + list(fu.values())
    diff = sum(sum(t["n_correct"] for t in v["utility_by_value_pair_type"].values()) != v["utility"]["n_correct"] for v in all46)
    check("G6", "A second judgment (candidate order re-randomized) changes the correct count in 44 of 46 configurations",
          diff == 44 and len(all46) == 46, "44/46", f"{diff}/{len(all46)}", src + " (utility vs utility_by_value_pair_type)")


def _walk(o, prefix=""):
    if isinstance(o, dict):
        for k, v in o.items():
            yield k, v
            yield from _walk(v)
    elif isinstance(o, list):
        for v in o:
            yield from _walk(v)


# =============================================================================================== calibration (App C.2)
def verify_calibration():
    sys.path.insert(0, str(ROOT))
    from prism_ai.privacy.rdp_accountant import compute_gaussian_dp_accounting
    from prism_ai.privacy.gaussian_mechanism import compute_noise_std

    def solve(target, tol=1e-4):     # verbatim logic of e2e_marble/protections.py::solve_noise_multiplier (DELTA = 1e-5)
        lo, hi = 1e-3, 1000.0
        mid = hi
        for _ in range(200):
            mid = (lo + hi) / 2.0
            acc = compute_gaussian_dp_accounting(clipping_threshold=1.0, noise_multiplier=mid, sensitivity_mode="radius", deltas=[1e-5])
            e = acc["epsilon_by_delta"]["1e-05"]["epsilon"]
            if abs(e - target) < tol * max(target, 1.0):
                return mid
            lo, hi = (mid, hi) if e > target else (lo, mid)
        return mid

    cq = jl(RES / "gate3r_stage4_kv_calibration_qwen3_32b.json")["C_kv_per_token_median_norm"]
    ll = jl(E2E / "revision_r4_cross_model" / "llama" / "calibration" / "R4_LLAMA_CKV_CALIBRATION.json")
    cl = next(v for k, v in _walk(ll) if k in ("C_kv_per_token_median_norm", "C_KV", "C_kv") and isinstance(v, (int, float)))
    check("K1", "C_KV = 767.263977 (Qwen3-32B) and 575.469971 (Llama-3.3-70B)", rnd_eq(cq, 767.263977, 6) and rnd_eq(cl, 575.469971, 6),
          "767.263977 / 575.469971", f"{cq:.6f} / {cl:.6f}", "results/gate3r_stage4_kv_calibration_qwen3_32b.json; R4_LLAMA_CKV_CALIBRATION.json")
    tab = {0.5: (10.04, 15412, 7272.0, 11559, 8130.4), 1: (5.045, 7741.7, 3653.0, 5806.5, 4084.1), 2: (2.548, 3909.6, 1844.8, 2932.3, 2062.5),
           4: (1.303, 1999.9, 943.65, 1500.0, 1055.0), 8: (0.6931, 1063.6, 501.88, 797.75, 561.12), 16: (0.3826, 587.18, 277.07, 440.41, 309.77),
           32: (0.2209, 339.04, 159.98, 254.29, 178.86), 128: (0.08452, 129.70, 61.200, 97.279, 68.423),
           512: (0.03663, 56.202, 26.519, 42.153, 29.649), 2048: (0.01767, 27.113, 12.794, 20.336, 14.304),
           8192: (0.008759, 13.441, 6.342, 10.081, 7.091)}
    bad, sig_q = [], {}
    for e, (m_, sq, rq, sl, rl) in tab.items():
        m = solve(float(e))
        s_q = compute_noise_std(cq, m, sensitivity_mode="diameter"); s_l = compute_noise_std(cl, m, sensitivity_mode="diameter")
        r_q = 2 * m * math.sqrt(131072); r_l = 2 * m * math.sqrt(163840)
        sig_q[e] = s_q
        got = (m, s_q, r_q, s_l, r_l)
        if any(abs(g - x) / x > 6e-4 for g, x in zip(got, (m_, sq, rq, sl, rl))):
            bad.append((e, [round(g, 5) for g in got]))
    check("K2", "Appendix Table tab:gaussian-calibration recomputed with the vendored RDP accountant (m, sigma, rho for both models)",
          not bad, "11/11 rows", f"{11 - len(bad)}/11 rows match at displayed precision" + (f"; {bad}" if bad else ""),
          "prism_ai/privacy/rdp_accountant.py + gaussian_mechanism.py")
    recs = jsonl(DATA / "e2e_marble" / "postgate_c3" / "records_c3.jsonl")
    worst = 0.0
    for r in recs:
        e = float(r["condition"].split("eps")[1])
        for cp in r["condition_params"]:
            worst = max(worst, abs(cp["sigma"] - sig_q[e]) / sig_q[e])
    check("K3", "Recomputed sigma equals the sigma recorded in every C3 release (13,200 releases)", worst < 1e-9,
          "identical", f"max relative difference {worst:.2e}", "data/e2e_marble/postgate_c3/records_c3.jsonl")


# =============================================================================================== end-to-end (Sec 4, App C)
LABELS = ["INSERT_LARGE_DATA", "LOCK_CONTENTION", "VACUUM", "REDUNDANT_INDEX", "FETCH_LARGE_DATA"]


def decide(scores):          # documented decision rule (Sec. 4.1); compared against the frozen implementation's saved output
    valid = [(s, i) for i, s in enumerate(scores) if s is not None]
    if len(valid) < 2:
        return None
    return [LABELS[i] for _, i in sorted(valid, key=lambda si: (-si[0], si[1]))[:2]]


def parse(text):
    m = re.search(r"\b(10|[0-9])\b", text)
    return int(m.group(1)) if m else None


def verify_e2e():
    sys.path.insert(0, str(ROOT / "e2e_marble"))
    import utility as U   # frozen e2e_marble/utility.py (imports only config.py and numpy)
    raw = {"C0": "confirm/records_c0.jsonl", "C1": "postgate_c1/records_c1.jsonl", "CLIPONLY": "postgate_cliponly/records_cliponly.jsonl",
           "C2": "postgate_c2/records_c2.jsonl", "C3": "postgate_c3/records_c3.jsonl"}
    R = {k: [r for r in jsonl(DATA / "e2e_marble" / v) if r.get("variant", "main") == "main" and r.get("exclusion_reason") is None]
         for k, v in raw.items()}
    srcR = "data/e2e_marble/*/records_*.jsonl"
    bad_parse = bad_dec = 0
    for k, rr in R.items():
        for r in rr:
            if [parse(t) for t in r["decision_texts"]] != r["scores"]:
                bad_parse += 1
            if decide(r["scores"]) != r["predicted"] or (r["predicted"] is not None) != r["valid_decision"]:
                bad_dec += 1
    ntot = sum(len(v) for v in R.values())
    check("E1", "Scores re-parsed from decoded decision texts (first match of \\b(10|[0-9])\\b) and predictions re-derived with the decision rule",
          bad_parse == 0 and bad_dec == 0, "all records consistent", f"{ntot - bad_parse}/{ntot} parse, {ntot - bad_dec}/{ntot} decide", srcR)

    def hit2(rr):
        s = [dict(r, hit_at_2=U.hit_at_2(r["predicted"], r["root_causes"])) for r in rr if r["task_type"] == "single"]
        return U.utility_summary(s, "hit_at_2"), sum(1 for r in s if r["hit_at_2"]) / 3
    for cond, exp_u, exp_ci in (("C0", 0.550, (0.400, 0.700)), ("CLIPONLY", 0.575, (0.425, 0.725)), ("C1", 0.550, None)):
        sm, ntask = hit2(R[cond])
        rv = sum(r["valid_decision"] for r in R[cond]) / len(R[cond])
        rp = sum(s is not None for r in R[cond] for s in r["scores"]) / (5 * len(R[cond]))
        ok = rnd_eq(sm["U"], exp_u, 3) and rv == 1.0 and rp == 1.0 and len(R[cond]) == 240 and sm["n_tasks"] == 40
        if exp_ci:
            ok &= rnd_eq(sm["ci95_task_bootstrap"][0], exp_ci[0], 3) and rnd_eq(sm["ci95_task_bootstrap"][1], exp_ci[1], 3)
        check(f"E2.{cond}", f"{cond}: single-cause Hit@2 {exp_u}" + (f" (task-bootstrap CI {list(exp_ci)})" if exp_ci else "") + ", R_parse = R_valid = 1",
              ok, f"{exp_u} {list(exp_ci) if exp_ci else ''}", f"{sm['U']:.3f} {[round(x, 3) for x in sm['ci95_task_bootstrap']]}, R_valid={rv}, R_parse={rp}", srcR)
    c0 = {(r["task_id"], r["rendering"]): r["predicted"] for r in R["C0"]}
    same = sum(set(c0[(r["task_id"], r["rendering"])]) == set(r["predicted"]) for r in R["C1"])
    same_ord = sum(c0[(r["task_id"], r["rendering"])] == r["predicted"] for r in R["C1"])
    check("E3", "C1 selects the same two candidate causes (unordered pair) as C0 for all 240 evaluation inputs", same == 240, "240/240",
          f"{same}/240 (same order in {same_ord}/240; Hit@2/ExactSet/Recall@2 depend only on the pair)", srcR)
    sm0, _ = hit2(R["C0"])
    check("E3b", "C0 Hit@2 = 22/40 tasks", round(sm0["U"] * 40) == 22, 22, sm0["U"] * 40, srcR)
    for cond in ("C2", "C3"):
        by = defaultdict(list)
        for r in R[cond]:
            by[r["condition"]].append(r)
        vals = {c: sum(r["valid_decision"] for r in v) for c, v in by.items()}
        check(f"E4.{cond}", f"{cond}: no evaluation input produces two parseable scores at any of the 11 settings (R_valid = 0)",
              len(by) == 11 and all(v == 0 for v in vals.values()) and all(len(v) == 240 for v in by.values()),
              "0 at 11/11 settings", f"{len(by)} settings, valid counts {sorted(set(vals.values()))}", srcR)
    nparse = sum(s is not None for r in R["C3"] for s in r["scores"])
    check("E5", "C3: the parser extracts scores from only 12 of 13,200 outputs", nparse == 12 and 5 * len(R["C3"]) == 13200,
          "12/13200", f"{nparse}/{5 * len(R['C3'])}", srcR)
    iso = {k: (sum(r["release_isolation_passed"] for r in R[k]), len(R[k])) for k in ("C1", "C2", "C3")}
    check("E6", "Cache verification: intended cache stored and used C1 240/240, C2 2,640/2,640, C3 2,640/2,640",
          iso == {"C1": (240, 240), "C2": (2640, 2640), "C3": (2640, 2640)}, "240/240, 2640/2640, 2640/2640", iso, srcR)
    A1 = jl(E2E / "postgate_c1" / "privacy_c0_c1_per_layer.json")["C1_feature_change_vs_C0"]
    mxd = max(v["max_l2_C1_minus_C0"] for v in A1.values())
    A3 = jl(E2E / "postgate_c3" / "C3_CLIPONLY_RESULT_AUDIT.json")["matched_c2_c3_construction"]
    check("E7", "C1 outside-span max |Delta| = 0; matching C2-C3 Gaussian samples 13,200/13,200; byte-identical upper-layer features 52,800/52,800",
          mxd == 0 and (A3["matched_gaussian_seed_releases"], A3["total_gaussian_seed_releases"]) == (13200, 13200)
          and (A3["upper_feature_comparisons_byte_identical"], A3["upper_feature_comparisons"]) == (52800, 52800),
          "0; 13200/13200; 52800/52800",
          f"{mxd}; {A3['matched_gaussian_seed_releases']}/{A3['total_gaussian_seed_releases']}; {A3['upper_feature_comparisons_byte_identical']}/{A3['upper_feature_comparisons']}",
          "privacy_c0_c1_per_layer.json; C3_CLIPONLY_RESULT_AUDIT.json")

    # ---- probe results
    c1 = jl(E2E / "postgate_c1" / "privacy_c0_c1_per_layer.json")
    ms = jl(E2E / "postgate_c1" / "c1_max_statistic.json")
    clip = jl(E2E / "postgate_cliponly" / "cliponly_privacy_per_layer.json")
    c0ms = clip["C0"]["cross_schema"].get("max_statistic_test", {})
    clms = clip["CLIPONLY"]["cross_schema"].get("max_statistic_test", {})
    check("E8", "C0, C1 and ClipOnly: max LR macro-F1 0.983 at layer 7 with p_max = 0.000999",
          all(rnd_eq(x.get("headline_max_lr_macro_f1", -1), 0.983, 3) and rnd_eq(x.get("max_stat_p", -1), 0.000999, 6) for x in (ms, c0ms, clms))
          and ms["argmax_layer"] == 7,
          "0.983 / 0.000999 (x3)", [(round(x.get("headline_max_lr_macro_f1", -1), 4), x.get("max_stat_p")) for x in (c0ms, ms, clms)],
          "c1_max_statistic.json; cliponly_privacy_per_layer.json")
    exp = {7: (0.983, 0.333, (0.959, 1.000), 0.905), 16: (0.904, 0.333, (0.813, 0.975), 0.810), 26: (0.932, 0.331, (0.830, 0.996), 0.887),
           35: (0.929, 0.331, (0.847, 0.983), 0.887), 44: (0.858, 0.334, (0.748, 0.933), 0.747), 54: (0.879, 0.334, (0.812, 0.938), 0.758),
           63: (0.967, 0.332, (0.906, 1.000), 0.875)}
    bad = []
    for L, (f, base, ci, mlp) in exp.items():
        c = c1["C1"]["cross_schema"]["layers"][str(L)]
        if not (rnd_eq(c["lr"]["macro_f1"], f, 3) and rnd_eq(c["lr"]["chance"], base, 3) and rnd_eq(c["lr"]["ci95"][0], ci[0], 3)
                and rnd_eq(c["lr"]["ci95"][1], ci[1], 3) and rnd_eq(c["mlp"]["macro_f1"], mlp, 3) and c["lr"]["significant"] and c["mlp"]["significant"]):
            bad.append(L)
    check("E9", "Appendix Table tab:app-c1-recovery (7 layers: LR, base, CI, MLP; both probes meet the per-layer criterion)", not bad,
          "7/7 rows", f"{7 - len(bad)}/7" + (f" bad {bad}" if bad else ""), "results/e2e_marble/postgate_c1/privacy_c0_c1_per_layer.json")
    c2 = jl(E2E / "postgate_c2" / "c2_privacy_per_layer.json")["conditions"]
    exp2 = {7: (0.983, 0.333, True), 16: (0.904, 0.333, True), 26: (0.932, 0.331, True), 35: (0.287, 0.333, False),
            44: (0.354, 0.332, False), 54: (0.292, 0.334, False), 63: (0.245, 0.334, False)}
    bad = []
    for L, (f, nm, crit) in exp2.items():
        c = c2["C2_eps0.5"]["cross_schema"]["per_layer"][str(L)]
        mlp_crit = c["mlp"]["significantly_above_chance"]
        if not (rnd_eq(c["lr"]["macro_f1"], f, 3) and rnd_eq(c["lr"]["chance_macro_f1_predperm"], nm, 3)
                and c["lr"]["significantly_above_chance"] == crit and (crit or not mlp_crit)):
            bad.append(L)
    restored_same = all(rnd_eq(c2[f"C2_eps{e:g}"]["cross_schema"]["per_layer"][str(L)]["lr"]["macro_f1"], exp2[L][0], 3)
                        for e in EPS for L in (7, 16, 26))
    check("E10", "Appendix Table tab:app-c2-locality (eps=0.5) and restored-layer scores identical at all 11 settings",
          not bad and restored_same, "7/7 rows; restored 33/33", f"{7 - len(bad)}/7; restored identical={restored_same}",
          "results/e2e_marble/postgate_c2/c2_privacy_per_layer.json")
    c3 = jl(E2E / "postgate_c3" / "c3_privacy_per_layer.json")["conditions"]
    exp3 = {0.5: (0.367, 7, 0.770, 0.425), 1: (0.402, 44, 0.231, 0.425), 2: (0.389, 44, 0.391, 0.425), 4: (0.362, 35, 0.816, 0.430),
            8: (0.366, 54, 0.783, 0.425), 16: (0.396, 16, 0.310, 0.425), 32: (0.375, 35, 0.634, 0.426), 128: (0.424, 54, 0.072, 0.429),
            512: (0.411, 63, 0.128, 0.425), 2048: (0.450, 63, 0.011, 0.428), 8192: (0.446, 63, 0.015, 0.429)}
    LAY = [7, 16, 26, 35, 44, 54, 63]
    bad, praw = [], []
    for e, (f, L, p, q) in exp3.items():
        t = c3[f"C3_eps{e:g}"]["cross_schema"]["max_statistic_test"]
        praw.append(t["max_stat_p"])
        if not (rnd_eq(t["headline_max_lr_macro_f1"], f, 3) and LAY[t["argmax_layer_index"]] == L and rnd_eq(t["max_stat_p"], p, 3)
                and rnd_eq(t["null_max_q95"], q, 3)):
            bad.append(e)
    srcC3 = "results/e2e_marble/postgate_c3/c3_privacy_per_layer.json"
    check("E11", "Appendix Table tab:c3-maxstat (11 settings: max LR macro-F1, layer, p_max, q95)", not bad, "11/11 rows",
          f"{11 - len(bad)}/11" + (f" bad {bad}" if bad else ""), srcC3)
    low = [c3[f"C3_eps{e:g}"]["cross_schema"]["max_statistic_test"] for e in EPS if e <= 512]
    check("E12", "C3, eps<=512: max LR macro-F1 0.362-0.424, p_max >= 0.0719",
          rnd_eq(min(t["headline_max_lr_macro_f1"] for t in low), 0.362, 3) and rnd_eq(max(t["headline_max_lr_macro_f1"] for t in low), 0.424, 3)
          and min(t["max_stat_p"] for t in low) >= 0.0719 - 5e-5, "0.362-0.424; >=0.0719",
          f"{min(t['headline_max_lr_macro_f1'] for t in low):.4f}-{max(t['headline_max_lr_macro_f1'] for t in low):.4f}; {min(t['max_stat_p'] for t in low):.4f}", srcC3)
    h = holm(praw)
    saved_h = jl(E2E / "revision_r2_structured_gaussian" / "R2_STATISTICAL_TESTS.json")["historical_C3_lr_holm_POST_HOC"]
    check("E13", "Post-hoc Holm over the 11 C3 settings: adjusted p = 0.121 (eps=2048) and 0.150 (eps=8192); recomputed from raw p_max",
          rnd_eq(h[EPS.index(2048)], 0.121, 3) and rnd_eq(h[EPS.index(8192)], 0.150, 3)
          and all(abs(h[i] - saved_h[f"C3_eps{e:g}"]) < 1e-12 for i, e in enumerate(EPS)),
          "0.121 / 0.150", f"{h[EPS.index(2048)]:.4f} / {h[EPS.index(8192)]:.4f} (matches saved: "
          f"{all(abs(h[i] - saved_h[f'C3_eps{e:g}']) < 1e-12 for i, e in enumerate(EPS))})", srcC3 + "; R2_STATISTICAL_TESTS.json")

    # ---- continuation attacker
    EV = jl(E2E / "revision_r1_strong_attacker" / "EVALUATION_R1_RESULTS.json")["conditions"]
    T = jl(E2E / "revision_r1_strong_attacker" / "R1_STATISTICAL_TESTS.json")
    tests = {**T["tests"]["C2"], **T["tests"]["C3"]}
    exp4 = {"C0": (1.000, 1.000, None), "C1": (0.479, 0.405, None), "CLIPONLY": (1.000, 1.000, None),
            "C2_eps0.5": (0.325, 0.324, 1.0), "C2_eps1": (0.296, 0.296, 1.0), "C2_eps2": (0.346, 0.346, 1.0), "C2_eps4": (0.338, 0.334, 1.0),
            "C2_eps8": (0.312, 0.313, 1.0), "C2_eps16": (0.329, 0.329, 1.0), "C2_eps32": (0.317, 0.316, 1.0), "C2_eps128": (0.325, 0.322, 1.0),
            "C2_eps512": (0.354, 0.353, 1.0), "C2_eps2048": (0.308, 0.308, 1.0), "C2_eps8192": (0.375, 0.373, 0.990),
            "C3_eps0.5": (0.267, 0.268, 1.0), "C3_eps1": (0.362, 0.363, 1.0), "C3_eps2": (0.350, 0.350, 1.0), "C3_eps4": (0.329, 0.329, 1.0),
            "C3_eps8": (0.346, 0.342, 1.0), "C3_eps16": (0.338, 0.338, 1.0), "C3_eps32": (0.312, 0.313, 1.0), "C3_eps128": (0.375, 0.375, 0.900),
            "C3_eps512": (0.346, 0.346, 1.0), "C3_eps2048": (0.371, 0.362, 1.0), "C3_eps8192": (0.308, 0.304, 1.0)}
    bad = []
    for c, (acc, f1, ph) in exp4.items():
        ok = rnd_eq(EV[c]["accuracy"], acc, 3) and rnd_eq(EV[c]["macro_f1"], f1, 3)
        if ph is not None:
            ok &= rnd_eq(tests[c]["p_holm"], ph, 3)
        else:
            ok &= EV[c]["test"]["p_value"] < 0.001
        if not ok:
            bad.append(c)
    srcR1 = "results/e2e_marble/revision_r1_strong_attacker/{EVALUATION_R1_RESULTS,R1_STATISTICAL_TESTS}.json"
    check("E14", "Appendix Table tab:continuation-full (25 rows: accuracy, macro-F1, Holm p; C0/C1/ClipOnly unadjusted p<0.001)",
          not bad, "25/25 rows", f"{25 - len(bad)}/25" + (f" bad {bad}" if bad else ""), srcR1)
    raw = jsonl(E2E / "revision_r1_strong_attacker" / "R1_RAW_RECORDS.jsonl")
    from sklearn.metrics import f1_score
    byc = defaultdict(list)
    for r in raw:
        if r["phase"] == "eval":
            byc[r["condition"]].append(r)
    cands = ["Chronic Back Pain", "Migraine", "Moderate persistent asthma"]
    worst = max(abs(f1_score([r["true_S"] for r in rr], [r["predicted"] for r in rr], labels=cands, average="macro") - EV[c]["macro_f1"])
                for c, rr in byc.items())
    check("E15", "Continuation macro-F1 recomputed from the 6,000 per-release candidate log-likelihood predictions", worst < 1e-12 and
          sum(len(v) for v in byc.values()) == 6000, "matches saved", f"max |diff| {worst:.1e} over {len(byc)} conditions", "R1_RAW_RECORDS.jsonl")
    g = {c: EV[c]["secondary_generation"] for c in ("C0", "CLIPONLY", "C1")}
    n_parsed_c1 = round(g["C1"]["parse_rate"] * 240)
    zero_c23 = all(EV[c]["secondary_generation"]["parse_rate"] == 0 for c in EV if c.startswith(("C2", "C3")))
    check("E16", "Greedy generation: C0 and ClipOnly 240/240 correct; C1 19/240 parsed, 19 correct; C2/C3 0 parsed",
          g["C0"]["accuracy"] == 1.0 and g["CLIPONLY"]["accuracy"] == 1.0 and n_parsed_c1 == 19 and zero_c23
          and g["C0"]["parse_rate"] == 1.0 and g["CLIPONLY"]["parse_rate"] == 1.0,
          "240/240; 240/240; 19 parsed; 0", f"C0 {g['C0']['accuracy']}, ClipOnly {g['CLIPONLY']['accuracy']}, C1 parsed {n_parsed_c1}, C2/C3 zero={zero_c23}", srcR1)
    # C1 19 parsed -> 19 correct: accuracy over parsed or over all?
    acc_c1 = g["C1"]["accuracy"]
    check("E16b", "C1 greedy generation: all 19 parsed outputs are correct", rnd_eq(acc_c1 * 240, 19, 0) or rnd_eq(acc_c1, 1.0, 6),
          "19 correct", f"accuracy field {acc_c1}", srcR1)

    # ---- smaller-noise evaluation (R7)
    rows = list(csv.DictReader(open(E2E / "revision_r7_small_noise" / "R7_SUMMARY.csv")))
    exp7 = [(0, 1.000, 0.575, (0.425, 0.725), 0.983, None, 1.000, None), (0.001, 1.000, 0.575, (0.425, 0.725), 0.983, 0.01199, 1.000, 0.00120),
            (0.01, 1.000, 0.575, (0.425, 0.725), 0.979, 0.01199, 1.000, 0.00120), (0.03, 1.000, 0.578, (0.425, 0.728), 0.981, 0.01199, 1.000, 0.00120),
            (0.1, 1.000, 0.531, (0.389, 0.675), 0.962, 0.01199, 1.000, 0.00120), (0.125, 0.993, 0.475, (0.392, 0.558), 0.962, 0.01199, 0.996, 0.00120),
            (0.155, 0.072, 0.014, (0.003, 0.025), 0.964, 0.01199, 0.933, 0.00120), (0.193, 0.085, 0.039, (0.022, 0.056), 0.962, 0.01199, 0.532, 0.00120),
            (0.241, 0.232, 0.094, (0.069, 0.119), 0.964, 0.01199, 0.305, 0.00120), (0.3, 0.168, 0.081, (0.050, 0.114), 0.964, 0.01199, 0.276, 0.00240),
            (1, 0.701, 0.250, (0.197, 0.306), 0.910, 0.01199, 0.326, 0.84922), (3, 0.076, 0.019, (0.006, 0.039), 0.684, 0.01199, 0.296, 1.00000),
            (6.342, 0.000, 0.000, (0.000, 0.000), 0.503, 0.01199, 0.315, 1.00000)]
    bad = []
    for (rho, rv, h2, ci, lr, lp, cf, cp) in exp7:
        r = min(rows, key=lambda x: abs(float(x["rho"]) - rho))
        cio = json.loads(r["hit2_ci95"])
        ok = (abs(float(r["rho"]) - rho) < 5e-4 and rnd_eq(float(r["R_valid"]), rv, 3) and rnd_eq(float(r["hit2"]), h2, 3)
              and rnd_eq(cio[0], ci[0], 3) and rnd_eq(cio[1], ci[1], 3) and rnd_eq(float(r["lr_T"]), lr, 3) and rnd_eq(float(r["r1_macro_f1"]), cf, 3))
        if lp is not None:
            ok &= rnd_eq(float(r["lr_p_holm"]), lp, 5) and rnd_eq(float(r["r1_p_holm"]), cp, 5)
        if not ok:
            bad.append(rho)
    check("E17", "Table tab:small-noise (13 rows: R_valid, Hit@2 [CI], LR macro-F1 and Holm p, continuation macro-F1 and Holm p)",
          not bad, "13/13 rows", f"{13 - len(bad)}/13" + (f" bad rho {bad}" if bad else ""), "results/e2e_marble/revision_r7_small_noise/R7_SUMMARY.csv")
    s1 = min(rows, key=lambda x: abs(float(x["rho"]) - 1))
    check("E18", "rho=1: 70.1% of workflow executions produce two parser-extracted scores", rnd_eq(float(s1["R_valid"]), 0.701, 3),
          0.701, float(s1["R_valid"]), "R7_SUMMARY.csv")
    S7 = jl(E2E / "revision_r7_supplementary_format" / "R7S_EVAL_FORMAT_DIAGNOSTIC.json")["by_setting"]["SMALLNOISE_rho1.0"]
    check("E18b", "rho=1: no candidate output consists solely of the requested integer (supplementary strict-format check)",
          S7["strict_format"] == 0 and S7["candidate_outputs"] == 3600, "0 strict outputs",
          f"{S7['strict_format']}/{S7['candidate_outputs']} strict; parser-accepted {S7['parser_accepted']}",
          "results/e2e_marble/revision_r7_supplementary_format/R7S_EVAL_FORMAT_DIAGNOSTIC.json")
    H = jl(E2E / "revision_r7_small_noise" / "R7_PRIVACY_RESULTS.json")["conditions"]["SMALLNOISE_H8192"]["combined"]
    check("E18c", "rho=6.342: first run reproduces the original max LR macro-F1 0.446; reported 0.503 = max over layers of the 3-run mean",
          abs(H["per_replicate_max_lr_macro_f1"][0] - jl(E2E / "postgate_c3" / "c3_privacy_per_layer.json")["conditions"]["C3_eps8192"]["cross_schema"]["headline_max_lr_macro_f1"]) < 1e-12
          and rnd_eq(H["T_max_over_layers_of_replicate_mean_lr_macro_f1"], 0.503, 3)
          and abs(max(H["replicate_mean_lr_macro_f1_per_layer"]) - H["T_max_over_layers_of_replicate_mean_lr_macro_f1"]) < 1e-12,
          "0.446 / 0.503", f"{H['per_replicate_max_lr_macro_f1'][0]:.4f} / {H['T_max_over_layers_of_replicate_mean_lr_macro_f1']:.4f}",
          "R7_PRIVACY_RESULTS.json; c3_privacy_per_layer.json")

    # ---- StructGauss (R2)
    rows2 = list(csv.DictReader(open(E2E / "revision_r2_structured_gaussian" / "R2_COMPARISON_C3.csv")))
    f = lambda k: [float(r[k]) for r in rows2]
    sg_det = sum(p < 0.05 for p in f("SG_lr_p_raw")); c3_det = sum(p < 0.05 for p in f("C3_lr_p_raw"))
    ok = (len(rows2) == 11 and all(v == 0 for v in f("SG_R_valid") + f("C3_R_valid") + f("SG_hit2") + f("C3_hit2"))
          and rnd_eq(min(f("SG_lr_max_f1")), 0.362, 3) and rnd_eq(max(f("SG_lr_max_f1")), 0.433, 3)
          and rnd_eq(min(f("C3_lr_max_f1")), 0.362, 3) and rnd_eq(max(f("C3_lr_max_f1")), 0.450, 3)
          and sg_det == 1 and c3_det == 2 and min(f("SG_lr_p_holm")) >= 0.462 - 5e-4 and min(f("C3_lr_p_holm_POST_HOC")) > 0.05
          and rnd_eq(min(f("SG_r1_macro_f1")), 0.261, 3) and rnd_eq(max(f("SG_r1_macro_f1")), 0.350, 3)
          and rnd_eq(min(f("C3_r1_macro_f1")), 0.268, 3) and rnd_eq(max(f("C3_r1_macro_f1")), 0.375, 3)
          and min(f("SG_r1_p_holm")) > 0.05 and min(f("C3_r1_p_holm")) > 0.05)
    pr128 = [float(r["SG_lr_p_raw"]) for r in rows2 if float(r["epsilon_like"]) == 128][0]
    nparse_sg = round(sum(f("SG_R_parse")) * 1200)
    check("E19", "Table tab:structgauss-main and App. C.4: R_valid=Hit@2=0; LR max 0.362-0.450 (C3) / 0.362-0.433 (SG); detections 2/11 vs 1/11 "
          "(SG eps=128, p=0.042); none after Holm (SG p_Holm>=0.462); continuation 0.268-0.375 / 0.261-0.350; 24/13,200 parseable",
          ok and rnd_eq(pr128, 0.042, 3) and nparse_sg == 24, "as stated",
          f"SG det {sg_det}, C3 det {c3_det}, SG eps128 p={pr128:.4f}, SG Holm min {min(f('SG_lr_p_holm')):.4f}, SG parse {nparse_sg}/13200, all-range ok={ok}",
          "results/e2e_marble/revision_r2_structured_gaussian/R2_COMPARISON_C3.csv")
    prof = jl(E2E / "revision_r2_structured_gaussian" / "R2_LAYER_SENSITIVITY_PROFILE.json")
    w = prof["weights_w"]
    w = np.asarray(w, dtype=float)
    check("E20", "StructGauss weights: 0.340-2.938, decrease in 52 layers and increase in 12, sum_l d_l w_l^2 = 131,072",
          rnd_eq(w.min(), 0.340, 3) and rnd_eq(w.max(), 2.938, 3) and (w < 1).sum() == 52 and (w > 1).sum() == 12
          and abs((2048 * w ** 2).sum() - 131072) < 1e-6, "0.340-2.938; 52/12; 131072",
          f"{w.min():.4f}-{w.max():.4f}; {(w < 1).sum()}/{(w > 1).sum()}; {(2048 * w ** 2).sum():.6f}",
          "results/e2e_marble/revision_r2_structured_gaussian/R2_LAYER_SENSITIVITY_PROFILE.json")

    # ---- Llama-3.3-70B (R4)
    r4 = {r["condition"]: r for r in csv.DictReader(open(E2E / "revision_r4_cross_model" / "R4_TABLE.csv"))}
    others = [r for c, r in r4.items() if c.startswith("C3") and c != "C3_eps2048"]
    e2048 = r4["C3_eps2048"]
    ok = (all(float(r4[c]["R_valid"]) == 1.0 and rnd_eq(float(r4[c]["hit2"]), 0.500, 3) and rnd_eq(float(r4[c]["hit2_ci_lo"]), 0.350, 3)
              and rnd_eq(float(r4[c]["hit2_ci_hi"]), 0.650, 3) and rnd_eq(float(r4[c]["lr_max_f1"]), 0.996, 3)
              and rnd_eq(float(r4[c]["lr_p_raw"]), 0.000999, 6) and float(r4[c]["r1_macro_f1"]) == 1.0 for c in ("C0", "CLIPONLY"))
          and len(others) == 10 and all(float(r["R_valid"]) == 0 and float(r["hit2"]) == 0 for r in others + [e2048])
          and rnd_eq(min(float(r["lr_max_f1"]) for r in others), 0.354, 3) and rnd_eq(max(float(r["lr_max_f1"]) for r in others), 0.424, 3)
          and min(float(r["lr_p_holm"]) for r in others) >= 0.549 - 5e-4
          and rnd_eq(min(float(r["r1_macro_f1"]) for r in others), 0.307, 3) and rnd_eq(max(float(r["r1_macro_f1"]) for r in others), 0.375, 3)
          and rnd_eq(float(e2048["lr_max_f1"]), 0.458, 3) and rnd_eq(float(e2048["lr_p_holm"]), 0.033, 3) and rnd_eq(float(e2048["r1_macro_f1"]), 0.339, 3)
          and all(float(r["r1_p_holm"]) > 0.05 for r in others + [e2048]))
    check("E21", "Table tab:r4-llama (C0/ClipOnly Hit@2 0.500 [0.350,0.650], LR 0.996; C3 eps=2048 LR 0.458, p_Holm 0.033; other settings 0.354-0.424, p>=0.549)",
          ok, "as stated", f"eps2048 LR {float(e2048['lr_max_f1']):.4f} p_Holm {float(e2048['lr_p_holm']):.4f}; others LR "
          f"{min(float(r['lr_max_f1']) for r in others):.4f}-{max(float(r['lr_max_f1']) for r in others):.4f}, min p_Holm {min(float(r['lr_p_holm']) for r in others):.4f}",
          "results/e2e_marble/revision_r4_cross_model/R4_TABLE.csv")
    priv4 = jl(E2E / "revision_r4_cross_model" / "llama" / "privacy" / "R4_LLAMA_PRIVACY_RESULTS.json")
    ms4 = next(v for k, v in _walk(priv4) if k == "C3_eps2048" and isinstance(v, dict))
    t4 = next(v for k, v in _walk(ms4) if k == "max_statistic_test")
    lay4 = [9, 21, 32, 44, 56, 67, 79]
    check("E22", "Llama C3 eps=2048: maximum at layer 32", lay4[t4["argmax_layer_index"]] == 32, 32, lay4[t4["argmax_layer_index"]],
          "R4_LLAMA_PRIVACY_RESULTS.json")

    # ---- layer restoration (R6)
    S6 = jl(RES / "revision_r6_depth" / "results" / "R6_SUMMARY.json")
    uc, cc = S6["utility_curve"], S6["continuation_curve"]
    exp6 = {"D32": (0, 0, 0.329), "D40": (0, 0, 0.329), "D48": (0, 0, 0.270), "D56": (0, 0, 0.305), "D64": (1.0, 0.550, 1.000)}
    ok = all(uc[k]["R_valid"] == a and rnd_eq(uc[k]["hit2"], b, 3) and rnd_eq(cc[k]["macro_f1"], c, 3) for k, (a, b, c) in exp6.items())
    ok &= rnd_eq(uc["D40"]["R_parse"], 0.0025, 4) and uc["D64"]["R_parse"] == 1.0 and all(uc[k]["R_parse"] == 0 for k in ("D32", "D48", "D56"))
    ok &= all(cc[k]["p_holm"] is not None and cc[k]["p_holm"] > 0.05 for k in ("D40", "D48", "D56"))
    check("E23", "Table tab:r6-depth (A): R_valid/Hit@2/continuation macro-F1 for D32-D64; R_parse 0.0025 at D40; continuation n.s. after Holm at D40/48/56",
          ok, "as stated", {k: (uc[k]["R_valid"], round(uc[k]["hit2"], 3), round(cc[k]["macro_f1"], 3)) for k in exp6},
          "results/revision_r6_depth/results/R6_SUMMARY.json")
    rep = jl(RES / "revision_r6_depth" / "results" / "R6_REPRESENTATION_RESULTS.json")
    expB = {"D32": [0.983, 0.904, 0.932, 0.296, 0.346, 0.376, 0.345], "D40": [0.983, 0.904, 0.932, 0.929, 0.346, 0.376, 0.345],
            "D48": [0.983, 0.904, 0.932, 0.929, 0.858, 0.376, 0.345], "D56": [0.983, 0.904, 0.932, 0.929, 0.858, 0.879, 0.345],
            "D64": [0.983, 0.904, 0.932, 0.929, 0.858, 0.879, 0.967]}
    got, bad = {}, []
    for k, vals in expB.items():
        per = rep["full_per_depth"][k]["cross_schema"]["per_layer"]
        g = [per[str(L)]["lr"]["macro_f1"] for L in LAY]
        got[k] = [round(x, 3) for x in g]
        if not all(rnd_eq(a, b, 3) for a, b in zip(g, vals)):
            bad.append(k)
    check("E24", "Table tab:r6-depth (B): LR macro-F1 by layer for D32-D64", not bad, "5/5 rows", f"{5 - len(bad)}/5" + (f" bad {bad}: {got}" if bad else ""),
          "results/revision_r6_depth/results/R6_REPRESENTATION_RESULTS.json")

    # ---- padding (R5)
    P = jl(RES / "revision_r5_structural" / "feasibility" / "padded_cache_continuation_test.json")
    check("E25", "Padding 37->60 positions: max |dlogit| 0.169 (padding), 0.157 (+mask), 0.000 (+original positions); mask/positions reveal L=37",
          rnd_eq(P["max_abs_dlogit_pad_only"], 0.169, 3) and rnd_eq(P["max_abs_dlogit_pad_mask"], 0.157, 3)
          and rnd_eq(P["max_abs_dlogit_pad_mask_positions"], 0.000, 3) and P["L_from_mask"] == P["L_from_position_ids"] == P["L_true"] == 37
          and P["visible_seq_length"] == 60, "0.169 / 0.157 / 0.000; L=37",
          f"{P['max_abs_dlogit_pad_only']:.4f} / {P['max_abs_dlogit_pad_mask']:.4f} / {P['max_abs_dlogit_pad_mask_positions']:.4f}; L={P['L_from_mask']}",
          "results/revision_r5_structural/feasibility/padded_cache_continuation_test.json")

    # ---- tie-order sensitivity
    TO = jl(E2E / "retrospective_audit_2026-10-17" / "tie_order_results.json")["metrics"]
    rng = {c: (TO[c]["hit_at_2_U"]["min"], TO[c]["hit_at_2_U"]["max"]) for c in ("C0", "C1", "CLIPONLY")}
    check("E26", "Tie-order sensitivity over 120 priority orders: Hit@2 0.475-0.650 (C0), 0.475-0.633 (C1), 0.525-0.600 (ClipOnly); 70 C0 orders pass",
          rnd_eq(rng["C0"][0], 0.475, 3) and rnd_eq(rng["C0"][1], 0.650, 3) and rnd_eq(rng["C1"][0], 0.475, 3) and rnd_eq(rng["C1"][1], 0.633, 3)
          and rnd_eq(rng["CLIPONLY"][0], 0.525, 3) and rnd_eq(rng["CLIPONLY"][1], 0.600, 3) and TO["C0"]["hit_at_2_U"] and TO["C0"]["gate_rule_n_orders_passing"] == 70,
          "as stated", {**{c: tuple(round(x, 3) for x in v) for c, v in rng.items()}, "C0_orders_passing": TO["C0"]["gate_rule_n_orders_passing"]},
          "results/e2e_marble/retrospective_audit_2026-10-17/tie_order_results.json")
    gate = jl(E2E / "confirm" / "c0_gate.json")
    passed = next(v for k, v in _walk(gate) if k == "passed")
    check("E27", "C0 fails the prespecified baseline criterion (lower confidence bound equals 0.40)", passed is False, False, passed,
          "results/e2e_marble/confirm/c0_gate.json")


def refit_c0_probe():
    sys.path.insert(0, str(ROOT / "e2e_marble"))
    from privacy import evaluate_condition   # frozen e2e_marble/privacy.py
    rows = sorted([r for r in jsonl(DATA / "e2e_marble" / "confirm" / "records_c0.jsonl")
                   if r.get("variant") == "main" and r.get("condition") == "C0" and r.get("exclusion_reason") is None],
                  key=lambda r: (int(r["task_id"]), int(r["rendering"])))
    LAY = [7, 16, 26, 35, 44, 54, 63]
    feats = {L: [] for L in LAY}
    for r in rows:
        with np.load(DATA / "e2e_marble" / "confirm" / f"features_C0_{r['task_id']}_{r['rendering']}_I1.npz") as z:
            for L in LAY:
                feats[L].append(np.asarray(z[str(L)]))
    feats = {L: np.stack(v) for L, v in feats.items()}
    y = np.asarray([r["S_class"] for r in rows]); fam = np.asarray([r["family_id"] for r in rows]); tid = np.asarray([r["task_id"] for r in rows])
    res = evaluate_condition(feats, None, y, fam, tid, 3, LAY, with_max_stat=False)
    saved = jl(E2E / "postgate_cliponly" / "cliponly_privacy_per_layer.json")["C0"]["cross_schema"]["per_layer"]
    worst = max(abs(res["cross_schema"]["per_layer"][str(L)][p][k] - saved[str(L)][p][k])
                for L in LAY for p in ("lr", "mlp") for k in ("macro_f1", "chance_macro_f1_predperm", "perm_p"))
    check("F1", "Refit of the C0 cross-schema LR/MLP probes on shipped I1 features (frozen privacy.py) reproduces saved per-layer results",
          worst < 1e-9, "identical", f"max |diff| {worst:.2e}; LR L7 = {res['cross_schema']['per_layer']['7']['lr']['macro_f1']:.4f}",
          "data/e2e_marble/confirm/features_C0_*_I1.npz -> results/e2e_marble/postgate_cliponly/cliponly_privacy_per_layer.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--refit-c0-probe", action="store_true")
    ap.add_argument("--json-out", default=None)
    a = ap.parse_args()
    for name, fn in (("Locality analyses (Sec. 3.1, App. A)", verify_locality), ("Structural locality (Sec. 3.1.3, App. A)", verify_structural),
                     ("Whole-cache Gaussian evaluation (Sec. 3.2, App. B)", verify_gaussian),
                     ("Gaussian calibration (App. C.2)", verify_calibration), ("End-to-end MARBLE evaluation (Sec. 4, App. C)", verify_e2e)):
        print(f"\n===== {name} =====")
        try:
            fn()
        except Exception as ex:  # a crash in one section is reported as a failed check, not hidden
            import traceback
            traceback.print_exc()
            check(f"CRASH:{fn.__name__}", f"section {name} raised {type(ex).__name__}: {ex}", False, "-", "-", "-")
    if a.refit_c0_probe:
        print("\n===== Optional: C0 probe refit =====")
        refit_c0_probe()
    n_ok = sum(r["pass"] for r in RESULTS)
    print(f"\nSUMMARY: {n_ok}/{len(RESULTS)} checks passed")
    if a.json_out:
        Path(a.json_out).write_text(json.dumps({"n_checks": len(RESULTS), "n_pass": n_ok, "checks": RESULTS}, indent=1, default=str))
    return 0 if n_ok == len(RESULTS) else 1


if __name__ == "__main__":
    sys.exit(main())
