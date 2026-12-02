"""Regenerate the data shown in every data-driven manuscript figure from the released reference results.

The plotting code used for the camera-ready figures is not part of the research record, so this script was written for
the artifact. It plots exactly the quantities named in each caption and writes the plotted numbers to CSV next to each
PDF, so the values (not the styling) can be compared with the paper. The study-overview diagram (Figure 1) is a
conceptual illustration and has no data source.

Usage: python scripts/make_figures.py [--out figures_regenerated]
Requires numpy and matplotlib only.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
E2E = RES / "e2e_marble"
M = ["qwen3_32b", "gemma3_27b", "llama33_70b"]
MN = {"qwen3_32b": "Qwen3-32B", "gemma3_27b": "Gemma-3-27B", "llama33_70b": "Llama-3.3-70B"}
D = ["healthcare_lenmatched", "legal_lenmatched", "transaction_dispute_status", "employee_department"]
DN = ["Healthcare", "Legal", "Finance", "Corporate"]
EPS = [0.5, 1, 2, 4, 8, 16, 32, 128, 512, 2048, 8192]
LAY = [7, 16, 26, 35, 44, 54, 63]


def jl(p):
    return json.loads(Path(p).read_text())


def write_csv(path, header, rows):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def heat(ax, Z, xt, yt, title, vmin, vmax, fmt="{:.3f}"):
    im = ax.imshow(Z, vmin=vmin, vmax=vmax, cmap="Blues", aspect="auto")
    ax.set_xticks(range(len(xt)), xt, fontsize=7)
    ax.set_yticks(range(len(yt)), yt, fontsize=7)
    for i in range(Z.shape[0]):
        for j in range(Z.shape[1]):
            if not np.isnan(Z[i, j]):
                ax.text(j, i, fmt.format(Z[i, j]), ha="center", va="center", fontsize=6,
                        color="white" if Z[i, j] > vmin + 0.6 * (vmax - vmin) else "black")
    ax.set_title(title, fontsize=8)
    return im


def wilson(k, n, z=1.96):
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, c - h), min(1.0, c + h)


def fig_layer_recoverability(out):
    """Figure 2 (fig:layer-recoverability): corrected after-value macro-F1, model x probe heatmaps (domain x layer)."""
    LG = RES / "retrospective_correction_2026-10-20_locality_grouping" / "run_main_1thread" / "out" / "main_grid"
    rows = []
    for m in M:
        for probe in ("lr", "mlp"):
            Js = [jl(LG / f"{m}__{d}.json") for d in D]
            layers = Js[0]["primary_layers"]
            Z = np.array([[J["cells"][f"L{L}|after|{probe}"]["corrected"]["macro_f1"] for L in layers] for J in Js])
            fig, ax = plt.subplots(figsize=(4.2, 1.9))
            heat(ax, Z, [str(L) for L in layers], DN, f"{MN[m]} - {probe.upper()} (after-value, corrected grouping)", 0.75, 1.0)
            ax.set_xlabel("layer", fontsize=7)
            fig.tight_layout(); fig.savefig(out / f"layer_recoverability_{probe}_{m}.pdf"); plt.close(fig)
            for d, J, zr in zip(D, Js, Z):
                for L, v in zip(layers, zr):
                    rows.append([m, probe, d, L, v, J["cells"][f"L{L}|after|{probe}"]["corrected"]["significantly_above_chance"]])
    write_csv(out / "layer_recoverability.csv", ["model", "probe", "domain", "layer", "macro_f1", "meets_criterion"], rows)


def fig_channel(out):
    """Figure 3 (fig:channel-recoverability-utility): Qwen3-32B whole-cache Gaussian evaluation."""
    cells = {}
    for dom in ("healthcare_lenmatched", "legal_lenmatched"):
        for suf in ("", "_ext"):
            for k, v in jl(RES / f"gate3r_stage4_pilot_{dom}_qwen3_32b{suf}.json")["frontier"].items():
                cond, e = k.split("|eps=")
                cells[(dom, cond, float(e))] = v
    fu = {("healthcare_lenmatched", "cond4_mechanism", 32.0): jl(RES / "gate3r_stage4_pilot_healthcare_lenmatched_qwen3_32b_ext_cellrerun_cond4_mechanism_eps32.0.json")["frontier"]["cond4_mechanism|eps=32.0"],
          ("legal_lenmatched", "cond4_mechanism", 8192.0): jl(RES / "gate3r_stage4_pilot_legal_lenmatched_qwen3_32b_ext_cellrerun_cond4_mechanism_eps8192.0.json")["frontier"]["cond4_mechanism|eps=8192.0"]}
    rows = []
    fig, axs = plt.subplots(1, 2, figsize=(8, 3))
    styles = {("healthcare_lenmatched", "cond2_naive_gaussian"): ("tab:blue", "o", "healthcare, cond. 2"),
              ("healthcare_lenmatched", "cond4_mechanism"): ("tab:blue", "s", "healthcare, cond. 4"),
              ("legal_lenmatched", "cond2_naive_gaussian"): ("tab:orange", "o", "legal, cond. 2"),
              ("legal_lenmatched", "cond4_mechanism"): ("tab:orange", "s", "legal, cond. 4")}
    for (dom, cond), (col, mk, lab) in styles.items():
        xs = [e for e in EPS]
        u = [cells[(dom, cond, float(e))]["utility"] for e in xs]
        k = np.array([x["n_correct"] for x in u]); n = np.array([x["n_total"] for x in u])
        ci = np.array([wilson(a, b) for a, b in zip(k, n)])
        off = {"healthcare_lenmatched": 0.97, "legal_lenmatched": 1.03}[dom] * (0.98 if cond.startswith("cond2") else 1.02)
        axs[0].errorbar(np.array(xs) * off, k / n, yerr=[k / n - ci[:, 0], ci[:, 1] - k / n], fmt=mk, color=col, ms=3, lw=0.8, label=lab,
                        mfc="none" if cond.startswith("cond2") else col)
        adv = [cells[(dom, cond, float(e))]["attack_mechanism_aware_by_scenario"]["advantage"] for e in xs]
        axs[1].plot(xs, adv, mk + "-", color=col, ms=3, lw=0.8, label=lab, mfc="none" if cond.startswith("cond2") else col)
        for e, kk, nn, c, a in zip(xs, k, n, ci, adv):
            rows.append([dom, cond, e, "grid", int(kk), int(nn), kk / nn, c[0], c[1], a])
    for (dom, cond, e), v in fu.items():
        kk, nn = v["utility"]["n_correct"], v["utility"]["n_total"]; c = wilson(kk, nn)
        axs[0].errorbar([e * 1.15], [kk / nn], yerr=[[kk / nn - c[0]], [c[1] - kk / nn]], fmt="D", color="k", ms=3, lw=0.8)
        axs[0].annotate("†", (e * 1.25, kk / nn), fontsize=8)
        rows.append([dom, cond, e, "full-population follow-up", kk, nn, kk / nn, c[0], c[1], v["attack_mechanism_aware_by_scenario"]["advantage"]])
    for ax in axs:
        ax.set_xscale("log"); ax.set_xlabel("noise setting $\\epsilon$", fontsize=8)
    axs[0].axhline(0.5, color="gray", ls="--", lw=0.8); axs[0].set_ylabel("judge-scored utility (Wilson 95% CI)", fontsize=8)
    axs[1].set_ylabel("advantage $2|\\overline{AUROC}-0.5|$", fontsize=8)
    axs[0].legend(fontsize=6); axs[0].set_title("(a) utility", fontsize=8); axs[1].set_title("(b) distinguishability", fontsize=8)
    fig.tight_layout(); fig.savefig(out / "channel_utility_and_recoverability.pdf"); plt.close(fig)
    write_csv(out / "channel_utility_and_recoverability.csv",
              ["domain", "condition", "eps", "kind", "n_correct", "n_total", "utility", "wilson_lo", "wilson_hi", "advantage_mechanism_aware_by_scenario"], rows)


def _e2e_layer_matrix(probe):
    c1 = jl(E2E / "postgate_c1" / "privacy_c0_c1_per_layer.json")
    clip = jl(E2E / "postgate_cliponly" / "cliponly_privacy_per_layer.json")
    c2 = jl(E2E / "postgate_c2" / "c2_privacy_per_layer.json")["conditions"]
    c3 = jl(E2E / "postgate_c3" / "c3_privacy_per_layer.json")["conditions"]
    A = {"C0": [clip["C0"]["cross_schema"]["per_layer"][str(L)][probe]["macro_f1"] for L in LAY],
         "C1": [c1["C1"]["cross_schema"]["layers"][str(L)][probe]["macro_f1"] for L in LAY],
         "ClipOnly": [clip["CLIPONLY"]["cross_schema"]["per_layer"][str(L)][probe]["macro_f1"] for L in LAY]}
    B = {e: [c2[f"C2_eps{e:g}"]["cross_schema"]["per_layer"][str(L)][probe]["macro_f1"] for L in LAY] for e in EPS}
    C = {e: [c3[f"C3_eps{e:g}"]["cross_schema"]["per_layer"][str(L)][probe]["macro_f1"] for L in LAY] for e in EPS}
    return A, B, C


def fig_e2e_heatmaps(out):
    """Figures 4-5 (fig:e2e-layer-lr-heatmap, fig:e2e-layer-mlp-heatmap)."""
    for probe in ("lr", "mlp"):
        A, B, C = _e2e_layer_matrix(probe)
        fig, axs = plt.subplots(1, 3, figsize=(11, 3.4), gridspec_kw={"width_ratios": [1, 2.2, 2.2]})
        heat(axs[0], np.array(list(A.values())).T, list(A), [str(L) for L in LAY], "(a) C0, C1, ClipOnly", 0.2, 1.0)
        heat(axs[1], np.array(list(B.values())).T, [f"{e:g}" for e in EPS], [str(L) for L in LAY], "(b) C2", 0.2, 1.0, "{:.2f}")
        heat(axs[2], np.array(list(C.values())).T, [f"{e:g}" for e in EPS], [str(L) for L in LAY], "(c) C3", 0.2, 1.0, "{:.2f}")
        for ax in axs:
            ax.axhline(2.5, color="k", ls="--", lw=0.8)
        axs[0].set_ylabel("layer", fontsize=8)
        fig.suptitle(f"{probe.upper()} macro-F1, investigator I1, leave-one-schema-family-out (Qwen3-32B)", fontsize=9)
        fig.tight_layout(); fig.savefig(out / f"e2e_layer_recoverability_{probe}_c2_c3_qwen3_32b.pdf"); plt.close(fig)
        rows = [[c, "", L, v] for c, vs in A.items() for L, v in zip(LAY, vs)]
        rows += [["C2", e, L, v] for e, vs in B.items() for L, v in zip(LAY, vs)]
        rows += [["C3", e, L, v] for e, vs in C.items() for L, v in zip(LAY, vs)]
        write_csv(out / f"e2e_layer_recoverability_{probe}.csv", ["condition", "eps", "layer", "macro_f1"], rows)


def fig_c3(out):
    """Figure 6 (fig:c3-recoverability-utility)."""
    c3 = jl(E2E / "postgate_c3" / "c3_privacy_per_layer.json")["conditions"]
    u3 = jl(E2E / "postgate_c3" / "c3_utility.json")["conditions"]
    T = [c3[f"C3_eps{e:g}"]["cross_schema"]["max_statistic_test"] for e in EPS]
    f = [t["headline_max_lr_macro_f1"] for t in T]; q = [t["null_max_q95"] for t in T]; p = [t["max_stat_p"] for t in T]
    h = [u3[f"C3_eps{e:g}"]["single_hit_at_2"]["U"] for e in EPS]
    fig, axs = plt.subplots(1, 2, figsize=(7, 2.8))
    axs[0].plot(EPS, f, "o-", ms=3, label="max LR macro-F1")
    axs[0].plot(EPS, q, "k--", lw=0.8, label="$q_{0.95}$ (max-stat null)")
    axs[0].scatter([e for e, pp in zip(EPS, p) if pp < 0.05], [v for v, pp in zip(f, p) if pp < 0.05], marker="s", s=30, c="red", label="$p_{max}<0.05$", zorder=3)
    axs[0].axhline(0.983, color="gray", ls=":", lw=0.8, label="C0 / ClipOnly 0.983")
    axs[1].plot(EPS, h, "o-", ms=3, label="C3")
    axs[1].axhline(0.550, color="gray", ls=":", lw=0.8, label="C0 0.550"); axs[1].axhline(0.575, color="gray", ls="-.", lw=0.8, label="ClipOnly 0.575")
    for ax, t in zip(axs, ("(a) release-level recoverability", "(b) single-cause Hit@2")):
        ax.set_xscale("log"); ax.set_xlabel("$\\epsilon$", fontsize=8); ax.set_title(t, fontsize=8); ax.legend(fontsize=6)
    fig.tight_layout(); fig.savefig(out / "c3_recoverability_and_utility.pdf"); plt.close(fig)
    write_csv(out / "c3_recoverability_and_utility.csv", ["eps", "max_lr_macro_f1", "null_q95", "p_max", "hit2"],
              [[e, a, b, c, d] for e, a, b, c, d in zip(EPS, f, q, p, h)])


def fig_structgauss(out):
    """Figures 7-8 (fig:structgauss-noise-profile, fig:structgauss-recoverability)."""
    w = jl(E2E / "revision_r2_structured_gaussian" / "R2_LAYER_SENSITIVITY_PROFILE.json")["weights_w"]
    fig, ax = plt.subplots(figsize=(4.5, 2.4))
    ax.bar(range(64), w, color="tab:blue"); ax.axhline(1.0, color="k", ls="--", lw=0.8)
    ax.set_xlabel("layer", fontsize=8); ax.set_ylabel("$w_\\ell$", fontsize=8)
    fig.tight_layout(); fig.savefig(out / "structgauss_layer_noise_weights_qwen3_32b.pdf"); plt.close(fig)
    write_csv(out / "structgauss_layer_noise_weights.csv", ["layer", "w"], list(enumerate(w)))
    P = jl(E2E / "revision_r2_structured_gaussian" / "R2_PRIVACY_RESULTS.json")
    cond = P["conditions"] if "conditions" in P else P
    rows = []
    for probe in ("lr", "mlp"):
        Z = np.array([[cond[f"STRUCTGAUSS_eps{e:g}"]["cross_schema"]["per_layer"][str(L)][probe]["macro_f1"] for e in EPS] for L in LAY])
        fig, ax = plt.subplots(figsize=(5.5, 2.6))
        heat(ax, Z, [f"{e:g}" for e in EPS], [str(L) for L in LAY], f"StructGauss {probe.upper()} macro-F1", 0.2, 1.0, "{:.2f}")
        ax.set_xlabel("$\\epsilon$", fontsize=8); ax.set_ylabel("layer", fontsize=8)
        fig.tight_layout(); fig.savefig(out / f"e2e_layer_recoverability_structgauss_{probe}_qwen3_32b.pdf"); plt.close(fig)
        rows += [[probe, e, L, Z[i, j]] for i, L in enumerate(LAY) for j, e in enumerate(EPS)]
    write_csv(out / "structgauss_layer_recoverability.csv", ["probe", "eps", "layer", "macro_f1"], rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "figures_regenerated"))
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    for fn in (fig_layer_recoverability, fig_channel, fig_e2e_heatmaps, fig_c3, fig_structgauss):
        fn(out)
        print("wrote", fn.__doc__.strip().splitlines()[0])
    print("output:", out)


if __name__ == "__main__":
    main()
