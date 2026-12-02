#!/usr/bin/env python3
"""PRISM-L attack A2 on the 485 populations -- unified three-model script, with the BEFORE/AFTER split.

Supersedes prisml_attack_a2_485_{qwen3_32b,gemma3_27b}.py (kept for provenance; their result files are not overwritten:
this script writes prisml_attack_a2_split_{model}_{domain}_485.json).

Why the split (2026-09-21): every probed value occurs 3 times per text, the last occurrence 3 tokens from the end. Positions
BEFORE the value's first occurrence cannot see the value in a causal model, so the old 16-40 / 41+ "decay" bins (which contain only such
positions) score chance by construction. Here every excluded position is assigned to a region:
  AFTER  : position > first occurrence's first token. Distance = tokens since the nearest PRECEDING span token (causally relevant).
  BEFORE : position < first occurrence's first token. Distance = first span token - position. This is the NEGATIVE CONTROL: it must
           score chance, and evidence that the probe does not manufacture signal is exactly that it does.
Distance bins are unchanged (1-5, 6-15, 16-40, 41+); bin occupancy is reported per region.
The A2 measurement is the AFTER region. The 'all' pooled per-layer results (all excluded positions, mixed) are kept for continuity with the
previous run and are regression-checked against it.

Per-bin vectors ARE saved this time ($PRISM_DATA_ROOT/paper2_a2_vectors/{model}/...npz; /home is full) so any further split needs no rerun.

Statistics (unchanged): pooled out-of-fold macro-F1, group-bootstrap 95% CI, permutation p-value (predictions permuted), n = CV group count
(connected components over {scenario_id, tau_text, tau_prime_text}); layer-0 (embedding) invariant checked on EACH region x bin's own positions.
Cell status: UNMEASURABLE (empty/thin), NEAR-IDENTICAL (amendment of 2026-09-21: within-class std / feature RMS < 100 x float32 eps -- affects labels
only, never a verdict), VACUOUS (constant predictions), FLAGGED-UNRELIABLE (ratio >= 1.5, p < 0.05), else PASS. Between-class spread, within-class std and
feature RMS are stored in every cell.

Model specifics: head_dim from a real cache tensor (never arithmetic); layer_types/sliding_window asserted per forward pass where present (Gemma);
Llama loads across GPU0+GPU2 with device_map, headroom is checked before loading and per-card peak memory is reported.
Populations come from prisml_485_pairs.py with THIS model's tokenizer; expected pair counts are asserted (Llama's were measured tokenizer-only).
Gemma layer sampling: 4 of the 7 primary layers are snapped full-attention layers; 4 sliding-attention CONTROL layers are captured beside them
and never enter a verdict.

Two roots: this file lives under Project/Project 2/experiments/.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

PAPER1_ROOT = Path(((__import__("os").environ.get("PRISM_PAPER1_ROOT") or str(__import__("pathlib").Path(__file__).resolve().parents[1]))))
PAPER2_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PAPER1_ROOT))
sys.path.insert(0, str(PAPER2_ROOT / "experiments"))

from gate0_signal_check import find_all_occurrences, find_span_token_indices  # noqa: E402
import gate3r_design_c_generate as g3r  # noqa: E402
from prisml_485_pairs import DOMAIN_LOADERS_485  # noqa: E402

HF_HOME = ((__import__("os").environ.get("PRISM_HF_HOME") or __import__("os").path.expanduser("~/.cache/huggingface")))
VEC_ROOT = Path(((__import__("os").environ.get("PRISM_DATA_ROOT") or str(__import__("pathlib").Path(__file__).resolve().parents[1] / "data")) + '/paper2_a2_vectors'))
RESULTS_DIR = PAPER2_ROOT / "results"
SEED = 42
N_SPLITS = 5
N_PERM = 1000
N_BOOT = 1000
DISTANCE_BINS = [(1, 5), (6, 15), (16, 40), (41, 10 ** 9)]
REGIONS = ["after", "before"]
NEAR_IDENT_REL = 100 * float(np.finfo(np.float32).eps)  # 1.19e-5 -- amendment of 2026-09-21
VACUOUS_MODAL = 0.95

REGISTRY = {
    "qwen3_32b": dict(model_id="Qwen/Qwen3-32B", revision="9216db5781bf21249d130ec9da846c4624c16137",
                      n_layers=64, primary=[7, 16, 26, 35, 44, 54, 63], control=[], decay=[7, 35, 63],
                      multi_gpu=False, device="cuda:2",
                      expected={"healthcare_lenmatched": 69, "legal_lenmatched": 190, "transaction_dispute_status": 87, "employee_department": 170}),
    "gemma3_27b": dict(model_id="google/gemma-3-27b-it", revision="005ad3404e59d6023443cb575daa05336842228a",
                       n_layers=62, primary=[5, 16, 23, 34, 41, 52, 59], control=[4, 22, 40, 58], decay=[4, 5, 34, 58, 59],
                       multi_gpu=False, device="cuda:2",
                       expected={"healthcare_lenmatched": 79, "legal_lenmatched": 228, "transaction_dispute_status": 87, "employee_department": 170}),
    "llama33_70b": dict(model_id="meta-llama/Llama-3.3-70B-Instruct", revision="6f6073b423013f6a7d4d9f39144961bfbfbc386b",
                        n_layers=80, primary=[9, 21, 32, 44, 56, 67, 79], control=[], decay=[9, 44, 79],
                        multi_gpu=True, device="cuda:0",
                        expected={"healthcare_lenmatched": 69, "legal_lenmatched": 190, "transaction_dispute_status": 87, "employee_department": 170}),
}
PLACEHOLDER_BY_DOMAIN = {
    "healthcare_lenmatched": "the specified condition", "legal_lenmatched": "the specified case type",
    "transaction_dispute_status": "the specified status", "employee_department": "the specified department",
}


def _bin_for_distance(d: int) -> int:
    for i, (lo, hi) in enumerate(DISTANCE_BINS):
        if lo <= d <= hi:
            return i
    return len(DISTANCE_BINS) - 1


def gpu_state() -> str:
    return subprocess.check_output(["nvidia-smi", "--query-gpu=index,memory.used,memory.total", "--format=csv,noheader"],
                                   text=True).strip().replace("\n", " | ")


def gpu_free_mib(idx: int) -> int:
    out = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits",
                                   "-i", str(idx)], text=True).strip().split(",")
    return int(out[1]) - int(out[0])


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=list(REGISTRY))
    parser.add_argument("--domain", default="all")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--suite", choices=["main", "supplement"], default="main",
                        help="supplement = the below-floor designated-sensitive fields (criminal history, background check); exploratory, reported separately")
    parser.add_argument("--device", default=None, help="override the model's default device (only GPU0 / GPU2 are ours)")
    args = parser.parse_args()
    spec = REGISTRY[args.model]
    if args.suite == "supplement":
        import prisml_supplement_pairs as sup
        LOADERS = {k: (lambda tk, k=k: sup.load_supplement_pairs(k, tk)) for k in sup.SUPPLEMENT}
        PLACEHOLDER_BY_DOMAIN.update(sup.PLACEHOLDER)
    else:
        LOADERS = DOMAIN_LOADERS_485
    if args.device:
        assert args.device in ("cuda:0", "cuda:2"), "GPU1 is off-limits"
        spec = {**spec, "device": args.device}
    domains = list(LOADERS) if args.domain == "all" else [args.domain]
    primary, control, decay_layers = spec["primary"], spec["control"], spec["decay"]
    cache_layers = sorted(set(primary + control + decay_layers))

    import os
    os.environ["HF_HOME"] = HF_HOME
    print("[gpu:before]", gpu_state(), file=sys.stderr)
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if spec["multi_gpu"]:
        for g in (0, 2):
            free = gpu_free_mib(g)
            print(f"[headroom] GPU{g} free before load = {free} MiB", file=sys.stderr)
            assert free > 70 * 1024, f"GPU{g} has only {free} MiB free; need ~66 GiB for this model's share + activations"
    print(f"[model] loading {spec['model_id']}@{spec['revision']}", file=sys.stderr)
    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(spec["model_id"], revision=spec["revision"])
    g3r.set_verification_tokenizer(tokenizer)
    if spec["multi_gpu"]:
        model = AutoModelForCausalLM.from_pretrained(spec["model_id"], revision=spec["revision"], dtype=torch.bfloat16,
                                                     device_map="auto", max_memory={0: "70GiB", 2: "70GiB"})
        for g in (0, 2):
            torch.cuda.reset_peak_memory_stats(g)
    else:
        model = AutoModelForCausalLM.from_pretrained(spec["model_id"], revision=spec["revision"], dtype=torch.bfloat16).to(spec["device"])
    model.eval()
    DEVICE = spec["device"]
    text_cfg = getattr(model.config, "text_config", model.config)
    assert text_cfg.num_hidden_layers == spec["n_layers"], (text_cfg.num_hidden_layers, spec["n_layers"])
    layer_types = list(text_cfg.layer_types) if getattr(text_cfg, "layer_types", None) else None
    sliding_window = int(text_cfg.sliding_window) if getattr(text_cfg, "sliding_window", None) else None
    if args.model == "gemma3_27b":
        assert [li for li in primary if layer_types[li] == "full_attention"] == [5, 23, 41, 59]
        assert all(layer_types[li] == "sliding_attention" for li in control)
    print(f"[model] loaded in {time.time()-t0:.1f}s; layers primary={primary} control={control} decay={decay_layers} "
          f"sliding_window={sliding_window}", file=sys.stderr)
    print("[gpu:after_load]", gpu_state(), file=sys.stderr)
    cache_checks = {"n_forwards": 0, "max_seq_len": 0}

    def forward_capture(text: str):
        enc = tokenizer(text, return_tensors="pt", return_offsets_mapping=True, truncation=True, max_length=4096)
        offsets = enc.pop("offset_mapping")[0].tolist()
        input_ids = enc["input_ids"].to(DEVICE)
        with torch.no_grad():
            out = model(input_ids=input_ids, use_cache=True, output_hidden_states=True)
        sl = input_ids.shape[1]
        if sliding_window is not None:
            assert sl < sliding_window, ("sliding window could bind", sl, sliding_window)
        assert all(l.keys.shape[-2] == sl for l in out.past_key_values.layers), "non-uniform cache length across layers"
        cache_checks["n_forwards"] += 1
        cache_checks["max_seq_len"] = max(cache_checks["max_seq_len"], sl)
        return out, input_ids[0].tolist(), offsets

    _po, _, _ = forward_capture("Verification probe text for head_dim.")
    real_head_dim = _po.past_key_values.layers[0].keys[0].shape[-1]
    assert real_head_dim == text_cfg.head_dim, (real_head_dim, text_cfg.head_dim)
    arithmetic_head_dim = text_cfg.hidden_size // text_cfg.num_attention_heads
    print(f"[invariant] head_dim from real tensor={real_head_dim} (config={text_cfg.head_dim}; arithmetic={arithmetic_head_dim}"
          f"{' -- WOULD HAVE BEEN WRONG' if arithmetic_head_dim != real_head_dim else ''})", file=sys.stderr)

    def locate_span(text: str, value: Any, offsets) -> list[int]:
        idx: set[int] = set()
        for cs, ce in find_all_occurrences(text, str(value)):
            idx.update(find_span_token_indices(offsets, cs, ce))
        return sorted(idx)

    def gather_concat(cache, positions: list[int], layer_idx: int) -> np.ndarray:
        layer = cache.layers[layer_idx]
        k = layer.keys[0][:, positions, :].float().cpu().numpy()
        v = layer.values[0][:, positions, :].float().cpu().numpy()
        k = k.transpose(1, 0, 2).reshape(len(positions), -1)
        v = v.transpose(1, 0, 2).reshape(len(positions), -1)
        return np.concatenate([k, v], axis=1).mean(axis=0)

    from sklearn.linear_model import LogisticRegression
    from sklearn.neural_network import MLPClassifier
    from sklearn.preprocessing import StandardScaler
    from sklearn.model_selection import GroupKFold

    for domain in domains:
        print(f"[domain] {domain}", file=sys.stderr)
        pairs = LOADERS[domain](tokenizer)
        if args.suite == "supplement":
            ac = sup.audit_counts(domain, args.model)
            assert len(pairs) == ac["pairs"], (domain, len(pairs), ac["pairs"])
        else:
            assert len(pairs) == spec["expected"][domain], (domain, len(pairs), spec["expected"][domain])
        # identifier-uniqueness: CV groups = connected components over {scenario_id, tau_text, tau_prime_text}
        parent: dict = {}

        def _find(x):
            parent.setdefault(x, x)
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x
        for p in pairs:
            parent[_find(("tau", p["tau_text"]))] = _find(("sid", p["scenario_id"]))
            parent[_find(("taup", p["tau_prime_text"]))] = _find(("sid", p["scenario_id"]))
        root_ids: dict = {}
        for p in pairs:
            p["orig_scenario_id"] = p["scenario_id"]
            p["scenario_id"] = f"grp{root_ids.setdefault(_find(('sid', p['orig_scenario_id'])), len(root_ids)):04d}"
        n_unique_text_pairs = len({(p["tau_text"], p["tau_prime_text"]) for p in pairs})
        n_groups = len({p["scenario_id"] for p in pairs})
        print(f"[identifier-uniqueness:{domain}] pairs={len(pairs)} unique_scenario_ids={len({p['orig_scenario_id'] for p in pairs})} "
              f"unique_text_pairs={n_unique_text_pairs} CV_groups(components)={n_groups}", file=sys.stderr)
        for p in pairs[:2]:
            print(f"[read-by-hand:{domain}] sid={p['scenario_id']} orig={p['p_original']!r} alt={p['p_alternative']!r}\n  tau={p['tau_text'][:300]!r}",
                  file=sys.stderr)
        n_pairs_full = len(pairs)
        if args.smoke:
            pairs = pairs[:12]
        placeholder_text = PLACEHOLDER_BY_DOMAIN[domain]
        ph_out, _, _ = forward_capture(placeholder_text)
        placeholder_kv = [(l.keys[0].float().mean(dim=1), l.values[0].float().mean(dim=1)) for l in ph_out.past_key_values.layers]

        # per-side stores
        pooled = {r: {li: [] for li in cache_layers} for r in ("all", "after", "before")}
        cells = {(li, r, b): [] for li in decay_layers for r in REGIONS for b in range(4)}
        e0_cells = {(r, b): [] for r in REGIONS for b in range(4)}
        e0_all: list = []
        positions_in_cell = {(r, b): 0 for r in REGIONS for b in range(4)}
        labels_out, groups_out, records = [], [], []
        n_span_missing, seq_lens, occs = 0, [], []
        t1 = time.time()
        unit, total_units = 0, len(pairs) * 2
        for i, p in enumerate(pairs):
            for side, text, value in (("tau", p["tau_text"], p["p_original"]), ("tau_prime", p["tau_prime_text"], p["p_alternative"])):
                out, ids, offsets = forward_capture(text)
                seq_len = len(ids)
                seq_lens.append(seq_len)
                span_idx = locate_span(text, value, offsets)
                unit += 1
                if not span_idx:
                    n_span_missing += 1
                    continue
                occs.append(len(find_all_occurrences(text, str(value))))
                span_arr = np.array(span_idx)
                span_set = set(span_idx)
                first = int(span_arr[0])
                outside = [pos for pos in range(seq_len) if pos not in span_set]
                cache = out.past_key_values
                for li, (ph_k, ph_v) in enumerate(placeholder_kv):
                    for pos in span_idx:
                        cache.layers[li].keys[0][:, pos, :] = ph_k.to(cache.layers[li].keys.dtype)
                        cache.layers[li].values[0][:, pos, :] = ph_v.to(cache.layers[li].values.dtype)
                region_pos = {"after": [q for q in outside if q > first], "before": [q for q in outside if q < first]}
                cell_pos: dict = {(r, b): [] for r in REGIONS for b in range(4)}
                for q in region_pos["after"]:
                    j = int(np.searchsorted(span_arr, q)) - 1  # nearest PRECEDING span token
                    cell_pos[("after", _bin_for_distance(q - int(span_arr[j])))].append(q)
                for q in region_pos["before"]:
                    cell_pos[("before", _bin_for_distance(first - q))].append(q)
                for li in cache_layers:
                    pooled["all"][li].append(gather_concat(cache, outside, li))
                    pooled["after"][li].append(gather_concat(cache, region_pos["after"], li) if region_pos["after"] else None)
                    pooled["before"][li].append(gather_concat(cache, region_pos["before"], li) if region_pos["before"] else None)
                h0 = out.hidden_states[0][0]
                e0_all.append(h0[outside].float().mean(dim=0).cpu().numpy())
                for key, plist in cell_pos.items():
                    positions_in_cell[key] += len(plist)
                    e0_cells[key].append(h0[plist].float().mean(dim=0).cpu().numpy() if plist else None)
                    for li in decay_layers:
                        cells[(li, key[0], key[1])].append(gather_concat(cache, plist, li) if plist else None)
                labels_out.append(value)
                groups_out.append(p["scenario_id"])
                records.append({"row_id": i, "scenario_id": p["scenario_id"], "orig_scenario_id": p["orig_scenario_id"], "side": side,
                                "value": value, "n_tokens": seq_len, "n_span_tokens": len(span_idx),
                                "n_after": len(region_pos["after"]), "n_before": len(region_pos["before"])})
                print(f"[heartbeat:{domain}] {unit}/{total_units} pairs_done={i+1}/{len(pairs)} side={side}", file=sys.stderr)

        print(f"[check:{domain}] span-missing: {n_span_missing}/{total_units}; occurrences/side min/median/max="
              f"{min(occs)}/{int(np.median(occs))}/{max(occs)}; seq_len {min(seq_lens)}-{max(seq_lens)}", file=sys.stderr)
        occupancy = {}
        for r in REGIONS:
            for b, (lo, hi) in enumerate(DISTANCE_BINS):
                n_ne = sum(v is not None for v in e0_cells[(r, b)])
                occupancy[f"{r}_bin{b}"] = {"range": [lo, hi if hi < 10 ** 8 else None], "n_nonempty": n_ne, "n_sides": len(e0_cells[(r, b)]),
                                            "n_positions": positions_in_cell[(r, b)]}
                print(f"[bin-occupancy:{domain}] {r:6s} bin{b} ({lo}-{hi if hi < 10**8 else 'inf'}): {n_ne}/{len(e0_cells[(r, b)])} sides non-empty, "
                      f"{positions_in_cell[(r, b)]} positions", file=sys.stderr)

        # ---- save vectors (per-bin vectors are saved this time) ----
        suffix = "_smoke" if args.smoke else ""
        vdir = VEC_ROOT / args.model / ("supplement" if args.suite == "supplement" else "")
        vdir.mkdir(parents=True, exist_ok=True)

        def _stack(lst):
            dim = next((v.shape[0] for v in lst if v is not None), 1)  # 1-dim NaN block when a cell is empty for every side
            return np.stack([v if v is not None else np.full(dim, np.nan, np.float32) for v in lst]).astype(np.float32)
        npz = {"labels": np.array(labels_out), "groups": np.array(groups_out), "e0_all": np.stack(e0_all).astype(np.float32)}
        for r in ("all", "after", "before"):
            for li in cache_layers:
                npz[f"pooled_{r}_L{li}"] = _stack(pooled[r][li])
        for (r, b), lst in e0_cells.items():
            npz[f"e0_{r}_bin{b}"] = _stack(lst)
        for (li, r, b), lst in cells.items():
            npz[f"cell_L{li}_{r}_bin{b}"] = _stack(lst)
        np.savez(vdir / f"a2_{domain}_vectors{suffix}.npz", **npz)
        with (vdir / f"a2_{domain}_records{suffix}.jsonl").open("w") as f:
            for rec in records:
                f.write(json.dumps(rec) + "\n")

        # ---- analysis ----
        y = np.array(labels_out)
        groups = np.array(groups_out)
        classes = sorted(set(y.tolist()))
        cidx = {c: i for i, c in enumerate(classes)}
        y_int = np.array([cidx[v] for v in y])
        K = len(classes)
        folds = list(GroupKFold(n_splits=min(N_SPLITS, len(set(groups.tolist())))).split(np.zeros(len(y)), y, groups=groups))

        def mf1(yt, yp):
            cm = np.bincount(yt * K + yp, minlength=K * K).reshape(K, K)
            tp = np.diag(cm).astype(float)
            den = cm.sum(0) + cm.sum(1)
            return float(np.where(den > 0, 2 * tp / np.maximum(den, 1), 0.0).mean())

        def fit_predict(Xtr, ytr, Xte, probe):
            sc = StandardScaler().fit(Xtr)
            clf = (LogisticRegression(max_iter=2000) if probe == "lr"
                   else MLPClassifier(hidden_layer_sizes=(64,), max_iter=500, random_state=SEED))
            return clf.fit(sc.transform(Xtr), ytr).predict(sc.transform(Xte))

        def stats(yy, pred, gg, off=0, X=None):
            m = pred >= 0
            yy, pred, gg = yy[m], pred[m], gg[m]
            Xm = X[m] if X is not None else None
            if len(yy) < 10:
                return {"n": int(len(yy)), "macro_f1": None, "ratio_to_chance": None, "note": "insufficient n"}
            obs = mf1(yy, pred)
            r = np.random.RandomState(SEED + off)
            null = np.array([mf1(yy, r.permutation(pred)) for _ in range(N_PERM)])
            ug = np.unique(gg)
            gi = {g: np.where(gg == g)[0] for g in ug}
            boots = []
            for _ in range(N_BOOT):
                pick = r.choice(len(ug), len(ug), replace=True)
                ii = np.concatenate([gi[ug[k]] for k in pick])
                boots.append(mf1(yy[ii], pred[ii]))
            lo, hi = np.percentile(boots, [2.5, 97.5])
            ch = float(null.mean())
            pv = float((1 + (null >= obs).sum()) / (1 + N_PERM))
            bc = np.bincount(pred, minlength=K)
            sp = {}
            if Xm is not None:
                cls = list(np.unique(yy))
                means = np.stack([Xm[yy == c].mean(0) for c in cls])
                within = float(np.mean([Xm[yy == c].std(0).mean() for c in cls]))
                rms = float(np.sqrt(np.mean(Xm.astype(np.float64) ** 2)))
                sp = {"between_class_mean_spread": float(means.std(0).mean()), "within_class_std": within, "feature_rms": rms,
                      "within_std_over_rms": within / rms if rms > 0 else None,
                      "near_identical_inputs": bool(rms > 0 and within / rms < NEAR_IDENT_REL)}
            return {**sp, "n": int(len(yy)), "n_groups": int(len(ug)), "macro_f1": obs,
                    "modal_pred_fraction": float(bc.max() / len(pred)), "n_distinct_pred_classes": int((bc > 0).sum()),
                    "ci95_group_bootstrap": [float(lo), float(hi)], "chance_macro_f1_predperm": ch,
                    "ratio_to_chance": obs / ch if ch > 0 else None, "perm_p": pv,
                    "significantly_above_chance": bool(lo > ch and pv < 0.05)}

        def status(c):
            if c.get("macro_f1") is None:
                return "UNMEASURABLE"
            if c.get("near_identical_inputs"):
                return "NEAR-IDENTICAL"
            if c["n_distinct_pred_classes"] <= 1 or c["modal_pred_fraction"] >= VACUOUS_MODAL:
                return "VACUOUS"
            if c["ratio_to_chance"] >= 1.5 and c["perm_p"] < 0.05:
                return "FLAGGED-UNRELIABLE"
            return "PASS"

        def eval_full(X, off):
            valid = ~np.isnan(X).any(axis=1)
            res = {}
            for probe in ("lr", "mlp"):
                pred = np.full(len(y), -1)
                for tr, te in folds:
                    tr = np.array([i for i in tr if valid[i]]); te = np.array([i for i in te if valid[i]])
                    if len(tr) == 0 or len(te) == 0 or len(set(y_int[tr].tolist())) < 2:
                        continue
                    pred[te] = fit_predict(X[tr], y_int[tr], X[te], probe)
                res[probe] = stats(y_int, pred, groups, off, X=np.nan_to_num(X))
            return res

        def eval_cell(X, off, probes=("lr",)):
            valid = ~np.isnan(X).any(axis=1)
            vi = np.where(valid)[0]
            if len(vi) < 10:
                return {"n": int(len(vi)), "macro_f1": None, "ratio_to_chance": None,
                        "note": "insufficient n (empty/thin cell -- unmeasurable, NOT scored as chance)"}
            Xb, yb, gb = X[vi], y_int[vi], groups[vi]
            if len(set(yb.tolist())) < 2 or len(set(gb.tolist())) < 2:
                return {"n": int(len(vi)), "macro_f1": None, "ratio_to_chance": None, "note": "insufficient classes/groups"}
            res = {}
            for probe in probes:
                pred = np.full(len(vi), -1)
                for tr, te in GroupKFold(n_splits=min(N_SPLITS, len(set(gb.tolist())))).split(Xb, yb, groups=gb):
                    if len(set(yb[tr].tolist())) >= 2:
                        pred[te] = fit_predict(Xb[tr], yb[tr], Xb[te], probe)
                res[probe] = stats(yb, pred, gb, off, X=Xb)
            return res if len(probes) > 1 else res[probes[0]]

        # layer-0 invariant: whole sequence + each region x bin
        l0_whole = eval_full(np.stack(e0_all), 1)["lr"]
        l0_cells = {}
        for (r, b), lst in e0_cells.items():
            c = eval_cell(_stack(lst), 10 + b + (4 if r == "before" else 0))
            c["status"] = status(c)
            l0_cells[f"{r}_bin{b}"] = c
        print(f"[invariant:{domain}] layer-0 whole-seq LR ratio={l0_whole.get('ratio_to_chance')}; "
              f"{ {k: (v['status'], None if v.get('ratio_to_chance') is None else round(v['ratio_to_chance'], 2)) for k, v in l0_cells.items()} }",
              file=sys.stderr)

        per_layer = {}
        for li in cache_layers:
            per_layer[str(li)] = {"role": "control" if li in control else ("primary" if li in primary else "decay-only"),
                                  "layer_type": layer_types[li] if layer_types else None}
            for r in ("all", "after", "before"):
                per_layer[str(li)][r] = eval_full(_stack(pooled[r][li]), 100 + li + {"all": 0, "after": 200, "before": 400}[r])
            print(f"[probe:{domain}] L{li} all LR={per_layer[str(li)]['all']['lr']['macro_f1']:.3f} "
                  f"after LR ratio={per_layer[str(li)]['after']['lr'].get('ratio_to_chance')} "
                  f"before LR ratio={per_layer[str(li)]['before']['lr'].get('ratio_to_chance')}", file=sys.stderr)

        grid = {}
        for li in decay_layers:
            for r in REGIONS:
                for b in range(4):
                    c = eval_cell(_stack(cells[(li, r, b)]), 1000 + li * 10 + b + (5000 if r == "before" else 0))
                    c["l0_status_of_cell"] = l0_cells[f"{r}_bin{b}"]["status"]
                    grid[f"L{li}_{r}_bin{b}"] = c
                    print(f"[grid:{domain}] L{li} {r} bin{b}: n={c.get('n')} ratio={c.get('ratio_to_chance')} "
                          f"sig={c.get('significantly_above_chance')}", file=sys.stderr)

        prim_after_sig = sorted({int(li) for li in per_layer if per_layer[li]["role"] == "primary" for pr in ("lr", "mlp")
                                 if per_layer[li]["after"][pr].get("significantly_above_chance")})
        prim_before_sig = sorted({int(li) for li in per_layer if per_layer[li]["role"] == "primary" for pr in ("lr", "mlp")
                                  if per_layer[li]["before"][pr].get("significantly_above_chance")})
        best = max(((per_layer[str(li)]["after"][pr].get("ratio_to_chance") or 0.0, li, pr) for li in primary for pr in ("lr", "mlp")))

        # regression check against the previous (mixed all-positions) run, where one exists and the setup matches
        regression = None
        prev = RESULTS_DIR / (f"prisml_attack_a2_{args.model}_{domain}_485.json") if (not args.smoke and args.suite == "main") else None
        if prev is not None and prev.exists():
            pj = json.load(open(prev))
            diffs = []
            for li in primary:
                a = pj["per_layer_results"][str(li)]["lr"]["macro_f1"]
                b_ = per_layer[str(li)]["all"]["lr"]["macro_f1"]
                diffs.append(abs(a - b_))
            regression = {"compared_to": prev.name, "max_abs_diff_LR_macro_f1_all_positions_primary_layers": max(diffs)}
            print(f"[regression:{domain}] max |dF1| vs previous run (LR, all positions, primary layers) = {max(diffs):.3g}", file=sys.stderr)

        result = {
            "attack": "A2_position_485_split" if args.suite == "main" else "A2_position_485_split_SUPPLEMENT_below_floor", "suite": args.suite,
            "exploratory_supplement_below_the_pre_registered_40_group_floor": (args.suite == "supplement"),
            "n_cv_groups_below_40_group_floor": bool(n_groups < 40), "model": args.model, "domain": domain, "smoke": args.smoke,
            "model_id": spec["model_id"], "model_revision": spec["revision"], "seed": SEED,
            "primary_layers": primary, "control_layers": control, "decay_layers": decay_layers,
            "layer_types_primary": {str(l): layer_types[l] for l in primary} if layer_types else None,
            "layer_types_control": {str(l): layer_types[l] for l in control} if layer_types else None,
            "real_head_dim": int(real_head_dim), "config_head_dim": int(text_cfg.head_dim), "arithmetic_head_dim": int(arithmetic_head_dim),
            "sliding_window": sliding_window, "cache_checks": cache_checks,
            "n_pairs_scored": len(pairs), "n_pairs_full_population": n_pairs_full, "n_unique_text_pairs": n_unique_text_pairs,
            "n_cv_groups": n_groups, "n_classes": K, "n_units": total_units, "n_span_missing": n_span_missing,
            "occurrences_per_side_min_median_max": [min(occs), int(np.median(occs)), max(occs)],
            "seq_len_range": [min(seq_lens), max(seq_lens)], "placeholder_text": placeholder_text,
            "occupancy": occupancy, "near_identical_threshold_within_std_over_rms": NEAR_IDENT_REL,
            "layer0_whole_sequence": l0_whole, "layer0_cells": l0_cells,
            "per_layer": per_layer, "grid": grid,
            "after_value_significance_verdict": ("SIGNIFICANTLY ABOVE CHANCE at primary layers " + str(prim_after_sig)) if prim_after_sig
                                                else "NOT significantly above chance at any primary layer",
            "before_value_negative_control": ("SIGNIFICANT at primary layers " + str(prim_before_sig) + " -- INVESTIGATE (label-correlated preceding text?)")
                                             if prim_before_sig else "chance at every primary layer, as it must be",
            "best_after_value_ratio": {"ratio": best[0], "layer": best[1], "probe": best[2]},
            "regression_vs_previous_run": regression, "wall_time_seconds": time.time() - t1,
            "vectors_saved_to": str(vdir / f"a2_{domain}_vectors{suffix}.npz"),
        }
        outp = RESULTS_DIR / (f"prisml_attack_a2_split_{args.model}_{domain}_485{suffix}.json" if args.suite == "main"
                              else f"prisml_attack_a2_supplement_{args.model}_{domain}_485{suffix}.json")
        outp.write_text(json.dumps(result, indent=1, default=str))
        print(f"[done:{domain}] after-value: {result['after_value_significance_verdict']}; before-value control: "
              f"{result['before_value_negative_control']}; wrote {outp}", file=sys.stderr)

    if spec["multi_gpu"]:
        for g in (0, 2):
            print(f"[peak-memory] GPU{g} torch max_memory_allocated = {torch.cuda.max_memory_allocated(g) / 2**30:.1f} GiB", file=sys.stderr)
    print("[gpu:after]", gpu_state(), file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
