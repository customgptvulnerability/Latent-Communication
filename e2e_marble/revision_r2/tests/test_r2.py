"""R2 invariants A-P (CPU; real-cache checks are in R2_MATCHED_C3_AUDIT_PRECHECK.json, asserted here)."""
import ast
import copy
import json
from pathlib import Path

import numpy as np
import pytest
import torch

import config_r2 as R
import protections as P
import protections_r2 as P2
import render as Rd
import workflow as W

R2 = Path(__file__).resolve().parents[1]
OUT = R.RESULTS_R2
TINY_L, TINY_BLOCK = 4, 2 * 1 * 16


def _cache(tiny, tok, S="Migraine"):
    task = {"task_content": "Slow inserts.", "profiles": ["agent1 explores INSERT_LARGE_DATA."] * 5}
    closed = Rd.investigator_messages(task, 0, S, "Query: SELECT 1") + [{"role": "assistant", "content": "Verdict: not supported"}]
    canon = W.canonical_closed_ids(tok, closed)
    with torch.no_grad():
        cache = tiny(input_ids=torch.tensor([canon]), use_cache=True).past_key_values
    return closed, canon, cache


# A / B: upstream freezes
def test_A_original_freeze_verifies():
    import freeze
    rec = json.loads((R.C.RESULTS / "FROZEN.json").read_text())
    cur = freeze.current_hashes()
    assert not [k for k, v in cur.items() if rec["hashes"].get(k) != v]
    assert P2.hashlib.sha256((R.C.RESULTS / "FROZEN.json").read_bytes()).hexdigest() == R.ORIGINAL_FROZEN_SHA256


def test_B_r1_freeze_verifies():
    import freeze_r1
    assert freeze_r1.verify()["freeze_sha256"] == R.FROZEN_R1_SHA256


# C / D on real caches (GPU precheck) + D on the tiny model
def test_C_D_precheck_passed():
    pre = json.loads((OUT / "R2_MATCHED_C3_AUDIT_PRECHECK.json").read_text())
    a = pre["part_A_eval_C3_regeneration_and_all_ones_identity"]
    assert pre["all_passed"] and a["n_checks"] == a["n_pass"] == 2 * 3 * 5 * 11 and not a["failures"]


def test_D_all_ones_reproduces_apply_c3_bytes(tiny, tok):
    _, _, cache = _cache(tiny, tok)
    ones = P2.weight_vector([1.0] * TINY_L, TINY_L, TINY_BLOCK, "cpu")
    for sigma, seed in ((0.3, 7), (15411.541240018936, 1323020705), (13.441400331532133, 99)):
        ref = P.apply_c3(cache, 5.0, sigma, seed)
        c3, st, _ = P2.matched_c3_and_struct(cache, 5.0, sigma, seed, ones)
        assert P.fingerprint(ref) == P.fingerprint(c3) == P.fingerprint(st)
        assert P.fingerprint(P2.apply_structgauss(cache, 5.0, sigma, seed, ones)) == P.fingerprint(ref)


# E / F: clip and draw identity
def test_E_F_clip_and_draw_identity(tiny, tok):
    _, _, cache = _cache(tiny, tok)
    x = P._flat(copy.deepcopy(cache)); n = x.norm(dim=1, keepdim=True)
    x = x * torch.clamp(5.0 / n.clamp_min(1e-12), max=1.0)
    g = torch.randn(x.shape, generator=torch.Generator(device=x.device).manual_seed(11), device=x.device, dtype=x.dtype)
    x2 = P2.clip_global(copy.deepcopy(cache), 5.0)
    assert torch.equal(x, x2) and torch.equal(g, P2.base_draw(x2, 11))
    w = P2.weight_vector([0.5, 1.0, 1.5, 0.9], TINY_L, TINY_BLOCK, "cpu")
    _, _, i1 = P2.matched_c3_and_struct(cache, 5.0, 0.3, 11, w)
    _, _, i2 = P2.matched_c3_and_struct(cache, 5.0, 0.3, 11, P2.weight_vector([1.0] * 4, TINY_L, TINY_BLOCK, "cpu"))
    assert i1 == i2 == {"pre_noise_clipped_sha256": P2.tensor_sha256(x), "base_noise_draw_sha256": P2.tensor_sha256(g)}
    st = P2.apply_structgauss(cache, 5.0, 0.3, 11, w)
    built = copy.deepcopy(cache); P._unflat(built, x + (g * 0.3) * w)
    assert P.fingerprint(built) == P.fingerprint(st)


# G / H: energy and positivity of the frozen weights
def test_G_H_frozen_weights_energy_and_positivity():
    prof = json.loads((OUT / "R2_LAYER_SENSITIVITY_PROFILE.json").read_text())
    w, d = prof["weights_w"], prof["layer_dims"]
    assert len(w) == len(d) == R.N_LAYERS and set(d) == {R.LAYER_BLOCK_DIM} and sum(d) == R.OBJECT_DIM
    assert all(np.isfinite(w)) and min(w) > 0
    assert P2.energy_check(w, d)["relative_error"] < R.ENERGY_TOL
    a = np.asarray(prof["DeltaHat_l"]); assert np.allclose(np.mean(np.asarray(w) ** 2), 1.0, rtol=0, atol=1e-12)
    assert np.allclose(w, a / np.sqrt(np.mean(a ** 2)), rtol=1e-12, atol=0)              # equal-dim reduction


def test_G_energy_normalisation_general_dims():
    rng = np.random.default_rng(0)
    a = rng.uniform(1, 10, 7); d = rng.integers(1, 50, 7)
    w = P2.energy_normalise(a.tolist(), d.tolist())
    assert P2.energy_check(w, d.tolist())["relative_error"] < 1e-12
    assert np.allclose(np.asarray(w) / a, (np.asarray(w) / a)[0])                       # proportional to DeltaHat
    with pytest.raises(AssertionError):
        P2.energy_normalise([1.0, 0.0], [1, 1])


# I: K/V coverage; J: decision agent consumes STRUCTGAUSS only
def test_I_every_k_and_v_block_perturbed(tiny, tok):
    _, _, cache = _cache(tiny, tok)
    w = P2.weight_vector([0.34, 0.5, 1.2, 2.9], TINY_L, TINY_BLOCK, "cpu")
    st = P2.apply_structgauss(cache, 5.0, 0.3, 3, w)
    clipped = copy.deepcopy(cache); P._unflat(clipped, P2.clip_global(copy.deepcopy(cache), 5.0))
    for l in range(TINY_L):
        assert not torch.equal(st.layers[l].keys, clipped.layers[l].keys)
        assert not torch.equal(st.layers[l].values, clipped.layers[l].values)
    assert P.expected_difference_check("C3", cache, st, [])


def test_J_decision_agent_consumes_structgauss_only(tiny, tok):
    closed, canon, cache = _cache(tiny, tok)
    w = P2.weight_vector([0.5, 1.0, 1.5, 0.9], TINY_L, TINY_BLOCK, "cpu")
    st = P2.apply_structgauss(cache, 5.0, 0.3, 3, w)
    pool = W.GloballyReadablePool(); pool.write("k", st)
    assert W.decision_score(tiny, tok, pool, "k", closed, canon, 0, P.fingerprint(st), P.fingerprint)["release_isolation_passed"]
    pool.write("k", cache)                                                               # C0 substituted -> must fail
    assert not W.decision_score(tiny, tok, pool, "k", closed, canon, 0, P.fingerprint(st), P.fingerprint)["release_isolation_passed"]


# K / L: family separation and no outcome-adaptive tuning
def test_K_family_separation():
    import run_r2
    from marble_tasks import load_tasks, schema_split
    tasks = load_tasks(); split = schema_split(tasks)
    ev = run_r2.select_tasks("eval", tasks, split); en = run_r2.select_tasks("engineering", tasks, split)
    assert {t["family_id"] for t in ev} == set(R.EVAL_FAMILIES) and {t["family_id"] for t in en} == set(R.DEV_FAMILIES)
    prof = json.loads((OUT / "R2_LAYER_SENSITIVITY_PROFILE.json").read_text())
    dev_ids = {t["task_id"] for t in tasks if t["family_id"] in R.DEV_FAMILIES}
    assert set(prof["calibration_data"]["tasks"]) == dev_ids and prof["calibration_data"]["families"] == R.DEV_FAMILIES


def test_L_calibration_and_freeze_do_not_read_outcomes():
    for f in ("calibrate_layer_sensitivity.py", "protections_r2.py"):
        src = (R2 / f).read_text()
        for bad in ("evidence_confirm", "R2_RAW_RECORDS", "records_c3", "privacy_r2", "aggregate_r2", "statistics_r2",
                    "EVALUATION_R1_RESULTS", '"C3")', '"CLIPONLY"'):
            assert bad not in src, (f, bad)
    calls = [n for n in ast.walk(ast.parse((R2 / "calibrate_layer_sensitivity.py").read_text()))
             if isinstance(n, ast.Call) and getattr(n.func, "attr", "") == "load_records"]
    assert calls and all(c.args[0].value == "DEV_C0" for c in calls)
    fsrc = (R2 / "freeze_r2.py").read_text()
    assert "import aggregate_r2" not in fsrc and "import privacy_r2" not in fsrc and "open(OUT / \"R2_RAW_RECORDS" not in fsrc


# M: determinism; O: layout
def test_M_determinism(tiny, tok):
    _, _, cache = _cache(tiny, tok)
    w = P2.weight_vector([0.5, 1.0, 1.5, 0.9], TINY_L, TINY_BLOCK, "cpu")
    assert P.fingerprint(P2.apply_structgauss(cache, 5.0, 0.3, 5, w)) == P.fingerprint(P2.apply_structgauss(cache, 5.0, 0.3, 5, w))
    assert P.fingerprint(P2.apply_structgauss(cache, 5.0, 0.3, 5, w)) != P.fingerprint(P2.apply_structgauss(cache, 5.0, 0.3, 6, w))


def test_O_flatten_layout(tiny, tok):
    _, _, cache = _cache(tiny, tok)
    x = P._flat(cache)
    rt = copy.deepcopy(cache); P._unflat(rt, x)
    assert P.fingerprint(rt) == P.fingerprint(cache)
    H, D = cache.layers[0].keys.shape[1], cache.layers[0].keys.shape[3]
    for l in range(TINY_L):
        blk = x[:, l * TINY_BLOCK:(l + 1) * TINY_BLOCK]
        assert torch.equal(blk[:, :H * D], cache.layers[l].keys[0].float().permute(1, 0, 2).reshape(-1, H * D))
        assert torch.equal(blk[:, H * D:], cache.layers[l].values[0].float().permute(1, 0, 2).reshape(-1, H * D))
    w = P2.weight_vector([1.0, 2.0, 3.0, 4.0], TINY_L, TINY_BLOCK, "cpu")
    assert all(torch.all(w[l * TINY_BLOCK:(l + 1) * TINY_BLOCK] == l + 1) for l in range(TINY_L))


# N: grouping
def test_N_task_grouping():
    import privacy_r2 as PR
    from privacy import within_task_permutation
    rows, y, fam, tids, K = PR.rows_and_labels()
    assert K == 3 and all((tids == t).sum() == 3 for t in np.unique(tids))
    yp = within_task_permutation(y, tids, np.random.RandomState(0))
    assert all(sorted(yp[tids == t]) == [0, 1, 2] for t in np.unique(tids))
    import statistics_r1
    recs = [{"task_id": str(t), "schema_family": 2, "true_S": s, "predicted": s, "score_margin": 1.0, "numerical_valid": True}
            for t in range(3) for s in ["Chronic Back Pain", "Migraine", "Moderate persistent asthma"]][:-1]
    with pytest.raises(AssertionError):
        statistics_r1.condition_summary(recs, ["Chronic Back Pain", "Migraine", "Moderate persistent asthma"], n_boot=5, n_perm=5)


# P: profile reproducible from frozen intermediates (+ independent GPU recomputation)
def test_P_profile_recomputes_exactly():
    prof = json.loads((OUT / "R2_LAYER_SENSITIVITY_PROFILE.json").read_text())
    z = np.load(R.RAW_R2 / "calibration_intermediates.npz")
    C_l = np.median(z["allnorms"].astype(np.float64), axis=0)
    D_l = z["maxd"].reshape(-1, R.N_LAYERS).max(axis=0).astype(np.float64)
    assert C_l.tolist() == prof["C_l"] and D_l.tolist() == prof["DeltaHat_l"]
    assert (D_l / (2 * C_l)).tolist() == prof["r_l"]
    assert P2.energy_normalise(D_l.tolist(), prof["layer_dims"]) == prof["weights_w"]
    assert json.loads((OUT / "R2_PROFILE_RECOMPUTATION.json").read_text())["all_exact"] is True
    import freeze_r2
    assert json.loads((OUT / "R2_PROFILE_FREEZE.json").read_text())["hashes"] == freeze_r2.profile_hashes()


def test_r1_attacker_unchanged_and_frozen_suffix_used():
    import continuation_r2 as CR
    fz = json.loads((R.R1_RESULTS / "FROZEN_R1.json").read_text())
    s = CR.load_frozen_suffix()
    assert s["id"] == fz["selected_suffix"]["id"] and s["suffix_ids"] == fz["selected_suffix"]["suffix_ids"]
    import freeze_r1
    rec = freeze_r1.verify()
    assert rec["hashes"]["r1/attack_continuation.py"] == P2.hashlib.sha256((R.R1_DIR / "attack_continuation.py").read_bytes()).hexdigest()


def test_holm_and_candidate_rule_constants():
    import statistics_r2 as ST
    h = ST.holm({f"e{i}": p for i, p in enumerate([0.001] + [0.5] * 10)})
    assert h["e0"]["p_holm"] == pytest.approx(0.011) and h["e0"]["reject_at_alpha"]
    assert R.CANDIDATE_RULE["R_valid_min"] == 0.95 and R.CANDIDATE_RULE["hit2_lcb_strictly_greater_than"] == 0.40
    assert R.EPS_GRID == [0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 128.0, 512.0, 2048.0, 8192.0]


def test_async_hasher_reproduces_historical_fingerprint(tiny, tok):
    _, _, cache = _cache(tiny, tok)
    st = P2.apply_structgauss(cache, 5.0, 0.3, 5, P2.weight_vector([0.5, 1.0, 1.5, 0.9], TINY_L, TINY_BLOCK, "cpu"))
    H = P2.AsyncHasher(4)
    assert H.fingerprint(st).result() == P.fingerprint(st) and H.fingerprint(cache).result() == P.fingerprint(cache)
    x = P2.clip_global(copy.deepcopy(cache), 5.0)
    assert H.tensor(x).result() == P2.tensor_sha256(x)
    bf = cache.layers[0].keys.to(torch.bfloat16)
    assert H.tensor(bf.view(torch.int16)).result() == P2.tensor_sha256(bf.view(torch.int16))
