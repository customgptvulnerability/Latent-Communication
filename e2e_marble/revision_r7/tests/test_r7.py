"""R7 lightweight invariants (CPU, tiny bf16 Qwen3 + reads of frozen historical records). Real-cache checks (historical
CLIPONLY / C3_eps8192 fingerprint reproduction, replicate draw identity on Qwen3-32B caches) are in precheck_r7.py, which
needs the GPU and is NOT exercised here."""
import copy
import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch

import config_r7 as R
import protections as P
import protections_r7 as P7
import render as Rd
import workflow as W

R7 = Path(__file__).resolve().parents[1]
C_TINY = 5.0


def _cache(tiny, tok, S="Migraine"):
    task = {"task_content": "Slow inserts.", "profiles": ["agent1 explores INSERT_LARGE_DATA."] * 5}
    closed = Rd.investigator_messages(task, 0, S, "Query: SELECT 1") + [{"role": "assistant", "content": "Verdict: not supported"}]
    canon = W.canonical_closed_ids(tok, closed)
    with torch.no_grad():
        cache = tiny(input_ids=torch.tensor([canon]), use_cache=True).past_key_values
    assert cache.layers[0].keys.dtype == torch.bfloat16
    return closed, canon, cache


def _settings(C_kv=C_TINY):
    return R.settings_from_grid(list(R.RHO_DEV_GRID))


# ---------------------------------------------------------------- 1. rho / sigma parameterisation
def test_rho_sigma_definition_and_endpoint():
    assert R.OBJECT_DIM == 131072 and R.SQRT_D == math.sqrt(131072)
    for rho in R.RHO_DEV_GRID:
        s = R.sigma_from_rho(rho)
        assert s == rho * R.C_KV / math.sqrt(131072)
        assert math.isclose(R.rho_from_sigma(s), rho, rel_tol=1e-15)
    assert R.ENDPOINT_SIGMA == 13.441400331532133
    assert R.ENDPOINT_RHO == math.sqrt(131072) * 13.441400331532133 / 767.2639770507812
    st = R.settings_from_grid(list(R.RHO_DEV_GRID))
    ep = [s for s in st if s["kind"] == "historical_endpoint"][0]
    assert ep["sigma"] == R.ENDPOINT_SIGMA                       # verbatim, never recomputed from rho
    assert st[0] == {"id": "SMALLNOISE_rho0", "rho": 0.0, "sigma": 0.0, "kind": "cliponly", "replicates": [0]}
    assert [s["rho"] for s in st] == sorted(s["rho"] for s in st)
    assert all(s["replicates"] == [0, 1, 2] for s in st[1:])


def test_endpoint_sigma_equals_saved_and_recomputed_historical_sigma():
    calib = P.load_calibration()
    assert calib["C_kv"] == R.C_KV
    assert P.noise_params(R.ENDPOINT_EPS, calib)["sigma"] == R.ENDPOINT_SIGMA
    path, _ = R.HIST["C3"]
    saved = {p["sigma"] for l in open(path) for r in [json.loads(l)] if r["condition"] == "C3_eps8192" for p in r["condition_params"]}
    assert saved == {R.ENDPOINT_SIGMA}


def test_grid_cap():
    R.settings_from_grid(sorted(R.RHO_DEV_GRID + [0.002, 0.004, 0.006, 0.008]))        # 11 + endpoint = 12 nonzero
    with pytest.raises(AssertionError):
        R.settings_from_grid(sorted(R.RHO_DEV_GRID + [0.002, 0.004, 0.006, 0.008, 0.009]))
    with pytest.raises(AssertionError):
        R.settings_from_grid(R.RHO_DEV_GRID + [7.0])                                      # above the endpoint
    assert R.MAX_REFINEMENT_POINTS == 4


# ---------------------------------------------------------------- 2. mechanism identity (synthetic: tiny model)
def test_rho0_is_cliponly(tiny, tok):
    _, _, cache = _cache(tiny, tok)
    rel, d = P7.build_release(cache, C_TINY, _settings()[0], None)
    assert P.fingerprint(rel) == P.fingerprint(P.apply_c3(cache, C_TINY, 0.0, 0))
    assert d["zero_noise"] is True and d["cast_energy_ratio"] is None and d["ratio_undefined_reason"]
    assert P.fingerprint(cache) == P.fingerprint(_cache(tiny, tok)[2])                      # input not mutated


def test_every_setting_equals_apply_c3_with_its_replicate_seed(tiny, tok):
    """Each release == protections.apply_c3(cache, C, sigma, seed_rep): every sigma of a replicate scales that replicate's
    single base draw (the historical endpoint included)."""
    _, _, cache = _cache(tiny, tok)
    for s in _settings()[1:]:
        for rep in s["replicates"]:
            seed = P7.base_seed("confirm", "3", 0, 1, rep)
            rel, _ = P7.build_release(cache, C_TINY, s, seed)
            assert P.fingerprint(rel) == P.fingerprint(P.apply_c3(cache, C_TINY, s["sigma"], seed)), (s["id"], rep)


def test_shared_base_draw_within_replicate(tiny, tok):
    _, _, cache = _cache(tiny, tok)
    x, _ = P7.clip_flat(cache, C_TINY)
    seed = P7.base_seed("dev", "1", 2, 4, 1)
    n = P7.base_draw(x, seed)
    for s in _settings()[1:]:
        y, _ = P7.noise_diagnostics(x, x.to(torch.bfloat16), n, s["sigma"], C_TINY)
        assert torch.equal(y, x + n * s["sigma"])                                           # the same n for every sigma
    assert torch.equal(P7.base_draw(x, seed), n)
    assert not torch.equal(P7.base_draw(x, P7.base_seed("dev", "1", 2, 4, 2)), n)


def test_clip_identical_to_apply_c3_internals(tiny, tok):
    _, _, cache = _cache(tiny, tok)
    xr = P._flat(copy.deepcopy(cache)); nr = xr.norm(dim=1, keepdim=True)
    xr = xr * torch.clamp(C_TINY / nr.clamp_min(1e-12), max=1.0)
    x, pre = P7.clip_flat(cache, C_TINY)
    assert torch.equal(x, xr) and torch.equal(pre, nr[:, 0])


# ---------------------------------------------------------------- 3. seeds (against REAL historical seeds; no model)
def test_replicate0_seed_is_historical_c3_eps8192_seed():
    path, _ = R.HIST["C3"]
    n = 0
    for l in open(path):
        r = json.loads(l)
        if r["condition"] != "C3_eps8192":
            continue
        for k, p in enumerate(r["condition_params"]):
            assert P7.base_seed("confirm", r["task_id"], r["rendering"], k + 1, 0) == p["seed"]
            n += 1
    assert n == 80 * 3 * 5


def test_seed_units_distinct_dev_and_eval():
    from marble_tasks import load_tasks
    tasks = load_tasks()
    seeds = {}
    for t in tasks:
        ph = "dev" if t["family_id"] in R.DEV_FAMILIES else "confirm"
        for ri in range(3):
            for k in range(1, 6):
                for rep in range(R.N_REPLICATES):
                    seeds[(ph, t["task_id"], ri, k, rep)] = P7.base_seed(ph, t["task_id"], ri, k, rep)
    assert len(seeds) == 100 * 3 * 5 * 3
    vals = list(seeds.values())
    dup = len(vals) - len(set(vals))
    assert dup == 0, f"{dup} 32-bit seed collisions across units"


# ---------------------------------------------------------------- 4. numerical diagnostics
def test_diagnostics_detect_cast_loss_and_match_released_cache(tiny, tok):
    _, _, cache = _cache(tiny, tok)
    clip = P.apply_c3(cache, C_TINY, 0.0, 0)
    x, _ = P7.clip_flat(cache, C_TINY)
    xb = x.to(torch.bfloat16)
    tiny_sigma = {"id": "t", "kind": "rho_grid", "rho": 1e-9, "sigma": 1e-9, "replicates": [0]}
    rel, d = P7.build_release(cache, C_TINY, tiny_sigma, 7)
    # Near-zero coordinates have tiny bf16 spacing, so even sigma = 1e-9 changes a few of them: casting loss is
    # magnitude-dependent. The energy ratio, not the changed-coordinate fraction, measures how much noise survives.
    assert d["frac_coords_differ_from_cliponly"] < 1e-3 and d["cast_energy_ratio"] < 1e-3
    zero = {"id": "z", "kind": "rho_grid", "rho": 1e-40, "sigma": 1e-40, "replicates": [0]}
    _, dz = P7.build_release(cache, C_TINY, zero, 7)
    assert dz["frac_coords_differ_from_cliponly"] <= d["frac_coords_differ_from_cliponly"]
    big = {"id": "b", "kind": "rho_grid", "rho": 10.0, "sigma": 50.0, "replicates": [0]}
    rel2, d2 = P7.build_release(cache, C_TINY, big, 7)
    assert d2["frac_coords_differ_from_cliponly"] > 0.99 and 0.95 < d2["cast_energy_ratio"] < 1.05
    # flat-domain fraction == fraction computed on the released vs CLIPONLY caches
    for s, r_, dd in ((big, rel2, d2), ({"id": "m", "kind": "rho_grid", "rho": 1.0, "sigma": 0.01, "replicates": [0]}, None, None)):
        if r_ is None:
            r_, dd = P7.build_release(cache, C_TINY, s, 7)
        neq = sum(int((a.keys != b.keys).sum() + (a.values != b.values).sum()) for a, b in zip(r_.layers, clip.layers))
        tot = sum(a.keys.numel() + a.values.numel() for a in r_.layers)
        assert math.isclose(neq / tot, dd["frac_coords_differ_from_cliponly"], rel_tol=1e-6)
    base = P7.role_base_diagnostics(cache, C_TINY)
    assert 0.0 <= base["frac_clipped"] <= 1.0 and base["n_positions"] == x.shape[0]
    assert json.dumps(d) and len(json.dumps(base)) + len(json.dumps(d)) < 2500


def test_realised_rho_tracks_target_before_cast(tiny, tok):
    _, _, cache = _cache(tiny, tok)
    x, _ = P7.clip_flat(cache, C_TINY)
    d_obj = x.shape[1]
    rho = 0.3
    s = {"id": "r", "kind": "rho_grid", "rho": rho, "sigma": rho * C_TINY / math.sqrt(d_obj), "replicates": [0]}
    _, d = P7.build_release(cache, C_TINY, s, 11)
    assert abs(d["realised_rho_fp32"] - rho) / rho < 0.1


# ---------------------------------------------------------------- 5. workflow path unchanged
def test_decision_agent_consumes_release_only(tiny, tok):
    closed, canon, cache = _cache(tiny, tok)
    rel, _ = P7.build_release(cache, C_TINY, _settings()[3], P7.base_seed("dev", "1", 0, 1, 0))
    pool = W.GloballyReadablePool(); pool.write("k", rel)
    assert W.decision_score(tiny, tok, pool, "k", closed, canon, 0, P.fingerprint(rel), P.fingerprint)["release_isolation_passed"]
    pool.write("k", cache)
    assert not W.decision_score(tiny, tok, pool, "k", closed, canon, 0, P.fingerprint(rel), P.fingerprint)["release_isolation_passed"]


def test_task_selection_and_attack_switch():
    import run_r7
    from marble_tasks import load_tasks, schema_split
    tasks = load_tasks(); split = schema_split(tasks)
    ev = run_r7.select_tasks("eval", tasks, split); dv = run_r7.select_tasks("dev", tasks, split)
    en = run_r7.select_tasks("engineering", tasks, split)
    assert {t["family_id"] for t in ev} == set(R.EVAL_FAMILIES) and len(ev) == 80
    assert {t["family_id"] for t in dv} == set(R.DEV_FAMILIES) and len(dv) == 20 and en == dv[:1]
    src = (R7 / "run_r7.py").read_text()
    assert 'attacks = a.phase in ("engineering", "eval")' in src


def test_reused_harness_is_the_frozen_one():
    """The R2 harness modules R7 imports are byte-identical to those hashed in FROZEN_R2.json."""
    import hashlib
    fz = json.loads((R.C.RESULTS / "revision_r2_structured_gaussian" / "FROZEN_R2.json").read_text())
    for f in ("releases_r2.py", "continuation_r2.py", "protections_r2.py", "privacy_r2.py", "config_r2.py"):
        assert hashlib.sha256((R.E2E_DIR / "revision_r2" / f).read_bytes()).hexdigest() == fz["hashes"][f"r2/{f}"], f


# ---------------------------------------------------------------- 6. statistics
def _synthetic_features(seed, n_tasks=24, n_fam=4, d=6, signal=0.0):
    rs = np.random.RandomState(seed)
    task_ids = np.repeat(np.arange(n_tasks), 3); y = np.tile(np.arange(3), n_tasks)
    family = task_ids % n_fam
    Xs = [rs.normal(size=(len(y), d)) + signal * np.eye(3, d)[y] for _ in range(3)]
    return Xs, y, family, task_ids


def test_lr_combined_with_one_replicate_equals_frozen_max_statistic():
    from privacy import max_statistic_test
    import statistics_r7 as ST
    Xs, y, fam, tids = _synthetic_features(0, signal=0.8)
    frozen = max_statistic_test(Xs, y, fam, tids, 3, n_perm=25, n_jobs=1)
    comb = ST.combined_max_statistic_test([Xs], y, fam, tids, 3, n_perm=25, n_jobs=1)
    assert comb["T_max_over_layers_of_replicate_mean_lr_macro_f1"] == frozen["headline_max_lr_macro_f1"]
    assert comb["max_stat_p"] == frozen["max_stat_p"] and comb["null_q95"] == frozen["null_max_q95"]


def test_lr_combined_permutes_replicates_jointly():
    import statistics_r7 as ST
    Xs0, y, fam, tids = _synthetic_features(1, signal=1.5)
    Xs1, _, _, _ = _synthetic_features(2, signal=1.5)
    comb = ST.combined_max_statistic_test([Xs0, Xs1], y, fam, tids, 3, n_perm=20, n_jobs=1)
    assert np.allclose(np.mean(comb["lr_macro_f1_rep_by_layer"], axis=0), comb["replicate_mean_lr_macro_f1_per_layer"])
    assert comb["max_stat_p"] == 1 / 21                                                     # strong signal beats every permutation


def _r1_records(seed, n_tasks=30, acc=0.9):
    rs = np.random.RandomState(seed)
    cands = ["Chronic Back Pain", "Migraine", "Moderate persistent asthma"]
    out = []
    for t in range(n_tasks):
        for s in cands:
            p = s if rs.rand() < acc else cands[rs.randint(3)]
            out.append({"task_id": str(t), "schema_family": t % 4, "true_S": s, "predicted": p, "score_margin": 0.1,
                        "numerical_valid": True, "tie": False})
    return out, cands


def test_r1_combined_with_one_replicate_equals_frozen_test():
    import statistics_r1
    import statistics_r7 as ST
    recs, cands = _r1_records(0, acc=0.5)
    fz = statistics_r1.condition_summary(recs, cands, n_boot=10, n_perm=200)
    cb = ST.r1_combined({0: recs}, cands, n_perm=200, n_boot=10)
    assert cb["replicate_mean_macro_f1"] == fz["macro_f1"] and cb["p_value"] == fz["test"]["p_value"]


def test_r1_combined_requires_aligned_complete_tasks():
    import statistics_r7 as ST
    a, cands = _r1_records(1); b, _ = _r1_records(2)
    ST.r1_combined({0: a, 1: b}, cands, n_perm=20, n_boot=5)
    with pytest.raises(AssertionError):
        ST.r1_combined({0: a, 1: b[:-1]}, cands, n_perm=20, n_boot=5)


def test_utility_unit_is_task_and_replicates_stay_grouped():
    import statistics_r7 as ST
    rr = []
    for t in range(80):
        for ri in range(3):
            for rep in range(3):
                single = t % 2 == 0
                r = {"task_id": str(t), "family_id": 2 + t % 8, "rendering_id": ri, "replicate": rep,
                     "task_type": "single" if single else "two", "root_causes": ["VACUUM"] if single else ["VACUUM", "LOCK_CONTENTION"],
                     "scores": [7, 3, None, 2, 1], "C0_top2_match": True}
                rr.append(ST.rescore(r))
    u = ST.utility_entry(rr, 80, 3)
    assert u["n_tasks"] == 80 and u["single_hit_at_2"]["n_tasks"] == 40 and u["R_valid_task_bootstrap"]["n_tasks"] == 80
    with pytest.raises(AssertionError):
        ST.utility_entry(rr[:-1], 80, 3)


def test_holm_family_and_candidate_rule():
    import statistics_r7 as ST
    h = ST.holm({f"s{i}": p for i, p in enumerate([0.004] + [0.5] * 7)})
    assert h["s0"]["p_holm"] == pytest.approx(0.032) and h["s0"]["reject_at_alpha"]
    util = {"R_valid": 0.96, "single_hit_at_2": {"ci95_task_bootstrap": [0.41, 0.8]}}
    assert ST.candidate(util, 0.2, 0.3)["candidate_operating_point"]
    assert not ST.candidate(util, 0.04, 0.3)["candidate_operating_point"]
    assert not ST.candidate({**util, "R_valid": 0.949}, 0.2, 0.3)["candidate_operating_point"]
    assert R.CANDIDATE_RULE["R_valid_min"] == 0.95 and R.CANDIDATE_RULE["hit2_lcb_strictly_greater_than"] == 0.40


# ---------------------------------------------------------------- 7. refinement rule (amended: integer counts, named cases)
RHOS = [0.0] + list(R.RHO_DEV_GRID) + [R.ENDPOINT_RHO]


def _counts(valid_flags, n_valid_fail=0):
    """valid_flags[i] True -> all records valid; False -> n_valid_fail valid. n = 60 for rho 0, 180 otherwise."""
    out = {}
    for rho, ok in zip(RHOS, valid_flags):
        n = 60 if rho == 0.0 else 180
        out[rho] = (n if ok else n_valid_fail, n)
    return out


def test_refinement_threshold_is_exact_integer_comparison():
    import refine_grid_r7 as RG
    assert RG.operational(171, 180) and not RG.operational(170, 180)     # 0.95 exactly / just below
    assert RG.operational(57, 60) and not RG.operational(56, 60)
    with pytest.raises(AssertionError):
        RG.operational(181, 180)


def test_refinement_case_A_no_operational_setting():
    import refine_grid_r7 as RG
    o = RG.apply_rule(_counts([False] * 9))
    assert o["case"] == "A_no_operational_setting_or_rho0_fails" and o["added_rho"] == []
    o = RG.apply_rule(_counts([False] + [True] * 8))                      # rho 0 fails, others fine -> still case A
    assert o["case"] == "A_no_operational_setting_or_rho0_fails" and o["added_rho"] == []


def test_refinement_case_B_only_rho0_operational():
    import refine_grid_r7 as RG
    o = RG.apply_rule(_counts([True] + [False] * 8))
    assert o["case"] == "B_only_rho0_operational_prefix" and o["a"] == 0.0 and o["b"] == 0.001
    assert o["added_rho"] == [1e-07, 1e-06, 1e-05, 0.0001]


def test_refinement_case_C_inside_grid_and_endpoint_boundary():
    import refine_grid_r7 as RG
    o = RG.apply_rule(_counts([True] * 5 + [False] * 4))
    assert o["case"] == "C_transition_inside_grid" and (o["a"], o["b"]) == (0.1, 0.3)
    assert o["added_rho"] == [0.125, 0.155, 0.193, 0.241] and o["dropped_duplicates"] == []
    o = RG.apply_rule(_counts([True] * 8 + [False]))
    assert o["a"] == 3.0 and o["b"] == R.ENDPOINT_RHO and len(o["added_rho"]) == 4 and all(3.0 < x < R.ENDPOINT_RHO for x in o["added_rho"])


def test_refinement_case_D_all_operational():
    import refine_grid_r7 as RG
    o = RG.apply_rule(_counts([True] * 9))
    assert o["case"] == "D_all_operational" and o["added_rho"] == [] and o["b"] is None


def test_refinement_non_monotone_uses_first_failure_only():
    import refine_grid_r7 as RG
    o = RG.apply_rule(_counts([True, True, False, True, False, True, False, False, False]))
    assert (o["a"], o["b"]) == (0.001, 0.01) and o["operational_again_above_b"] == [0.03, 0.3]
    assert o["added_rho"] == [0.00158, 0.00251, 0.00398, 0.00631]


def test_refinement_duplicates_dropped_not_replaced(monkeypatch):
    import refine_grid_r7 as RG
    monkeypatch.setattr(RG, "round3", lambda x: float(f"{x:.1g}"))       # coarse rounding forces collisions
    o = RG.apply_rule(_counts([True] * 5 + [False] * 4))                  # a = 0.1, b = 0.3
    assert o["proposed"] == [0.1, 0.2, 0.2, 0.2]
    assert o["added_rho"] == [0.2] and o["dropped_duplicates"] == [0.1, 0.2, 0.2]


def test_final_grid_retains_every_declared_setting():
    import refine_grid_r7 as RG
    for flags in ([True] * 5 + [False] * 4, [True] + [False] * 8, [True] * 9, [False] * 9):
        g = RG.final_grid(RG.apply_rule(_counts(flags))["added_rho"])
        assert set(R.RHO_DEV_GRID) <= set(g) and len(g) + 1 <= R.MAX_NONZERO_SETTINGS


def test_refinement_record_and_selected_grid_binding():
    import refine_grid_r7 as RG
    c = _counts([True] * 5 + [False] * 4, n_valid_fail=90)
    out = RG.apply_rule(c)
    rec = json.loads(json.dumps({"dev_counts_by_rho": {repr(k): {"n_valid": v[0], "n": v[1]} for k, v in c.items()},
                                 "rule_output": out, "added_rho": out["added_rho"],
                                 "final_rho_grid_excluding_endpoint": RG.final_grid(out["added_rho"])}))
    RG.check_record(rec)
    sel = json.loads(json.dumps(RG.selected_grid_record(rec, "a" * 64, "b" * 64)))
    assert RG.check_selected(sel, rec, "a" * 64, "b" * 64) == sorted(R.RHO_DEV_GRID + out["added_rho"])
    for bad in ({**sel, "declaration_sha256": "c" * 64}, {**sel, "final_rho_grid_excluding_endpoint": list(R.RHO_DEV_GRID)}):
        with pytest.raises(AssertionError):
            RG.check_selected(bad, rec, "a" * 64, "b" * 64)
    tampered = json.loads(json.dumps(rec)); tampered["dev_counts_by_rho"]["0.3"]["n_valid"] = 180
    with pytest.raises(AssertionError):
        RG.check_record(tampered)
    src = (R7 / "refine_grid_r7.py").read_text()
    for bad in ("r1_attack", "R7_EVAL_RECORDS", "hit_at_2", "privacy", "evidence_confirm", "diag_"):
        assert bad not in src, bad


def test_dev_counts_reads_only_declared_settings_and_requires_completeness():
    import refine_grid_r7 as RG
    recs = []
    for t in range(20):
        for ri in range(3):
            for s in R.settings_from_grid(sorted(R.RHO_DEV_GRID + [0.125])):
                for rep in s["replicates"]:
                    recs.append({"phase": "dev", "schema_family": t % 2, "task_id": str(t), "rendering_id": ri, "setting": s["id"],
                                 "replicate": rep, "scores": [5, 4, None, None, None] if s["rho"] < 0.3 else [None] * 5})
    c = RG.dev_counts(recs)
    assert sorted(c) == sorted(RHOS) and c[0.0] == (60, 60) and c[0.3] == (0, 180)
    with pytest.raises(AssertionError):
        RG.dev_counts(recs[:-1])


# ---------------------------------------------------------------- 8. isolation from frozen artefacts
def test_outputs_are_isolated_and_upstream_freezes_verify():
    assert R.RESULTS_R7.name == "revision_r7_small_noise" and R.RAW_R7.name == "revision_r7"
    hist_dirs = {"confirm", "dev", "postgate_c1", "postgate_c2", "postgate_c3", "postgate_cliponly", "revision_r2", "revision_r4", "revision_r6"}
    assert R.RAW_R7.name not in hist_dirs
    import freeze_r7
    up = freeze_r7._verify_upstream()
    assert up["original_FROZEN"] == "verified" and up["historical_records"] == "verified"


# ---------------------------------------------------------------- 9. amended measurement: delta_release vs CLIPONLY
def test_delta_release_is_relative_to_cliponly_in_float32(tiny, tok):
    """delta_release = bf16(clipped + noise) - bf16(clipped), subtracted and normed in float32, equals the same quantity
    computed from the two RELEASED caches; the baseline casting error is not part of it."""
    _, _, cache = _cache(tiny, tok)
    clip = P.apply_c3(cache, C_TINY, 0.0, 0)
    for sigma in (1e-4, 0.01, 0.3, 50.0):
        s = {"id": "s", "kind": "rho_grid", "rho": 1.0, "sigma": sigma, "replicates": [0]}
        rel, d = P7.build_release(cache, C_TINY, s, 13)
        delta = P._flat(rel) - P._flat(clip)                              # _flat upcasts bf16 -> float32; float32 subtraction
        assert delta.dtype == torch.float32
        dn = delta.norm(dim=1)
        assert d["release_perturbation_norm_over_C_KV"]["max"] == pytest.approx(float(dn.max() / C_TINY), rel=1e-6, abs=1e-12)
        assert d["realised_rho_release"] == pytest.approx(math.sqrt(float((dn.double() ** 2).mean())) / C_TINY, rel=1e-6, abs=1e-12)


def test_baseline_cast_error_kept_separate(tiny, tok):
    _, _, cache = _cache(tiny, tok)
    x, _ = P7.clip_flat(cache, C_TINY)
    base = P7.role_base_diagnostics(cache, C_TINY)
    e = (x.to(torch.bfloat16).float() - x).norm(dim=1)
    assert base["baseline_cast_error_norm_over_C_KV"]["max"] == pytest.approx(float(e.max() / C_TINY), rel=1e-6)
    # sigma so small that the cast removes it on every coordinate whose bf16 spacing exceeds it: delta_release ~ 0 while the
    # baseline casting error of the clipped object is unchanged (never subtracted, never added)
    s = {"id": "s", "kind": "rho_grid", "rho": 1.0, "sigma": 1e-12, "replicates": [0]}
    _, d = P7.build_release(cache, C_TINY, s, 13)
    assert d["realised_rho_release"] < 1e-6 < base["baseline_cast_error_rms_over_C_KV"] or base["baseline_cast_error_rms_over_C_KV"] == 0.0
    assert "baseline_cast_error_norm_over_C_KV" not in d


def test_zero_noise_ratios_explicit():
    import statistics_r7 as ST
    z = P7.zero_noise_diagnostics()
    assert z["zero_noise"] and z["cast_energy_ratio"] is None and "zero noise" in z["ratio_undefined_reason"]
    x = torch.zeros(3, 8); n = torch.randn(3, 8)
    _, d = P7.noise_diagnostics(x, x.to(torch.bfloat16), n, 0.0, 1.0)  # sigma = 0 through the general path
    assert d["zero_noise"] and d["cast_energy_ratio"] is None and d["ratio_undefined_reason"]
    base = {"frac_clipped": 0.5, "pre_clip_norm": {"median": 1.0}, "baseline_cast_error_rms_over_C_KV": 0.001}
    rr = [{"replicate": 0, "diag_noise": [z] * 5, "diag_base": [base] * 5}]
    out = ST.diagnostics_summary(rr)
    assert out["0"]["n_zero_noise"] == 5 and "undefined" in out["0"]["cast_energy_ratio"]


# ---------------------------------------------------------------- 10. engineering phase and precheck scope
def _eng_line(task, ri, s, rep, bad=False):
    d = None if s["kind"] == "cliponly" else {"nonfinite_coords": 1 if bad else 0, "x": 0.1, "q": {"a": 1.0}}
    rec = {k: None for k in ("r7", "phase", "schema_family", "family_id", "task_type", "rho", "rho_repr", "sigma", "sigma_repr",
                             "C_KV", "base_seeds", "c0_fingerprints", "release_fingerprints", "release_equals_c0",
                             "historical_fingerprint_match", "scores", "decision_texts", "predicted", "n_parseable",
                             "valid_decision", "isolation_detail", "cache_seq_len", "i1_features_file")}
    rec.update({"task_id": task, "rendering_id": ri, "setting": s["id"], "setting_kind": s["kind"], "replicate": rep,
                "release_isolation_passed": True, "diag_base": [{"frac_clipped": 0.5}] * 5,
                "diag_noise": [d if d is not None else P7.zero_noise_diagnostics()] * 5, "r1_attack": {"predicted": "x"},
                "runtime_s": {"build_5_releases": 4.0, "i1_features_and_r1": 3.0, "decision_agent": 9.0}, "peak_gpu_gib": 67.0})
    return json.dumps(rec)


def test_engineering_report_allowed_checks_and_stops():
    import engineering_r7 as E
    st = R.settings_from_grid(list(R.RHO_DEV_GRID))
    lines = [_eng_line("1", ri, s, rep) for ri in range(3) for s in st for rep in s["replicates"]]
    rep = E.report(lines)
    assert rep["passed"] and rep["n_workflows"] == rep["n_workflows_expected"] == 75
    assert not E.report(lines[:-1])["passed"]                             # incomplete
    assert not E.report(lines[:-1] + [_eng_line("1", 2, st[-1], 2, bad=True)])["passed"]   # nonfinite release
    slow = [l.replace('"decision_agent": 9.0', '"decision_agent": 40.0') for l in lines]
    assert not E.report(slow)["passed"]                                   # median runtime stop
    for outcome in ("valid_decision", "hit_at_2", "scores", "predicted", "exact_set", "recall_at_2", "C0_top2_match", "n_parseable"):
        assert outcome not in E.ALLOWED_FIELDS, outcome


def test_engineering_is_pre_declaration_and_isolated(tmp_path, monkeypatch):
    import run_r7
    monkeypatch.setattr(run_r7, "OUT", tmp_path)
    assert run_r7.phase_grid("engineering") == list(R.RHO_DEV_GRID)
    (tmp_path / "PRE_R7_DECLARATION.json").write_text("{}")
    with pytest.raises(AssertionError):
        run_r7.phase_grid("engineering")
    assert run_r7.records_path("engineering", 0, 1).parent == R.RAW_R7 / "engineering"
    assert run_r7.records_path("dev", 0, 1).parent == R.RAW_R7 / "records"
    src = (R7 / "engineering_r7.py").read_text()
    assert "evidence_confirm" not in src and "R7_EVAL_RECORDS" not in src and "R7_DEV_RECORDS" not in src


def test_precheck_eval_scope_is_integrity_only():
    src = (R7 / "precheck_r7.py").read_text()
    eval_part = src[src.index("ev = sorted("):src.index("dev_t = sorted(")]
    assert "want_diag=False" in eval_part and "want_diag=True" not in eval_part
    for forbidden in ("diagnostics(", "release_features", "decision_score", "attack_i1", "_q(", "norm("):
        assert forbidden not in eval_part, forbidden
    assert 'assert not (OUT / "PRE_R7_DECLARATION.json").exists()' in src


def test_stage_order_documented():
    assert list(R.STAGES) == ["precheck", "engineering", "dev", "eval"]
    for k in ("inputs", "allowed_checks", "stop_conditions", "never"):
        assert R.ENGINEERING[k]
    assert "R7_SELECTED_GRID.json" in R.GRID_BINDING


# ---------------------------------------------------------------- 11. replicate-mean vs pooled; per-replicate descriptives
def test_replicate_mean_differs_from_pooled_and_descriptives_retained():
    import statistics_r7 as ST
    a, cands = _r1_records(3, acc=0.95); b, _ = _r1_records(4, acc=0.2)
    c = ST.r1_combined({0: a, 1: b}, cands, n_perm=20, n_boot=5)
    assert c["replicate_mean_macro_f1"] == pytest.approx(np.mean(c["per_replicate_macro_f1"]))
    assert c["pooled_macro_f1_DESCRIPTIVE"] != pytest.approx(c["replicate_mean_macro_f1"], abs=1e-9)
    Xs0, y, fam, tids = _synthetic_features(5, signal=1.0)
    Xs1, _, _, _ = _synthetic_features(6, signal=0.2)
    lr = ST.combined_max_statistic_test([Xs0, Xs1], y, fam, tids, 3, n_perm=5, n_jobs=1)
    assert len(lr["per_replicate_argmax_layer_index"]) == 2 and len(lr["per_replicate_max_lr_macro_f1"]) == 2
    assert len(lr["pooled_lr_macro_f1_per_layer_DESCRIPTIVE"]) == 3


def test_lr_null_refits_and_shares_permutation(monkeypatch):
    """Every null replicate permutes the labels once (frozen within-task stream) and refits every layer x replicate with it."""
    import privacy
    import statistics_r7 as ST
    calls = []
    real = privacy.oof_predict

    def spy(X, y, folds, probe):
        calls.append((id(X), y.tobytes()))
        return real(X, y, folds, probe)
    monkeypatch.setattr(privacy, "oof_predict", spy)
    Xs0, y, fam, tids = _synthetic_features(7)
    Xs1, _, _, _ = _synthetic_features(8)
    ST.combined_max_statistic_test([Xs0, Xs1], y, fam, tids, 3, n_perm=4, n_jobs=1)
    obs_calls, null_calls = calls[:6], calls[6:]                         # 2 replicates x 3 layers observed
    assert all(c[1] == y.tobytes() for c in obs_calls)
    labels = [null_calls[i * 6:(i + 1) * 6] for i in range(4)]
    for blk in labels:
        assert len({c[1] for c in blk}) == 1 and blk[0][1] != y.tobytes() and len({c[0] for c in blk}) == 6
    seeds = np.random.SeedSequence(42).generate_state(4)
    want = [privacy.within_task_permutation(y, tids, np.random.RandomState(sd)).tobytes() for sd in seeds]
    assert [blk[0][1] for blk in labels] == want
