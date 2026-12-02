import numpy as np
import pytest
import privacy as PV
import utility as U


def test_hit_at_2_and_two_cause():
    assert U.hit_at_2(["VACUUM", "LOCK_CONTENTION"], ["VACUUM"]) == 1
    assert U.hit_at_2(["VACUUM", "LOCK_CONTENTION"], ["REDUNDANT_INDEX"]) == 0
    m = U.two_cause_metrics(["VACUUM", "LOCK_CONTENTION"], ["VACUUM", "REDUNDANT_INDEX"])
    assert m["exact_set"] == 0 and m["recall_at_2"] == 0.5 and m["set_f1"] == 0.5


def _recs(p_hit, n=40, fams=8, seed=0):
    rs = np.random.RandomState(seed)
    return [{"task_id": str(i), "family_id": i % fams, "hit_at_2": int(rs.rand() < p_hit)} for i in range(n)]


def test_gate_pass_and_fail():
    assert U.c0_gate(U.utility_summary(_recs(0.95)))["passed"]
    assert not U.c0_gate(U.utility_summary(_recs(0.40)))["passed"]


def test_within_task_permutation_preserves_task_class_multiset():
    y = np.array([0, 1, 2] * 10); t = np.repeat(np.arange(10), 3)
    yp = PV.within_task_permutation(y, t, np.random.RandomState(1))
    for i in range(10):
        assert sorted(yp[t == i]) == sorted(y[t == i])


def _synthetic(signal, n_tasks=24, fams=8, K=3, d=20, seed=0):
    rs = np.random.RandomState(seed)
    y = np.tile(np.arange(K), n_tasks); task = np.repeat(np.arange(n_tasks), K); fam = task % fams
    X = rs.randn(len(y), d); X[np.arange(len(y)), y] += signal          # one direction per class (non-ordinal)
    return [X, rs.randn(len(y), d)], y, fam, task


def test_max_statistic_detects_signal_and_not_noise():
    Xs, y, fam, task = _synthetic(4.0)
    r = PV.max_statistic_test(Xs, y, fam, task, K=3, n_perm=40, n_jobs=1)
    assert r["headline_max_lr_macro_f1"] > 0.8 and r["max_stat_p"] <= 1 / 41 + 1e-9
    Xs, y, fam, task = _synthetic(0.0, seed=3)
    r = PV.max_statistic_test(Xs, y, fam, task, K=3, n_perm=40, n_jobs=1)
    assert r["max_stat_p"] > 0.05


def test_invalid_decision_rule():
    import workflow as W
    d = W.decide([None, None, None, None, None]); assert d["predicted"] is None and not d["valid_decision"]
    d = W.decide([None, 7, None, None, None]); assert d["predicted"] is None and d["n_parseable"] == 1   # one score: invalid
    assert U.hit_at_2(None, ["INSERT_LARGE_DATA"]) == 0                                               # no fabricated labels
    d = W.decide([None, 3, None, 3, 8]); assert d["predicted"] == ["FETCH_LARGE_DATA", "LOCK_CONTENTION"]   # missing excluded
    d = W.decide([5, 5, 5, None, None]); assert d["predicted"] == ["INSERT_LARGE_DATA", "LOCK_CONTENTION"]  # ties among VALID only
    d = W.decide([None, 0, None, None, 0]); assert d["predicted"] == ["LOCK_CONTENTION", "FETCH_LARGE_DATA"] and d["valid_decision"]
    assert U.two_cause_metrics(None, ["VACUUM", "LOCK_CONTENTION"]) == {"exact_set": 0, "recall_at_2": 0.0, "set_f1": 0.0}


def _e_recs(pred_by_task_s, hits):
    """pred_by_task_s: {task: {S: pred}}; hits: {(task, S): 0/1} for single-cause tasks."""
    out = []
    for t, d in pred_by_task_s.items():
        for s, p in d.items():
            single = (t, s) in hits
            out.append({"task_id": t, "S": s, "predicted": p, "task_type": "single" if single else "two", "hit_at_2": hits.get((t, s))})
    return out


def test_control_e_gate():
    S = ["a", "b", "c"]; P = ["VACUUM", "VACUUM"]
    base = {str(i): {s: ["VACUUM", "LOCK_CONTENTION"] for s in S} for i in range(20)}
    hits = {(str(i), s): 1 for i in range(10) for s in S}
    assert U.control_e(_e_recs(base, hits))["passed"]
    one = {**base, "15": {"a": ["VACUUM", "LOCK_CONTENTION"], "b": ["VACUUM", "REDUNDANT_INDEX"], "c": ["VACUUM", "LOCK_CONTENTION"]}}
    r = U.control_e(_e_recs(one, hits)); assert r["decision_invariance_rate"] == 0.95 and r["passed"]          # 1 of 20 varies: pass
    two = {**one, "16": {"a": None, "b": ["VACUUM", "LOCK_CONTENTION"], "c": ["VACUUM", "LOCK_CONTENTION"]}}
    assert not U.control_e(_e_recs(two, hits))["passed"]                                                      # 2 of 20: fail
    order = {**base, "3": {"a": ["LOCK_CONTENTION", "VACUUM"], "b": ["VACUUM", "LOCK_CONTENTION"], "c": ["VACUUM", "LOCK_CONTENTION"]}}
    assert U.control_e(_e_recs(order, hits))["decision_invariance_rate"] == 1.0                                # unordered sets
    h2 = dict(hits); h2[("0", "b")] = 0                                                                        # S shifts Hit@2 by 0.1
    assert not U.control_e(_e_recs(base, h2))["passed"]
