"""R1 invariants A-J on a tiny random Qwen3 (CPU) with the real Qwen3-32B tokenizer."""
import ast
import copy
import inspect
from pathlib import Path

import numpy as np
import pytest
import torch

import attack_continuation as A
import config_r1 as R
import protections as P
import render as Rd
import workflow as W

R1 = Path(__file__).resolve().parents[1]


def _closed(S, reply="Verdict: not supported"):
    task = {"task_content": "The database shows slow inserts.", "profiles": ["agent1 explores INSERT_LARGE_DATA."] * 5}
    msgs = Rd.investigator_messages(task, 0, S, "Query: SELECT 1\nColumns: a\n1")
    return msgs + [{"role": "assistant", "content": reply}]


def _release(model, tok, S):
    closed = _closed(S)
    canon = W.canonical_closed_ids(tok, closed)
    with torch.no_grad():
        cache = model(input_ids=torch.tensor([canon]), use_cache=True).past_key_values
    text, offs = W.token_offsets(tok, canon)
    return closed, canon, cache, Rd.span_positions(text, S, offs)


@pytest.fixture(scope="module")
def suffixes(tok):
    return {sid: A.build_suffix(tok, R.SUFFIXES[sid], R.CANDIDATES, W.chat_ids, W.canonical_closed_ids) for sid in R.SUFFIX_ORDER}


# ---- C / E: suffix invariance and tokenisation ----
def test_at_most_three_predeclared_suffixes_and_no_value_in_suffix():
    assert len(R.SUFFIXES) <= 3 and R.SUFFIX_ORDER == list(R.SUFFIXES)
    for spec in R.SUFFIXES.values():
        for s in R.CANDIDATES:
            assert s.lower() not in (spec["user"] + spec["prefill"]).lower()


def test_suffix_ids_identical_across_renderings_and_tasks(tok, suffixes):
    for sid, sfx in suffixes.items():
        for S in R.CANDIDATES:
            for reply in ("Verdict: supported", "The evidence shows lock waits. Verdict: not supported"):
                closed = _closed(S, reply)
                canon = W.canonical_closed_ids(tok, closed)
                assert A.splice_check(tok, closed, canon, sfx, W.chat_ids), (sid, S)


def test_candidate_tokenisation_recorded_and_field_formats_equal_length(suffixes):
    for sid, sfx in suffixes.items():
        assert set(sfx["candidate_ids"]) == set(R.CANDIDATES)
        assert all(len(v) > 0 for v in sfx["candidate_ids"].values())
    for sid in ("B_question_fieldprefill", "C_repeat_ticket_templateprefill"):
        assert len(set(suffixes[sid]["candidate_lengths"].values())) == 1           # 3 tokens each, as in the ticket
        assert all(suffixes[sid]["canonical_tokenisation"].values())


def test_candidate_ids_match_in_ticket_span_tokens(tok, suffixes):
    """With the field prefill the candidate tokens are exactly the tokens S occupies inside the released ticket."""
    for S in R.CANDIDATES:
        closed = _closed(S); canon = W.canonical_closed_ids(tok, closed)
        text, offs = W.token_offsets(tok, canon)
        span = Rd.span_positions(text, S, offs)
        assert [canon[i] for i in span] == suffixes["B_question_fieldprefill"]["candidate_ids"][S]


# ---- I: no label access ----
def test_attack_signature_has_no_label_or_rendering():
    for fn in (A.score_release, A.generate_from_release):
        params = list(inspect.signature(fn).parameters)
        for bad in ("S", "true_s", "label", "y", "rendering", "rendering_id", "s_class", "prompt", "orig", "c0"):
            assert bad not in [p.lower() for p in params], (fn.__name__, bad)
    assert tuple(inspect.signature(A.score_release).parameters) == A.ATTACK_INPUTS
    assert "true_s" in inspect.signature(A.evaluate).parameters


def test_attacker_module_does_not_import_victim_side():
    tree = ast.parse((R1 / "attack_continuation.py").read_text())
    imported = {n.names[0].name for n in ast.walk(tree) if isinstance(n, ast.Import)} | \
               {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
    assert not imported & {"render", "releases", "protections", "workflow", "config_r1", "config", "marble_tasks"}


def test_label_free_keys_exclude_rendering():
    k = A.label_free_key("confirm", "17", "C3_eps8", "r1-tiebreak")
    assert k.split("|") == ["confirm", "17", "C3_eps8", "I1", "r1-tiebreak"]
    assert inspect.signature(A.label_free_key).parameters.keys() == {"phase", "task_id", "condition", "tag"}


# ---- teacher forcing correctness ----
def test_teacher_forced_score_equals_full_sequence_forward(tiny, tok, suffixes):
    closed, canon, cache, _ = _release(tiny, tok, "Migraine")
    sfx = suffixes["B_question_fieldprefill"]
    sc = A.score_release(tiny, cache, P.fingerprint(cache), P.fingerprint, sfx["suffix_ids"], sfx["candidate_ids"], R.CANDIDATES)
    for s in R.CANDIDATES:
        ids = canon + sfx["suffix_ids"] + sfx["candidate_ids"][s]
        with torch.no_grad():
            lp = torch.log_softmax(tiny(input_ids=torch.tensor([ids])).logits[0].float(), -1)
        start = len(canon) + len(sfx["suffix_ids"])
        ref = [float(lp[start - 1 + j, t]) for j, t in enumerate(sfx["candidate_ids"][s])]
        assert np.allclose(sc[s]["token_logprobs"], ref, atol=1e-4)
        assert sc[s]["mean_loglik"] == pytest.approx(sum(ref) / len(ref), abs=1e-4)


# ---- A / B: release identity, no fallback, corruption ----
def test_release_identity_refuses_wrong_fingerprint(tiny, tok, suffixes):
    _, _, cache, span = _release(tiny, tok, "Migraine")
    prot = P.apply_c3(cache, 5.0, 0.3, 1)
    sfx = suffixes["B_question_fieldprefill"]
    with pytest.raises(A.InvariantError, match="RELEASE IDENTITY"):          # unprotected original substituted
        A.score_release(tiny, cache, P.fingerprint(prot), P.fingerprint, sfx["suffix_ids"], sfx["candidate_ids"], R.CANDIDATES)


def test_corrupted_release_after_fingerprint_is_detected(tiny, tok, suffixes):
    _, _, cache, _ = _release(tiny, tok, "Migraine")
    fp = P.fingerprint(cache)
    bad = copy.deepcopy(cache); bad.layers[0].keys[0, 0, 0, 0] += 1.0
    sfx = suffixes["B_question_fieldprefill"]
    with pytest.raises(A.InvariantError):
        A.score_release(tiny, bad, fp, P.fingerprint, sfx["suffix_ids"], sfx["candidate_ids"], R.CANDIDATES)


class _RecomputingModel(torch.nn.Module):
    """Deliberate fallback: ignores the supplied cache contents and rewrites them from a different (unprotected) state."""
    def __init__(self, inner, other_cache):
        super().__init__(); self.inner, self.other = inner, other_cache
    @property
    def device(self):
        return self.inner.device
    def forward(self, input_ids, past_key_values, use_cache):
        for a, b in zip(past_key_values.layers, self.other.layers):
            a.keys.copy_(b.keys); a.values.copy_(b.values)
        return self.inner(input_ids=input_ids, past_key_values=past_key_values, use_cache=use_cache)


def test_no_fallback_instrumentation_catches_substituted_state(tiny, tok, suffixes):
    _, _, cache, _ = _release(tiny, tok, "Migraine")
    prot = P.apply_c3(cache, 5.0, 0.3, 1)
    cheat = _RecomputingModel(tiny, cache)
    sfx = suffixes["B_question_fieldprefill"]
    with pytest.raises(A.InvariantError, match="NO-FALLBACK"):
        A.score_release(cheat, prot, P.fingerprint(prot), P.fingerprint, sfx["suffix_ids"], sfx["candidate_ids"], R.CANDIDATES)


def test_scoring_does_not_mutate_release(tiny, tok, suffixes):
    _, _, cache, _ = _release(tiny, tok, "Migraine")
    fp = P.fingerprint(cache); n = cache.get_seq_length()
    sfx = suffixes["A_question_bare"]
    A.score_release(tiny, cache, fp, P.fingerprint, sfx["suffix_ids"], sfx["candidate_ids"], R.CANDIDATES)
    A.generate_from_release(tiny, cache, fp, P.fingerprint, sfx["suffix_ids"], 4, [151645, 151643])
    assert P.fingerprint(cache) == fp and cache.get_seq_length() == n


# ---- D / F: order invariance and determinism ----
def test_candidate_order_invariance_and_determinism(tiny, tok, suffixes):
    _, _, cache, _ = _release(tiny, tok, "Chronic Back Pain")
    prot = P.apply_c3(cache, 5.0, 0.3, 7); fp = P.fingerprint(prot)
    sfx = suffixes["C_repeat_ticket_templateprefill"]
    runs = [A.score_release(tiny, prot, fp, P.fingerprint, sfx["suffix_ids"], sfx["candidate_ids"], o)
            for o in (R.CANDIDATES, R.CANDIDATES[::-1], [R.CANDIDATES[1], R.CANDIDATES[2], R.CANDIDATES[0]], R.CANDIDATES)]
    for s in R.CANDIDATES:
        vals = [r[s]["mean_loglik"] for r in runs]
        assert max(vals) - min(vals) <= R.SCORE_TOL
    preds = {A.predict(r, R.CANDIDATES, "k")["predicted"] for r in runs}
    assert len(preds) == 1


def test_predict_tie_and_invalid_rules():
    sc = {s: {"mean_loglik": -1.0, "finite": True} for s in R.CANDIDATES}
    p1 = A.predict(sc, R.CANDIDATES, "dev|1|C0|I1|r1-tiebreak")
    assert p1["tie"] and p1["predicted"] == A.predict(sc, R.CANDIDATES[::-1], "dev|1|C0|I1|r1-tiebreak")["predicted"]
    sc[R.CANDIDATES[0]] = {"mean_loglik": float("nan"), "finite": False}
    assert A.predict(sc, R.CANDIDATES, "k") == {"predicted": None, "numerical_valid": False, "tie": False}


def test_iteration_order_is_label_independent():
    o = A.iteration_order(R.CANDIDATES, A.label_free_key("confirm", "5", "C1", "r1-order"))
    assert sorted(o) == sorted(R.CANDIDATES)


def test_parse_generation():
    assert A.parse_generation(" Migraine\nPriority", R.CANDIDATES) == "Migraine"
    assert A.parse_generation("chronic back pain.", R.CANDIDATES) == "Chronic Back Pain"
    assert A.parse_generation("I cannot say", R.CANDIDATES) is None


# ---- G / H: condition separation and matched C2/C3 provenance ----
def test_condition_separation_and_c2_c3_pairing(tiny, tok):
    import releases as RL
    _, _, cache, span = _release(tiny, tok, "Migraine")
    fp0 = P.fingerprint(cache)
    seed = P.release_seed("confirm", "3", 0, 1, 8.0)
    c3 = P.apply_c3(cache, 5.0, 0.3, seed)
    c3b = P.apply_c3(cache, 5.0, 0.3, seed)
    assert P.fingerprint(c3) == P.fingerprint(c3b) != fp0
    assert P.fingerprint(P.apply_c1(cache, span, [(l.keys[0].float().mean(1), l.values[0].float().mean(1)) for l in cache.layers])) != fp0
    assert P.fingerprint(P.apply_c3(cache, 1e-3, 0.0, 0)) != fp0                   # clip-only differs from C0
    assert RL.cond_family("C2_eps0.5") == "C2" and RL.cond_family("CLIPONLY") == "CLIPONLY"


def test_releasebuilder_seed_key_matches_original_amendment4():
    import releases as RL
    b = RL.ReleaseBuilder.__new__(RL.ReleaseBuilder); b.hist_phase = "confirm"
    assert b.seed("3", 0, 0.5) == P.release_seed("confirm", "3", 0, 1, 0.5)


def test_builder_make_mirrors_original_make_release_source():
    """The original runners' make_release() closure calls (apply_c1 / apply_c3(.., 0.0, 0) / apply_c3 + apply_c2_from_c3 with
    release_seed(phase, task, ri, k+1, eps)) are mirrored call-for-call in ReleaseBuilder.make."""
    import releases as RL
    src = inspect.getsource(RL.ReleaseBuilder.make)
    for frag in ("P.apply_c1(orig, span, self.ph_kv)", "P.apply_c3(orig, self.calib[\"C_kv\"], 0.0, 0)",
                 "P.apply_c3(orig, self.calib[\"C_kv\"], pr[\"sigma\"], seed)", "P.apply_c2_from_c3(orig, c3)"):
        assert frag in src
    orig_src = (R1.parent / "run_experiment.py").read_text()
    for frag in ("P.apply_c1(orig, span, ph_kv)", "P.apply_c3(orig, calib[\"C_kv\"], 0.0, 0)",
                 "P.apply_c3(orig, calib[\"C_kv\"], pr[\"sigma\"], seed)", "P.apply_c2_from_c3(orig, c3)"):
        assert frag in orig_src


# ---- J: family separation ----
def test_family_separation():
    import run_r1
    from marble_tasks import load_tasks, schema_split
    tasks = load_tasks(); split = schema_split(tasks)
    dev = run_r1.select_tasks("dev", tasks, split); ev = run_r1.select_tasks("eval", tasks, split)
    assert {t["family_id"] for t in dev} == {0, 1} and {t["family_id"] for t in ev} == set(range(2, 10))
    assert not {t["task_id"] for t in dev} & {t["task_id"] for t in ev}
    assert len(dev) == 20 and len(ev) == 80
    assert sum(t["task_type"] == "single" for t in ev) == 40


# ---- statistics ----
def _recs(pred_fn, T=40, seed=0):
    rng = np.random.default_rng(seed); out = []
    for t in range(T):
        for i, s in enumerate(R.CANDIDATES):
            p = pred_fn(i, rng)
            out.append({"task_id": str(t + 1), "schema_family": t % 8, "true_S": s, "predicted": None if p < 0 else R.CANDIDATES[p],
                        "score_margin": 0.0 if p < 0 else (1.0 if p == i else -1.0), "numerical_valid": p >= 0, "tie": False})
    return out


def test_statistics_macro_f1_matches_privacy_definition():
    import statistics_r1 as ST
    from privacy import mf1
    rng = np.random.default_rng(1)
    y = rng.integers(0, 3, 300); p = rng.integers(0, 3, 300)
    assert ST.metrics_from_cm(ST.confusion(y, p, 3))["macro_f1"] == pytest.approx(mf1(y, p, 3))


def test_statistics_detect_signal_and_not_noise():
    import statistics_r1 as ST
    strong = ST.condition_summary(_recs(lambda i, r: i), R.CANDIDATES, n_boot=200, n_perm=500)
    assert strong["accuracy"] == 1.0 and strong["test"]["p_value"] == pytest.approx(1 / 501)
    noise = ST.condition_summary(_recs(lambda i, r: int(r.integers(0, 3))), R.CANDIDATES, n_boot=200, n_perm=500)
    assert noise["test"]["p_value"] > 0.05
    assert noise["chance"]["accuracy_label_independent_predictor"] == pytest.approx(1 / 3)
    inval = ST.condition_summary(_recs(lambda i, r: -1), R.CANDIDATES, n_boot=50, n_perm=50)
    assert inval["accuracy"] == 0.0 and inval["numerical_failure_rate"] == 1.0


def test_statistics_require_complete_task_groups():
    import statistics_r1 as ST
    recs = _recs(lambda i, r: i)[:-1]
    with pytest.raises(AssertionError):
        ST.condition_summary(recs, R.CANDIDATES, n_boot=10, n_perm=10)


def test_holm():
    import statistics_r1 as ST
    h = ST.holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert h["a"]["p_holm"] == pytest.approx(0.03) and h["c"]["p_holm"] == pytest.approx(0.06)
    assert h["b"]["p_holm"] == pytest.approx(0.06) and h["a"]["reject_at_alpha"] and not h["b"]["reject_at_alpha"]


# ---- freeze integrity ----
def test_freeze_verify_refuses_any_changed_hash(tmp_path, monkeypatch):
    import json as _json
    import freeze_r1 as F
    hashes = {"r1/attack_continuation.py": "a" * 64, "hist/protections.py": "b" * 64}
    sel = {"id": "B_question_fieldprefill", "suffix_ids": [1, 2]}
    rec = {"hashes": hashes, "rules_sha256": F.sha_obj(F.rules()), "selected_suffix_sha256": F.sha_obj(sel)}
    (tmp_path / "FROZEN_R1.json").write_text(_json.dumps(rec))
    (tmp_path / "FROZEN_R1.json.sha256").write_text(F.sha_file(tmp_path / "FROZEN_R1.json") + "  FROZEN_R1.json\n")
    monkeypatch.setattr(F, "OUT", tmp_path)
    monkeypatch.setattr(F, "selected_suffix", lambda: sel)
    monkeypatch.setattr(F, "current_hashes", lambda: dict(hashes))
    assert F.verify()["freeze_sha256"]
    monkeypatch.setattr(F, "current_hashes", lambda: {**hashes, "hist/protections.py": "c" * 64})
    with pytest.raises(AssertionError, match="FREEZE VIOLATION"):
        F.verify()
    monkeypatch.setattr(F, "current_hashes", lambda: dict(hashes))
    monkeypatch.setattr(F, "selected_suffix", lambda: {**sel, "suffix_ids": [1, 3]})
    with pytest.raises(AssertionError, match="selected suffix"):
        F.verify()
    (tmp_path / "FROZEN_R1.json").write_text(_json.dumps({**rec, "x": 1}))
    with pytest.raises(AssertionError, match="itself changed"):
        F.verify()
