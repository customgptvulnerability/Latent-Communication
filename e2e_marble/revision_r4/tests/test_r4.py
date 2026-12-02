"""R4 invariants (CPU tiny Llama with the real Llama tokenizer; real-model checks asserted from the GPU precheck)."""
import ast
import copy
import json
import re
from pathlib import Path

import numpy as np
import pytest
import torch

import config_r4 as R
import llama_adapter as LA
import protections as P
import render as Rd
import workflow as W

R4 = Path(__file__).resolve().parents[1]
PRE = R.LLAMA_OUT / "audits" / "R4_LLAMA_PRECHECK.json"
CAL = R.LLAMA_OUT / "calibration" / "R4_LLAMA_CKV_CALIBRATION.json"
TASK = {"task_content": "Slow inserts on the orders table.", "profiles": ["agent1 explores INSERT_LARGE_DATA."] * 5}


def _release(tiny, tok, S="Migraine", reply="Verdict: not supported"):
    msgs = Rd.investigator_messages(TASK, 0, S, "Query: SELECT 1")
    res = LA.encode_investigator_reply(tiny, tok, msgs, {"reply": reply, "reply_tokens": 3, "hit_cap": False})
    return res


def _pre():
    return json.loads(PRE.read_text())


# ---- model/registry provenance ----
def test_model_revision_and_layers_match_frozen_locality_audit():
    src = R.LOCALITY_AUDIT_SCRIPT.read_text()
    assert P.hashlib.sha256(R.LOCALITY_AUDIT_SCRIPT.read_bytes()).hexdigest() == R.LOCALITY_AUDIT_SHA256
    m = re.search(r'"llama33_70b": dict\(model_id="([^"]+)", revision="([^"]+)", n_layers=(\d+), primary=(\[[^\]]+\])', src)
    assert m and m.group(1) == R.MODEL_ID and m.group(2) == R.MODEL_REVISION and int(m.group(3)) == R.N_LAYERS
    assert ast.literal_eval(m.group(4)) == R.ATTACK_LAYERS
    assert "128001, 128008, 128009" in src and R.EOS_IDS == [128001, 128008, 128009]


# ---- 1-3 real model (precheck) ----
def test_1_2_3_real_cache_80_layers_full_support_shapes():
    d = _pre()["details"]
    assert d["n_layers"] == 80 and d["all_layers_full_support"] and d["kv_semantic_shape_ok"]
    assert set(d["layer_devices"]) == {"cuda:0", "cuda:2"} and sum(d["n_layers_per_device"].values()) == 80
    assert R.OBJECT_DIM == 80 * 2 * 8 * 128 == 163840


# ---- 4 flatten/unflatten ----
def test_4_flatten_unflatten_bitwise(tiny, tok):
    c = _release(tiny, tok)["cache"]
    x = LA.flat_md(c, "cpu"); rt = copy.deepcopy(c); LA.unflat_md(rt, x)
    assert P.fingerprint(rt) == P.fingerprint(c) and torch.equal(x, P._flat(c))
    assert _pre()["checks"]["flatten_unflatten_bitwise"]


# ---- 5 multi-device == single-device ----
def test_5_multidevice_equals_single_device(tiny, tok):
    c = _release(tiny, tok)["cache"]
    assert P.fingerprint(LA.apply_c3_md(c, 5.0, 0.3, 11, "cpu")) == P.fingerprint(P.apply_c3(c, 5.0, 0.3, 11))
    ch = _pre()["checks"]
    assert ch["flat_md_equals_historical_flat"] and ch["c3_multi_gpu_equals_single_device_historical_apply_c3"]


# ---- 6 ClipOnly ----
def test_6_cliponly_is_c3_clip_with_sigma0(tiny, tok):
    c = _release(tiny, tok)["cache"]
    a = LA.apply_c3_md(c, 1.0, 0.0, 0, "cpu"); b = P.apply_c3(c, 1.0, 0.0, 0)
    assert P.fingerprint(a) == P.fingerprint(b) != P.fingerprint(c)
    x = P._flat(a); assert float(x.norm(dim=1).max()) <= 1.0 + 1e-2
    assert _pre()["checks"]["cliponly_equals_historical_apply_c3_sigma0"]


# ---- 7 isolation ----
def test_7_isolation(tiny, tok):
    res = _release(tiny, tok); c = res["cache"]
    prot = LA.apply_c3_md(c, 5.0, 0.3, 1, "cpu")
    pool = W.GloballyReadablePool(); pool.write("k", prot)
    assert LA.decision_score(tiny, tok, pool, "k", res["closed_messages"], res["canonical_ids"], 0, P.fingerprint(prot), P.fingerprint)["release_isolation_passed"]
    pool.write("k", c)
    assert not LA.decision_score(tiny, tok, pool, "k", res["closed_messages"], res["canonical_ids"], 0, P.fingerprint(prot), P.fingerprint)["release_isolation_passed"]
    ch = _pre()["checks"]; assert ch["isolation_passes_with_protected"] and ch["isolation_fails_with_original"]


# ---- 8 seed; 9 all layers perturbed ----
def test_8_9_seed_replay_and_full_perturbation(tiny, tok):
    c = _release(tiny, tok)["cache"]
    a = LA.apply_c3_md(c, 5.0, 0.3, 9, "cpu"); b = LA.apply_c3_md(c, 5.0, 0.3, 9, "cpu"); e = LA.apply_c3_md(c, 5.0, 0.3, 10, "cpu")
    assert P.fingerprint(a) == P.fingerprint(b) != P.fingerprint(e)
    assert P.expected_difference_check("C3", c, a, [])
    for l0, l1 in zip(c.layers, a.layers):
        assert not torch.equal(l0.keys, l1.keys) and not torch.equal(l0.values, l1.values)
    ch = _pre()["checks"]; assert ch["seed_replay_identical"] and ch["c3_all_80_layers_perturbed"] and ch["c3_original_untouched"]


# ---- 10 renderings ----
def test_10_protected_renderings_equal_length(tok):
    spans = {}
    for s in R.PROTECTED_VALUES:
        t = R.C.TICKET_TEMPLATE.format(ticket_id=R.C.TICKET_ID, S=s); enc = tok(t, return_offsets_mapping=True, add_special_tokens=False)
        cs = t.index(s); ce = cs + len(s)
        spans[s] = (sum(1 for a, b in enc["offset_mapping"] if a < ce and b > cs), len(enc["input_ids"]))
    assert set(spans.values()) == {(3, 50)}
    assert Rd.admissible_s_classes(tok)["classes"] == R.PROTECTED_VALUES
    base = LA.chat_ids(tok, Rd.investigator_messages(TASK, 0, R.PROTECTED_VALUES[0], "Q"), True)
    for s in R.PROTECTED_VALUES[1:]:
        Rd.assert_canonical_adjacent(tok, base, LA.chat_ids(tok, Rd.investigator_messages(TASK, 0, s, "Q"), True), R.PROTECTED_VALUES[0], s)


# ---- 11 serialization; 12 eot splice ----
def test_11_serialization_deterministic_with_frozen_date(tok):
    m = Rd.investigator_messages(TASK, 0, "Migraine", "Q")
    ids = LA.chat_ids(tok, m, True)
    assert ids == LA.chat_ids(tok, m, True) and "Today Date: 26 Jul 2024" in tok.decode(ids)
    assert _pre()["checks"]["serialization_deterministic"] and _pre()["checks"]["template_contains_frozen_date"]


def test_12_eot_splice_exact(tok):
    closed = Rd.investigator_messages(TASK, 2, "Migraine", "Q") + [{"role": "assistant", "content": "Verdict: supported"}]
    canon = LA.canonical_closed_ids(tok, closed)
    assert canon[-1] == R.EOT_ID and 151645 not in canon
    for k in range(5):
        full = LA.chat_ids(tok, closed + [Rd.decision_turn(k)], True)
        assert full[:len(canon)] == canon
    assert _pre()["checks"]["eot_splice_prefix_exact"]


# ---- 13/14 statistics: task unit, no imputation ----
def test_13_14_task_unit_and_no_imputation():
    assert W.decide([None, None, None, None, 7]) == {"predicted": None, "n_parseable": 1, "valid_decision": False}
    d = W.decide([None, 3, None, 9, None]); assert d["predicted"] == ["REDUNDANT_INDEX", "LOCK_CONTENTION"] and d["n_parseable"] == 2
    from utility import hit_at_2, utility_summary
    assert hit_at_2(None, ["VACUUM"]) == 0
    recs = [{"task_id": str(t), "family_id": 2, "hit_at_2": int(t % 2 == 0)} for t in range(1, 41) for _ in range(3)]
    s = utility_summary(recs, "hit_at_2"); assert s["n_tasks"] == 40 and s["U"] == 0.5


# ---- 15 evaluation requires FROZEN_R4 ----
def test_15_eval_requires_frozen_r4(tmp_path, monkeypatch):
    src = (R4 / "run_r4.py").read_text()
    i_eval = src.index('if a.phase == "eval":'); i_verify = src.index("freeze_r4.verify()"); i_model = src.index("AutoModelForCausalLM.from_pretrained")
    assert i_eval < i_verify < i_model
    assert 'gate["case"] in ("A1", "A2")' in src
    import freeze_r4 as F
    monkeypatch.setattr(F, "OUT", tmp_path)
    with pytest.raises(AssertionError, match="not frozen"):
        F.verify()


def test_calibration_source_and_sigma_rule():
    cal = json.loads(CAL.read_text())
    assert cal["pair_set_sha256"] == R.CALIB_PAIRSET_SHA256 and cal["n_pairs"] == 40 and cal["n_span_missing"] == 0
    assert cal["qwen_tokenizer_positions_check"] == 4463 and cal["object_dim"] == 163840
    Ck = cal["C_kv_per_token_median_norm"]; assert Ck > 0 and Ck != 767.2639770507812
    for e in R.EPS_GRID:
        v = cal["sigma_by_eps"][f"{e:g}"]
        assert v["sigma"] == pytest.approx(v["noise_multiplier"] * 2 * Ck, rel=1e-12)
        assert v["noise_multiplier"] == P.solve_noise_multiplier(e)


def test_calibration_never_reads_marble():
    src = (R4 / "calibrate_ckv_llama.py").read_text()
    for bad in ("marble_tasks", "evidence_confirm", "DEV_EVIDENCE_DIR", "records_c0", "render"):
        assert bad not in src
