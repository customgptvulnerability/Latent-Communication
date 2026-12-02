"""R6 CPU invariants (tiny 64-layer Qwen3 with the real tokenizer; real-data endpoint checks are in
audit/R6_ENDPOINT_AUDIT.json, the pre-run audit and the run itself)."""
import ast
import copy
import hashlib
import json
from pathlib import Path

import pytest
import torch

import config_r6 as R
import protections as P
import r6_core as RC
import render as Rd
import workflow as W

R6 = Path(__file__).resolve().parents[1]
TASK = {"task_content": "Slow inserts.", "profiles": ["agent1 explores INSERT_LARGE_DATA."] * 5}


@pytest.fixture(scope="module")
def tiny64(tok):
    from transformers import Qwen3Config, Qwen3ForCausalLM
    cfg = Qwen3Config(vocab_size=len(tok), hidden_size=16, intermediate_size=32, num_hidden_layers=64, num_attention_heads=2,
                      num_key_value_heads=1, head_dim=8, max_position_embeddings=4096)
    torch.manual_seed(0)
    return Qwen3ForCausalLM(cfg).eval()


def _rel(model, tok):
    closed = Rd.investigator_messages(TASK, 0, "Migraine", "Q") + [{"role": "assistant", "content": "Verdict: supported"}]
    canon = W.canonical_closed_ids(tok, closed)
    with torch.no_grad():
        c0 = model(input_ids=torch.tensor([canon]), use_cache=True).past_key_values
    c3 = P.apply_c3(c0, 5.0, 0.3, 11)
    return closed, canon, c0, c3, P.apply_c2_from_c3(c0, c3)


def test_prior_freezes_and_r5_c2_unchanged():
    import freeze_r6
    assert "verified" in freeze_r6.upstream()


def test_epsilon_is_median_of_frozen_grid():
    g = list(R.C.EPS_GRID)
    assert len(g) == 11 and g[5] == R.EPS == 16.0


def test_d32_is_c2_and_d64_is_c0(tiny64, tok):
    _, _, c0, c3, c2 = _rel(tiny64, tok)
    assert P.fingerprint(RC.restore(c0, c2, 32)) == P.fingerprint(c2)
    assert P.fingerprint(RC.restore(c0, c2, 64)) == P.fingerprint(c0)


@pytest.mark.parametrize("k", [40, 48, 56])
def test_intermediate_splits_exact(tiny64, tok, k):
    _, _, c0, c3, c2 = _rel(tiny64, tok)
    d = RC.restore(c0, c2, k)
    assert RC.check_definition(d, c0, c2, k)
    for l in range(64):
        ref = c0 if l < k else c3                       # transformed layers keep the full-stack C3 values (no second clip/noise)
        assert torch.equal(d.layers[l].keys, ref.layers[l].keys) and torch.equal(d.layers[l].values, ref.layers[l].values)
    assert not RC.check_definition(d, c0, c2, k + 8)
    bad = copy.deepcopy(d); bad.layers[k].keys[0, 0, 0, 0] += 1
    assert not RC.check_definition(bad, c0, c2, k)


def test_restore_does_not_mutate_inputs_and_is_deterministic(tiny64, tok):
    _, _, c0, _, c2 = _rel(tiny64, tok)
    f0, f2 = P.fingerprint(c0), P.fingerprint(c2)
    a, b = RC.restore(c0, c2, 48), RC.restore(c0, c2, 48)
    assert P.fingerprint(a) == P.fingerprint(b) and P.fingerprint(c0) == f0 and P.fingerprint(c2) == f2


def test_restore_source_has_no_clip_noise_or_forward():
    tree = ast.parse((R6 / "r6_core.py").read_text())
    calls = {n.func.attr if isinstance(n.func, ast.Attribute) else getattr(n.func, "id", "") for n in ast.walk(tree) if isinstance(n, ast.Call)}
    assert not calls & {"apply_c3", "randn", "clamp", "norm", "manual_seed", "forward", "model"}


def test_release_isolation_and_no_fallback(tiny64, tok):
    closed, canon, c0, _, c2 = _rel(tiny64, tok)
    d = RC.restore(c0, c2, 48)
    pool = W.GloballyReadablePool(); pool.write("k", d)
    assert W.decision_score(tiny64, tok, pool, "k", closed, canon, 0, P.fingerprint(d), P.fingerprint)["release_isolation_passed"]
    pool.write("k", c0)                                  # original C0 substituted -> must fail
    assert not W.decision_score(tiny64, tok, pool, "k", closed, canon, 0, P.fingerprint(d), P.fingerprint)["release_isolation_passed"]


def test_parser_and_attacker_unchanged():
    rec = json.loads((R.C.RESULTS / "FROZEN.json").read_text())
    assert hashlib.sha256((R.E2E_DIR / "workflow.py").read_bytes()).hexdigest() == rec["hashes"]["workflow.py"]
    fr1 = json.loads((R.C.RESULTS / "revision_r1_strong_attacker" / "FROZEN_R1.json").read_text())
    assert hashlib.sha256((R.E2E_DIR / "revision_r1" / "attack_continuation.py").read_bytes()).hexdigest() == fr1["hashes"]["r1/attack_continuation.py"]


def test_task_manifest_and_split():
    from marble_tasks import load_tasks, schema_split
    t = load_tasks(); s = schema_split(t)
    assert len([x for x in t if x["family_id"] in s["confirm_families"]]) == 80 and sorted(s["confirm_families"]) == list(range(2, 10))


def test_endpoint_audit_passed():
    a = json.loads((R.OUT / "audit" / "R6_ENDPOINT_AUDIT.json").read_text())
    assert a["all_endpoint_checks_passed"] and a["evaluation_endpoints"]["counts"]["d32_eq_c2_bytes"] == 1200
    assert a["evaluation_endpoints"]["counts"]["d64_eq_c0_bytes"] == 1200
    assert a["replay_subset"]["decision_c2_equal"] == a["replay_subset"]["decision_c0_equal"] == 30


def test_holm_family_and_device():
    assert R.HOLM_FAMILY == ["D40", "D48", "D56"] and R.DEVICE == "cuda:2"
