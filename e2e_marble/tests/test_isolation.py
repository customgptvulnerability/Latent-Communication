"""Release isolation through the unchanged GloballyReadablePool, on a tiny random Qwen3 model (CPU)."""
import pytest
import torch
from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM
import config as C
import protections as P
import workflow as W


@pytest.fixture(scope="module")
def tiny():
    tok = AutoTokenizer.from_pretrained(C.MODEL_ID, revision=C.MODEL_REVISION)
    cfg = Qwen3Config(vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=2,
                      num_key_value_heads=1, head_dim=16, max_position_embeddings=4096)
    torch.manual_seed(0)
    return Qwen3ForCausalLM(cfg).eval(), tok


def _release(tiny):
    model, tok = tiny
    msgs = [{"role": "system", "content": "agent1 will explore INSERT_LARGE_DATA."}, {"role": "user", "content": "Evidence: none."}]
    closed = msgs + [{"role": "assistant", "content": "Verdict: not supported"}]
    canon = W.canonical_closed_ids(tok, closed)
    with torch.no_grad():
        cache = model(input_ids=torch.tensor([canon]), use_cache=True).past_key_values
    return closed, canon, cache


def test_pool_read_takes_no_reader_identity():
    import inspect
    assert list(inspect.signature(W.GloballyReadablePool.read).parameters) == ["self", "key"]


def test_isolation_passes_and_pool_not_mutated(tiny):
    model, tok = tiny
    closed, canon, cache = _release(tiny)
    prot = P.apply_c3(cache, 5.0, 0.3, 1)
    pool = W.GloballyReadablePool(); pool.write("t__r0__I1", prot); fp = P.fingerprint(prot)
    d = W.decision_score(model, tok, pool, "t__r0__I1", closed, canon, 0, fp, P.fingerprint)
    assert d["release_isolation_passed"] and d["prefix_equal"] and d["pool_not_mutated"] and d["prompt_positions_unchanged"]


def test_isolation_detects_substituted_release(tiny):
    """If the pooled object is not the protected one (e.g. an unprotected fallback), isolation fails."""
    model, tok = tiny
    closed, canon, cache = _release(tiny)
    prot = P.apply_c3(cache, 5.0, 0.3, 1)
    pool = W.GloballyReadablePool(); pool.write("k", cache)            # the ORIGINAL written instead of the protected copy
    d = W.decision_score(model, tok, pool, "k", closed, canon, 0, P.fingerprint(prot), P.fingerprint)
    assert not d["release_isolation_passed"]


def test_missing_entry_raises(tiny):
    pool = W.GloballyReadablePool()
    with pytest.raises(KeyError):
        pool.read("absent")
