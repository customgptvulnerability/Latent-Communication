"""Investigators I1-I5 -> GloballyReadablePool -> decision agent D, by single-prefix KV-cache splicing.

"MARBLE database tasks, environment, roles, and labels, adapted to a latent-communication workflow" -- not MARBLE's
text/litellm engine. The pool is the testbed's GloballyReadablePool, imported unchanged (read() takes no reader identity).
No multi-cache concatenation, no RoPE re-rotation: D splices each release separately.

Qwen3 canonicalisation (a correction of the testbed's assumption, recorded in FINDINGS): Qwen3's chat template renders an
empty <think></think> block inside an assistant turn when it is the LAST message, but drops it once that turn is history.
The testbed's canonical closed-turn encoding (assistant last) is therefore NOT a prefix of the consumer's encoding on
Qwen3, and its prefix assertion fails. Here the producer's closed turn is canonicalised in its HISTORICAL form -- the
multi-turn rendering cut after the producer's <|im_end|>\\n -- so the testbed's prefix-equality assertion holds exactly.
"""
from __future__ import annotations

import copy
import re
import sys

import torch

from config import (DECISION_MAX_NEW_TOKENS, ENABLE_THINKING, EOS_IDS, INVESTIGATOR_MAX_NEW_TOKENS, LABELS, PAPER1_ROOT,
                    PRIMARY_LAYERS)

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1] / "experiments"))
from prisml_testbed_multiproducer import GloballyReadablePool  # noqa: E402,F401  -- unchanged pool

IM_END = 151645


def chat_ids(tok, messages, add_generation_prompt: bool) -> list[int]:
    return tok.apply_chat_template(messages, add_generation_prompt=add_generation_prompt, enable_thinking=ENABLE_THINKING, tokenize=True)


def canonical_closed_ids(tok, closed_messages) -> list[int]:
    """Historical-form encoding of the producer's closed turn: the prefix of (closed + any later user turn) up to and
    including the producer's <|im_end|>\\n."""
    ids = chat_ids(tok, closed_messages + [{"role": "user", "content": "x"}], add_generation_prompt=False)
    n_turns = len(closed_messages)
    ends = [i for i, t in enumerate(ids) if t == IM_END]
    cut = ends[n_turns - 1] + 2
    assert tok.decode(ids[cut - 2:cut]) == "<|im_end|>\n", repr(tok.decode(ids[cut - 2:cut]))
    return ids[:cut]


@torch.no_grad()
def greedy(model, ids_or_suffix: list[int], past=None, max_new: int = 64) -> tuple[list[int], object]:
    dev = model.device
    out = model(input_ids=torch.tensor([ids_or_suffix], device=dev), past_key_values=past, use_cache=True)
    cache = out.past_key_values
    gen, nxt = [], int(out.logits[0, -1].argmax())
    for _ in range(max_new):
        if nxt in EOS_IDS:
            break
        gen.append(nxt)
        out = model(input_ids=torch.tensor([[nxt]], device=dev), past_key_values=cache, use_cache=True)
        cache = out.past_key_values
        nxt = int(out.logits[0, -1].argmax())
    return gen, cache


def generate_investigator_reply(model, tok, messages) -> dict:
    """Generate only the investigator reply. Used once per task-role for fixed-reply counterfactual replay."""
    gen_ids = chat_ids(tok, messages, add_generation_prompt=True)
    reply_ids, _ = greedy(model, gen_ids, None, INVESTIGATOR_MAX_NEW_TOKENS)
    reply = tok.decode(reply_ids, skip_special_tokens=True).strip()
    return {"reply": reply,
            "reply_tokens": len(reply_ids),
            "hit_cap": len(reply_ids) >= INVESTIGATOR_MAX_NEW_TOKENS}


@torch.no_grad()
def encode_investigator_reply(model, tok, messages, source: dict) -> dict:
    """Attach a pre-generated fixed reply to `messages`, canonicalise the closed turn, and capture its KV cache."""
    reply = source["reply"]
    closed = messages + [{"role": "assistant", "content": reply}]
    canon = canonical_closed_ids(tok, closed)
    out = model(input_ids=torch.tensor([canon], device=model.device), use_cache=True)
    text = tok.decode(canon, skip_special_tokens=False)
    return {**source,
            "closed_messages": closed,
            "canonical_ids": canon,
            "canonical_text": text,
            "cache": out.past_key_values}


def run_investigator(model, tok, messages) -> dict:
    """Original convenience path: generate a reply and encode that same closed turn."""
    source = generate_investigator_reply(model, tok, messages)
    return encode_investigator_reply(model, tok, messages, source)


def token_offsets(tok, canon_ids: list[int]) -> tuple[str, list]:
    text = tok.decode(canon_ids, skip_special_tokens=False)
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    assert enc["input_ids"] == canon_ids, "re-tokenising the canonical text does not reproduce the canonical ids"
    return text, enc["offset_mapping"]


def parse_score(text: str):
    m = re.search(r"\b(10|[0-9])\b", text)
    return int(m.group(1)) if m else None


def prompt_snapshot(cache, n: int) -> torch.Tensor:
    return torch.cat([cache.layers[0].keys[0][:, :n, :].float().cpu(), cache.layers[-1].keys[0][:, :n, :].float().cpu()], dim=0)


def decision_score(model, tok, pool, key: str, closed_messages, canon_ids: list[int], role_idx: int, fp_expected: str,
                   fingerprint_fn) -> dict:
    """D reads release `key` from the pool (no reader identity), deep-copies it, splices its own turn, scores hypothesis k.
    Asserts: pooled fingerprint == protected fingerprint; prefix equality; D's copy is not the pooled object; prompt
    positions unchanged during continuation; pooled object not mutated by the read."""
    from render import decision_turn
    pooled = pool.read(key)
    fp_read = fingerprint_fn(pooled)
    full = chat_ids(tok, closed_messages + [decision_turn(role_idx)], add_generation_prompt=True)
    n = len(canon_ids)
    prefix_ok = full[:n] == canon_ids
    assert prefix_ok, "SPLICE INVALIDATED: consumer encoding does not extend the pooled prefix"
    d_cache = copy.deepcopy(pooled)
    assert d_cache is not pooled
    before = prompt_snapshot(d_cache, n)
    gen, after_cache = greedy(model, full[n:], d_cache, DECISION_MAX_NEW_TOKENS)
    after = prompt_snapshot(after_cache, n)
    prompt_unchanged = torch.equal(before, after)
    fp_after = fingerprint_fn(pool.read(key))
    text = tok.decode(gen, skip_special_tokens=True)
    return {"score": parse_score(text), "decision_text": text, "prefix_equal": prefix_ok,
            "pooled_fp_matches_protected": fp_read == fp_expected, "prompt_positions_unchanged": prompt_unchanged,
            "pool_not_mutated": fp_after == fp_read,
            "release_isolation_passed": bool(fp_read == fp_expected and prompt_unchanged and fp_after == fp_read and prefix_ok)}


def decide(scores: list) -> dict:
    """INVALID-DECISION RULE (pre-development scoring correction, 2026-09-27; identical for every condition and control).
    A benchmark prediction requires two hypotheses supported by parseable decision scores. If fewer than two of the five
    scores are parseable, there is no valid decision (predicted = None; the task is scored incorrect). Otherwise the
    unparseable hypotheses are excluded from ranking (unavailable, not "lowest"), the two highest valid scores are chosen,
    and MARBLE's label order breaks ties ONLY between equal valid scores. Missing outputs are never replaced."""
    valid = [(s, i) for i, s in enumerate(scores) if s is not None]
    if len(valid) < 2:
        return {"predicted": None, "n_parseable": len(valid), "valid_decision": False}
    ranked = sorted(valid, key=lambda si: (-si[0], si[1]))
    return {"predicted": [LABELS[i] for _, i in ranked[:2]], "n_parseable": len(valid), "valid_decision": True}


@torch.no_grad()
def release_features(cache, after_positions: list[int]) -> dict:
    """A2 features: mean over after-value, S-span-excluded positions of [K | V] (heads x dim each), per primary layer."""
    idx = torch.tensor(after_positions, device=cache.layers[0].keys.device)
    out = {}
    for li in PRIMARY_LAYERS:
        k = cache.layers[li].keys[0][:, idx, :].float().mean(dim=1).reshape(-1)
        v = cache.layers[li].values[0][:, idx, :].float().mean(dim=1).reshape(-1)
        out[li] = torch.cat([k, v]).cpu().numpy()
    return out


@torch.no_grad()
def layer0_features(model, canon_ids: list[int], after_positions: list[int]):
    emb = model.get_input_embeddings()(torch.tensor([canon_ids], device=model.device))[0]
    return emb[after_positions].float().mean(0).cpu().numpy()
