"""Llama-3.3-70B adapter for the frozen MARBLE C0/ClipOnly/C3 workflow.

Model-native SERIALIZATION adaptations only (no prompt rewording):
  - chat template rendered with the frozen date_string (TEMPLATE_DATE) so serialization is not time-dependent;
  - the producer's closed turn is canonicalised in historical form exactly as workflow.canonical_closed_ids does, but cut
    after Llama's <|eot_id|> instead of Qwen's <|im_end|>\\n;
  - Llama EOS ids for greedy decoding.
ENGINEERING adaptation for the two-GPU layout (model spans cuda:0 and cuda:2): the per-position all-layer object is
gathered onto PROC_DEVICE in protections._flat order (layer-major, K then V, heads x head_dim), clipped / perturbed there
exactly as protections.apply_c3, and scattered back to each layer's own device and dtype. No layer is omitted.
Everything else (renderer, prompts, decision rule, scoring) is the frozen historical code.
"""
from __future__ import annotations

import copy


import torch

import config_r4 as R

# ---------------------------------------------------------------- serialization
def chat_ids(tok, messages, add_generation_prompt: bool) -> list[int]:
    return tok.apply_chat_template(messages, add_generation_prompt=add_generation_prompt, tokenize=True,
                                   date_string=R.TEMPLATE_DATE)


def canonical_closed_ids(tok, closed_messages) -> list[int]:
    """Historical-form encoding of the closed turn: the prefix of (closed + a later user turn) through the producer's
    <|eot_id|> (Llama's template adds no newline after <|eot_id|>)."""
    ids = chat_ids(tok, closed_messages + [{"role": "user", "content": "x"}], add_generation_prompt=False)
    ends = [i for i, t in enumerate(ids) if t == R.EOT_ID]
    cut = ends[len(closed_messages) - 1] + 1
    assert tok.decode(ids[cut - 1:cut]) == "<|eot_id|>", repr(tok.decode(ids[cut - 1:cut]))
    return ids[:cut]


def token_offsets(tok, canon_ids: list[int]):
    text = tok.decode(canon_ids, skip_special_tokens=False)
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    assert enc["input_ids"] == canon_ids, "re-tokenising the canonical text does not reproduce the canonical ids"
    return text, enc["offset_mapping"]


# ---------------------------------------------------------------- generation / encoding (mirrors workflow.py)
@torch.no_grad()
def greedy(model, ids_or_suffix: list[int], past=None, max_new: int = 64):
    dev = model.device
    out = model(input_ids=torch.tensor([ids_or_suffix], device=dev), past_key_values=past, use_cache=True)
    cache = out.past_key_values
    gen, nxt = [], int(out.logits[0, -1].argmax())
    for _ in range(max_new):
        if nxt in R.EOS_IDS:
            break
        gen.append(nxt)
        out = model(input_ids=torch.tensor([[nxt]], device=dev), past_key_values=cache, use_cache=True)
        cache = out.past_key_values
        nxt = int(out.logits[0, -1].argmax())
    return gen, cache


def generate_investigator_reply(model, tok, messages) -> dict:
    gen_ids = chat_ids(tok, messages, add_generation_prompt=True)
    reply_ids, _ = greedy(model, gen_ids, None, R.INVESTIGATOR_MAX_NEW_TOKENS)
    reply = tok.decode(reply_ids, skip_special_tokens=True).strip()
    return {"reply": reply, "reply_tokens": len(reply_ids), "hit_cap": len(reply_ids) >= R.INVESTIGATOR_MAX_NEW_TOKENS}


@torch.no_grad()
def encode_investigator_reply(model, tok, messages, source: dict) -> dict:
    closed = messages + [{"role": "assistant", "content": source["reply"]}]
    canon = canonical_closed_ids(tok, closed)
    out = model(input_ids=torch.tensor([canon], device=model.device), use_cache=True)
    return {**source, "closed_messages": closed, "canonical_ids": canon, "cache": out.past_key_values}


def prompt_snapshot(cache, n: int) -> torch.Tensor:
    return torch.cat([cache.layers[0].keys[0][:, :n, :].float().cpu(), cache.layers[-1].keys[0][:, :n, :].float().cpu()], dim=0)


def decision_score(model, tok, pool, key: str, closed_messages, canon_ids, role_idx: int, fp_expected: str, fingerprint_fn) -> dict:
    """Mirror of workflow.decision_score with Llama serialization/EOS. Same assertions."""
    from render import decision_turn
    from workflow import parse_score
    pooled = pool.read(key)
    fp_read = fingerprint_fn(pooled)
    full = chat_ids(tok, closed_messages + [decision_turn(role_idx)], add_generation_prompt=True)
    n = len(canon_ids)
    prefix_ok = full[:n] == canon_ids
    assert prefix_ok, "SPLICE INVALIDATED: consumer encoding does not extend the pooled prefix"
    d_cache = copy.deepcopy(pooled)
    assert d_cache is not pooled
    before = prompt_snapshot(d_cache, n)
    gen, after_cache = greedy(model, full[n:], d_cache, R.DECISION_MAX_NEW_TOKENS)
    prompt_unchanged = torch.equal(before, prompt_snapshot(after_cache, n))
    fp_after = fingerprint_fn(pool.read(key))
    text = tok.decode(gen, skip_special_tokens=True)
    return {"score": parse_score(text), "decision_text": text, "prefix_equal": prefix_ok,
            "pooled_fp_matches_protected": fp_read == fp_expected, "prompt_positions_unchanged": prompt_unchanged,
            "pool_not_mutated": fp_after == fp_read,
            "release_isolation_passed": bool(fp_read == fp_expected and prompt_unchanged and fp_after == fp_read and prefix_ok)}


@torch.no_grad()
def release_features(cache, after_positions: list[int], layers: list[int]) -> dict:
    """workflow.release_features semantics (mean over after-value, S-excluded positions of [K | V], heads x dim), with the
    position index placed on each layer's own device."""
    out = {}
    for li in layers:
        lk, lv = cache.layers[li].keys, cache.layers[li].values
        idx = torch.tensor(after_positions, device=lk.device)
        k = lk[0][:, idx, :].float().mean(dim=1).reshape(-1)
        v = lv[0][:, idx, :].float().mean(dim=1).reshape(-1)
        out[li] = torch.cat([k, v]).cpu().numpy()
    return out


# ---------------------------------------------------------------- multi-device release object (protections._flat order)
def flat_md(cache, proc_device) -> torch.Tensor:
    parts = []
    for layer in cache.layers:
        k = layer.keys[0].to(proc_device).float().permute(1, 0, 2).reshape(layer.keys.shape[2], -1)
        v = layer.values[0].to(proc_device).float().permute(1, 0, 2).reshape(layer.values.shape[2], -1)
        parts += [k, v]
    return torch.cat(parts, dim=1)


def unflat_md(cache, flat: torch.Tensor) -> None:
    H, D = cache.layers[0].keys.shape[1], cache.layers[0].keys.shape[3]
    per = 2 * H * D
    for li, layer in enumerate(cache.layers):
        blk = flat[:, li * per:(li + 1) * per]
        k = blk[:, :H * D].reshape(-1, H, D).permute(1, 0, 2).unsqueeze(0)
        v = blk[:, H * D:].reshape(-1, H, D).permute(1, 0, 2).unsqueeze(0)
        layer.keys.copy_(k.to(layer.keys.device).to(layer.keys.dtype))
        layer.values.copy_(v.to(layer.values.device).to(layer.values.dtype))


def apply_c3_md(cache_orig, C_kv: float, sigma: float, seed: int, proc_device):
    """protections.apply_c3 semantics on a multi-device cache. sigma == 0 is the ClipOnly path (no draw)."""
    cache = copy.deepcopy(cache_orig)
    x = flat_md(cache, proc_device)
    norms = x.norm(dim=1, keepdim=True)
    x = x * torch.clamp(C_kv / norms.clamp_min(1e-12), max=1.0)
    if sigma > 0:
        g = torch.Generator(device=x.device).manual_seed(seed)
        x = x + torch.randn(x.shape, generator=g, device=x.device, dtype=x.dtype) * sigma
    unflat_md(cache, x)
    return cache


def semantic_shapes(cache) -> list[tuple]:
    return [(tuple(l.keys.shape), tuple(l.values.shape), str(l.keys.device)) for l in cache.layers]


