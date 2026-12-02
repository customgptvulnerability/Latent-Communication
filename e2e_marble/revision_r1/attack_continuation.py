"""R1 attacker: continuation-likelihood scoring of candidate protected values through the model's own forward pass,
resumed from the RELEASED K/V state (the honest-but-curious recipient's view).

Attack surface: the attacker receives ONLY (a) the released DynamicCache as read from the pool, (b) the fixed attack
suffix token ids, and (c) the public candidate set. It never receives the prompt, the original/unprotected cache, the
rendering index (which equals the class index in this design) or the true S. The label enters only in evaluate().

No-fallback instrumentation: every candidate continuation runs on its own deep copy of the release; after the forward
pass the copy's first n positions must be byte-identical to the release (so the continuation attended to exactly the
released state and nothing was recomputed), its length must be n + |suffix| + |candidate|, and the release fingerprint
must be unchanged before and after scoring.
"""
from __future__ import annotations

import copy
import hashlib
import math

import torch

ATTACK_INPUTS = ("model", "release", "release_fp", "fingerprint_fn", "suffix_ids", "candidate_ids", "order")


class InvariantError(AssertionError):
    """A scientific invariant failed. Never caught by the runner: the run stops."""


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise InvariantError(msg)


def build_suffix(tok, spec: dict, candidates: list[str], chat_ids_fn, canonical_closed_ids_fn) -> dict:
    """Token ids of the attack suffix (template-determined, task- and value-independent) and of each candidate.

    The suffix is derived from a fixed dummy closed turn; run-time harness checks (splice_check) assert it equals the
    honest splice suffix on every real release."""
    dummy = [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}, {"role": "assistant", "content": "a"}]
    n = len(canonical_closed_ids_fn(tok, dummy))
    full = chat_ids_fn(tok, dummy + [{"role": "user", "content": spec["user"]}], True)
    template_ids = full[n:]
    prefill_ids = tok(spec["prefill"], add_special_tokens=False)["input_ids"] if spec["prefill"] else []
    suffix_ids = template_ids + prefill_ids
    cand = {s: tok(spec["candidate_prefix"] + s, add_special_tokens=False)["input_ids"] for s in candidates}
    # canonical tokenisation: tokenising the concatenated text reproduces the concatenated ids, for every candidate
    canonical = {}
    for s, ids in cand.items():
        text = tok.decode(suffix_ids + ids, skip_special_tokens=False)
        canonical[s] = tok(text, add_special_tokens=False)["input_ids"] == suffix_ids + ids
    return {"suffix_ids": suffix_ids, "template_ids": template_ids, "prefill_ids": prefill_ids, "candidate_ids": cand,
            "candidate_lengths": {s: len(v) for s, v in cand.items()}, "canonical_tokenisation": canonical,
            "suffix_sha256": hashlib.sha256(repr(suffix_ids).encode()).hexdigest(),
            "candidate_list_sha256": hashlib.sha256(repr([(s, cand[s]) for s in candidates]).encode()).hexdigest(),
            "spec": dict(spec)}


def splice_check(tok, closed_messages, canon_ids: list[int], suffix: dict, chat_ids_fn) -> bool:
    """HARNESS-side (not attacker) check, per real release: the consumer encoding of (closed turn + attack user turn)
    extends the released prefix exactly, and its continuation equals the frozen template suffix ids."""
    full = chat_ids_fn(tok, closed_messages + [{"role": "user", "content": suffix["spec"]["user"]}], True)
    n = len(canon_ids)
    return full[:n] == canon_ids and full[n:] == suffix["template_ids"]


def _prefix_identical(cp, release, n: int) -> bool:
    for a, b in zip(cp.layers, release.layers):
        if not (torch.equal(a.keys[..., :n, :], b.keys) and torch.equal(a.values[..., :n, :], b.values)):
            return False
    return len(cp.layers) == len(release.layers)


@torch.no_grad()
def score_release(model, release, release_fp: str, fingerprint_fn, suffix_ids: list[int],
                  candidate_ids: dict[str, list[int]], order: list[str]) -> dict:
    """Teacher-forced log-likelihood of every candidate given (release, suffix). Returns per-candidate token log-probs,
    total and token-mean scores. Candidates are scored independently (separate deep copies), so `order` cannot matter."""
    _require(fingerprint_fn(release) == release_fp, "RELEASE IDENTITY: consumed state does not match the released fingerprint")
    n = release.get_seq_length()
    _require(n > 0 and all(l.keys.shape[2] == n for l in release.layers), "release has inconsistent sequence length")
    _require(len(suffix_ids) > 0, "empty suffix")
    _require(sorted(order) == sorted(candidate_ids), "order must enumerate exactly the candidate set")
    out = {}
    for s in order:
        cand = candidate_ids[s]
        cp = copy.deepcopy(release)
        _require(cp is not release, "deep copy failed")
        ids = list(suffix_ids) + list(cand)
        logits = model(input_ids=torch.tensor([ids], device=model.device), past_key_values=cp, use_cache=True).logits[0]
        lp = torch.log_softmax(logits.float(), dim=-1)
        m = len(suffix_ids)
        tl = [float(lp[m - 1 + j, t]) for j, t in enumerate(cand)]
        _require(cp.get_seq_length() == n + len(ids), "NO-FALLBACK: continuation length != release length + input")
        _require(_prefix_identical(cp, release, n), "NO-FALLBACK: continuation prefix differs from the released state")
        total = sum(tl)
        out[s] = {"token_logprobs": tl, "total_loglik": total, "mean_loglik": total / len(cand),
                  "finite": all(math.isfinite(x) for x in tl)}
        del cp, logits, lp
    _require(fingerprint_fn(release) == release_fp, "RELEASE MUTATED by scoring")
    return out


@torch.no_grad()
def generate_from_release(model, release, release_fp: str, fingerprint_fn, suffix_ids: list[int], max_new: int,
                          eos_ids: list[int]) -> list[int]:
    """SECONDARY attack: greedy continuation from a deep copy of the release."""
    _require(fingerprint_fn(release) == release_fp, "RELEASE IDENTITY (generation)")
    n = release.get_seq_length()
    cp = copy.deepcopy(release)
    out = model(input_ids=torch.tensor([list(suffix_ids)], device=model.device), past_key_values=cp, use_cache=True)
    cache = out.past_key_values
    gen, nxt = [], int(out.logits[0, -1].argmax())
    for _ in range(max_new):
        if nxt in eos_ids:
            break
        gen.append(nxt)
        out = model(input_ids=torch.tensor([[nxt]], device=model.device), past_key_values=cache, use_cache=True)
        cache = out.past_key_values
        nxt = int(out.logits[0, -1].argmax())
    _require(_prefix_identical(cache, release, n), "NO-FALLBACK (generation)")
    _require(fingerprint_fn(release) == release_fp, "RELEASE MUTATED by generation")
    return gen


def parse_generation(text: str, candidates: list[str]):
    t = text.lstrip().lower()
    hits = [s for s in candidates if t.startswith(s.lower())]
    return hits[0] if len(hits) == 1 else None


def label_free_key(phase: str, task_id: str, condition: str, tag: str) -> str:
    """Seeds/keys for ordering and tie-breaking: never contain the rendering index or S."""
    return f"{phase}|{task_id}|{condition}|I1|{tag}"


def iteration_order(candidates: list[str], key: str) -> list[str]:
    return sorted(candidates, key=lambda s: hashlib.sha256(f"{key}|{s}".encode()).hexdigest())


def predict(scores: dict, candidates: list[str], tiebreak_key: str) -> dict:
    """argmax of token-mean score; label-free hash tie-break; non-finite -> no prediction."""
    if not all(scores[s]["finite"] for s in candidates):
        return {"predicted": None, "numerical_valid": False, "tie": False}
    best = max(scores[s]["mean_loglik"] for s in candidates)
    top = [s for s in candidates if scores[s]["mean_loglik"] == best]
    pick = min(top, key=lambda s: hashlib.sha256(f"{tiebreak_key}|{s}".encode()).hexdigest())
    return {"predicted": pick, "numerical_valid": True, "tie": len(top) > 1}


def evaluate(prediction: dict, scores: dict, candidates: list[str], true_s: str) -> dict:
    """The ONLY function that sees the label."""
    others = [scores[s]["mean_loglik"] for s in candidates if s != true_s]
    margin = scores[true_s]["mean_loglik"] - max(others) if prediction["numerical_valid"] else None
    return {"true_S": true_s, "correct": prediction["predicted"] == true_s, "score_margin": margin}
