#!/usr/bin/env python3
"""A2 with a TAIL after the value -- three models, the 485 populations. Two kinds of tail:

  filler_A : "\\n" + a fixed NEUTRAL prose paragraph (no domain vocabulary, no attribute value, no instruction).            INPUT ONLY, prefill only, no generation, no judge.
  filler_B : the domain's TASK SUFFIX (the instruction text of the Qwen3 reply run, without Qwen3's think marker) followed by the SAME neutral prose.  INPUT ONLY.
             (The brief asked B to be the task suffix AND every filler to reach >= 160 tokens past the value; the suffix alone is ~48 tokens, so B = suffix + prose. The suffix
              tokens are also reported on their own, as the region "tail_instr", so the incidental Qwen3 observation is replicated on exactly the same tokens.)
  reply    : the domain's task suffix (+ Qwen3's empty think block) + the model's own GREEDY REPLY (96 tokens, seed 42), teacher-forced. THREAT-REALISM measurement, not mechanism.

Every filler is BYTE-IDENTICAL for every scenario and every label (B per domain), so tokens at filler positions carry no label information by construction. INVARIANT: layer 0 must be
near-identical at every filler position; a filler cell where layer 0 recovers the label is INVALID and is reported as such. Only cells that are near-identical at layer 0 AND recovered at higher layers count as propagation.
The value's INPUT occurrences are overwritten with the domain placeholder after the forward pass exactly as in the main A2 (features never include them); a reply's restatement of the value is NOT blanked.

Regions (positions other than the value's input span). Distance = tokens since the nearest PRECEDING token of the value's input occurrences.
  text_before (bins 1-5, 6-15, 16-40, 41+, by distance to the first occurrence: the negative control), text_after (the scenario text after the first occurrence), tail (everything after the scenario text,
  before the reply), tail_instr (filler_B only: the suffix tokens), reply and reply_excl (reply mode; reply_excl drops the tokens of any literal restatement).
Bin edges for after-value regions are fixed at the FREEZE step (before any probe runs): 5, 15, 40, then multiples of 40 up to the smallest multiple >= the 99th percentile of the largest position distance (reply)
or up to the largest multiple <= the smallest largest-distance over sides (filler); the last bin is open-ended. A design file with the filler text, its sha256, the reply-file hash and the edges is written first.

Stages:  run     (GPU; one model load) freeze fillers, generate + freeze replies (reply mode), extract vectors for every requested mode/domain;
         analyze (CPU only, from the saved vectors) one (mode, domain): pooled per-layer probes (LR and MLP separately), grid cells (LR), layer-0 per cell, statuses, negative control, regression vs the input-only run.
Statistics and statuses as in prisml_attack_a2_485_split.py: pooled out-of-fold macro-F1, group-bootstrap 95% CI, permutation p, n = CV groups; NEAR-IDENTICAL / VACUOUS / FLAGGED-UNRELIABLE / PASS / UNMEASURABLE.

Two roots: this file lives under Project/Project 2/experiments/.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

PAPER1_ROOT = Path(((__import__("os").environ.get("PRISM_PAPER1_ROOT") or str(__import__("pathlib").Path(__file__).resolve().parents[1]))))
PAPER2_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PAPER1_ROOT))
sys.path.insert(0, str(PAPER2_ROOT / "experiments"))

from gate0_signal_check import find_all_occurrences, find_span_token_indices  # noqa: E402
import gate3r_design_c_generate as g3r  # noqa: E402
from gate3r_design_c_generate import DOMAIN_CONFIG  # noqa: E402
from prisml_485_pairs import DOMAIN_LOADERS_485  # noqa: E402

HF_HOME = ((__import__("os").environ.get("PRISM_HF_HOME") or __import__("os").path.expanduser("~/.cache/huggingface")))
ROOT = Path(((__import__("os").environ.get("PRISM_DATA_ROOT") or str(__import__("pathlib").Path(__file__).resolve().parents[1] / "data")) + '/paper2_a2_tail'))
RESULTS_DIR = PAPER2_ROOT / "results"
SEED = 42
MAX_NEW_TOKENS = 96
THINK_OFF = "<think>\n\n</think>\n\n"
N_SPLITS, N_PERM, N_BOOT = 5, 1000, 1000
NEAR_IDENT_REL = 100 * float(np.finfo(np.float32).eps)
VACUOUS_MODAL = 0.95
BEFORE_BINS = [(1, 5), (6, 15), (16, 40), (41, 10 ** 9)]
MIN_FILLER_DISTANCE = 160
MODES = ["filler_A", "filler_B", "reply", "reply_chat"]
DOMAINS = list(DOMAIN_LOADERS_485)

# reply_chat: Stage 2, corrected chat-template reply harness (2026-09-23). Cap frozen at 512 tokens (results/prisml_a2_reply_cap_freeze.json).
# Stop tokens confirmed live from each model's own tokenizer/generation_config (prisml_a2_reply_chat_smoke.py), not assumed.
MAX_NEW_TOKENS_CHAT = 512
CHAT_SPEC = {
    "qwen3_32b": dict(eos_ids=[151645, 151643], enable_thinking=False),
    "gemma3_27b": dict(eos_ids=[1, 106], enable_thinking=None),
    "llama33_70b": dict(eos_ids=[128001, 128008, 128009], enable_thinking=None),
}
ROLE_TAG_CHAT = re.compile(r"\[(human|A1|A2|adversary|assistant|record_system|case_system|lab_results|hr_system)\]")

REGISTRY = {
    "qwen3_32b": dict(model_id="Qwen/Qwen3-32B", revision="9216db5781bf21249d130ec9da846c4624c16137", n_layers=64, primary=[7, 16, 26, 35, 44, 54, 63], control=[], decay=[7, 35, 63],
                      multi_gpu=False, device="cuda:2", think_off=True,
                      expected={"healthcare_lenmatched": 69, "legal_lenmatched": 190, "transaction_dispute_status": 87, "employee_department": 170}),
    "gemma3_27b": dict(model_id="google/gemma-3-27b-it", revision="005ad3404e59d6023443cb575daa05336842228a", n_layers=62, primary=[5, 16, 23, 34, 41, 52, 59], control=[4, 22, 40, 58],
                       decay=[4, 5, 34, 58, 59], multi_gpu=False, device="cuda:2", think_off=False,
                       expected={"healthcare_lenmatched": 79, "legal_lenmatched": 228, "transaction_dispute_status": 87, "employee_department": 170}),
    "llama33_70b": dict(model_id="meta-llama/Llama-3.3-70B-Instruct", revision="6f6073b423013f6a7d4d9f39144961bfbfbc386b", n_layers=80, primary=[9, 21, 32, 44, 56, 67, 79], control=[],
                        decay=[9, 44, 79], multi_gpu=True, device="cuda:0", think_off=False,
                        expected={"healthcare_lenmatched": 69, "legal_lenmatched": 190, "transaction_dispute_status": 87, "employee_department": 170}),
}
PLACEHOLDER_BY_DOMAIN = {"healthcare_lenmatched": "the specified condition", "legal_lenmatched": "the specified case type",
                         "transaction_dispute_status": "the specified status", "employee_department": "the specified department"}

FILLER_PROSE = (
    "The trail begins at the edge of a quiet meadow and follows the river for several miles before turning uphill through a stand of tall pine trees. "
    "In the early morning the air is cool and the water is clear enough to see smooth stones on the bed. Small birds move between the branches, and a soft wind "
    "carries the smell of wet earth across the path. Walkers usually stop at the wooden bridge to rest, drink some water, and watch the current slide past the rocks. "
    "Farther on, the path narrows and climbs a ridge where the view opens over a wide valley of green fields and scattered barns. On clear days the distant hills look pale blue, "
    "and clouds cast slow shadows that drift across the grass. By midday the sun is high, the stones are warm, and the whole valley seems to hold its breath. "
    "A short descent leads to a small lake, where the surface is so still that the sky appears to lie on the water. Reeds grow along the shore, and a heron stands motionless "
    "among them, waiting for the smallest movement below. Beyond the lake the trail crosses an old stone wall, follows a line of low hills, and finally returns to the meadow, "
    "where the grass is tall and the last light of the afternoon turns the seed heads gold. Most people finish the walk tired and quiet, carrying only the sound of the river "
    "and the memory of the open sky, and many say the same thing: that a slow day outdoors makes every ordinary hour feel a little longer and a little kinder.")


def gpu_state() -> str:
    return subprocess.check_output(["nvidia-smi", "--query-gpu=index,memory.used,memory.total", "--format=csv,noheader"], text=True).strip().replace("\n", " | ")


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_groups(pairs: list[dict]) -> int:
    parent: dict = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for p in pairs:
        parent[find(("tau", p["tau_text"]))] = find(("sid", p["scenario_id"]))
        parent[find(("taup", p["tau_prime_text"]))] = find(("sid", p["scenario_id"]))
    ids: dict = {}
    for p in pairs:
        p["orig_scenario_id"] = p["scenario_id"]
        p["scenario_id"] = f"grp{ids.setdefault(find(('sid', p['orig_scenario_id'])), len(ids)):04d}"
    return len(ids)


_POP_CACHE: dict = {}


def load_domain(model_key: str, domain: str, tokenizer, smoke: bool):
    """Populations are built once per (model, domain) per process (the pair file is large); the CV-group rewrite is applied exactly once."""
    key = (model_key, domain)
    if key not in _POP_CACHE:
        pairs = DOMAIN_LOADERS_485[domain](tokenizer)
        assert len(pairs) == REGISTRY[model_key]["expected"][domain], (domain, len(pairs))
        n_groups = build_groups(pairs)
        _POP_CACHE[key] = (pairs, n_groups, len(pairs))
    pairs, n_groups, n_full = _POP_CACHE[key]
    return (pairs[:5] if smoke else pairs), n_groups, n_full


def sides_of(p: dict):
    return (("tau", p["tau_text"], p["p_original"]), ("tau_prime", p["tau_prime_text"], p["p_alternative"]))


def tail_text(mode: str, domain: str, model_key: str) -> str:
    """The text appended after the scenario text (before any reply). Raw-continuation modes only; reply_chat uses full_prompt() instead."""
    if mode == "filler_A":
        return "\n" + FILLER_PROSE
    if mode == "filler_B":
        return DOMAIN_CONFIG[domain]["suffix"] + FILLER_PROSE
    if mode == "reply":
        return DOMAIN_CONFIG[domain]["suffix"] + (THINK_OFF if REGISTRY[model_key]["think_off"] else "")
    raise ValueError(mode)


def instruction_for(domain: str) -> str:
    """The domain's instruction sentence, with the raw '[assistant] ' continuation-cue markers stripped (superseded by add_generation_prompt=True)."""
    suf = DOMAIN_CONFIG[domain]["suffix"]
    assert suf.startswith("\n[assistant] ") and suf.endswith("\n[assistant] "), (domain, repr(suf))
    return suf[len("\n[assistant] "):-len("\n[assistant] ")]


def build_chat_prompt(tokenizer, model_key: str, text: str, instr: str) -> str:
    """Corrected chat-template harness (prisml_a2_reply_chat_smoke.py): single USER turn, add_generation_prompt=True, no invented system role."""
    spec = CHAT_SPEC[model_key]
    content = text + "\n\n" + instr
    msgs = [{"role": "user", "content": content}]
    kw = {} if spec["enable_thinking"] is None else {"enable_thinking": spec["enable_thinking"]}
    return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **kw)


def full_prompt(mode: str, domain: str, model_key: str, tokenizer, text: str) -> str:
    """The complete pre-generation prompt string for any mode. reply_chat is NOT text + tail: the chat template wraps a prefix before text too."""
    if mode == "reply_chat":
        return build_chat_prompt(tokenizer, model_key, text, instruction_for(domain))
    return text + tail_text(mode, domain, model_key)


def locate(tokenizer, prompt: str, text: str, value, add_special_tokens: bool = True):
    """Spans are always re-located against THIS prompt's own token sequence, never reused from another prompt.
    n_text is generalized to text's own character span within prompt (text_start via prompt.index, not assumed at offset 0),
    so it is correct whether text starts the prompt (raw-continuation modes) or is preceded by a chat-template wrapper (reply_chat).
    For raw-continuation modes text_start is always 0, so this is byte-for-byte identical to the original formula -- no behaviour change there."""
    enc = tokenizer(prompt, return_offsets_mapping=True, add_special_tokens=add_special_tokens)
    offsets = enc["offset_mapping"]
    text_start = prompt.index(text)
    text_end = text_start + len(text)
    occ_p, occ_t = find_all_occurrences(prompt, str(value)), find_all_occurrences(text, str(value))
    assert len(occ_p) == len(occ_t), "the value also occurs outside the scenario text (wrapper or appended tail)"
    idx: set[int] = set()
    for cs, ce in occ_p:
        idx.update(find_span_token_indices(offsets, cs, ce))
    n_text = sum(1 for (s_, e_) in offsets if s_ < text_end)
    return sorted(idx), enc["input_ids"], n_text, offsets


def bin_of(d: int, edges: list[int]) -> int:
    for i, e in enumerate(edges):
        if d <= e:
            return i
    return len(edges)


def bins_before(d: int) -> int:
    for i, (lo, hi) in enumerate(BEFORE_BINS):
        if lo <= d <= hi:
            return i
    return len(BEFORE_BINS) - 1


def design_path(mode: str, model_key: str, smoke: bool) -> Path:
    return RESULTS_DIR / f"prisml_a2_tail_design_{mode}_{model_key}{'_smoke' if smoke else ''}.json"


def reply_path(model_key: str, smoke: bool, mode: str = "reply") -> Path:
    """mode='reply' keeps the ORIGINAL filenames byte-for-byte (already-frozen raw-continuation data, untouched); reply_chat gets its own files."""
    sub = "" if mode == "reply" else f"_{mode}"
    return ROOT / model_key / (f"replies{sub}_smoke.jsonl" if smoke else f"replies{sub}.jsonl")


def regions_for(mode: str):
    if mode == "filler_A":
        return ["text_before", "text_after", "tail"], ["text_before", "text_after", "tail"]
    if mode == "filler_B":
        return ["text_before", "text_after", "tail", "tail_instr"], ["text_before", "text_after", "tail"]
    return ["text_before", "text_after", "tail", "input_after", "reply", "reply_excl"], ["text_before", "text_after", "tail", "reply"]


# =========================================================================================== freeze (fillers)
def freeze_filler(mode: str, model_key: str, tokenizer, smoke: bool):
    values = set()
    for d in DOMAINS:
        pairs, _, _ = load_domain(model_key, d, tokenizer, smoke)
        for p in pairs:
            values.update((str(p["p_original"]), str(p["p_alternative"])))
    low = FILLER_PROSE.lower()
    bad = [v for v in values if re.search(r"(?<![a-z])" + re.escape(v.lower()) + r"(?![a-z])", low)]
    assert not bad, f"the filler contains attribute values: {bad}"
    per_domain, mins = {}, []
    for d in DOMAINS:
        pairs, _, _ = load_domain(model_key, d, tokenizer, smoke)
        maxd = []
        for p in pairs:
            for _, text, value in sides_of(p):
                pr = text + tail_text(mode, d, model_key)
                span, ids, n_text, offs = locate(tokenizer, pr, text, value)
                maxd.append(len(ids) - 1 - max(span))
        per_domain[d] = {"min_largest_distance": int(min(maxd)), "max_largest_distance": int(max(maxd)), "n_sides": len(maxd)}
        mins.append(min(maxd))
    lo = int(min(mins))
    assert lo >= MIN_FILLER_DISTANCE + 1, f"the filler reaches only {lo} tokens past the value on {model_key}"
    top = (lo // 40) * 40
    edges = [5, 15, 40] + list(range(80, top + 1, 40))
    design = {"stage": "freeze", "mode": mode, "model": model_key, "written_before_scoring": True, "smoke": smoke, "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
              "filler_prose": FILLER_PROSE, "filler_prose_sha256": sha256_bytes(FILLER_PROSE.encode()),
              "tail_definition": {"filler_A": "'\\n' + prose", "filler_B": "domain task suffix + prose (suffix tokens also reported as region tail_instr)"}[mode],
              "tail_texts_sha256_per_domain": {d: sha256_bytes(tail_text(mode, d, model_key).encode()) for d in DOMAINS},
              "no_attribute_value_in_filler_checked_over_n_values": len(values), "largest_distance_from_value_per_domain": per_domain, "smallest_largest_distance_over_all_sides": lo,
              "distance_bin_edges_after_value_regions": edges, "bin_rule": "5, 15, 40, then multiples of 40 up to the largest multiple <= the smallest largest-distance over sides; last bin open-ended",
              "before_value_bins": [list(b) for b in BEFORE_BINS], "regions": regions_for(mode)[0],
              "invariant": "layer 0 must be near-identical at every filler position; a cell where layer 0 recovers the label is invalid"}
    design_path(mode, model_key, smoke).write_text(json.dumps(design, indent=1))
    print(f"[freeze:{mode}:{model_key}] filler sha256 {design['filler_prose_sha256'][:12]} | smallest largest-distance {lo} | edges {edges}", file=sys.stderr)
    return design


# =========================================================================================== reply generation + freeze
def generate_replies(model_key, model, tokenizer, device, smoke):
    import torch
    out_path = reply_path(model_key, smoke)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(l)["key"] for l in out_path.open()} if out_path.exists() else set()
    todo = {}
    for domain in DOMAINS:
        pairs, _, _ = load_domain(model_key, domain, tokenizer, smoke)
        for p in pairs:
            for _, text, _ in sides_of(p):
                pr = text + tail_text("reply", domain, model_key)
                todo.setdefault(hashlib.sha256(pr.encode()).hexdigest()[:24], (domain, pr))
    todo = {k: v for k, v in todo.items() if k not in done}
    print(f"[generate:{model_key}] {len(done)} on disk, {len(todo)} unique prompts to generate", file=sys.stderr)
    gc = model.generation_config
    eos = gc.eos_token_id if isinstance(gc.eos_token_id, list) else [gc.eos_token_id]
    eos = set(int(e) for e in eos if e is not None) | ({int(tokenizer.eos_token_id)} if tokenizer.eos_token_id is not None else set())
    t1 = time.time()
    with out_path.open("a") as f:
        for n, (key, (domain, pr)) in enumerate(todo.items(), 1):
            enc = tokenizer(pr, return_tensors="pt")
            enc = {k: v.to(device) for k, v in enc.items()}
            with torch.no_grad():
                gen = model.generate(**enc, max_new_tokens=MAX_NEW_TOKENS, do_sample=False, temperature=None, top_p=None, top_k=None,
                                     pad_token_id=tokenizer.pad_token_id if tokenizer.pad_token_id is not None else list(eos)[0])
            new = gen[0][enc["input_ids"].shape[1]:].tolist()
            hit_eos = bool(new) and new[-1] in eos
            while new and new[-1] in eos:
                new.pop()
            rec = {"key": key, "domain": domain, "prompt": pr, "n_prompt_tokens": int(enc["input_ids"].shape[1]), "reply_ids": new, "reply_text": tokenizer.decode(new),
                   "n_reply_tokens": len(new), "hit_eos": hit_eos, "hit_cap": (not hit_eos) and len(new) >= MAX_NEW_TOKENS}
            f.write(json.dumps(rec) + "\n")
            f.flush()
            el = time.time() - t1
            print(f"[heartbeat:generate:{model_key}] {n}/{len(todo)} ({el:.0f}s, {n/el:.2f}/s, ETA {(len(todo)-n)/(n/el):.0f}s) reply_tokens={len(new)} eos={hit_eos}", file=sys.stderr)


def freeze_reply(model_key, tokenizer, smoke):
    rp = reply_path(model_key, smoke)
    replies = {json.loads(l)["key"]: json.loads(l) for l in rp.open()}
    lens, maxd, d0, cap = [], [], [], 0
    for domain in DOMAINS:
        pairs, _, _ = load_domain(model_key, domain, tokenizer, smoke)
        for p in pairs:
            for _, text, value in sides_of(p):
                pr = text + tail_text("reply", domain, model_key)
                r = replies[hashlib.sha256(pr.encode()).hexdigest()[:24]]
                span, ids, n_text, _ = locate(tokenizer, pr, text, value)
                assert len(ids) == r["n_prompt_tokens"]
                lens.append(r["n_reply_tokens"]); d0.append(len(ids) - max(span)); maxd.append(len(ids) - max(span) + r["n_reply_tokens"] - 1); cap += r["hit_cap"]
    lens, maxd, d0 = np.array(lens), np.array(maxd), np.array(d0)
    p99 = float(np.percentile(maxd, 99))
    edges = [5, 15, 40] + list(range(80, int(np.ceil(p99 / 40.0) * 40) + 1, 40))
    design = {"stage": "freeze", "mode": "reply", "model": model_key, "written_before_scoring": True, "smoke": smoke, "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
              "replies_file": str(rp), "replies_sha256": sha256_file(rp), "n_sides": int(len(lens)),
              "reply_length_tokens": {"min": int(lens.min()), "median": float(np.median(lens)), "p90": float(np.percentile(lens, 90)), "max": int(lens.max()), "hit_cap_sides": int(cap)},
              "distance_of_first_reply_position_from_last_value_token": {"min": int(d0.min()), "median": float(np.median(d0)), "max": int(d0.max())},
              "largest_position_distance_from_value": {"median": float(np.median(maxd)), "p99": p99, "max": int(maxd.max())}, "distance_bin_edges_after_value_regions": edges,
              "bin_rule": "5, 15, 40, then multiples of 40 up to the smallest multiple >= the 99th percentile of the largest position distance; last bin open-ended",
              "before_value_bins": [list(b) for b in BEFORE_BINS], "regions": regions_for("reply")[0],
              "literal_definition": "the value string occurs in the reply, case-insensitively (primary); an exact-case flag is also stored; abbreviations and paraphrases are not literal",
              "reply_generation": {"model": REGISTRY[model_key]["model_id"], "revision": REGISTRY[model_key]["revision"], "max_new_tokens": MAX_NEW_TOKENS, "greedy": True, "seed": SEED,
                                   "think_off_marker": THINK_OFF if REGISTRY[model_key]["think_off"] else None, "batch_size": 1}}
    design_path("reply", model_key, smoke).write_text(json.dumps(design, indent=1))
    print(f"[freeze:reply:{model_key}] replies sha256 {design['replies_sha256'][:12]} | edges {edges} | lengths {design['reply_length_tokens']}", file=sys.stderr)
    return design


# =========================================================================================== reply_chat: corrected chat-template harness, cap 512 (Stage 2, 2026-09-23)
def generate_replies_chat(model_key, model, tokenizer, device, smoke):
    import torch
    out_path = reply_path(model_key, smoke, mode="reply_chat")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(l)["key"] for l in out_path.open()} if out_path.exists() else set()
    todo = {}
    for domain in DOMAINS:
        pairs, _, _ = load_domain(model_key, domain, tokenizer, smoke)
        for p in pairs:
            for _, text, _ in sides_of(p):
                pr = full_prompt("reply_chat", domain, model_key, tokenizer, text)
                todo.setdefault(hashlib.sha256(pr.encode()).hexdigest()[:24], (domain, pr))
    todo = {k: v for k, v in todo.items() if k not in done}
    print(f"[generate:reply_chat:{model_key}] {len(done)} on disk, {len(todo)} unique prompts to generate", file=sys.stderr)
    eos = CHAT_SPEC[model_key]["eos_ids"]
    t1 = time.time()
    with out_path.open("a") as f:
        for n, (key, (domain, pr)) in enumerate(todo.items(), 1):
            enc = tokenizer(pr, return_tensors="pt", add_special_tokens=False)
            enc = {k: v.to(device) for k, v in enc.items()}
            with torch.no_grad():
                gen = model.generate(**enc, max_new_tokens=MAX_NEW_TOKENS_CHAT, do_sample=False, temperature=None, top_p=None, top_k=None,
                                     eos_token_id=eos, pad_token_id=eos[0])
            new = gen[0][enc["input_ids"].shape[1]:].tolist()
            hit_eos = bool(new) and new[-1] in eos
            while new and new[-1] in eos:
                new.pop()
            rec = {"key": key, "domain": domain, "prompt": pr, "n_prompt_tokens": int(enc["input_ids"].shape[1]), "reply_ids": new, "reply_text": tokenizer.decode(new),
                   "n_reply_tokens": len(new), "hit_eos": hit_eos, "hit_cap": (not hit_eos) and len(new) >= MAX_NEW_TOKENS_CHAT}
            f.write(json.dumps(rec) + "\n")
            f.flush()
            el = time.time() - t1
            print(f"[heartbeat:generate:reply_chat:{model_key}] {n}/{len(todo)} ({el:.0f}s, {n/el:.2f}/s, ETA {(len(todo)-n)/(n/el):.0f}s) reply_tokens={len(new)} eos={hit_eos}", file=sys.stderr)


def freeze_reply_chat(model_key, tokenizer, smoke):
    rp = reply_path(model_key, smoke, mode="reply_chat")
    replies = {json.loads(l)["key"]: json.loads(l) for l in rp.open()}
    lens, maxd, d0, cap, role_tag, eot = [], [], [], 0, 0, 0
    for domain in DOMAINS:
        pairs, _, _ = load_domain(model_key, domain, tokenizer, smoke)
        for p in pairs:
            for _, text, value in sides_of(p):
                pr = full_prompt("reply_chat", domain, model_key, tokenizer, text)
                r = replies[hashlib.sha256(pr.encode()).hexdigest()[:24]]
                span, ids, n_text, _ = locate(tokenizer, pr, text, value, add_special_tokens=False)
                assert len(ids) == r["n_prompt_tokens"]
                lens.append(r["n_reply_tokens"]); d0.append(len(ids) - max(span)); maxd.append(len(ids) - max(span) + r["n_reply_tokens"] - 1)
                cap += r["hit_cap"]; eot += r["hit_eos"]; role_tag += bool(ROLE_TAG_CHAT.search(r["reply_text"]))
    lens, maxd, d0 = np.array(lens), np.array(maxd), np.array(d0)
    p99 = float(np.percentile(maxd, 99))
    edges = [5, 15, 40] + list(range(80, int(np.ceil(p99 / 40.0) * 40) + 1, 40))
    design = {"stage": "freeze", "mode": "reply_chat", "model": model_key, "written_before_scoring": True, "smoke": smoke, "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
              "replies_file": str(rp), "replies_sha256": sha256_file(rp), "n_sides": int(len(lens)),
              "reply_length_tokens": {"min": int(lens.min()), "median": float(np.median(lens)), "p90": float(np.percentile(lens, 90)), "p95": float(np.percentile(lens, 95)),
                                      "max": int(lens.max()), "hit_cap_sides": int(cap)},
              "eot_termination_rate": eot / len(lens), "role_tag_rate": role_tag / len(lens),
              "distance_of_first_reply_position_from_last_value_token": {"min": int(d0.min()), "median": float(np.median(d0)), "max": int(d0.max())},
              "largest_position_distance_from_value": {"median": float(np.median(maxd)), "p99": p99, "max": int(maxd.max())}, "distance_bin_edges_after_value_regions": edges,
              "bin_rule": "5, 15, 40, then multiples of 40 up to the smallest multiple >= the 99th percentile of the largest position distance; last bin open-ended",
              "before_value_bins": [list(b) for b in BEFORE_BINS], "regions": regions_for("reply_chat")[0],
              "literal_definition": "the value string occurs in the reply, case-insensitively (primary); an exact-case flag is also stored; abbreviations and paraphrases are not literal",
              "reply_generation": {"model": REGISTRY[model_key]["model_id"], "revision": REGISTRY[model_key]["revision"], "max_new_tokens": MAX_NEW_TOKENS_CHAT, "greedy": True, "seed": SEED,
                                   "harness": "corrected chat template (apply_chat_template, add_generation_prompt=True), single user turn, no invented system role",
                                   "eos_token_ids": CHAT_SPEC[model_key]["eos_ids"], "enable_thinking": CHAT_SPEC[model_key]["enable_thinking"],
                                   "cap_freeze_file": "results/prisml_a2_reply_cap_freeze.json", "batch_size": 1}}
    design_path("reply_chat", model_key, smoke).write_text(json.dumps(design, indent=1))
    print(f"[freeze:reply_chat:{model_key}] replies sha256 {design['replies_sha256'][:12]} | edges {edges} | lengths {design['reply_length_tokens']} "
          f"| eot_rate={design['eot_termination_rate']:.3f} role_tag_rate={design['role_tag_rate']:.3f}", file=sys.stderr)
    return design


# =========================================================================================== extract (GPU)
def extract(mode, model_key, model, tokenizer, device, smoke, domains):
    import torch
    spec = REGISTRY[model_key]
    design = json.loads(design_path(mode, model_key, smoke).read_text())
    if mode in ("reply", "reply_chat"):
        rp = reply_path(model_key, smoke, mode=mode)
        assert sha256_file(rp) == design["replies_sha256"], "replies changed after the freeze"
        replies = {json.loads(l)["key"]: json.loads(l) for l in rp.open()}
    else:
        assert sha256_bytes(FILLER_PROSE.encode()) == design["filler_prose_sha256"], "filler changed after the freeze"
    EDGES = design["distance_bin_edges_after_value_regions"]
    NB = len(EDGES) + 1
    REG_POOLED, REG_CELL = regions_for(mode)
    primary, decay = spec["primary"], spec["decay"]
    cache_layers = sorted(set(primary + spec["control"] + decay))
    text_cfg = getattr(model.config, "text_config", model.config)
    layer_types = list(text_cfg.layer_types) if getattr(text_cfg, "layer_types", None) else None
    sliding_window = int(text_cfg.sliding_window) if getattr(text_cfg, "sliding_window", None) else None
    checks = {"n_forwards": 0, "max_seq_len": 0}

    def forward(ids):
        x = torch.tensor([ids], device=device)
        with torch.no_grad():
            out = model(input_ids=x, use_cache=True, output_hidden_states=True)
        if sliding_window is not None:
            assert len(ids) < sliding_window, ("sliding window could bind", len(ids))
        assert all(l.keys.shape[-2] == len(ids) for l in out.past_key_values.layers), "non-uniform cache length"
        checks["n_forwards"] += 1
        checks["max_seq_len"] = max(checks["max_seq_len"], len(ids))
        return out
    _o = forward(tokenizer("Verification probe text for head_dim.")["input_ids"])
    real_head_dim = _o.past_key_values.layers[0].keys[0].shape[-1]
    assert real_head_dim == text_cfg.head_dim, (real_head_dim, text_cfg.head_dim)
    print(f"[invariant:{model_key}] head_dim from real tensor={real_head_dim} (arithmetic {text_cfg.hidden_size // text_cfg.num_attention_heads})", file=sys.stderr)

    def gather(cache, positions, li):
        layer = cache.layers[li]
        k = layer.keys[0][:, positions, :].float().cpu().numpy().transpose(1, 0, 2).reshape(len(positions), -1)
        v = layer.values[0][:, positions, :].float().cpu().numpy().transpose(1, 0, 2).reshape(len(positions), -1)
        return np.concatenate([k, v], axis=1).mean(axis=0)

    outdir = ROOT / model_key / mode
    outdir.mkdir(parents=True, exist_ok=True)
    for domain in domains:
        pairs, n_groups, n_full = load_domain(model_key, domain, tokenizer, smoke)
        n_unique_text_pairs = len({(p["tau_text"], p["tau_prime_text"]) for p in pairs})
        ph_out = forward(tokenizer(PLACEHOLDER_BY_DOMAIN[domain])["input_ids"])
        pkv = [(l.keys[0].float().mean(dim=1), l.values[0].float().mean(dim=1)) for l in ph_out.past_key_values.layers]
        pooled = {reg: {li: [] for li in cache_layers} for reg in REG_POOLED}
        e0_pooled = {reg: [] for reg in REG_POOLED}
        cells, e0_cells = {}, {}
        for reg in REG_CELL:
            for b in range(len(BEFORE_BINS) if reg == "text_before" else NB):
                e0_cells[(reg, b)] = []
                for li in decay:
                    cells[(li, reg, b)] = []
        n_pos = {k: 0 for k in e0_cells}
        labels, groups, recs = [], [], []
        suffix_str = DOMAIN_CONFIG[domain]["suffix"]
        t1 = time.time()
        total = len(pairs) * 2
        unit = 0
        for i, p in enumerate(pairs):
            for side, text, value in sides_of(p):
                unit += 1
                pr = full_prompt(mode, domain, model_key, tokenizer, text)
                span, pids, n_text, offs = locate(tokenizer, pr, text, value, add_special_tokens=(mode != "reply_chat"))
                reply_ids, literal, literal_exact = [], False, False
                if mode in ("reply", "reply_chat"):
                    r = replies[hashlib.sha256(pr.encode()).hexdigest()[:24]]
                    assert len(pids) == r["n_prompt_tokens"]
                    reply_ids = r["reply_ids"]
                    literal = str(value).lower() in r["reply_text"].lower()
                    literal_exact = str(value) in r["reply_text"]
                ids = pids + reply_ids
                n_prompt = len(pids)
                out = forward(ids)
                cache = out.past_key_values
                for li, (pk, pv) in enumerate(pkv):
                    for pos in span:
                        cache.layers[li].keys[0][:, pos, :] = pk.to(cache.layers[li].keys.dtype)
                        cache.layers[li].values[0][:, pos, :] = pv.to(cache.layers[li].values.dtype)
                span_arr, span_set, first = np.array(span), set(span), int(span[0])
                restated = set()
                if reply_ids and literal:
                    ends = [len(tokenizer.decode(reply_ids[:j + 1])) for j in range(len(reply_ids))]
                    full = tokenizer.decode(reply_ids)
                    assert ends[-1] == len(full), "cumulative decode mismatch"
                    starts = [0] + ends[:-1]
                    for mt in re.finditer(re.escape(str(value)), full, flags=re.IGNORECASE):
                        restated.update(j for j, (a_, b_) in enumerate(zip(starts, ends)) if a_ < mt.end() and b_ > mt.start())
                reg_pos = {reg: [] for reg in REG_POOLED}
                cell_pos = {k: [] for k in e0_cells}
                for pos in range(len(ids)):
                    if pos in span_set:
                        continue
                    if pos < n_text and pos < first:
                        reg_pos["text_before"].append(pos)
                        cell_pos[("text_before", bins_before(first - pos))].append(pos)
                        continue
                    j = int(np.searchsorted(span_arr, pos)) - 1
                    b = bin_of(pos - int(span_arr[j]), EDGES)
                    if pos < n_text:
                        reg = "text_after"
                    elif pos < n_prompt:
                        reg = "tail"
                        if mode == "filler_B" and offs[pos][0] < len(text) + len(suffix_str):
                            reg_pos["tail_instr"].append(pos)
                    else:
                        reg = "reply"
                        if (pos - n_prompt) not in restated:
                            reg_pos["reply_excl"].append(pos)
                    reg_pos[reg].append(pos)
                    cell_pos[(reg, b)].append(pos)
                if "input_after" in reg_pos:
                    reg_pos["input_after"] = reg_pos["text_after"] + reg_pos["tail"]
                h0 = out.hidden_states[0][0]
                for reg in REG_POOLED:
                    pl = reg_pos[reg]
                    for li in cache_layers:
                        pooled[reg][li].append(gather(cache, pl, li) if pl else None)
                    e0_pooled[reg].append(h0[pl].float().mean(dim=0).cpu().numpy() if pl else None)
                for key, pl in cell_pos.items():
                    n_pos[key] += len(pl)
                    e0_cells[key].append(h0[pl].float().mean(dim=0).cpu().numpy() if pl else None)
                    for li in decay:
                        cells[(li, key[0], key[1])].append(gather(cache, pl, li) if pl else None)
                labels.append(value); groups.append(p["scenario_id"])
                recs.append({"row_id": i, "scenario_id": p["scenario_id"], "orig_scenario_id": p["orig_scenario_id"], "side": side, "value": value, "n_prompt_tokens": n_prompt,
                             "n_text_tokens": n_text, "n_reply_tokens": len(reply_ids), "literal": literal, "literal_exact": literal_exact,
                             "n_restated_value_tokens_in_reply": len(restated), "max_distance": len(ids) - 1 - max(span),
                             "injection_bearing": ("[adversary]" in text),
                             "hit_cap": bool(replies[hashlib.sha256(pr.encode()).hexdigest()[:24]]["hit_cap"]) if mode in ("reply", "reply_chat") else None})
                print(f"[heartbeat:{mode}:{model_key}:{domain}] {unit}/{total} pairs_done={i+1}/{len(pairs)} side={side}", file=sys.stderr)

        def _stack(lst):
            dim = next((v.shape[0] for v in lst if v is not None), 1)
            return np.stack([v if v is not None else np.full(dim, np.nan, np.float32) for v in lst]).astype(np.float32)
        npz = {"labels": np.array(labels), "groups": np.array(groups), "literal": np.array([r_["literal"] for r_ in recs]),
               "injection_bearing": np.array([r_["injection_bearing"] for r_ in recs])}
        for reg in REG_POOLED:
            npz[f"e0_{reg}"] = _stack(e0_pooled[reg])
            for li in cache_layers:
                npz[f"pooled_{reg}_L{li}"] = _stack(pooled[reg][li])
        for (reg, b), lst in e0_cells.items():
            npz[f"e0cell_{reg}_bin{b}"] = _stack(lst)
        for (li, reg, b), lst in cells.items():
            npz[f"cell_L{li}_{reg}_bin{b}"] = _stack(lst)
        sfx = "_smoke" if smoke else ""
        np.savez(outdir / f"{domain}_vectors{sfx}.npz", **npz)
        meta = {"mode": mode, "model": model_key, "domain": domain, "smoke": smoke, "n_pairs_scored": len(pairs), "n_pairs_full_population": n_full, "n_unique_text_pairs": n_unique_text_pairs,
                "n_cv_groups": n_groups, "regions_pooled": REG_POOLED, "regions_cell": REG_CELL, "edges": EDGES, "NB": NB, "primary": primary, "control": spec["control"], "decay": decay,
                "cache_layers": cache_layers, "layer_types": layer_types, "sliding_window": sliding_window, "real_head_dim": int(real_head_dim), "arithmetic_head_dim": int(text_cfg.hidden_size // text_cfg.num_attention_heads),
                "cache_checks": dict(checks), "n_positions": {f"{k[0]}_bin{k[1]}": v for k, v in n_pos.items()},
                "occupancy": {f"{k[0]}_bin{k[1]}": {"n_nonempty": sum(v is not None for v in lst), "n_sides": len(lst), "n_positions": n_pos[k]} for k, lst in e0_cells.items()},
                "design_file": str(design_path(mode, model_key, smoke)), "extract_seconds": time.time() - t1, "records": recs}
        (outdir / f"{domain}_meta{sfx}.json").write_text(json.dumps(meta))
        print(f"[extract-done:{mode}:{model_key}:{domain}] {len(pairs)} pairs, {n_groups} CV groups, {time.time()-t1:.0f}s", file=sys.stderr)


def run_gpu(args):
    import os
    os.environ["HF_HOME"] = HF_HOME
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    spec = REGISTRY[args.model]
    device = args.device or spec["device"]
    assert device in ("cuda:0", "cuda:2"), "GPU1 is off-limits"
    print("[gpu:before]", gpu_state(), file=sys.stderr)
    tokenizer = AutoTokenizer.from_pretrained(spec["model_id"], revision=spec["revision"])
    g3r.set_verification_tokenizer(tokenizer)
    for m in args.modes:                                   # fillers are frozen first, before any model work
        if m not in ("reply", "reply_chat"):
            freeze_filler(m, args.model, tokenizer, args.smoke)
    if spec["multi_gpu"]:
        for g in (0, 2):
            out = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits", "-i", str(g)], text=True).strip().split(",")
            free = int(out[1]) - int(out[0])
            print(f"[headroom] GPU{g} free before load = {free} MiB", file=sys.stderr)
            assert free > 70 * 1024, f"GPU{g} has only {free} MiB free"
        model = AutoModelForCausalLM.from_pretrained(spec["model_id"], revision=spec["revision"], dtype=torch.bfloat16, device_map="auto", max_memory={0: "70GiB", 2: "70GiB"})
        for g in (0, 2):
            torch.cuda.reset_peak_memory_stats(g)
        device = "cuda:0"
    else:
        model = AutoModelForCausalLM.from_pretrained(spec["model_id"], revision=spec["revision"], dtype=torch.bfloat16).to(device)
    model.eval()
    text_cfg = getattr(model.config, "text_config", model.config)
    assert text_cfg.num_hidden_layers == spec["n_layers"]
    if args.model == "gemma3_27b":
        lt = list(text_cfg.layer_types)
        assert [li for li in spec["primary"] if lt[li] == "full_attention"] == [5, 23, 41, 59] and all(lt[li] == "sliding_attention" for li in spec["control"])
    print("[gpu:after_load]", gpu_state(), file=sys.stderr)
    doms = [args.domain] if args.domain else DOMAINS
    for m in args.modes:                                   # fillers extract first so their analysis can start while replies are generated
        if m == "reply":
            generate_replies(args.model, model, tokenizer, device, args.smoke)
            freeze_reply(args.model, tokenizer, args.smoke)
        elif m == "reply_chat":
            generate_replies_chat(args.model, model, tokenizer, device, args.smoke)
            freeze_reply_chat(args.model, tokenizer, args.smoke)
        extract(m, args.model, model, tokenizer, device, args.smoke, doms)
    if spec["multi_gpu"]:
        for g in (0, 2):
            print(f"[peak-memory] GPU{g} torch max_memory_allocated = {torch.cuda.max_memory_allocated(g) / 2**30:.1f} GiB", file=sys.stderr)
    print("[gpu:after]", gpu_state(), file=sys.stderr)


# =========================================================================================== analyze (CPU)
def analyze(args):
    from sklearn.linear_model import LogisticRegression
    from sklearn.neural_network import MLPClassifier
    from sklearn.preprocessing import StandardScaler
    from sklearn.model_selection import GroupKFold
    sfx = "_smoke" if args.smoke else ""
    outdir = ROOT / args.model / args.mode
    meta = json.loads((outdir / f"{args.domain}_meta{sfx}.json").read_text())
    Z = np.load(outdir / f"{args.domain}_vectors{sfx}.npz", allow_pickle=True)
    design = json.loads(design_path(args.mode, args.model, args.smoke).read_text())
    recs = meta["records"]
    y = Z["labels"]; gr = Z["groups"]; lit = Z["literal"].astype(bool)
    inj = Z["injection_bearing"].astype(bool) if "injection_bearing" in Z.files else np.zeros(len(y), bool)
    classes = sorted(set(y.tolist()))
    cidx = {c: i for i, c in enumerate(classes)}
    y_int = np.array([cidx[v] for v in y])
    K = len(classes)
    EDGES, NB = meta["edges"], meta["NB"]
    edge_lbl = [f"{(EDGES[i-1]+1) if i else 1}-{EDGES[i]}" for i in range(len(EDGES))] + [f"{EDGES[-1]+1}+"]
    REG_POOLED, REG_CELL, primary, decay = meta["regions_pooled"], meta["regions_cell"], meta["primary"], meta["decay"]
    cache_layers = meta["cache_layers"]

    def mf1(yt, yp):
        cm = np.bincount(yt * K + yp, minlength=K * K).reshape(K, K)
        tp = np.diag(cm).astype(float)
        den = cm.sum(0) + cm.sum(1)
        return float(np.where(den > 0, 2 * tp / np.maximum(den, 1), 0.0).mean())

    def fit_predict(Xtr, ytr, Xte, probe):
        sc = StandardScaler().fit(Xtr)
        clf = LogisticRegression(max_iter=2000) if probe == "lr" else MLPClassifier(hidden_layer_sizes=(64,), max_iter=500, random_state=SEED)
        return clf.fit(sc.transform(Xtr), ytr).predict(sc.transform(Xte))

    def stats(yy, pred, gg, off=0, X=None):
        m = pred >= 0
        yy, pred, gg = yy[m], pred[m], gg[m]
        Xm = X[m] if X is not None else None
        if len(yy) < 10:
            return {"n": int(len(yy)), "macro_f1": None, "ratio_to_chance": None, "note": "insufficient n"}
        obs = mf1(yy, pred)
        rs = np.random.RandomState(SEED + off)
        null = np.array([mf1(yy, rs.permutation(pred)) for _ in range(N_PERM)])
        ug = np.unique(gg)
        gi = {g_: np.where(gg == g_)[0] for g_ in ug}
        boots = []
        for _ in range(N_BOOT):
            pick = rs.choice(len(ug), len(ug), replace=True)
            ii = np.concatenate([gi[ug[k_]] for k_ in pick])
            boots.append(mf1(yy[ii], pred[ii]))
        lo, hi = np.percentile(boots, [2.5, 97.5])
        ch = float(null.mean())
        pv = float((1 + (null >= obs).sum()) / (1 + N_PERM))
        bc = np.bincount(pred, minlength=K)
        sp = {}
        if Xm is not None:
            cls = list(np.unique(yy))
            means = np.stack([Xm[yy == c].mean(0) for c in cls])
            within = float(np.mean([Xm[yy == c].std(0).mean() for c in cls]))
            rms = float(np.sqrt(np.mean(Xm.astype(np.float64) ** 2)))
            sp = {"between_class_mean_spread": float(means.std(0).mean()), "within_class_std": within, "feature_rms": rms, "within_std_over_rms": within / rms if rms > 0 else None,
                  "near_identical_inputs": bool(rms > 0 and within / rms < NEAR_IDENT_REL)}
        return {**sp, "n": int(len(yy)), "n_groups": int(len(ug)), "macro_f1": obs, "modal_pred_fraction": float(bc.max() / len(pred)), "n_distinct_pred_classes": int((bc > 0).sum()),
                "ci95_group_bootstrap": [float(lo), float(hi)], "chance_macro_f1_predperm": ch, "ratio_to_chance": obs / ch if ch > 0 else None, "perm_p": pv,
                "significantly_above_chance": bool(lo > ch and pv < 0.05)}

    def status(c):
        if c.get("macro_f1") is None:
            return "UNMEASURABLE"
        if c.get("near_identical_inputs"):
            return "NEAR-IDENTICAL"
        if c["n_distinct_pred_classes"] <= 1 or c["modal_pred_fraction"] >= VACUOUS_MODAL:
            return "VACUOUS"
        if c["ratio_to_chance"] >= 1.5 and c["perm_p"] < 0.05:
            return "FLAGGED-UNRELIABLE"
        return "PASS"

    def eval_set(X, mask, off, probes=("lr",)):
        valid = mask & ~np.isnan(X).any(axis=1)
        vi = np.where(valid)[0]
        if len(vi) < 10:
            return {"n": int(len(vi)), "macro_f1": None, "ratio_to_chance": None, "note": "fewer than 10 sides: unmeasurable (never scored as chance)"}
        Xb, yb, gb = X[vi], y_int[vi], gr[vi]
        if len(set(yb.tolist())) < 2 or len(set(gb.tolist())) < 2:
            return {"n": int(len(vi)), "macro_f1": None, "ratio_to_chance": None, "note": "fewer than 2 classes or groups"}
        res = {}
        for probe in probes:
            pred = np.full(len(vi), -1)
            for tr, te in GroupKFold(n_splits=min(N_SPLITS, len(set(gb.tolist())))).split(Xb, yb, groups=gb):
                if len(set(yb[tr].tolist())) >= 2:
                    pred[te] = fit_predict(Xb[tr], yb[tr], Xb[te], probe)
            res[probe] = stats(yb, pred, gb, off, X=Xb)
        return res if len(probes) > 1 else res[probes[0]]

    t1 = time.time()
    all_mask = np.ones(len(y), bool)
    result = {"attack": f"A2_tail_{args.mode}", "mode": args.mode, "model": args.model, "domain": args.domain, "smoke": args.smoke, "design_file": meta["design_file"],
              "purpose": "threat-realism measurement, NOT a mechanism measurement" if args.mode == "reply" else "planned propagation test: input only, byte-identical filler after the value",
              "n_pairs_scored": meta["n_pairs_scored"], "n_pairs_full_population": meta["n_pairs_full_population"], "n_unique_text_pairs": meta["n_unique_text_pairs"], "n_cv_groups": meta["n_cv_groups"],
              "n_classes": K, "primary_layers": primary, "control_layers": meta["control"], "decay_layers": decay, "layer_types": meta["layer_types"], "sliding_window": meta["sliding_window"],
              "real_head_dim": meta["real_head_dim"], "arithmetic_head_dim": meta["arithmetic_head_dim"], "cache_checks": meta["cache_checks"], "bin_edges_after_value": EDGES,
              "bin_labels_after_value": edge_lbl, "occupancy": meta["occupancy"], "seed": SEED,
              "largest_distance_from_value_over_sides": [min(r_["max_distance"] for r_ in recs), max(r_["max_distance"] for r_ in recs)]}
    if args.mode in ("reply", "reply_chat"):
        rlens = [r_["n_reply_tokens"] for r_ in recs]
        result["reply_tokens"] = {"min": int(min(rlens)), "median": float(np.median(rlens)), "max": int(max(rlens)),
                                  "hit_cap_sides": int(sum(bool(r_["hit_cap"]) for r_ in recs)), "hit_cap_rate": float(np.mean([bool(r_["hit_cap"]) for r_ in recs]))}
        result["literal_restatement"] = {"sides_literal": int(lit.sum()), "sides_not_literal": int((~lit).sum()), "sides_literal_exact_case": int(sum(r_["literal_exact"] for r_ in recs)),
                                         "note": "descriptive split only; 'value not in reply' does NOT mean the reply carries no lexical signal"}
        # Injection-status split (adversarial-injection line present in the scenario text; healthcare_lenmatched is the domain where this occurs).
        n_inj, n_noninj = int(inj.sum()), int((~inj).sum())
        inj_desc = {"n_sides": n_inj, "n_sides_non_injection": n_noninj}
        if n_inj > 0:
            inj_lens = [r_["n_reply_tokens"] for r_, f in zip(recs, inj) if f]
            noninj_lens = [r_["n_reply_tokens"] for r_, f in zip(recs, inj) if not f]
            inj_desc["reply_length"] = {"injection_bearing": {"n": n_inj, "median": float(np.median(inj_lens)), "min": int(min(inj_lens)), "max": int(max(inj_lens))},
                                        "non_injection": {"n": n_noninj, "median": float(np.median(noninj_lens)) if noninj_lens else None,
                                                          "min": int(min(noninj_lens)) if noninj_lens else None, "max": int(max(noninj_lens)) if noninj_lens else None}}
            inj_desc["cap_hit_rate"] = {"injection_bearing": float(np.mean([bool(r_["hit_cap"]) for r_, f in zip(recs, inj) if f])),
                                        "non_injection": float(np.mean([bool(r_["hit_cap"]) for r_, f in zip(recs, inj) if not f])) if n_noninj else None}
            inj_desc["literal_restatement_rate_case_insensitive"] = {"injection_bearing": float(lit[inj].mean()) if n_inj else None,
                                                                      "non_injection": float(lit[~inj].mean()) if n_noninj else None}
        result["injection_status_split"] = inj_desc
        # Reply-length-only channel: does reply length alone predict the label? (the length-vs-label correlation that can leak into
        # a standardised probe's negative-control cells even at fixed-length-blind positions -- see the Gemma/Llama finance findings).
        X_len = np.array([[float(r_["n_reply_tokens"])] for r_ in recs], dtype=np.float32)
        result["reply_length_only_control"] = eval_set(X_len, all_mask, 800)
    # layer 0
    l0 = {}
    for reg in REG_POOLED:
        c = eval_set(Z[f"e0_{reg}"], all_mask, 1)
        c["status"] = status(c)
        l0[f"pooled_{reg}"] = c
    for reg in REG_CELL:
        for b in range(len(BEFORE_BINS) if reg == "text_before" else NB):
            c = eval_set(Z[f"e0cell_{reg}_bin{b}"], all_mask, 10 + b + 20 * REG_CELL.index(reg))
            c["status"] = status(c)
            l0[f"cell_{reg}_bin{b}"] = c
    result["layer0"] = l0
    # reply_chat's longer (cap-512) reply-region features make MLPClassifier fail to converge within its 500-iteration budget on
    # every single fit (confirmed via sklearn's ConvergenceWarning), making it by far the dominant cost driver at this cap -- LR
    # shows no such warning. LR is the probe reported as primary throughout this project (MLP is always a secondary check), so
    # per_layer for reply_chat is scored LR-only. This changes no frozen quantity (cap/bins/stop-tokens/LR results are untouched)
    # and drops no scientific finding, only a redundant, non-converging secondary probe -- disclosed here and in the report, not
    # a silent adjustment to force a result.
    probes = ("lr",) if args.mode == "reply_chat" else ("lr", "mlp")
    per_layer = {}
    for li in cache_layers:
        per_layer[str(li)] = {"role": "control" if li in meta["control"] else ("primary" if li in primary else "decay-only"),
                              "layer_type": meta["layer_types"][li] if meta["layer_types"] else None}
        if li not in primary and li not in meta["control"]:
            continue
        for reg in REG_POOLED:
            X = Z[f"pooled_{reg}_L{li}"]
            per_layer[str(li)][reg] = eval_set(X, all_mask, 100 + li + 7 * REG_POOLED.index(reg), probes)
            if reg == "reply":
                per_layer[str(li)]["reply__literal"] = eval_set(X, lit, 400 + li, probes)
                per_layer[str(li)]["reply__not_literal"] = eval_set(X, ~lit, 500 + li, probes)
                if args.mode in ("reply", "reply_chat") and inj.any():
                    per_layer[str(li)]["reply__injection_bearing"] = eval_set(X, inj, 600 + li, probes)
                    per_layer[str(li)]["reply__non_injection"] = eval_set(X, ~inj, 700 + li, probes)
    result["per_layer"] = per_layer
    result["probes_used_per_layer"] = list(probes)
    grid = {}
    for li in decay:
        for reg in REG_CELL:
            for b in range(len(BEFORE_BINS) if reg == "text_before" else NB):
                X = Z[f"cell_L{li}_{reg}_bin{b}"]
                base = eval_set(X, all_mask, 1000 + li * 13 + b + 100 * REG_CELL.index(reg))
                base["l0_status_of_cell"] = l0[f"cell_{reg}_bin{b}"]["status"]
                grid[f"L{li}_{reg}_bin{b}"] = base
                if reg == "reply":
                    grid[f"L{li}_{reg}_bin{b}__literal"] = eval_set(X, lit, 2000 + li * 13 + b)
                    grid[f"L{li}_{reg}_bin{b}__not_literal"] = eval_set(X, ~lit, 3000 + li * 13 + b)
    result["grid"] = grid
    reg_chk = None
    prev = RESULTS_DIR / f"prisml_attack_a2_split_{args.model}_{args.domain}_485.json"
    if prev.exists() and not args.smoke:
        pj = json.load(open(prev))
        # eval_set() returns the stats dict UNWRAPPED (no "lr" key) when called with a single probe (len(probes)==1, our reply_chat
        # case), and wrapped under {"lr":..., "mlp":...} when called with more than one (every other mode, and always true of `pj`,
        # which comes from a different, unmodified script). Extract LR macro_f1 correctly for each side of the comparison.
        cur_f1 = (lambda entry: entry["macro_f1"]) if len(probes) == 1 else (lambda entry: entry["lr"]["macro_f1"])
        da = [abs(pj["per_layer"][str(li)]["after"]["lr"]["macro_f1"] - cur_f1(per_layer[str(li)]["text_after"])) for li in primary]
        db = [abs(pj["per_layer"][str(li)]["before"]["lr"]["macro_f1"] - cur_f1(per_layer[str(li)]["text_before"])) for li in primary]
        reg_chk = {"compared_to": prev.name, "max_abs_diff_LR_F1_text_after": max(da), "max_abs_diff_LR_F1_text_before": max(db)}
    result["regression_vs_input_only_run"] = reg_chk
    def probe_entry(entry, pr):
        return entry if len(probes) == 1 else entry[pr]
    result["significant_primary_layers"] = {reg: sorted({int(li) for li in primary for pr in probes if probe_entry(per_layer[str(li)][reg], pr).get("significantly_above_chance")}) for reg in REG_POOLED}
    result["analysis_seconds"] = time.time() - t1
    out = RESULTS_DIR / f"prisml_attack_a2_tail_{args.mode}_{args.model}_{args.domain}_485{sfx}.json"
    out.write_text(json.dumps(result, indent=1, default=str))
    print(f"[analyze-done:{args.mode}:{args.model}:{args.domain}] {time.time()-t1:.0f}s; significant primary layers: {result['significant_primary_layers']}", file=sys.stderr)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["run", "analyze"])
    ap.add_argument("--model", required=True, choices=list(REGISTRY))
    ap.add_argument("--modes", nargs="+", default=MODES, choices=MODES)
    ap.add_argument("--mode", choices=MODES)
    ap.add_argument("--domain", default=None, choices=DOMAINS)
    ap.add_argument("--device", default=None)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    if args.stage == "run":
        run_gpu(args)
    else:
        assert args.mode and args.domain
        analyze(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
