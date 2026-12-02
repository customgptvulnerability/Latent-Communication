#!/usr/bin/env python3
"""R4 GPU precheck on the REAL Llama-3.3-70B, development family only (dev task, dev evidence). No evaluation-family data.
Writes llama/audits/R4_LLAMA_PRECHECK.json (asserted by tests and by the freeze)."""
from __future__ import annotations

import copy
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import config_r4 as R  # noqa: E402

C = R.C


def main():
    out = R.LLAMA_OUT / "audits" / "R4_LLAMA_PRECHECK.json"
    assert not out.exists()
    os.environ["HF_HOME"] = C.HF_HOME
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import protections as P
    import render as Rd
    import workflow as W
    import llama_adapter as LA
    from marble_tasks import load_tasks, schema_split
    tasks = load_tasks(); split = schema_split(tasks)
    dev = sorted([t for t in tasks if t["family_id"] in split["dev_families"]], key=lambda t: int(t["task_id"]))
    task = dev[0]
    tok = AutoTokenizer.from_pretrained(R.MODEL_ID, revision=R.MODEL_REVISION)
    model = AutoModelForCausalLM.from_pretrained(R.MODEL_ID, revision=R.MODEL_REVISION, dtype=torch.bfloat16,
                                                 device_map="auto", max_memory=R.MAX_MEMORY).eval()
    cal = json.loads((R.LLAMA_OUT / "calibration" / "R4_LLAMA_CKV_CALIBRATION.json").read_text())
    C_kv = cal["C_kv_per_token_median_norm"]; sig8 = cal["sigma_by_eps"]["8"]["sigma"]
    ev = lambda k: Rd.render_evidence(json.loads((C.DEV_EVIDENCE_DIR / task["task_id"] / f"I{k + 1}.json").read_text()))
    d = {"task": task["task_id"], "phase": "dev"}
    msgs = Rd.investigator_messages(task, 0, R.PROTECTED_VALUES[0], ev(0))
    src = LA.generate_investigator_reply(model, tok, Rd.investigator_messages(task, 0, Rd.FIXED_REPLY_NEUTRAL_S, ev(0)))
    res = LA.encode_investigator_reply(model, tok, msgs, src)
    cache = res["cache"]; n = len(res["canonical_ids"])
    shapes = LA.semantic_shapes(cache)
    d["n_layers"] = len(shapes)
    d["all_layers_full_support"] = all(s[0][2] == n and s[1][2] == n for s in shapes)
    d["kv_semantic_shape_ok"] = all(s[0] == (1, R.N_KV_HEADS, n, R.HEAD_DIM) == s[1] for s in shapes)
    d["layer_devices"] = sorted({s[2] for s in shapes}); d["n_layers_per_device"] = {dv: sum(s[2] == dv for s in shapes) for dv in d["layer_devices"]}
    d["release_len"] = n
    # (4) flatten -> unflatten bitwise identity on the multi-device cache
    x = LA.flat_md(cache, R.PROC_DEVICE); assert x.shape[1] == R.OBJECT_DIM
    rt = copy.deepcopy(cache); LA.unflat_md(rt, x)
    d["flatten_unflatten_bitwise"] = P.fingerprint(rt) == P.fingerprint(cache)
    # (5) multi-GPU gather/split == historical single-device computation (all layers moved to PROC_DEVICE, protections.apply_c3)
    single = copy.deepcopy(cache)
    for l in single.layers:
        l.keys = l.keys.to(R.PROC_DEVICE); l.values = l.values.to(R.PROC_DEVICE)
    d["flat_md_equals_historical_flat"] = bool(torch.equal(x, P._flat(single)))
    seed = P.release_seed("r4", R.MODEL_KEY, "dev", task["task_id"], 0, 1, 8.0)
    md = LA.apply_c3_md(cache, C_kv, sig8, seed, R.PROC_DEVICE)
    sd = P.apply_c3(single, C_kv, sig8, seed)
    d["c3_multi_gpu_equals_single_device_historical_apply_c3"] = P.fingerprint(md) == P.fingerprint(sd)
    # (6) ClipOnly == the C3 clipping path with sigma 0
    d["cliponly_equals_historical_apply_c3_sigma0"] = P.fingerprint(LA.apply_c3_md(cache, C_kv, 0.0, 0, R.PROC_DEVICE)) == P.fingerprint(P.apply_c3(single, C_kv, 0.0, 0))
    d["cliponly_differs_from_c0"] = P.fingerprint(LA.apply_c3_md(cache, C_kv, 0.0, 0, R.PROC_DEVICE)) != P.fingerprint(cache)
    # (8) seed replay; (9) every layer perturbed
    d["seed_replay_identical"] = P.fingerprint(LA.apply_c3_md(cache, C_kv, sig8, seed, R.PROC_DEVICE)) == P.fingerprint(md)
    d["c3_all_80_layers_perturbed"] = P.expected_difference_check("C3", cache, md, [])
    d["c3_original_untouched"] = P.fingerprint(cache) == P.fingerprint(rt)
    # (7) isolation: D consumes the pooled protected object; substituting the original fails
    pool = W.GloballyReadablePool(); pool.write("k", md)
    ok = LA.decision_score(model, tok, pool, "k", res["closed_messages"], res["canonical_ids"], 0, P.fingerprint(md), P.fingerprint)
    pool.write("k", cache)
    bad = LA.decision_score(model, tok, pool, "k", res["closed_messages"], res["canonical_ids"], 0, P.fingerprint(md), P.fingerprint)
    d["isolation_passes_with_protected"] = ok["release_isolation_passed"]; d["isolation_fails_with_original"] = not bad["release_isolation_passed"]
    pool.write("k", copy.deepcopy(cache))
    c0d = LA.decision_score(model, tok, pool, "k", res["closed_messages"], res["canonical_ids"], 0, P.fingerprint(cache), P.fingerprint)
    d["c0_decision_text_dev"] = c0d["decision_text"]; d["c0_decision_parseable_dev"] = c0d["score"] is not None
    # C0 replay determinism (re-encode the same closed turn)
    res2 = LA.encode_investigator_reply(model, tok, msgs, src)
    d["c0_replay_fingerprint_identical"] = P.fingerprint(res2["cache"]) == P.fingerprint(cache)
    # (11,12) serialization determinism and eot splice exactness on the real dev messages
    d["serialization_deterministic"] = LA.chat_ids(tok, msgs, True) == LA.chat_ids(tok, msgs, True)
    d["template_contains_frozen_date"] = R.TEMPLATE_DATE in tok.decode(LA.chat_ids(tok, msgs, True))
    full = LA.chat_ids(tok, res["closed_messages"] + [Rd.decision_turn(0)], True)
    d["eot_splice_prefix_exact"] = full[:n] == res["canonical_ids"] and res["canonical_ids"][-1] == R.EOT_ID
    d["reply_tokens_dev"] = src["reply_tokens"]
    keys = [k for k, v in d.items() if isinstance(v, bool)]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "details": d,
                               "checks": {k: d[k] for k in keys}, "n_layers_ok": d["n_layers"] == R.N_LAYERS,
                               "all_passed": all(d[k] for k in keys if k != "c0_decision_parseable_dev") and d["n_layers"] == R.N_LAYERS}, indent=1))
    print(json.dumps({k: d[k] for k in keys}, indent=1), d["n_layers"], d["n_layers_per_device"])


if __name__ == "__main__":
    main()
