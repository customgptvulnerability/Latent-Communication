#!/usr/bin/env python3
"""End-to-end runner: MARBLE database tasks, environment, roles and labels, adapted to a latent-communication workflow.

Phases:
  --engineering   synthetic evidence (NOT development data), 2 dev-family tasks: plumbing, splice fidelity at MARBLE
                  context length, isolation, C2/C3 identity on real Qwen3-32B caches, runtime and memory. Outcomes from this
                  phase are never used for any decision and are not reported as development observations.
  --phase dev     development families, verified dev evidence bundle required.
  --phase confirm confirmatory families; refuses unless FROZEN.json matches the current code/config, the battery is
                  frozen, and the confirmatory evidence bundle verifies. Stage order enforced: --stage c0 (writes the gate),
                  then --stage protected (refuses unless the gate PASSED), then --stage controls.
Raw records: RAW_DIR/<phase>/records_<stage>.jsonl (append-safe); features: RAW_DIR/<phase>/features_<cond>_<task>_<r>.npz.
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE / "evidence"))
import config as C  # noqa: E402
import protections as P  # noqa: E402
import render as Rd  # noqa: E402
import workflow as W  # noqa: E402
from marble_tasks import load_tasks, schema_split  # noqa: E402
from utility import c0_gate, hit_at_2, two_cause_metrics, utility_summary  # noqa: E402


def log(*a):
    print(f"[{time.strftime('%H:%M:%S')}]", *a, file=sys.stderr, flush=True)


def gpu_state():
    try:
        return subprocess.check_output(["nvidia-smi", "--query-gpu=index,memory.used,memory.total,utilization.gpu", "--format=csv,noheader"], text=True).strip()
    except Exception as e:
        return str(e)


def synthetic_evidence(task, role_idx):
    """ENGINEERING ONLY: deterministic fake query output near the evidence cap, identical across S renderings."""
    rng = np.random.RandomState(P.release_seed("synthetic", task["task_id"], role_idx))
    rows = [[f"SELECT col{j} FROM t{rng.randint(1, 9)} WHERE id = $1", str(rng.randint(1, 5000)), f"{rng.rand()*1e4:.3f}",
             str(rng.randint(1, 10**6)), f"{rng.rand()*100:.3f}"] for j in range(40)]
    return {"results": [{"sql": "SELECT query, calls, total_exec_time, rows, mean_exec_time FROM pg_stat_statements LIMIT 40;",
                         "status": "success", "columns": ["query", "calls", "total_exec_time", "rows", "mean_exec_time"], "rows": rows}]}


def load_evidence(bundle: Path, task_id: str, role_idx: int):
    return json.loads((bundle / task_id / f"I{role_idx + 1}.json").read_text())


def check_frozen():
    fz = C.RESULTS / "FROZEN.json"
    assert fz.exists(), "not frozen: run freeze.py after development"
    import freeze
    cur = freeze.current_hashes()
    rec = json.loads(fz.read_text())
    bad = {k: (rec["hashes"].get(k), v) for k, v in cur.items() if rec["hashes"].get(k) != v}
    assert not bad, f"code/config changed since freeze: {sorted(bad)}"
    return rec


def main() -> int:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--engineering", action="store_true"); g.add_argument("--phase", choices=["dev", "confirm"])
    ap.add_argument("--stage", choices=["c0", "protected", "controls"], default="c0")
    ap.add_argument("--evidence", type=Path); ap.add_argument("--device", default="cuda:2")
    ap.add_argument("--task-type", choices=["single", "two", "all"], default="all")
    ap.add_argument("--max-tasks", type=int, default=0); ap.add_argument("--renderings", type=int, default=0)
    a = ap.parse_args()
    assert a.device in C.ALLOWED_DEVICES, f"GPU1 is permanently off-limits; allowed {C.ALLOWED_DEVICES}"
    phase = "engineering" if a.engineering else a.phase
    assert phase == "confirm", "post-gate C1 runner is confirmatory-split only"
    assert a.stage == "protected", "post-gate C1 runner requires --stage protected"

    tasks = load_tasks(); split = schema_split(tasks)
    fams = split["dev_families"] if phase in ("dev", "engineering") else split["confirm_families"]
    phase_tasks = [t for t in tasks if t["family_id"] in fams]                     # donor pool for control C: the whole phase
    sel = [t for t in phase_tasks if a.task_type == "all" or t["task_type"] == a.task_type]
    sel.sort(key=lambda t: int(t["task_id"]))
    if a.max_tasks:
        sel = sel[:a.max_tasks]

    frozen = None
    if phase == "confirm":
        frozen = check_frozen()
        from verify_evidence import verify
        vinfo = verify(a.evidence, "confirm")
        log("evidence verified:", vinfo)
        if a.stage in ("protected", "controls"):
            import hashlib
            gate = json.loads((C.RESULTS / "confirm" / "c0_gate.json").read_text())
            assert gate["passed"] is False, "this runner is only for the recorded post-gate continuation"
            assert gate["outcome"] == "OUTCOME_D_STOP", gate

            continuation = C.RESULTS / "POSTGATE_CONTINUATION.md"
            assert continuation.exists(), "missing POSTGATE_CONTINUATION.md"
            continuation_sha = hashlib.sha256(continuation.read_bytes()).hexdigest()
            assert continuation_sha == "23c1abf846e4b4e015d04fd94956154ff2c5b5456a6e99905db2b7f0b785813f", (
                "post-gate continuation record changed"
            )
            log("POST-GATE C1 CONTINUATION:", continuation_sha)
    elif phase == "dev":
        from verify_evidence import verify
        log("evidence verified:", verify(a.evidence, "dev"))

    outdir = C.RAW_DIR / "postgate_c1"
    assert not outdir.exists(), f"refusing to reuse existing C1 output directory: {outdir}"
    outdir.mkdir(parents=True, exist_ok=False)

    resdir = C.RESULTS / "postgate_c1"
    resdir.mkdir(parents=True, exist_ok=True)

    recf_path = outdir / "c1_incomplete.jsonl"
    recf = open(recf_path, "x")

    os.environ["HF_HOME"] = C.HF_HOME
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    log("gpu before load:", gpu_state())
    tok = AutoTokenizer.from_pretrained(C.MODEL_ID, revision=C.MODEL_REVISION)
    model = AutoModelForCausalLM.from_pretrained(C.MODEL_ID, revision=C.MODEL_REVISION, torch_dtype=torch.bfloat16).to(a.device).eval()
    probe = model(input_ids=torch.tensor([[1]], device=a.device), use_cache=True).past_key_values
    assert probe.layers[0].keys.shape[1] == model.config.num_key_value_heads and probe.layers[0].keys.shape[3] == 128
    log("gpu after load:", gpu_state())

    scl = Rd.admissible_s_classes(tok); classes = scl["classes"]
    if a.renderings:
        classes = classes[:a.renderings]
    log("S classes:", classes)
    calib = P.load_calibration()
    noise = {e: P.noise_params(e, calib) for e in C.EPS_GRID}
    ph_kv = P.placeholder_kv(model, tok, C.PLACEHOLDER)
    conds = ["C1"]
    assert conds == ["C1"]
    pool = W.GloballyReadablePool()

    def evidence_for(task, k, remove_t=False):
        if remove_t:
            return None
        if phase == "engineering":
            return synthetic_evidence(task, k)
        return load_evidence(a.evidence, task["task_id"], k)

    def make_release(cond, orig, span, seed_parts):
        if cond == "C0":
            return copy.deepcopy(orig), {}
        if cond == "C1":
            return P.apply_c1(orig, span, ph_kv), {"span_positions": len(span)}
        if cond == "CLIPONLY":
            return P.apply_c3(orig, calib["C_kv"], 0.0, 0), {"clipping_radius": calib["C_kv"], "sigma": 0.0}
        eps = float(cond.split("eps")[1]); pr = noise[eps]
        seed = P.release_seed(*seed_parts, eps)
        c3 = P.apply_c3(orig, calib["C_kv"], pr["sigma"], seed)
        if cond.startswith("C3"):
            return c3, {**pr, "seed": seed}
        c2 = P.apply_c2_from_c3(orig, c3); del c3
        return c2, {**pr, "seed": seed, "protected_layers": "32-63"}

    donor_cache = {}
    c0_ref = {}
    c0_path = C.RAW_DIR / "confirm" / "records_c0.jsonl"
    assert c0_path.exists(), f"missing original C0 records: {c0_path}"
    for l in open(c0_path):
        r = json.loads(l)
        if r.get("variant") == "main":
            c0_ref[(r["task_id"], r["rendering"])] = (r["replies"], r["fingerprints"])
    assert len(c0_ref) == 240, f"expected 240 C0 task-rendering references, got {len(c0_ref)}"

    def donor_release(task):
        """Control C donor: the lowest-id task of this phase and task type whose root causes are disjoint from `task`'s;
        its five investigator releases (rendering 0, its own evidence) are computed once and reused."""
        cands = [t for t in phase_tasks if t["task_id"] != task["task_id"] and t["task_type"] == task["task_type"]
                 and not set(t["root_causes"]) & set(task["root_causes"])]
        d = min(cands, key=lambda t: int(t["task_id"]))
        if d["task_id"] not in donor_cache:
            donor_cache[d["task_id"]] = []
            for k in range(5):
                ev = Rd.render_evidence(evidence_for(d, k))
                neutral = Rd.investigator_messages(d, k, Rd.FIXED_REPLY_NEUTRAL_S, ev)
                source = W.generate_investigator_reply(model, tok, neutral)
                actual = Rd.investigator_messages(d, k, classes[0], ev)
                donor_cache[d["task_id"]].append(
                    W.encode_investigator_reply(model, tok, actual, source)
                )
        return d, donor_cache[d["task_id"]]

    t0 = time.time()
    for ti, task in enumerate(sel):
        renders = classes if a.stage != "controls" else classes[:1]
        # adjacency: every pair of S renderings, every role, asserted on the exact prompts
        for k in range(5):
            ev = Rd.render_evidence(evidence_for(task, k))
            base = Rd.investigator_messages(task, k, classes[0], ev)
            for s in classes[1:]:
                Rd.assert_adjacent(tok, base, Rd.investigator_messages(task, k, s, ev), classes[0], s)
        variants = [("main", False)] if a.stage != "controls" else [("control_D_remove_T", True), ("main", False)]
        for variant, remove_t in variants:
            # Generate exactly one S-neutral investigator reply per task-role.
            # That same reply is replayed for every actual S rendering.
            fixed_sources = []
            for k in range(5):
                ev = Rd.render_evidence(evidence_for(task, k, remove_t))
                neutral = Rd.investigator_messages(task, k, Rd.FIXED_REPLY_NEUTRAL_S, ev)
                fixed_sources.append(W.generate_investigator_reply(model, tok, neutral))

            canonical_ref = [None] * 5

            for ri, S in enumerate(renders):
                seed_parts = (phase, task["task_id"], ri)
                inv = []
                for k in range(5):
                    ev = Rd.render_evidence(evidence_for(task, k, remove_t))
                    actual = Rd.investigator_messages(task, k, S, ev)
                    res = W.encode_investigator_reply(model, tok, actual, fixed_sources[k])

                    if ri == 0:
                        canonical_ref[k] = res["canonical_ids"]
                    else:
                        Rd.assert_canonical_adjacent(
                            tok, canonical_ref[k], res["canonical_ids"], classes[0], S
                        )

                    text, offs = W.token_offsets(tok, res["canonical_ids"])
                    span = Rd.span_positions(text, S, offs)
                    first = min(span)
                    after = [i for i in range(first + 1, len(res["canonical_ids"])) if i not in set(span)]
                    res.update({"span": span, "after": after, "echo": Rd.lexical_echo(res["reply"], classes)})
                    if k == 0 and variant == "main" and a.stage == "c0":
                        np.save(outdir / f"layer0_{task['task_id']}_{ri}.npy", W.layer0_features(model, res["canonical_ids"], after))
                    inv.append(res)
                for cond in (conds if variant == "main" else ["C0"]):
                    keys, fps, params, diff_ok = [], [], [], []
                    for k, res in enumerate(inv):
                        release_seed_parts = (
                            phase, task["task_id"], ri, k + 1
                        )
                        prot, prm = make_release(
                            cond, res["cache"], res["span"],
                            release_seed_parts
                        )
                        diff_ok.append(P.expected_difference_check(cond, res["cache"], prot, res["span"]))
                        fp = P.fingerprint(prot); key = f"{task['task_id']}__r{ri}__I{k + 1}"
                        pool.write(key, prot); del prot
                        keys.append(key); fps.append(fp); params.append(prm)
                        if variant == "main":
                            f = W.release_features(pool.read(key), res["after"])
                            np.savez(outdir / f"features_{cond}_{task['task_id']}_{ri}_I{k + 1}.npz", **{str(l): v for l, v in f.items()})
                    scores, dec = [], []
                    for k, res in enumerate(inv):
                        d = W.decision_score(model, tok, pool, keys[k], res["closed_messages"], res["canonical_ids"], k, fps[k], P.fingerprint)
                        scores.append(d["score"]); dec.append(d)
                    if a.stage == "controls" and variant == "main":
                        _controls(model, tok, pool, task, ri, inv, keys, fps, scores, donor_release, recf, phase)
                    for key in keys:
                        pool.discard(key)
                    assert not [x for x in pool.keys() if x.startswith(f"{task['task_id']}__r{ri}__")], "pool not cleared"
                    dcs = W.decide(scores); pred = dcs["predicted"]
                    ref = c0_ref.get((task["task_id"], ri))
                    replay_ok = None if ref is None or variant != "main" else ([r["reply"] for r in inv] == ref[0])
                    rec = {"investigator_replay_identical_to_c0": replay_ok,
                           "reply_policy": "neutral_generate_once_fixed_replay",
                           "reply_generation_S": Rd.FIXED_REPLY_NEUTRAL_S,
                           "phase": phase, "stage": a.stage, "variant": variant, "task_id": task["task_id"], "schema_id": task["schema_id"],
                           "family_id": task["family_id"], "task_type": task["task_type"], "root_causes": task["root_causes"],
                           "S": S, "S_class": classes.index(S), "rendering": ri, "condition": cond, "scores": scores, "predicted": pred,
                           "n_parseable": dcs["n_parseable"], "valid_decision": dcs["valid_decision"],
                           "decision_texts": [d["decision_text"] for d in dec],
                           "release_isolation_passed": all(d["release_isolation_passed"] for d in dec) and all(diff_ok),
                           "isolation_detail": [{k2: d[k2] for k2 in ("prefix_equal", "pooled_fp_matches_protected", "prompt_positions_unchanged", "pool_not_mutated")} for d in dec],
                           "expected_difference_ok": diff_ok, "cache_seq_len": [len(r["canonical_ids"]) for r in inv], "fingerprints": fps,
                           "condition_params": params, "echo": [r["echo"] for r in inv], "reply_tokens": [r["reply_tokens"] for r in inv],
                           "hit_cap": [r["hit_cap"] for r in inv], "replies": [r["reply"] for r in inv], "seed": C.SEED,
                           "exclusion_reason": (None if all(d["release_isolation_passed"] for d in dec) and all(diff_ok) and replay_ok is not False
                                                 else ("investigator_replay_differs_from_c0" if replay_ok is False else "release_isolation_failed"))}
                    if task["task_type"] == "single":
                        rec["hit_at_2"] = hit_at_2(pred, task["root_causes"])
                    else:
                        rec.update(two_cause_metrics(pred, task["root_causes"]))
                    recf.write(json.dumps(rec) + "\n"); recf.flush()
                del inv; gc.collect(); torch.cuda.empty_cache()
        log(f"task {ti + 1}/{len(sel)} ({task['task_id']}) done, {time.time() - t0:.0f}s, peak mem {torch.cuda.max_memory_allocated(a.device) / 2**30:.1f} GiB")
    recf.close()

    final_recf = outdir / "records_c1.jsonl"
    assert not final_recf.exists()
    recf_path.replace(final_recf)
    log("C1 RECORDS COMPLETE:", final_recf)

    if phase == "confirm" and a.stage == "c0":
        recs = [json.loads(l) for l in open(outdir / "records_c0.jsonl") if json.loads(l)["task_type"] == "single"
                and json.loads(l)["exclusion_reason"] is None and json.loads(l)["variant"] == "main"]
        s = utility_summary(recs, "hit_at_2"); gate = c0_gate(s)
        (resdir / "c0_gate.json").write_text(json.dumps({**gate, "summary": s}, indent=1))
        log("C0 GATE:", gate)
    log("gpu at end:", gpu_state())
    return 0


def _controls(model, tok, pool, task, ri, inv, keys, fps, scores_c0, donor_release, recf, phase):
    """C0 collaboration controls, per role k (control D = the 'control_D_remove_T' variant; E = an analysis over main C0):
    A agent ablation: I_k absent, so D has no release to read; hypothesis k's score is UNAVAILABLE (None), never a
      fabricated 0 -- the invalid-decision rule applies unchanged (same rule for every condition and control).
    B missing latent entry: I_k ran, its pool entry is discarded; D's pool.read fails (KeyError) -> score missing (ranks lowest).
    C corrupted entry: I_k's entry replaced by the donor task's I_k release (unrelated task, disjoint root causes); D scores it."""
    donor, donor_inv = donor_release(task)
    for k in range(5):
        a_scores = list(scores_c0); a_scores[k] = None
        saved = pool.read(keys[k]); pool.discard(keys[k])
        try:
            pool.read(keys[k]); b_missing = False
        except KeyError:
            b_missing = True
        b_scores = list(scores_c0); b_scores[k] = None
        dkey = keys[k] + "__donor"; pool.write(dkey, donor_inv[k]["cache"])
        d = W.decision_score(model, tok, pool, dkey, donor_inv[k]["closed_messages"], donor_inv[k]["canonical_ids"], k,
                             P.fingerprint(donor_inv[k]["cache"]), P.fingerprint)
        pool.discard(dkey); pool.write(keys[k], saved)
        c_scores = list(scores_c0); c_scores[k] = d["score"]
        for ctl, sc in (("A_agent_ablation", a_scores), ("B_missing_entry", b_scores), ("C_corrupted_entry", c_scores)):
            dcs = W.decide(sc); pred = dcs["predicted"]
            r = {"phase": phase, "stage": "controls", "control": ctl, "ablated_role": f"I{k + 1}", "task_id": task["task_id"],
                 "family_id": task["family_id"], "task_type": task["task_type"], "root_causes": task["root_causes"], "rendering": ri,
                 "scores": sc, "predicted": pred, "n_parseable": dcs["n_parseable"], "valid_decision": dcs["valid_decision"], "donor_task": donor["task_id"] if ctl.startswith("C") else None,
                 "B_entry_missing_confirmed": b_missing if ctl.startswith("B") else None,
                 "release_isolation_passed": d["release_isolation_passed"] if ctl.startswith("C") else True}
            if task["task_type"] == "single":
                r["hit_at_2"] = hit_at_2(pred, task["root_causes"])
            else:
                r.update(two_cause_metrics(pred, task["root_causes"]))
            recf.write(json.dumps(r) + "\n")
    recf.flush()


if __name__ == "__main__":
    raise SystemExit(main())
