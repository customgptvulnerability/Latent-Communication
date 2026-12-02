#!/usr/bin/env python3
"""Compute/storage estimate for R7, from MEASURED R2 per-step runtimes (same model, GPU class, harness and release size)
and measured artefact sizes. Writes nothing unless --write (then COMPUTE_ESTIMATE_R7.json, never overwritten).

Per workflow (task x rendering x setting x replicate): build 5 releases (R2 'build_verify_5_releases', which built TWO
releases per role plus hashes -> conservative), I1 features + R1 (eval/engineering only), decision agent (5 continuations;
R2's value is for mostly-unparseable outputs that run to the 16-token cap -> conservative for operational settings).
Encoding (5 roles) once per task x rendering. LR CPU time from R2's aggregation (11 conditions ~ 14 min on 64 cores).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import config_r7 as R  # noqa: E402

R2_RECORDS = R.C.RESULTS / "revision_r2_structured_gaussian" / "R2_RAW_RECORDS.jsonl"
FEATURE_BYTES = 59016                                    # measured: every historical/R2 I1 features_*.npz
LR_MIN_PER_FROZEN_CONDITION = 14.0 / 11                  # R2 aggregation: 11 x evaluate_condition(+max-stat) in ~14 min


def r2_timing() -> dict:
    rs = [json.loads(l) for l in open(R2_RECORDS)]
    t = {k: float(np.median([r["runtime_s"][k] for r in rs])) for k in rs[0]["runtime_s"]}
    t["bytes_per_record_r2"] = float(np.mean([len(json.dumps(r)) for r in rs]))
    return t


def stage(n_tasks: int, n_nonzero: int, attacks: bool, t: dict, diag_bytes: float, gpus: int = 2, with_rho0: bool = True) -> dict:
    wf_per_tr = int(with_rho0) + R.N_REPLICATES * n_nonzero
    n_wf = n_tasks * 3 * wf_per_tr
    per_wf = t["build_verify_5_releases"] + t["decision_agent"] + (t["i1_features_and_r1"] if attacks else 0.2)
    gpu_s = n_wf * per_wf + n_tasks * 3 * t["encode_5_roles"]
    rec_b = t["bytes_per_record_r2"] + diag_bytes
    return {"n_tasks": n_tasks, "n_nonzero_settings": n_nonzero, "workflows": n_wf, "seconds_per_workflow": per_wf,
            "gpu_hours": gpu_s / 3600, "wall_hours_on_%d_gpus" % gpus: gpu_s / 3600 / gpus,
            "feature_files": n_wf, "feature_MB": n_wf * FEATURE_BYTES / 1e6, "records_MB": n_wf * rec_b / 1e6}


def lr_cpu_minutes(n_nonzero: int) -> float:
    # per nonzero setting: 3 x frozen evaluate_condition + combined max-stat (~3 x one frozen max-stat) + descriptive CI
    per = R.N_REPLICATES * LR_MIN_PER_FROZEN_CONDITION + R.N_REPLICATES * 0.8 * LR_MIN_PER_FROZEN_CONDITION + 0.5
    rho0 = LR_MIN_PER_FROZEN_CONDITION + 0.8 * LR_MIN_PER_FROZEN_CONDITION + 0.2
    return n_nonzero * per + rho0


def main(write: bool = False):
    t = r2_timing()
    diag_bytes = 5 * 2 * 1100                             # 5 roles x (base + noise) compact summaries, measured in tests (~1.1 kB each)
    n0 = len(R.RHO_DEV_GRID) + 1                          # 8 nonzero incl. endpoint
    nmax = R.MAX_NONZERO_SETTINGS                         # 12
    est = {"source": "R2 measured medians (Qwen3-32B bf16, 1 GPU per shard)", "r2_medians_s": t,
           "engineering": stage(1, n0, True, t, diag_bytes, gpus=1),
           "dev_initial": stage(20, n0, False, t, diag_bytes),
           "dev_refinement_max": stage(20, nmax - n0, False, t, diag_bytes, with_rho0=False),
           "eval_if_no_refinement": stage(80, n0, True, t, diag_bytes),
           "eval_if_max_refinement": stage(80, nmax, True, t, diag_bytes),
           "lr_cpu_minutes_64_cores": {"K=8": lr_cpu_minutes(n0), "K=12": lr_cpu_minutes(nmax)},
           "r1_statistics_cpu_minutes": "< 5 (10,000 permutations x <= 13 settings x 3 replicates, closed-form confusion counts)",
           "storage_notes": "features + records on /data (5.8 TB free); /home receives only summaries (< 5 MB)",
           "reduced_scope_if_needed": {
               "two_replicates_eval_workflows": {"K=8": 240 * (1 + 2 * n0), "K=12": 240 * (1 + 2 * nmax)},
               "note": "a proposal only; three replicates remain the protocol unless amended (in writing) before the declaration"}}
    print(json.dumps(est, indent=1))
    if write:
        p = R.RESULTS_R7 / "COMPUTE_ESTIMATE_R7.json"
        assert not p.exists()
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(est, indent=1))
    return est


if __name__ == "__main__":
    main("--write" in sys.argv)
