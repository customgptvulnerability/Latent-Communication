"""Revision Experiment R7 -- SMALLNOISE: release-wide isotropic Gaussian perturbation at small, directly parameterised scales.

POST-REVIEW FOLLOW-UP on the PREVIOUSLY EVALUATED population (the same 80 evaluation tasks, renderings, fixed replies and
attacks as the historical C3). It is NOT an independent replication, NOT part of the original preregistration, and NOT a
repair of the original failed C0 viability gate (which remains OUTCOME_D_STOP). The mechanism is C3's, unchanged; only
the noise scale is parameterised directly by rho instead of an epsilon-like label. Nothing here is differential privacy.
Every constant here is hashed into PRE_R7_DECLARATION.json and FROZEN_R7.json.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

R7_DIR = Path(__file__).resolve().parent
E2E_DIR = R7_DIR.parent
R1_DIR = E2E_DIR / "revision_r1"
for p in (E2E_DIR, E2E_DIR / "evidence", R1_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
import config as C  # noqa: E402  -- historical frozen configuration, read-only

R7_NAME = "revision_r7_small_noise"
CONDITION_ID = "SMALLNOISE"
RESULTS_R7 = C.RESULTS / R7_NAME                         # small, human-readable outputs (/home)
RAW_R7 = C.RAW_DIR / "revision_r7"                       # raw records + I1 feature files (/data; /home is near-full)
R1_RESULTS = C.RESULTS / "revision_r1_strong_attacker"

DEV_FAMILIES = [0, 1]
EVAL_FAMILIES = [2, 3, 4, 5, 6, 7, 8, 9]
N_ROLES = 5
PRIMARY_ROLE_IDX = 0                                     # I1, the preregistered privacy observation point

# ---- historical inputs (read-only) and their frozen sha256 ----
HIST = {
    "C0": (C.RAW_DIR / "confirm" / "records_c0.jsonl", "a395b96597f144dd2e44ee21a96324dc3e6971723d7d96a938ef81c6a70a5cc9"),
    "C3": (C.RAW_DIR / "postgate_c3" / "records_c3.jsonl", "3b5f1c373ea7cb354bc4bae761363cb86e441810ab0f73aa58df346888ab2978"),
    "CLIPONLY": (C.RAW_DIR / "postgate_cliponly" / "records_cliponly.jsonl", "5bf63d91ef4f196721fb35649b818c9a838a658f464413bba3caae4735393812"),
    "DEV_C0": (C.RAW_DIR / "dev" / "records_c0.jsonl", "50ad37784d63441d27b47b7ef6a3ea2e44d1e1c60e3c8f60f92e2b3304019441"),
}
ORIGINAL_FROZEN_SHA256 = "2538dec0a523272ad3a4b63839f4cd9e2b363b696dcedb252ae2932e9d46287e"
FROZEN_R1_SHA256 = "6fefdae71f8e228b5815e4ef050d746d217166d50c033f61f2c5874294351001"
KV_CALIBRATION_SHA256 = "de4e4a0d170f205681ca9a29a5b428b32717b3e484d6fe5dd8f76ba494821f3e"

# ---- object layout (verified against the model at run time) ----
N_LAYERS = 64
N_KV_HEADS = 8
HEAD_DIM = 128
OBJECT_DIM = N_LAYERS * 2 * N_KV_HEADS * HEAD_DIM        # d = 131072
C_KV = 767.2639770507812                                 # historical full-precision C_KV (asserted == load_calibration())

# ---- noise parameterisation: rho = sqrt(d) * sigma / C_KV  <=>  sigma = rho * C_KV / sqrt(d) ----
# rho is the RMS norm of the per-position Gaussian vector relative to the clip radius. It is a perturbation setting, not an
# epsilon and not a privacy guarantee.
SQRT_D = math.sqrt(OBJECT_DIM)


def sigma_from_rho(rho: float) -> float:
    return float(rho) * C_KV / SQRT_D


def rho_from_sigma(sigma: float) -> float:
    return SQRT_D * float(sigma) / C_KV


RHO_DEV_GRID = [0.001, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0]  # nonzero development grid (rho = 0 is CLIPONLY, below)
# Historical endpoint: the EXACT saved C3 sigma at epsilon-like 8192 (records_c3.jsonl condition_params; reconstructed
# bit-exactly from protections.noise_params). Its sigma is used verbatim, never recomputed from rho.
ENDPOINT_EPS = 8192.0
ENDPOINT_SIGMA = 13.441400331532133
ENDPOINT_RHO = rho_from_sigma(ENDPOINT_SIGMA)            # = 6.342415219487749 (= 2 m(8192) sqrt(d)); recorded via repr()
MAX_NONZERO_SETTINGS = 12                                # INCLUDING the historical endpoint; hard cap after refinement
MAX_REFINEMENT_POINTS = MAX_NONZERO_SETTINGS - (len(RHO_DEV_GRID) + 1)   # = 4

N_REPLICATES = 3                                         # prespecified noise replicates per nonzero setting


def setting_id(rho: float | None, endpoint: bool = False) -> str:
    if endpoint:
        return f"{CONDITION_ID}_H{ENDPOINT_EPS:g}"
    return f"{CONDITION_ID}_rho{rho!r}"


def settings_from_grid(rho_grid: list[float]) -> list[dict]:
    """Ordered setting list: rho = 0 (CLIPONLY reference, one deterministic release, no draw), the nonzero rho grid
    (ascending) and the historical endpoint. sigma for rho-grid settings is computed once here in float64."""
    assert all(r > 0 for r in rho_grid) and rho_grid == sorted(rho_grid) and len(set(rho_grid)) == len(rho_grid)
    assert len(rho_grid) + 1 <= MAX_NONZERO_SETTINGS and max(rho_grid) < ENDPOINT_RHO
    out = [{"id": f"{CONDITION_ID}_rho0", "rho": 0.0, "sigma": 0.0, "kind": "cliponly", "replicates": [0]}]
    out += [{"id": setting_id(r), "rho": r, "sigma": sigma_from_rho(r), "kind": "rho_grid",
             "replicates": list(range(N_REPLICATES))} for r in rho_grid]
    out.append({"id": setting_id(None, True), "rho": ENDPOINT_RHO, "sigma": ENDPOINT_SIGMA, "kind": "historical_endpoint",
                "replicates": list(range(N_REPLICATES))})
    return out


# ---- randomness ----
SEED_RULE = (
    "Base standard-normal draw per (phase, task, rendering, role k+1, replicate r), shared by EVERY nonzero setting of that "
    "replicate (sigma scales the same draw). Replicate 0 seed = protections.release_seed(phase, task, rendering, k+1, 8192.0), "
    "i.e. the historical C3 epsilon-like-8192 seed of that release, so the replicate-0 endpoint release equals the historical "
    "C3_eps8192 release byte-for-byte (verified at run time on the evaluation families). Replicates r >= 1: "
    "protections.release_seed('r7', phase, task, rendering, k+1, 'rep', r). Draw: torch.Generator(device).manual_seed(seed), "
    "torch.randn([seq, 131072], float32) -- apply_c3's draw exactly. rho = 0 uses no draw (apply_c3 with sigma = 0).")
R7_SEED_TAG = "r7"

MECHANISM = ("SMALLNOISE(rho, r): x = protections._flat(deepcopy(R)) [bf16 -> float32]; x <- x * clamp(C_KV / max(||x_t||, 1e-12), "
             "max=1) [C3's global per-position clip over all 64 layers x K,V]; n = base draw of replicate r; release = "
             "protections._unflat(x + n * sigma(rho)) [float32 add, cast to bf16]. rho = 0: release = protections.apply_c3(R, "
             "C_KV, 0.0, 0) = CLIPONLY. Endpoint: sigma = 13.441400331532133 verbatim. All positions, all layers, K and V.")

# ---- stages (order: precheck -> engineering -> DECLARATION -> dev -> refinement -> [dev on added points] -> freeze -> eval) ----
STAGES = {
    "precheck": "PRE-declaration. Predetermined integrity checks only (precheck_r7.py): on evaluation caches, booleans of "
                "fingerprint equality (regenerated C0 == historical C0; rho = 0 == historical CLIPONLY; replicate-0 endpoint == "
                "historical C3_eps8192 == apply_c3; every setting x replicate == apply_c3(., sigma, seed_rep)). No decision agent, "
                "no attacker, no utility/attack/diagnostic statistic of an evaluation cache is computed or stored. Development "
                "task: numerical diagnostics (descriptive).",
    "engineering": "PRE-declaration plumbing run (see ENGINEERING). Its records are archived and hashed into the declaration "
                   "and are never an input to any decision, rule or analysis.",
    "dev": "POST-declaration. The 20 development tasks (families {0,1}); utility + numerical diagnostics + I1 features; NO "
           "attacker is run; the only decision taken from dev outcomes is the bounded grid refinement below",
    "eval": "POST-freeze. The 80 evaluation tasks (families {2..9}) under FROZEN_R7.json; final grid; attacks on",
}

# ---- engineering phase (pre-declaration; plumbing only) ----
ENGINEERING = {
    "inputs": "the FIRST development task by integer task id (families {0,1}); the development evidence bundle "
              "(evidence_dev_v1_final_rebound); the historical DEV_C0 records (fixed replies, fingerprints); the declared "
              "initial grid (rho = 0, the 7 rho values, the endpoint) x all replicates; attacks ON (R1 plumbing). No "
              "evaluation-family data of any kind.",
    "allowed_checks": "(1) every run-time invariant of run_r7.py (C0 fingerprint reproduction, release isolation, pool "
                      "clearing, R1 determinism/no-fallback); (2) record schema completeness; (3) diagnostics finite and "
                      "nonfinite_coords == 0; (4) per-workflow runtime and peak GPU memory; (5) number of workflows == 75. "
                      "engineering_r7.py summarises ONLY these; it never computes or prints R_valid, R_parse, Hit@2, "
                      "ExactSet, Recall@2, attacker accuracy/macro-F1, LR statistics or C0 agreement.",
    "stop_conditions": "any invariant assertion (the run stops); peak allocated GPU memory > ENGINEERING_MAX_PEAK_GIB; "
                       "median seconds per workflow > ENGINEERING_MAX_MEDIAN_S; any nonfinite released coordinate. On a stop, "
                       "only plumbing/performance code may change (never the mechanism, grid, seeds, rule or statistics), the "
                       "engineering directory is archived under a new name, and engineering is re-run, all BEFORE the "
                       "declaration.",
    "never": "engineering outputs are never used to tune the grid, thresholds, attacks or analysis; the engineering task's "
             "development outcomes enter the refinement only through the separate post-declaration dev run",
}
ENGINEERING_MAX_PEAK_GIB = 76.0                          # 80 GB GPU (79.6 GiB); R2 peak was 66.9 GiB
ENGINEERING_MAX_MEDIAN_S = 33.0                          # 2 x the estimated 16.7 s/workflow

# ---- development-only grid refinement (one round, utility-only, prespecified) ----
REFINEMENT_RULE = {
    "statistic": "For each declared setting s: n_valid(s) = number of development records of s with a valid decision "
                 "(workflow.decide on the stored scores), n(s) = number of development records of s, over 20 tasks x 3 "
                 "renderings x every replicate of s (n = 60 for rho = 0, 180 otherwise; the run must be complete). "
                 "R_valid_dev(s) = n_valid(s) / n(s), i.e. the record-level pooled fraction (equal to the mean of per-task "
                 "fractions because every task contributes the same number of records). Only records of the 9 declared "
                 "settings enter; engineering records never do.",
    "operational": "operational(s) iff 100 * n_valid(s) >= 95 * n(s) (exact integer comparison of R_valid_dev >= 0.95)",
    "order": "the 9 declared settings sorted by rho: 0 (CLIPONLY), 0.001, 0.01, 0.03, 0.1, 0.3, 1, 3, endpoint 6.342415219487749",
    "a": "the largest rho such that EVERY declared setting with rho' <= rho is operational (prefix rule); undefined if rho = 0 "
         "fails",
    "b": "the smallest declared rho > a",
    "cases": {
        "A_no_operational_setting_or_rho0_fails": "rho = 0 not operational (whatever the others): no points added",
        "B_only_rho0_operational_prefix": "rho = 0 operational and rho = 0.001 not: a = 0, b = 0.001; proposed points "
                                          "0.001 * 10**(-j), j = 1..4 = [1e-4, 1e-5, 1e-6, 1e-7] (decade steps below the "
                                          "first grid point, because no geometric interpolation from 0 exists)",
        "C_transition_inside_grid": "0 < a < endpoint: proposed points a * (b / a) ** (j / 5), j = 1..4",
        "D_all_operational": "every declared setting operational, endpoint included: no points added",
    },
    "rounding": "each proposed point is rounded to 3 significant digits: float(f'{x:.3g}')",
    "duplicates": "after rounding, a proposed point equal to a declared rho or to an earlier proposed point is DROPPED and not "
                  "replaced; dropped points are listed in the record. Hence 0 <= added <= 4",
    "non_monotone": "validity is not assumed monotone in rho. a and b are defined by the first failure (prefix rule); declared "
                    "settings above b that are operational again are listed in the record ('operational_again_above_b') and "
                    "never add points",
    "retention": "every declared nonzero setting (the 7 rho values and the endpoint) is retained in the final evaluation grid "
                 "whatever its development outcome; nothing is ever removed",
    "cap": "<= 4 added points, so <= 12 nonzero settings including the endpoint; one round only; added points are run on the "
           "same 20 development tasks with all 3 replicates before the freeze and never trigger a second round",
    "never_used": "no attacker output, no LR/R1 statistic, no Hit@2/ExactSet/Recall@2 value, no diagnostic and no "
                  "evaluation-family record enters the rule",
}

# ---- binding the development-derived grid (the declaration is immutable) ----
GRID_BINDING = (
    "The declaration fixes the RULE, not its output. refine_grid_r7.py writes two derived artefacts, never overwritten: "
    "R7_GRID_REFINEMENT.json (inputs: per-setting n_valid/n and the dev-records sha256; rule output) and R7_SELECTED_GRID.json "
    "(final rho grid, settings with sigma reprs, sha256 of the declaration and of the refinement record). Neither the "
    "declared code nor the specification is edited. freeze_r7.py --confirm-freeze recomputes the rule from the refinement "
    "record, checks the selected grid equals it and contains every declared setting, checks the development run is complete "
    "for every selected setting, and writes FROZEN_R7.json binding the sha256 of the declaration, the selected grid, the "
    "refinement record and the development records. run_r7.py --phase eval and aggregate_r7.py read the grid only from the "
    "verified freeze.")

# ---- operating requirement (unchanged thresholds) ----
CANDIDATE_RULE = {
    "R_valid_min": 0.95,
    "hit2_lcb_strictly_greater_than": 0.40,
    "lr_rule": "replicate-combined max-statistic p (7 layers x 3 replicates, 1000 within-task permutations shared across "
               "replicates and layers), then Holm across the K nonzero settings of the frozen final grid; requires p_Holm > 0.05",
    "r1_rule": "replicate-combined within-task permutation p (mean macro-F1 over replicates, 10000 permutations shared across "
               "replicates), then Holm across the same K settings; requires p_Holm > 0.05",
    "alpha": 0.05,
    "interpretation": "passing yields only a candidate empirical operating point under the evaluated attackers and threat model; "
                      "it does not establish confidentiality and is not a privacy or DP guarantee",
}

# ---- statistics ----
SEED = 42
N_PERM_LR = C.N_PERM                                     # 1000, as frozen
N_PERM_R1 = 10000                                        # as frozen R1
N_BOOT_UTILITY = C.N_BOOT_UTILITY                        # 10000
N_BOOT_PAIRED = 10000
ALPHA = 0.05
