"""Revision Experiment R2 -- STRUCTGAUSS: layer-sensitivity-weighted structured Gaussian perturbation
(layer-anisotropic Gaussian perturbation stress test).

POST-REVIEW, PROSPECTIVELY SPECIFIED VALIDATION EXPERIMENT. Not part of the original preregistration; not confirmatory
relative to it. The original C0 gate remains OUTCOME_D_STOP; C1-C3/ClipOnly remain post-gate continuation analyses; R1 is
a separate frozen experiment. STRUCTGAUSS is NOT formal differential privacy; epsilon values are epsilon-like labels.
Every constant here is hashed into FROZEN_R2.json.
"""
from __future__ import annotations

import sys
from pathlib import Path

R2_DIR = Path(__file__).resolve().parent
E2E_DIR = R2_DIR.parent
R1_DIR = E2E_DIR / "revision_r1"
for p in (E2E_DIR, E2E_DIR / "evidence", R1_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
import config as C  # noqa: E402  -- historical frozen configuration, read-only

R2_NAME = "revision_r2_structured_gaussian"
CONDITION_ID = "STRUCTGAUSS"
RESULTS_R2 = C.RESULTS / R2_NAME
RAW_R2 = C.RAW_DIR / "revision_r2"                       # large artefacts (features, calibration intermediates) on /data
R1_RESULTS = C.RESULTS / "revision_r1_strong_attacker"

DEV_FAMILIES = [0, 1]
EVAL_FAMILIES = [2, 3, 4, 5, 6, 7, 8, 9]
EPS_GRID = list(C.EPS_GRID)                              # all 11, no reduction
N_ROLES = 5
PRIMARY_ROLE_IDX = 0                                     # I1, the preregistered privacy observation point

# historical inputs (read-only) and their frozen sha256
HIST = {
    "C0": (C.RAW_DIR / "confirm" / "records_c0.jsonl", "a395b96597f144dd2e44ee21a96324dc3e6971723d7d96a938ef81c6a70a5cc9"),
    "C3": (C.RAW_DIR / "postgate_c3" / "records_c3.jsonl", "3b5f1c373ea7cb354bc4bae761363cb86e441810ab0f73aa58df346888ab2978"),
    "CLIPONLY": (C.RAW_DIR / "postgate_cliponly" / "records_cliponly.jsonl", "5bf63d91ef4f196721fb35649b818c9a838a658f464413bba3caae4735393812"),
    "DEV_C0": (C.RAW_DIR / "dev" / "records_c0.jsonl", "50ad37784d63441d27b47b7ef6a3ea2e44d1e1c60e3c8f60f92e2b3304019441"),
}
HIST_C3_FEATURE_DIR = C.RAW_DIR / "postgate_c3"
ORIGINAL_FROZEN_SHA256 = "2538dec0a523272ad3a4b63839f4cd9e2b363b696dcedb252ae2932e9d46287e"
FROZEN_R1_SHA256 = "6fefdae71f8e228b5815e4ef050d746d217166d50c033f61f2c5874294351001"
KV_CALIBRATION_SHA256 = "de4e4a0d170f205681ca9a29a5b428b32717b3e484d6fe5dd8f76ba494821f3e"

# ---- object layout (verified against the model at run time) ----
N_LAYERS = 64
N_KV_HEADS = 8
HEAD_DIM = 128
LAYER_BLOCK_DIM = 2 * N_KV_HEADS * HEAD_DIM              # [K | V] per layer = 2048
OBJECT_DIM = N_LAYERS * LAYER_BLOCK_DIM                  # 131072

# ---- development-only layer-sensitivity calibration (definitions fixed before any calibration run) ----
CALIBRATION_DEFINITION = {
    "data": "development families {0,1}, condition C0, all 20 tasks x 3 renderings x 5 investigator roles (300 releases), "
            "each regenerated with the frozen code and verified against its historical fingerprint",
    "positions": "every position of each released closed-turn cache (all aligned positions, S span included)",
    "z_tl": "concat(K_t^(l), V_t^(l)) in protections._flat order (heads x head_dim, K then V), float32 from bf16",
    "C_l": "median over all calibration positions (all tasks, renderings, roles) of ||z_tl||_2",
    "adjacent_pairs": "all unordered rendering pairs {(0,1),(0,2),(1,2)} of the same task and role (the frozen design's "
                      "'every pair of renderings is adjacent'); equal length and canonical adjacency asserted",
    "d": "||clip_{C_l}(z^a_tl) - clip_{C_l}(z^b_tl)||_2 at each aligned position t",
    "r_l": "max over pairs, positions, roles, tasks of d / (2 C_l)",
    "DeltaHat_l": "r_l * 2 C_l = max d",
    "weights": "w_l = DeltaHat_l / sqrt(sum_j d_j DeltaHat_j^2 / sum_j d_j)  (energy normalisation: sum_l d_l w_l^2 = sum_l d_l)",
    "per_layer_clip_note": "the per-layer clip is used ONLY to define the profile; STRUCTGAUSS keeps C3's global clip",
    "invalid_rule": "STOP if any C_l <= 0 or non-finite, any DeltaHat_l == 0 or non-finite, or any w_l <= 0 or non-finite; "
                    "no floors, caps, smoothing or exponents",
}
ENERGY_TOL = 1e-9                                        # relative tolerance on sum_l d_l w_l^2 == sum_l d_l (float64)

MECHANISM = ("STRUCTGAUSS(eps): x = protections._flat(deepcopy(R)); x <- x * clamp(C_KV / max(||x_t||, 1e-12), max=1) "
             "[identical to C3]; n = torch.randn(x.shape, generator=Generator(device).manual_seed(release_seed(phase, task, "
             "rendering, role, eps))) [identical to C3]; STRUCT = x + (n * sigma_C3(eps)) * w_vec, where w_vec repeats w_l "
             "over the 2048 coordinates of layer block l; C3 = x + n * sigma_C3(eps); cast back with protections._unflat. "
             "All 64 layers, all K and V blocks, all positions perturbed; no layer restored from C0; no span exempted.")

# ---- candidate operating point (prospective) ----
CANDIDATE_RULE = {
    "R_valid_min": 0.95,
    "hit2_lcb_strictly_greater_than": 0.40,
    "lr_rule": "frozen max-statistic p (7 layers, 1000 within-task permutations) then Holm across the 11 STRUCTGAUSS settings; "
               "candidate requires p_max_Holm > 0.05 (no demonstrated recovery)",
    "r1_rule": "frozen R1 within-task permutation p (macro-F1, 10000 permutations) then Holm across the 11 settings; "
               "candidate requires p_Holm > 0.05",
    "alpha": 0.05,
    "interpretation": "passing yields only a candidate empirical operating point under the evaluated threat model; "
                      "not a privacy or DP guarantee",
}

# ---- statistics ----
SEED = 42
N_PERM_LR = C.N_PERM                                     # 1000, as frozen
N_BOOT_UTILITY = C.N_BOOT_UTILITY                        # 10000, as frozen (utility.utility_summary)
N_BOOT_PAIRED = 10000
ALPHA = 0.05
