"""Revision Experiment R4 -- cross-model end-to-end validation of release-wide perturbation, Llama-3.3-70B ONLY.

POST-REVIEW, PROSPECTIVELY SPECIFIED. Not part of the original preregistration; not an independent task replication (the
same 100 MARBLE tasks are reused); not a repair of C0 (OUTCOME_D_STOP stands); not formal DP. Gemma-3-27B is permanently
CASE E (architecture incompatible; see R4_ARCHITECTURE_AUDIT.md) and receives no R4 runs. Every constant here is hashed
into FROZEN_R4.json.
"""
from __future__ import annotations

import sys
from pathlib import Path

R4_DIR = Path(__file__).resolve().parent
E2E_DIR = R4_DIR.parent
for p in (E2E_DIR, E2E_DIR / "evidence", E2E_DIR / "revision_r1", E2E_DIR / "revision_r2"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
import config as C  # noqa: E402  -- historical frozen configuration, read-only

R4_NAME = "revision_r4_cross_model"
RESULTS_R4 = C.RESULTS / R4_NAME
LLAMA_OUT = RESULTS_R4 / "llama"
RAW_R4 = C.RAW_DIR / "revision_r4" / "llama"                 # features, logs (large) on /data

# ---- model (pinned in the frozen locality audit, experiments/prisml_attack_a2_tail.py REGISTRY) ----
MODEL_KEY = "llama33_70b"
MODEL_ID = "meta-llama/Llama-3.3-70B-Instruct"
MODEL_REVISION = "6f6073b423013f6a7d4d9f39144961bfbfbc386b"
LOCALITY_AUDIT_SCRIPT = C.PAPER2_ROOT / "experiments" / "prisml_attack_a2_tail.py"
LOCALITY_AUDIT_SHA256 = "fbd068113244a02964e787d1471d8e44844bec78ae4018e1fd6e90ed30b4e5a3"
ATTACK_LAYERS = [9, 21, 32, 44, 56, 67, 79]                  # REGISTRY["llama33_70b"]["primary"]
N_LAYERS, N_KV_HEADS, HEAD_DIM = 80, 8, 128
OBJECT_DIM = N_LAYERS * 2 * N_KV_HEADS * HEAD_DIM             # 163,840 per position
EOS_IDS = [128001, 128008, 128009]                            # CHAT_SPEC["llama33_70b"]["eos_ids"]
EOT_ID = 128009                                              # <|eot_id|>: Llama-native turn termination
TEMPLATE_DATE = "26 Jul 2024"                                # frozen date_string (prevents time-dependent serialization)
DEVICES = ("cuda:0", "cuda:2")                               # GPU1 permanently off-limits
MAX_MEMORY = {0: "70GiB", 2: "70GiB"}                        # as the frozen locality audit
PROC_DEVICE = "cuda:2"                                       # designated device for gather/clip/noise/scatter

# ---- generation (frozen C0 settings) ----
INVESTIGATOR_MAX_NEW_TOKENS = C.INVESTIGATOR_MAX_NEW_TOKENS  # 256
DECISION_MAX_NEW_TOKENS = C.DECISION_MAX_NEW_TOKENS          # 16
PROTECTED_VALUES = ["Chronic Back Pain", "Migraine", "Moderate persistent asthma"]

# ---- calibration: the historical C3 calibration SOURCE and RULE, model swapped ----
CALIBRATION = {
    "source": "experiments/gate3r_stage4_kv_calibration_qwen3_32b.py procedure: random.Random(42); 20 pairs sampled from "
              "load_pairs_for_domain('healthcare_lenmatched') then 20 from 'legal_lenmatched' (same rng, in that order); "
              "text = tau_text + DOMAIN_CONFIG[domain]['suffix']; tokenizer(text, truncation=True, max_length=4096) with the "
              "tokenizer's default special tokens; one forward pass; per-position concat over all layers of [K | V] "
              "(heads x head_dim, layer order).",
    "C_kv_rule": "median over all tau-text token positions of the L2 norm of the full per-position K/V object",
    "ratio_rule": "median over pairs of ||mean_outside_span(tau) - mean_outside_span(tau')|| / (2 C_kv); recorded only, never enters sigma",
    "sigma_rule": "sigma(eps) = protections.solve_noise_multiplier(eps) * 2 * C_kv  (compute_noise_std diameter mode); delta = 1e-5",
    "erratum": "R2_C3_CALIBRATION_AUDIT.md describes the historical source as '40 Paper 1 healthcare pairs'; the frozen code "
               "uses 20 healthcare_lenmatched + 20 legal_lenmatched pairs. R4 reproduces the code (the exact 40 pairs).",
}
CALIB_PAIRSET_SHA256 = "334839a8e120c1ca54b4c87b608a0380cd190a76eaf5b09b00f0aea5818693d5"
QWEN_HISTORICAL_N_POSITIONS = 4463
EPS_GRID = list(C.EPS_GRID)
DELTA = C.DELTA

# ---- conditions / seeds ----
CONDITIONS_STAGE_A = ["C0", "CLIPONLY"]
CONDITIONS_STAGE_C = [f"C3_eps{e:g}" for e in EPS_GRID]
SEED_RULE = "release_seed('r4', 'llama33_70b', 'confirm', task_id, rendering, role k+1, eps); Gaussian draw by " \
            "torch.Generator(device=PROC_DEVICE).manual_seed(seed) on the gathered [seq, 163840] float32 object"

# ---- staged execution gate (frozen before Stage A) ----
GATE = {
    "operational_R_valid_min": 0.95,
    "viability": "single-cause Hit@2 >= 0.50 AND task-bootstrap 95% lower bound > 0.40 (utility.utility_summary, 10000, seed 42)",
    "cliponly_operational": "ClipOnly R_valid >= 0.95",
    "A1": "C0 viable AND C0 R_valid >= 0.95 AND ClipOnly R_valid >= 0.95 -> run all 11 C3 settings",
    "A2": "C0 R_valid >= 0.95 AND ClipOnly R_valid >= 0.95 but C0 not viable -> PRESPECIFIED: run all 11 C3 settings as a "
          "DESCRIPTIVE paired analysis; baseline not confirmatory; operating-point test classified "
          "BASELINE_NOT_SUFFICIENT_FOR_OPERATING_POINT_TEST; claims correspondingly weaker",
    "A3": "C0 R_valid < 0.95 -> STOP before C3; baseline-ineligible (CASE D)",
    "A4": "C0 R_valid >= 0.95 AND ClipOnly R_valid < 0.95 -> STOP before C3; cache/clipping port confounded",
}
CANDIDATE_RULE = {"R_valid_min": 0.95, "hit2_lcb_gt": 0.40, "alpha": 0.05,
                  "lr": "frozen max-statistic p over the 7 frozen Llama layers (1000 within-task permutations), Holm across the 11 C3 settings",
                  "r1": "frozen R1 within-task permutation p (10000), Holm across the 11 C3 settings"}
OUTCOMES = {
    "A": "operational C0/ClipOnly baseline (gate A1) and no C3 setting is a candidate operating point (no usable authorised decision path)",
    "B": "at least one C3 setting is a candidate operating point",
    "C": "mixed: some C3 setting keeps R_valid >= 0.95 and Hit@2 LCB > 0.40 but an attack is significant, or attacks become "
         "non-significant only where utility fails while utility survives elsewhere -- reported as a model-dependent frontier",
    "D": "baseline not sufficiently operational (gate A3/A4), or gate A2 (no confirmatory baseline): R4 cannot answer the "
         "operating-point question; C3 effects descriptive only",
    "E": "architecture incompatibility (Gemma-3-27B, permanent)",
}
SEED = 42
N_PERM_LR = C.N_PERM
ALPHA = 0.05
