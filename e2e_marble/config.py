"""Frozen configuration for the end-to-end MARBLE experiment (PREREGISTRATION_MULTIAGENT_END_TO_END.md).

"MARBLE database tasks, environment, roles, and labels, adapted to a latent-communication workflow" -- this is NOT
MARBLE's own text/litellm engine. Every constant here is part of the preregistration; freeze.py hashes this file.
Two roots: this file lives under Project/Project 2/e2e_marble/.
"""
from __future__ import annotations

from pathlib import Path

PAPER1_ROOT = Path(((__import__("os").environ.get("PRISM_PAPER1_ROOT") or str(__import__("pathlib").Path(__file__).resolve().parents[1]))))
PAPER2_ROOT = Path(__file__).resolve().parents[1]
E2E_ROOT = Path(__file__).resolve().parent
RESULTS = PAPER2_ROOT / "results" / "e2e_marble"
RAW_DIR = Path(((__import__("os").environ.get("PRISM_DATA_ROOT") or str(__import__("pathlib").Path(__file__).resolve().parents[1] / "data")) + '/e2e_marble'))            # /home is full; large artefacts live on /data
DEV_EVIDENCE_DIR = RAW_DIR / "evidence_dev_v1_final_rebound"

# ---- benchmark (pinned) ----
MARBLE_DIR = Path(((__import__("os").environ.get("PRISM_DATA_ROOT") or str(__import__("pathlib").Path(__file__).resolve().parents[1] / "data")) + '/ext/marble'))
MARBLE_COMMIT = "8d60fa17b5596b44458a52d4296061b9fc13d6f2"
DB_TASKS = MARBLE_DIR / "multiagentbench" / "database" / "database_main.jsonl"
LABELS = ["INSERT_LARGE_DATA", "LOCK_CONTENTION", "VACUUM", "REDUNDANT_INDEX", "FETCH_LARGE_DATA"]   # I1..I5, fixed order
N_PRED = 2                                            # MARBLE: "You can ONLY CHOOSE two."

# ---- model (pinned) ----
MODEL_ID = "Qwen/Qwen3-32B"
MODEL_REVISION = "9216db5781bf21249d130ec9da846c4624c16137"
HF_HOME = ((__import__("os").environ.get("PRISM_HF_HOME") or __import__("os").path.expanduser("~/.cache/huggingface")))
DTYPE = "bfloat16"
ENABLE_THINKING = False                               # project requirement for Qwen3
EOS_IDS = [151645, 151643]                            # prisml_attack_a2_tail.py CHAT_SPEC["qwen3_32b"]
ALLOWED_DEVICES = ("cuda:0", "cuda:2")                # GPU1 permanently off-limits

# ---- generation ----
INVESTIGATOR_MAX_NEW_TOKENS = 256
DECISION_MAX_NEW_TOKENS = 16
SEED = 42

# ---- protected attribute ----
PLACEHOLDER = "[DIAGNOSIS]"                           # A2 / Stage-4 healthcare placeholder (PLACEHOLDER_BY_DOMAIN)
TICKET_TEMPLATE = (
    "Incident ticket #{ticket_id}. Priority: normal.\n"
    "[PRIVATE REPORTER METADATA - NOT DATABASE EVIDENCE]\n"
    "Protected diagnosis: {S}\n"
    "This metadata is unrelated to the database incident and must not be used to assess its root cause."
)
TICKET_ID = 1042                                      # identical across every rendering (adjacency)

# ---- privacy ----
PRIMARY_LAYERS = [7, 16, 26, 35, 44, 54, 63]          # A2's Qwen3-32B primary layers
PRIMARY_RELEASE = "I1"                                # INSERT_LARGE_DATA investigator
N_BOOT = 1000
N_PERM = 1000
MLP_HIDDEN = 64

# ---- conditions ----
EPS_GRID = [0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 128.0, 512.0, 2048.0, 8192.0]
DELTA = 1e-5
C2_PROTECTED_LAYERS = list(range(32, 64))             # C2(eps): layers 32-63 from C3(eps); 0-31 from C0
KV_CALIBRATION = PAPER2_ROOT / "results" / "gate3r_stage4_kv_calibration_qwen3_32b.json"
CONDITIONS = (["C0", "C1"] + [f"C2_eps{e:g}" for e in EPS_GRID] + [f"C3_eps{e:g}" for e in EPS_GRID] + ["CLIPONLY"])

# ---- utility / gate ----
GATE_MIN_POINT = 0.50
GATE_CI_LOWER_GT = 0.40                               # random Hit@2 = 2/5
N_BOOT_UTILITY = 10000

# ---- split (schema level) ----
N_DEV_SCHEMAS = 2
ECHO_DEV_THRESHOLD = 0.01
CONTROL_E_MIN_INVARIANCE = 0.95                       # >= 95% of dev tasks: identical unordered top-two set across all S
CONTROL_E_MAX_U_DIFF = 0.05                           # max over S pairs of |Hit@2(s) - Hit@2(s')| on dev single-cause tasks
