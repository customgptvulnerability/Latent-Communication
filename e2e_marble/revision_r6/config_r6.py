"""R6 -- progressive depth-restoration diagnostic of C2 (post-review; block-level mechanistic diagnostic; not a defence,
not an operating-point test, not a repair of C0). Every constant is hashed into FROZEN_R6.json."""
from __future__ import annotations

import sys
from pathlib import Path

R6_DIR = Path(__file__).resolve().parent
E2E_DIR = R6_DIR.parent
for p in (E2E_DIR, E2E_DIR / "evidence", E2E_DIR / "revision_r1", E2E_DIR / "revision_r2"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
import config as C  # noqa: E402

R6_NAME = "revision_r6_depth"
OUT = C.PAPER2_ROOT / "results" / R6_NAME
RAW_R6 = C.RAW_DIR / "revision_r6"                     # I1 features (large)
DEVICE = "cuda:2"                                       # author decision: cuda:2 only
EPS = 16.0                                              # median-by-index of the frozen 11-point grid; prospective
EPS_RATIONALE = ("epsilon_like = 16 is the 6th of 11 values (median by index) of the frozen C2/C3 grid "
                 "{0.5,1,2,4,8,16,32,128,512,2048,8192}; selected before any intermediate-depth outcome existed; not optimal, "
                 "not chosen for an outcome, not a privacy guarantee")
DEPTHS = [32, 40, 48, 56, 64]                           # D_k: layers 0..k-1 from matched C0; layers k..63 from the fixed C2(eps16)=C3(eps16) release
CONDS = [f"D{k}" for k in DEPTHS]
N_LAYERS = 64
LOWER_ATTACKED = [7, 16, 26]
UPPER_ATTACKED = [35, 44, 54, 63]
SIGMA_EXPECTED = 587.1842963381895
C_KV_EXPECTED = 767.2639770507812
HIST_C2 = (C.RAW_DIR / "postgate_c2" / "records_c2.jsonl", "025ef2a3a1d07ddd6c8f394ebf4669ca3703881894dbb01ca413fe24d7bededd")
HIST_R1 = C.RESULTS / "revision_r1_strong_attacker" / "R1_RAW_RECORDS.jsonl"
HOLM_FAMILY = ["D40", "D48", "D56"]                     # continuation attack; D32/D64 are endpoint controls
LANDMARKS = {"FIRST_VALID": "shallowest depth with R_valid > 0",
             "FIRST_HIGH_VALID": "shallowest depth with R_valid >= 0.95",
             "FIRST_C0_AGREEMENT": "shallowest depth with C0 top-two agreement >= 0.95",
             "FIRST_NONZERO_HIT2": "shallowest depth with single-cause Hit@2 > 0"}
