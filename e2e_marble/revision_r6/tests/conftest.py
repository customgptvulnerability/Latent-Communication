import os
import sys
from pathlib import Path

import pytest

R6 = Path(__file__).resolve().parents[1]
for p in (R6, R6.parent, R6.parent / "evidence", R6.parent / "revision_r1", R6.parent / "revision_r2", R6.parent / "revision_r4"):
    sys.path.insert(0, str(p))
os.environ.setdefault("HF_HOME", ((__import__("os").environ.get("PRISM_HF_HOME") or __import__("os").path.expanduser("~/.cache/huggingface"))))
os.environ.setdefault("HF_HUB_OFFLINE", "1")


@pytest.fixture(scope="session")
def tok():
    import config as C
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(C.MODEL_ID, revision=C.MODEL_REVISION)
