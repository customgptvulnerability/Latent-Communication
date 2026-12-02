import pytest
import os, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "evidence"))
os.environ.setdefault("HF_HOME", ((__import__("os").environ.get("PRISM_HF_HOME") or __import__("os").path.expanduser("~/.cache/huggingface"))))
os.environ.setdefault("HF_HUB_OFFLINE", "1")

@pytest.fixture(scope="session")
def tok():
    import config as C
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(
        C.MODEL_ID,
        revision=C.MODEL_REVISION,
    )

