import os
import sys
from pathlib import Path

import pytest

R4 = Path(__file__).resolve().parents[1]
for p in (R4, R4.parent, R4.parent / "evidence", R4.parent / "revision_r1", R4.parent / "revision_r2"):
    sys.path.insert(0, str(p))
os.environ.setdefault("HF_HOME", ((__import__("os").environ.get("PRISM_HF_HOME") or __import__("os").path.expanduser("~/.cache/huggingface"))))
os.environ.setdefault("HF_HUB_OFFLINE", "1")


@pytest.fixture(scope="session")
def tok():
    import config_r4 as R
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(R.MODEL_ID, revision=R.MODEL_REVISION)


@pytest.fixture(scope="session")
def tiny(tok):
    import torch
    from transformers import LlamaConfig, LlamaForCausalLM
    cfg = LlamaConfig(vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=4, num_attention_heads=2,
                      num_key_value_heads=1, head_dim=16, max_position_embeddings=8192)
    torch.manual_seed(0)
    return LlamaForCausalLM(cfg).eval().to(torch.float32)
