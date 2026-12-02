"""R6 construction: progressive restoration from a FIXED full-stack C3(eps=16) release.

C2(eps16) = protections.apply_c2_from_c3(C0, C3(eps16)): layers 0-31 copied from C0, layers 32-63 = C3(eps16) values
(produced by the FULL-STACK global clip + the frozen Gaussian draw). D_k generalises only the restoration step: start
from the same C2 object and copy raw matched C0 layers 0..k-1 back. Remaining transformed layers keep their full-stack C3
values. No re-clipping, no renormalisation, no new draw, no recomputation of restored layers.
"""
from __future__ import annotations

import copy

import torch


def restore(c0, c2, k: int):
    """D_k from matched (C0, C2). Pure tensor copies; neither input is modified."""
    assert 32 <= k <= len(c0.layers) == len(c2.layers)
    d = copy.deepcopy(c2)
    for li in range(k):
        d.layers[li].keys.copy_(c0.layers[li].keys)
        d.layers[li].values.copy_(c0.layers[li].values)
    return d


def check_definition(d, c0, c2, k: int) -> bool:
    """Layers < k byte-identical to C0; layers >= k byte-identical to C2; shapes/dtype/device unchanged."""
    for li in range(len(d.layers)):
        ref = c0 if li < k else c2
        a, b = d.layers[li], ref.layers[li]
        if not (torch.equal(a.keys, b.keys) and torch.equal(a.values, b.values)):
            return False
        if a.keys.shape != b.keys.shape or a.keys.dtype != b.keys.dtype or a.keys.device != b.keys.device:
            return False
    return True
