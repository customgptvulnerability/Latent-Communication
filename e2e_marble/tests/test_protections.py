"""C2 = C3 on layers 32-63 byte-for-byte and = C0 on layers 0-31 byte-for-byte; C1 changes only S positions; C3 clips."""
import copy
import torch
from transformers import DynamicCache
import protections as P


def toy_cache(L=64, H=2, S=12, D=4, seed=0):
    g = torch.Generator().manual_seed(seed)
    c = DynamicCache()
    for li in range(L):
        c.update(torch.randn(1, H, S, D, generator=g).to(torch.bfloat16) * 3, torch.randn(1, H, S, D, generator=g).to(torch.bfloat16) * 3, li)
    return c


def test_c2_is_coverage_ablation_of_c3():
    orig = toy_cache()
    c3 = P.apply_c3(orig, C_kv=5.0, sigma=0.7, seed=123)
    c2 = P.apply_c2_from_c3(orig, c3)
    for li in range(64):
        src = c3 if li >= 32 else orig
        assert torch.equal(c2.layers[li].keys.view(torch.int16), src.layers[li].keys.view(torch.int16))
        assert torch.equal(c2.layers[li].values.view(torch.int16), src.layers[li].values.view(torch.int16))
    assert P.expected_difference_check("C2_eps8", orig, c2, [])
    assert P.expected_difference_check("C3_eps8", orig, c3, [])


def test_c3_same_seed_same_release_and_original_untouched():
    orig = toy_cache(); before = P.fingerprint(orig)
    a = P.apply_c3(orig, 5.0, 0.7, 9); b = P.apply_c3(orig, 5.0, 0.7, 9)
    assert P.fingerprint(a) == P.fingerprint(b) and P.fingerprint(orig) == before


def test_cliponly_bounds_norms_and_adds_no_noise():
    orig = toy_cache()
    c = P.apply_c3(orig, 5.0, 0.0, 0)
    x = P._flat(c)
    assert (x.norm(dim=1) <= 5.0 * 1.02).all()          # bf16 rounding tolerance


def test_c1_changes_only_span_positions():
    orig = toy_cache(); span = [3, 4, 5]
    ph = [(torch.zeros(2, 4), torch.zeros(2, 4)) for _ in range(64)]
    c1 = P.apply_c1(orig, span, ph)
    assert P.expected_difference_check("C1", orig, c1, span)
    keep = [i for i in range(12) if i not in span]
    for li in range(64):
        assert torch.equal(c1.layers[li].keys[..., keep, :], orig.layers[li].keys[..., keep, :])
        assert torch.equal(c1.layers[li].keys[..., span, :], torch.zeros_like(c1.layers[li].keys[..., span, :]))


def test_c0_is_identity():
    orig = toy_cache()
    assert P.expected_difference_check("C0", orig, copy.deepcopy(orig), [])
