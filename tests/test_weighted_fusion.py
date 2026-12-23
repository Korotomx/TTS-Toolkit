"""CPU-only unit tests for weighted multi-reference conditioning."""
import math
from pathlib import Path
import sys

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import weighted_fusion as wf


class FakeQuantizer:
    def decode(self, codes):
        return torch.zeros(codes.size(0), 8, codes.size(2))


class FakeModel:
    """Minimal v2ProPlus-shaped model with deterministic conditioning."""

    def __init__(self):
        self.version = "v2ProPlus"
        self.is_v2pro = True
        self.semantic_frame_rate = "24khz"
        self.prelu = nn.PReLU(512)
        with torch.no_grad():
            self.prelu.weight.fill_(0.25)
        self.quantizer = FakeQuantizer()
        self.ge_to512 = nn.Identity()
        self.last_enc_ge = None
        self.last_flow_g = None
        self.last_dec_g = None
        self.orig_calls = 0

    def ref_enc(self, x, mask):
        # x: [B, 704, T] already masked; output [B, 512, 1].
        return x[:, :512, :].mean(dim=-1, keepdim=True)

    def sv_emb(self, sv):
        # sv: [B, 20480] -> [B, 512]
        return sv[:, :512]

    def enc_p(self, quantized, y_lengths, text, text_lengths, ge, speed,
              result_length=None, overlap_frames=None, padding_length=None):
        self.last_enc_ge = ge
        b = quantized.size(0)
        t = max(int(quantized.size(2)), 1)
        m_p = torch.zeros(b, 4, t)
        logs_p = torch.zeros(b, 4, t)
        y_mask = torch.ones(b, 1, t)
        y_ = torch.zeros(b, 1, t)
        return m_p + 1.0, m_p, logs_p, y_mask, y_, y_

    def flow(self, z_p, y_mask, g, reverse=True):
        self.last_flow_g = g
        return z_p

    def dec(self, x, g):
        self.last_dec_g = g
        return g

    # Stand-ins for the unweighted upstream methods; install_methods wraps them.
    def decode(self, codes, text, refer, noise_scale=0.5, speed=1, sv_emb=None):
        FakeModel.orig_decode_calls = getattr(FakeModel, "orig_decode_calls", 0) + 1
        ges = []
        for i, r in enumerate(refer):
            mask = torch.ones(r.size(0), 1, r.size(2))
            ge = self.ref_enc(r[:, :704] * mask, mask)
            if self.is_v2pro:
                ge = self.prelu(ge + self.sv_emb(sv_emb[i]).unsqueeze(-1))
            ges.append(ge)
        return torch.stack(ges, 0).mean(0)

    def decode_streaming(self, codes, text, refer, noise_scale=0.5, speed=1, sv_emb=None,
                         result_length=None, overlap_frames=None, padding_length=None, generator=None):
        FakeModel.orig_stream_calls = getattr(FakeModel, "orig_stream_calls", 0) + 1
        return self.decode(codes, text, refer, noise_scale, speed, sv_emb), None, None


def _make_model():
    wf.install_methods(FakeModel)
    return FakeModel()


def _inputs(values, sv_values, lengths):
    refs, svs = [], []
    for value, sv_value, length in zip(values, sv_values, lengths):
        refs.append(torch.full((1, 704, length), float(value)))
        sv = torch.full((1, 20480), float(sv_value))
        svs.append(sv)
    codes = torch.zeros(1, 1, 4)
    text = torch.zeros(1, 1, 4)
    return codes, text, refs, svs


def _manual_ge(model, refs, svs):
    ges = []
    for ref, sv in zip(refs, svs):
        mask = torch.ones(ref.size(0), 1, ref.size(2))
        ge = model.ref_enc(ref[:, :704] * mask, mask)
        ge = model.prelu(ge + model.sv_emb(sv).unsqueeze(-1))
        ges.append(ge)
    return torch.stack(ges, 0)


def test_validate_weights():
    assert wf.validate_weights(None, 2) is None
    assert wf.validate_weights([1], 1) == [1.0]
    w = wf.validate_weights([0.5, 0.25, 0.25], 3)
    assert all(math.isclose(a, b, rel_tol=1e-9) for a, b in zip(w, [0.5, 0.25, 0.25]))
    assert math.isclose(sum(wf.validate_weights([0.333, 0.333, 0.334], 3)), 1.0)
    bad = [
        ([0.5], 2), ([0.5, 0.5, 0.0], 2), ([-0.1, 1.1], 2),
        ([0.5, 0.4], 2), ([float("nan"), 1.0], 2), ([float("inf"), 0.0], 2),
        ([True, False], 2), ("0.5", 1), ([0.0, 0.0], 2),
    ]
    for weights, n in bad:
        try:
            wf.validate_weights(weights, n)
        except ValueError:
            pass
        else:
            raise AssertionError(f"expected ValueError for {weights!r} against {n}")


def test_fuse_ge_matches_manual_sum():
    torch.manual_seed(0)
    ges = [torch.randn(2, 8, 1), torch.randn(2, 8, 1), torch.randn(2, 8, 1)]
    weights = [0.5, 0.3, 0.2]
    got = wf.fuse_ge(ges, weights)
    expected = sum(w * g for w, g in zip(weights, ges))
    assert torch.allclose(got, expected, atol=1e-6)
    # Omitted weights reproduce the upstream equal mean.
    assert torch.equal(wf.fuse_ge(ges), torch.stack(ges, 0).mean(0))
    # Equal weights match the mean too.
    assert torch.allclose(wf.fuse_ge(ges, [1 / 3] * 3), torch.stack(ges, 0).mean(0), atol=1e-6)


def test_decode_weighted_v2pro_fuses_after_prelu():
    model = _make_model()
    # ref_enc=value, sv=sv_value; a+v is negative for ref0 (-4 -> PReLU -1),
    # positive for ref1 (4 -> 4).
    codes, text, refs, svs = _inputs([-4.0, 4.0], [0.0, 0.0], [5, 3])
    with wf.fusion_weights([0.75, 0.25]):
        out = model.decode(codes, text, refs, sv_emb=svs)
    expected = 0.75 * (-1.0) + 0.25 * 4.0
    assert torch.allclose(out, torch.full_like(out, expected), atol=1e-6)
    # Wrong order (fuse before PReLU) would give PReLU(0.75*-4+0.25*4=-2) = -0.5.
    assert not torch.allclose(out, torch.full_like(out, -0.5), atol=1e-3)
    assert torch.equal(model.last_enc_ge, out)
    assert torch.equal(model.last_flow_g, out)
    assert torch.equal(model.last_dec_g, out)
    assert model.last_enc_ge.shape == (1, 512, 1)


def test_decode_weighted_matches_manual_sum_multi_ref():
    model = _make_model()
    codes, text, refs, svs = _inputs([-4.0, 2.0, 6.0], [0.0, 1.0, -1.0], [5, 3, 7])
    weights = [0.6, 0.3, 0.1]
    model.decode(codes, text, refs, sv_emb=svs, ref_weights=weights)
    manual = _manual_ge(model, refs, svs)
    expected = sum(w * g for w, g in zip(weights, manual))
    assert torch.allclose(model.last_dec_g, expected, atol=1e-6)


def test_default_path_delegates_to_original():
    model = _make_model()
    before = getattr(FakeModel, "orig_decode_calls", 0)
    codes, text, refs, svs = _inputs([2.0, 4.0], [0.0, 0.0], [5, 3])
    # No weights: original method runs untouched.
    model.decode(codes, text, refs, sv_emb=svs)
    assert getattr(FakeModel, "orig_decode_calls", 0) == before + 1
    # Default inside explicitly-empty context behaves the same.
    with wf.fusion_weights(None):
        model.decode(codes, text, refs, sv_emb=svs)
    # Equal explicit weights produce the same vector as the upstream mean.
    model.decode(codes, text, refs, sv_emb=svs, ref_weights=[0.5, 0.5])
    manual_mean = _manual_ge(model, refs, svs).mean(0)
    assert torch.allclose(model.last_dec_g, manual_mean, atol=1e-6)


def test_decode_streaming_weighted():
    model = _make_model()
    codes, text, refs, svs = _inputs([-4.0, 4.0], [0.0, 0.0], [5, 3])
    with wf.fusion_weights([0.75, 0.25]):
        o, y_, y_mask_ = model.decode_streaming(codes, text, refs, sv_emb=svs)
    assert torch.allclose(o, torch.full_like(o, 0.25), atol=1e-6)
    assert y_ is not None and y_mask_ is not None
    # Streaming default still calls the original method.
    before = getattr(FakeModel, "orig_stream_calls", 0)
    model.decode_streaming(codes, text, refs, sv_emb=svs)
    assert getattr(FakeModel, "orig_stream_calls", 0) == before + 1


def test_invalid_weights_in_decode_raise_before_decoding():
    model = _make_model()
    codes, text, refs, svs = _inputs([1.0, 2.0], [0.0, 0.0], [5, 3])
    cases = [
        ([0.5], "length"),
        ([0.5, 0.4], "sum"),
        ([-1.0, 2.0], "negative"),
        ([float("nan"), 1.0], "finite"),
    ]
    for weights, _ in cases:
        model.last_dec_g = None
        try:
            model.decode(codes, text, refs, sv_emb=svs, ref_weights=weights)
        except ValueError:
            pass
        else:
            raise AssertionError(f"expected ValueError for {weights!r}")
        assert model.last_dec_g is None
    # Missing references or speaker embeddings for a weighted request fail loudly.
    try:
        model.decode(codes, text, [refs[0], None], sv_emb=svs, ref_weights=[0.5, 0.5])
    except ValueError:
        pass
    else:
        raise AssertionError("expected missing reference error")
    try:
        model.decode(codes, text, refs, sv_emb=[svs[0]], ref_weights=[0.5, 0.5])
    except ValueError:
        pass
    else:
        raise AssertionError("expected missing speaker embedding error")


def test_single_reference_tensor_weights():
    model = _make_model()
    ref = torch.full((1, 704, 5), 3.0)
    sv = torch.zeros(1, 20480)
    codes = torch.zeros(1, 1, 4)
    text = torch.zeros(1, 1, 4)
    out = model.decode(codes, text, ref, sv_emb=sv, ref_weights=[1.0])
    assert torch.allclose(out, torch.full_like(out, 3.0), atol=1e-6)
    try:
        model.decode(codes, text, ref, sv_emb=sv, ref_weights=[0.5, 0.5])
    except ValueError:
        pass
    else:
        raise AssertionError("expected length error on single tensor")


def test_context_restored_after_exception():
    try:
        with wf.fusion_weights([0.5, 0.5]):
            raise RuntimeError("boom")
    except RuntimeError:
        pass
    assert wf.active_weights() is None


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for fn in tests:
        fn()
        print("PASS", fn.__name__)
    print(f"{len(tests)} tests passed")
