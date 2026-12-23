"""Weighted multi-reference conditioning for GPT-SoVITS v2ProPlus.

The shared runtime averages the per-reference ``ge`` vectors with equal weights
inside ``SynthesizerTrn.decode`` / ``decode_streaming``.  This module patches
those two methods in-process (never touching the runtime checkout) so that a
request-local weight vector can be applied *after* each reference's reference
encoder, speaker-embedding projection and PReLU.

Weights are supplied either through the explicit keyword-only ``ref_weights``
argument or through the :func:`fusion_weights` context manager (used by
``scripts/paper_infer.py``).  When no weights are active the original methods
are called untouched, so the default equal-weight path is exactly preserved.
"""
from contextlib import contextmanager
from contextvars import ContextVar
import math

import torch
import torch.nn.functional as F

SUM_TOLERANCE = 1e-3

_weights_var: ContextVar[tuple | None] = ContextVar("weighted_fusion_weights", default=None)


@contextmanager
def fusion_weights(weights):
    """Make ``weights`` (or ``None``) active for decode calls in this context."""
    token = _weights_var.set(None if weights is None else tuple(weights))
    try:
        yield
    finally:
        _weights_var.reset(token)


def active_weights():
    return _weights_var.get()


def validate_weights(weights, num_refs, *, atol=SUM_TOLERANCE, source="aux_weights"):
    """Validate a weight sequence against ``num_refs`` and return a normalized list.

    Rejects non-sequences, booleans, non-finite values, negative values, wrong
    length and sums that are not 1 within ``atol``.  The returned weights sum to
    exactly 1 (up to float rounding).
    """
    if weights is None:
        return None
    if isinstance(weights, (str, bytes)) or not isinstance(weights, (list, tuple)):
        try:
            weights = list(weights)
        except TypeError as exc:
            raise ValueError(f"{source} must be a sequence of numbers") from exc
    if len(weights) != num_refs:
        raise ValueError(f"{source} has length {len(weights)}, expected {num_refs} (primary + aux references)")
    values = []
    for i, value in enumerate(weights):
        if isinstance(value, bool):
            raise ValueError(f"{source}[{i}] must be a number, not bool")
        try:
            value = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{source}[{i}] must be a number") from exc
        if not math.isfinite(value):
            raise ValueError(f"{source}[{i}] must be finite")
        if value < 0:
            raise ValueError(f"{source}[{i}] must be non-negative")
        values.append(value)
    if num_refs == 0:
        raise ValueError(f"{source} requires at least one reference")
    total = sum(values)
    if total <= 0 or abs(total - 1.0) > atol:
        raise ValueError(f"{source} must sum to 1 (got {total:g}, tolerance {atol:g})")
    return [round(v / total, 12) for v in values]


def fuse_ge(ges, weights=None):
    """Reduce per-reference ``ge`` tensors ``[B,C,1]`` to one ``[B,C,1]`` tensor."""
    if not ges:
        raise ValueError("No reference conditioning vectors to fuse")
    stacked = torch.stack(ges, dim=0)
    if weights is None:
        return stacked.mean(0)
    w = torch.as_tensor(weights, dtype=torch.float32, device=stacked.device)
    if w.ndim != 1 or w.numel() != stacked.shape[0]:
        raise ValueError(f"weights shape {tuple(w.shape)} does not match {stacked.shape[0]} references")
    if not torch.isfinite(w).all() or (w < 0).any() or w.max() <= 0:
        raise ValueError("Invalid reference weights in FP32")
    # Scaling by the max before normalizing avoids overflow for large values.
    w = w / w.max()
    w = (w / w.sum()).view(-1, *(1,) * (stacked.dim() - 1))
    return (stacked.float() * w).sum(0).to(stacked.dtype)


def _count_refs(refer):
    if type(refer) == list:
        return len(refer)
    return 1 if refer is not None else 0


def _sequence_mask(length, max_length=None):
    """Same as module.commons.sequence_mask (kept local for CPU-only tests)."""
    if max_length is None:
        max_length = length.max()
    x = torch.arange(max_length, dtype=length.dtype, device=length.device)
    return x.unsqueeze(0) < length.unsqueeze(1)


def _get_ge(model, refer, sv_emb):
    ge = None
    if refer is not None:
        refer_lengths = torch.LongTensor([refer.size(2)]).to(refer.device)
        # Kept identical to upstream models.py get_ge (mask, v1 full-band,
        # otherwise first 704 bins, then v2Pro speaker projection + PReLU).
        refer_mask = torch.unsqueeze(_sequence_mask(refer_lengths, refer.size(2)), 1).to(refer.dtype)
        if model.version == "v1":
            ge = model.ref_enc(refer * refer_mask, refer_mask)
        else:
            ge = model.ref_enc(refer[:, :704] * refer_mask, refer_mask)
        if model.is_v2pro:
            sv = model.sv_emb(sv_emb)  # B*20480 -> B*512
            ge += sv.unsqueeze(-1)
            ge = model.prelu(ge)
    return ge


def _conditioning_vector(model, refer, sv_emb, weights):
    if type(refer) == list:
        ges = []
        for idx, _refer in enumerate(refer):
            if _refer is None:
                raise ValueError(f"Reference {idx} is missing")
            if model.is_v2pro and (sv_emb is None or idx >= len(sv_emb) or sv_emb[idx] is None):
                raise ValueError(f"Speaker embedding for reference {idx} is missing")
            ge = _get_ge(model, _refer, sv_emb[idx] if model.is_v2pro else None)
            if ge is None:
                raise ValueError(f"Reference {idx} produced no conditioning vector")
            ges.append(ge)
        return fuse_ge(ges, weights)
    if refer is None:
        raise ValueError("Weights require at least one reference")
    if model.is_v2pro and sv_emb is None:
        raise ValueError("Speaker embedding is missing")
    ge = _get_ge(model, refer, sv_emb)
    if ge is None:
        raise ValueError("Reference produced no conditioning vector")
    return fuse_ge([ge], weights)


@torch.no_grad()
def _decode_weighted(model, codes, text, refer, noise_scale, speed, sv_emb, weights):
    ge = _conditioning_vector(model, refer, sv_emb, weights)
    y_lengths = torch.LongTensor([codes.size(2) * 2]).to(codes.device)
    text_lengths = torch.LongTensor([text.size(-1)]).to(text.device)

    quantized = model.quantizer.decode(codes)
    if model.semantic_frame_rate == "25hz":
        quantized = F.interpolate(quantized, size=int(quantized.shape[-1] * 2), mode="nearest")
    x, m_p, logs_p, y_mask, _, _ = model.enc_p(
        quantized,
        y_lengths,
        text,
        text_lengths,
        model.ge_to512(ge.transpose(2, 1)).transpose(2, 1) if model.is_v2pro else ge,
        speed,
    )
    z_p = m_p + torch.randn_like(m_p) * torch.exp(logs_p) * noise_scale
    z = model.flow(z_p, y_mask, g=ge, reverse=True)
    return model.dec((z * y_mask)[:, :, :], g=ge)


@torch.no_grad()
def _decode_streaming_weighted(model, codes, text, refer, noise_scale, speed, sv_emb,
                               result_length, overlap_frames, padding_length, generator, weights):
    ge = _conditioning_vector(model, refer, sv_emb, weights)
    y_lengths = torch.LongTensor([codes.size(2) * 2]).to(codes.device)
    text_lengths = torch.LongTensor([text.size(-1)]).to(text.device)

    quantized = model.quantizer.decode(codes)
    if model.semantic_frame_rate == "25hz":
        quantized = F.interpolate(quantized, size=int(quantized.shape[-1] * 2), mode="nearest")
        result_length = (2 * result_length) if result_length is not None else None
        padding_length = (2 * padding_length) if padding_length is not None else None
    x, m_p, logs_p, y_mask, y_, y_mask_ = model.enc_p(
        quantized,
        y_lengths,
        text,
        text_lengths,
        model.ge_to512(ge.transpose(2, 1)).transpose(2, 1) if model.is_v2pro else ge,
        speed,
        result_length=result_length,
        overlap_frames=overlap_frames,
        padding_length=padding_length,
    )
    noise = (torch.randn_like(m_p) if generator is None else
             torch.randn(m_p.shape, device=m_p.device, dtype=m_p.dtype, generator=generator))
    z_p = m_p + noise * torch.exp(logs_p) * noise_scale
    z = model.flow(z_p, y_mask, g=ge, reverse=True)
    o = model.dec((z * y_mask)[:, :, :], g=ge)
    return o, y_, y_mask_


def _resolve_weights(explicit):
    return explicit if explicit is not None else _weights_var.get()


def install_methods(cls):
    """Patch ``decode`` / ``decode_streaming`` on ``cls``; return the originals.

    Idempotent: patching an already patched class returns the stored originals.
    """
    if getattr(cls.decode, "_weighted_fusion_patched", False):
        return cls.decode._weighted_fusion_orig, cls.decode_streaming._weighted_fusion_orig
    orig_decode = cls.decode
    orig_stream = cls.decode_streaming

    def decode(self, codes, text, refer, noise_scale=0.5, speed=1, sv_emb=None, *, ref_weights=None):
        weights = _resolve_weights(ref_weights)
        if weights is None:
            return orig_decode(self, codes, text, refer, noise_scale, speed, sv_emb)
        weights = validate_weights(weights, _count_refs(refer), source="ref_weights")
        return _decode_weighted(self, codes, text, refer, noise_scale, speed, sv_emb, weights)

    def decode_streaming(self, codes, text, refer, noise_scale=0.5, speed=1, sv_emb=None,
                         result_length=None, overlap_frames=None, padding_length=None,
                         generator=None, *, ref_weights=None):
        weights = _resolve_weights(ref_weights)
        if weights is None:
            return orig_stream(self, codes, text, refer, noise_scale, speed, sv_emb,
                               result_length, overlap_frames, padding_length, generator)
        weights = validate_weights(weights, _count_refs(refer), source="ref_weights")
        return _decode_streaming_weighted(self, codes, text, refer, noise_scale, speed, sv_emb,
                                          result_length, overlap_frames, padding_length, generator, weights)

    decode._weighted_fusion_patched = True
    decode._weighted_fusion_orig = orig_decode
    decode_streaming._weighted_fusion_patched = True
    decode_streaming._weighted_fusion_orig = orig_stream
    cls.decode = decode
    cls.decode_streaming = decode_streaming
    return orig_decode, orig_stream


def install(module=None):
    """Patch ``SynthesizerTrn`` in the imported upstream ``module.models``."""
    if module is None:
        import module.models as module
    return install_methods(module.SynthesizerTrn)
