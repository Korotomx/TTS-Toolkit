# Weighted reference conditioning

Design notes. Implementation lives in-repo as `scripts/weighted_fusion.py` (in-process monkeypatch of `SynthesizerTrn.decode` / `decode_streaming`, leaving the shared GPT-SoVITS checkout untouched), wired through the optional `aux_weights` job field in `scripts/paper_infer.py`. The change requires no new checkpoint parameters or training changes. Paths and line numbers below refer to the inspected checkout.

## Contract

Append a keyword-only argument to both methods of `SynthesizerTrn` in `GPT_SoVITS/module/models.py` (995–1040 and 1043–1095).

```python
def decode(self, codes, text, refer, noise_scale=0.5, speed=1, sv_emb=None,
           *, ref_weights=None): ...

def decode_streaming(self, codes, text, refer, noise_scale=0.5, speed=1,
                     sv_emb=None, result_length=None, overlap_frames=None,
                     padding_length=None, generator=None, *, ref_weights=None): ...
```

- Omitted or null weights retain the existing single-tensor path (including any unconditioned handling) and exact list reduction `torch.stack(ges, 0).mean(0)`. Keep all positional arguments and return values, including the streaming tuple `(o, y_, y_mask_)`.
- Explicit weights are a real numeric sequence or tensor of shape `[N]`, shared by the batch. Reject booleans, complex values, wrong rank or length, NaN/Inf, negatives, zero total, empty lists and missing references. A single tensor accepts one positive weight. Raise a descriptive `ValueError` before decoding. No implicit broadcasting of a scalar or truncation via `zip`.
- Each reference has shape `[B,F,T_i]` with the same batch, device and dtype, valid model frequency bins and positive length. Duration may vary across references. The current mask uses the full time axis, so do not pad different lengths into one reference batch. Keep existing downstream batch broadcasting rules.
- For v2Pro require the corresponding speaker embedding per reference, ordered identically, each `[B,20480]`. For a single tensor preserve the single embedding input. Validate even zero-weight entries.

## One shared reduction

Move the duplicated local `get_ge` functions into one private per-reference method. Keep mask construction, v1 full frequency input and other versions' first 704 bins. For v2Pro add the projected speaker vector with a singleton time dimension and apply PReLU **per reference**. Averaging before this nonlinearity changes the result.

Call one conditioning helper in both methods where the current list means occur (1017 and 1065). After validation and encoding, each `ge_i` is `[B, gin_channels, 1]`. The proposed list reduction is

```python
stacked = torch.stack(ges, dim=0)  # [N, B, C, 1]
if ref_weights is None:
    return stacked.mean(0)
w = torch.as_tensor(ref_weights, dtype=torch.float32, device=stacked.device)
# Recheck finiteness and positive maximum after conversion to FP32.
if not torch.isfinite(w).all() or (w < 0).any() or w.max() <= 0:
    raise ValueError("Invalid reference weights in FP32")
w = w / w.max()  # avoid overflow when summing large weights
w = (w / w.sum()).view(-1, 1, 1, 1)
return (stacked.float() * w).sum(0).to(stacked.dtype)
```

Keep the single-reference fast path after validation. Preserve v2Pro's `ge_to512` for `enc_p` and feed the original fused dimension to flow and decoder. Leave semantic prompting, sampling, speed, overlap, padding and RNG state untouched. A zero weight on the primary reference removes its contribution to this conditioning vector only. It may still supply prompt semantics.

## Request path and ordering

1. In `api_v2.py` (189, 533, 609, 649) add optional `ref_weights` to the request schema, POST forwarding and GET repeated numeric query parameters. Map invalid inputs to a client error. An example for a primary reference and two auxiliaries is `[2, 1, 1]`, giving shares 50%, 25%, 25%.
2. In `GPT_SoVITS/TTS_infer_pack/TTS.py` (1181, 1285–1296, 1404–1409) keep the primary first, then auxiliaries in request order. Compare ordered path tuples including duplicates in the prompt cache. Set intersection can miss reordering. Build spectrograms and speaker embeddings together, replace the cache only after success and snapshot both lists for the request. Fail weighted requests on missing files instead of silently dropping elements. Cache individual features independently of weights. Include normalized weights in any future fused-vector cache key.
3. Pass the same request-local weights by keyword at **both** ordinary calls (1497, 1513) and every streaming call (1614). Never mutate weights across chunks or store them in shared prompt state.
4. Legacy `api.py` (931–947, 994/1007) and `GPT_SoVITS/inference_webui.py` (1062–1088) use supplied `inp_refs` in place of the primary, falling back to the primary when empty. Leave these callers unweighted initially. Any later UI must label weights against the actual list. Reject explicit weights on unsupported routes such as separate `decode_encp` paths.

## Minimal upstream tests

Use synthetic tensors and stub encoders, with deterministic noise or fixed RNG.

- Verify positional calls, omitted weights and `None` exactly reproduce the old mean and single-reference outputs. Check equal weights within dtype tolerance, one-hot selection, scale invariance and jointly permuted references, embeddings and weights.
- With two distinct lengths, batch size two and constant embeddings 2 and 6, weights `[3,1]` must yield 3 for each batch item. Assert shape, device and dtype, including FP16 where available. Add a negative preactivation to catch v2Pro fusion before PReLU.
- Parameterize invalid cases from the contract, including a missing auxiliary, mismatched speaker list and `[N,1]` weights. Check failures leave the cache intact.
- Spy on conditioning consumed by both decode paths across two chunks, checking identical vectors and unchanged return structures. Exercise reordered auxiliaries and weight-only changes on a warm cache. Compare conditioning directly since chunk boundaries can affect audio.
