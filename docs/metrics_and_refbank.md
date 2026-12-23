# Offline RefBank and paired metrics

Use a Python environment with NumPy, SciPy, librosa and SoundFile. All paths below are placeholders for a public corpus and local outputs. The scripts do not fetch checkpoints. Use separate output directories for experiments since matching output filenames are overwritten.

```bash
python scripts/refbank.py "$DATA/candidates" --out "$WORK/bank"
python scripts/eval_metrics.py --gen "$WORK/gen.wav" --gt "$DATA/gt.wav" \
  --ref "$DATA/ref.wav" --out "$WORK/pair"
python scripts/eval_metrics.py --manifest "$WORK/pairs.csv" --out "$WORK/eval"
python -m pytest -q tests/test_metrics.py
```

RefBank recursively sorts WAV paths and writes `refbank.csv` and `refbank.json`. The JSON contains `rows`, ordered style fields and quality weights. A CSV vector is a JSON array. Missing measurements are JSON null or blank CSV cells. Invalid audio stops the run. Use consistent sample rates, channel layouts and gain across a comparison.

For evaluation, use one row per generated utterance. Relative paths resolve against the manifest directory. Match GT to the generated text yourself. References may have different content. The optional transcript is the intended generated text.

```csv
gen,gt,ref,transcript
generated/001.wav,public/gt/001.wav,public/refs/003.wav,
generated/002.wav,public/gt/002.wav,public/refs/003.wav,
```

- `utterances.{json,csv}` contains `gen_`, `gt_`, `ref_` measurements and absolute differences `abs_gt_` and `abs_ref_` from generation in the same units. Median pitch also has a semitone distance `abs(12 log2(gen / other))`. These compare distributions through summary statistics without frame alignment. Treat reference distances as descriptive when texts differ.
- `corpus.{json,csv}` gives each numeric column's valid count and unweighted utterance mean. Mean absolute differences are MAEs. CER/WER also report pooled errors divided by pooled target units. Both JSON reports include optional backend status. Check per-row error fields and `nonfinite` before comparing systems. Missing values never enter a mean.

## Descriptor conventions

SoundFile decodes to floating point and channels are averaged at native sample rate (minimum 2 kHz). No peak normalization. Use complete 25 ms frames every 10 ms, zero-padding a clip shorter than one frame. Frame level is 10 log10 of mean square with a floor of −120 dBFS. A frame is active above max(−45 dBFS, all-frame P95 minus 26 dB), following the relative gate in `audit_metrics.py`.

| Field | Definition and units |
| --- | --- |
| duration_s, sample_rate_hz | Original sample count per channel divided by sample rate (s), and native rate (Hz) |
| silence_ratio, clip_ratio | Fraction of inactive frames, and fraction of mono samples with absolute amplitude ≥ 0.99 |
| noise_floor_dbfs | P10 of all frame levels in dBFS. Continuous speech can raise this estimate |
| snr_db | 10 log10 of mean active frame power divided by mean inactive power (minimum denominator 1e−12), dB. Requires both groups. Includes noise in the active numerator |
| dynamic_db | Active frame level P95 minus P10 in dB |
| f0_median_hz, f0_iqr_hz, f0_range_hz | Median, P75 minus P25 and max minus min of voiced active pYIN estimates in Hz. Search 65–550 Hz, 50 ms windows centered on RMS frames with boundary zero padding. Require ≥ 50 ms audio and ≥ 5 valid estimates |
| chars_per_s | Non-whitespace Unicode code points per second of total duration, only with RefBank transcript |
| centroid_hz | Median active-frame magnitude-weighted mean frequency (Hz) |
| tilt_db_oct | Median active-frame least-squares slope of 20 log10 magnitude against log2 frequency (dB/octave), 100 Hz through min(8 kHz, Nyquist), equal weight per FFT bin |
| rolloff_hz | Median first frequency reaching 85% of cumulative frame power (Hz) |
| high_freq_ratio | Active-frame mean fraction of power at or above 4 kHz. Missing at sample rates ≤ 8 kHz |
| weak_broadband_ratio | Fraction of all frames that are active, ≥ 10 dB below active P95 and have power spectral flatness ≥ 0.2 |
| breath_ratio | Fraction of all frames meeting the weak broadband rule without a voiced pYIN flag |

Spectra use an unpadded Hann-windowed real FFT on active frames. Flatness is geometric over arithmetic mean power in the tilt band. Broadband noise and fricatives can trigger the breath proxy. Short clips lack reliable voicing. Neither this proxy nor the energy gate is a labeled breath or speech detector.

## Configurable ranking and style

Pass `--config config.json` to RefBank. Each optional key replaces its default. Transcript keys are relative POSIX paths. The following example uses the default weights and a shorter vector.

```json
{
  "quality_weights": {"clean": 0.5, "activity": 0.3, "headroom": 0.2},
  "style_fields": ["f0_median_hz", "dynamic_db", "tilt_db_oct"],
  "transcripts": {}
}
```

`quality_score` is the weighted mean of clean = clamp((−noise_floor_dbfs − 25)/40, 0, 1), activity = 1 − silence_ratio and headroom = max(0, 1 − 100 × clip_ratio). Weights must be finite, nonnegative and have positive sum. Silent clips score zero. This initial ranking can favor quiet recordings and penalize continuous speech. Calibrate on a development split before setting selection thresholds.

`style_vector` defaults to median F0, F0 IQR, dynamics, centroid, tilt, silence fraction and breath fraction in that order. Values retain original units and nulls. For distance comparisons, fit scaling on the training bank and specify how missing dimensions are handled. Neither score nor vector changes synthesis automatically.

## Optional evaluation and environment probe

The Python 3.11 environment used for validation had the following packages. Versions describe this probe only.

| Component | Observed | Behavior |
| --- | --- | --- |
| Core | numpy 1.26.4, scipy 1.17.1, librosa 0.10.2, soundfile 0.14.0 | Shared feature extractor |
| Speaker cosine (SECS) | torch 2.11.0+cu128, torchaudio 2.11.0+cu128, transformers 4.57.6, speechbrain absent | Supply `--speaker-model DIR` with local Wav2Vec2ForXVector and feature extractor files. L2-normalized embeddings give cosine against reference and GT |
| ASR | faster-whisper 1.2.1, jiwer and openai-whisper absent | Supply `--asr-model DIR` with local CTranslate2 Whisper files including tokenizer.json and a transcript column or `--text`. CPU int8, beam 1, automatic language detection |
| UTMOS | utmos and utmosv2 absent | Skipped. No offline checkpoint adapter in this version |
| MCD | pymcd, pyworld and pysptk absent | Skipped here. When available, use pymcd DTW on GT and generation in dB. Pin the backend version and its feature settings for comparisons |
| Tests | pytest 9.0.2 available in system Python only | Validation loaded pytest and its pure Python dependencies via a temporary import path in the audio environment |

Speaker and ASR inputs are resampled to 16 kHz. CER uses Unicode characters after removing whitespace. WER splits on whitespace, so segment languages without word spaces before interpreting WER. Case and punctuation are preserved. A built-in Levenshtein calculation avoids a jiwer dependency. No transcripts or recognition strings are emitted in metric rows. Synthetic tests exercise metric aggregation and stubbed model outputs. Real model scores and the optional MCD backend were not validated.

## Full objective stack: WER/CER, SECS, quality proxies and MCD

`scripts/eval_full_metrics.py` consumes the same `gen,gt,ref,transcript` manifest
but adds ASR intelligibility, speaker similarity, reference-free quality and MCD.
Models are loaded one backend at a time and released (low peak RAM); default
device is CPU. Model paths default to `/mnt/d/tts_paper/models/...` and can be
overridden with `--asr-model`, `--speaker-model`, `--dnsmos-dir`,
`--squim-weights`, `--utmos-model`.

```bash
# quick smoke test, first 5 rows, CPU
python scripts/eval_full_metrics.py \
  --manifest /mnt/d/tts_paper/experiments/exp0_ljspeech/full200/B0.csv \
  --out /mnt/d/tts_paper/experiments/exp0_ljspeech/full200/eval_B0 \
  --limit 5 --device cpu

# full run (pick subset of metrics to save time)
python scripts/eval_full_metrics.py --manifest ... --out ... \
  --metrics wer,secs,dnsmos,squim,mcd --device cpu
```

Outputs `utterances.csv` (one row per utterance, including ASR hypothesis and
per-metric timings for error analysis), `summary.json` (metadata, versions,
backend status, per-metric n/mean/std/median/min/max and pooled WER/CER) and
`summary.md` (human-readable table). `--metrics all` tries `wer,secs,dnsmos,
utmos22,squim,mcd`; unavailable backends are recorded as `skipped: ...` and do
not abort the run. `std` is the sample standard deviation (ddof=1). Missing
values fall out per metric (n is reported). `--include-dsp` additionally runs
`refbank.describe` on gen and gt.

### Local model cache (verified 2026-12-23)

| Role | Path | Source / revision | Size | License |
| --- | --- | --- | ---: | --- |
| ASR (WER/CER) | `/mnt/d/tts_paper/models/faster-whisper-small.en` | HF `Systran/faster-whisper-small.en` @ `d1d751a5` (CTranslate2 conversion of OpenAI Whisper small.en) | 465 MB (`model.bin` sha256 `62b2a45b…`) | MIT |
| Speaker (SECS) | `/mnt/d/tts_paper/models/ecapa-voxceleb` | HF `speechbrain/spkrec-ecapa-voxceleb` @ `0f99f2d0` | 87 MB (`embedding_model.ckpt` 83 MB) | Apache-2.0 |
| DNSMOS | `/mnt/d/tts_paper/models/dnsmos-onnx` | Microsoft DNS-Challenge DNSMOS P.835/P.808 ONNX, files from PyPI `speechmos 0.0.1.1` wheel (mirrored at HF `vkuzgn/DNSMOS` @ `5d1eda42`) | 2.9 MB | MIT |
| SQUIM | `/mnt/d/tts_paper/models/squim/squim_objective_dns2020.pth` | torchaudio `SQUIM_OBJECTIVE` weights (`download.pytorch.org/torchaudio/models/`) | 29.6 MB (sha256 `2c54586f…`) | CC-BY-4.0 (DNS 2020), torchaudio BSD-2 |

Notes on offline loading:

- ECAPA `hyperparams.yaml` had `pretrained_path` rewritten from the HF repo id
  to the local absolute directory (original kept as `hyperparams.hf_original.yaml`).
  SpeechBrain's `savedir` uses symlinks and therefore is created under `/tmp`,
  not on `/mnt/d` (DrvFs rejects symlinks).
- ASR uses `faster-whisper` 1.2.1, CPU `int8` (CUDA `float16` when `--device cuda`),
  beam size 5 (override `--beam-size`), temperature 0, no VAD, language `en`
  (`--language auto` for detection).
- DNSMOS follows `speechmos` preprocessing exactly: 16 kHz, 9.01 s windows, 1 s
  hop (short clips looped), SIG/BAK/OVRL P.835 and P.808 scores with the upstream
  polynomial mapping. `speechmos` itself is not required as a package.
- Optional UTMOS22 code path (`--utmos-model`, port `prj-beatrice/utmos22-torch-native`,
  MIT) is supported but its 407 MB checkpoint could not be fetched reliably in
  this environment and is **not validated** here; leave the path absent and the
  backend reports `skipped`.
- Optional WavLM-SV code path (`--secs-backend wavlm --speaker-model DIR`,
  transformers `WavLMForXVector`, `microsoft/wavlm-base-plus-sv`) is supported
  but its 405 MB download also failed verification and was removed; ECAPA is
  the validated default.

### Metric definitions and reading caveats

- **Text normalization (WER/CER)**: Unicode NFKC, lowercase, drop apostrophes
  (`'`, `’`, `‘`, `` ` ``, `´`), map all other Unicode punctuation/symbols to a
  space, collapse whitespace. Digits are kept as-is (no number-to-words
  expansion). WER uses whitespace tokens; CER uses characters after removing
  whitespace. Both hypothesis and transcript use the same normalizer. Pooled
  WER/CER (total edits / total reference units) is reported alongside the
  per-utterance mean.
- **SECS**: cosine similarity of L2-normalized SpeechBrain ECAPA-VoxCeleb
  embeddings, computed on 16 kHz mono audio. `secs_gt` is the paper-protocol
  same-speaker similarity (generated vs ground-truth recording); `secs_ref` is
  generated vs the conditioning reference (different text, descriptive only).
  ECAPA is independent of GPT-SoVITS' internal speaker encoder.
- **DNSMOS**: reference-free P.835 SIG/BAK/OVRL and P.808 MOS, reported for both
  gen and gt. DNSMOS scores are typically compressed for clean speech; compare
  relative differences within the same manifest, not absolute values across
  datasets.
- **SQUIM_OBJECTIVE**: reference-free torchaudio predictor of STOI/PESQ/ESToI.
  PESQ/ESToI here are neural predictions, not ITU/wideband reference measurements;
  treat them as objective quality proxies and label them as such in the paper.
- **MCD**: `pymcd 0.2.1` DTW mode (`pyworld 0.3.5`, `pysptk 1.0.1`, `fastdtw 0.3.4`),
  22.05 kHz, 5 ms frames, WORLD spectral envelope, MCEP order 13, dB. GT is the
  reference signal. Values depend on alignment/window choices; report the
  backend versions.
- `asr_hypothesis` is included in the per-row CSV for error inspection. Do not
  commit per-row text from private corpora to public releases.

### Measured CPU cost (B0 smoke tests, WSL2, EPYC-class CPU)

Audited on 2026-12-23: 5 rows took 56 s and 10 rows took 82 s (~8.2 s/utterance
including ~6 s model loads, ~7.6 s/utterance steady state). Per-utterance means
over 10 rows: WER 1.76 s, SECS 0.45 s, DNSMOS 1.6 s (first call warmup ~4.5 s,
then ~1.1 s for gen+gt), SQUIM 2.16 s (gen+gt), MCD 1.16 s. Linear projection
for 600 utterances on CPU: roughly 70 min for all six metrics (~18 min ASR,
~22 min SQUIM, ~13 min DNSMOS, ~12 min MCD, ~5 min SECS). On a free CUDA GPU
(check memory first) ASR/SQUIM/SECS are faster; DNSMOS and MCD stay CPU-bound.
Use `--metrics` to drop slow proxies for iteration.
