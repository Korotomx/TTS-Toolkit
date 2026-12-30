# TTS-Toolkit

A compact toolkit and diagnostic playbook for **single-speaker TTS fine-tuning with GPT-SoVITS**: dataset cleaning, stratified holdout, feature checks, staged fine-tuning, local inference and paired evaluation.

It is designed to answer practical questions such as:

- Which checkpoint/epoch is actually better on held-out sentences?
- Does a different reference clip change emotion or only change timbre?
- Where do long pauses, breath sounds or silence failures come from?
- Is a problem caused by data, training budget, segmentation or the model architecture?

> **Scope:** this repository contains code, documentation and aggregate diagnostic charts only. It does **not** contain audio, transcripts, speaker names, model weights or credentials. Use it with your own voice or with data/speakers you are authorized to use.

![Results overview](assets/results_overview.png)

*Aggregate metrics from an internal single-speaker experiment (no audio or speaker identity included). Fine-tuning reduced holdout duration error from 2.33 s (baseline) to 1.49 s (e6); both e6 and e8 eliminated severe silence failures; a zero-shot turbo model had lower average duration error but one tail-silence failure.*

## Reference conditioning on public data (Experiment 0)

Evaluated on **LJSpeech** (`D_test` 200 sentences, seed 42; fine-tuned GPT-SoVITS v2ProPlus on a disjoint 300-utterance split). `B2c` adds two clean auxiliary references with equal weights; `B2a` replaces them with 15 dB SNR noisy versions; `B3*` uses weighted fusion (`0.8/0.1/0.1` or `0.5/0.25/0.25`).

![Reference conditioning ablations](assets/exp0_reference_fusion.png)

*Equal-weight noisy auxiliary references leak noise and compress F0 range (B2a); weighting the primary reference restores almost all of it (B3a80), with a dose-response trend (B3a50). Output duration is identical across all six conditions (6.697 s): the primary reference controls prosody pacing while the pooled reference embedding controls timbre/spectral quality.*

Key findings (full table in [docs/06_reference_conditioning_results.md](docs/06_reference_conditioning_results.md)):

- **Noise transfer is real and large**: B2a vs B0 raises noise floor by +8.30 dB, weak-broadband ratio by +0.033, WER by +0.011, and lowers DNSMOS BAK by 0.20.
- **Equal-weight clean auxiliaries also dilute**: B2c vs B0 shifts spectral centroid by −155 Hz, spectral tilt by −0.89 dB/oct, and F0 range by −21 Hz.
- **Weighted fusion (0.8/0.1/0.1) recovers the damage**: vs B2a, median noise floor −7.04 dB (186/200 sentences), weak-broadband 198/200 and breath 196/200 sentences lower, F0 range +20 Hz, WER back to the single-reference level.
- **Metrics**: DSP descriptors (`refbank.py` / `eval_metrics.py`) plus ASR WER/CER, ECAPA SECS, DNSMOS (`eval_full_metrics.py`).
- **Data splits** use five disjoint sets `D_ft / D_ref / D_gate / D_val / D_test` with deduplication and audio-hash checks. Seeds 42, 137 and 271 partition the same sample pool. See [split design and CSS10 results](docs/07_public_dataset_split.md).

## What this toolkit helps you measure

### 1. Objective holdout metrics

![Training diagnostics](assets/training_diagnostics.png)

*Left: GPT (s1) loss and top-3 accuracy over 8 epochs in an early run; because gradients accumulate for 4 batches, the logged step count corresponds to roughly 352 optimizer updates. Right: SoVITS (s2) generator losses over 6 epochs; the loss was still unstable near step 900, showing an undertrained schedule.*

### 2. Reference conditioning and pause/trim controls

![Reference and pause controls](assets/reference_and_pause_controls.png)

*Left panels: changing the reference audio shifts output duration and active-energy dynamics; adding a neutral auxiliary reference changes little in this metric while averaging timbre in the acoustic model. Right panels: on a long test sentence, `cut0` + a small fragment interval avoids the extra breath episodes introduced by `cut5`; gentle trimming removes only very long silent gaps while preserving natural short pauses.*

### 3. Longer-retrain cross-evaluation

![Retrain evaluation](assets/retrain_evaluation.png)

*A 20-sentence holdout evaluated across 9 GPT x SoVITS checkpoint pairs (180/180 syntheses completed). With the same GPT checkpoint, changing the SoVITS epoch leaves sentence duration unchanged in this setup; GPT epoch choice strongly affects pacing (GPT e20: 1.27 s duration MAE vs 1.41 s for e8 and 1.56 s for e12). Acoustic/timbre selection between SoVITS epochs still requires listening.*

## Pipeline

```mermaid
flowchart LR
    A["Private audio + transcripts<br/>(single speaker)"] --> B["Clean / trim / resample<br/>32 kHz mono, loudness"]
    B --> C["Stratified train / holdout<br/>fixed dev set"]
    C --> D["Feature prep<br/>BERT · HuBERT · SV · semantic tokens"]
    D --> E["Stage 1: SoVITS acoustic model"]
    D --> F["Stage 2: GPT semantic model"]
    E --> G["Paired inference service<br/>local HTTP"]
    F --> G
    G --> H["Metrics + blind listening<br/>duration · F0 · silence · dynamics"]
    H --> I["Diagnostic report<br/>and next experiment"]
```

## Repository contents

| Path | Purpose |
| --- | --- |
| `scripts/prepare_dataset.py` | Trim, filter, normalize and stratify a single-speaker dataset; writes `train.list` / `holdout.list` and a report |
| `scripts/train_wrapper.py` | Staged GPT-SoVITS training wrapper (`prep` / `s2` / `s1` / `all`) with resume checks and weight export |
| `scripts/eval_profiles.py` | Run paired evaluations against a local API service; supports explicit GPT+SoVITS profile pairs |
| `scripts/audit_metrics.py` | Offline metrics: duration, silence, F0 (YIN), energy dynamics, spectral centroid |
| [RefBank and paired metrics](docs/metrics_and_refbank.md) | Extract reference descriptors and compare generated audio with GT and references offline |
| [Rule-Style retrieval audit](docs/route_audit.md) | On 200 held-out LJSpeech texts, two references covered all queries. Shuffling the assignments barely changed the mean reference-to-target distance (2.6934 → 2.6939). |
| `scripts/refbank.py` | Extract interpretable quality/prosody descriptors from candidate reference WAVs |
| `scripts/eval_metrics.py` | DSP metrics on paired manifests (duration, silence, F0, spectra, noise floor) |
| `scripts/eval_full_metrics.py` | Full objective stack: ASR WER/CER, ECAPA speaker cosine (SECS), DNSMOS/SQUIM quality proxies, optional MCD; see [docs](docs/metrics_and_refbank.md#full-objective-stack-wercer-secs-quality-proxies-and-mcd) (model paths are configurable) |
| `scripts/prepare_public_dataset.py` | Build single-speaker splits for LJSpeech, THCHS-30 or CSS10 Mandarin (`css10`, speaker label `Jing`). CSS10 uses the Chinese transcript and ignores the error-prone pinyin column. |
| `scripts/verify_split.py` | Assert split disjointness (IDs, normalized text, PCM MD5), near-duplicates and distribution balance |
| [Reference fusion design](docs/reference_fusion_design.md) | Weighted conditioning design for standard and streaming decode |
| `scripts/weighted_fusion.py` | In-process monkeypatch for weighted multi-reference conditioning (no runtime edits) |
| `scripts/paper_infer.py` | Batch inference job runner; optional per-reference `aux_weights` |
| `scripts/exp0_ljspeech.py` | Generate the Experiment 0 reference-conditioning job files and manifests |
| `scripts/prepare_gptsovits.py` | Prepare a public-dataset `D_ft` split for GPT-SoVITS v2ProPlus fine-tuning |
| `scripts/train_job.py` | Render/run SoVITS + GPT fine-tuning configs for a prepared run directory |
| `scripts/make_exp0_figure.py` | Render the Experiment 0 summary figure from metrics JSON |
| [Experiment 0 results](docs/06_reference_conditioning_results.md) | Full six-condition table and conclusions on public LJSpeech data |
| [Public dataset split protocol](docs/07_public_dataset_split.md) | Rationale, leakage checks and verification checklist for the five-set split |
| `scripts/tts_server_wrapper.py` | Local inference wrapper that disables per-length cuDNN autotuning and keeps latency stable |
| `scripts/start_tts.sh` | Example launch helper for the local GPT-SoVITS service |
| `scripts/exp_refs_and_sampling.py` | Multi-reference and sampling-preset comparison |
| `docs/01_pipeline.md` | End-to-end workflow: data isolation, filtering, staged acceptance, experiment design |
| `docs/02_pitfalls_and_fixes.md` | Diagnostic playbook from real failure modes |
| `docs/03_evaluation.md` | Objective metrics + blind-listening protocol |
| `docs/04_optimization_playbook.md` | Cost-ordered improvement experiments |
| `docs/05_leak_check.md` | Release hygiene and what is not in this repository |
| `configs/example_config.yaml` | Placeholder inference configuration |
| `examples/README.md` | Smoke-test guide with self-recorded or public-domain audio |

## Requirements

- Linux or WSL, Bash, Python 3.10+.
- A trusted local copy of [GPT-SoVITS](https://github.com/RVC-Boss/GPT-SoVITS) with `api_v2.py` and `GPT_SoVITS/`.
- For training: v2ProPlus-compatible upstream files (`configs/s2v2ProPlus.json`, `configs/s1longer-v2.yaml`), BERT, HuBERT, speaker-verification encoder, language-ID model, and S1/S2 pretrained weights.
- For dataset preparation: NumPy, SciPy, SoundFile, pyloudnorm.
- For figures: matplotlib.
- For inference/evaluation scripts: Python standard library plus the upstream runtime dependencies.
- For the full objective stack: `faster-whisper`, `speechbrain`, `onnxruntime`, `torchaudio`, `pymcd`/`pyworld`/`pysptk`; model cache paths, sources, licenses and normalization rules are documented in [docs/metrics_and_refbank.md](docs/metrics_and_refbank.md).
- One CUDA GPU; the reference runs used a single 8 GB laptop GPU with batch size 2 and mixed precision.

Compatibility was verified against GPT-SoVITS `main` commit `6d51ffc` (2026-11-12). Other revisions may need small interface or template adjustments.

## Quick start

Run everything from the repository root and replace placeholder paths. Keep all private data and model outputs outside the repository.

```bash
export TTS_RUNTIME=/path/to/GPT-SoVITS
export WORK=/path/to/private-work
mkdir -p "$WORK"
python3 -m pip install --no-index --find-links /path/to/wheels numpy scipy soundfile pyloudnorm PyYAML
```

1. **Prepare data** (see `examples/README.md` for the input list format):

```bash
python3 scripts/prepare_dataset.py --manifest "$WORK/input.json" --output "$WORK/clean" --holdout 2
python3 scripts/audit_metrics.py "$WORK/ref.wav"
```

2. **Train** (preview first; stop any running inference service before training):

```bash
python3 scripts/train_wrapper.py all --repo "$TTS_RUNTIME" --dataset-dir "$WORK/clean" \
  --exp-dir "$WORK/run1" --s2-batch 2 --s1-batch 2 --s2-epochs 6 --s1-epochs 8
```

3. **Start the local service** after copying `configs/example_config.yaml` to a private YAML and filling in paired weights and feature directories:

```bash
bash scripts/start_tts.sh "$WORK/infer.yaml" 9880
```

4. **Evaluate** against `holdout.list`; use `--profile` to test explicit GPT+SoVITS combinations:

```bash
python3 scripts/eval_profiles.py --holdout "$WORK/clean/holdout.list" \
  --ref "$WORK/ref.wav" --prompt-text 'The mint by the window grew two new leaves.' --out "$WORK/base"
python3 scripts/exp_refs_and_sampling.py --holdout "$WORK/clean/holdout.list" \
  --refs "$WORK/refs.list" --seed 42 --cut cut0 --interval 0.3 --out "$WORK/grid"
```

Both commands accept repeated `--profile "LABEL=GPT_PATH,VITS_PATH"` arguments. If weight hot-switching fails in your upstream version, restart separate services with separate YAML files instead. See [pipeline](docs/01_pipeline.md), [troubleshooting](docs/02_pitfalls_and_fixes.md), [evaluation](docs/03_evaluation.md) and [optimization playbook](docs/04_optimization_playbook.md).

## Weighted reference fusion

`scripts/paper_infer.py` accepts an optional per-job `aux_weights` list aligned with `[ref_audio] + aux_ref_audio_paths` (primary first, then auxiliaries in order). Weights must be finite, non-negative, have exactly `1 + len(aux_ref_audio_paths)` entries and sum to 1 (tolerance `1e-3`). Omit the field to keep the original equal-weight mean. Fusion happens per reference after the v2Pro speaker projection and PReLU, and is applied to both `decode` and `decode_streaming` via `scripts/weighted_fusion.py`; the shared GPT-SoVITS checkout is not modified.

```json
{"id": "demo", "text": "Example sentence.", "ref_audio": "/path/ref.wav",
 "aux_ref_audio_paths": ["/path/aux1.wav", "/path/aux2.wav"],
 "aux_weights": [0.6, 0.3, 0.1], "out_wav": "/path/out.wav", "seed": 42, "speed": 1.0}
```

```bash
python3 scripts/paper_infer.py /path/jobs.jsonl --results /path/results.jsonl \
  --sovits-epoch 12 --gpt-epoch 20 --device cuda
```

Each result row records the normalized `weights` (or `null` when the default equal mean was used). (If you use a sandboxed coding agent whose shell hides `/dev/dxg`, adapt the command through your own host-side worker; the inference script itself only needs a normal CUDA-visible shell.)

## What the diagnostics found (summary)

- **Reference audio matters for prosody.** Using one neutral reference for every sentence flattened high-arousal lines; rotating references changed duration and energy dynamics. Always quarantine references that overlap the evaluation set.
- **Auxiliary references are averaged, not appended.** In the tested v2ProPlus path, multiple references are combined as a mean of fused conditioning vectors. This can mask emotion and dull timbre; prefer one clean, style-appropriate reference unless you deliberately implement weighted mixing.
- **Segmentation creates breath artifacts.** `cut5` with a 0.3 s gap produced extra breath-like segments at chunk boundaries. `cut0` with a short interval and conservative silence trimming gave more natural pacing.
- **Undertraining hides in epoch counts.** The tested GPT trainer accumulated gradients for four batches per optimizer step and locked the learning rate; eight epochs meant only about 352 updates. Report optimizer steps, not only epochs.
- **Not all checkpoint pairs get evaluated.** Pair every saved semantic checkpoint with an available acoustic checkpoint explicitly; otherwise later epochs can be skipped silently.
- **v5-series weights are inference-oriented in the tested revision.** Fine-tuning stayed on v2ProPlus; a zero-shot turbo model was useful as a pace/evaluation reference but was not directly trainable with the same pipeline.

## Ethics, privacy and license

- Do not commit or publish private audio, transcripts, speaker names, reference clips, fine-tuned weights or inference logs.
- Obtain explicit consent from the speaker and rights holders before training or publishing a voice model; verify data/voice rights for your jurisdiction.
- Label synthetic speech and do not use it for impersonation, fraud or deception.
- Original code and documentation in this repository are released under the [MIT License](LICENSE). GPT-SoVITS and pretrained models are separate projects with their own licenses; see [NOTICE](NOTICE.md).
