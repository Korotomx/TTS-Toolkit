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
- For inference/evaluation scripts: Python standard library plus the upstream runtime dependencies.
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
