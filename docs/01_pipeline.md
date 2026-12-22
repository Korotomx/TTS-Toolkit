# From recordings to an interpretable comparison

Write down the question first. For example: "Holding the acoustic weights fixed, does training the semantic model two more epochs improve question endings?" That determines which checkpoints to save, which sentences to reserve and what to listen for. Runnable commands are in the [README](../README.md).

## 1. Separate data by purpose first

Group slices, re-recordings and alternate readings of the same long recording. Seal the final test set by group first, create a separate reference pool, and only give the rest to the cleaning script. Keep all paths and transcripts outside the repository. Each clip must contain one speaker; check pronunciation, pauses and endings sentence by sentence and remove background voices, sudden reverb changes and truncation.

The cleaning script stratifies holdout by source, punctuation, character count and duration. It tries to cover every stratum, but the same source can still appear across splits. It can detect normalized-duplicate text and identical processed PCM, but cannot guarantee detection of speed-shifted copies or partial overlap. Run another intersection check on the original recording time ranges. Treat the holdout used for tuning as a development set; open the final test set only after the plan is frozen.

## 2. Inspect what gets dropped

Run `--dry-run` first to see the rejection-reason distribution. The script averages multi-channel audio, trims 20 ms frames at both ends, and keeps about 100 ms margin. Defaults keep clips of 1.5–12 s, 0.8–7.5 Chinese characters/s, at least two characters. Clips with peak >= 0.995 or fewer than 30% of frames above RMS 0.01 are rejected. Low level and anti-phase stereo can cause false rejections.

Accepted clips become 32 kHz mono PCM16, targeting -16 LUFS with a roughly -1 dBTP peak ceiling; quiet clips may not reach the target. Spot-check soft passages, plosives and end-of-sentence breath. After the final output, trace the reporting indices (1-based) back to the original manifest and count retention by category. Keep the report and private snapshots of both lists.

## 3. Accept each stage separately

| Stage | Actual work | Check before continuing |
| --- | --- | --- |
| prep | text + BERT -> HuBERT + resample -> speaker embedding -> discrete semantics | all four feature directories exist for every item; key sets of text/semantic tables equal the training list |
| s2 | train acoustic generator and discriminator | checkpoint step pairs match; exported generator weights are non-empty |
| s1 | train text-to-semantic GPT | check loader's actual item count, optimizer update count, usable checkpoint per epoch |
| inference | explicitly pair S1 and S2 | exclusive local service; test a short sentence first; verify the response decodes and is complete |

`all` runs the first three stages in order. After interruption, rerun individual stages. For resume, keep the original experiment directory and batch size, add `--s1-resume` or `--s2-resume`, and set epochs to the target total. Continue only after verifying restored steps. Start a new directory when data, base model, upstream version or batch size changes. The data fingerprint covers only the training list and its audio.

## 4. Design comparisons

1. Synthesize the same dev sentences with the base model and a fine-tuned pair; fix reference, segmentation, interval, speed and seed. Record failure count for every condition.
2. Fix S2 and add each S1 epoch explicitly. Then fix the chosen S1 and compare S2 epochs. Keep a common control so two factors do not change together.
3. Fix weights and rotate one reference at a time. Compare under one sampling preset, then compare presets under the same reference. Use one reference per request; multiple references are for grouped experiments here.
4. Re-test candidates with new seeds and run blind listening per [evaluation](03_evaluation.md). Record upstream version, environment, model-file digests, list versions, request parameters and failed samples in the private workspace.
