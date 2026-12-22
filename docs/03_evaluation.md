# Combine objective measurements with blind listening

First confirm every synthesis and original recording represent the same sentence. Log dropped words, repetitions, empty files and long pauses. Mark samples that decoded successfully but say the wrong content as listening failures; the script's `ok` only means synthesis and measurement completed.

## How to read the tables

`metrics.json` keeps `truth` in manifest order. Each group's `rows` are 1-based. Group names encode model label, reference index and sampling preset. For metrics with valid pairs, `summary` gives count n, mean bias (synthetic minus original) and mean absolute error (MAE). When groups miss different items, recompute on the common successful sentences and list each failure rate.

| Question | Metrics to read | How to avoid misreading |
| --- | --- | --- |
| Slower speech or more silence | total duration, active duration, leading/trailing silence seconds, internal silence ratio | If total duration grows while active duration stays flat, inspect segmentation and zero-padding. If active duration shrinks, check for dropped words |
| Many pauses | 25 ms window, 10 ms hop. Frame RMS <= max(-45, P95-26) dBFS counts as relative silence; also compute absolute -38 dBFS silence | If the two point in opposite directions, check gain and noise floor. 0.30 to 0.25 is a 5 percentage-point drop |
| Pitch offset or flatter melody | per-sentence median F0 via YIN; also P95-P5 semitone range | Same median can still hide opposite question-ending contours. Align and listen to the final syllables |
| Stress/dynamic layering | active-frame dB P95-P10 and P90-P10 | Compare at matched gain; check compression, clipping and breathing. Large range can also be noise |
| Bright vs muffled | up to 200 evenly sampled active frames, Hann window, amplitude-weighted frequency, median across frames | Fix sample rate, microphone and text. Sibilance and bandwidth change centroid too |

F0 uses a 30 ms window, 10 ms hop, default 100–550 Hz, threshold 0.15. Fewer than 5 valid frames returns empty. For low voices check the search range first; laughter, whispers and breath easily lose tracking. Inspect `voiced_ratio` before interpreting results. Script reports median-F0 error in Hz. To compare across pitch ranges, compute `12 * log2(synthetic_median / original_median)` per sentence and average absolute values without filling missing values with zero.

## Two results that are easy to misread

One 10-sentence comparison fixed a neutral reference, seed 42, `cut5` and a 0.3 s interval. The first two rows came from an archive; the last two were run separately; no blind listening was done. Percentage error is mean per-sentence absolute duration difference divided by original duration and must be recomputed from per-sentence data.

| Condition | Duration MAE (s) | Duration MAPE | Mean relative silence ratio |
| --- | ---: | ---: | ---: |
| Base model | 2.33 | 53.1% | 46.1% |
| Fine-tuned S1 epoch 6 | 1.49 | 32.8% | 42.4% |
| Fine-tuned S1 epoch 8 | 1.51 | 33.5% | 41.7% |
| Another inference architecture | 1.21 | 38.9% | 35.5% |
| Original recording | — | — | 26.3% |

The best row in seconds lags in percentage error. Half a second matters more on short sentences; inspect by original-duration bucket. The two fine-tuned epochs differ by 0.02 s; that alone cannot select a checkpoint.

In an earlier 10-sentence pitch audit, mean per-sentence median F0 was 316.4 Hz for the original and 289.4 Hz for epoch 6. Per-sentence absolute error moved from 2.40 to 2.42 semitones from base to epoch 6. Voiced-frame ratio was only about 25–38%. Improved duration does not prove improved pitch fit.

## Actionable blind-listening protocol

1. Have one person make anonymized copies, match loudness, keep every pause, and store a random mapping. Shuffle A/B order per sentence and balance left/right. Insert a few repeat pairs to check scoring consistency.
2. First without the original, log misreads, repetitions, truncations and abnormal pauses. Then with the original sentence, rate timbre similarity, tone and rhythm 1–5 each (1 clearly off, 3 partially close, 5 very close). Ties allowed.
3. Lock scores before unblinding. Summarize per-sentence preference as wins/ties/losses/failures and n; split by length, question and strong emotion. Do not count repeated ratings of one sentence as independent sentences.
4. If improvement appears only on individual sentences, re-test with new seeds and new sentences. Keep untrimmed raw results; treat any post-processing as a separate condition.

## Reference and auxiliary controls

In the tested v2ProPlus path, one neutral reference anchors all outputs to similar pacing. Rotating references changed duration and active-energy dynamics in a 4-sentence test. Auxiliary references are fused by averaging `ge` conditioning vectors; in one measurement adding a neutral auxiliary reference lowered spectral centroid from 1642 to 1394 Hz and 4–8 kHz share from 6.88% to 5.70%. Prefer one clean reference unless explicit weights are implemented and validated. Check reference noise floor and leading/trailing breath before attributing quality problems to the model.
