# Next experiments ordered by cost

Pick one primary target first, e.g. blind preference on question endings. Track dropped words, abnormal silence and inference latency as simultaneous constraints. Each round records changed factor, fixed factors, cost, result and keep/revert decision. Revert if it misses the pre-agreed quality bar.

| Priority | When it is worth doing | Minimal comparison and decision |
|---|---|---|
| 1 Data audit | All models fail on the same set of sentences | Re-listen to error set and an equal-sized normal set. Check transcripts, reference-pool intersection, emotion coverage, head/tail trimming. Fix evaluation inputs first; batch training changes into the next retrain |
| 2 Reference selection | Timbre is close but prosody is always flat | Find clean steady, tight, and strongly varied references, two each. Fix model and sampling; screen with four sentences (24 samples). Keep candidates that stay clear and natural across lengths |
| 3 Segmentation and sampling | Individual sentences drag or repeat | Fix sampling, compare `cut0` vs `cut5`; fix segmentation, compare two intervals. After fixing silence, compare presets and run one-factor ablations on finalists with new seeds |
| 4 Existing checkpoints | Late training is subjectively unstable | Fix one side of the pair and scan the other across epochs. If late checkpoints add misreads without blind-listening gain, use an earlier epoch |
| 5 Data addition and retrain | A behavior is missing across references and seeds | Record short, stressed and question forms at matched device/level. Freeze dev set, base and optimizer-update budget; change only data first, then compare training-step budgets with same data |
| 6 Evaluate architecture ceiling | Cleaning, conditioning and training comparisons plateau | Compare another architecture behind an isolated service; record VRAM, time-to-first-audio, full-sentence latency, trainability and license. If cost exceeds budget, keep current plan and document unsupported styles |

## Split a joint experiment into falsifiable questions

One two-sentence trial changed `cut5` to `cut0`, interval 0.3 to 0.2 s, and baseline to lively at the same time. Average duration changed by -14.1% and +7.1% across two model groups. With few samples and several changed factors, do not claim higher temperature speeds up speech.

| Preset | temperature | top_p | repetition_penalty | top_k |
|---|---:|---:|---:|---:|
| baseline | 0.85 | 0.90 | 1.35 | 15 |
| lively | 0.95 | 0.95 | 1.20 | 15 |

Run the multi-reference script once each with `--cut cut5 --interval 0.3`, `--cut cut0 --interval 0.3`, `--cut cut0 --interval 0.2`, using a new output directory each time. Difference between first two estimates segmentation; between last two estimates interval; between conditions with same segmentation estimates joint sampling. To isolate sampling factors, copy baseline in a private preset dictionary and change one field at a time.

If a reference works only under one preset, test the (reference x preset) pair as a whole. Listen to failures first, then random samples. Final test compares only the locked candidate against the original baseline.

## What to do after the first listening round

- If a long internal gap appears only in `cut5`, check chunk boundaries and start/end breath before changing model weights.
- For trimming, preserve natural 0.2–0.4 s pauses and ellipsis pauses; compress only gaps longer than about 1.2 s and cap trailing silence. Normalize by peak limiting rather than pulling everything to full scale.
- When using multiple references, verify whether the upstream implementation appends or averages conditioning vectors; if it averages with equal weights, interpret timbre changes before attributing them to "more emotion".
- Write down the optimizer-update formula for your trainer: `epochs * ceil(items / batch) / gradient_accumulation`. Epoch counts alone can hide severe under-training.
