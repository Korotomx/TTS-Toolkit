# Troubleshooting playbook

The numbers below come from small-sample experiments on a specific revision. Reproduce symptoms in your own environment before changing settings.

## Emotion sounds flat

**Neutral reference anchoring.** If several weight sets sound like the same slow reading, measure silence ratio and pitch variation of the reference first. Fix weights, sentence and seed, and swap only one reference for a clear, tightly paced sample. In one 4-sentence comparison, average silence ratio fell from 39.2% to 25.4% and from 30.8% to 22.0% across two model groups. Check for dropped words and repeat with several references of the same style.

**Over-aggressive filtering.** One filter kept 377 of 497 clips. Of 69 clips shorter than 1.5 s, 11 contained exclamation marks; among 22 eligible exclamations, 7 were assigned to holdout, leaving only 15/357 in training. Punctuation is only a pointer for listening. Confirm short clips are complete and clean first. Build a new list from approved short clips plus the originally accepted set, then use `--min-seconds 1.0` (applies to the whole list). Check training segment length (one config used ~0.64 s); do not pad to fake length. Freeze the original dev-set members and re-check splits before comparing short-clip recall and listening.

**Placeholder contamination.** If you hear unexplained syllables, compare audio, original text, normalized text and phonemes. Look for braces, angle brackets, format strings and stage directions. Re-transcribe to the actual speech, or drop when uncertain. Re-extract features and check the new text table and random samples. Simply deleting markers can leave missing words in the transcript.

## Scores look too good or curves look odd

**Holdout leakage.** Intersect reference, training and holdout sets by audio digest, normalized text and original recording interval. If 2 of 20 holdout clips were used as references, keep historical aggregate results and also report results on the remaining 18. Validate on independent recordings after selection. Renaming files does not remove leakage.

**Too few GPT updates.** One 357-clip list admitted 355 items. First check samples whose phoneme-count x 25 / semantic-token-count falls outside 3–25 (for the corresponding 25 Hz implementation). Then check optimizer calls. That version had 178 batches per epoch (zero-based), updated only on positive multiples of 4, giving 44 updates/epoch: about 264 for 6 epochs and 352 for 8 epochs. Read step counters and first/last batches in checkpoints; do not confuse batch count with optimizer updates.

**Learning rate change had no effect.** Read each parameter group's actual lr before and after optimizer update and compare with config. The inspected `AR/modules/lr_schedulers.py` overwrote lr to 0.002 internally. Confirm call order and hard-coding, then fix in a separate upstream copy and run a short test with the first few dozen steps plotted. The wrapper does not patch upstream schedulers.

**Epoch 8 was never evaluated.** Pairing checkpoints by identical epoch number dropped S1 epochs 7 and 8 when S2 stopped at epoch 6. Explicitly pair S1 epochs 6/7/8 with the same S2 epoch 6. Verify request counts, successes and actual loaded paths per group.

## Long gaps or uneven pacing

**Segmentation and silence.** One old batch of 10 outputs all ended with exactly 9,600 zero samples (0.3 s at 32 kHz). In another 76-sample run, 3 outputs had severe internal or trailing silence. Count trailing zeros and internal low-energy frames separately. Keep `cut5` and change only the interval; check whether the service clamps the minimum. Restore the original interval and change only to `cut0`, then re-check pause positions and final words. Fixed zero-padding explains only the matching duration. If second-long gaps remain, inspect segment outputs, semantic-sequence length and stop reason, and report failure rate.

**Latency for new lengths.** Time first load, repeat same-length and new-length warm requests separately. In one environment, warm requests with new lengths still took 20–45 s because upstream re-enabled cuDNN benchmark. The wrapper disables it again before each inference call. New-text warm requests in the same environment dropped to 1–2.4 s. Restart to compare; report cold start and warm median/P95; check whether upstream overrides the setting deeper down.

**Reference noise transfer and auxiliary references.** One reference clip carried a -38.3 dB noise floor and 13.45% energy above 8 kHz; synthesized audio inherited a >10 dB higher noise floor. Audit reference clips with waveform checks and trim leading/trailing breaths. In the inspected v2ProPlus path, multiple references are fused by averaging `ge` vectors (`torch.stack(...).mean(0)`), so adding a neutral auxiliary reference can mask emotion and dull timbre; in one measurement spectral centroid dropped from 1642 to 1394 Hz (4–8 kHz share 6.88% -> 5.70%). Prefer one clean, style-appropriate reference unless you explicitly implement weighted mixing.

**Breath-like gaps from chunk boundaries.** `cut5` split one long test sentence into three chunks, and breath-like low-energy segments appeared at chunk starts (weak broadband 1.46 s total); `cut0` with a tight interval reduced it to 0.79 s (original 0.54 s). If trimming is used, keep 0.2–0.4 s pauses and only compress gaps longer than ~1.2 s (keep ellipsis pauses); cap trailing silence above 0.5 s to ~0.25 s; limit peak instead of normalizing everything to full scale.

## Training fails to start

- **Version entry points.** In the inspected revision v5turbo supported inference but had no matching training entry. Check training template, model class and pretrained files match first. This toolkit trains v2ProPlus; evaluate other architectures with an isolated service. Confirm single-request inference before batch runs.
- **8 GB VRAM.** Stop inference; try one GPU, mixed precision, serial stages and batch size 2 per stage. One S2 run of 6 epochs (1,074 steps) peaked around 6.9 GB. If VRAM is short, check other processes and longest clips first, then open a new experiment and drop the failing stage's batch to 1. Run the longest batch and save point end-to-end and recompute effective update count.
