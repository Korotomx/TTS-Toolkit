# Does text help choose a single reference?

On LJSpeech Exp0, a training-free rule selected just two references for 200
queries. One accounted for 189 selections (94.5%). The rule improved over
uniform sampling, but almost all of that advantage survived shuffling the
assignments. The data provide little evidence that the text identified which
of those two references fit each utterance.

## Frozen retrieval diagnostic

The endpoint is mean Euclidean distance between a selected **reference** and
the held-out human recording in five robustly scaled coordinates. Lower is
closer. All 200 test IDs matched exactly, with zero dropped pairs.

| Selection | Mean distance |
| --- | ---: |
| Historical Exp0 B0, fixed | 2.49980 |
| Uniform draw from the 58 candidates, exact expectation | 3.22641 |
| Rule-Style top 1 | 2.69339 |
| Random reassignment of the same picks, exact expectation | 2.69386 |

B0 falls outside the duration gate and serves as a historical comparator.
Uniform sampling controls for eligibility. Reassignment additionally controls
for selection frequency, averaging every target against the full multiset of
picks. The observed reduction versus reassignment was 0.00046. A one-sided
permutation test gave **p = 0.4801** (10,000 shuffles, seed 42, count distances
at or below the observed sum, add one to numerator and denominator).
This exploratory test assumes exchangeable assignments across utterances.

## Reproduce from local Exp0 artifacts

Run from the repository root with Python 3.10+ and the standard library.
The example assumes a sibling data and experiments layout. Use a fresh output
directory. No model, GPU or network is required.

```bash
mkdir -p ../experiments/route_audit_ljspeech
python3 -B scripts/route_audit.py .. > ../experiments/route_audit_ljspeech/summary.json
python3 -B -m pytest -q -p no:cacheprovider tests/test_route_audit.py tests/test_prepare_public_dataset.py
```

The inputs under the supplied root are local only.

- `data/manifests/ljspeech/{D_ref,D_test}.list` use the four-field pipe format.
- `experiments/exp0_refbank_v2/ljspeech/refbank.csv` contains the 200 D_ref
  descriptors from [refbank.py](../scripts/refbank.py).
- `experiments/exp0_ljspeech/full200/B0/utterances.csv` supplies the fixed
  reference ID and ground-truth descriptors from [eval_metrics.py](../scripts/eval_metrics.py).
  Generated speech fields are unused.

The script matches WAV stems, rejects duplicate IDs, requires exact split
coverage and checks reference/test disjointness. It opens the evaluation CSV
only after fixing all picks. It prints aggregates only.

## Rules fixed before evaluation

1. Admit 2.5–8 s, zero clipping and at most 55% silence (125 of 200).
   Fit each feature on these 125 only. Subtract the median, divide by
   (inclusive IQR / 1.349 + 1e-6) and clip to ±3.5.
2. Compute Q as (z SNR − z noise floor − z breath ratio) / 3. Keep Q ≥ 0.
3. In order, use 12 log₂(median F0 in Hz), F0 IQR in Hz, dynamic range in dB,
   non-whitespace characters per second including punctuation, and spectral
   centroid in Hz. Apply the same transforms to held-out targets for scoring.
4. Start the text query at zero. A question mark raises pitch to 1 and span
   to 0.5. An exclamation mark raises pitch to 0.5, span to 1, dynamics and
   centroid to 0.5. At 100 or more non-whitespace characters raise span and
   rate to 0.5. Take the maximum for overlapping cues. A comma, semicolon or
   colon overrides rate to −0.5.
5. Estimate duration from character count divided by median admitted rate,
   clamped to 2.5–8 s. Maximize 0.35 Q − 0.45 distance to query −
   0.05 |ln(reference duration / estimate)|. Break ties by ascending stem.

## Scope

This is a reduced A1 retrieval experiment. The cached bank lacks edge breath
and speaker prototype scores. It uses energy-based activity, pYIN pitch,
Hz IQR and character rate as proxies for the protocol features. Uniform
expectation differs from a single seeded B1 draw. No validation tuning,
synthesis, WER, speaker similarity, listening, perturbed bank, learned gate
or cross-language evaluation was performed. Reference proximity alone cannot
establish how a synthesizer transfers prosody. The next useful check is to
test query diversity on a validation split before committing to synthesis.
