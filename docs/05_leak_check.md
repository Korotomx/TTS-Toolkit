# Release hygiene check

The published snapshot contains source scripts, configuration examples, documentation, four aggregate charts under `assets/`, the license/notice and ignore rules. Only files in this standalone repository are part of the release.

| Check | Result |
| --- | ---: |
| Unexpected binary, audio/video, model weights or bytecode | 0 |
| Symlinks, private data directories, training artifacts, logs, raw configs | 0 |
| Specified sensitive names or speaker identifiers | 0 |
| Full source transcripts or any continuous 8-character window | 0 |
| Source voice/audio IDs | 0 |
| Personal paths, private directory names, key/token patterns | 0 |

## How it was checked

- Every directory and file was listed and classified. Python compilation, CLI help and Bash syntax were checked; example YAML/JSON parse cleanly. Model filenames required by upstream are generic and the actual model files are not included.
- Comparisons against local manifests, reference configs and experiment results were run outside this repository, with case folding, Unicode NFKC normalization and punctuation/whitespace removal. The scanner and raw comparison sets are not shipped.
- Only aggregate diagnostic numbers are retained. All example sentences are invented; config files contain placeholder paths only. Automatic matching covers known sources and patterns, not every possible paraphrase or novel credential form. Re-run checks whenever content changes.

## Figures

The four PNG charts under `assets/` were generated from aggregate experiment summaries (duration error, silence ratio, training curves, energy dynamics, pause/trim comparisons and cross-evaluation results). They contain no audio, waveform excerpts, speaker names, character names or transcripts.

## Limitations

Real corpus cleaning with third-party audio, GPU training, live service weight switching and human blind listening were not re-run inside this sanitized copy. Upstream version compatibility and voice quality must be verified in an authorized environment.
