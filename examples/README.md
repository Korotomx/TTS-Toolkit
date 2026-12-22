# Smoke-test with your own recordings

Record one speaker in a quiet room at a fixed microphone distance, one sentence per file. Authorized or public-domain recordings are fine too if their voice-use terms are verified. The sentences below are invented for testing. Put files in the private workspace defined in the README, as mono 32 kHz 16-bit PCM WAV. The standalone metrics tool also accepts 24/32-bit integer PCM at >= 8 kHz.

## Inference only

Record two independent references, about 4–7 s each. Save them in the workspace root and create UTF-8 `refs.list` with the following columns: relative path, speaker tag, language, exact transcript.

```text
ref.wav|speaker|zh|窗边的薄荷长出了两片新叶子。
second.wav|speaker|zh|沿着湖边的小路慢慢走，就能看到那座木桥。
```

Record two target sentences in the same folder and create `manual.list`.

```text
short.wav|speaker|zh|蓝色的纸盒放在哪一层？
long.wav|speaker|zh|等最后一盘饼干放凉，再把饼干装进铁盒里。
```

Start the service as shown in the README and replace `--holdout` with `"$WORK/manual.list"`. The single-model baseline should produce two results; the cross-reference run should produce 2 sentences x 2 references x 2 presets = 8 results. Add `--dry-run` to inspect the plan without a running service. If audio paths are ambiguous, check for same-named files beside the list and in its `wav` subdirectory.

## Then test cleaning and splitting

Record four more sentences; paths are relative to `$WORK/input.json`. Save this array there:

```json
[
  {"wav":"clips/a.wav","text":"今天下午给书架换了个位置。","source":"room"},
  {"wav":"clips/b.wav","text":"你想先试试哪一种颜色？","source":"room"},
  {"wav":"clips/c.wav","text":"快看，树梢上停着一只小鸟！","source":"room"},
  {"wav":"clips/d.wav","text":"雨停以后，院子里的石板还湿着。","source":"room"}
]
```

Run step 1 in the README. If all four pass, holding out two leaves two training items. If clips are rejected, check `--dry-run` filtered counts, recording level, duration and transcript. A real run writes `wav/`, `train.list`, `holdout.list` and `dataset_report.json`. This tiny set only checks format and splitting. Expand to authorized data, reserve an independent test set, use a fresh output directory and tune holdout size before training.
