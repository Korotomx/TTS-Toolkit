"""论文公开语料单说话人划分。使用 Python 标准库读取 PCM WAV。

python scripts/prepare_public_dataset.py ljspeech --emit-list
python scripts/prepare_public_dataset.py thchs30 --speaker A2
"""
import argparse
import hashlib
import json
import random
import re
import unicodedata
from statistics import quantiles
import wave
from collections import Counter, defaultdict
from pathlib import Path

BASE = Path("/mnt/d/tts_paper/data")
ROOTS = {"ljspeech": "LJSpeech-1.1", "thchs30": "data_thchs30"}
LICENSES = {
    "ljspeech": "[LJSpeech](https://keithito.com/LJ-Speech-Dataset/) 在美国属于公有领域。",
    "thchs30": "[THCHS-30](https://www.openslr.org/18/) 采用 Apache-2.0 许可。",
}
NAMES = ("D_ft", "D_ref", "D_gate", "D_val", "D_test")
QUOTAS = {"ljspeech": (300, 200, 150, 80, 200), "thchs30": (100, 30, 30, 20, 58)}
ALT = (137, 271)


def normalize(text, chinese=False):
    words = unicodedata.normalize("NFKC", text).split()
    return ("" if chinese else " ").join(words)


def valid(text):
    return (any(c.isalnum() for c in text)
            and not re.fullmatch(r"unk|unknown|null|none|nan|n/a|sil|noise|placeholder|[<\[].*?[>\]]", text, re.I)
            and "|" not in text)


def punct(text):
    return bool(re.search(r"[,.;:!?，。；：！？、…]", text))


def inspect_audio(path):
    digest = hashlib.md5()
    with wave.open(str(path)) as w:
        sr = w.getframerate()
        while block := w.readframes(65536):
            digest.update(block)
        if w.tell() != w.getnframes():
            raise ValueError(f"音频截断 {path}")
        return w.tell() / sr, sr, digest.hexdigest()


def candidates(root, dataset, speaker):
    if dataset == "ljspeech":
        for line in (root / "metadata.csv").read_text(encoding="utf-8-sig").splitlines():
            uid, raw, norm = line.split("|")
            yield root / "wavs" / (uid + ".wav"), raw, normalize(norm), "LJ"
        return
    folders = [root / "data", root / "train"]
    if not any(d.is_dir() for d in folders):
        folders = [root]
    paths = [p for d in folders for p in sorted(d.glob("*_*.wav"))]
    counts = Counter(uid.split("_")[0] for uid in sorted({p.stem for p in paths}))
    if not counts or (speaker and speaker not in counts):
        raise ValueError(f"找不到 THCHS 说话人 {speaker}")
    speaker = speaker or counts.most_common(1)[0][0]
    for path in paths:
        if path.stem.split("_")[0] != speaker:
            continue
        for ext in (".wav.trn", ".trn"):
            trn = path.with_suffix(ext)
            if trn.exists():
                raw = trn.read_text(encoding="utf-8-sig").partition("\n")[0]
                yield path, raw, normalize(raw, True), speaker
                break


def clean(root, dataset, speaker):
    ids, texts, audio = set(), set(), set()
    rows = []
    for path, raw, text, spk in candidates(root, dataset, speaker):
        key = hashlib.sha256(text.casefold().encode()).digest()
        if path.stem in ids or key in texts or not valid(text):
            continue
        duration, sr, md5 = inspect_audio(path)
        if not 1.5 <= duration <= 12 or md5 in audio:
            continue
        ids.add(path.stem)
        texts.add(key)
        audio.add(md5)
        rows.append(dict(id=path.stem, wav=str(path), text=text, text_raw=raw,
                         duration_s=duration, sr=sr, speaker=spk, source=path.parent.name))
    return rows


def allocate(weights, n):
    total = sum(weights)
    if n > total:
        raise ValueError(f"清洗去重后仅 {total} 条，需要 {n} 条，请调整 --splits")
    parts = [w * n // total for w in weights]
    order = sorted(range(len(weights)), key=lambda i: weights[i] * n % total, reverse=True)
    for i in order[:n - sum(parts)]:
        parts[i] += 1
    return parts


def bounds(rows):
    return quantiles([r["duration_s"] for r in rows], n=3, method="inclusive")


def bucket(row, cuts):
    return sum(row["duration_s"] > cut for cut in cuts)


def stratify(rows, sizes, seed, cuts, english):
    groups = defaultdict(list)
    for row in sorted(rows, key=lambda r: r["id"]):
        groups[bucket(row, cuts), english and punct(row["text"])].append(row)
    rng = random.Random(seed)
    for group in groups.values():
        rng.shuffle(group)
    result = []
    for name, size in sizes.items():
        amounts = allocate([len(g) for g in groups.values()], size)
        for group, amount in zip(groups.values(), amounts):
            result.extend(dict(group.pop(), split=name) for _ in range(amount))
    return result


def stats(rows, cuts):
    ds = [r["duration_s"] for r in rows]
    return dict(count=len(rows), total_s=round(sum(ds), 6), mean_s=round(sum(ds)/len(ds), 4),
                min_s=min(ds), max_s=max(ds), sample_rates=Counter(r["sr"] for r in rows),
                chars=sum(len(r["text"]) for r in rows),
                punct_rate=sum(punct(r["text"]) for r in rows)/len(rows),
                duration_bins=[sum(bucket(r, cuts) == i for r in rows) for i in range(3)])


def export(rows, dataset, sizes, out, seed, emit):
    if len(rows) < sum(sizes.values()):
        raise ValueError(f"{dataset} 清洗去重后仅 {len(rows)} 条，需要 {sum(sizes.values())} 条，请调整 --splits")
    cuts = bounds(rows)
    pool = stratify(rows, {"pool": sum(sizes.values())}, 42, cuts, dataset == "ljspeech")
    speaker = pool[0]["speaker"]
    for directory, s in [(out, seed)] + [(out/"alt_seeds"/f"seed{i}", i) for i in ALT]:
        directory.mkdir(parents=True, exist_ok=True)
        assigned = stratify(pool, sizes, s, cuts, dataset == "ljspeech")
        data = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in assigned).encode()
        (directory/"manifest.jsonl").write_bytes(data)
        splits = {}
        for name in sizes:
            group = [r for r in assigned if r["split"] == name]
            splits[name] = stats(group, cuts)
            if emit and directory == out:
                lang = "en" if dataset == "ljspeech" else "zh"
                lines = "".join(f'{r["wav"]}|{speaker}|{lang}|{r["text"]}\n' for r in group)
                (out/f"{name}.list").write_text(lines, encoding="utf8")
        summary = dict(dataset=dataset, speaker=speaker, seed=s, pool_seed=42, total=len(pool),
                       eligible=len(rows), duration_cuts_s=cuts, splits=splits,
                       manifest_sha256=hashlib.sha256(data).hexdigest())
        (directory/"split_summary.json").write_text(json.dumps(summary, indent=2)+"\n")
    counts = ",".join(map(str, sizes.values()))
    readme = f"""# {dataset} 单说话人划分 v2

{LICENSES[dataset]} 说话人 {speaker}。清洗后 {len(rows)} 条，抽取 {len(pool)} 条。

|集合|条数|用途|
|---|---:|---|
|D_ft|{sizes['D_ft']}|微调|
|D_ref|{sizes['D_ref']}|独立参考池，不进入微调或 D_test|
|D_gate|{sizes['D_gate']}|门控训练|
|D_val|{sizes['D_val']}|验证和调参|
|D_test|{sizes['D_test']}|最终评测|

LJSpeech 取 normalized，THCHS-30 取标注首行并去空格，合并 data 和 train，优先 data。
文本做 NFKC 和空白规范化，排除空串、占位符，仅保留 1.5–12 秒（含端点）。
全局按文件名、忽略大小写的文本 SHA-256 和 WAV PCM 帧 MD5 去重。

用全部合格录音的时长三分位点（{cuts[0]:.4f}、{cuts[1]:.4f} 秒，边界归左）分层。
LJSpeech 再按是否含逗号、句号、分号、冒号、问号、叹号、顿号或省略号分层。
按比例用最大余数法取整。固定 seed 42 抽池，主划分 seed {seed}，alt_seeds 下 137 和 271 仅重新分配同一池。

`python scripts/prepare_public_dataset.py {dataset} --seed {seed} --splits {counts}{' --speaker '+speaker if dataset=='thchs30' else ''} --emit-list`
"""
    (out/"README.md").write_text(readme, encoding="utf8")
    print(dataset, speaker, sizes, out)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset", choices=ROOTS)
    p.add_argument("--root", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--speaker")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--splits", help=",".join(NAMES))
    p.add_argument("--emit-list", action="store_true")
    args = p.parse_args(argv)
    d = args.dataset
    if d == "ljspeech" and args.speaker:
        p.error("--speaker 仅适用于 THCHS-30")
    try:
        values = QUOTAS[d] if args.splits is None else list(map(int, args.splits.split(",")))
        if len(values) != 5 or min(values) <= 0:
            raise ValueError("--splits 需要五个正整数")
        root = (args.root or BASE/"raw"/ROOTS[d]).resolve()
        rows = clean(root, d, args.speaker)
        export(rows, d, dict(zip(NAMES, values)), args.out or BASE/"manifests"/d,
               args.seed, args.emit_list)
    except (OSError, ValueError, wave.Error, EOFError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
