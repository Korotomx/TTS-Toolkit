#!/usr/bin/env python3
"""从 JSON 数组读取 wav、text 和可选 source，筛选并分层留出单说话人中文语料。"""
import hashlib
import unicodedata
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import random
import re
import tempfile

RATE = 32000
CEILING = 10 ** (-1.02 / 20)  # 给 PCM16 量化留余量


def rms(x, frame):
    frames = np.pad(x, (0, -len(x) % frame)).reshape(-1, frame)
    return np.sqrt(np.mean(frames ** 2, axis=1))


def peak(x):
    return float(np.max(np.abs(x)))


def clean(path, info, *, min_seconds=1.5):
    text = info["text"]
    count = len(re.findall(r"[\u3400-\u4dbf\u4e00-\u9fff]", text))
    info["chars"] = count
    if re.search(r"[{}<>【】\[\]]|%[sd]|\$\w+", text):
        return "placeholder"
    if not text or count < 2:
        return "empty" if not text else "few_chars"
    if any(c in text for c in "|\r\n\t"):
        return "list_delimiter"
    audio, sr = sf.read(path, always_2d=True)
    if not audio.size or not np.isfinite(audio).all():
        return "invalid_audio"
    info["source_peak"] = peak(audio)
    x = audio.mean(axis=1)
    frame = max(1, round(sr * .02))
    active = np.flatnonzero(rms(x, frame) > 10 ** (-45 / 20))
    if not active.size:
        return "silence"
    start = max(0, active[0] * frame - round(sr * .1))
    x = x[start:(active[-1] + 1) * frame + round(sr * .1)]
    seconds = len(x) / sr
    cps = count / seconds
    voiced = float(np.mean(rms(x, frame) > .01))
    info.update(seconds=seconds, cps=cps, voiced=voiced)
    if seconds > 12:
        return "long"
    if seconds < min_seconds:
        return "short"
    if not .8 <= cps <= 7.5:
        return "slow" if cps < .8 else "fast"
    if info["source_peak"] >= .995:
        return "peak"
    if voiced < .30:
        return "low_voiced"
    g = math.gcd(sr, RATE)
    x = resample_poly(x, RATE // g, sr // g)
    loudness = METER.integrated_loudness(x)
    if not np.isfinite(loudness):
        return "invalid_loudness"
    gain = min(10 ** ((-16 - loudness) / 20), CEILING / peak(resample_poly(x, 4, 1)))
    pcm = np.rint(x * gain * 32768).astype(np.int16)
    tp = peak(resample_poly(pcm.astype(float) / 32768, 4, 1))
    if tp > 10 ** (-1 / 20):
        return "true_peak"
    info.update(lufs=float(loudness + 20 * math.log10(gain)), dbtp=20 * math.log10(tp),
                seconds=len(pcm) / RATE)
    return pcm


def choose(rows, seed, size):
    # 优先覆盖尚未出现的各维度分组，再均衡抽取。随机打破平局。
    rng = random.Random(seed)
    pool = rows.copy()
    rng.shuffle(pool)
    counts = Counter()
    chosen = []
    for _ in range(min(size, max(0, len(pool) - 1))):
        item = max(pool, key=lambda r: sum(1 / (1 + counts[k]) for k in r["strata"]))
        counts.update(item["strata"])
        chosen.append(item)
        pool.remove(item)
    return pool, chosen


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True, help="新的私有目录")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--holdout", type=int, default=20)
    p.add_argument("--min-seconds", type=float, default=1.5)
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    if args.holdout < 1 or not .5 <= args.min_seconds <= 12:
        p.error("留出数须为正，最短时长须在 0.5 至 12 秒之间")
    global np, sf, resample_poly, METER
    try:
        import numpy as np
        import pyloudnorm as pyln
        import soundfile as sf
        from scipy.signal import resample_poly
    except ImportError as exc:
        p.error(f"请先安装 numpy scipy soundfile pyloudnorm ({exc})")
    METER = pyln.Meter(RATE)
    out = args.output.resolve()
    if not args.dry_run:
        if out.exists():
            p.error("请指定尚不存在的输出目录")
        out.parent.mkdir(parents=True, exist_ok=True)
    inputs = json.loads(args.manifest.read_text(encoding="utf8"))
    if not isinstance(inputs, list):
        p.error("清单应为 JSON 数组")
    kept, dropped, texts, clips = [], [], set(), set()
    with tempfile.TemporaryDirectory(dir=None if args.dry_run else out.parent) as tmp:
        dest = Path(tmp) / "clean"
        if not args.dry_run:
            (dest / "wav").mkdir(parents=True)
        for index, row in enumerate(inputs, 1):
            if not isinstance(row, dict) or not all(isinstance(row.get(k), str) for k in ("wav", "text")):
                p.error(f"第 {index} 条缺少 wav 或 text 字符串")
            path = args.manifest.parent / row["wav"]
            name = f"clip_{index}.wav"
            source = str(row.get("source", "default"))
            text = row["text"].strip()
            info = dict(name=name, source=source, text=text)
            result = clean(path, info, min_seconds=args.min_seconds)
            if isinstance(result, str):
                dropped.append(dict(name=name, reason=result))
                continue
            key = "".join(c for c in unicodedata.normalize("NFKC", text).casefold() if c.isalnum())
            digest = hashlib.sha256(result.tobytes()).digest()
            if key in texts or digest in clips:
                dropped.append(dict(name=name, reason="duplicate"))
                continue
            texts.add(key)
            clips.add(digest)
            tone = "question" if re.search("[?？]", text) else "exclaim" if re.search("[!！]", text) else "statement"
            info["strata"] = ["source:" + source, tone, "chars" + str(sum(info["chars"] >= n for n in (8, 20))),
                              "time" + str(sum(info["seconds"] >= n for n in (3, 7)))]
            kept.append(info)
            if not args.dry_run:
                sf.write(dest / "wav" / name, result, RATE, subtype="PCM_16")
        train, hold = choose(kept, args.seed, args.holdout)
        report = dict(speaker="speaker", seed=args.seed, inputs=len(inputs), sources=Counter(i["source"] for i in kept),
                      filtered=Counter(i["reason"] for i in dropped), train=len(train), holdout=len(hold),
                      seconds=sum(i["seconds"] for i in kept), train_seconds=sum(i["seconds"] for i in train),
                      holdout_names=[i["name"] for i in hold], strata=Counter(k for i in hold for k in i["strata"]))
        print(json.dumps(report, ensure_ascii=False, indent=2))
        if args.dry_run:
            return
        if not train or len(hold) != args.holdout:
            p.error("合格样本不足")
        for split, rows in [("train", train), ("holdout", hold)]:
            (dest / (split + ".list")).write_text("".join(
                f'{i["name"]}|speaker|zh|{i["text"]}\n' for i in rows), encoding="utf8")
        report.update(rejected=dropped, accepted=kept)
        (dest / "dataset_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf8")
        dest.rename(out)


if __name__ == "__main__":
    main()
