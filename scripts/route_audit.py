"""Offline Rule-Style retrieval audit for the LJSpeech Exp0 CSVs."""
import argparse
import csv
import json
import math
import random
from collections import Counter
from pathlib import Path
from statistics import fmean, median, quantiles


def index(pairs):
    result = {}
    for path, value in pairs:
        key = Path(path).stem
        if not key or key in result:
            raise ValueError("Missing or duplicate utterance ID")
        result[key] = value
    if not result:
        raise ValueError("Empty input")
    return result


def manifest(path):
    with path.open(encoding="utf-8") as stream:
        return index((wav, "".join(text.split())) for wav, _, _, text in
                     (line.strip().split("|", 3) for line in stream))


def number(row, name):
    value = float(row[name])
    if not math.isfinite(value):
        raise ValueError(f"Nonfinite {name}")
    return value


def style(row, text, prefix=""):
    def get(field):
        return number(row, prefix + field)

    if not text or get("duration_s") <= 0 or get("f0_median_hz") <= 0:
        raise ValueError("Invalid text, duration or pitch")
    return (12 * math.log2(get("f0_median_hz")), get("f0_iqr_hz"),
            get("dynamic_db"), len(text) / get("duration_s"), get("centroid_hz"))


def scale(values):
    q1, center, q3 = quantiles(values, n=4, method="inclusive")
    width = (q3 - q1) / 1.349 + 1e-6
    return lambda x: max(-3.5, min(3.5, (x - center) / width))


def query(text):
    emphasis = float("!" in text)
    question = float("?" in text)
    long = len(text) >= 100
    pause = any(c in text for c in ",;:")
    return (max(question, .5 * emphasis), max(emphasis, .5 * question, .5 * long),
            .5 * emphasis, -.5 if pause else .5 * long, .5 * emphasis)


def route(bank, refs, tests):
    if bank.keys() != refs.keys() or refs.keys() & tests.keys():
        raise ValueError("RefBank must match D_ref and be disjoint from D_test")
    eligible = [k for k, r in sorted(bank.items())
                if 2.5 <= number(r, "duration_s") <= 8 and number(r, "clip_ratio") == 0
                and 0 <= number(r, "silence_ratio") <= .55]
    if len(eligible) < 2:
        raise ValueError("Need at least two admitted references")
    raw = {k: style(r, refs[k]) for k, r in bank.items()}
    scales = [scale([raw[k][i] for k in eligible]) for i in range(5)]

    def normalize(values):
        return tuple(f(x) for f, x in zip(scales, values, strict=True))

    vectors = {k: normalize(v) for k, v in raw.items()}
    fields = ("snr_db", "noise_floor_dbfs", "breath_ratio")
    transforms = [scale([number(bank[k], f) for k in eligible]) for f in fields]
    quality = {}
    for k in eligible:
        snr, floor, breath = (fn(number(bank[k], f)) for fn, f in zip(transforms, fields))
        quality[k] = (snr - floor - breath) / 3
    pool = [k for k in eligible if quality[k] >= 0]
    if not pool:
        raise ValueError("Empty quality pool")
    rate = median(raw[k][3] for k in eligible)

    def select(text):
        target = query(text)
        duration = min(8, max(2.5, len(text) / rate))

        def score(k):
            penalty = abs(math.log(float(bank[k]["duration_s"]) / duration))
            return .35 * quality[k] - .45 * math.dist(vectors[k], target) - .05 * penalty

        return max(pool, key=score)

    choices = {k: select(tests[k]) for k in sorted(tests)}
    return choices, vectors, normalize, pool, len(eligible)


def audit(root):
    data = root / "data/manifests/ljspeech"
    refs, tests = (manifest(data / name) for name in ("D_ref.list", "D_test.list"))
    exp = root / "experiments"
    with (exp / "exp0_refbank_v2/ljspeech/refbank.csv").open(encoding="utf-8") as stream:
        bank = index((r["path"], r) for r in csv.DictReader(stream))
    choices, vectors, normalize, pool, admitted = route(bank, refs, tests)

    # Open held-out acoustics only after every choice is fixed.
    with (exp / "exp0_ljspeech/full200/B0/utterances.csv").open(encoding="utf-8") as stream:
        gt = index((r["gt"], r) for r in csv.DictReader(stream))
    fixed = {Path(r["ref"]).stem for r in gt.values()}
    if gt.keys() != tests.keys() or len(fixed) != 1 or not fixed <= refs.keys():
        raise ValueError("Expected exact test coverage and one known B0 reference")
    b0 = fixed.pop()
    distances = []
    for k in choices:
        target = normalize(style(gt[k], tests[k], "gt_"))
        distances.append({r: math.dist(target, vectors[r]) for r in pool + [b0]})

    picks = list(choices.values())
    counts = Counter(picks)
    observed = sum(d[r] for d, r in zip(distances, picks))
    shuffled = fmean(fmean(d[r] for r in picks) for d in distances)
    rng = random.Random(42)
    hits = 0
    for _ in range(10000):
        rng.shuffle(picks)
        hits += sum(d[r] for d, r in zip(distances, picks)) <= observed
    return dict(n=len(gt), references=len(refs), admitted=admitted, pool=len(pool),
                b0_in_pool=b0 in pool, distinct=len(counts), most_used=max(counts.values()),
                mean_distance=dict(b0=fmean(d[b0] for d in distances),
                                   uniform=fmean(fmean(d[r] for r in pool) for d in distances),
                                   routed=observed / len(gt), shuffled=shuffled),
                permutation_p_lower=(hits + 1) / 10001)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Parent of data/ and experiments/")
    print(json.dumps(audit(parser.parse_args().root), indent=2, allow_nan=False))
