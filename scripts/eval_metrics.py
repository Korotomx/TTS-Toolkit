"""Compare generated WAVs with same-text GT and conditioning references."""
import argparse
import csv
import importlib.util
import math
from functools import lru_cache
from pathlib import Path

import numpy as np

if __package__:
    from .refbank import describe, read_audio, write_results
else:
    from refbank import describe, read_audio, write_results


def error_counts(target, prediction):
    """Levenshtein distance and denominator, with linear scratch space."""
    prev = list(range(len(prediction) + 1))
    for i, a in enumerate(target, 1):
        cur = [i]
        for j, b in enumerate(prediction, 1):
            cur.append(min(cur[-1] + 1, prev[j] + 1, prev[j-1] + (a != b)))
        prev = cur
    return prev[-1], len(target)


def at_16k(path):
    from scipy.signal import resample_poly
    x, sr = read_audio(path)
    gcd = math.gcd(sr, 16000)
    return resample_poly(x, 16000 // gcd, sr // gcd).astype("float32")


def speaker_model(directory):
    import torch
    from transformers import AutoFeatureExtractor, Wav2Vec2ForXVector

    extractor = AutoFeatureExtractor.from_pretrained(directory, local_files_only=True)
    model = Wav2Vec2ForXVector.from_pretrained(directory, local_files_only=True).eval()

    @lru_cache(maxsize=64)
    @torch.inference_mode()
    def embed(path):
        inputs = extractor(at_16k(path), sampling_rate=16000, return_tensors="pt")
        return torch.nn.functional.normalize(model(**inputs).embeddings, dim=-1)[0]
    return embed


def asr_model(directory):
    from faster_whisper import WhisperModel

    if not (directory / "tokenizer.json").is_file():
        raise ValueError("Local Whisper directory needs tokenizer.json")
    model = WhisperModel(str(directory), device="cpu", compute_type="int8",
                         local_files_only=True)

    def transcribe(path):
        segments, _ = model.transcribe(at_16k(path), beam_size=1)
        return "".join(s.text for s in segments)
    return transcribe


def optional_metrics(args, has_text):
    status, models = {}, {}
    for name, packages, directory, loader, flag in [
        ("secs", ["torch", "transformers"], args.speaker_model, speaker_model, "--speaker-model"),
        ("asr", ["faster_whisper"], args.asr_model, asr_model, "--asr-model"),
    ]:
        reasons = [f"missing {p}" for p in packages if not importlib.util.find_spec(p)]
        if not directory or not directory.is_dir():
            reasons.append(f"need local {flag} directory")
        if name == "asr" and not has_text:
            reasons.append("need transcript column or --text")
        if reasons:
            status[name] = "skipped: " + ", ".join(reasons)
        else:
            try:
                models[name] = loader(directory)
                status[name] = "enabled"
            except Exception as exc:
                status[name] = f"skipped: {type(exc).__name__}: {exc}"
    if importlib.util.find_spec("pymcd"):
        try:
            from pymcd.mcd import Calculate_MCD
            models["mcd"] = Calculate_MCD(MCD_mode="dtw")
            status["mcd"] = "enabled"
        except Exception as exc:
            status["mcd"] = f"skipped: {exc}"
    else:
        status["mcd"] = "skipped: missing pymcd (WORLD/SPTK backend)"
    mos = [p for p in ("utmos", "utmosv2") if importlib.util.find_spec(p)]
    status["utmos"] = ("skipped: no offline checkpoint adapter for " + ", ".join(mos)
                       if mos else "skipped: missing utmos or utmosv2 and local checkpoint")
    return status, models


def compare(paths, text, models, extract=describe):
    gen, gt, ref = paths
    features = [extract(p) for p in paths]
    row = {}
    for name, path, values in zip(("gen", "gt", "ref"), paths, features):
        row[name] = str(path)
        row.update({f"{name}_{k}": v for k, v in values.items() if k != "chars_per_s"})
    for label, other in zip(("gt", "ref"), features[1:]):
        for k, value in features[0].items():
            if k in ("sample_rate_hz", "chars_per_s"):
                continue
            valid = value is not None and other[k] is not None
            row[f"abs_{label}_{k}"] = abs(value - other[k]) if valid else None
        a, b = features[0]["f0_median_hz"], other["f0_median_hz"]
        row[f"abs_{label}_f0_st"] = abs(12 * math.log2(a/b)) if a and b else None

    row.update(secs_ref=None, secs_gt=None, cer=None, wer=None, mcd_db=None)
    for name, model in models.items():
        row[name + "_error"] = ""
        try:
            if name == "secs":
                emb = model(gen)
                row["secs_ref"] = float(emb @ model(ref))
                row["secs_gt"] = float(emb @ model(gt))
            elif name == "mcd":
                row["mcd_db"] = float(model.calculate_mcd(str(gt), str(gen)))
            elif name == "asr":
                if not text.strip():
                    row["asr_error"] = "missing transcript"
                    continue
                pred = model(gen)
                for metric, tokenize in [("cer", lambda s: "".join(s.split())),
                                         ("wer", str.split)]:
                    errors, n = error_counts(tokenize(text), tokenize(pred))
                    row[metric] = errors / n
                    row[metric + "_errors"], row[metric + "_units"] = errors, n
        except Exception as exc:
            row[name + "_error"] = f"{type(exc).__name__}: {exc}"
    for key in ("cer", "wer"):
        row.setdefault(key + "_errors", None)
        row.setdefault(key + "_units", None)
    row["nonfinite"] = ""
    for k, v in row.items():
        if isinstance(v, float) and not math.isfinite(v):
            row[k] = None
            row["nonfinite"] += k + " "
    return row


def summarize(rows):
    result = []
    for k, first in rows[0].items():
        if isinstance(first, str):
            continue
        values = [r[k] for r in rows if r[k] is not None]
        micro = None
        if k in ("cer", "wer") and values:
            micro = (sum(r[k + "_errors"] or 0 for r in rows) /
                     sum(r[k + "_units"] or 0 for r in rows))
        result.append(dict(metric=k, n=len(values),
                           mean=float(np.mean(values)) if values else None,
                           pooled_rate=micro))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--manifest", type=Path)
    inputs.add_argument("--gen", type=Path)
    parser.add_argument("--gt", type=Path)
    parser.add_argument("--ref", type=Path)
    parser.add_argument("--text", default="")
    parser.add_argument("--speaker-model", type=Path)
    parser.add_argument("--asr-model", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.manifest:
        if args.gt or args.ref or args.text:
            parser.error("Use manifest columns for gt, ref and transcript")
        jobs = []
        with args.manifest.open(encoding="utf-8-sig", newline="") as f:
            for i, r in enumerate(csv.DictReader(f), 2):
                if not all(r.get(k) for k in ("gen", "gt", "ref")):
                    parser.error(f"Missing gen, gt or ref at row {i}")
                jobs.append(([args.manifest.parent / r[k] for k in ("gen", "gt", "ref")],
                             r.get("transcript") or ""))
        if not jobs:
            parser.error("Empty manifest")
    else:
        if not args.gt or not args.ref:
            parser.error("--gen requires --gt and --ref")
        jobs = [([args.gen, args.gt, args.ref], args.text)]
    status, models = optional_metrics(args, any(t.strip() for _, t in jobs))
    for name, message in status.items():
        print(name, message)
    extract = lru_cache(maxsize=256)(describe)
    rows = [compare(paths, t, models, extract) for paths, t in jobs]
    write_results(args.out, "utterances", rows, optional=status)
    write_results(args.out, "corpus", summarize(rows), optional=status, count=len(rows))


if __name__ == "__main__":
    main()
