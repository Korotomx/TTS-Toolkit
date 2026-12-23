"""Extract offline reference descriptors from a WAV directory."""
import argparse
import csv
import json
import math
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

QUALITY = {"clean": 0.5, "activity": 0.3, "headroom": 0.2}
STYLE = ["f0_median_hz", "f0_iqr_hz", "dynamic_db", "centroid_hz",
         "tilt_db_oct", "silence_ratio", "breath_ratio"]


def read_audio(path: Path):
    x, sr = sf.read(path, always_2d=True)
    if not x.size or sr < 2000 or not np.isfinite(x).all():
        raise ValueError(f"Invalid, empty or low-rate audio: {path}")
    return x.mean(axis=1), sr


def describe(path: Path, chars=None) -> dict:
    x, sr = read_audio(path)
    win, hop = round(sr * .025), round(sr * .010)
    frames = np.lib.stride_tricks.sliding_window_view(
        np.pad(x, (0, max(0, win - len(x)))), win)[::hop]
    power = np.mean(frames ** 2, axis=1)
    db = 10 * np.log10(np.maximum(power, 1e-12))
    floor, p95 = np.percentile(db, [10, 95])
    active = db > max(-45, p95 - 26)
    duration = len(x) / sr
    row = dict(duration_s=duration, sample_rate_hz=sr, noise_floor_dbfs=float(floor),
               snr_db=None, silence_ratio=float((~active).mean()),
               clip_ratio=float((np.abs(x) >= .99).mean()),
               chars_per_s=None if chars is None else chars / duration,
               breath_ratio=0., weak_broadband_ratio=0., high_freq_ratio=None,
               f0_median_hz=None, f0_iqr_hz=None, f0_range_hz=None,
               dynamic_db=None, centroid_hz=None, tilt_db_oct=None, rolloff_hz=None)
    if not active.any():
        return row
    if (~active).any():
        row["snr_db"] = float(10 * np.log10(
            power[active].mean() / max(power[~active].mean(), 1e-12)))
    lo, hi = np.percentile(db[active], [10, 95])
    row["dynamic_db"] = float(hi - lo)

    # Center pYIN windows on the same timestamps as the RMS frames.
    length = 2 * round(.025 * sr)
    pitched = np.zeros(len(db), dtype=bool)
    if len(x) >= length:
        start = length // 2 - win // 2
        padded = np.pad(x, (start, length))
        f0, voiced, _ = librosa.pyin(
            padded[:length + (len(db)-1)*hop], sr=sr, fmin=65, fmax=550,
            frame_length=length, hop_length=hop, center=False)
        pitched = voiced & active & np.isfinite(f0)
        if pitched.sum() >= 5:
            a, q1, med, q3, b = np.percentile(f0[pitched], [0, 25, 50, 75, 100])
            row.update(f0_median_hz=float(med), f0_iqr_hz=float(q3-q1),
                       f0_range_hz=float(b-a))

    mag = np.abs(np.fft.rfft(frames[active] * np.hanning(win)))
    freq = np.fft.rfftfreq(win, 1/sr)
    energy = mag ** 2
    total = np.maximum(energy.sum(axis=1), 1e-24)
    row["centroid_hz"] = float(np.median((mag * freq).sum(axis=1) /
                                         np.maximum(mag.sum(axis=1), 1e-12)))
    idx = np.argmax(energy.cumsum(axis=1) >= .85 * total[:, None], axis=1)
    row["rolloff_hz"] = float(np.median(freq[idx]))
    if sr > 8000:
        row["high_freq_ratio"] = float(np.mean(
            energy[:, freq >= 4000].sum(axis=1) / total))
    band = (freq >= 100) & (freq <= 8000)
    octaves = np.log2(freq[band])
    centered = octaves - octaves.mean()
    levels = 20 * np.log10(np.maximum(mag[:, band], 1e-12))
    row["tilt_db_oct"] = float(np.median(
        (levels * centered).sum(axis=1) / np.sum(centered ** 2)))
    ps = np.maximum(energy[:, band], 1e-24)
    flat = np.exp(np.log(ps).mean(axis=1)) / ps.mean(axis=1)
    weak = (db[active] <= hi - 10) & (flat >= .2)
    row["weak_broadband_ratio"] = float(weak.sum() / len(db))
    row["breath_ratio"] = float((weak & ~pitched[active]).sum() / len(db))
    return row


def score(row, weights):
    components = {
        "clean": float(np.clip((-row["noise_floor_dbfs"] - 25) / 40, 0, 1)),
        "activity": 1 - row["silence_ratio"],
        "headroom": max(0, 1 - 100 * row["clip_ratio"]),
    }
    return (sum(components[k] * v for k, v in weights.items()) /
            sum(weights.values()) if components["activity"] else 0.)


def write_results(out: Path, stem: str, rows: list, **metadata):
    out.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(dict(metadata, rows=rows), indent=2, ensure_ascii=False,
                         allow_nan=False)
    (out / f"{stem}.json").write_text(payload + "\n", encoding="utf-8")
    with (out / f"{stem}.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v) if isinstance(v, list) else v
                             for k, v in row.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--config", type=Path)
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text(encoding="utf-8")) if args.config else {}
    weights = cfg.get("quality_weights", QUALITY)
    style = cfg.get("style_fields", STYLE)
    if (not isinstance(weights, dict) or set(weights) - QUALITY.keys()
            or any(type(v) not in (int, float) or not math.isfinite(v) or v < 0
                   for v in weights.values()) or not 0 < sum(weights.values()) < math.inf):
        parser.error("Invalid quality_weights")
    rows = []
    for path in sorted(args.directory.rglob("*")):
        if path.is_file() and path.suffix.lower() == ".wav":
            key = path.relative_to(args.directory).as_posix()
            text = cfg.get("transcripts", {}).get(key)
            row = describe(path, len("".join(text.split())) if text else None)
            if not isinstance(style, list) or not style or not set(style) <= row.keys():
                parser.error("Invalid style_fields")
            rows.append(dict(path=key, **row, quality_score=score(row, weights),
                             style_vector=[row[k] for k in style]))
    if not rows:
        parser.error("No WAV files found")
    write_results(args.out, "refbank", rows, quality_weights=weights, style_fields=style)


if __name__ == "__main__":
    main()
