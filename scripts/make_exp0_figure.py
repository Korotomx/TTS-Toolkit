#!/usr/bin/env python3
"""Render the Experiment 0 reference-conditioning summary figure from metrics JSON.

Usage:
  python scripts/make_exp0_figure.py --data-dir /path/to/exp0_ljspeech/full200 \
      --out assets/exp0_reference_fusion.png
"""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

CONDS = ["B0", "B2a", "B2c", "B3a80", "B3a50", "B3c80"]
LABELS = {
    "B0": "B0\nsingle ref",
    "B2a": "B2a\nequal + noisy aux",
    "B2c": "B2c\nequal + clean aux",
    "B3a80": "B3a80\n0.8/0.1/0.1 + noisy",
    "B3a50": "B3a50\n0.5/0.25/0.25 + noisy",
    "B3c80": "B3c80\n0.8/0.1/0.1 + clean",
}
COLORS = {
    "B0": "#6b7280",
    "B2a": "#d97706",
    "B2c": "#2563eb",
    "B3a80": "#059669",
    "B3a50": "#93c5fd",
    "B3c80": "#7c3aed",
}


def load_metrics(data_dir: Path):
    out = {k: {} for k in ["noise_floor_dbfs", "weak_broadband_ratio", "f0_range_hz", "wer"]}
    for c in CONDS:
        corpus = json.loads((data_dir / c / "corpus.json").read_text())
        dsp = {r["metric"]: r["mean"] for r in corpus["rows"]}
        out["noise_floor_dbfs"][c] = dsp["gen_noise_floor_dbfs"]
        out["weak_broadband_ratio"][c] = dsp["gen_weak_broadband_ratio"]
        out["f0_range_hz"][c] = dsp["gen_f0_range_hz"]
        full = json.loads((data_dir / f"eval_full_{c}" / "summary.json").read_text())
        wer = next(r for r in full["summary"] if r["metric"] == "wer")
        out["wer"][c] = wer["pooled_rate"]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="/mnt/d/tts_paper/experiments/exp0_ljspeech/full200")
    ap.add_argument("--out", default="assets/exp0_reference_fusion.png")
    args = ap.parse_args()
    m = load_metrics(Path(args.data_dir))
    x = np.arange(len(CONDS))
    panels = [
        ("noise_floor_dbfs", "Noise floor (dBFS)  ↓", "{}"),
        ("weak_broadband_ratio", "Weak-broadband ratio  ↓", "{:.3f}"),
        ("f0_range_hz", "F0 range (Hz)  ↑", "{:.0f}"),
        ("wer", "WER (pooled)  ↓", "{:.3f}"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.2), dpi=150)
    for ax, (key, title, fmt) in zip(axes.flat, panels):
        vals = [m[key][c] for c in CONDS]
        bars = ax.bar(x, vals, color=[COLORS[c] for c in CONDS], width=0.72)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels([LABELS[c] for c in CONDS], fontsize=8)
        ax.grid(axis="y", alpha=0.25)
        ax.set_axisbelow(True)
        lo, hi = min(vals), max(vals)
        pad = (hi - lo) * 0.18 or abs(hi) * 0.05
        ax.set_ylim(lo - pad if key != "noise_floor_dbfs" else min(lo, hi) - pad, hi + pad)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v, fmt.format(v),
                    ha="center", va="bottom" if v >= 0 else "top", fontsize=7.5)
    fig.suptitle("LJSpeech D_test (n=200): reference-conditioning ablations  (GPT-SoVITS v2ProPlus, seed 42)",
                 fontsize=12, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    print("wrote", out)


if __name__ == "__main__":
    main()
