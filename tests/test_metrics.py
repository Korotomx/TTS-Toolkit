"""Offline checks using deterministic synthetic signals only."""
import csv
import json
import sys

import numpy as np
import pytest
import soundfile as sf

from scripts import eval_metrics as ev
from scripts import refbank as rb

SR = 16000


def tone(hz):
    return .3 * np.sin(2 * np.pi * hz * np.arange(SR // 2) / SR)


def wav(tmp_path, name, samples):
    path = tmp_path / name
    sf.write(path, samples, SR, subtype="FLOAT")
    return path


def test_pitch_spectrum(tmp_path):
    x = tone(220)
    row = rb.describe(wav(tmp_path, "tone.wav", np.column_stack([x, x])))
    assert row["duration_s"] == .5 and row["sample_rate_hz"] == SR
    assert row["f0_median_hz"] == pytest.approx(220, abs=3)
    assert row["f0_iqr_hz"] < 4
    assert row["centroid_hz"] == pytest.approx(220, abs=10)
    assert 200 <= row["rolloff_hz"] <= 280
    assert row["snr_db"] is None and row["high_freq_ratio"] < .001
    assert row["tilt_db_oct"] < 0


def test_noise_and_breath_proxy(tmp_path):
    noise = np.random.default_rng(45).normal(size=SR // 2)
    x = np.r_[.001 * noise, tone(200), .035 * noise]
    row = rb.describe(wav(tmp_path, "mix.wav", x))
    assert row["noise_floor_dbfs"] == pytest.approx(-60, abs=2)
    assert 40 < row["snr_db"] < 47
    assert .28 < row["silence_ratio"] < .36
    assert .24 < row["breath_ratio"] <= row["weak_broadband_ratio"] < .36
    assert row["dynamic_db"] > 12
    assert rb.describe(wav(tmp_path, "high.wav", tone(5100)))["high_freq_ratio"] > .99


@pytest.mark.parametrize("size", [8, SR])
def test_silence(tmp_path, size):
    row = rb.describe(wav(tmp_path, "silent.wav", np.zeros(size)))
    assert row["silence_ratio"] == 1
    assert row["f0_median_hz"] is row["snr_db"] is row["centroid_hz"] is None
    assert rb.score(row, rb.QUALITY) == 0
    json.dumps(row, allow_nan=False)


def test_bank_config(tmp_path, monkeypatch):
    wav(tmp_path, "a.WAV", tone(240))
    cfg = tmp_path / "config.json"
    cfg.write_text(json.dumps(dict(quality_weights={"activity": 1},
                                   style_fields=["duration_s", "chars_per_s"],
                                   transcripts={"a.WAV": "a b"})))
    monkeypatch.setattr(sys, "argv", ["refbank", str(tmp_path), "--out", str(tmp_path),
                                      "--config", str(cfg)])
    rb.main()
    row = json.loads((tmp_path / "refbank.json").read_text())["rows"][0]
    assert row["quality_score"] == 1
    assert row["style_vector"] == [.5, 4]
    with (tmp_path / "refbank.csv").open() as f:
        assert json.loads(next(csv.DictReader(f))["style_vector"]) == [.5, 4]
    cfg.write_text('{"quality_weights":{"clean":-1}}')
    with pytest.raises(SystemExit):
        rb.main()


def test_corpus(tmp_path, monkeypatch):
    wav(tmp_path, "a.wav", tone(220))
    wav(tmp_path, "b.wav", tone(440))
    wav(tmp_path, "c.wav", np.zeros(4000))
    manifest = tmp_path / "pairs.csv"
    manifest.write_text("gen,gt,ref\na.wav,b.wav,a.wav\nc.wav,a.wav,b.wav\n")
    monkeypatch.setattr(sys, "argv", ["eval", "--manifest", str(manifest),
                                      "--out", str(tmp_path)])
    monkeypatch.setattr(ev.importlib.util, "find_spec", lambda name: None)
    ev.main()
    report = json.loads((tmp_path / "corpus.json").read_text())
    assert report["count"] == 2
    assert all("skipped" in s for s in report["optional"].values())
    with (tmp_path / "corpus.csv").open() as f:
        metrics = {r["metric"]: r for r in csv.DictReader(f)}
    assert metrics["abs_gt_f0_st"]["n"] == "1"
    assert float(metrics["abs_gt_f0_st"]["mean"]) == pytest.approx(12, abs=.3)
    assert float(metrics["abs_ref_f0_st"]["mean"]) == 0
    assert metrics["abs_gt_duration_s"]["n"] == "2"


def test_optional_adapters_and_pooling(tmp_path):
    path = wav(tmp_path, "test.wav", np.zeros(400))
    models = {"asr": lambda _: "a", "secs": lambda _: np.array([0., 1.])}
    rows = [ev.compare([path]*3, t, models) for t in ["a", "a b c", ""]]
    assert rows[0]["secs_ref"] == 1
    assert rows[2]["asr_error"] and rows[2]["wer"] is None
    metric = next(m for m in ev.summarize(rows) if m["metric"] == "cer")
    assert metric["mean"] == pytest.approx(1/3)
    assert metric["pooled_rate"] == .5
    assert ev.error_counts("abc", "bcd") == (2, 3)
