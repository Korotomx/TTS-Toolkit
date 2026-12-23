"""Offline unit checks for eval_full_metrics (no real checkpoints)."""
import math

import pytest

from scripts import eval_full_metrics as efm


def test_normalize_text():
    assert efm.normalize_text("  Hello, WORLD!  ") == "hello world"
    assert efm.normalize_text("Don't stop—it's well-known.") == "dont stop its well known"
    assert efm.normalize_text("U.S.A. (1984)") == "u s a 1984"
    assert efm.normalize_text("") == ""


def test_text_scores_wer_cer():
    row = efm.text_scores("In the second place.", "in the second place")
    assert row["wer"] == 0 and row["cer"] == 0
    assert row["wer_units"] == 4 and row["cer_units"] == 16
    row = efm.text_scores("a b c", "a x c c")
    assert row["wer_errors"] == 2 and row["wer_units"] == 3
    assert row["wer"] == pytest.approx(2 / 3)
    assert row["cer_errors"] == 2 and row["cer_units"] == 3
    empty = efm.text_scores("", "hello")
    assert empty["wer"] is None and empty["cer"] is None


def test_summarize_pooled_and_missing():
    rows = [
        {"wer": 0.0, "wer_errors": 0, "wer_units": 10, "secs_gt": 0.9, "errors": ""},
        {"wer": 0.5, "wer_errors": 5, "wer_units": 10, "secs_gt": None, "errors": ""},
    ]
    summary = {m["metric"]: m for m in efm.summarize(rows)}
    assert summary["wer"]["n"] == 2
    assert summary["wer"]["mean"] == pytest.approx(0.25)
    assert summary["wer"]["std"] == pytest.approx(math.sqrt(0.125))
    assert summary["wer"]["pooled_rate"] == pytest.approx(0.25)
    assert summary["secs_gt"]["n"] == 1 and summary["secs_gt"]["std"] is None


def test_finish_row_strips_nonfinite():
    row = {"row": 1, "a": float("nan"), "b": 0.5, "errors": ["x: y"]}
    out = efm.finish_row(row)
    assert out["a"] is None and out["b"] == 0.5
    assert "a " in out["nonfinite"] and out["errors"] == "x: y"


def test_parse_manifest_relative_and_limits(tmp_path):
    manifest = tmp_path / "m.csv"
    manifest.write_text("gen,gt,ref,transcript\na.wav,b.wav,c.wav,hi\n"
                        "d.wav,e.wav,f.wav,bye\n", encoding="utf-8")
    jobs = efm.parse_manifest(manifest, limit=1, offset=1)
    assert len(jobs) == 1 and jobs[0]["row"] == 2
    assert jobs[0]["gen"] == str(tmp_path / "d.wav")
    assert jobs[0]["transcript"] == "bye"
    with pytest.raises(ValueError):
        efm.parse_manifest(manifest, offset=5)
