import csv

import pytest

from scripts.route_audit import audit, index, query, route, scale


def reference(duration=4):
    return dict(duration_s=duration, clip_ratio=0, silence_ratio=.2,
                f0_median_hz=200, f0_iqr_hz=30, dynamic_db=10, centroid_hz=1500,
                snr_db=25, noise_floor_dbfs=-50, breath_ratio=.01)


def test_rules_and_scaling():
    assert query("What?") == (1, .5, 0, 0, 0)
    assert query("Go, now!") == (.5, 1, .5, -.5, .5)
    assert query("a" * 100) == (0, .5, 0, .5, 0)
    assert scale([1, 2, 3])(2) == 0
    assert scale([1, 1])(2) == 3.5


def test_disjoint_exact_ids():
    with pytest.raises(ValueError, match="duplicate"):
        index([("a.wav", 1), ("dir/a.wav", 2)])
    with pytest.raises(ValueError, match="disjoint"):
        route({"a": reference()}, {"a": "x"}, {"a": "y"})
    with pytest.raises(ValueError, match="match"):
        route({"a": reference()}, {"b": "x"}, {"c": "y"})


def test_gate_tie_and_invalid_input():
    bank = dict(b=reference(), a=reference(), c=reference(9),
                d=dict(reference(), clip_ratio=.001), e=dict(reference(), silence_ratio=.6))
    refs = dict.fromkeys(bank, "abcd")
    choices, _, _, pool, n = route(bank, refs, {"t": "test"})
    assert (choices, pool, n) == ({"t": "a"}, ["a", "b"], 2)
    bank["a"]["snr_db"] = "nan"
    with pytest.raises(ValueError, match="Nonfinite"):
        route(bank, refs, {"t": "test"})


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def test_paired_audit(tmp_path):
    data = tmp_path / "data/manifests/ljspeech"
    data.mkdir(parents=True)
    for split, ids in [("ref", "ab"), ("test", "xy")]:
        (data / f"D_{split}.list").write_text("".join(f"{i}.wav|s|EN|a b\n" for i in ids))
    exp = tmp_path / "experiments"
    write_csv(exp / "exp0_refbank_v2/ljspeech/refbank.csv",
              [dict(reference(), path=f"{i}.wav") for i in "ba"])
    path = exp / "exp0_ljspeech/full200/B0/utterances.csv"
    rows = [dict({f"gt_{k}": v for k, v in reference().items()}, gt=f"{i}.wav", ref="a.wav")
            for i in "yx"]
    write_csv(path, rows)
    result = audit(tmp_path)
    assert result["n"] == 2
    assert set(result["mean_distance"].values()) == {0}
    assert result["permutation_p_lower"] == 1
    write_csv(path, rows[:1])
    with pytest.raises(ValueError, match="coverage"):
        audit(tmp_path)
