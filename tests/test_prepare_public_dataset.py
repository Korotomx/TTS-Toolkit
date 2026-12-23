"""公开语料准备脚本的离线测试。"""
import hashlib
import json
import wave

import pytest

from scripts import prepare_public_dataset as prep


def audio(path, value):
    with wave.open(str(path), "wb") as f:
        f.setparams((1, 2, 16000, 0, "NONE", ""))
        f.writeframes(value.to_bytes(2, "little") * 32000)


def test_ljspeech_export(tmp_path):
    folder = tmp_path / "wavs"
    folder.mkdir()
    lines = []
    for i in range(11):
        audio(folder / f"LJ{i}.wav", i)
        lines.append(f"LJ{i}|raw{i}|{'normalized' + str(i) if i else ''}")
    (tmp_path / "metadata.csv").write_text("\n".join(lines), encoding="utf8")
    out = tmp_path / "out"
    args = ["ljspeech", "--root", str(tmp_path), "--out", str(out),
            "--splits", "2,2,2,2,2", "--emit-list"]
    prep.main(args)
    data = (out / "manifest.jsonl").read_bytes()
    rows = [json.loads(line) for line in data.splitlines()]
    assert {r["text"] for r in rows} == {f"normalized{i}" for i in range(1, 11)}
    summary = json.loads((out / "split_summary.json").read_bytes())
    assert summary["manifest_sha256"] == hashlib.sha256(data).hexdigest()
    for split in prep.NAMES:
        stats = summary["splits"][split]
        assert stats["count"] == 2 and stats["total_s"] == 4
        assert stats["sample_rates"] == {"16000": 2}
        assert (out / f"{split}.list").read_text().splitlines() == [
            f'{r["wav"]}|LJ|en|{r["text"]}' for r in rows if r["split"] == split]
    prep.main(args)
    assert data == (out / "manifest.jsonl").read_bytes()
    from scripts import verify_split
    assert verify_split.main([str(out), "--alt"]) == 0
    alt = out/"alt_seeds"/"seed137"/"manifest.jsonl"
    assert alt.read_bytes() != data
    rows[2].update(rows[0], split=rows[2]["split"])
    alt.write_text("".join(json.dumps(r)+"\n" for r in rows))
    assert verify_split.main([str(out), "--alt"]) == 1
    report = json.loads((out/"verify_report.json").read_bytes())["seed137"]
    assert report["overlaps"]["D_ft/D_ref"] == dict(id=1, text=1, md5=1)
    assert "sample pool mismatch" in report["errors"]


def test_thchs(tmp_path):
    for folder in ("data", "train"):
        (tmp_path/folder).mkdir()
    for folder, uid, value, text in [
        ("data", 0, 0, "一 二"), ("train", 0, 1, "重复文件名"),
        ("train", 1, 2, "一二"), ("train", 2, 0, "重复音频"),
        ("train", 3, 3, "三 四"), ("data", 4, 4, "<unk>"),
        ("data", 5, 5, "太短")]:
        path = tmp_path/folder/f"A2_{uid}.wav"
        audio(path, value)
        if uid == 5:
            with wave.open(str(path), "wb") as f:
                f.setparams((1, 2, 16000, 0, "NONE", ""))
                f.writeframes(b"00"*100)
        path.with_suffix(".wav.trn" if folder == "data" else ".trn").write_text(text+"\npinyin")
    rows = prep.clean(tmp_path, "thchs30", None)
    assert [(r["source"], r["text"]) for r in rows] == [("data", "一二"), ("train", "三四")]
    with pytest.raises(ValueError, match="仅 2 条，需要 238"):
        prep.export(rows, "thchs30", dict(zip(prep.NAMES, prep.QUOTAS["thchs30"])), tmp_path, 42, False)


def test_strata():
    rows = [dict(id=str(i), duration_s=i//200+2, text="word" + "!"*(i%2)) for i in range(600)]
    sizes = dict.fromkeys(prep.NAMES, 60)
    result = prep.stratify(rows, sizes, 42, prep.bounds(rows), True)
    assert result == prep.stratify(reversed(rows), sizes, 42, prep.bounds(rows), True)
    for name in sizes:
        counts = prep.Counter((r["duration_s"], r["text"]) for r in result if r["split"] == name)
        assert list(counts.values()) == [10]*6
