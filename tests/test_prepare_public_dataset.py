"""公开语料准备脚本的离线测试。"""
import hashlib
import json
import struct
import wave

import pytest

from scripts import prepare_public_dataset as prep


def audio(path, value, frames=32000):
    with wave.open(str(path), "wb") as f:
        f.setparams((1, 2, 16000, 0, "NONE", ""))
        f.writeframes(value.to_bytes(2, "little") * frames)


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


def test_css10_float_wav(tmp_path):
    # Match the archive's IEEE float32 format, including the fact chunk.
    path = tmp_path / "voice.wav"
    samples = struct.pack("<f", 0.125) * 44100
    fmt = struct.pack("<HHIIHHH", 3, 1, 22050, 88200, 4, 32, 0)
    body = (b"WAVEfmt " + struct.pack("<I", len(fmt)) + fmt
            + b"fact" + struct.pack("<II", 4, 44100)
            + b"data" + struct.pack("<I", len(samples)) + samples)
    wav = b"RIFF" + struct.pack("<I", len(body)) + body
    path.write_bytes(wav)
    assert prep.inspect_audio(path) == (2, 22050, hashlib.md5(samples).hexdigest())
    path.write_bytes(wav[:-4])
    with pytest.raises(ValueError, match="截断"):
        prep.inspect_audio(path)
    path.write_bytes(wav.replace(fmt, struct.pack("<H", 6) + fmt[2:], 1))
    with pytest.raises(wave.Error, match="不支持"):
        prep.inspect_audio(path)


@pytest.mark.parametrize("line, error", [
    ("a.wav|一|2", "4 列"),
    ("a.wav|一|yi|2|多余", "4 列"),
    (" |一|yi|2", "相对路径"),
    ("../a.wav|一|yi|2", "相对路径"),
    ("/a.wav|一|yi|2", "相对路径"),
    ("C:/a.wav|一|yi|2", "相对路径"),
    ("missing.wav|一|yi|2", "找不到"),
    ("a.wav|一|yi|bad", "无效时长"),
    ("a.wav|一|yi|nan", "无效时长"),
])
def test_css10_invalid_row(tmp_path, line, error):
    audio(tmp_path / "a.wav", 1)
    (tmp_path / "transcript.txt").write_text("a.wav|二|er|2\n" + line, encoding="utf8")
    with pytest.raises(ValueError, match=rf"transcript\.txt:2 .*{error}"):
        list(prep.candidates(tmp_path, "css10", None))


def test_css10_symlink_escape(tmp_path):
    root = tmp_path / "zh"
    root.mkdir()
    audio(tmp_path / "outside.wav", 1)
    (root / "link.wav").symlink_to(tmp_path / "outside.wav")
    (root / "transcript.txt").write_text("link.wav|一|yi|2", encoding="utf8")
    with pytest.raises(ValueError, match="路径越界"):
        list(prep.candidates(root, "css10", None))


def test_css10_clean_and_export(tmp_path, monkeypatch, capsys):
    from scripts import verify_split

    monkeypatch.setattr(prep, "BASE", tmp_path)
    root = tmp_path / "raw/css10_zh/zh"
    (root / "book").mkdir(parents=True)
    lines = []
    for i in range(18):
        audio(root / f"book/{i}.wav", i, (24000, 48000, 192000)[i % 3])
        lines.append(f"book/{i}.wav| 第 Ａ {i} 句 |wrong|2")
    for name, text, value, frames in [
        ("short", "过短", 20, 23999), ("long", "过长", 21, 192001),
        ("text", "第A0句", 22, 32000), ("audio", "音频重复", 0, 24000),
        ("blank", "  ", 23, 32000), ("placeholder", "<unk>", 24, 32000),
    ]:
        audio(root / f"{name}.wav", value, frames)
        lines.append(f"{name}.wav|{text}|wrong|2")
    (root / "transcript.txt").write_text("\n".join(lines), encoding="utf-8-sig")
    assert next(prep.candidates(root, "css10", None)) == (
        root / "book/0.wav", " 第 Ａ 0 句 ", "第A0句", "Jing")
    rows = prep.clean(root, "css10", None)
    assert [r["text"] for r in rows] == [f"第A{i}句" for i in range(18)]
    assert prep.QUOTAS["css10"] == (300, 200, 150, 80, 200)
    with pytest.raises(SystemExit):
        prep.main(["css10", "--speaker", "Jing"])
    assert "仅适用于 THCHS-30" in capsys.readouterr().err

    args = ["css10", "--splits", "3,3,3,3,3", "--emit-list"]
    prep.main(args)
    out = tmp_path / "manifests/css10"
    summary = json.loads((out / "split_summary.json").read_bytes())
    assert summary["eligible"] == 18 and summary["total"] == 15
    assert summary["speaker"] == "Jing" and summary["pool_seed"] == 42
    assert summary["duration_cuts_s"] == [2.5, 6.0]
    paths = [out / "manifest.jsonl", *(out / f"alt_seeds/seed{s}/manifest.jsonl" for s in (137, 271))]
    data = [p.read_bytes() for p in paths]
    assert len(set(data)) == 3 and b"wrong" not in data[0]
    assigned = [json.loads(line) for line in data[0].splitlines()]
    for split in prep.NAMES:
        stats = summary["splits"][split]
        assert stats["count"] == 3 and stats["duration_bins"] == [1, 1, 1]
        assert stats["total_s"] == 16.5
        assert (out / f"{split}.list").read_text(encoding="utf8").splitlines() == [
            f'{r["wav"]}|Jing|zh|{r["text"]}' for r in assigned if r["split"] == split]
    prep.main(args)
    assert data == [p.read_bytes() for p in paths]
    assert verify_split.main([str(out), "--alt"]) == 0
    prep.main(args + ["--seed", "99"])
    assert paths[0].read_bytes() != data[0]
    assert [p.read_bytes() for p in paths[1:]] == data[1:]
    assert verify_split.main([str(out), "--alt"]) == 0


def test_strata():
    rows = [dict(id=str(i), duration_s=i//200+2, text="word" + "!"*(i%2)) for i in range(600)]
    sizes = dict.fromkeys(prep.NAMES, 60)
    result = prep.stratify(rows, sizes, 42, prep.bounds(rows), True)
    assert result == prep.stratify(reversed(rows), sizes, 42, prep.bounds(rows), True)
    for name in sizes:
        counts = prep.Counter((r["duration_s"], r["text"]) for r in result if r["split"] == name)
        assert list(counts.values()) == [10]*6
