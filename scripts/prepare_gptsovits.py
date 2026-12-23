"""Prepare only public D_ft audio, then run the upstream v2ProPlus feature stages."""

import argparse
import json
import os
import subprocess
import tempfile
from pathlib import Path

import soundfile as sf
from scipy.signal import resample_poly

ROOT = Path("/mnt/d/tts_paper")
RUNTIME = Path.home() / "rosy_voice_runtime"
REPO = RUNTIME / "GPT-SoVITS"
CODE = REPO / "GPT_SoVITS"
MODELS = CODE / "pretrained_models"
G = MODELS / "v2Pro/s2Gv2ProPlus.pth"
TEMPLATE = CODE / "configs/s2v2ProPlus.json"
VERSION = "v2ProPlus"
CORPORA = {"ljspeech": ("en", 300), "thchs30": ("zh", 100)}


# Only used on smoke-test sentences where POS cannot affect any pronunciation.
OFFLINE_TEXT = """
import nltk, runpy, sys
from unittest.mock import patch
# GPT-SoVITS replaces G2p's initial dictionary with its own bundled dictionary.
with patch.object(nltk, 'download'), patch.object(nltk.corpus, 'cmudict', __import__('types').SimpleNamespace(dict=dict)):
    from text import english
def unambiguous(words):
    ambiguous = {w.lower() for w in words} & english._g2p.homograph2features.keys()
    if ambiguous:
        raise ValueError(ambiguous)
    return [(word, None) for word in words]
english.pos_tag = unambiguous
runpy.run_path(sys.argv[1],run_name='__main__')
"""


def upstream(run, script, *args, offline=False):
    data = run / "dataset"
    env = dict(
        os.environ,
        PYTHONPATH=f"{REPO}:{CODE}:{CODE}/eres2net",
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONUNBUFFERED="1",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        WANDB_MODE="disabled",
        version=VERSION,
        CUDA_VISIBLE_DEVICES="0",
        _CUDA_VISIBLE_DEVICES="0",
        hz="25hz",
        is_half="True",
        i_part="0",
        all_parts="1",
        exp_name=run.name,
        inp_text=str(data / "train.list"),
        inp_wav_dir=str(data / "wav"),
        opt_dir=str(data),
        bert_pretrained_dir=str(MODELS / "chinese-roberta-wwm-ext-large"),
        cnhubert_base_dir=str(MODELS / "chinese-hubert-base"),
        sv_path=str(MODELS / "sv/pretrained_eres2netv2w24s4ep4.ckpt"),
        pretrained_s2G=str(G),
        s2config_path=str(TEMPLATE),
    )
    log = run / "logs" / (Path(script).name + ".log")
    print(script, log, flush=True)
    with tempfile.TemporaryDirectory() as cwd, log.open("a") as out:
        for name in ("GPT_SoVITS", "tools"):
            (Path(cwd) / name).symlink_to(REPO / name)
        subprocess.run(
            [
                RUNTIME / "venv/bin/python",
                "-s",
                *(["-c", OFFLINE_TEXT] if offline else []),
                CODE / (script + ".py"),
                *args,
            ],
            env=env,
            cwd=cwd,
            stdout=out,
            stderr=subprocess.STDOUT,
            check=True,
        )


def rows(corpus):
    manifest = ROOT / "data/manifests" / corpus / "manifest.jsonl"
    records = [
        r
        for r in map(json.loads, manifest.read_text().splitlines())
        if r["split"] == "D_ft"
    ]
    if len(records) != CORPORA[corpus][1] or len({r["id"] for r in records}) != len(
        records
    ):
        raise ValueError("Unexpected D_ft count or duplicate ID")
    return records


def train_list(records, lang):
    lines = []
    for r in records:
        wav = Path(r["wav"]).resolve()
        if (
            not wav.is_relative_to(ROOT / "data/raw")
            or wav.name != r["id"] + ".wav"
            or not r["text"].strip()
        ):
            raise ValueError(r["id"])
        line = "|".join([wav.name, r["speaker"], lang, r["text"].strip()])
        if line.count("|") != 3 or len(line.splitlines()) != 1:
            raise ValueError(line)
        lines.append(line + "\n")
    return "".join(lines)


def verify(data, records, lang):
    names = {r["id"] + ".wav" for r in records}
    if (data / "train.list").read_text() != train_list(records, lang):
        raise ValueError("train.list differs from manifest")
    for name in names:
        for folder in ("wav", "5-wav32k"):
            info = sf.info(data / folder / name)
            if (info.samplerate, info.channels, info.subtype) != (
                32000,
                1,
                "PCM_16",
            ) or not info.frames:
                raise ValueError(name)
        for folder in ["4-cnhubert", "7-sv_cn"] + (["3-bert"] if lang == "zh" else []):
            if not (data / folder / (name + ".pt")).stat().st_size:
                raise ValueError(name)
    for table, skip, cols in [("2-name2text.txt", 0, 4), ("6-name2semantic.tsv", 1, 2)]:
        entries = [
            s.split("\t") for s in (data / table).read_text().splitlines()[skip:]
        ]
        if (
            len(entries) != len(names)
            or {e[0] for e in entries} != names
            or any(len(e) != cols or not e[1].strip() for e in entries)
        ):
            raise ValueError(table)
    print("Verified", len(names), data)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", choices=CORPORA, default="ljspeech")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--offline-smoke", action="store_true")
    a = parser.parse_args()
    records = rows(a.corpus)
    lang = CORPORA[a.corpus][0]
    run = ROOT / "runs" / (a.corpus + "_s42")
    if a.offline_smoke:
        if not a.limit or lang != "en":
            parser.error("--offline-smoke requires --limit on English")
        import importlib.util
        import re

        words = Path(importlib.util.find_spec("g2p_en").origin).with_name(
            "homographs.en"
        )
        homographs = {
            l.split("|")[0].lower() for l in words.read_text().splitlines()
        } | {"read", "complex"}
        records = [
            r
            for r in records
            if not homographs.intersection(re.findall("[a-z]+", r["text"].lower()))
        ]
    elif lang == "en":
        import nltk

        nltk.pos_tag(["test"])
        nltk.corpus.cmudict.dict()
    if a.limit is not None:
        if not 1 <= a.limit <= len(records):
            parser.error("invalid limit")
        records = records[: a.limit]
        run = Path(tempfile.mkdtemp(prefix="gptsovits-", dir="/tmp"))
    print(run, flush=True)
    data = run / "dataset"
    listing = train_list(records, lang)
    (run / "logs").mkdir(parents=True, exist_ok=True)
    (data / "wav").mkdir(parents=True)
    for r in records:
        x, sr = sf.read(r["wav"], always_2d=True)
        sf.write(
            data / "wav" / (r["id"] + ".wav"),
            resample_poly(x.mean(axis=1), 32000, sr),
            32000,
            subtype="PCM_16",
        )
    (data / "train.list").write_text(listing)
    for stage in ("1-get-text", "2-get-hubert-wav32k", "2-get-sv", "3-get-semantic"):
        upstream(
            run,
            "prepare_datasets/" + stage,
            offline=a.offline_smoke and stage == "1-get-text",
        )
    (data / "2-name2text-0.txt").rename(data / "2-name2text.txt")
    (data / "6-name2semantic.tsv").write_text(
        "item_name\tsemantic_audio\n" + (data / "6-name2semantic-0.tsv").read_text()
    )
    verify(data, records, lang)


if __name__ == "__main__":
    main()
