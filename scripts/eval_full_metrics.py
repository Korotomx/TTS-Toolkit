"""Full objective evaluation for paired TTS manifests.

Input manifest columns: gen,gt,ref,transcript (same as eval_metrics.py).
Outputs per-utterance CSV and corpus summary JSON/Markdown with:
  - WER/CER from faster-whisper ASR (intelligibility; English or auto language)
  - SECS speaker cosine (WavLM-base-plus-sv x-vector, independent of GPT-SoVITS SV)
  - Reference-free quality proxies: DNSMOS P.835 (ONNX) and/or UTMOS22 strong
    and/or torchaudio SQUIM_OBJECTIVE (STOI/PESQ/ESToI)
  - Optional DTW MCD via pymcd if installed
  - Optional DSP descriptors via refbank.describe (--include-dsp)

Models are loaded one backend at a time to keep peak memory low and then freed.
Text normalization (for WER/CER only): Unicode NFKC, lowercase, drop apostrophes,
replace all other Unicode punctuation/symbols with spaces, collapse whitespace.
WER is computed on whitespace tokens; CER on characters with whitespace removed.
Digits are kept as-is (no number-to-words expansion). ASR text is not normalized
by the model; both hypothesis and reference pass through the same normalizer.
"""
from __future__ import annotations

import argparse
import csv
import gc
import importlib.util
import json
import math
import time
import unicodedata
from pathlib import Path

import numpy as np

MODEL_ROOT = Path("/mnt/d/tts_paper/models")
DEFAULT_ASR = MODEL_ROOT / "faster-whisper-small.en"
DEFAULT_SPEAKER = MODEL_ROOT / "ecapa-voxceleb"
DEFAULT_WAVLM = MODEL_ROOT / "wavlm-base-plus-sv"
DEFAULT_UTMOS = MODEL_ROOT / "utmos22-torch-native"
DEFAULT_DNSMOS = MODEL_ROOT / "dnsmos-onnx"
DEFAULT_SQUIM = MODEL_ROOT / "squim" / "squim_objective_dns2020.pth"
ALL_METRICS = ["wer", "secs", "dnsmos", "utmos22", "squim", "mcd"]
APOSTROPHES = {"'", "’", "‘", "`", "´"}


# ---------------------------------------------------------------- audio / text

def read_mono(path):
    import soundfile as sf

    x, sr = sf.read(str(path), always_2d=True)
    if not x.size or sr < 2000 or not np.isfinite(x).all():
        raise ValueError(f"Invalid, empty or low-rate audio: {path}")
    return x.mean(axis=1).astype(np.float32), int(sr)


def load_16k(path):
    from scipy.signal import resample_poly

    x, sr = read_mono(path)
    if sr != 16000:
        g = math.gcd(sr, 16000)
        x = resample_poly(x, 16000 // g, sr // g).astype(np.float32)
    return x


def normalize_text(text):
    text = unicodedata.normalize("NFKC", text or "").lower()
    out = []
    for ch in text:
        if ch in APOSTROPHES:
            continue
        if ch.isspace():
            out.append(" ")
        elif unicodedata.category(ch)[0] in ("P", "S"):
            out.append(" ")
        else:
            out.append(ch)
    return " ".join("".join(out).split())


def error_counts(target, prediction):
    prev = list(range(len(prediction) + 1))
    for i, a in enumerate(target, 1):
        cur = [i]
        for j, b in enumerate(prediction, 1):
            cur.append(min(cur[-1] + 1, prev[j] + 1, prev[j - 1] + (a != b)))
        prev = cur
    return prev[-1], len(target)


def text_scores(reference, hypothesis):
    ref, hyp = normalize_text(reference), normalize_text(hypothesis)
    word_err, word_n = error_counts(ref.split(), hyp.split())
    ref_chars, hyp_chars = "".join(ref.split()), "".join(hyp.split())
    char_err, char_n = error_counts(ref_chars, hyp_chars)
    return {
        "wer": word_err / word_n if word_n else None,
        "wer_errors": word_err,
        "wer_units": word_n,
        "cer": char_err / char_n if char_n else None,
        "cer_errors": char_err,
        "cer_units": char_n,
    }


# -------------------------------------------------------------------- backends

class WhisperASR:
    def __init__(self, model_dir, device="cpu", language="en", beam_size=5):
        from faster_whisper import WhisperModel

        model_dir = Path(model_dir)
        if not (model_dir / "tokenizer.json").is_file():
            raise ValueError(f"Missing tokenizer.json in {model_dir}")
        compute = "float16" if device.startswith("cuda") else "int8"
        self.model = WhisperModel(str(model_dir), device=device, compute_type=compute,
                                  local_files_only=True)
        self.language = None if language in ("", "auto", None) else language
        self.beam_size = beam_size

    def transcribe(self, path):
        wav = np.ascontiguousarray(load_16k(path), dtype=np.float32)
        segments, _ = self.model.transcribe(
            wav, language=self.language, beam_size=self.beam_size,
            temperature=0.0, condition_on_previous_text=False, vad_filter=False,
            without_timestamps=True)
        return "".join(s.text for s in segments).strip()


class ECAPASpeaker:
    """SpeechBrain ECAPA-VoxCeleb encoder (independent of GPT-SoVITS SV)."""

    def __init__(self, model_dir, device="cpu"):
        import tempfile

        import torch
        from speechbrain.inference.speaker import EncoderClassifier

        model_dir = Path(model_dir)
        if not (model_dir / "hyperparams.yaml").is_file() or \
                not (model_dir / "embedding_model.ckpt").is_file():
            raise FileNotFoundError(f"Missing ECAPA-VoxCeleb files in {model_dir}")
        self.torch = torch
        self.device = torch.device(device)
        # savedir must live on a POSIX filesystem: SpeechBrain creates symlinks,
        # which fail on /mnt/d (DrvFs).
        savedir = tempfile.mkdtemp(prefix="tts_sb_cache_")
        self.model = EncoderClassifier.from_hparams(
            source=str(model_dir), savedir=savedir,
            run_opts={"device": str(self.device)})
        self.cache = {}

    def embed(self, path):
        key = str(Path(path).resolve())
        if key not in self.cache:
            wav = self.torch.from_numpy(load_16k(path)).unsqueeze(0).to(self.device)
            with self.torch.inference_mode():
                emb = self.model.encode_batch(wav)
            emb = self.torch.nn.functional.normalize(emb.reshape(-1), dim=-1)
            self.cache[key] = emb.detach().float().cpu().numpy()
        return self.cache[key]

    def cosine(self, a, b):
        return float(np.dot(self.embed(a), self.embed(b)))


class WavLMSpeaker:
    """transformers WavLM-base-plus-sv x-vector encoder (optional backend)."""

    def __init__(self, model_dir, device="cpu"):
        import torch
        from transformers import AutoFeatureExtractor, WavLMForXVector

        self.torch = torch
        self.device = torch.device(device)
        self.extractor = AutoFeatureExtractor.from_pretrained(str(model_dir),
                                                              local_files_only=True)
        self.model = WavLMForXVector.from_pretrained(
            str(model_dir), local_files_only=True).eval().to(self.device)
        self.cache = {}

    def embed(self, path):
        key = str(Path(path).resolve())
        if key not in self.cache:
            wav = load_16k(path)
            inputs = self.extractor(wav, sampling_rate=16000, return_tensors="pt")
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            with self.torch.inference_mode():
                emb = self.model(**inputs).embeddings
            emb = self.torch.nn.functional.normalize(emb, dim=-1)[0]
            self.cache[key] = emb.float().cpu().numpy()
        return self.cache[key]

    def cosine(self, a, b):
        return float(np.dot(self.embed(a), self.embed(b)))


class DNSMOS:
    """Microsoft DNSMOS P.835 + P.808 ONNX, same preprocessing as speechmos."""

    SR = 16000
    INPUT_LENGTH = 9.01

    def __init__(self, model_dir):
        import onnxruntime as ort

        model_dir = Path(model_dir)
        primary = model_dir / "sig_bak_ovr.onnx"
        p808 = model_dir / "model_v8.onnx"
        for p in (primary, p808):
            if not p.is_file():
                raise FileNotFoundError(p)
        self.primary = ort.InferenceSession(str(primary), providers=["CPUExecutionProvider"])
        self.p808 = ort.InferenceSession(str(p808), providers=["CPUExecutionProvider"])

    @staticmethod
    def audio_melspec(audio):
        import librosa

        mel = librosa.feature.melspectrogram(
            y=audio, sr=16000, n_fft=321, hop_length=160, n_mels=120)
        mel = (librosa.power_to_db(mel, ref=np.max) + 40) / 40
        return mel.T

    @staticmethod
    def polyfit(sig, bak, ovr):
        p_ovr = np.poly1d([-0.06766283, 1.11546468, 0.04602535])
        p_sig = np.poly1d([-0.08397278, 1.22083953, 0.0052439])
        p_bak = np.poly1d([-0.13166888, 1.60915514, -0.39604546])
        return float(p_sig(sig)), float(p_bak(bak)), float(p_ovr(ovr))

    def __call__(self, path):
        audio = np.clip(np.asarray(load_16k(path), dtype=np.float32), -1.0, 1.0)
        fs = self.SR
        len_samples = int(self.INPUT_LENGTH * fs)
        while len(audio) < len_samples:
            audio = np.concatenate([audio, audio])
        num_hops = int(np.floor(len(audio) / fs - self.INPUT_LENGTH)) + 1
        vals = {"sig": [], "bak": [], "ovr": [], "p808": []}
        for idx in range(num_hops):
            start = idx * fs
            seg = audio[start:start + len_samples]
            if len(seg) < len_samples:
                continue
            feat = seg[np.newaxis, :].astype("float32")
            p808_in = self.audio_melspec(seg[:-160]).astype("float32")[np.newaxis, :, :]
            raw = self.primary.run(None, {"input_1": feat})[0][0]
            p808 = self.p808.run(None, {"input_1": p808_in})[0][0][0]
            sig, bak, ovr = self.polyfit(*raw)
            vals["sig"].append(sig)
            vals["bak"].append(bak)
            vals["ovr"].append(ovr)
            vals["p808"].append(float(p808))
        return {k: float(np.mean(v)) for k, v in vals.items()}


class UTMOS22:
    """UTMOS22 strong (prj-beatrice/utmos22-torch-native, MIT port of SpeechMOS)."""

    def __init__(self, model_dir, device="cpu"):
        import torch
        from transformers import AutoModel

        model_dir = Path(model_dir)
        if not (model_dir / "config.json").is_file():
            raise FileNotFoundError(f"UTMOS22 model directory not found: {model_dir}")
        self.torch = torch
        self.device = torch.device(device)
        self.model = AutoModel.from_pretrained(
            str(model_dir), trust_remote_code=True, local_files_only=True)
        self.model.eval().to(self.device)

    def __call__(self, path):
        wav = self.torch.from_numpy(load_16k(path)).to(self.device)
        with self.torch.inference_mode():
            out = self.model(wav, sampling_rate=16000)
        scores = out.scores if hasattr(out, "scores") else out
        return float(scores.reshape(-1)[0].detach().cpu())


class SquimObjective:
    """torchaudio SQUIM_OBJECTIVE reference-free STOI/PESQ/ESToI predictor."""

    def __init__(self, weights_path, device="cpu"):
        import torch
        from torchaudio.models import squim_objective_base

        weights_path = Path(weights_path)
        if not weights_path.is_file():
            raise FileNotFoundError(weights_path)
        self.torch = torch
        self.device = torch.device(device)
        model = squim_objective_base()
        state = torch.load(str(weights_path), map_location="cpu", weights_only=True)
        model.load_state_dict(state)
        self.model = model.eval().to(self.device)

    def __call__(self, path):
        wav = self.torch.from_numpy(load_16k(path)).to(self.device)
        with self.torch.inference_mode():
            stoi, pesq, esti = self.model(wav.unsqueeze(0))
        return {"stoi": float(stoi[0].cpu()), "pesq": float(pesq[0].cpu()),
                "esti": float(esti[0].cpu())}


class MCD:
    def __init__(self):
        from pymcd.mcd import Calculate_MCD

        self.model = Calculate_MCD(MCD_mode="dtw")

    def __call__(self, gt_path, gen_path):
        value = self.model.calculate_mcd(str(gt_path), str(gen_path))
        if isinstance(value, (tuple, list)):
            value = value[0]
        return float(value)


# ----------------------------------------------------------------------- logic

def parse_manifest(path, limit=None, offset=0):
    jobs = []
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        for i, r in enumerate(csv.DictReader(f), 1):
            if not all(r.get(k) for k in ("gen", "gt", "ref")):
                raise ValueError(f"Missing gen, gt or ref at row {i}")
            jobs.append({
                "row": i,
                "gen": str(Path(r["gen"]) if Path(r["gen"]).is_absolute()
                           else Path(path).parent / r["gen"]),
                "gt": str(Path(r["gt"]) if Path(r["gt"]).is_absolute()
                          else Path(path).parent / r["gt"]),
                "ref": str(Path(r["ref"]) if Path(r["ref"]).is_absolute()
                           else Path(path).parent / r["ref"]),
                "transcript": r.get("transcript") or "",
            })
    if offset:
        jobs = jobs[offset:]
    if limit is not None:
        jobs = jobs[:limit]
    if not jobs:
        raise ValueError("Empty manifest or selection")
    return jobs


def status_line(name, enabled, detail):
    return f"{name}: {'enabled' if enabled else 'skipped'} ({detail})" if detail \
        else f"{name}: {'enabled' if enabled else 'skipped'}"


def run_pass(rows, name, loader, worker, status, timings):
    t_load = time.perf_counter()
    try:
        backend = loader()
    except Exception as exc:
        status[name] = f"skipped: {type(exc).__name__}: {exc}"
        print(status_line(name, False, f"{type(exc).__name__}: {exc}"), flush=True)
        return
    status[name] = "enabled"
    load_s = time.perf_counter() - t_load
    print(status_line(name, True, f"loaded in {load_s:.2f}s"), flush=True)
    t0 = time.perf_counter()
    for idx, row in enumerate(rows):
        rt = time.perf_counter()
        try:
            worker(row, backend)
        except Exception as exc:
            row["errors"].append(f"{name}: {type(exc).__name__}: {exc}")
        row[f"time_{name}_s"] = time.perf_counter() - rt
        if (idx + 1) % 10 == 0 or idx + 1 == len(rows):
            elapsed = time.perf_counter() - t0
            print(f"  [{name}] {idx + 1}/{len(rows)} elapsed={elapsed:.1f}s "
                  f"mean={elapsed / (idx + 1):.2f}s/utt", flush=True)
    timings[name] = {"load_s": load_s, "total_s": time.perf_counter() - t0}
    del backend
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def finish_row(row):
    # keep schema stable and strip non-finite values
    for key in list(row):
        v = row[key]
        if isinstance(v, (float, np.floating)):
            v = float(v)
            if not math.isfinite(v):
                row[key] = None
                row.setdefault("nonfinite", "")
                row["nonfinite"] += key + " "
            else:
                row[key] = v
    row["errors"] = "; ".join(row.get("errors", []))
    return row


def summarize(rows):
    strings = {"row", "gen", "gt", "ref", "transcript", "asr_hypothesis",
               "errors", "nonfinite"}
    keys = []
    for row in rows:
        for k in row:
            if k not in keys and k not in strings:
                keys.append(k)
    out = []
    for k in keys:
        values = [r[k] for r in rows if isinstance(r.get(k), (int, float))
                  and not isinstance(r.get(k), bool)]
        entry = {"metric": k, "n": len(values)}
        if values:
            a = np.asarray(values, dtype=float)
            entry.update(
                mean=float(a.mean()),
                std=float(a.std(ddof=1)) if len(a) > 1 else None,
                median=float(np.median(a)),
                min=float(a.min()),
                max=float(a.max()),
            )
            if k in ("wer", "cer"):
                errs = sum(r.get(k + "_errors") or 0 for r in rows)
                units = sum(r.get(k + "_units") or 0 for r in rows)
                entry["pooled_rate"] = float(errs / units) if units else None
                entry["pooled_errors"] = int(errs)
                entry["pooled_units"] = int(units)
        else:
            entry.update(mean=None, std=None, median=None, min=None, max=None)
        out.append(entry)
    return out


def write_markdown(path, meta, summary):
    lines = ["# Full objective evaluation", ""]
    lines.append(f"- manifest: `{meta['manifest']}`")
    lines.append(f"- utterances evaluated: {meta['count']} (limit={meta['limit']})")
    lines.append(f"- device: {meta['device']}")
    lines.append("")
    lines.append("## Backend status")
    lines.append("")
    for k, v in meta["status"].items():
        lines.append(f"- **{k}**: {v}")
    lines.append("")
    lines.append("## Summary")
    lines.append("")
    lines.append("| metric | n | mean | std | median | min | max | pooled |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for m in summary:
        if m["metric"].startswith("time_") or m["metric"].endswith(("_errors", "_units")):
            continue

        def fmt(x):
            if x is None:
                return "—"
            return f"{x:.4f}" if abs(x) < 1000 else f"{x:.2f}"
        pooled = fmt(m.get("pooled_rate")) if "pooled_rate" in m else ""
        lines.append(f"| {m['metric']} | {m['n']} | {fmt(m.get('mean'))} | "
                     f"{fmt(m.get('std'))} | {fmt(m.get('median'))} | "
                     f"{fmt(m.get('min'))} | {fmt(m.get('max'))} | {pooled} |")
    lines.append("")
    lines.append(f"Total wall time: {meta['timings']['wall_s']:.1f}s; "
                 f"mean per utterance: {meta['timings']['wall_s'] / meta['count']:.2f}s")
    lines.append("")
    Path(path).write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--metrics", default="all",
                        help="comma list from: all,wer,secs,dnsmos,utmos22,squim,mcd")
    parser.add_argument("--include-dsp", action="store_true",
                        help="also compute refbank descriptors for gen/gt")
    parser.add_argument("--asr-model", type=Path, default=DEFAULT_ASR)
    parser.add_argument("--speaker-model", type=Path, default=DEFAULT_SPEAKER)
    parser.add_argument("--secs-backend", choices=["auto", "ecapa", "wavlm"],
                        default="auto",
                        help="ECAPA-VoxCeleb (default) or WavLM-base-plus-sv x-vector")
    parser.add_argument("--utmos-model", type=Path, default=DEFAULT_UTMOS)
    parser.add_argument("--dnsmos-dir", type=Path, default=DEFAULT_DNSMOS)
    parser.add_argument("--squim-weights", type=Path, default=DEFAULT_SQUIM)
    parser.add_argument("--language", default="en",
                        help="ASR language ISO code, or auto (default en)")
    parser.add_argument("--beam-size", type=int, default=5)
    args = parser.parse_args()

    if args.metrics == "all":
        metrics = list(ALL_METRICS)
    else:
        metrics = [m.strip() for m in args.metrics.split(",") if m.strip()]
        unknown = set(metrics) - set(ALL_METRICS)
        if unknown:
            parser.error(f"unknown metrics: {sorted(unknown)}")
    if args.device == "cuda":
        import torch
        if not torch.cuda.is_available():
            parser.error("--device cuda requested but torch.cuda.is_available() is False")

    t_start = time.perf_counter()
    jobs = parse_manifest(args.manifest, args.limit, args.offset)
    rows = [{**{k: j[k] for k in ("gen", "gt", "ref", "transcript")},
             "row": j["row"],
             "asr_hypothesis": "",
             "errors": []} for j in jobs]
    status, timings = {}, {}

    if "wer" in metrics:
        def asr_worker(row, model):
            text = model.transcribe(row["gen"])
            row["asr_hypothesis"] = text
            row.update(text_scores(row["transcript"], text))
            if not row["transcript"].strip():
                row["errors"].append("wer: missing transcript")
        run_pass(rows, "wer",
                 lambda: WhisperASR(args.asr_model, args.device, args.language, args.beam_size),
                 asr_worker, status, timings)

    secs_backend = args.secs_backend
    if secs_backend == "auto":
        if (args.speaker_model / "hyperparams.yaml").is_file():
            secs_backend = "ecapa"
        elif (DEFAULT_WAVLM / "config.json").is_file():
            secs_backend = "wavlm"
        else:
            secs_backend = "ecapa"
    if "secs" in metrics:
        def secs_worker(row, model):
            row["secs_gt"] = model.cosine(row["gen"], row["gt"])
            row["secs_ref"] = model.cosine(row["gen"], row["ref"])
        if secs_backend == "ecapa":
            secs_loader = lambda: ECAPASpeaker(args.speaker_model, args.device)
        else:
            wavlm_dir = (DEFAULT_WAVLM if args.speaker_model == DEFAULT_SPEAKER
                         else args.speaker_model)
            secs_loader = lambda: WavLMSpeaker(wavlm_dir, args.device)
        run_pass(rows, "secs", secs_loader, secs_worker, status, timings)

    if "dnsmos" in metrics:
        def dnsmos_worker(row, model):
            for side in ("gen", "gt"):
                vals = model(row[side])
                for k, v in vals.items():
                    row[f"{side}_dnsmos_{k}_mos"] = v
        run_pass(rows, "dnsmos", lambda: DNSMOS(args.dnsmos_dir),
                 dnsmos_worker, status, timings)

    if "utmos22" in metrics:
        def utmos_worker(row, model):
            row["gen_utmos22"] = model(row["gen"])
            row["gt_utmos22"] = model(row["gt"])
        run_pass(rows, "utmos22", lambda: UTMOS22(args.utmos_model, args.device),
                 utmos_worker, status, timings)

    if "squim" in metrics:
        def squim_worker(row, model):
            for side in ("gen", "gt"):
                vals = model(row[side])
                for k, v in vals.items():
                    row[f"{side}_squim_{k}"] = v
        run_pass(rows, "squim", lambda: SquimObjective(args.squim_weights, args.device),
                 squim_worker, status, timings)

    if "mcd" in metrics:
        if importlib.util.find_spec("pymcd") is None:
            status["mcd"] = "skipped: missing pymcd (pyworld/pysptk backend)"
            print(status_line("mcd", False, "missing pymcd"), flush=True)
        else:
            try:
                mcd_model = MCD()
            except Exception as exc:
                status["mcd"] = f"skipped: {type(exc).__name__}: {exc}"
                print(status_line("mcd", False, status["mcd"]), flush=True)
            else:
                t0 = time.perf_counter()
                for row in rows:
                    rt = time.perf_counter()
                    try:
                        row["mcd_db"] = mcd_model(row["gt"], row["gen"])
                    except Exception as exc:
                        row["errors"].append(f"mcd: {type(exc).__name__}: {exc}")
                    row["time_mcd_s"] = time.perf_counter() - rt
                timings["mcd"] = {"load_s": 0.0, "total_s": time.perf_counter() - t0}
                status["mcd"] = "enabled"
                print(status_line("mcd", True, f"pymcd DTW, {timings['mcd']['total_s']:.1f}s"),
                      flush=True)
                del mcd_model
                gc.collect()

    if args.include_dsp:
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from refbank import describe

        def dsp_worker(row, _model):
            for side in ("gen", "gt"):
                for k, v in describe(row[side]).items():
                    row[f"{side}_{k}"] = v
        run_pass(rows, "dsp", lambda: None, dsp_worker, status, timings)

    for row in rows:
        row["time_total_s"] = sum(v for k, v in row.items()
                                  if k.startswith("time_") and k.endswith("_s")
                                  and isinstance(v, (int, float)))
        finish_row(row)
    summary = summarize(rows)
    args.out.mkdir(parents=True, exist_ok=True)
    fields = []
    for row in rows:
        for k in row:
            if k not in fields:
                fields.append(k)
    with (args.out / "utterances.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    meta = {
        "manifest": str(args.manifest),
        "count": len(rows),
        "limit": args.limit,
        "offset": args.offset,
        "device": args.device,
        "metrics_requested": metrics,
        "include_dsp": args.include_dsp,
        "models": {
            "asr": str(args.asr_model),
            "speaker": str(args.speaker_model),
            "utmos22": str(args.utmos_model),
            "dnsmos": str(args.dnsmos_dir),
            "squim": str(args.squim_weights),
        },
        "settings": {
            "asr_language": args.language,
            "asr_beam_size": args.beam_size,
            "text_normalization": (
                "NFKC, lowercase, drop apostrophes, punctuation/symbols->space, "
                "collapse whitespace; digits kept as-is"),
            "wer_tokenization": "whitespace",
            "cer_tokenization": "characters after removing whitespace",
            "secs_backend": secs_backend,
            "secs": ("cosine of L2-normalized ECAPA-VoxCeleb (SpeechBrain) embeddings"
                     if secs_backend == "ecapa" else
                     "cosine of L2-normalized WavLM-base-plus-sv x-vector embeddings"),
            "dnsmos": "P.835 SIG/BAK/OVRL + P.808, 9.01s segments, 1s hop, "
                      "speechmos polynomial mapping",
            "squim": "torchaudio SQUIM_OBJECTIVE (STOI/PESQ/ESToI), no reference",
            "std": "sample standard deviation (ddof=1)",
        },
        "status": status,
        "timings": {**timings, "wall_s": time.perf_counter() - t_start},
    }
    versions = {"numpy": np.__version__}
    for mod in ("torch", "torchaudio", "transformers", "faster_whisper",
                "speechbrain", "onnxruntime", "librosa"):
        try:
            m = __import__(mod)
            versions[mod] = getattr(m, "__version__", "unknown")
        except Exception:
            pass
    try:
        import importlib.metadata as md
        for pkg in ("pymcd", "pyworld", "pysptk", "fastdtw"):
            try:
                versions[pkg] = md.version(pkg)
            except Exception:
                pass
    except Exception:
        pass
    meta["versions"] = versions
    (args.out / "summary.json").write_text(
        json.dumps({"meta": meta, "summary": summary}, indent=2,
                   ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    write_markdown(args.out / "summary.md", meta, summary)
    print(f"Wrote {args.out}/utterances.csv, summary.json, summary.md "
          f"({len(rows)} rows, {time.perf_counter() - t_start:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
