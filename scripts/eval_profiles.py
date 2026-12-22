"""Compare explicit GPT/SoVITS pairs against the same held-out recordings."""
import argparse
from http.client import HTTPConnection
import json
from pathlib import Path
import re
from statistics import mean
import time
from urllib.parse import urlencode

from audit_metrics import analyze_wav


BASELINE = dict(temperature=0.85, top_p=0.9, repetition_penalty=1.35)


def checked_file(path):
    if not path.is_file() or not path.stat().st_size:
        raise ValueError(f"Missing or empty input: {path}")
    return path.resolve()


def read_list(path):
    items = []
    for number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        fields = [s.strip() for s in line.split("|")]
        if len(fields) != 4 or not all(fields):
            raise ValueError(f"Expected audio|speaker|language|text at line {number}")
        name, _, lang, text = fields
        audio = Path(name)
        if not audio.is_absolute():
            candidates = {p.resolve() for p in (path.parent / audio, path.parent / "wav" / audio)
                          if p.is_file()}
            if len(candidates) != 1:
                raise ValueError(f"Missing or ambiguous audio at line {number}")
            audio = candidates.pop()
        items.append((checked_file(audio), lang.lower(), text))
    if not items:
        raise ValueError("Empty input list")
    return items


def parse_profiles(specs):
    if not specs:
        return {"current": None}
    profiles = {}
    for spec in specs:
        label, paths = spec.split("=", 1)
        if not re.fullmatch(r"[a-zA-Z0-9_-]+", label) or label.lower() in profiles:
            raise ValueError("Expected unique alphanumeric, dash or underscore labels")
        gpt, vits = paths.split(",")
        profiles[label.lower()] = (checked_file(Path(gpt)), checked_file(Path(vits)))
    return profiles


def request(port, route, **params):
    # Direct loopback connection, no proxy and no redirects.
    conn = HTTPConnection("127.0.0.1", port, timeout=180)
    try:
        conn.request("GET", route + "?" + urlencode(params))
        response = conn.getresponse()
        if response.status != 200:
            raise RuntimeError(f"{route} HTTP {response.status}")
        return response.read()
    finally:
        conn.close()


def switch_weights(port, pair, ref):
    for route, params in (
        ("/set_gpt_weights", {"weights_path": pair[0]}),
        ("/set_sovits_weights", {"weights_path": pair[1]}),
        ("/set_refer_audio", {"refer_audio_path": ref}),
    ):
        if json.loads(request(port, route, **params)).get("message") != "success":
            raise RuntimeError(f"{route} did not acknowledge the change")


def summarize(rows, truth):
    ok = [r for r in rows if "metrics" in r]
    result = {"ok": len(ok), "failed": len(rows) - len(ok)}
    for key in ("duration_s", "f0_median_hz", "silence_ratio_rel", "energy_dyn_p95_p10_db",
                "spec_centroid_hz"):
        pairs = [(r["metrics"][key], truth[r["item"] - 1][key]) for r in ok]
        deltas = [x - y for x, y in pairs if x is not None and y is not None]
        result[key] = dict(n=len(deltas), bias=mean(deltas) if deltas else None,
                           mae=mean(map(abs, deltas)) if deltas else None)
    return result


def run(presets, multi=False):
    parser = argparse.ArgumentParser(description="Local api_v2 paired comparison")
    parser.add_argument("--holdout", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="New directory")
    parser.add_argument("--profile", action="append", metavar="LABEL=GPT,VITS")
    parser.add_argument("--port", type=int, default=9880)
    parser.add_argument("--cut", choices=["cut0", "cut5"], default="cut0")
    parser.add_argument("--interval", type=float, default=0.3, help="Requested fragment gap in seconds")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dry-run", action="store_true")
    if multi:
        parser.add_argument("--refs", type=Path, required=True)
    else:
        parser.add_argument("--ref", type=Path, required=True)
        parser.add_argument("--prompt-text", required=True)
        parser.add_argument("--prompt-lang", default="zh")
    args = parser.parse_args()
    if not 0 <= args.interval < float("inf"):
        parser.error("Expected a finite nonnegative interval")
    if not 1 <= args.port <= 65535 or args.seed < 0:
        parser.error("Expected valid port and nonnegative seed")
    profiles = parse_profiles(args.profile)
    targets = read_list(args.holdout)
    refs = read_list(args.refs) if multi else [
        (checked_file(args.ref), args.prompt_lang.lower(), args.prompt_text.strip())]
    for ref, _, prompt in refs:
        if not prompt or any(ref == audio or prompt == text for audio, _, text in targets):
            parser.error("Reference must have text and be disjoint from the holdout")
    truth = [analyze_wav(audio) for audio, _, _ in targets]
    for ref, _, _ in refs:
        analyze_wav(ref)
    print("Planned syntheses:", len(targets) * len(profiles) * len(refs) * len(presets))
    if args.dry_run:
        return
    args.out.mkdir(parents=True, exist_ok=False)
    base = dict(text_split_method=args.cut, fragment_interval=args.interval, speed_factor=1.0,
                seed=args.seed, media_type="wav", streaming_mode=0, top_k=15)
    report = dict(parameters=base, presets=presets, truth=truth, groups={})
    failed = 0
    for label, pair in profiles.items():
        if pair:
            switch_weights(args.port, pair, refs[0][0])
        for index, (ref, lang, prompt) in enumerate(refs, 1):
            for preset, sampling in presets.items():
                group = f"{label}_r{index}_{preset}"
                rows = []
                for item, (_, text_lang, text) in enumerate(targets, 1):
                    dest = args.out / f"{group}_{item}.wav"
                    tmp = dest.with_suffix(".part")
                    row = {"item": item}
                    start = time.monotonic()
                    try:
                        audio = request(args.port, "/tts", **base, **sampling, text=text,
                                        text_lang=text_lang, ref_audio_path=ref,
                                        prompt_text=prompt, prompt_lang=lang)
                        row["elapsed_s"] = round(time.monotonic() - start, 3)
                        tmp.write_bytes(audio)
                        metrics = analyze_wav(tmp)
                        tmp.replace(dest)
                        row.update(metrics=metrics, file=dest.name)
                    except Exception as exc:
                        failed += 1
                        row["error"] = type(exc).__name__
                        print(f"{group} item {item} failed: {type(exc).__name__}")
                    finally:
                        tmp.unlink(missing_ok=True)
                    rows.append(row)
                report["groups"][group] = dict(rows=rows, summary=summarize(rows, truth))
                draft = args.out / "metrics.tmp"
                draft.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
                draft.replace(args.out / "metrics.json")
    if failed:
        raise SystemExit(f"{failed} failed syntheses, inspect metrics.json")


if __name__ == "__main__":
    run({"baseline": BASELINE})
