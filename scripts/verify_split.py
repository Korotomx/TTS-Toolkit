"""Verify a manifest file or dataset directory, optionally including both alternate seeds."""
import argparse
import hashlib
import json
import wave
from itertools import combinations
from pathlib import Path

if __package__:
    from . import prepare_public_dataset as prep
else:
    import prepare_public_dataset as prep


def verify(path, cache):
    errors, near = [], []
    result = dict(errors=errors, near_duplicates=near, splits={}, overlaps={})
    pool = set()
    try:
        data = path.read_bytes()
        rows = [json.loads(line) for line in data.splitlines()]
        summary = path.with_name("split_summary.json")
        meta = json.loads(summary.read_bytes()) if summary.exists() else {}
        if meta and hashlib.sha256(data).hexdigest() != meta["manifest_sha256"]:
            errors.append("manifest SHA-256 mismatch")
        cuts = meta.get("duration_cuts_s") or prep.bounds(rows)
        result["duration_cuts_s"] = cuts
        keys = {name: [set(), set(), set()] for name in prep.NAMES}
        grams = []
        if len({r["speaker"] for r in rows}) != 1:
            errors.append("expected one speaker")
        for r in rows:
            uid, wav, name = r["id"], r["wav"], r["split"]
            if wav not in cache:
                cache[wav] = prep.inspect_audio(wav)
            duration, sr, md5 = cache[wav]
            text = prep.normalize(r["text"], any("\u4e00" <= c <= "\u9fff" for c in r["text"])).casefold()
            if not uid or not prep.valid(text) or not 1.5 <= duration <= 12:
                errors.append(f"invalid sample {uid}")
            if sr != r["sr"] or abs(duration - r["duration_s"]) > .001:
                errors.append(f"audio metadata mismatch {uid}")
            pool.add((uid, wav, text, md5, r["speaker"]))
            for field, seen, value in zip(("id", "text", "md5"), keys[name], (uid, text, md5)):
                if value in seen:
                    errors.append(f"{name} duplicate {field} {uid}")
                seen.add(value)
            grams.append((uid, name, {text[i:i+3] for i in range(len(text)-2)}))
        for name in prep.NAMES:
            group = [r for r in rows if r["split"] == name]
            if not group or (meta and len(group) != meta["splits"][name]["count"]):
                errors.append(f"invalid count {name}")
            if group:
                result["splits"][name] = prep.stats(group, cuts)
        for a, b in combinations(keys, 2):
            counts = {k: len(x & y) for k, x, y in zip(("id", "text", "md5"), keys[a], keys[b])}
            result["overlaps"][f"{a}/{b}"] = counts
            if any(counts.values()):
                errors.append(f"{a}/{b} overlap {counts}")
        for (i, a, x), (j, b, y) in combinations(grams, 2):
            if min(len(x), len(y)) <= .8 * max(len(x), len(y)):
                continue
            shared = len(x & y)
            score = shared / (len(x) + len(y) - shared)
            if score > .8:
                near.append([i, a, j, b, score])
    except (OSError, ValueError, TypeError, KeyError, wave.Error, EOFError) as exc:
        errors.append(f"{path} {exc!r}")
    return result, pool


def markdown(reports):
    lines = ["# 切分验证", "", "近重复按字符三元组 Jaccard > 0.8 列出，供人工复核。"]
    for key, report in reports.items():
        lines.extend(["", f"## {key} {'FAIL' if report['errors'] else 'PASS'}", "",
                      *report["errors"], f"时长分界（秒） {report.get('duration_cuts_s')}", "",
                      "|集|n|总秒|均秒|最短|最长|Hz × 条数|字符|含标点率|短/中/长|",
                      "|---|---|---|---|---|---|---|---|---|---|"])
        for name, s in report["splits"].items():
            lines.append(f"|{name}|{s['count']}|{s['total_s']:.3f}|{s['mean_s']}|{s['min_s']:.3f}|"
                         f"{s['max_s']:.3f}|{s['sample_rates'].most_common()}|{s['chars']}|"
                         f"{s['punct_rate']:.2%}|{s['duration_bins']}|")
        lines.extend(["", "|交集|ID|文本|PCM MD5|", "|---|---|---|---|"])
        for pair, counts in report["overlaps"].items():
            lines.append(f"|{pair}|{counts['id']}|{counts['text']}|{counts['md5']}|")
        lines.extend(["", f"近重复 {len(report['near_duplicates'])} 对", ""])
        for i, a, j, b, score in report["near_duplicates"]:
            lines.append(f"- {a}/{i} ↔ {b}/{j} ({score:.5f})")
    return "\n".join(lines)+"\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--alt", action="store_true")
    args = parser.parse_args(argv)
    path = args.manifest
    if path.is_dir():
        path = path/"manifest.jsonl"
    cache = {}
    main_report, pool = verify(path, cache)
    reports = {"main": main_report}
    if args.alt:
        for seed in prep.ALT:
            key = f"seed{seed}"
            report, other = verify(path.parent/"alt_seeds"/key/"manifest.jsonl", cache)
            if pool != other:
                report["errors"].append("sample pool mismatch")
            reports[key] = report
    path.with_name("verify_report.json").write_text(json.dumps(reports, indent=2)+"\n")
    path.with_name("verify_report.md").write_text(markdown(reports), encoding="utf8")
    for key, report in reports.items():
        print(key, report["errors"], "near", len(report["near_duplicates"]))
    return int(any(r["errors"] for r in reports.values()))


if __name__ == "__main__":
    raise SystemExit(main())
