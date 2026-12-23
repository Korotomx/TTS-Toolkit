"""Prepare paired LJSpeech reference perturbations and evaluation manifests."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import soundfile as sf
import refbank

ROOT = Path(__file__).resolve().parents[1]
BANK = ROOT / 'experiments/exp0_refbank_v2/ljspeech/refbank.csv'
DATA = ROOT.parent / 'data/manifests/ljspeech/manifest.jsonl'


def pink(path, dest, seed):
    x, sr = sf.read(path)
    z = np.fft.rfft(np.random.default_rng(seed).normal(size=len(x)))
    z[0] = 0
    z[1:] /= np.sqrt(np.arange(1, len(z)))
    noise = np.fft.irfft(z, n=len(x))
    y = x + noise * np.linalg.norm(x)/np.linalg.norm(noise)*10**(-15/20)
    if np.max(abs(y)) >= 1:
        raise ValueError('Clipping')
    sf.write(dest, y, sr, subtype='FLOAT')
    assert abs(20*np.log10(np.linalg.norm(x)/np.linalg.norm(sf.read(dest)[0]-x))-15) < .001


def prepare(out, n):
    out.mkdir(parents=True, exist_ok=True)
    records = [json.loads(line) for line in DATA.read_text().splitlines()]
    refs = {Path(r['wav']).name: r for r in records if r['split'] == 'D_ref'}
    test = [r for r in records if r['split'] == 'D_test']
    with BANK.open() as f:
        bank = list(csv.DictReader(f))
    assert len(bank) == len(refs) == len(test) == 200 and {r['path'] for r in bank} == refs.keys()
    styles = np.array([json.loads(r['style_vector']) for r in bank])
    q1, med, q3 = np.percentile(styles, [25, 50, 75], axis=0)
    dist = np.linalg.norm((styles-med)/(q3-q1), axis=1)
    pool = [r for r, d in zip(bank, dist) if d <= np.median(dist)
            and 3.1 <= float(r['duration_s']) <= 9.9 and float(r['clip_ratio']) == 0]
    chosen = sorted(pool, key=lambda r: (-float(r['quality_score']), r['path']))[:3]
    base, *clean = [refs[r['path']]['wav'] for r in chosen]
    noisy, rows = [], []
    for i, path in enumerate([base, *clean]):
        paths = [Path(path)]
        if i:
            dest = out / (Path(path).stem + '_pink15.wav')
            pink(path, dest, 42+i)
            noisy.append(str(dest))
            paths.append(dest)
        for p in paths:
            d = refbank.describe(p, len(''.join(refs[Path(path).name]['text'].split())))
            rows.append(dict(path=str(p), **d, quality_score=refbank.score(d, refbank.QUALITY),
                             style_vector=[d[k] for k in refbank.STYLE]))
    refbank.write_results(out, 'references', rows, selected=chosen, eligible=len(pool))
    for name, conditions, count in [('smoke', {'B0': []}, 5),
                                    ('pilot', {'B0': [], 'B2a': noisy, 'B2c': clean}, n)]:
        with (out/f'{name}.jsonl').open('w') as jobs:
            for cond, aux in conditions.items():
                label = 'smoke' if name == 'smoke' else cond
                with (out/f'{label}.csv').open('w', newline='') as f:
                    writer = csv.writer(f)
                    writer.writerow(['gen', 'gt', 'ref', 'transcript'])
                    for r in test[:count]:
                        uid = label+'_'+r['id']
                        wav = str(out/'wavs'/label/(uid+'.wav'))
                        writer.writerow([wav, r['wav'], base, r['text']])
                        print(json.dumps(dict(id=uid, text=r['text'], ref_audio=base,
                                              aux_ref_audio_paths=aux, out_wav=wav, seed=42,
                                              speed=1.)), file=jobs)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('out', type=Path)
    parser.add_argument('--count', type=int, choices=[20, 200], default=20)
    args = parser.parse_args()
    prepare(args.out.resolve(), args.count)
