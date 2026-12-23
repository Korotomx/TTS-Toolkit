"""Batch LJSpeech inference. Job paths are relative to the caller."""
import argparse
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import soundfile as sf
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import weighted_fusion

ROOT = Path.home() / 'rosy_voice_runtime/GPT-SoVITS'
WEIGHTS = Path('/mnt/d/tts_paper/runs/ljspeech_s42/weights')
PROTOCOL = dict(text_lang='en', prompt_lang='en', prompt_text='',
                text_split_method='cut0', top_k=15, top_p=.95,
                temperature=.90, repetition_penalty=1.25, batch_size=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('jobs', type=Path)
    parser.add_argument('--results', type=Path, required=True)
    parser.add_argument('--sovits-epoch', type=int, default=12)
    parser.add_argument('--gpt-epoch', type=int, default=20)
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    args = parser.parse_args()
    gpu = args.device == 'cuda'
    if gpu:
        torch.cuda.init()
    jobs = [json.loads(line) for line in args.jobs.read_text().splitlines() if line.strip()]
    result = args.results.resolve()
    result.parent.mkdir(parents=True, exist_ok=True)
    outputs = set()
    for j in jobs:
        j['out_wav'] = str(Path(j['out_wav']).resolve())
        if not isinstance(j['seed'], int) or not 0 <= j['seed'] < 2**32:
            raise ValueError('Expected a fixed uint32 seed')
        if j['out_wav'] in outputs:
            raise ValueError('Duplicate output')
        outputs.add(j['out_wav'])
        j['ref_audio'] = str(Path(j['ref_audio']).resolve(strict=True))
        j['aux_ref_audio_paths'] = [str(Path(p).resolve(strict=True))
                                    for p in j.get('aux_ref_audio_paths', [])]
        if len(set(j['aux_ref_audio_paths'])) != len(j['aux_ref_audio_paths']):
            raise ValueError('Duplicate aux')
        if j.get('aux_weights') is not None:
            j['aux_weights'] = weighted_fusion.validate_weights(
                j['aux_weights'], 1 + len(j['aux_ref_audio_paths']),
                source=f"{j.get('id', 'job')}.aux_weights")
    if any(outputs.intersection([j['ref_audio'], *j['aux_ref_audio_paths']]) for j in jobs):
        raise ValueError('Output would overwrite reference')
    gpt = (WEIGHTS / f'GPT/ljspeech_s42-e{args.gpt_epoch}.ckpt').resolve(strict=True)
    sovits, = WEIGHTS.glob(f'SoVITS/ljspeech_s42_e{args.sovits_epoch}_s*.pth')
    sys.dont_write_bytecode = True
    sys.path[:0] = [str(ROOT), str(ROOT / 'GPT_SoVITS')]
    os.chdir(ROOT)
    start = time.perf_counter()
    from TTS_infer_pack.TTS import TTS, TTS_Config
    weighted_fusion.install()
    torch.backends.cudnn.benchmark = False
    cfg = TTS_Config({'custom': dict(TTS_Config.default_configs['v2ProPlus'],
                                     device=args.device, is_half=gpu,
                                     t2s_weights_path=str(gpt), vits_weights_path=str(sovits))})
    cfg.configs_path = str(result.with_suffix('.yaml'))
    model = TTS(cfg)
    if gpu:
        torch.cuda.synchronize()
    meta = dict(device=args.device, gpt=str(gpt), sovits=str(sovits),
                init_s=time.perf_counter()-start, protocol=PROTOCOL,
                init_reserved_mib=torch.cuda.max_memory_reserved()/2**20 if gpu else None)
    with result.open('w') as f, torch.inference_mode():
        for j in jobs:
            if gpu:
                torch.cuda.reset_peak_memory_stats()
            torch.backends.cudnn.benchmark = False
            start = time.perf_counter()
            # Upstream caches auxiliary spectra separately from the primary path.
            if model.prompt_cache['ref_audio_path'] != j['ref_audio']:
                model.prompt_cache['aux_ref_audio_paths'] = []
                model.prompt_cache['refer_spec'] = (model.prompt_cache['refer_spec'] or [])[:1]
            weights = j.get('aux_weights')
            if weights is not None and model.prompt_cache['aux_ref_audio_paths'] != j['aux_ref_audio_paths']:
                # Upstream's set-intersection cache check ignores auxiliary order.
                model.prompt_cache['aux_ref_audio_paths'] = []
                model.prompt_cache['refer_spec'] = (model.prompt_cache['refer_spec'] or [])[:1]
            params = dict(PROTOCOL, text=j['text'], seed=int(j['seed']),
                          speed_factor=j.get('speed', 1.), ref_audio_path=j['ref_audio'],
                          aux_ref_audio_paths=j['aux_ref_audio_paths'])
            with weighted_fusion.fusion_weights(weights):
                (sr, audio), = list(model.run(params))
            if gpu:
                torch.cuda.synchronize()
            elapsed = time.perf_counter()-start
            duration = len(audio)/sr
            if not np.isfinite(audio).all() or not audio.any() or duration < .2:
                raise ValueError(f"Invalid audio for {j['id']}")
            out = Path(j['out_wav'])
            out.parent.mkdir(parents=True, exist_ok=True)
            sf.write(out, audio, sr)
            row = dict(j, **meta, weights=weights, duration_s=duration, elapsed_s=elapsed, rtf=elapsed/duration,
                       allocated_mib=torch.cuda.max_memory_allocated()/2**20 if gpu else None,
                       reserved_mib=torch.cuda.max_memory_reserved()/2**20 if gpu else None)
            print(json.dumps(row), file=f, flush=True)


if __name__ == '__main__':
    main()
