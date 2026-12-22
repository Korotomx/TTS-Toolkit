"""Measure local PCM WAV files in argument order."""
import argparse
import json
import math
from pathlib import Path
from typing import Any
import wave

import numpy as np


def read_wav_mono_float(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as wf:
        ch = wf.getnchannels()
        sw = wf.getsampwidth()
        sr = wf.getframerate()
        n = wf.getnframes()
        raw = wf.readframes(n)
    if not n or len(raw) != n * ch * sw or sr < 8000:
        raise ValueError("Expected nonempty PCM WAV at 8 kHz or above")
    if sw == 2:
        data = np.frombuffer(raw, dtype="<i2").astype(np.float64) / 32768.0
    elif sw == 3:
        b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
        vals = (b[:, 0].astype(np.int32) | (b[:, 1].astype(np.int32) << 8) | (b[:, 2].astype(np.int32) << 16))
        vals = np.where(vals >= (1 << 23), vals - (1 << 24), vals)
        data = vals.astype(np.float64) / float(2**23)
    elif sw == 4:
        data = np.frombuffer(raw, dtype="<i4").astype(np.float64) / float(2**31)
    else:
        raise ValueError(f"Unsupported sample width {sw} in {path}")
    if ch > 1:
        data = data.reshape(-1, ch).mean(axis=1)
    return data, sr


def yin_f0_track(
    x: np.ndarray,
    sr: int,
    fmin: float = 100.0,
    fmax: float = 550.0,
    frame_ms: float = 30.0,
    hop_ms: float = 10.0,
    yin_thresh: float = 0.15,
) -> tuple[np.ndarray, np.ndarray]:
    """Pure-NumPy YIN (CMNDF) F0 estimator with parabolic interpolation & median smoothing."""
    # Decimate by integer factor if sr >= 32000 for speed (keeps Nyquist >= 8kHz, plenty for F0 <= 550Hz)
    decim = 2 if sr >= 32000 else 1
    if decim > 1:
        # Simple anti-alias box/triangular filter before decimation
        kernel = np.array([0.25, 0.5, 0.25], dtype=np.float64)
        x_ds = np.convolve(x, kernel, mode="same")[::decim]
        sr_ds = sr // decim
    else:
        x_ds = x
        sr_ds = sr

    frame_len = int(round(sr_ds * frame_ms / 1000.0))
    hop_len = int(round(sr_ds * hop_ms / 1000.0))
    tau_min = max(2, int(math.floor(sr_ds / fmax)))
    tau_max = min(frame_len // 2, int(math.ceil(sr_ds / fmin)))
    W = frame_len - tau_max
    if len(x_ds) < frame_len or W < 16 or tau_max <= tau_min:
        return np.array([], dtype=np.float64), np.array([], dtype=np.float64)

    n_frames = 1 + (len(x_ds) - frame_len) // hop_len
    f0 = np.full(n_frames, np.nan, dtype=np.float64)
    rms_arr = np.zeros(n_frames, dtype=np.float64)

    # Frame energy gate
    peak_rms = 0.0
    frames = []
    for i in range(n_frames):
        seg = x_ds[i * hop_len : i * hop_len + frame_len]
        r = math.sqrt(float(np.mean(seg * seg)) + 1e-12)
        rms_arr[i] = r
        if r > peak_rms:
            peak_rms = r
        frames.append(seg)

    abs_gate = 10 ** (-38.0 / 20.0)
    rel_gate = peak_rms * (10 ** (-26.0 / 20.0))
    gate = max(abs_gate, rel_gate)

    # FFT size for fast autocorrelation-based difference function
    nfft = 1
    while nfft < frame_len + W:
        nfft <<= 1

    for i, seg in enumerate(frames):
        if rms_arr[i] < gate:
            continue
        seg0 = seg - np.mean(seg)
        # Difference function d(tau) = sum_{j=0}^{W-1} (x[j] - x[j+tau])^2
        # = sum x[j]^2 + sum x[j+tau]^2 - 2 * cross_corr(tau)
        x_w = seg0[:W]
        e0 = float(np.dot(x_w, x_w))
        if e0 < 1e-10:
            continue
        # cumulative energy of seg0^2
        cs = np.empty(len(seg0) + 1, dtype=np.float64)
        cs[0] = 0.0
        np.cumsum(seg0 * seg0, out=cs[1:])
        taus = np.arange(0, tau_max + 1)
        e_tau = cs[taus + W] - cs[taus]
        # cross-correlation via FFT: corr[tau] = sum_{j=0}^{W-1} seg0[j] * seg0[j+tau]
        F1 = np.fft.rfft(x_w, n=nfft)
        F2 = np.fft.rfft(seg0, n=nfft)
        corr = np.fft.irfft(np.conj(F1) * F2, n=nfft)[: tau_max + 1]
        d = np.maximum(0.0, e0 + e_tau - 2.0 * corr)
        d[0] = 0.0

        # Cumulative mean normalized difference function (CMNDF)
        cmndf = np.ones(tau_max + 1, dtype=np.float64)
        running = np.cumsum(d[1:])
        idx = np.arange(1, tau_max + 1, dtype=np.float64)
        valid = running > 1e-12
        cmndf[1:][valid] = d[1:][valid] * idx[valid] / running[valid]

        # First dip below threshold in [tau_min, tau_max]
        sub = cmndf[tau_min : tau_max + 1]
        below = np.flatnonzero(sub < yin_thresh)
        if below.size > 0:
            k = int(below[0]) + tau_min
            while k + 1 <= tau_max and cmndf[k + 1] < cmndf[k]:
                k += 1
            tau_est = float(k)
            if tau_min < k < tau_max:
                y0, y1, y2 = cmndf[k - 1], cmndf[k], cmndf[k + 1]
                denom = (y0 - 2.0 * y1 + y2)
                if abs(denom) > 1e-12:
                    tau_est = k + 0.5 * (y0 - y2) / denom
            freq = sr_ds / tau_est
            if fmin <= freq <= fmax:
                f0[i] = freq

    # 3-frame median filter on finite neighbors to kill isolated octave spikes
    f0_smooth = f0.copy()
    for i in range(1, n_frames - 1):
        if np.isfinite(f0[i]):
            win = [f0[j] for j in (i - 1, i, i + 1) if np.isfinite(f0[j])]
            if len(win) >= 2:
                f0_smooth[i] = float(np.median(win))
            else:
                # isolated single voiced frame -> drop as glitch
                f0_smooth[i] = np.nan
    return f0_smooth, rms_arr


def analyze_wav(path: Path, chars: int | None = None) -> dict[str, Any]:
    x, sr = read_wav_mono_float(path)
    dur = len(x) / sr if sr > 0 else 0.0
    peak = float(np.max(np.abs(x))) if len(x) else 0.0
    clip_ratio = float(np.mean(np.abs(x) >= 0.99)) if len(x) else 0.0

    # Frame-level RMS (25ms window, 10ms hop)
    win = int(round(sr * 0.025))
    hop = int(round(sr * 0.010))
    if len(x) < win:
        n_frames = 1
        frame_rms = np.array([math.sqrt(float(np.mean(x * x)) + 1e-12)])
    else:
        n_frames = 1 + (len(x) - win) // hop
        # Vectorized framing via stride_tricks
        shape = (n_frames, win)
        strides = (x.strides[0] * hop, x.strides[0])
        F = np.lib.stride_tricks.as_strided(x, shape=shape, strides=strides)
        frame_rms = np.sqrt(np.mean(F * F, axis=1) + 1e-12)

    frame_db = 20.0 * np.log10(frame_rms + 1e-12)
    overall_rms_db = 20.0 * np.log10(math.sqrt(float(np.mean(x * x)) + 1e-12))

    # Silence thresholds: absolute -38 dBFS and separately relative -26 dB below P95
    p95_db = float(np.percentile(frame_db, 95))
    sil_thresh_abs = -38.0
    sil_thresh_rel = max(-45.0, p95_db - 26.0)
    active_mask = frame_db > sil_thresh_rel
    active_abs_mask = frame_db > sil_thresh_abs

    silence_ratio_rel = float(np.mean(~active_mask))
    silence_ratio_abs = float(np.mean(~active_abs_mask))
    active_dur_s = float(np.sum(active_mask)) * (hop / sr)

    active_idx = np.flatnonzero(active_mask)
    if active_idx.size > 0:
        lead_sil_s = float(active_idx[0]) * (hop / sr)
        trail_sil_s = max(0.0, dur - (float(active_idx[-1]) * (hop / sr) + win / sr))
        span_dur_s = max(0.01, dur - lead_sil_s - trail_sil_s)
        internal_sil_ratio = float(np.mean(~active_mask[active_idx[0] : active_idx[-1] + 1]))
        act_db = frame_db[active_mask]
        energy_dyn_p95_p10 = float(np.percentile(act_db, 95) - np.percentile(act_db, 10))
        energy_dyn_p90_p10 = float(np.percentile(act_db, 90) - np.percentile(act_db, 10))
        energy_std_db = float(np.std(act_db))
        active_rms_db = float(np.mean(act_db))
    else:
        lead_sil_s = dur
        trail_sil_s = dur
        span_dur_s = 0.0
        internal_sil_ratio = 1.0
        energy_dyn_p95_p10 = 0.0
        energy_dyn_p90_p10 = 0.0
        energy_std_db = 0.0
        active_rms_db = -120.0

    # Spectral centroid on active frames
    spec_centroids = []
    if len(x) >= win and active_idx.size > 0:
        hann = np.hanning(win)
        freqs = np.fft.rfftfreq(win, d=1.0 / sr)
        # sample up to 200 active frames uniformly for speed
        sel = active_idx if len(active_idx) <= 200 else active_idx[np.linspace(0, len(active_idx) - 1, 200, dtype=int)]
        for idx in sel:
            seg = x[idx * hop : idx * hop + win] * hann
            mag = np.abs(np.fft.rfft(seg))
            s = float(np.sum(mag))
            if s > 1e-9:
                spec_centroids.append(float(np.sum(freqs * mag) / s))
    spec_centroid_hz = float(np.median(spec_centroids)) if spec_centroids else 0.0

    # Envelope repetition proxy: normalized autocorrelation of active frame_rms at lags 0.5s..5.0s
    rep_peak_corr = 0.0
    rep_peak_lag_s = 0.0
    if len(frame_rms) > 120:
        env = frame_rms - np.mean(frame_rms)
        denom = float(np.dot(env, env))
        if denom > 1e-12:
            min_lag = 50   # 0.5s
            max_lag = min(len(env) // 2, 500)  # up to 5.0s
            if max_lag > min_lag:
                ac = np.array([float(np.dot(env[:-l], env[l:])) / denom for l in range(min_lag, max_lag)])
                best_i = int(np.argmax(ac))
                rep_peak_corr = float(ac[best_i])
                rep_peak_lag_s = round((min_lag + best_i) * 0.01, 2)

    # YIN F0 tracking
    f0, _ = yin_f0_track(x, sr)
    voiced = f0[np.isfinite(f0)]
    voiced_ratio = float(len(voiced) / len(f0)) if len(f0) > 0 else 0.0
    if len(voiced) >= 5:
        f0_med = float(np.median(voiced))
        f0_mean = float(np.mean(voiced))
        st = 12.0 * np.log2(voiced / f0_med)
        f0_std_st = float(np.std(st))
        f0_iqr_st = float(np.percentile(st, 75) - np.percentile(st, 25))
        f0_range_st = float(np.percentile(st, 95) - np.percentile(st, 5))
        f0_p95_hz = float(np.percentile(voiced, 95))
        f0_p05_hz = float(np.percentile(voiced, 5))
    else:
        f0_med = f0_mean = f0_std_st = f0_iqr_st = f0_range_st = f0_p95_hz = f0_p05_hz = None

    res: dict[str, Any] = {
        "sr": sr,
        "duration_s": round(dur, 3),
        "active_dur_s": round(active_dur_s, 3),
        "lead_sil_s": round(lead_sil_s, 3),
        "trail_sil_s": round(trail_sil_s, 3),
        "silence_ratio_rel": round(silence_ratio_rel, 4),
        "silence_ratio_abs": round(silence_ratio_abs, 4),
        "internal_sil_ratio": round(internal_sil_ratio, 4),
        "overall_rms_db": round(overall_rms_db, 2),
        "active_rms_db": round(active_rms_db, 2),
        "peak": round(peak, 4),
        "clip_ratio": round(clip_ratio, 6),
        "energy_dyn_p95_p10_db": round(energy_dyn_p95_p10, 2),
        "energy_dyn_p90_p10_db": round(energy_dyn_p90_p10, 2),
        "energy_std_db": round(energy_std_db, 2),
        "spec_centroid_hz": round(spec_centroid_hz, 1),
        "voiced_ratio": round(voiced_ratio, 4),
        "f0_voiced_frames": int(len(voiced)),
        "f0_median_hz": round(f0_med, 1) if f0_med is not None else None,
        "f0_mean_hz": round(f0_mean, 1) if f0_mean is not None else None,
        "f0_std_st": round(f0_std_st, 2) if f0_std_st is not None else None,
        "f0_iqr_st": round(f0_iqr_st, 2) if f0_iqr_st is not None else None,
        "f0_range_st": round(f0_range_st, 2) if f0_range_st is not None else None,
        "f0_p05_hz": round(f0_p05_hz, 1) if f0_p05_hz is not None else None,
        "f0_p95_hz": round(f0_p95_hz, 1) if f0_p95_hz is not None else None,
        "rep_peak_corr": round(rep_peak_corr, 3),
        "rep_peak_lag_s": rep_peak_lag_s,
    }
    if chars is not None and dur > 0:
        res["cps_total"] = round(chars / dur, 2)
        res["cps_active"] = round(chars / max(active_dur_s, 0.05), 2)
    return res


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio", nargs="+", type=Path)
    args = parser.parse_args()
    print(json.dumps([analyze_wav(path) for path in args.audio], indent=2, allow_nan=False))
