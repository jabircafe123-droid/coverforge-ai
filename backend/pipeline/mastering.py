"""Mastering chain: soft saturation, DC removal, and -14 LUFS loudness normalization."""

from __future__ import annotations

import numpy as np
import soundfile as sf


def master_audio(input_path: str, output_path: str, target_lufs: float = -14.0, drive: float = 0.15) -> str:
    """Apply gentle analog saturation, peak limiting, and LUFS loudness normalization."""
    audio, sr = sf.read(input_path, always_2d=True)
    audio = audio.astype(np.float64)

    # Remove DC offset per channel
    audio -= np.mean(audio, axis=0, keepdims=True)

    # Soft tanh tape saturation
    if drive > 0:
        k = 1.0 + float(np.clip(drive, 0.0, 1.0)) * 2.5
        audio = np.tanh(audio * k) / np.tanh(k)

    # Loudness normalization via pyloudnorm if installed
    try:
        import pyloudnorm as pyln

        meter = pyln.Meter(sr)
        loudness = meter.integrated_loudness(audio)
        if np.isfinite(loudness):
            audio = pyln.normalize.loudness(audio, loudness, target_lufs)
    except Exception:
        # RMS fallback target ~ -14 dBFS
        rms = float(np.sqrt(np.mean(audio ** 2))) + 1e-9
        target_rms = 10 ** (target_lufs / 20.0)
        audio = audio * min(4.0, target_rms / rms)

    # True-peak ceiling limiter (-1.0 dBTP)
    peak = float(np.max(np.abs(audio))) + 1e-9
    ceiling = 0.891
    if peak > ceiling:
        audio = audio * (ceiling / peak)

    sf.write(output_path, audio.astype(np.float32), sr, subtype="PCM_16")
    return output_path
