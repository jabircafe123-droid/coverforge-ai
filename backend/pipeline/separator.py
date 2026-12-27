"""Stem separation module: Demucs v4 neural separation with Mid/Side DSP fallback."""

from __future__ import annotations

from pathlib import Path
import shutil
import subprocess
import numpy as np
import soundfile as sf


def separate_instrumental(input_path: str, output_dir: str) -> dict:
    """Return path to instrumental backing track using Demucs v4 if installed, else DSP fallback."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem_out = out_dir / "instrumental.wav"

    # Preferred: Demucs v4 (neural 4-stem separation)
    if shutil.which("demucs"):
        demucs_dir = out_dir / "demucs_tmp"
        cmd = [
            "demucs",
            "--two-stems=vocals",
            "-n",
            "htdemucs",
            "-o",
            str(demucs_dir),
            input_path,
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode == 0:
            found = list(demucs_dir.rglob("no_vocals.wav"))
            if found:
                shutil.copy2(found[0], stem_out)
                return {"path": str(stem_out), "method": "demucs-htdemucs"}

    # Fallback: Stereo Mid/Side vocal suppression preserving sub-bass (<185 Hz)
    audio, sr = sf.read(input_path, always_2d=True)
    if audio.shape[1] >= 2:
        left, right = audio[:, 0], audio[:, 1]
        mid = 0.5 * (left + right)
        side = 0.5 * (left - right)
        alpha = float(1.0 - np.exp(-2.0 * np.pi * 185.0 / sr))
        lp = np.empty_like(mid)
        acc = 0.0
        for i in range(len(mid)):
            acc += alpha * (mid[i] - acc)
            lp[i] = acc
        reduced_mid = lp + (mid - lp) * 0.14
        out_l = np.clip(reduced_mid + side * 1.45, -0.98, 0.98)
        out_r = np.clip(reduced_mid - side * 1.45, -0.98, 0.98)
        inst = np.stack([out_l, out_r], axis=1)
        method = "dsp-mid-side"
    else:
        inst = audio
        method = "mono-passthrough"

    sf.write(str(stem_out), inst.astype(np.float32), sr)
    return {"path": str(stem_out), "method": method}
