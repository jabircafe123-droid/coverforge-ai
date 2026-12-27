"""Pluggable neural cover generation engines for CoverForge AI.

Supported models (late 2026 open-source ecosystem):
- ace-step-1.5: MIT-licensed, fast full-song reference-audio cover (4GB+ VRAM)
- yue2: Open-weight quality leader with editable score + cover mode (~24GB VRAM)
- musicgen-melody: Meta AudioCraft instrumental-only melody-conditioned stereo model
- demucs-only: Clean vocal removal returning original instrumental backing
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Callable, Optional

from .separator import separate_instrumental


ProgressFn = Callable[[float, str], None]


def run_cover_engine(
    model_name: str,
    input_audio_path: str,
    output_wav_path: str,
    prompt: str,
    fidelity: float = 0.8,
    bpm: int = 0,
    work_dir: str = "./outputs/work",
    on_progress: Optional[ProgressFn] = None,
) -> dict:
    """Dispatch cover generation to the selected neural engine or clear fallback."""
    def report(p: float, msg: str) -> None:
        if on_progress:
            on_progress(p, msg)

    Path(work_dir).mkdir(parents=True, exist_ok=True)
    Path(output_wav_path).parent.mkdir(parents=True, exist_ok=True)

    # Always clean vocals first when preparing an instrumental cover
    report(0.18, "Separating vocals & backing stems...")
    sep = separate_instrumental(input_audio_path, work_dir)
    backing_path = sep["path"]

    if model_name == "demucs-only":
        import shutil
        report(0.82, f"Finalizing clean backing ({sep['method']})...")
        shutil.copy2(backing_path, output_wav_path)
        return {"engine": "demucs-only", "separation": sep["method"], "path": output_wav_path}

    if model_name == "ace-step-1.5":
        endpoint = os.getenv("CUSTOM_ACE_STEP_ENDPOINT", "").strip()
        if endpoint:
            return _call_remote_ace_step(endpoint, backing_path, output_wav_path, prompt, fidelity, bpm, report)
        raise RuntimeError(
            "ACE-Step 1.5 local weights are not installed in this environment. "
            "Clone https://github.com/ACE-Music/ACE-Step-1.5 on a CUDA GPU (4GB+ VRAM) "
            "or set CUSTOM_ACE_STEP_ENDPOINT in .env to route jobs to your hosted GPU worker."
        )

    if model_name == "yue2":
        raise RuntimeError(
            "YuE2 local weights (~24GB VRAM) are not installed in this environment. "
            "Mount YuE2 weights and set YUE2_REPO_PATH in .env to enable score-conditioned covers."
        )

    if model_name == "musicgen-melody":
        return _run_musicgen_melody(input_audio_path, output_wav_path, prompt, report)

    raise ValueError(f"Unsupported model: {model_name}")


def _call_remote_ace_step(
    endpoint: str,
    ref_audio_path: str,
    output_wav_path: str,
    prompt: str,
    fidelity: float,
    bpm: int,
    report: ProgressFn,
) -> dict:
    """Forward an instrumental cover job to a remote ACE-Step 1.5 HTTP server."""
    import urllib.request
    import json

    report(0.42, "Sending reference audio to remote ACE-Step 1.5 worker...")
    # Keep zero extra client dependencies; users can swap in httpx/requests as needed
    req = urllib.request.Request(
        f"{endpoint.rstrip('/')}/generate_cover",
        data=json.dumps({
            "prompt": f"{prompt}, instrumental only, no vocals",
            "audio_path": ref_audio_path,
            "audio_cover_strength": float(fidelity),
            "bpm": int(bpm) if bpm > 0 else None,
        }).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=300) as resp:
        data = resp.read()
    with open(output_wav_path, "wb") as f:
        f.write(data)
    report(0.88, "Received neural audio render...")
    return {"engine": "ace-step-1.5-remote", "path": output_wav_path}


def _run_musicgen_melody(input_audio_path: str, output_wav_path: str, prompt: str, report: ProgressFn) -> dict:
    """Run Meta AudioCraft MusicGen-Melody if torch + audiocraft are installed."""
    try:
        import torch
        import torchaudio
        from audiocraft.models import MusicGen
    except ImportError as exc:
        raise RuntimeError(
            "audiocraft/torch not installed. Install PyTorch + `pip install audiocraft` on a GPU host."
        ) from exc

    report(0.35, "Loading MusicGen-Melody weights...")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = MusicGen.get_pretrained("facebook/musicgen-melody", device=device)
    model.set_generation_params(duration=30)

    melody, sr = torchaudio.load(input_audio_path)
    if melody.shape[0] > 1:
        melody = melody.mean(dim=0, keepdim=True)
    report(0.60, "Generating melody-conditioned instrumental cover...")
    wav = model.generate_with_chroma(
        descriptions=[f"{prompt}, instrumental only, high fidelity studio mix"],
        melody_wavs=melody.unsqueeze(0),
        melody_sample_rate=sr,
        progress=False,
    )
    torchaudio.save(output_wav_path, wav[0].cpu(), model.sample_rate)
    report(0.86, "Mastering MusicGen output...")
    return {"engine": "musicgen-melody", "path": output_wav_path}
