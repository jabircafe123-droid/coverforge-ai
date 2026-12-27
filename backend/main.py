"""FastAPI server exposing CoverForge AI Studio neural backend endpoints."""

from __future__ import annotations

import os
import shutil
import threading
import uuid
from pathlib import Path
from typing import Dict

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse

from .pipeline.analyzer import analyze_audio
from .pipeline.engines import run_cover_engine
from .pipeline.mastering import master_audio

PROJECT_ROOT = Path(__file__).resolve().parent.parent
FRONTEND_HTML = PROJECT_ROOT / "frontend" / "index.html"
OUTPUT_DIR = Path(os.getenv("OUTPUT_DIR", str(PROJECT_ROOT / "outputs")))
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="CoverForge AI Studio", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

JOBS: Dict[str, dict] = {}


def _has_gpu() -> bool:
    try:
        import torch  # type: ignore
        return bool(torch.cuda.is_available())
    except Exception:
        return False


def _has_module(name: str) -> bool:
    try:
        __import__(name)
        return True
    except ImportError:
        return False


@app.get("/", response_class=HTMLResponse)
def serve_studio():
    if FRONTEND_HTML.exists():
        return FileResponse(FRONTEND_HTML, media_type="text/html")
    return HTMLResponse("<h1>CoverForge AI Studio frontend not found.</h1>", status_code=404)


@app.get("/api/health")
def health() -> dict:
    return {
        "status": "ok",
        "gpu": _has_gpu(),
        "models": ["ace-step-1.5", "yue2", "musicgen-melody", "demucs-only"],
        "demucs_installed": shutil.which("demucs") is not None,
        "librosa_installed": _has_module("librosa"),
        "mastering_ready": _has_module("soundfile") and _has_module("pyloudnorm"),
    }


@app.post("/api/analyze")
async def api_analyze(audio: UploadFile = File(...)) -> dict:
    if not _has_module("librosa"):
        raise HTTPException(
            status_code=501,
            detail="librosa is not installed on this server. Browser DSP analysis works without it.",
        )
    job_dir = OUTPUT_DIR / f"analyze_{uuid.uuid4().hex[:8]}"
    job_dir.mkdir(parents=True, exist_ok=True)
    in_path = job_dir / (audio.filename or "input.wav")
    with open(in_path, "wb") as f:
        f.write(await audio.read())
    try:
        result = analyze_audio(str(in_path))
        return result.to_dict()
    finally:
        shutil.rmtree(job_dir, ignore_errors=True)


def _worker(job_id: str, in_path: str, work_dir: Path, prompt: str, model: str, fidelity: float, bpm: int) -> None:
    raw_out = work_dir / "cover_raw.wav"
    master_out = work_dir / "cover_master.wav"
    try:
        JOBS[job_id].update({"status": "running", "progress": 0.1, "message": f"Starting {model}..."})

        def on_progress(p: float, msg: str) -> None:
            JOBS[job_id].update({"progress": float(p), "message": msg})

        run_cover_engine(
            model_name=model,
            input_audio_path=in_path,
            output_wav_path=str(raw_out),
            prompt=prompt,
            fidelity=fidelity,
            bpm=bpm,
            work_dir=str(work_dir),
            on_progress=on_progress,
        )
        on_progress(0.92, "Mastering to -14 LUFS...")
        master_audio(str(raw_out), str(master_out), target_lufs=-14.0, drive=0.14)
        JOBS[job_id].update({
            "status": "completed",
            "progress": 1.0,
            "message": "Cover ready!",
            "output_path": str(master_out),
        })
    except Exception as exc:
        JOBS[job_id].update({
            "status": "failed",
            "progress": 1.0,
            "error": str(exc),
            "message": str(exc),
        })


@app.post("/api/cover")
async def api_cover(
    audio: UploadFile = File(...),
    prompt: str = Form("warm nostalgic lo-fi instrumental"),
    model: str = Form("demucs-only"),
    fidelity: float = Form(0.8),
    bpm: int = Form(0),
) -> dict:
    job_id = uuid.uuid4().hex[:12]
    work_dir = OUTPUT_DIR / job_id
    work_dir.mkdir(parents=True, exist_ok=True)
    in_path = work_dir / (audio.filename or "input.wav")
    with open(in_path, "wb") as f:
        f.write(await audio.read())

    JOBS[job_id] = {
        "job_id": job_id,
        "status": "queued",
        "progress": 0.05,
        "message": "Queued...",
        "model": model,
    }
    t = threading.Thread(
        target=_worker,
        args=(job_id, str(in_path), work_dir, prompt, model, fidelity, bpm),
        daemon=True,
    )
    t.start()
    return {"job_id": job_id, "status": "queued"}


@app.get("/api/jobs/{job_id}")
def api_job_status(job_id: str) -> dict:
    job = JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    return {k: v for k, v in job.items() if k != "output_path"}


@app.get("/api/download/{job_id}")
def api_download(job_id: str):
    job = JOBS.get(job_id)
    if not job or job.get("status") != "completed":
        raise HTTPException(status_code=404, detail="Completed cover not found")
    path = job.get("output_path")
    if not path or not Path(path).exists():
        raise HTTPException(status_code=404, detail="Audio file missing")
    return FileResponse(path, media_type="audio/wav", filename=f"coverforge-{job_id}.wav")
