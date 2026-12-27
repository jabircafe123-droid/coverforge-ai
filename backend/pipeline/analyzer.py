"""Audio analysis module: BPM, musical key, bar-level chords, and melody contour."""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import List, Tuple
import numpy as np

NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
KS_MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
KS_MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])


@dataclass
class AnalysisResult:
    duration_sec: float
    sample_rate: int
    bpm: float
    key_root: int
    mode: str
    key_label: str
    chords: List[dict]
    melody_notes: List[Tuple[float, float, int, float]]

    def to_dict(self) -> dict:
        return asdict(self)


def _detect_key(chroma_mean: np.ndarray) -> Tuple[int, str]:
    best_root, best_mode, best_score = 9, "minor", -99.0
    for r in range(12):
        shifted = np.roll(chroma_mean, -r)
        s_maj = float(np.corrcoef(shifted, KS_MAJOR)[0, 1])
        s_min = float(np.corrcoef(shifted, KS_MINOR)[0, 1])
        if np.isfinite(s_maj) and s_maj > best_score:
            best_root, best_mode, best_score = r, "major", s_maj
        if np.isfinite(s_min) and s_min > best_score:
            best_root, best_mode, best_score = r, "minor", s_min
    return best_root, best_mode


def analyze_audio(audio_path: str, max_duration_sec: float = 60.0) -> AnalysisResult:
    """Analyze BPM, key, chords, and melody notes using librosa if available."""
    import librosa

    y, sr = librosa.load(audio_path, sr=22050, mono=True, duration=max_duration_sec)
    duration = float(len(y) / sr)

    tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
    bpm = float(np.atleast_1d(tempo)[0]) if np.size(tempo) else 96.0
    bpm = float(np.clip(round(bpm), 60, 180))

    chroma = librosa.feature.chroma_cqt(y=y, sr=sr)
    chroma_mean = chroma.mean(axis=1)
    key_root, mode = _detect_key(chroma_mean)
    label = f"{NOTE_NAMES[key_root]} {'min' if mode == 'minor' else 'maj'}"

    # Estimate bar-level chords from chroma energy
    sec_per_bar = (60.0 / bpm) * 4.0
    hop = 512
    frames_per_bar = max(1, int(sec_per_bar * sr / hop))
    chords: List[dict] = []
    for b in range(min(8, max(1, chroma.shape[1] // frames_per_bar))):
        seg = chroma[:, b * frames_per_bar : (b + 1) * frames_per_bar].mean(axis=1)
        best = {"root": key_root, "quality": "min" if mode == "minor" else "maj", "score": -1.0}
        for r in range(12):
            maj_s = seg[r] * 1.2 + seg[(r + 4) % 12] + seg[(r + 7) % 12] * 0.8
            min_s = seg[r] * 1.2 + seg[(r + 3) % 12] + seg[(r + 7) % 12] * 0.8
            if maj_s > best["score"]:
                best = {"root": r, "quality": "maj", "score": float(maj_s)}
            if min_s > best["score"]:
                best = {"root": r, "quality": "min", "score": float(min_s)}
        chords.append({"root": best["root"], "quality": best["quality"], "label": f"{NOTE_NAMES[best['root']]}{'m' if best['quality'] == 'min' else ''}"})

    # Extract monophonic melody contour via pYIN
    f0, voiced_flag, _ = librosa.pyin(
        y[: min(len(y), sr * 24)],
        fmin=librosa.note_to_hz("C3"),
        fmax=librosa.note_to_hz("C6"),
        sr=sr,
        hop_length=hop,
    )
    notes: List[Tuple[float, float, int, float]] = []
    beats_per_sec = bpm / 60.0
    cur_midi, start_b, end_b = None, 0.0, 0.0
    for idx, (freq, voiced) in enumerate(zip(f0, voiced_flag)):
        beat = (idx * hop / sr) * beats_per_sec
        if beat >= 32.0:
            break
        if voiced and np.isfinite(freq) and freq > 0:
            m = int(round(librosa.hz_to_midi(freq)))
            if cur_midi == m:
                end_b = beat + (hop / sr) * beats_per_sec
            else:
                if cur_midi is not None and end_b - start_b >= 0.2:
                    notes.append((round(start_b * 4) / 4, round((end_b - start_b) * 4) / 4, cur_midi, 0.85))
                cur_midi, start_b, end_b = m, beat, beat + 0.12
        else:
            if cur_midi is not None and end_b - start_b >= 0.2:
                notes.append((round(start_b * 4) / 4, round((end_b - start_b) * 4) / 4, cur_midi, 0.85))
            cur_midi = None

    return AnalysisResult(
        duration_sec=duration,
        sample_rate=sr,
        bpm=bpm,
        key_root=key_root,
        mode=mode,
        key_label=label,
        chords=chords[:4] if len(chords) >= 4 else chords,
        melody_notes=notes,
    )
