# CoverForge AI Studio

AI-inspired **instrumental cover maker** featuring a zero-setup **In-Browser Web Audio DSP Studio** (live on GitHub Pages) plus a **self-hosted FastAPI GPU backend** supporting open-source neural audio models (**ACE-Step 1.5**, **YuE2**, **MusicGen-Melody Stereo**, and **Demucs v4**).

## Live Studio
Open the hosted studio directly in your browser:
**[https://jabircafe123-droid.github.io/coverforge-ai/](https://jabircafe123-droid.github.io/coverforge-ai/)**

## Features
- **3 Input Modes:** Built-in demo hooks, drag-and-drop audio upload (`.mp3`, `.wav`, `.m4a`, `.ogg`), or live microphone humming/recording.
- **Client-Side DSP Analysis:** Tempo (BPM), musical key, bar-level chords, and monophonic melody extraction (YIN pitch tracking).
- **8 Synthesis Engines + Prompt Parser:** *Lo-Fi Chill*, *Acoustic Indie*, *Neo-Soul / R&B*, *Synthwave 80s*, *Orchestral Cinema*, *Afrobeats / Trop*, *Deep House*, and *Ambient Piano* with Karplus-Strong plucks, FM Rhodes tines, detuned pads/strings, procedural convolution reverb, stereo delay, tape warmth, and glue compression.
- **5-Stem Console & Exports:** Live mute/solo/volume/reverb/warmth, A/B compare (**Cover / Original / Vocal Cut**), and export to **44.1 kHz Stereo Master WAV**, **individual stems**, and **5-track MIDI (`.mid`)**.

## Self-Hosted Neural GPU Backend

| Engine ID | Model | License | VRAM | Best For |
| --- | --- | --- | --- | --- |
| `ace-step-1.5` | **ACE-Step 1.5** | MIT (commercial OK) | 4 GB+ (light) / 12–24 GB (XL) | Best all-around full-song reference-audio cover |
| `yue2` | **YuE2** | CC BY-NC 4.0 + creator perm | ~24 GB | Highest quality, score-editable remix/cover |
| `musicgen-melody` | **MusicGen-Melody Stereo** | CC BY-NC 4.0 | 8–16 GB | Instrumental-only melody-conditioned backing |
| `demucs-only` | **Demucs v4 (`htdemucs`)** | MIT | CPU or 4 GB+ GPU | Pure vocal removal (automatic DSP Mid/Side fallback) |

```bash
cp .env.example .env
pip install -r backend/requirements.txt
uvicorn backend.main:app --host 0.0.0.0 --port 8000
```

Or deploy via Docker:
```bash
docker build -t coverforge-ai .
docker run -p 8000:8000 coverforge-ai
```

Then switch the studio header toggle to **Neural GPU API**, enter your server URL, and click **Test Link**.
