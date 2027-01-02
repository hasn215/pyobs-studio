"""Built-in broadcast Soundboard with 30 real recorded sound clips and custom WAV/MP3/OGG pad loading."""

from __future__ import annotations

import os
import subprocess
import sys
import threading
import wave
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from pyobs.models import SoundPadConfig


# 30 curated real recorded sound effects & human voice reactions bundled in assets/sounds/*.ogg
# Tuple: (id, display_name, emoji, category, accent_hex)
BUILTIN_SOUND_CATALOG: List[Tuple[str, str, str, str, str]] = [
    ("airhorn", "Air Horn", "📯", "Hype", "#f97316"),
    ("applause", "Applause", "👏", "Crowd", "#22c55e"),
    ("victory", "Victory Fanfare", "🏆", "Hype", "#eab308"),
    ("drum_roll", "Drum Roll", "🥁", "Hype", "#f59e0b"),
    ("rimshot", "Ba Dum Tss", "😂", "Comedy", "#ec4899"),
    ("sad_trombone", "Sad Trombone", "🎺", "Comedy", "#6366f1"),
    ("laugh_track", "Crowd Laugh", "🤣", "Crowd", "#a855f7"),
    ("crowd_ooh", "Crowd Ooh!", "😮", "Crowd", "#38bdf8"),
    ("crowd_boo", "Crowd Boo", "👎", "Crowd", "#ef4444"),
    ("crickets", "Crickets", "🦗", "Comedy", "#10b981"),
    ("buzzer", "Wrong Buzzer", "❌", "Game", "#dc2626"),
    ("cash_register", "Cha-Ching!", "💰", "Hype", "#16a34a"),
    ("door_knock", "Door Knock", "🚪", "Troll", "#d97706"),
    ("glass_shatter", "Glass Shatter", "💥", "Action", "#06b6d4"),
    ("explosion", "Explosion", "💣", "Action", "#ef4444"),
    ("thunder", "Thunder Clap", "⚡", "Action", "#6366f1"),
    ("gunshot", "Gunshot", "🔫", "Action", "#b91c1c"),
    ("gong", "Dramatic Gong", "🔔", "Hype", "#f59e0b"),
    ("fart", "Fart", "💨", "Comedy", "#84cc16"),
    ("burp", "Burp", "🤢", "Comedy", "#65a30d"),
    ("wilhelm_scream", "Wilhelm Scream", "😱", "Voices", "#e11d48"),
    ("evil_laugh", "Evil Laugh", "😈", "Voices", "#9333ea"),
    ("giggle", "Giggle", "🤭", "Voices", "#f472b6"),
    ("sneeze", "Achoo Sneeze", "🤧", "Voices", "#14b8a6"),
    ("snore", "Snoring", "😴", "Voices", "#64748b"),
    ("police_siren", "Police Siren", "🚨", "Troll", "#2563eb"),
    ("car_horn", "Car Horn", "🚗", "Troll", "#ea580c"),
    ("ref_whistle", "Ref Whistle", "😗", "Game", "#0ea5e9"),
    ("camera_shutter", "Camera Snap", "📸", "Game", "#475569"),
    ("record_scratch", "Vinyl Scratch", "💿", "Comedy", "#8b5cf6"),
]

SOUNDBOARD_CATEGORIES: List[str] = ["All", "Hype", "Crowd", "Comedy", "Voices", "Action", "Game", "Troll", "Custom"]

# Map legacy v2/v3 synthetic pad names to real bundled recordings
_LEGACY_SOUND_ALIASES: Dict[str, str] = {
    "ding": "gong",
    "chime": "cash_register",
    "whoosh": "record_scratch",
    "bass_drop": "explosion",
}


def _sounds_dir() -> Optional[Path]:
    """Locate the bundled assets/sounds directory in both source and PyInstaller builds."""
    candidates: List[Path] = []
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        candidates.append(Path(meipass) / "assets" / "sounds")
    if getattr(sys, "frozen", False):
        exe_dir = Path(sys.executable).resolve().parent
        candidates.append(exe_dir / "assets" / "sounds")
        candidates.append(exe_dir / "_internal" / "assets" / "sounds")
    # Source checkout: pyobs/core/soundboard.py -> ../../assets/sounds
    candidates.append(Path(__file__).resolve().parent.parent.parent / "assets" / "sounds")
    for c in candidates:
        if c.is_dir():
            return c
    return None


def resolve_sound_asset(name: str) -> Optional[str]:
    """Return the path to a bundled real audio clip (.ogg/.wav/.mp3) for the given sound ID."""
    if not name:
        return None
    sdir = _sounds_dir()
    if sdir is None:
        return None
    key = _LEGACY_SOUND_ALIASES.get(name, name)
    for ext in (".ogg", ".wav", ".mp3"):
        cand = sdir / f"{key}{ext}"
        if cand.is_file():
            return str(cand)
    return None


def resolve_voice_preview_asset() -> Optional[str]:
    """Return path to the bundled real human speech test phrase for Voice Changer auditioning."""
    sdir = _sounds_dir()
    if sdir is None:
        return None
    cand = sdir / "_voice_preview.ogg"
    return str(cand) if cand.is_file() else None


def synthesize_builtin_sfx(name: str, sr: int = 48000) -> np.ndarray:
    """Load real bundled sound effect by ID, falling back to procedural audio only if assets are missing."""
    asset = resolve_sound_asset(name)
    if asset:
        loaded = load_audio_file_pcm(asset, sample_rate=sr)
        if loaded is not None and len(loaded) > 0:
            return loaded

    # Minimal fallback if assets directory was stripped
    dur = 0.5
    n = int(sr * dur)
    t = np.linspace(0, dur, n, dtype=np.float32)
    env = np.minimum(1.0, t / 0.01) * np.exp(-t * 6.0)
    mono = (0.5 * np.sin(2 * np.pi * 660.0 * t) + 0.25 * np.sin(2 * np.pi * 990.0 * t)) * env * 0.5
    return np.stack([mono, mono], axis=1)


def load_audio_file_pcm(path: str, sample_rate: int = 48000) -> Optional[np.ndarray]:
    """Load any WAV/MP3/OGG/FLAC audio file as stereo float32 PCM using FFmpeg or wave."""
    if not path or not os.path.isfile(path):
        return None
    from pyobs.core.output import _no_window_kwargs, find_ffmpeg

    ffmpeg_bin = find_ffmpeg()
    if ffmpeg_bin:
        try:
            proc = subprocess.run(
                [
                    ffmpeg_bin,
                    "-v", "error",
                    "-i", path,
                    "-f", "f32le",
                    "-ac", "2",
                    "-ar", str(sample_rate),
                    "pipe:1",
                ],
                capture_output=True,
                timeout=15,
                check=True,
                **_no_window_kwargs(),
            )
            arr = np.frombuffer(proc.stdout, dtype=np.float32)
            if len(arr) >= 2:
                arr = arr[: (len(arr) // 2) * 2].reshape(-1, 2).copy()
                return arr
        except Exception:
            pass

    if path.lower().endswith(".wav"):
        try:
            with wave.open(path, "rb") as wf:
                ch = max(1, wf.getnchannels())
                sw = wf.getsampwidth()
                sr = wf.getframerate() or sample_rate
                raw = wf.readframes(wf.getnframes())
                if sw == 1:
                    arr = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
                elif sw == 2:
                    arr = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
                elif sw == 4:
                    arr = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
                else:
                    return None
                if ch == 1:
                    stereo = np.stack([arr, arr], axis=1)
                else:
                    stereo = arr[: (len(arr) // ch) * ch].reshape(-1, ch)[:, :2]
                if sr != sample_rate and len(stereo) > 1:
                    new_len = max(1, int(round(len(stereo) * sample_rate / float(sr))))
                    x_old = np.linspace(0.0, 1.0, len(stereo), dtype=np.float64)
                    x_new = np.linspace(0.0, 1.0, new_len, dtype=np.float64)
                    stereo = np.stack(
                        [
                            np.interp(x_new, x_old, stereo[:, 0]).astype(np.float32),
                            np.interp(x_new, x_old, stereo[:, 1]).astype(np.float32),
                        ],
                        axis=1,
                    )
                return stereo
        except Exception:
            pass
    return None


class SoundboardEngine:
    """Queues and mixes active soundboard pads into the AudioMixer stereo stream."""

    MAX_CACHE_ENTRIES = 64
    MAX_ACTIVE_VOICES = 12

    def __init__(self, sample_rate: int = 48000, channels: int = 2):
        self.sr = sample_rate
        self.channels = channels
        self._lock = threading.Lock()
        self._cache: Dict[str, np.ndarray] = {}
        self._active: List[Tuple[np.ndarray, int, float]] = []  # (samples, cursor, volume)

    def _enqueue_pcm(self, pcm: np.ndarray, volume: float) -> None:
        arr = pcm if pcm.dtype == np.float32 else pcm.astype(np.float32)
        if arr.ndim == 1:
            arr = arr[:, None]
        with self._lock:
            if len(self._active) >= self.MAX_ACTIVE_VOICES:
                self._active.pop(0)
            self._active.append((arr, 0, max(0.0, min(1.5, float(volume)))))

    def _put_cache(self, key: str, pcm: np.ndarray) -> None:
        with self._lock:
            if len(self._cache) >= self.MAX_CACHE_ENTRIES and key not in self._cache:
                oldest = next(iter(self._cache))
                self._cache.pop(oldest, None)
            self._cache[key] = pcm

    def trigger_pad(self, pad: SoundPadConfig) -> bool:
        key = f"file:{pad.file_path}" if pad.file_path else f"builtin:{pad.builtin_sfx}"
        with self._lock:
            pcm = self._cache.get(key)

        if pcm is None:
            if pad.file_path and os.path.isfile(pad.file_path):
                # Decode external audio file asynchronously so the UI never stalls on FFmpeg
                vol = float(pad.volume)
                fpath = pad.file_path

                def _bg_load() -> None:
                    loaded = load_audio_file_pcm(fpath, self.sr)
                    if loaded is not None and len(loaded) > 0:
                        self._put_cache(key, loaded)
                        self._enqueue_pcm(loaded, vol)

                threading.Thread(target=_bg_load, daemon=True).start()
                return True
            if pad.builtin_sfx:
                pcm = synthesize_builtin_sfx(pad.builtin_sfx, self.sr)
                if pcm is not None:
                    self._put_cache(key, pcm)

        if pcm is None or len(pcm) == 0:
            return False

        self._enqueue_pcm(pcm, pad.volume)
        return True

    def trigger_raw_pcm(self, stereo_pcm: np.ndarray, volume: float = 0.9) -> None:
        if stereo_pcm is None or len(stereo_pcm) == 0:
            return
        self._enqueue_pcm(stereo_pcm, volume)

    def stop_all(self) -> None:
        with self._lock:
            self._active.clear()

    def has_active(self) -> bool:
        return bool(self._active)

    def read_mix(self, num_frames: int) -> np.ndarray:
        if not self._active:
            return np.zeros((num_frames, self.channels), dtype=np.float32)
        out = np.zeros((num_frames, self.channels), dtype=np.float32)
        with self._lock:
            still_playing: List[Tuple[np.ndarray, int, float]] = []
            for samples, cursor, vol in self._active:
                rem = len(samples) - cursor
                take = min(num_frames, rem)
                if take > 0:
                    seg = samples[cursor : cursor + take]
                    if seg.shape[1] == self.channels:
                        out[:take] += seg * vol
                    elif seg.shape[1] == 1 and self.channels > 1:
                        out[:take] += (seg[:, 0:1] * vol)
                    else:
                        c = min(self.channels, seg.shape[1])
                        out[:take, :c] += seg[:, :c] * vol
                    if cursor + take < len(samples):
                        still_playing.append((samples, cursor + take, vol))
            self._active = still_playing
        return out
