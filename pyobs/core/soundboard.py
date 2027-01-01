"""Built-in broadcast Soundboard with synthesized SFX and custom WAV/MP3 pad loading."""

from __future__ import annotations

import os
import subprocess
import threading
import wave
from typing import Dict, List, Optional, Tuple

import numpy as np

from pyobs.models import SoundPadConfig


def synthesize_builtin_sfx(name: str, sr: int = 48000) -> np.ndarray:
    """Generate crisp stereo float32 broadcast sound effects in pure NumPy."""
    if name == "airhorn":
        dur = 0.85
        n = int(sr * dur)
        t = np.linspace(0, dur, n, dtype=np.float32)
        env = np.minimum(1.0, t / 0.02) * np.clip((dur - t) / 0.14, 0.0, 1.0)
        sig = np.zeros(n, dtype=np.float32)
        for f in (420.0, 526.0, 629.0, 842.0):
            # Brassy sawtooth harmonic stack
            sig += 0.22 * np.tanh(2.5 * np.sin(2 * np.pi * f * t + 0.35 * np.sin(2 * np.pi * 6.0 * t)))
        mono = np.tanh(sig * 1.4) * env * 0.55
        return np.stack([mono, mono], axis=1)

    if name == "applause":
        dur = 1.6
        n = int(sr * dur)
        t = np.linspace(0, dur, n, dtype=np.float32)
        env = np.minimum(1.0, t / 0.18) * np.clip((dur - t) / 0.55, 0.0, 1.0)
        noise_l = np.random.normal(0, 1, n).astype(np.float32)
        noise_r = np.random.normal(0, 1, n).astype(np.float32)
        # Rhythmic burst modulation simulating claps
        claps = 0.6 + 0.4 * np.abs(np.sin(2 * np.pi * 11.5 * t)) * np.abs(np.sin(2 * np.pi * 7.3 * t + 0.8))
        out = np.stack([noise_l, noise_r], axis=1) * (env * claps * 0.24)[:, None]
        return out

    if name == "ding":
        dur = 0.9
        n = int(sr * dur)
        t = np.linspace(0, dur, n, dtype=np.float32)
        env = np.exp(-t * 5.2)
        mono = (0.65 * np.sin(2 * np.pi * 1046.5 * t) + 0.30 * np.sin(2 * np.pi * 2093.0 * t) + 0.15 * np.sin(2 * np.pi * 3136.0 * t)) * env * 0.55
        return np.stack([mono, mono], axis=1)

    if name == "whoosh":
        dur = 0.55
        n = int(sr * dur)
        t = np.linspace(0, dur, n, dtype=np.float32)
        env = np.maximum(0.0, np.sin(np.pi * t / dur)) ** 1.6
        sweep = np.sin(2 * np.pi * (120.0 + 700.0 * (t / dur)) * t) * 0.25
        noise = np.random.normal(0, 0.35, n).astype(np.float32)
        mono = (noise + sweep) * env * 0.55
        pan_l = np.cos(0.5 * np.pi * (t / dur))
        pan_r = np.sin(0.5 * np.pi * (t / dur))
        return np.stack([mono * pan_l, mono * pan_r], axis=1)

    if name == "rimshot":
        dur = 0.95
        n = int(sr * dur)
        out = np.zeros(n, dtype=np.float32)
        # Ba-dum-tsss: tom1, tom2, cymbal splash
        for offset, freq, decay, amp in ((0.0, 190.0, 18.0, 0.65), (0.16, 130.0, 14.0, 0.72)):
            i0 = int(offset * sr)
            ln = min(n - i0, int(0.22 * sr))
            tt = np.linspace(0, ln / sr, ln, dtype=np.float32)
            out[i0 : i0 + ln] += np.sin(2 * np.pi * freq * np.exp(-tt * 3.0) * tt) * np.exp(-tt * decay) * amp
        i0 = int(0.36 * sr)
        ln = n - i0
        tt = np.linspace(0, ln / sr, ln, dtype=np.float32)
        out[i0:] += np.random.normal(0, 0.42, ln).astype(np.float32) * np.exp(-tt * 4.5)
        return np.stack([out, out], axis=1)

    if name == "bass_drop":
        dur = 1.1
        n = int(sr * dur)
        t = np.linspace(0, dur, n, dtype=np.float32)
        freq = 140.0 * np.exp(-t * 2.1) + 32.0
        phase = 2 * np.pi * np.cumsum(freq) / sr
        env = np.minimum(1.0, t / 0.015) * np.exp(-t * 2.3)
        mono = np.tanh(np.sin(phase) * 1.8) * env * 0.65
        return np.stack([mono, mono], axis=1)

    if name == "chime":
        dur = 0.8
        n = int(sr * dur)
        t = np.linspace(0, dur, n, dtype=np.float32)
        out = np.zeros(n, dtype=np.float32)
        for offset, f in ((0.0, 587.33), (0.12, 880.0), (0.24, 1174.66)):
            i0 = int(offset * sr)
            ln = n - i0
            tt = np.linspace(0, ln / sr, ln, dtype=np.float32)
            out[i0:] += np.sin(2 * np.pi * f * tt) * np.exp(-tt * 5.5) * 0.35
        return np.stack([out, out], axis=1)

    # victory fanfare
    dur = 1.1
    n = int(sr * dur)
    out = np.zeros(n, dtype=np.float32)
    notes = [(0.0, 523.25, 0.14), (0.15, 659.25, 0.14), (0.30, 783.99, 0.14), (0.45, 1046.5, 0.55)]
    for start, f, d in notes:
        i0 = int(start * sr)
        ln = min(n - i0, int(d * sr))
        tt = np.linspace(0, ln / sr, ln, dtype=np.float32)
        env = np.minimum(1.0, tt / 0.01) * np.exp(-tt * 3.0)
        out[i0 : i0 + ln] += (0.55 * np.sin(2 * np.pi * f * tt) + 0.25 * np.sin(4 * np.pi * f * tt)) * env * 0.45
    return np.stack([out, out], axis=1)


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

    MAX_CACHE_ENTRIES = 32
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
