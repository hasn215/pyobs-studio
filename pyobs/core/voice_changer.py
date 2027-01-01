"""Real-time low-latency Voice Changer DSP engine with stateful biquad IIR filters and 12 built-in voices."""

from __future__ import annotations

import math
from typing import Dict, List, Tuple

import numpy as np

from pyobs.models import VoiceChangerConfig


# (preset_id, display_name, emoji, short_desc, default_pitch_semitones)
VOICE_PRESETS: List[Tuple[str, str, str, str, float]] = [
    ("normal", "Normal (Bypass)", "🎙", "Clean natural voice", 0.0),
    ("studio_host", "Studio Radio Host", "📻", "Warm broadcast EQ + punchy compressor", 0.0),
    ("deep_titan", "Deep Bass / Titan", "🗿", "Deep resonant movie-trailer voice", -5.0),
    ("chipmunk", "Chipmunk / Helium", "🐿", "High-pitched energetic cartoon voice", 7.0),
    ("robot", "Cyber Robot", "🤖", "Metallic ring-modulated android voice", 0.0),
    ("demon", "Dark Demon", "👹", "Sub-octave layered dark cavern voice", -7.0),
    ("radio", "Walkie-Talkie Radio", "📡", "Tactical radio bandpass + crisp crunch", 0.0),
    ("megaphone", "Megaphone / PA", "📢", "Loud stadium PA distortion + slapback", 0.0),
    ("alien", "Sci-Fi Alien", "👽", "LFO-swept extraterrestrial modulation", 2.0),
    ("cave", "Cathedral / Cave", "🏔", "Deep spacious multi-tap echo reverb", 0.0),
    ("retro_8bit", "8-Bit Retro Mic", "👾", "Bit-crushed chiptune arcade voice", 0.0),
    ("telephone", "Lo-Fi Telephone", "☎", "Classic narrowband phone line", 0.0),
]

VOICE_PRESET_MAP: Dict[str, Tuple[str, str, str, str, float]] = {p[0]: p for p in VOICE_PRESETS}


class BiquadFilter:
    """Click-free stateful Direct Form II Transposed biquad IIR filter (RBJ cookbook)."""

    def __init__(self, sample_rate: int = 48000):
        self.sr = float(sample_rate)
        self.b0 = 1.0
        self.b1 = 0.0
        self.b2 = 0.0
        self.a1 = 0.0
        self.a2 = 0.0
        self._z1 = 0.0
        self._z2 = 0.0
        self._sig: Tuple[object, ...] = ()

    def _set_coeffs(self, b0: float, b1: float, b2: float, a0: float, a1: float, a2: float) -> None:
        self.b0 = b0 / a0
        self.b1 = b1 / a0
        self.b2 = b2 / a0
        self.a1 = a1 / a0
        self.a2 = a2 / a0

    def configure(self, kind: str, freq_hz: float, q: float = 0.707, gain_db: float = 0.0) -> None:
        freq_hz = max(20.0, min(self.sr * 0.45, float(freq_hz)))
        q = max(0.2, min(10.0, float(q)))
        sig = (kind, round(freq_hz, 1), round(q, 3), round(gain_db, 2))
        if sig == self._sig:
            return
        prev_kind = self._sig[0] if self._sig else None
        self._sig = sig
        if prev_kind is not None and prev_kind != kind:
            self._z1 = 0.0
            self._z2 = 0.0

        w0 = 2.0 * math.pi * freq_hz / self.sr
        cos_w0 = math.cos(w0)
        sin_w0 = math.sin(w0)
        alpha = sin_w0 / (2.0 * q)
        A = 10.0 ** (gain_db / 40.0)

        if kind == "highpass":
            self._set_coeffs((1 + cos_w0) / 2, -(1 + cos_w0), (1 + cos_w0) / 2, 1 + alpha, -2 * cos_w0, 1 - alpha)
        elif kind == "lowpass":
            self._set_coeffs((1 - cos_w0) / 2, 1 - cos_w0, (1 - cos_w0) / 2, 1 + alpha, -2 * cos_w0, 1 - alpha)
        elif kind == "bandpass":
            self._set_coeffs(alpha, 0.0, -alpha, 1 + alpha, -2 * cos_w0, 1 - alpha)
        elif kind == "peaking":
            self._set_coeffs(1 + alpha * A, -2 * cos_w0, 1 - alpha * A, 1 + alpha / A, -2 * cos_w0, 1 - alpha / A)
        elif kind == "lowshelf":
            sq = 2.0 * math.sqrt(A) * alpha
            self._set_coeffs(
                A * ((A + 1) - (A - 1) * cos_w0 + sq),
                2 * A * ((A - 1) - (A + 1) * cos_w0),
                A * ((A + 1) - (A - 1) * cos_w0 - sq),
                (A + 1) + (A - 1) * cos_w0 + sq,
                -2 * ((A - 1) + (A + 1) * cos_w0),
                (A + 1) + (A - 1) * cos_w0 - sq,
            )
        elif kind == "highshelf":
            sq = 2.0 * math.sqrt(A) * alpha
            self._set_coeffs(
                A * ((A + 1) + (A - 1) * cos_w0 + sq),
                -2 * A * ((A - 1) + (A + 1) * cos_w0),
                A * ((A + 1) + (A - 1) * cos_w0 - sq),
                (A + 1) - (A - 1) * cos_w0 + sq,
                2 * ((A - 1) - (A + 1) * cos_w0),
                (A + 1) - (A - 1) * cos_w0 - sq,
            )

    def reset(self) -> None:
        self._z1 = 0.0
        self._z2 = 0.0

    def process(self, x: np.ndarray) -> np.ndarray:
        b0, b1, b2, a1, a2 = self.b0, self.b1, self.b2, self.a1, self.a2
        if b0 == 1.0 and b1 == 0.0 and b2 == 0.0 and a1 == 0.0 and a2 == 0.0:
            return x
        z1, z2 = self._z1, self._z2
        # Pure Python list iteration avoids per-sample NumPy scalar boxing (~6-8x faster)
        xs = x.tolist()
        out = [0.0] * len(xs)
        for i, xi in enumerate(xs):
            yi = b0 * xi + z1
            z1 = b1 * xi - a1 * yi + z2
            z2 = b2 * xi - a2 * yi
            out[i] = yi
        self._z1 = z1 if math.isfinite(z1) else 0.0
        self._z2 = z2 if math.isfinite(z2) else 0.0
        return np.asarray(out, dtype=np.float32)


class _PitchShifter:
    """Real-time dual-tap Hann-windowed delay-line pitch shifter (zero-click, pure NumPy)."""

    def __init__(self, sample_rate: int = 48000, window_ms: float = 42.0):
        self.sr = sample_rate
        self.win = max(256, int(sample_rate * window_ms / 1000.0))
        self.buf_len = self.win * 4
        self._buf = np.zeros(self.buf_len, dtype=np.float32)
        self._write_pos = 0
        self._phase = 0.0

    def process_mono(self, x: np.ndarray, semitones: float) -> np.ndarray:
        if abs(semitones) < 0.05 or len(x) == 0:
            return x
        n = len(x)
        ratio = 2.0 ** (semitones / 12.0)
        delay_delta = 1.0 - ratio

        w_idx = (self._write_pos + np.arange(n, dtype=np.int64)) % self.buf_len
        self._buf[w_idx] = x

        # Use float64 for phase/delay indices to avoid float32 modulo rounding to buf_len (IndexError)
        steps = np.arange(n, dtype=np.float64)
        p1 = (self._phase + steps * (delay_delta / self.win)) % 1.0
        p2 = (p1 + 0.5) % 1.0

        d1 = p1 * self.win + 16.0
        d2 = p2 * self.win + 16.0

        g1 = 0.5 * (1.0 - np.cos(2.0 * np.pi * p1))
        g2 = 0.5 * (1.0 - np.cos(2.0 * np.pi * p2))

        r1 = (self._write_pos + steps - d1) % self.buf_len
        r2 = (self._write_pos + steps - d2) % self.buf_len

        i1 = np.floor(r1).astype(np.int64) % self.buf_len
        f1 = r1 - np.floor(r1)
        s1 = self._buf[i1] * (1.0 - f1) + self._buf[(i1 + 1) % self.buf_len] * f1

        i2 = np.floor(r2).astype(np.int64) % self.buf_len
        f2 = r2 - np.floor(r2)
        s2 = self._buf[i2] * (1.0 - f2) + self._buf[(i2 + 1) % self.buf_len] * f2

        self._write_pos = (self._write_pos + n) % self.buf_len
        self._phase = float((self._phase + n * (delay_delta / self.win)) % 1.0)
        return (s1 * g1 + s2 * g2).astype(np.float32)


class VoiceChangerProcessor:
    """Applies click-free real-time voice effects to stereo float32 PCM blocks."""

    def __init__(self, sample_rate: int = 48000):
        self.sr = sample_rate
        self._shifter_main = _PitchShifter(sample_rate, window_ms=42.0)
        self._shifter_sub = _PitchShifter(sample_rate, window_ms=52.0)
        self._ring_phase: float = 0.0
        self._alien_phase: float = 0.0
        self._alien_lfo_phase: float = 0.0
        self._last_preset: str = "normal"

        # Stateful biquads (zero block-edge clicking!)
        self._flt_hp = BiquadFilter(sample_rate)
        self._flt_lp = BiquadFilter(sample_rate)
        self._flt_low = BiquadFilter(sample_rate)
        self._flt_high = BiquadFilter(sample_rate)

        # Reverb / echo delay buffer (1.0 second) + stateful stereo widening tail (18 samples)
        self._delay_len = sample_rate
        self._delay_buf = np.zeros(self._delay_len, dtype=np.float32)
        self._delay_pos = 0
        self._stereo_tail = np.zeros(18, dtype=np.float32)
        self._radio_hiss_gain: float = 0.0

    def _multi_tap_reverb(self, x: np.ndarray, taps_ms: List[Tuple[float, float]], feedback: float = 0.35) -> np.ndarray:
        n = len(x)
        buf = self._delay_buf
        blen = self._delay_len
        min_d = max(1, min(int(ms * self.sr / 1000.0) for ms, _ in taps_ms))
        out = np.empty(n, dtype=np.float32)

        # Process in chunks <= min_tap so short taps (e.g. 11ms on Robot) always read fresh audio, never stale 1s-old data
        offset = 0
        while offset < n:
            chunk = min(n - offset, min_d)
            pos = self._delay_pos
            idx = (pos + np.arange(chunk, dtype=np.int64)) % blen
            wet = np.zeros(chunk, dtype=np.float32)
            for ms, gain in taps_ms:
                d = max(1, int(ms * self.sr / 1000.0))
                r_idx = (idx - d) % blen
                wet += buf[r_idx] * gain
            buf[idx] = np.clip(x[offset : offset + chunk] + wet * feedback, -1.5, 1.5)
            out[offset : offset + chunk] = wet
            self._delay_pos = (pos + chunk) % blen
            offset += chunk
        return out

    def process(self, stereo: np.ndarray, config: VoiceChangerConfig) -> np.ndarray:
        if not config.enabled or config.preset == "normal":
            return stereo
        if stereo.size == 0:
            return stereo

        n = stereo.shape[0]
        channels = stereo.shape[1] if stereo.ndim > 1 else 1
        mono = np.mean(stereo, axis=1).astype(np.float32) if channels > 1 else stereo.astype(np.float32)
        preset = config.preset
        if preset != self._last_preset:
            self._last_preset = preset
            self._flt_hp.reset()
            self._flt_lp.reset()
            self._flt_low.reset()
            self._flt_high.reset()
            self._stereo_tail.fill(0.0)

        base_pitch = VOICE_PRESET_MAP.get(preset, ("normal", "", "", "", 0.0))[4]
        total_pitch = max(-12.0, min(12.0, base_pitch + float(config.pitch_semitones)))

        out = mono

        if preset == "studio_host":
            if abs(total_pitch) >= 0.1:
                out = self._shifter_main.process_mono(out, total_pitch)
            self._flt_hp.configure("highpass", 80.0, 0.707)
            self._flt_low.configure("lowshelf", 180.0, 0.7, 4.0)
            self._flt_high.configure("peaking", 4200.0, 1.1, 3.2)
            out = self._flt_high.process(self._flt_low.process(self._flt_hp.process(out)))
            out = np.tanh(out * 1.45) * 0.85

        elif preset == "deep_titan":
            out = self._shifter_main.process_mono(out, total_pitch)
            self._flt_low.configure("lowshelf", 160.0, 0.7, 5.5)
            out = self._flt_low.process(out)
            out = np.tanh(out * 1.35) * 0.9

        elif preset == "chipmunk":
            out = self._shifter_main.process_mono(out, total_pitch)
            self._flt_high.configure("highshelf", 2200.0, 0.7, 3.5)
            out = self._flt_high.process(out)

        elif preset == "robot":
            if abs(total_pitch) >= 0.1:
                out = self._shifter_main.process_mono(out, total_pitch)
            dphi = 2.0 * np.pi * 62.0 / float(self.sr)
            ph = self._ring_phase + np.arange(n, dtype=np.float64) * dphi
            self._ring_phase = float((ph[-1] + dphi) % (2.0 * np.pi))
            carrier = np.sin(ph).astype(np.float32)
            ring = out * carrier
            comb = self._multi_tap_reverb(ring, [(11.0, 0.55), (23.0, 0.35)], feedback=0.42)
            out = np.tanh((ring * 0.75 + comb * 0.65 + out * 0.25) * 1.5)

        elif preset == "demon":
            shifted = self._shifter_main.process_mono(out, total_pitch)
            sub = self._shifter_sub.process_mono(out, max(-12.0, total_pitch - 4.0))
            grit = np.tanh((shifted * 0.8 + sub * 0.55) * 2.0) * 0.82
            rev = self._multi_tap_reverb(grit, [(55.0, 0.45), (118.0, 0.32), (210.0, 0.22)], feedback=0.40)
            out = grit * 0.85 + rev * 0.55

        elif preset == "radio":
            self._flt_hp.configure("highpass", 420.0, 0.8)
            self._flt_lp.configure("lowpass", 2600.0, 0.8)
            bp = self._flt_lp.process(self._flt_hp.process(out)) * 1.9
            crisp = np.tanh(bp * 2.2) * 0.78
            rms = float(np.sqrt(np.mean(mono * mono)))
            target_hiss = 0.012 if rms > 0.015 else 0.0
            self._radio_hiss_gain += (target_hiss - self._radio_hiss_gain) * 0.25
            if self._radio_hiss_gain > 1e-4:
                hiss = np.random.uniform(-self._radio_hiss_gain, self._radio_hiss_gain, size=n).astype(np.float32)
                out = crisp + hiss
            else:
                out = crisp

        elif preset == "megaphone":
            self._flt_hp.configure("highpass", 550.0, 0.9)
            self._flt_lp.configure("lowpass", 3100.0, 0.9)
            bp = self._flt_lp.process(self._flt_hp.process(out)) * 2.2
            dist = np.tanh(bp * 2.8) * 0.72
            slap = self._multi_tap_reverb(dist, [(68.0, 0.36), (140.0, 0.18)], feedback=0.22)
            out = dist + slap * 0.5

        elif preset == "alien":
            shifted = self._shifter_main.process_mono(out, total_pitch)
            # Continuous phase integration avoids FM frequency drift / aliasing explosion
            dlfo = 2.0 * np.pi * 4.5 / float(self.sr)
            lfo_ph = self._alien_lfo_phase + np.arange(n, dtype=np.float64) * dlfo
            self._alien_lfo_phase = float((lfo_ph[-1] + dlfo) % (2.0 * np.pi))
            inst_freq = 85.0 + 45.0 * np.sin(lfo_ph)
            dphi = 2.0 * np.pi * inst_freq / float(self.sr)
            ph = self._alien_phase + np.cumsum(dphi)
            self._alien_phase = float(ph[-1] % (2.0 * np.pi))
            mod = np.sin(ph).astype(np.float32)
            wet = shifted * (0.45 + 0.55 * mod)
            echo = self._multi_tap_reverb(wet, [(34.0, 0.45), (82.0, 0.30)], feedback=0.38)
            out = np.tanh((wet + echo * 0.6) * 1.25)

        elif preset == "cave":
            if abs(total_pitch) >= 0.1:
                out = self._shifter_main.process_mono(out, total_pitch)
            rev = self._multi_tap_reverb(
                out,
                [(48.0, 0.50), (96.0, 0.42), (162.0, 0.34), (245.0, 0.26), (340.0, 0.18)],
                feedback=0.45,
            )
            out = out * 0.72 + rev * 0.68

        elif preset == "retro_8bit":
            if abs(total_pitch) >= 0.1:
                out = self._shifter_main.process_mono(out, total_pitch)
            step = 6
            decimated = np.repeat(out[::step], step)[:n]
            levels = 14.0
            out = np.round(decimated * levels) / levels

        elif preset == "telephone":
            self._flt_hp.configure("highpass", 340.0, 0.75)
            self._flt_lp.configure("lowpass", 3000.0, 0.75)
            bp = self._flt_lp.process(self._flt_hp.process(out)) * 1.65
            out = np.tanh(bp * 1.45) * 0.82

        mix = max(0.0, min(1.0, float(config.mix)))
        blended = mono * (1.0 - mix) + out * mix
        blended = np.clip(blended, -1.0, 1.0).astype(np.float32)

        if channels == 2:
            if preset in ("cave", "alien", "demon"):
                # Stateful 18-sample delay line for right channel (zero 47 Hz wrap-around clicks)
                d = len(self._stereo_tail)
                if n >= d:
                    right = np.concatenate([self._stereo_tail, blended[:-d]])
                    self._stereo_tail = blended[-d:].copy()
                else:
                    combined = np.concatenate([self._stereo_tail, blended])
                    right = combined[:n]
                    self._stereo_tail = combined[-d:].copy()
                return np.stack([blended, right], axis=1)
            return np.stack([blended, blended], axis=1)
        return blended[:, None] if stereo.ndim > 1 else blended


def synthesize_voice_preview_clip(preset: str, sample_rate: int = 48000, duration_sec: float = 1.4) -> np.ndarray:
    """Generate a synthetic vowel-formant phrase and run it through the voice preset for auditioning."""
    n = int(sample_rate * duration_sec)
    t = np.linspace(0.0, duration_sec, n, dtype=np.float32)
    f0 = 140.0 + 22.0 * np.sin(2.0 * np.pi * 1.3 * t) - 18.0 * (t / duration_sec)
    phase = 2.0 * np.pi * np.cumsum(f0) / sample_rate
    glottal = (
        0.55 * np.sin(phase)
        + 0.30 * np.sin(2 * phase)
        + 0.18 * np.sin(3 * phase)
        + 0.12 * np.sin(4 * phase)
        + 0.08 * np.sin(5 * phase)
    )
    env = np.zeros(n, dtype=np.float32)
    for start, dur in ((0.06, 0.24), (0.34, 0.26), (0.68, 0.22), (0.94, 0.38)):
        i0 = int(start * sample_rate)
        i1 = min(n, int((start + dur) * sample_rate))
        if i1 > i0:
            env[i0:i1] = np.hanning(i1 - i0)
    dry_mono = (glottal * env * 0.42).astype(np.float32)
    dry_stereo = np.stack([dry_mono, dry_mono], axis=1)

    proc = VoiceChangerProcessor(sample_rate)
    cfg = VoiceChangerConfig(enabled=(preset != "normal"), preset=preset, mix=1.0)
    out = np.zeros_like(dry_stereo)
    blk = 1024
    for pos in range(0, n, blk):
        chunk = dry_stereo[pos : pos + blk]
        out[pos : pos + len(chunk)] = proc.process(chunk, cfg)
    return out
