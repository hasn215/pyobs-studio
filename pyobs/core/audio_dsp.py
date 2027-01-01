"""Per-channel pro Audio DSP: Noise Gate, Compressor, High-Pass, 3-Band EQ, Sync Offset."""

from __future__ import annotations

import math

import numpy as np

from pyobs.models import AudioDSPConfig


class AudioDSPProcessor:
    """Real-time stereo audio DSP processor for an AudioMixer channel."""

    def __init__(self, sample_rate: int = 48000, channels: int = 2):
        self.sr = sample_rate
        self.channels = channels
        self._gate_gain: float = 1.0
        self._comp_gain: float = 1.0
        # 1.0s sync offset ring buffer
        self._delay_cap = sample_rate
        self._delay_buf = np.zeros((self._delay_cap, channels), dtype=np.float32)
        self._delay_pos: int = 0

    def process(self, block: np.ndarray, cfg: AudioDSPConfig) -> np.ndarray:
        if block.size == 0:
            return block

        out = block.astype(np.float32, copy=True)
        n = out.shape[0]

        # 1. Sync delay offset (0..1000 ms)
        delay_ms = max(0, min(950, int(cfg.sync_offset_ms)))
        if delay_ms > 0:
            delay_samples = int(self.sr * delay_ms / 1000.0)
            idx = (self._delay_pos + np.arange(n, dtype=np.int64)) % self._delay_cap
            r_idx = (idx - delay_samples) % self._delay_cap
            delayed = self._delay_buf[r_idx].copy()
            self._delay_buf[idx] = out
            self._delay_pos = (self._delay_pos + n) % self._delay_cap
            out = delayed

        # 2. High-pass filter + 3-Band EQ in frequency domain
        need_eq = (
            cfg.high_pass_enabled
            or abs(cfg.eq_low_db) > 0.1
            or abs(cfg.eq_mid_db) > 0.1
            or abs(cfg.eq_high_db) > 0.1
        )
        if need_eq and n >= 64:
            freqs = np.fft.rfftfreq(n, d=1.0 / self.sr)
            curve = np.ones_like(freqs, dtype=np.float32)
            if cfg.high_pass_enabled:
                fc = max(20.0, float(cfg.high_pass_hz))
                curve *= (freqs ** 2) / (freqs ** 2 + fc ** 2)
            if abs(cfg.eq_low_db) > 0.1:
                g = 10.0 ** (cfg.eq_low_db / 20.0)
                w = np.clip(1.0 - freqs / 350.0, 0.0, 1.0)
                curve *= 1.0 + (g - 1.0) * w
            if abs(cfg.eq_mid_db) > 0.1:
                g = 10.0 ** (cfg.eq_mid_db / 20.0)
                w = np.exp(-0.5 * ((freqs - 1200.0) / 700.0) ** 2)
                curve *= 1.0 + (g - 1.0) * w
            if abs(cfg.eq_high_db) > 0.1:
                g = 10.0 ** (cfg.eq_high_db / 20.0)
                w = np.clip((freqs - 3000.0) / 4000.0, 0.0, 1.0)
                curve *= 1.0 + (g - 1.0) * w

            for ch in range(out.shape[1]):
                spec = np.fft.rfft(out[:, ch])
                out[:, ch] = np.fft.irfft(spec * curve, n=n).astype(np.float32)

        # 3. Noise Gate
        if cfg.noise_gate_enabled:
            rms = float(np.sqrt(np.mean(out * out)))
            db = 20.0 * math.log10(max(1e-6, rms))
            target_g = 1.0 if db >= cfg.noise_gate_db else 0.0
            smooth = 0.35 if target_g > self._gate_gain else 0.12
            self._gate_gain += (target_g - self._gate_gain) * smooth
            out *= self._gate_gain

        # 4. Dynamics Compressor
        if cfg.compressor_enabled:
            rms = float(np.sqrt(np.mean(out * out)))
            db = 20.0 * math.log10(max(1e-6, rms))
            thresh = float(cfg.compressor_threshold_db)
            ratio = max(1.2, float(cfg.compressor_ratio))
            if db > thresh:
                over = db - thresh
                reduced = thresh + over / ratio
                gain_db = reduced - db
                target_c = 10.0 ** (gain_db / 20.0)
            else:
                target_c = 1.0
            # Gentle makeup gain (+3 dB) for broadcast presence
            self._comp_gain += (target_c - self._comp_gain) * 0.25
            out *= self._comp_gain * 1.25

        return out
