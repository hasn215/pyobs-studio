"""Per-channel pro Audio DSP: Click-free stateful biquad EQ/HPF, Noise Gate, Compressor, Sync Offset."""

from __future__ import annotations

import math

import numpy as np

from pyobs.core.voice_changer import BiquadFilter
from pyobs.models import AudioDSPConfig


class AudioDSPProcessor:
    """Real-time stereo audio DSP processor with stateful biquad filters (zero block clicks)."""

    def __init__(self, sample_rate: int = 48000, channels: int = 2):
        self.sr = sample_rate
        self.channels = channels
        self._gate_gain: float = 1.0
        self._comp_gain: float = 1.0
        self._delay_cap = sample_rate
        self._delay_buf = np.zeros((self._delay_cap, channels), dtype=np.float32)
        self._delay_pos: int = 0

        # Per-channel stateful biquads
        self._hp = [BiquadFilter(sample_rate) for _ in range(channels)]
        self._low = [BiquadFilter(sample_rate) for _ in range(channels)]
        self._mid = [BiquadFilter(sample_rate) for _ in range(channels)]
        self._high = [BiquadFilter(sample_rate) for _ in range(channels)]

    def process(self, block: np.ndarray, cfg: AudioDSPConfig) -> np.ndarray:
        if block.size == 0:
            return block

        out = block.astype(np.float32, copy=True)
        n = out.shape[0]
        ch_count = min(self.channels, out.shape[1])

        # 1. Sync delay offset (0..950 ms)
        delay_ms = max(0, min(950, int(cfg.sync_offset_ms)))
        if delay_ms > 0:
            delay_samples = int(self.sr * delay_ms / 1000.0)
            idx = (self._delay_pos + np.arange(n, dtype=np.int64)) % self._delay_cap
            r_idx = (idx - delay_samples) % self._delay_cap
            delayed = self._delay_buf[r_idx].copy()
            self._delay_buf[idx] = out
            self._delay_pos = (self._delay_pos + n) % self._delay_cap
            out = delayed

        # 2. High-pass & 3-Band Biquad EQ (stateful across blocks)
        for ch in range(ch_count):
            sig = out[:, ch]
            if cfg.high_pass_enabled:
                self._hp[ch].configure("highpass", float(cfg.high_pass_hz), 0.707)
                sig = self._hp[ch].process(sig)
            if abs(cfg.eq_low_db) > 0.1:
                self._low[ch].configure("lowshelf", 200.0, 0.7, float(cfg.eq_low_db))
                sig = self._low[ch].process(sig)
            if abs(cfg.eq_mid_db) > 0.1:
                self._mid[ch].configure("peaking", 1200.0, 1.0, float(cfg.eq_mid_db))
                sig = self._mid[ch].process(sig)
            if abs(cfg.eq_high_db) > 0.1:
                self._high[ch].configure("highshelf", 3800.0, 0.7, float(cfg.eq_high_db))
                sig = self._high[ch].process(sig)
            out[:, ch] = sig

        # 3. Noise Gate
        if cfg.noise_gate_enabled:
            rms = float(np.sqrt(np.mean(out * out)))
            db = 20.0 * math.log10(max(1e-6, rms))
            target_g = 1.0 if db >= cfg.noise_gate_db else 0.0
            smooth = 0.35 if target_g > self._gate_gain else 0.12
            self._gate_gain += (target_g - self._gate_gain) * smooth
            out *= self._gate_gain

        # 4. Broadcast Compressor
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
            self._comp_gain += (target_c - self._comp_gain) * 0.25
            out *= self._comp_gain * 1.25

        return out
