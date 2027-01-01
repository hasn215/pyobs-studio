"""Real-time stereo audio mixer with live capture, VU metering, and PCM streaming."""

from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from pyobs.models import AudioChannelConfig

try:
    import sounddevice as sd
except Exception:
    sd = None


MIN_DB = -60.0


def linear_to_db(level: float) -> float:
    if level <= 1e-6:
        return MIN_DB
    return max(MIN_DB, min(0.0, 20.0 * math.log10(level)))


@dataclass
class MeterReading:
    left_db: float = MIN_DB
    right_db: float = MIN_DB
    peak_left_db: float = MIN_DB
    peak_right_db: float = MIN_DB
    clipping: bool = False


class _AudioChannelState:
    """Runtime capture state and ring buffer for one audio channel."""

    def __init__(self, config: AudioChannelConfig, sample_rate: int, channels: int):
        self.config = config
        self.sample_rate = sample_rate
        self.channels = channels
        self._lock = threading.Lock()
        self._chunks: List[np.ndarray] = []
        self._stream = None
        self._phase: float = 0.0
        self.meter = MeterReading()
        self._peak_hold_l: float = MIN_DB
        self._peak_hold_r: float = MIN_DB
        self._peak_hold_time_l: float = 0.0
        self._peak_hold_time_r: float = 0.0
        self.device_active: bool = False
        self.status_message: str = ""
        self._open_capture()

    def _open_capture(self) -> None:
        self.close()
        if self.config.channel_type == "test_tone":
            self.device_active = True
            self.status_message = f"Tone {int(self.config.frequency)} Hz"
            return

        if sd is None:
            self.status_message = "No audio backend (silent)"
            return

        try:
            dev_idx = self.config.device_index
            # For desktop audio, try to find a loopback/monitor device if none chosen
            if dev_idx is None and self.config.channel_type == "desktop":
                dev_idx = AudioMixer.find_loopback_device()
                if dev_idx is None:
                    self.status_message = "No loopback device"
                    return

            dev_info = sd.query_devices(dev_idx, kind="input")
            in_ch = min(self.channels, max(1, int(dev_info.get("max_input_channels", 1))))

            def _cb(indata, frames, time_info, status):
                arr = np.array(indata, dtype=np.float32, copy=True)
                if arr.ndim == 1:
                    arr = np.stack([arr, arr], axis=1)
                elif arr.shape[1] == 1 and self.channels == 2:
                    arr = np.repeat(arr, 2, axis=1)
                elif arr.shape[1] > self.channels:
                    arr = arr[:, : self.channels]
                with self._lock:
                    self._chunks.append(arr)
                    if len(self._chunks) > 16:
                        self._chunks = self._chunks[-8:]

            self._stream = sd.InputStream(
                device=dev_idx,
                samplerate=self.sample_rate,
                channels=in_ch,
                dtype="float32",
                blocksize=1024,
                callback=_cb,
            )
            self._stream.start()
            self.device_active = True
            self.status_message = str(dev_info.get("name", "Active"))[:28]
        except Exception:
            self._stream = None
            self.device_active = False
            self.status_message = "Device unavailable"

    def read_block(self, num_frames: int) -> np.ndarray:
        """Return (num_frames, channels) float32 block with volume & mute applied, updating meters."""
        now = time.perf_counter()
        raw = np.zeros((num_frames, self.channels), dtype=np.float32)

        if self.config.channel_type == "test_tone":
            freq = max(40.0, min(4000.0, float(self.config.frequency)))
            t = (np.arange(num_frames, dtype=np.float32) + self._phase) / float(self.sample_rate)
            self._phase = (self._phase + num_frames) % self.sample_rate
            # Gentle broadcast -18 dBFS tone with subtle stereo shimmer
            wave_l = 0.14 * np.sin(2.0 * np.pi * freq * t)
            wave_r = 0.14 * np.sin(2.0 * np.pi * (freq * 1.003) * t + 0.4)
            raw[:, 0] = wave_l
            if self.channels > 1:
                raw[:, 1] = wave_r
        else:
            with self._lock:
                if self._chunks:
                    joined = np.concatenate(self._chunks, axis=0)
                    if len(joined) >= num_frames:
                        raw = joined[:num_frames]
                        rem = joined[num_frames:]
                        self._chunks = [rem] if len(rem) > 0 else []
                    else:
                        raw[: len(joined)] = joined
                        self._chunks = []

        if self.config.muted or self.config.volume <= 0.001:
            out = np.zeros_like(raw)
        else:
            out = raw * float(self.config.volume)

        # Compute RMS and peak dB per channel
        rms_l = float(np.sqrt(np.mean(out[:, 0] ** 2)))
        rms_r = float(np.sqrt(np.mean(out[:, 1] ** 2))) if self.channels > 1 else rms_l
        peak_l = float(np.max(np.abs(out[:, 0])))
        peak_r = float(np.max(np.abs(out[:, 1]))) if self.channels > 1 else peak_l

        db_l = linear_to_db(rms_l * 1.414)
        db_r = linear_to_db(rms_r * 1.414)
        pdb_l = linear_to_db(peak_l)
        pdb_r = linear_to_db(peak_r)

        # Smooth falloff + 1.2s peak hold
        if pdb_l >= self._peak_hold_l or (now - self._peak_hold_time_l) > 1.2:
            self._peak_hold_l = pdb_l
            self._peak_hold_time_l = now
        else:
            self._peak_hold_l = max(MIN_DB, self._peak_hold_l - 0.6)

        if pdb_r >= self._peak_hold_r or (now - self._peak_hold_time_r) > 1.2:
            self._peak_hold_r = pdb_r
            self._peak_hold_time_r = now
        else:
            self._peak_hold_r = max(MIN_DB, self._peak_hold_r - 0.6)

        self.meter = MeterReading(
            left_db=db_l,
            right_db=db_r,
            peak_left_db=self._peak_hold_l,
            peak_right_db=self._peak_hold_r,
            clipping=(peak_l >= 0.99 or peak_r >= 0.99),
        )
        return out

    def close(self) -> None:
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:
                pass
            self._stream = None
        self.device_active = False


class AudioMixer:
    """Mixes multiple stereo audio channels, exposes VU meters, and pushes PCM to FFmpeg outputs."""

    def __init__(self, channels_cfg: List[AudioChannelConfig], sample_rate: int = 48000, num_channels: int = 2):
        self.sample_rate = sample_rate
        self.num_channels = num_channels
        self._lock = threading.RLock()
        self._states: Dict[str, _AudioChannelState] = {}
        self._configs: List[AudioChannelConfig] = []
        self._pcm_callbacks: List[Callable[[bytes], None]] = []
        self._master_meter = MeterReading()
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._block_frames = 1024  # ~21.3ms at 48kHz
        self.sync_channels(channels_cfg)

    @staticmethod
    def list_input_devices() -> List[Dict[str, object]]:
        if sd is None:
            return []
        try:
            devices = sd.query_devices()
            result = []
            for idx, d in enumerate(devices):
                if int(d.get("max_input_channels", 0)) > 0:
                    result.append(
                        {
                            "index": idx,
                            "name": str(d.get("name", f"Device {idx}")),
                            "channels": int(d.get("max_input_channels", 1)),
                            "samplerate": int(d.get("default_samplerate", 48000)),
                        }
                    )
            return result
        except Exception:
            return []

    @staticmethod
    def find_loopback_device() -> Optional[int]:
        for dev in AudioMixer.list_input_devices():
            name = str(dev["name"]).lower()
            if any(k in name for k in ("monitor", "loopback", "stereo mix", "what u hear", "blackhole")):
                return int(dev["index"])
        return None

    def sync_channels(self, channels_cfg: List[AudioChannelConfig]) -> None:
        with self._lock:
            self._configs = channels_cfg
            valid_ids = {c.id for c in channels_cfg}
            for cid in list(self._states.keys()):
                if cid not in valid_ids:
                    self._states.pop(cid).close()
            for cfg in channels_cfg:
                state = self._states.get(cfg.id)
                if state is None:
                    self._states[cfg.id] = _AudioChannelState(cfg, self.sample_rate, self.num_channels)
                else:
                    need_reopen = (
                        state.config.channel_type != cfg.channel_type
                        or state.config.device_index != cfg.device_index
                    )
                    state.config = cfg
                    if need_reopen:
                        state._open_capture()

    def add_pcm_callback(self, cb: Callable[[bytes], None]) -> None:
        with self._lock:
            if cb not in self._pcm_callbacks:
                self._pcm_callbacks.append(cb)

    def remove_pcm_callback(self, cb: Callable[[bytes], None]) -> None:
        with self._lock:
            if cb in self._pcm_callbacks:
                self._pcm_callbacks.remove(cb)

    def get_meter(self, channel_id: str) -> MeterReading:
        with self._lock:
            st = self._states.get(channel_id)
            return st.meter if st is not None else MeterReading()

    def get_channel_status(self, channel_id: str) -> str:
        with self._lock:
            st = self._states.get(channel_id)
            return st.status_message if st is not None else ""

    def get_master_meter(self) -> MeterReading:
        with self._lock:
            return self._master_meter

    def mix_block(self, num_frames: Optional[int] = None) -> Tuple[np.ndarray, bytes]:
        """Mix one block of stereo float32 audio and return (float32_array, s16le_bytes)."""
        n = num_frames or self._block_frames
        mix = np.zeros((n, self.num_channels), dtype=np.float32)
        with self._lock:
            for cfg in self._configs:
                st = self._states.get(cfg.id)
                if st is not None:
                    mix += st.read_block(n)

            # Soft-clip limiter to prevent harsh digital distortion
            mix = np.tanh(mix)
            rms_l = float(np.sqrt(np.mean(mix[:, 0] ** 2)))
            rms_r = float(np.sqrt(np.mean(mix[:, 1] ** 2))) if self.num_channels > 1 else rms_l
            peak_l = float(np.max(np.abs(mix[:, 0])))
            peak_r = float(np.max(np.abs(mix[:, 1]))) if self.num_channels > 1 else peak_l
            self._master_meter = MeterReading(
                left_db=linear_to_db(rms_l * 1.414),
                right_db=linear_to_db(rms_r * 1.414),
                peak_left_db=linear_to_db(peak_l),
                peak_right_db=linear_to_db(peak_r),
                clipping=(peak_l >= 0.98 or peak_r >= 0.98),
            )
            callbacks = list(self._pcm_callbacks)

        pcm_i16 = np.clip(mix * 32767.0, -32768, 32767).astype("<i2")
        pcm_bytes = pcm_i16.tobytes()

        for cb in callbacks:
            try:
                cb(pcm_bytes)
            except Exception:
                pass
        return mix, pcm_bytes

    def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._running = False
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.0)
        with self._lock:
            for st in self._states.values():
                st.close()
            self._states.clear()

    def _loop(self) -> None:
        block_dur = self._block_frames / float(self.sample_rate)
        next_tick = time.perf_counter()
        while self._running:
            self.mix_block(self._block_frames)
            next_tick += block_dur
            now = time.perf_counter()
            if next_tick < now - block_dur * 2:
                next_tick = now
            delay = next_tick - now
            if delay > 0:
                time.sleep(delay)
