"""Windows DXGI Desktop Duplication GPU screen capture (OBS-style low-overhead capture).

Uses Windows D3D11/DXGI IDXGIOutputDuplication via `bettercam` (or `dxcam`) to grab
native 3-channel BGR frames directly from the GPU desktop compositor at up to 240 FPS
without slow GDI BitBlt copies. Shares a single reference-counted duplicator per monitor
so multiple scenes or preview dialogs never conflict.
"""

from __future__ import annotations

import os
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

_DXGI_MOD = None
_DXGI_NAME = ""

if os.name == "nt":
    try:
        import bettercam as _bc  # type: ignore

        _DXGI_MOD = _bc
        _DXGI_NAME = "bettercam"
    except Exception:
        try:
            import dxcam as _dc  # type: ignore

            _DXGI_MOD = _dc
            _DXGI_NAME = "dxcam"
        except Exception:
            _DXGI_MOD = None


def is_dxgi_available() -> bool:
    """Return True if Windows DXGI Desktop Duplication capture is available."""
    return os.name == "nt" and _DXGI_MOD is not None


def dxgi_backend_name() -> str:
    return f"DXGI GPU ({_DXGI_NAME})" if is_dxgi_available() else "Unavailable"


def _set_win_timer_1ms(enable: bool) -> None:
    if os.name != "nt":
        return
    try:
        import ctypes

        if enable:
            ctypes.windll.winmm.timeBeginPeriod(1)
        else:
            ctypes.windll.winmm.timeEndPeriod(1)
    except Exception:
        pass


def _enumerate_dxgi_outputs(mod: Any) -> List[Tuple[int, int, bool]]:
    """Return ordered list of (device_idx, output_idx, is_primary) across all GPU adapters."""
    factory = getattr(mod, "__factory", None)
    if factory is None:
        return [(0, 0, True)]
    outputs_by_dev = getattr(factory, "outputs", None) or []
    meta = getattr(factory, "output_metadata", None) or {}
    pairs: List[Tuple[int, int, bool]] = []
    for dev_idx, outs in enumerate(outputs_by_dev):
        for out_idx, out in enumerate(outs):
            dev_name = getattr(out, "devicename", "")
            md = meta.get(dev_name)
            is_primary = bool(md[1]) if md and len(md) > 1 else (dev_idx == 0 and out_idx == 0)
            pairs.append((dev_idx, out_idx, is_primary))
    # Place primary monitor first so monitor_index=1 always maps to primary display!
    pairs.sort(key=lambda item: (not item[2], item[0], item[1]))
    return pairs or [(0, 0, True)]


class _DXGIMonitorWorker:
    """Reference-counted single-monitor DXGI Desktop Duplication capture worker."""

    def __init__(self, device_idx: int, output_idx: int, target_fps: int = 60, mod: Any = None):
        self.device_idx = device_idx
        self.output_idx = output_idx
        self.target_fps = max(15, min(240, int(target_fps)))
        self._mod = mod if mod is not None else _DXGI_MOD

        self._lock = threading.Lock()
        self._refcount = 1
        self._latest_bgr: Optional[np.ndarray] = None
        self._frame_seq: int = 0
        self._last_access: float = time.perf_counter()
        self._error: Optional[str] = None
        self._failed_permanently: bool = False
        self._stop_event = threading.Event()
        self._thread = threading.Thread(
            target=self._loop,
            name=f"dxgi-d{device_idx}-o{output_idx}",
            daemon=True,
        )
        self._thread.start()

    def add_ref(self, target_fps: int) -> None:
        with self._lock:
            self._refcount += 1
            self.target_fps = max(self.target_fps, max(15, min(240, int(target_fps))))
            self._last_access = time.perf_counter()

    def release_ref(self) -> int:
        with self._lock:
            self._refcount = max(0, self._refcount - 1)
            return self._refcount

    def set_target_fps(self, fps: int) -> None:
        with self._lock:
            self.target_fps = max(15, min(240, int(fps)))

    def get_latest(self) -> Tuple[Optional[np.ndarray], int, Optional[str], bool]:
        self._last_access = time.perf_counter()
        with self._lock:
            return self._latest_bgr, self._frame_seq, self._error, self._failed_permanently

    def _loop(self) -> None:
        cam = None
        _set_win_timer_1ms(True)
        try:
            if self._mod is None:
                with self._lock:
                    self._error = "DXGI module unavailable"
                    self._failed_permanently = True
                return
            try:
                cam = self._mod.create(
                    device_idx=self.device_idx,
                    output_idx=self.output_idx,
                    output_color="BGR",
                    max_buffer_len=4,
                )
            except TypeError:
                cam = self._mod.create(
                    device_idx=self.device_idx,
                    output_idx=self.output_idx,
                    output_color="BGR",
                )
            if cam is None:
                with self._lock:
                    self._error = "DXGI create returned None"
                    self._failed_permanently = True
                return

            consecutive_errors = 0
            start_ts = time.perf_counter()

            while not self._stop_event.is_set():
                t0 = time.perf_counter()
                # Pause GPU grabs when no visible scene has polled this monitor recently
                if (t0 - self._last_access) > 0.8 and self._frame_seq > 0:
                    self._stop_event.wait(0.08)
                    continue

                try:
                    frame = cam.grab()
                    consecutive_errors = 0
                    if frame is not None and frame.size > 0:
                        if frame.ndim == 3 and frame.shape[2] == 4:
                            frame = np.ascontiguousarray(frame[:, :, :3])
                        elif not frame.flags.c_contiguous:
                            frame = np.ascontiguousarray(frame)
                        with self._lock:
                            self._latest_bgr = frame
                            self._frame_seq += 1
                            self._error = None
                    elif self._frame_seq == 0 and (t0 - start_ts) > 1.8:
                        # Static screen or unsupported hybrid-GPU output never delivered a first frame
                        with self._lock:
                            self._error = "DXGI timed out waiting for initial frame"
                            self._failed_permanently = True
                        return
                except Exception as exc:
                    consecutive_errors += 1
                    with self._lock:
                        self._error = f"DXGI grab error: {exc}"
                    if consecutive_errors >= 5:
                        with self._lock:
                            self._failed_permanently = True
                        return
                    self._stop_event.wait(0.08)
                    continue

                fps = self.target_fps
                interval = 1.0 / float(max(15, fps))
                elapsed = time.perf_counter() - t0
                rem = interval - elapsed
                if rem > 0.0005:
                    self._stop_event.wait(rem)
        except Exception as exc:
            with self._lock:
                self._error = f"DXGI init failed: {exc}"
                self._failed_permanently = True
        finally:
            if cam is not None:
                try:
                    if getattr(cam, "is_capturing", False):
                        cam.stop()
                except Exception:
                    pass
                try:
                    cam.release()
                except Exception:
                    pass
            _set_win_timer_1ms(False)

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread.is_alive():
            self._thread.join(timeout=1.2)


class DXGICaptureManager:
    """Process-wide manager sharing one DXGI Desktop Duplication worker per monitor."""

    def __init__(self, mod: Any = None):
        self._lock = threading.Lock()
        self._mod = mod
        self._workers: Dict[Tuple[int, int], _DXGIMonitorWorker] = {}

    def _active_mod(self) -> Any:
        return self._mod if self._mod is not None else _DXGI_MOD

    def resolve_monitor(self, monitor_index: int) -> Optional[Tuple[int, int]]:
        """Map 1-based ScreenCaptureSource monitor_index to (device_idx, output_idx).

        Returns None for monitor_index == 0 ("All Monitors"), which uses MSS virtual desktop.
        """
        if monitor_index <= 0:
            return None
        mod = self._active_mod()
        if mod is None:
            return None
        outputs = _enumerate_dxgi_outputs(mod)
        idx = monitor_index - 1
        if 0 <= idx < len(outputs):
            dev_i, out_i, _ = outputs[idx]
            return (dev_i, out_i)
        dev_i, out_i, _ = outputs[0]
        return (dev_i, out_i)

    def acquire(self, monitor_index: int, target_fps: int = 60) -> Optional[Tuple[Tuple[int, int], _DXGIMonitorWorker]]:
        key = self.resolve_monitor(monitor_index)
        if key is None:
            return None
        with self._lock:
            worker = self._workers.get(key)
            if worker is not None:
                _, _, _, failed = worker.get_latest()
                if failed:
                    worker.stop()
                    self._workers.pop(key, None)
                    worker = None
            if worker is None:
                worker = _DXGIMonitorWorker(key[0], key[1], target_fps=target_fps, mod=self._active_mod())
                self._workers[key] = worker
            else:
                worker.add_ref(target_fps)
            return key, worker

    def release(self, key: Optional[Tuple[int, int]]) -> None:
        if key is None:
            return
        to_stop: Optional[_DXGIMonitorWorker] = None
        with self._lock:
            worker = self._workers.get(key)
            if worker is not None and worker.release_ref() <= 0:
                to_stop = self._workers.pop(key, None)
        if to_stop is not None:
            to_stop.stop()

    def shutdown(self) -> None:
        with self._lock:
            workers = list(self._workers.values())
            self._workers.clear()
        for w in workers:
            w.stop()


_GLOBAL_DXGI_MANAGER = DXGICaptureManager()


def get_dxgi_manager() -> DXGICaptureManager:
    return _GLOBAL_DXGI_MANAGER
