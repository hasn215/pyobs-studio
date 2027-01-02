"""Virtual Camera output for Studio One (send live scenes directly into Discord, Zoom, Meet, Teams).

Uses `pyvirtualcam` with a non-blocking single-slot sender thread so the video compositor
never stalls even if the virtual camera consumer drops frames.
"""

from __future__ import annotations

import threading
from typing import Optional, Tuple

import cv2
import numpy as np

try:
    import pyvirtualcam  # type: ignore

    HAS_VIRTUAL_CAM = True
except Exception:
    pyvirtualcam = None
    HAS_VIRTUAL_CAM = False


def is_virtual_cam_available() -> bool:
    return HAS_VIRTUAL_CAM


class VirtualCameraOutput:
    """Thread-safe Virtual Camera output pushing composited BGR frames to Discord/Zoom/Teams."""

    def __init__(self, cam_factory=None):
        self._cam_factory = cam_factory
        self._lock = threading.Lock()
        self._frame_event = threading.Event()
        self._stop_event = threading.Event()
        self._latest_bgr: Optional[np.ndarray] = None
        self._thread: Optional[threading.Thread] = None
        self._cam = None
        self._width = 1280
        self._height = 720
        self._fps = 30
        self.device_name: str = ""
        self.last_error: str = ""
        self.frames_sent: int = 0

    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive() and not self._stop_event.is_set()

    def start(self, width: int = 1280, height: int = 720, fps: int = 30) -> Tuple[bool, str]:
        if self.is_running:
            return True, f"Virtual Camera already active ({self.device_name})"

        if self._cam_factory is None and not HAS_VIRTUAL_CAM:
            self.last_error = "pyvirtualcam is not installed"
            return False, self.last_error

        w = max(320, int(width) - (int(width) % 2))
        h = max(240, int(height) - (int(height) % 2))
        f = max(15, min(60, int(fps)))

        try:
            if self._cam_factory is not None:
                cam = self._cam_factory(width=w, height=h, fps=f)
            else:
                cam = pyvirtualcam.Camera(
                    width=w,
                    height=h,
                    fps=f,
                    fmt=pyvirtualcam.PixelFormat.RGB,
                )
        except Exception as exc:
            msg = str(exc)
            if "no virtual camera" in msg.lower() or "backend" in msg.lower() or "obs" in msg.lower():
                friendly = (
                    "No Virtual Camera driver detected on this PC.\n\n"
                    "Install the free Unity Video Capture or OBS Virtual Camera driver once, "
                    "then click Virtual Cam again — Discord & Zoom will immediately see 'Studio One'."
                )
            else:
                friendly = f"Could not start Virtual Camera: {msg}"
            self.last_error = friendly
            return False, friendly

        self._cam = cam
        self._width = w
        self._height = h
        self._fps = f
        self.device_name = str(getattr(cam, "device", "Studio One Virtual Cam"))
        self.last_error = ""
        self.frames_sent = 0
        self._stop_event.clear()
        self._frame_event.clear()
        self._thread = threading.Thread(target=self._loop, name="studio-one-vcam", daemon=True)
        self._thread.start()
        return True, f"Virtual Camera LIVE on '{self.device_name}' ({w}x{h} @ {f} FPS)"

    def push_frame(self, bgr_frame: np.ndarray) -> None:
        if not self.is_running or bgr_frame is None or bgr_frame.size == 0:
            return
        with self._lock:
            self._latest_bgr = bgr_frame
        self._frame_event.set()

    def _loop(self) -> None:
        cam = self._cam
        try:
            while not self._stop_event.is_set() and cam is not None:
                if not self._frame_event.wait(timeout=0.1):
                    continue
                self._frame_event.clear()
                with self._lock:
                    frame = self._latest_bgr
                if frame is None:
                    continue
                try:
                    if frame.ndim == 3 and frame.shape[2] == 4:
                        bgr = frame[:, :, :3]
                    else:
                        bgr = frame
                    if bgr.shape[1] != self._width or bgr.shape[0] != self._height:
                        bgr = cv2.resize(bgr, (self._width, self._height), interpolation=cv2.INTER_LINEAR)
                    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                    cam.send(rgb)
                    self.frames_sent += 1
                    cam.sleep_until_next_frame()
                except Exception as exc:
                    self.last_error = f"Virtual Camera stream error: {exc}"
                    break
        finally:
            if cam is not None:
                try:
                    cam.close()
                except Exception:
                    pass
            self._cam = None

    def stop(self) -> None:
        self._stop_event.set()
        self._frame_event.set()
        t = self._thread
        self._thread = None
        if t is not None and t.is_alive():
            t.join(timeout=1.5)
        if self._cam is not None:
            try:
                self._cam.close()
            except Exception:
                pass
            self._cam = None
        self.device_name = ""
