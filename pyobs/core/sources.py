"""Live video source backends for PyOBS Studio (all emit BGRA uint8 frames)."""

from __future__ import annotations

import os
import threading
import time
from abc import ABC, abstractmethod
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from pyobs.core.filters import parse_hex_color_bgr
from pyobs.models import SourceConfig, SourceType

try:
    import mss
except ImportError:
    mss = None


def _parse_hex_rgba(hex_color: str, alpha: int = 255) -> Tuple[int, int, int, int]:
    b, g, r = parse_hex_color_bgr(hex_color)
    return (r, g, b, max(0, min(255, alpha)))


def _find_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
            "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
            "C:/Windows/Fonts/segoeui.ttf",
            "C:/Windows/Fonts/arialbd.ttf",
            "/System/Library/Fonts/Helvetica.ttc",
        ]
        if bold
        else [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
            "/usr/share/fonts/truetype/freefont/FreeSans.ttf",
            "C:/Windows/Fonts/segoeui.ttf",
            "C:/Windows/Fonts/arial.ttf",
            "/System/Library/Fonts/Helvetica.ttc",
        ]
    )
    for path in candidates:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, max(8, int(size)))
            except Exception:
                pass
    try:
        return ImageFont.load_default(size=max(8, int(size)))
    except TypeError:
        return ImageFont.load_default()


def _make_placeholder_card(width: int, height: int, title: str, subtitle: str, accent_bgr=(243, 126, 76)) -> np.ndarray:
    """Create a crisp studio diagnostic card in BGRA when a capture device is unavailable."""
    w = max(64, int(width))
    h = max(48, int(height))
    canvas = np.zeros((h, w, 4), dtype=np.uint8)
    canvas[:, :, 0] = 34
    canvas[:, :, 1] = 28
    canvas[:, :, 2] = 26
    canvas[:, :, 3] = 255

    # Subtle grid
    step = max(24, min(w, h) // 10)
    canvas[::step, :, :3] = 44
    canvas[:, ::step, :3] = 44

    # Border
    cv2.rectangle(canvas, (2, 2), (w - 3, h - 3), (*accent_bgr, 255), 2)

    # Text via Pillow for clean typography
    rgba = cv2.cvtColor(canvas, cv2.COLOR_BGRA2RGBA)
    img = Image.fromarray(rgba, mode="RGBA")
    draw = ImageDraw.Draw(img)
    f_title = _find_font(max(16, min(34, h // 10)), bold=True)
    f_sub = _find_font(max(12, min(20, h // 18)), bold=False)

    tb = draw.textbbox((0, 0), title, font=f_title)
    tw, th = tb[2] - tb[0], tb[3] - tb[1]
    draw.text(((w - tw) // 2, h // 2 - th - 6), title, font=f_title, fill=(235, 240, 250, 255))

    sb = draw.textbbox((0, 0), subtitle, font=f_sub)
    sw = sb[2] - sb[0]
    draw.text(((w - sw) // 2, h // 2 + 10), subtitle, font=f_sub, fill=(160, 172, 198, 255))

    return cv2.cvtColor(np.array(img), cv2.COLOR_RGBA2BGRA)


class BaseSource(ABC):
    """Abstract base for all live video sources."""

    def __init__(self, config: SourceConfig):
        self.config = config
        self._closed = False

    def update_config(self, config: SourceConfig) -> None:
        self.config = config

    @abstractmethod
    def get_frame(self, target_w: int, target_h: int) -> Optional[np.ndarray]:
        """Return a BGRA uint8 frame (H, W, 4), or None if not ready."""

    def close(self) -> None:
        self._closed = True


class ColorSource(BaseSource):
    def __init__(self, config: SourceConfig):
        super().__init__(config)
        self._cache_key: Optional[Tuple[Any, ...]] = None
        self._cached: Optional[np.ndarray] = None

    def get_frame(self, target_w: int, target_h: int) -> Optional[np.ndarray]:
        w = max(2, int(target_w))
        h = max(2, int(target_h))
        s = self.config.settings
        color = s.get("color", "#1d2b44")
        gradient = bool(s.get("gradient", False))
        color2 = s.get("color2", "#0e1525")
        key = (w, h, color, gradient, color2)
        if key == self._cache_key and self._cached is not None:
            return self._cached

        bgr1 = np.array(parse_hex_color_bgr(color), dtype=np.float32)
        frame = np.empty((h, w, 4), dtype=np.uint8)
        if gradient:
            bgr2 = np.array(parse_hex_color_bgr(color2), dtype=np.float32)
            t = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None, None]
            grad = bgr1 * (1.0 - t) + bgr2 * t
            frame[:, :, :3] = np.broadcast_to(grad.astype(np.uint8), (h, w, 3))
        else:
            frame[:, :, 0] = int(bgr1[0])
            frame[:, :, 1] = int(bgr1[1])
            frame[:, :, 2] = int(bgr1[2])
        frame[:, :, 3] = 255
        self._cache_key = key
        self._cached = frame
        return frame


class ImageSource(BaseSource):
    def __init__(self, config: SourceConfig):
        super().__init__(config)
        self._cache_key: Optional[Tuple[Any, ...]] = None
        self._cached: Optional[np.ndarray] = None

    def get_frame(self, target_w: int, target_h: int) -> Optional[np.ndarray]:
        w = max(2, int(target_w))
        h = max(2, int(target_h))
        path = (self.config.settings.get("path") or "").strip()
        keep_aspect = bool(self.config.settings.get("keep_aspect", True))

        if not path or not os.path.isfile(path):
            key = ("missing", w, h, path)
            if key != self._cache_key:
                self._cached = _make_placeholder_card(
                    w, h, "Image Source", "Select an image file in Properties"
                )
                self._cache_key = key
            return self._cached

        try:
            mtime = os.path.getmtime(path)
        except OSError:
            mtime = 0.0

        key = (path, mtime, w, h, keep_aspect)
        if key == self._cache_key and self._cached is not None:
            return self._cached

        try:
            with Image.open(path) as img:
                rgba = img.convert("RGBA")
                if keep_aspect:
                    rgba.thumbnail((w, h), Image.Resampling.LANCZOS)
                    canvas = Image.new("RGBA", (w, h), (0, 0, 0, 0))
                    ox = (w - rgba.width) // 2
                    oy = (h - rgba.height) // 2
                    canvas.paste(rgba, (ox, oy))
                    arr = np.array(canvas)
                else:
                    arr = np.array(rgba.resize((w, h), Image.Resampling.LANCZOS))
            self._cached = cv2.cvtColor(arr, cv2.COLOR_RGBA2BGRA)
            self._cache_key = key
            return self._cached
        except Exception as exc:
            self._cached = _make_placeholder_card(w, h, "Image Load Error", str(exc)[:48])
            self._cache_key = key
            return self._cached


class TextSource(BaseSource):
    def __init__(self, config: SourceConfig):
        super().__init__(config)
        self._cache_key: Optional[Tuple[Any, ...]] = None
        self._cached: Optional[np.ndarray] = None

    def get_frame(self, target_w: int, target_h: int) -> Optional[np.ndarray]:
        w = max(16, int(target_w))
        h = max(16, int(target_h))
        s = self.config.settings
        text = str(s.get("text", "Text Source"))
        font_size = int(s.get("font_size", 48))
        color = str(s.get("color", "#ffffff"))
        bg_color = str(s.get("bg_color", "#000000"))
        bg_opacity = float(s.get("bg_opacity", 0.4))
        outline_color = str(s.get("outline_color", "#000000"))
        outline_width = int(s.get("outline_width", 2))
        align = str(s.get("align", "center"))
        bold = bool(s.get("bold", True))
        padding = int(s.get("padding", 16))

        key = (w, h, text, font_size, color, bg_color, round(bg_opacity, 3), outline_color, outline_width, align, bold, padding)
        if key == self._cache_key and self._cached is not None:
            return self._cached

        bg_alpha = int(round(max(0.0, min(1.0, bg_opacity)) * 255))
        bg_rgba = _parse_hex_rgba(bg_color, bg_alpha)
        fg_rgba = _parse_hex_rgba(color, 255)
        stroke_rgba = _parse_hex_rgba(outline_color, 255)

        img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        draw = ImageDraw.Draw(img)

        if bg_alpha > 0:
            radius = min(12, h // 4, w // 4)
            draw.rounded_rectangle([(0, 0), (w - 1, h - 1)], radius=radius, fill=bg_rgba)

        font = _find_font(font_size, bold=bold)
        bbox = draw.multiline_textbbox(
            (0, 0),
            text,
            font=font,
            align=align,
            stroke_width=max(0, outline_width),
        )
        tw = bbox[2] - bbox[0]
        th = bbox[3] - bbox[1]

        if align == "left":
            x = padding
        elif align == "right":
            x = max(padding, w - tw - padding)
        else:
            x = (w - tw) // 2
        y = (h - th) // 2 - bbox[1]

        draw.multiline_text(
            (x, y),
            text,
            font=font,
            fill=fg_rgba,
            align=align,
            stroke_width=max(0, outline_width),
            stroke_fill=stroke_rgba if outline_width > 0 else None,
        )

        self._cached = cv2.cvtColor(np.array(img), cv2.COLOR_RGBA2BGRA)
        self._cache_key = key
        return self._cached


class ScreenCaptureSource(BaseSource):
    """Captures a monitor using mss on a background worker thread."""

    def __init__(self, config: SourceConfig):
        super().__init__(config)
        self._lock = threading.Lock()
        self._latest_bgra: Optional[np.ndarray] = None
        self._error: Optional[str] = None
        self._stop_event = threading.Event()
        self._thread = threading.Thread(target=self._capture_loop, daemon=True)
        self._thread.start()

    @staticmethod
    def list_monitors() -> List[Dict[str, Any]]:
        if mss is None:
            return []
        try:
            with mss.mss() as sct:
                return [
                    {
                        "index": i,
                        "width": m["width"],
                        "height": m["height"],
                        "left": m["left"],
                        "top": m["top"],
                    }
                    for i, m in enumerate(sct.monitors)
                ]
        except Exception:
            return []

    def _capture_loop(self) -> None:
        if mss is None:
            self._error = "mss library not installed"
            return

        sct = None
        try:
            sct = mss.mss()
        except Exception as exc:
            self._error = f"Display unavailable ({exc.__class__.__name__})"
            return

        try:
            while not self._stop_event.is_set():
                t0 = time.perf_counter()
                mon_idx = int(self.config.settings.get("monitor_index", 1))
                monitors = sct.monitors
                if not monitors:
                    self._error = "No monitors detected"
                    time.sleep(0.5)
                    continue
                idx = max(0, min(mon_idx, len(monitors) - 1))
                try:
                    raw = sct.grab(monitors[idx])
                    arr = np.asarray(raw, dtype=np.uint8)
                    if arr.ndim == 3 and arr.shape[2] == 4:
                        arr = arr.copy()
                        arr[:, :, 3] = 255
                        with self._lock:
                            self._latest_bgra = arr
                            self._error = None
                except Exception as exc:
                    with self._lock:
                        self._error = f"Capture failed: {exc}"
                    time.sleep(0.25)
                    continue

                elapsed = time.perf_counter() - t0
                sleep_time = max(0.005, (1.0 / 30.0) - elapsed)
                self._stop_event.wait(sleep_time)
        finally:
            try:
                sct.close()
            except Exception:
                pass

    def get_frame(self, target_w: int, target_h: int) -> Optional[np.ndarray]:
        w = max(2, int(target_w))
        h = max(2, int(target_h))
        with self._lock:
            frame = self._latest_bgra
            err = self._error
        if frame is None:
            return _make_placeholder_card(
                w, h, "Screen Capture", err or "Initializing monitor capture..."
            )
        if frame.shape[1] != w or frame.shape[0] != h:
            return cv2.resize(frame, (w, h), interpolation=cv2.INTER_LINEAR)
        return frame

    def close(self) -> None:
        super().close()
        self._stop_event.set()
        if self._thread.is_alive():
            self._thread.join(timeout=0.5)


class WebcamSource(BaseSource):
    """Captures a camera feed via OpenCV VideoCapture on a background thread."""

    def __init__(self, config: SourceConfig):
        super().__init__(config)
        self._lock = threading.Lock()
        self._latest_bgra: Optional[np.ndarray] = None
        self._error: Optional[str] = None
        self._current_device: Optional[int] = None
        self._stop_event = threading.Event()
        self._thread = threading.Thread(target=self._capture_loop, daemon=True)
        self._thread.start()

    @staticmethod
    def list_cameras(max_index: int = 5) -> List[int]:
        found = []
        for idx in range(max_index):
            cap = cv2.VideoCapture(idx)
            if cap is not None and cap.isOpened():
                found.append(idx)
                cap.release()
        return found

    def _capture_loop(self) -> None:
        cap: Optional[cv2.VideoCapture] = None
        try:
            while not self._stop_event.is_set():
                dev_idx = int(self.config.settings.get("device_index", 0))
                if cap is None or self._current_device != dev_idx:
                    if cap is not None:
                        cap.release()
                    cap = cv2.VideoCapture(dev_idx)
                    self._current_device = dev_idx
                    if cap.isOpened():
                        cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(self.config.settings.get("width", 1280)))
                        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(self.config.settings.get("height", 720)))
                        cap.set(cv2.CAP_PROP_FPS, int(self.config.settings.get("fps", 30)))
                    else:
                        with self._lock:
                            self._error = f"Camera {dev_idx} not available"
                            self._latest_bgra = None
                        cap.release()
                        cap = None
                        self._stop_event.wait(1.0)
                        continue

                ok, bgr = cap.read()
                if ok and bgr is not None:
                    bgra = cv2.cvtColor(bgr, cv2.COLOR_BGR2BGRA)
                    with self._lock:
                        self._latest_bgra = bgra
                        self._error = None
                else:
                    with self._lock:
                        self._error = f"Camera {dev_idx} signal lost"
                    self._stop_event.wait(0.2)
        finally:
            if cap is not None:
                cap.release()

    def get_frame(self, target_w: int, target_h: int) -> Optional[np.ndarray]:
        w = max(2, int(target_w))
        h = max(2, int(target_h))
        with self._lock:
            frame = self._latest_bgra
            err = self._error
        if frame is None:
            return _make_placeholder_card(
                w, h, "Webcam Offline", err or "Opening camera device...", accent_bgr=(90, 90, 230)
            )
        if frame.shape[1] != w or frame.shape[0] != h:
            return cv2.resize(frame, (w, h), interpolation=cv2.INTER_LINEAR)
        return frame

    def close(self) -> None:
        super().close()
        self._stop_event.set()
        if self._thread.is_alive():
            self._thread.join(timeout=0.5)


class MediaSource(BaseSource):
    """Plays local video files via OpenCV with looping and speed controls."""

    def __init__(self, config: SourceConfig):
        super().__init__(config)
        self._cap: Optional[cv2.VideoCapture] = None
        self._loaded_path: str = ""
        self._last_frame_time: float = 0.0
        self._video_fps: float = 30.0
        self._last_frame: Optional[np.ndarray] = None

    def _ensure_open(self, path: str) -> bool:
        if path == self._loaded_path and self._cap is not None and self._cap.isOpened():
            return True
        if self._cap is not None:
            self._cap.release()
            self._cap = None
        self._loaded_path = path
        if not path or not os.path.isfile(path):
            return False
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            cap.release()
            return False
        fps = cap.get(cv2.CAP_PROP_FPS)
        self._video_fps = fps if fps and 1.0 <= fps <= 120.0 else 30.0
        self._cap = cap
        self._last_frame_time = 0.0
        return True

    def get_frame(self, target_w: int, target_h: int) -> Optional[np.ndarray]:
        w = max(2, int(target_w))
        h = max(2, int(target_h))
        path = (self.config.settings.get("path") or "").strip()
        loop = bool(self.config.settings.get("loop", True))
        speed = max(0.25, min(4.0, float(self.config.settings.get("speed", 1.0))))
        paused = bool(self.config.settings.get("paused", False))

        if not self._ensure_open(path):
            return _make_placeholder_card(w, h, "Media Source", "Select a video file in Properties")

        now = time.perf_counter()
        frame_interval = 1.0 / (self._video_fps * speed)
        if not paused and (self._last_frame is None or (now - self._last_frame_time) >= frame_interval):
            assert self._cap is not None
            ok, bgr = self._cap.read()
            if not ok and loop:
                self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ok, bgr = self._cap.read()
            if ok and bgr is not None:
                self._last_frame = cv2.cvtColor(bgr, cv2.COLOR_BGR2BGRA)
                self._last_frame_time = now

        if self._last_frame is None:
            return _make_placeholder_card(w, h, "Media Source", "Waiting for video frame...")
        if self._last_frame.shape[1] != w or self._last_frame.shape[0] != h:
            return cv2.resize(self._last_frame, (w, h), interpolation=cv2.INTER_LINEAR)
        return self._last_frame

    def close(self) -> None:
        super().close()
        if self._cap is not None:
            self._cap.release()
            self._cap = None


class TestPatternSource(BaseSource):
    """Animated broadcast test feeds (SMPTE bars, Studio Cam mock, Green Screen test)."""

    def __init__(self, config: SourceConfig):
        super().__init__(config)
        self._start_time = time.perf_counter()
        self._base_key: Optional[Tuple[Any, ...]] = None
        self._base_frame: Optional[np.ndarray] = None

    def _build_smpte_base(self, w: int, h: int) -> np.ndarray:
        frame = np.zeros((h, w, 4), dtype=np.uint8)
        frame[:, :, 3] = 255
        # Classic 7-bar top section (67% height)
        top_colors_bgr = [
            (192, 192, 192),  # Gray
            (0, 192, 192),    # Yellow
            (192, 192, 0),    # Cyan
            (0, 192, 0),      # Green
            (192, 0, 192),    # Magenta
            (0, 0, 192),      # Red
            (192, 0, 0),      # Blue
        ]
        y_mid = int(h * 0.68)
        y_low = int(h * 0.78)
        bar_w = w / 7.0
        for i, col in enumerate(top_colors_bgr):
            x0 = int(round(i * bar_w))
            x1 = int(round((i + 1) * bar_w))
            frame[:y_mid, x0:x1, :3] = col

        # Reverse accent bars
        mid_colors = [
            (192, 0, 0), (16, 16, 16), (192, 0, 192), (16, 16, 16),
            (192, 192, 0), (16, 16, 16), (192, 192, 192),
        ]
        for i, col in enumerate(mid_colors):
            x0 = int(round(i * bar_w))
            x1 = int(round((i + 1) * bar_w))
            frame[y_mid:y_low, x0:x1, :3] = col

        # Bottom pluge / luminance ramp
        ramp = np.linspace(16, 235, w, dtype=np.uint8)
        frame[y_low:, :, 0] = ramp
        frame[y_low:, :, 1] = ramp
        frame[y_low:, :, 2] = ramp

        # Dark studio vignette overlay for readability
        cv2.rectangle(frame, (0, 0), (w - 1, h - 1), (70, 75, 92, 255), 2)
        return frame

    def get_frame(self, target_w: int, target_h: int) -> Optional[np.ndarray]:
        w = max(64, int(target_w))
        h = max(48, int(target_h))
        mode = str(self.config.settings.get("mode", "smpte"))
        show_clock = bool(self.config.settings.get("show_clock", True))
        label = str(self.config.settings.get("label", "PYOBS STUDIO"))
        t = time.perf_counter() - self._start_time

        if mode == "green_screen":
            # Pure chroma green background with a clean floating studio badge/avatar
            frame = np.zeros((h, w, 4), dtype=np.uint8)
            frame[:, :, 1] = 255  # Pure Green
            frame[:, :, 3] = 255
            cx = int(w * 0.5 + np.sin(t * 1.4) * (w * 0.06))
            cy = int(h * 0.52)
            r_head = max(14, min(w, h) // 7)
            # Shoulders & head silhouette in warm studio tones
            cv2.ellipse(frame, (cx, cy + int(r_head * 1.85)), (int(r_head * 1.7), int(r_head * 1.25)), 0, 180, 360, (190, 95, 55, 255), -1)
            cv2.circle(frame, (cx, cy), r_head, (180, 200, 235, 255), -1)
            cv2.putText(frame, label, (18, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255, 255), 2, cv2.LINE_AA)
            return frame

        if mode == "studio_cam":
            frame = np.zeros((h, w, 4), dtype=np.uint8)
            frame[:, :, 0] = 42
            frame[:, :, 1] = 32
            frame[:, :, 2] = 26
            frame[:, :, 3] = 255
            cx, cy = w // 2, h // 2
            # Subtle pulsing studio rings
            for i in range(3):
                rad = int(((t * 36 + i * 35) % (min(w, h) * 0.45)) + 16)
                cv2.circle(frame, (cx, cy), rad, (120, 88, 56, 255), 1, cv2.LINE_AA)
            r_head = max(12, min(w, h) // 6)
            cv2.ellipse(frame, (cx, cy + int(r_head * 1.8)), (int(r_head * 1.7), int(r_head * 1.2)), 0, 180, 360, (150, 102, 68, 255), -1)
            cv2.circle(frame, (cx, cy - r_head // 5), r_head, (195, 165, 145, 255), -1)
            # Corner brackets + label badge
            cv2.rectangle(frame, (10, 10), (min(w - 10, 105), 34), (20, 22, 30, 255), -1)
            cv2.circle(frame, (22, 22), 5, (70, 70, 235, 255), -1)
            cv2.putText(frame, label[:10], (33, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (235, 240, 250, 255), 1, cv2.LINE_AA)
            cv2.rectangle(frame, (1, 1), (w - 2, h - 2), (243, 126, 76, 255), 2)
            return frame

        # Default: SMPTE broadcast bars with animated sweep + clock
        key = ("smpte", w, h)
        if key != self._base_key or self._base_frame is None:
            self._base_frame = self._build_smpte_base(w, h)
            self._base_key = key

        frame = self._base_frame.copy()
        # Moving broadcast sweep line
        sweep_x = int((t * 140) % w)
        cv2.line(frame, (sweep_x, 0), (sweep_x, int(h * 0.68)), (255, 255, 255, 255), 2)

        # Center status box
        box_w = min(w - 40, max(240, int(w * 0.46)))
        box_h = min(h - 40, max(68, int(h * 0.22)))
        bx = (w - box_w) // 2
        by = (int(h * 0.68) - box_h) // 2
        overlay = frame[by : by + box_h, bx : bx + box_w, :3].astype(np.float32) * 0.22
        frame[by : by + box_h, bx : bx + box_w, :3] = overlay.astype(np.uint8)
        cv2.rectangle(frame, (bx, by), (bx + box_w, by + box_h), (243, 126, 76, 255), 2)

        scale_main = max(0.55, min(1.0, box_w / 380.0))
        cv2.putText(
            frame,
            label,
            (bx + 18, by + int(box_h * 0.44)),
            cv2.FONT_HERSHEY_SIMPLEX,
            scale_main,
            (245, 248, 255, 255),
            2,
            cv2.LINE_AA,
        )
        if show_clock:
            tc = datetime.now().strftime("%H:%M:%S") + f".{int((t % 1.0) * 30):02d}"
            cv2.putText(
                frame,
                f"TC {tc}  |  {w}x{h}",
                (bx + 18, by + int(box_h * 0.80)),
                cv2.FONT_HERSHEY_SIMPLEX,
                scale_main * 0.72,
                (170, 210, 255, 255),
                1,
                cv2.LINE_AA,
            )
        return frame


def create_source_backend(config: SourceConfig) -> BaseSource:
    st = config.source_type
    if st == SourceType.SCREEN.value:
        return ScreenCaptureSource(config)
    if st == SourceType.WEBCAM.value:
        return WebcamSource(config)
    if st == SourceType.IMAGE.value:
        return ImageSource(config)
    if st == SourceType.TEXT.value:
        return TextSource(config)
    if st == SourceType.COLOR.value:
        return ColorSource(config)
    if st == SourceType.MEDIA.value:
        return MediaSource(config)
    if st == SourceType.TEST_PATTERN.value:
        return TestPatternSource(config)
    return ColorSource(config)
