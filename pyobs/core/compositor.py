"""Real-time multi-layer scene compositor with Studio Mode and transitions."""

from __future__ import annotations

import threading
import time
from typing import Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np

from pyobs.core.filters import apply_filters
from pyobs.core.sources import BaseSource, create_source_backend
from pyobs.core.transitions import blend_transition
from pyobs.models import SceneConfig, SourceConfig, StudioProject, TransitionType


def alpha_blit(canvas_bgr: np.ndarray, src_bgra: np.ndarray, x: int, y: int, opacity: float = 1.0) -> None:
    """Alpha-composite BGRA source onto BGR canvas in-place with bounds clipping."""
    ch, cw = canvas_bgr.shape[:2]
    sh, sw = src_bgra.shape[:2]

    # Destination overlap rectangle
    dx1 = max(0, x)
    dy1 = max(0, y)
    dx2 = min(cw, x + sw)
    dy2 = min(ch, y + sh)
    if dx1 >= dx2 or dy1 >= dy2:
        return

    # Corresponding source slice
    sx1 = dx1 - x
    sy1 = dy1 - y
    sx2 = sx1 + (dx2 - dx1)
    sy2 = sy1 + (dy2 - dy1)

    roi_src = src_bgra[sy1:sy2, sx1:sx2]
    roi_dst = canvas_bgr[dy1:dy2, dx1:dx2]

    alpha_u8 = roi_src[:, :, 3]
    op = max(0.0, min(1.0, float(opacity)))

    # Fast path when fully opaque
    if op >= 0.999 and alpha_u8.min() == 255:
        canvas_bgr[dy1:dy2, dx1:dx2] = roi_src[:, :, :3]
        return

    alpha = (alpha_u8.astype(np.float32) * (op / 255.0))[:, :, None]
    blended = roi_src[:, :, :3].astype(np.float32) * alpha + roi_dst.astype(np.float32) * (1.0 - alpha)
    canvas_bgr[dy1:dy2, dx1:dx2] = np.clip(blended, 0, 255).astype(np.uint8)


def rotate_bgra(frame_bgra: np.ndarray, angle_deg: float) -> Tuple[np.ndarray, int, int]:
    """Rotate a BGRA image around its center, expanding bounds to avoid clipping.

    Returns (rotated_bgra, offset_dx, offset_dy) where offset adjusts top-left paste coordinate.
    """
    if abs(angle_deg) < 0.05:
        return frame_bgra, 0, 0
    h, w = frame_bgra.shape[:2]
    cx, cy = w / 2.0, h / 2.0
    mat = cv2.getRotationMatrix2D((cx, cy), -angle_deg, 1.0)
    cos = abs(mat[0, 0])
    sin = abs(mat[0, 1])
    new_w = int(round((h * sin) + (w * cos)))
    new_h = int(round((h * cos) + (w * sin)))
    mat[0, 2] += (new_w / 2.0) - cx
    mat[1, 2] += (new_h / 2.0) - cy
    rotated = cv2.warpAffine(
        frame_bgra,
        mat,
        (new_w, new_h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0, 0),
    )
    return rotated, (w - new_w) // 2, (h - new_h) // 2


class SceneCompositor:
    """Manages source lifetimes, composites scenes, runs transitions, and ticks at target FPS."""

    def __init__(self, project: StudioProject):
        self.project = project
        self._lock = threading.RLock()
        self._backends: Dict[str, BaseSource] = {}

        # Active transition state
        self._in_transition: bool = False
        self._trans_from_scene_id: str = ""
        self._trans_to_scene_id: str = ""
        self._trans_type: str = TransitionType.FADE.value
        self._trans_duration_sec: float = 0.4
        self._trans_start_time: float = 0.0

        # Latest rendered frames
        self._latest_program: Optional[np.ndarray] = None
        self._latest_preview: Optional[np.ndarray] = None

        # Callbacks for program frames (recording, streaming, etc.)
        self._program_callbacks: List[Callable[[np.ndarray, float], None]] = []

        # Loop state & stats
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._actual_fps: float = 0.0
        self._render_ms: float = 0.0
        self._frame_count: int = 0
        self._fps_window_start: float = time.perf_counter()
        self._fps_window_frames: int = 0

    def add_program_callback(self, cb: Callable[[np.ndarray, float], None]) -> None:
        with self._lock:
            if cb not in self._program_callbacks:
                self._program_callbacks.append(cb)

    def remove_program_callback(self, cb: Callable[[np.ndarray, float], None]) -> None:
        with self._lock:
            if cb in self._program_callbacks:
                self._program_callbacks.remove(cb)

    def set_project(self, project: StudioProject) -> None:
        with self._lock:
            self.close_all_sources()
            self.project = project
            self._in_transition = False

    def _get_or_create_backend(self, src: SourceConfig) -> BaseSource:
        backend = self._backends.get(src.id)
        if backend is None or backend.config.source_type != src.source_type:
            if backend is not None:
                backend.close()
            backend = create_source_backend(src)
            self._backends[src.id] = backend
        else:
            backend.update_config(src)
        return backend

    def prune_unused_sources(self) -> None:
        with self._lock:
            live_ids = {s.id for sc in self.project.scenes for s in sc.sources}
            for sid in list(self._backends.keys()):
                if sid not in live_ids:
                    self._backends.pop(sid).close()

    def close_all_sources(self) -> None:
        with self._lock:
            for backend in self._backends.values():
                backend.close()
            self._backends.clear()

    def render_scene(self, scene: Optional[SceneConfig]) -> np.ndarray:
        """Render a single SceneConfig into a BGR uint8 canvas."""
        with self._lock:
            cw = max(64, int(self.project.video.canvas_width))
            ch = max(64, int(self.project.video.canvas_height))
            canvas = np.zeros((ch, cw, 3), dtype=np.uint8)
            if scene is None:
                return canvas

            # Sources stored bottom-to-top (index 0 = background, -1 = foreground)
            for src in list(scene.sources):
                if not src.visible or src.opacity <= 0.001:
                    continue
                tw = max(2, int(round(src.width)))
                th = max(2, int(round(src.height)))
                backend = self._get_or_create_backend(src)
                frame_bgra = backend.get_frame(tw, th)
                if frame_bgra is None or frame_bgra.size == 0:
                    continue
                if src.filters:
                    frame_bgra = apply_filters(frame_bgra, src.filters)
                    if frame_bgra.size == 0:
                        continue
                    # Re-fit if crop changed dimensions
                    if frame_bgra.shape[1] != tw or frame_bgra.shape[0] != th:
                        frame_bgra = cv2.resize(frame_bgra, (tw, th), interpolation=cv2.INTER_LINEAR)

                rot_frame, dx, dy = rotate_bgra(frame_bgra, src.rotation)
                alpha_blit(
                    canvas,
                    rot_frame,
                    int(round(src.x)) + dx,
                    int(round(src.y)) + dy,
                    opacity=src.opacity,
                )
            return canvas

    def trigger_transition(
        self,
        target_scene_id: str,
        transition_type: Optional[str] = None,
        duration_ms: Optional[int] = None,
    ) -> None:
        """Transition Program output to target_scene_id."""
        with self._lock:
            if not target_scene_id or self.project.get_scene(target_scene_id) is None:
                return
            current_id = self.project.active_program_scene_id
            t_type = transition_type or self.project.transition.transition_type
            dur_ms = self.project.transition.duration_ms if duration_ms is None else duration_ms

            if current_id == target_scene_id or t_type == TransitionType.CUT.value or dur_ms <= 0:
                self.project.active_program_scene_id = target_scene_id
                self._in_transition = False
                return

            self._trans_from_scene_id = current_id
            self._trans_to_scene_id = target_scene_id
            self._trans_type = t_type
            self._trans_duration_sec = max(0.05, dur_ms / 1000.0)
            self._trans_start_time = time.perf_counter()
            self._in_transition = True

    def transition_preview_to_program(self, swap: bool = True) -> None:
        """In Studio Mode, push Preview scene to Program (optionally swapping)."""
        with self._lock:
            old_prog = self.project.active_program_scene_id
            target = self.project.active_preview_scene_id
            if not target:
                return
            self.trigger_transition(target)
            if swap and old_prog:
                self.project.active_preview_scene_id = old_prog

    def render_tick(self) -> Tuple[np.ndarray, np.ndarray]:
        """Render one tick of (program_bgr, preview_bgr) and invoke program callbacks."""
        t0 = time.perf_counter()
        with self._lock:
            # Render Program (with active transition if running)
            if self._in_transition:
                elapsed = t0 - self._trans_start_time
                progress = elapsed / self._trans_duration_sec
                if progress >= 1.0:
                    self.project.active_program_scene_id = self._trans_to_scene_id
                    self._in_transition = False
                    prog_scene = self.project.get_scene(self.project.active_program_scene_id)
                    program_frame = self.render_scene(prog_scene)
                else:
                    from_scene = self.project.get_scene(self._trans_from_scene_id)
                    to_scene = self.project.get_scene(self._trans_to_scene_id)
                    from_frame = self.render_scene(from_scene)
                    to_frame = self.render_scene(to_scene)
                    program_frame = blend_transition(from_frame, to_frame, progress, self._trans_type)
            else:
                prog_scene = self.project.get_scene(self.project.active_program_scene_id)
                program_frame = self.render_scene(prog_scene)

            # Render Preview (in Studio Mode may differ from Program)
            if self.project.studio_mode:
                prev_scene = self.project.get_scene(self.project.active_preview_scene_id)
                if (
                    not self._in_transition
                    and self.project.active_preview_scene_id == self.project.active_program_scene_id
                ):
                    preview_frame = program_frame
                else:
                    preview_frame = self.render_scene(prev_scene)
            else:
                preview_frame = program_frame

            self._latest_program = program_frame
            self._latest_preview = preview_frame
            callbacks = list(self._program_callbacks)

        # Deliver Program frame to outputs (Recording / Streaming) outside render lock
        for cb in callbacks:
            try:
                cb(program_frame, t0)
            except Exception:
                pass

        dt_ms = (time.perf_counter() - t0) * 1000.0
        self._render_ms = self._render_ms * 0.85 + dt_ms * 0.15
        self._frame_count += 1
        self._fps_window_frames += 1
        win_elapsed = time.perf_counter() - self._fps_window_start
        if win_elapsed >= 0.5:
            self._actual_fps = self._fps_window_frames / win_elapsed
            self._fps_window_frames = 0
            self._fps_window_start = time.perf_counter()

        return program_frame, preview_frame

    def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(target=self._run_loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._running = False
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.5)
        self.close_all_sources()

    def _run_loop(self) -> None:
        next_tick = time.perf_counter()
        while self._running:
            fps = max(5, min(120, int(self.project.video.fps)))
            interval = 1.0 / fps
            self.render_tick()
            next_tick += interval
            now = time.perf_counter()
            if next_tick < now - interval:
                next_tick = now
            delay = next_tick - now
            if delay > 0:
                time.sleep(delay)

    def get_latest_frames(self) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        with self._lock:
            return self._latest_program, self._latest_preview

    @property
    def actual_fps(self) -> float:
        return self._actual_fps

    @property
    def render_ms(self) -> float:
        return self._render_ms

    @property
    def is_transitioning(self) -> bool:
        return self._in_transition
