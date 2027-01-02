"""Instant Replay Buffer ('Clip Last N Seconds') using compact in-memory ring buffers."""

from __future__ import annotations

import os
import queue
import threading
import time
from collections import deque
from datetime import datetime
from typing import Deque, Optional, Tuple

import cv2
import numpy as np

from pyobs.core.audio import AudioMixer
from pyobs.core.compositor import SceneCompositor
from pyobs.core.output import FFmpegOutputPipeline
from pyobs.models import AudioSettings, RecordingSettings, VideoSettings


class ReplayBuffer:
    """Rolling ring buffer of Program video (async JPEG compressed) + stereo PCM audio."""

    def __init__(self, compositor: SceneCompositor, mixer: AudioMixer, duration_sec: int = 30):
        self.compositor = compositor
        self.mixer = mixer
        self.duration_sec = max(5, min(300, int(duration_sec)))
        self._lock = threading.Lock()
        self._video_buf: Deque[Tuple[float, bytes]] = deque()
        self._audio_buf: Deque[Tuple[float, bytes]] = deque()
        self._active = False
        self._width = 1280
        self._height = 720
        self._fps = 30
        self._enc_queue: queue.Queue[Optional[Tuple[np.ndarray, float]]] = queue.Queue(maxsize=3)
        self._enc_thread: Optional[threading.Thread] = None

    def start(self, video: VideoSettings, duration_sec: Optional[int] = None) -> None:
        if duration_sec is not None:
            self.duration_sec = max(5, min(300, int(duration_sec)))
        self._width = video.output_width
        self._height = video.output_height
        self._fps = video.fps
        if self._active:
            return
        with self._lock:
            self._video_buf.clear()
            self._audio_buf.clear()
        while not self._enc_queue.empty():
            try:
                self._enc_queue.get_nowait()
            except queue.Empty:
                break
        self._active = True
        self._enc_thread = threading.Thread(target=self._encode_loop, daemon=True)
        self._enc_thread.start()
        self.compositor.add_program_callback(self._on_video)
        self.mixer.add_pcm_callback(self._on_audio)

    def stop(self) -> None:
        if not self._active:
            return
        self._active = False
        self.compositor.remove_program_callback(self._on_video)
        self.mixer.remove_pcm_callback(self._on_audio)
        try:
            self._enc_queue.put_nowait(None)
        except queue.Full:
            pass
        if self._enc_thread is not None and self._enc_thread.is_alive():
            self._enc_thread.join(timeout=1.0)
        self._enc_thread = None
        with self._lock:
            self._video_buf.clear()
            self._audio_buf.clear()

    @property
    def is_active(self) -> bool:
        return self._active

    @property
    def buffered_seconds(self) -> float:
        with self._lock:
            if len(self._video_buf) < 2:
                return 0.0
            return max(0.0, self._video_buf[-1][0] - self._video_buf[0][0])

    def _on_video(self, frame_bgr: np.ndarray, ts: float) -> None:
        if not self._active:
            return
        # Non-blocking handoff to background JPEG worker (adds ~0ms to compositor!)
        try:
            self._enc_queue.put_nowait((frame_bgr, ts))
        except queue.Full:
            try:
                self._enc_queue.get_nowait()
            except queue.Empty:
                pass
            try:
                self._enc_queue.put_nowait((frame_bgr, ts))
            except queue.Full:
                pass

    def _encode_loop(self) -> None:
        while self._active:
            try:
                item = self._enc_queue.get(timeout=0.1)
            except queue.Empty:
                continue
            if item is None:
                break
            frame_bgr, ts = item
            ok, enc = cv2.imencode(".jpg", frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
            if not ok:
                continue
            cutoff = ts - self.duration_sec
            with self._lock:
                self._video_buf.append((ts, enc.tobytes()))
                while self._video_buf and self._video_buf[0][0] < cutoff:
                    self._video_buf.popleft()

    def _on_audio(self, pcm_bytes: bytes) -> None:
        if not self._active:
            return
        ts = time.perf_counter()
        cutoff = ts - self.duration_sec
        with self._lock:
            self._audio_buf.append((ts, pcm_bytes))
            while self._audio_buf and self._audio_buf[0][0] < cutoff:
                self._audio_buf.popleft()

    def save_replay(
        self,
        video: VideoSettings,
        rec: RecordingSettings,
        audio: AudioSettings,
        explicit_path: Optional[str] = None,
    ) -> str:
        """Flush buffered frames + audio to an MP4 replay file via FFmpeg."""
        # Briefly wait up to 0.25s for any just-queued frames to finish encoding
        deadline = time.perf_counter() + 0.25
        while not self._enc_queue.empty() and time.perf_counter() < deadline:
            time.sleep(0.005)
        with self._lock:
            v_snap = list(self._video_buf)
            a_snap = list(self._audio_buf)

        if len(v_snap) < 2:
            raise RuntimeError("Replay buffer has not captured enough frames yet. Wait a couple seconds and try again.")

        if explicit_path:
            out_path = explicit_path
        else:
            out_dir = rec.output_dir or os.path.join(os.path.expanduser("~"), "Videos", "Studio One")
            os.makedirs(out_dir, exist_ok=True)
            stamp = datetime.now().strftime("replay_%Y-%m-%d_%H-%M-%S")
            out_path = os.path.join(out_dir, f"{stamp}.mp4")

        t_start, t_end = v_snap[0][0], v_snap[-1][0]
        elapsed = max(0.25, t_end - t_start)
        actual_fps = max(5, min(60, int(round(len(v_snap) / elapsed))))

        # Align audio chunks tightly to video timestamp window for crisp lip-sync
        a_aligned = [pcm for ts, pcm in a_snap if (t_start - 0.1) <= ts <= (t_end + 0.1)]

        first = cv2.imdecode(np.frombuffer(v_snap[0][1], dtype=np.uint8), cv2.IMREAD_COLOR)
        if first is None:
            raise RuntimeError("Failed to decode buffered replay frames.")
        h, w = first.shape[:2]

        pipe = FFmpegOutputPipeline(
            mode="record",
            target=out_path,
            width=w,
            height=h,
            fps=actual_fps,
            sample_rate=audio.sample_rate,
            audio_channels=audio.channels,
            video_codec=rec.video_codec,
            preset="veryfast",
            video_bitrate_kbps=rec.video_bitrate_kbps,
            audio_bitrate_kbps=rec.audio_bitrate_kbps,
            container="mp4",
            crf=rec.crf,
            realtime_pace=False,
        )
        pipe.start()

        def _feed_audio() -> None:
            if a_aligned:
                for pcm in a_aligned:
                    pipe.push_audio_pcm(pcm)
            else:
                n_bytes = int(elapsed * audio.sample_rate * audio.channels * 2)
                pipe.push_audio_pcm(bytes(n_bytes))

        a_thr = threading.Thread(target=_feed_audio, daemon=True)
        a_thr.start()
        try:
            for _, jpg_bytes in v_snap:
                frm = cv2.imdecode(np.frombuffer(jpg_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
                if frm is not None:
                    pipe.push_video_frame(frm)
            a_thr.join(timeout=15.0)
        finally:
            rc = pipe.stop(timeout=15.0)
        if rc != 0 and pipe.last_error:
            raise RuntimeError(f"Replay save failed: {pipe.last_error}")
        return out_path
