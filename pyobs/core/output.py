"""FFmpeg recording (CRF + sharp profile) and Multi-RTMP live streaming engine."""

from __future__ import annotations

import os
import queue
import shutil
import socket
import subprocess
import sys
import threading
import time
from collections import deque
from datetime import datetime
from typing import Deque, List, Optional

import cv2
import numpy as np

from pyobs.core.audio import AudioMixer
from pyobs.core.compositor import SceneCompositor
from pyobs.models import AudioSettings, RecordingSettings, StreamSettings, VideoSettings


def find_ffmpeg() -> Optional[str]:
    """Locate ffmpeg, preferring a bundled binary in standalone PyInstaller builds."""
    exe_name = "ffmpeg.exe" if os.name == "nt" else "ffmpeg"
    candidates: List[str] = []

    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        candidates.append(os.path.join(meipass, exe_name))
        candidates.append(os.path.join(meipass, "bin", exe_name))

    if getattr(sys, "frozen", False):
        exe_dir = os.path.dirname(os.path.abspath(sys.executable))
        candidates.append(os.path.join(exe_dir, exe_name))
        candidates.append(os.path.join(exe_dir, "bin", exe_name))

    for path in candidates:
        if os.path.isfile(path):
            return path

    return shutil.which("ffmpeg")


def _no_window_kwargs() -> dict:
    """Prevent flashing black cmd.exe windows on Windows when spawning FFmpeg from a GUI app."""
    if os.name == "nt":
        return {"creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)}
    return {}


class FFmpegOutputPipeline:
    """Feeds raw BGR24 video frames + s16le stereo PCM audio into a single FFmpeg process."""

    def __init__(
        self,
        mode: str,  # "record" | "stream"
        target: str,
        width: int,
        height: int,
        fps: int,
        sample_rate: int,
        audio_channels: int,
        video_codec: str,
        preset: str,
        video_bitrate_kbps: int,
        audio_bitrate_kbps: int,
        container: str = "mp4",
        keyframe_interval_sec: int = 2,
        crf: Optional[int] = None,
        realtime_pace: bool = True,
    ):
        self.mode = mode
        self.target = target
        self.width = max(16, int(width) - (int(width) % 2))
        self.height = max(16, int(height) - (int(height) % 2))
        self.fps = max(5, int(fps))
        self.sample_rate = int(sample_rate)
        self.audio_channels = int(audio_channels)
        self.video_codec = video_codec
        self.preset = preset
        self.video_bitrate_kbps = int(video_bitrate_kbps)
        self.audio_bitrate_kbps = int(audio_bitrate_kbps)
        self.container = container
        self.keyframe_interval_sec = max(1, int(keyframe_interval_sec))
        self.crf = crf
        self.realtime_pace = bool(realtime_pace)

        self._proc: Optional[subprocess.Popen] = None
        self._video_queue: queue.Queue[Optional[bytes]] = queue.Queue(maxsize=60)
        self._audio_queue: queue.Queue[Optional[bytes]] = queue.Queue(maxsize=160)
        self._latest_frame_lock = threading.Lock()
        self._latest_frame_bytes: Optional[bytes] = None
        self._stop_video_event = threading.Event()
        self._video_thread: Optional[threading.Thread] = None
        self._audio_thread: Optional[threading.Thread] = None
        self._stderr_thread: Optional[threading.Thread] = None
        self._stderr_tail: Deque[str] = deque(maxlen=25)

        self._audio_r_fd: Optional[int] = None
        self._audio_w_fd: Optional[int] = None
        self._audio_tcp_server: Optional[socket.socket] = None
        self._audio_tcp_conn: Optional[socket.socket] = None

        self._running = False
        self._paused = False
        self._start_time: float = 0.0
        self._paused_accum: float = 0.0
        self._pause_started: float = 0.0
        self.frames_written: int = 0
        self.dropped_frames: int = 0
        self.last_error: str = ""

    def start(self) -> None:
        ffmpeg_bin = find_ffmpeg()
        if not ffmpeg_bin:
            raise RuntimeError("FFmpeg not found on PATH. Please install FFmpeg.")

        if self.mode == "record":
            parent = os.path.dirname(os.path.abspath(self.target))
            os.makedirs(parent, exist_ok=True)

        pass_fds: tuple[int, ...] = ()
        if os.name != "nt":
            r_fd, w_fd = os.pipe()
            self._audio_r_fd = r_fd
            self._audio_w_fd = w_fd
            audio_input_uri = f"pipe:{r_fd}"
            pass_fds = (r_fd,)
        else:
            srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            srv.bind(("127.0.0.1", 0))
            port = srv.getsockname()[1]
            srv.listen(1)
            srv.settimeout(5.0)
            self._audio_tcp_server = srv
            audio_input_uri = f"tcp://127.0.0.1:{port}"

        gop = max(self.fps, self.fps * self.keyframe_interval_sec)

        cmd: List[str] = [
            ffmpeg_bin,
            "-y",
            "-hide_banner",
            "-loglevel", "warning",
            "-thread_queue_size", "512",
            "-f", "rawvideo",
            "-pixel_format", "bgr24",
            "-video_size", f"{self.width}x{self.height}",
            "-framerate", str(self.fps),
            "-i", "pipe:0",
            "-thread_queue_size", "512",
            "-f", "s16le",
            "-ar", str(self.sample_rate),
            "-ac", str(self.audio_channels),
            "-i", audio_input_uri,
            "-map", "0:v:0",
            "-map", "1:a:0",
            "-c:v", self.video_codec,
            "-pix_fmt", "yuv420p",
            "-preset", self.preset,
            "-g", str(gop),
        ]

        if self.mode == "record" and self.crf is not None and self.video_codec in ("libx264", "libx265"):
            cmd += [
                "-crf", str(max(10, min(32, int(self.crf)))),
                "-maxrate", f"{self.video_bitrate_kbps}k",
                "-bufsize", f"{self.video_bitrate_kbps * 2}k",
            ]
        else:
            cmd += [
                "-b:v", f"{self.video_bitrate_kbps}k",
                "-maxrate", f"{self.video_bitrate_kbps}k",
                "-bufsize", f"{self.video_bitrate_kbps * 2}k",
            ]

        cmd += [
            "-c:a", "aac",
            "-b:a", f"{self.audio_bitrate_kbps}k",
            "-ar", str(self.sample_rate),
        ]

        if self.mode == "stream":
            cmd += ["-tune", "zerolatency", "-f", "flv", self.target]
        else:
            if self.container.lower() in ("mp4", "mov"):
                cmd += ["-movflags", "+faststart"]
            cmd.append(self.target)

        self._proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            pass_fds=pass_fds,
            bufsize=0,
            **_no_window_kwargs(),
        )

        if self._audio_r_fd is not None:
            try:
                os.close(self._audio_r_fd)
            except OSError:
                pass
            self._audio_r_fd = None

        self._running = True
        self._paused = False
        self._stop_video_event.clear()
        self._latest_frame_bytes = None
        self._start_time = time.perf_counter()
        self._paused_accum = 0.0
        self.frames_written = 0
        self.dropped_frames = 0
        self.last_error = ""

        self._stderr_thread = threading.Thread(target=self._stderr_reader, daemon=True)
        self._stderr_thread.start()
        self._video_thread = threading.Thread(target=self._video_writer, daemon=True)
        self._video_thread.start()
        self._audio_thread = threading.Thread(target=self._audio_writer, daemon=True)
        self._audio_thread.start()

    def push_video_frame(self, frame_bgr: np.ndarray, _ts: float = 0.0) -> None:
        if not self._running or self._paused:
            return
        if self._proc is not None and self._proc.poll() is not None:
            self._running = False
            return
        if frame_bgr.shape[1] != self.width or frame_bgr.shape[0] != self.height:
            interp = cv2.INTER_AREA if (self.width < frame_bgr.shape[1]) else cv2.INTER_CUBIC
            frame_bgr = cv2.resize(frame_bgr, (self.width, self.height), interpolation=interp)
        if not frame_bgr.flags["C_CONTIGUOUS"]:
            frame_bgr = np.ascontiguousarray(frame_bgr)
        raw = frame_bgr.tobytes()

        if self.realtime_pace:
            with self._latest_frame_lock:
                self._latest_frame_bytes = raw
        else:
            try:
                self._video_queue.put_nowait(raw)
            except queue.Full:
                self.dropped_frames += 1

    def push_audio_pcm(self, pcm_bytes: bytes) -> None:
        if not self._running or self._paused:
            return
        if self._proc is not None and self._proc.poll() is not None:
            return
        try:
            self._audio_queue.put_nowait(pcm_bytes)
        except queue.Full:
            pass

    def _video_writer(self) -> None:
        assert self._proc is not None and self._proc.stdin is not None
        stdin = self._proc.stdin
        try:
            if self.realtime_pace:
                # Wallclock-paced exact CFR writer: prevents A/V lip-sync drift on slower CPUs
                interval = 1.0 / float(self.fps)
                next_tick = time.perf_counter()
                while not self._stop_video_event.is_set():
                    if not self._paused:
                        with self._latest_frame_lock:
                            frame = self._latest_frame_bytes
                        if frame is not None:
                            stdin.write(frame)
                            self.frames_written += 1
                    next_tick += interval
                    now = time.perf_counter()
                    if next_tick < now - interval * 3:
                        self.dropped_frames += 1
                        next_tick = now
                    delay = next_tick - now
                    if delay > 0:
                        self._stop_video_event.wait(delay)
            else:
                while True:
                    item = self._video_queue.get()
                    if item is None:
                        break
                    stdin.write(item)
                    self.frames_written += 1
        except (BrokenPipeError, OSError) as exc:
            self.last_error = f"Video pipe closed: {exc}"
            self._running = False
        finally:
            try:
                stdin.flush()
                stdin.close()
            except Exception:
                pass

    def _audio_writer(self) -> None:
        conn: Optional[socket.socket] = None
        try:
            if self._audio_tcp_server is not None:
                try:
                    conn, _ = self._audio_tcp_server.accept()
                    self._audio_tcp_conn = conn
                except Exception as exc:
                    self.last_error = f"Audio TCP handshake failed: {exc}"
                    return

            while True:
                item = self._audio_queue.get()
                if item is None:
                    break
                if self._audio_w_fd is not None:
                    mv = memoryview(item)
                    total = 0
                    while total < len(mv):
                        written = os.write(self._audio_w_fd, mv[total:])
                        if written <= 0:
                            break
                        total += written
                elif conn is not None:
                    conn.sendall(item)
        except (BrokenPipeError, OSError) as exc:
            if self._running:
                self.last_error = f"Audio pipe closed: {exc}"
        finally:
            if self._audio_w_fd is not None:
                try:
                    os.close(self._audio_w_fd)
                except OSError:
                    pass
                self._audio_w_fd = None
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass
            if self._audio_tcp_server is not None:
                try:
                    self._audio_tcp_server.close()
                except Exception:
                    pass
                self._audio_tcp_server = None

    def _stderr_reader(self) -> None:
        if self._proc is None or self._proc.stderr is None:
            return
        try:
            for raw_line in self._proc.stderr:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if line:
                    self._stderr_tail.append(line)
        except Exception:
            pass

    def set_paused(self, paused: bool) -> None:
        if not self._running or self.mode != "record":
            return
        if paused and not self._paused:
            self._paused = True
            self._pause_started = time.perf_counter()
        elif not paused and self._paused:
            self._paused_accum += time.perf_counter() - self._pause_started
            self._paused = False

    @property
    def is_running(self) -> bool:
        if not self._running:
            return False
        if self._proc is not None and self._proc.poll() is not None:
            self._running = False
            if self._proc.returncode != 0 and not self.last_error and self._stderr_tail:
                self.last_error = self._stderr_tail[-1]
            return False
        return True

    @property
    def is_paused(self) -> bool:
        return self._paused

    @property
    def elapsed_seconds(self) -> float:
        if not self._start_time:
            return 0.0
        now = self._pause_started if self._paused else time.perf_counter()
        return max(0.0, now - self._start_time - self._paused_accum)

    def stop(self, timeout: float = 8.0) -> int:
        self._running = False
        self._paused = False
        self._stop_video_event.set()
        for q in (self._video_queue, self._audio_queue):
            try:
                q.put(None, timeout=0.5)
            except queue.Full:
                try:
                    q.get_nowait()
                    q.put_nowait(None)
                except Exception:
                    pass

        if self._video_thread is not None and self._video_thread.is_alive():
            self._video_thread.join(timeout=3.0)
        if self._audio_thread is not None and self._audio_thread.is_alive():
            self._audio_thread.join(timeout=3.0)

        rc = 0
        if self._proc is not None:
            try:
                rc = self._proc.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                self._proc.terminate()
                try:
                    rc = self._proc.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    self._proc.kill()
                    rc = -9
            if rc != 0 and not self.last_error and self._stderr_tail:
                self.last_error = self._stderr_tail[-1]
            self._proc = None

        if self._stderr_thread is not None and self._stderr_thread.is_alive():
            self._stderr_thread.join(timeout=1.0)
        return rc


class OutputManager:
    """Coordinates Local Recording, Multi-RTMP Restreaming, and optional stream auto-archiving."""

    def __init__(self, compositor: SceneCompositor, mixer: AudioMixer):
        self.compositor = compositor
        self.mixer = mixer
        self._lock = threading.RLock()
        self._recorder: Optional[FFmpegOutputPipeline] = None
        self._streamers: List[FFmpegOutputPipeline] = []
        self._stream_archive_path: str = ""
        self.last_recording_path: str = ""
        self.last_error: str = ""

    def start_recording(
        self,
        video: VideoSettings,
        rec: RecordingSettings,
        audio: AudioSettings,
        explicit_path: Optional[str] = None,
    ) -> str:
        with self._lock:
            if self._recorder is not None and self._recorder.is_running:
                return self.last_recording_path

            if explicit_path:
                out_path = explicit_path
            else:
                out_dir = rec.output_dir or os.path.join(os.path.expanduser("~"), "Videos", "PyOBS")
                os.makedirs(out_dir, exist_ok=True)
                stem = datetime.now().strftime(rec.filename_pattern or "recording_%Y-%m-%d_%H-%M-%S")
                ext = (rec.container or "mp4").lstrip(".")
                out_path = os.path.join(out_dir, f"{stem}.{ext}")

            pipeline = FFmpegOutputPipeline(
                mode="record",
                target=out_path,
                width=video.output_width,
                height=video.output_height,
                fps=video.fps,
                sample_rate=audio.sample_rate,
                audio_channels=audio.channels,
                video_codec=rec.video_codec,
                preset=rec.preset,
                video_bitrate_kbps=rec.video_bitrate_kbps,
                audio_bitrate_kbps=rec.audio_bitrate_kbps,
                container=rec.container,
                crf=rec.crf,
            )
            pipeline.start()
            self._recorder = pipeline
            self.last_recording_path = out_path
            self.compositor.add_program_callback(pipeline.push_video_frame)
            self.mixer.add_pcm_callback(pipeline.push_audio_pcm)
            return out_path

    def stop_recording(self) -> str:
        with self._lock:
            rec = self._recorder
            self._recorder = None
        if rec is None:
            return self.last_recording_path
        self.compositor.remove_program_callback(rec.push_video_frame)
        self.mixer.remove_pcm_callback(rec.push_audio_pcm)
        rec.stop()
        if rec.last_error:
            self.last_error = rec.last_error
        return self.last_recording_path

    def toggle_pause_recording(self) -> bool:
        with self._lock:
            if self._recorder is not None and self._recorder.is_running:
                self._recorder.set_paused(not self._recorder.is_paused)
                return self._recorder.is_paused
            return False

    def start_streaming(
        self,
        video: VideoSettings,
        stream: StreamSettings,
        audio: AudioSettings,
        rec: Optional[RecordingSettings] = None,
    ) -> List[str]:
        with self._lock:
            if self.is_streaming:
                return [s.target for s in self._streamers]

            urls = stream.active_urls()
            if not urls:
                raise ValueError("Please configure at least one valid RTMP/RTMPS URL and stream key in Settings → Stream.")

            started: List[FFmpegOutputPipeline] = []
            try:
                for url in urls:
                    pipeline = FFmpegOutputPipeline(
                        mode="stream",
                        target=url,
                        width=video.output_width,
                        height=video.output_height,
                        fps=video.fps,
                        sample_rate=audio.sample_rate,
                        audio_channels=audio.channels,
                        video_codec="libx264",
                        preset=stream.preset,
                        video_bitrate_kbps=stream.video_bitrate_kbps,
                        audio_bitrate_kbps=stream.audio_bitrate_kbps,
                        keyframe_interval_sec=stream.keyframe_interval_sec,
                    )
                    pipeline.start()
                    self.compositor.add_program_callback(pipeline.push_video_frame)
                    self.mixer.add_pcm_callback(pipeline.push_audio_pcm)
                    started.append(pipeline)
            except Exception:
                for p in started:
                    self.compositor.remove_program_callback(p.push_video_frame)
                    self.mixer.remove_pcm_callback(p.push_audio_pcm)
                    p.stop()
                raise

            self._streamers = started

            # Optional local stream archive so user can compress for Discord after stream ends
            self._stream_archive_path = ""
            if stream.auto_archive_stream and rec is not None and not self.is_recording:
                self._stream_archive_path = self.start_recording(video, rec, audio)

            return urls

    def stop_streaming(self) -> Optional[str]:
        with self._lock:
            streams = list(self._streamers)
            self._streamers = []
            archive_path = self._stream_archive_path
            self._stream_archive_path = ""

        for st in streams:
            self.compositor.remove_program_callback(st.push_video_frame)
            self.mixer.remove_pcm_callback(st.push_audio_pcm)
            st.stop()
            if st.last_error:
                self.last_error = st.last_error

        if archive_path and self.is_recording:
            return self.stop_recording()
        return None

    @property
    def active_stream_count(self) -> int:
        with self._lock:
            return sum(1 for s in self._streamers if s.is_running)

    @property
    def is_recording(self) -> bool:
        with self._lock:
            return self._recorder is not None and self._recorder.is_running

    @property
    def is_recording_paused(self) -> bool:
        with self._lock:
            return self._recorder is not None and self._recorder.is_paused

    @property
    def is_streaming(self) -> bool:
        with self._lock:
            return any(s.is_running for s in self._streamers)

    @property
    def recording_elapsed(self) -> float:
        with self._lock:
            return self._recorder.elapsed_seconds if self._recorder is not None else 0.0

    @property
    def streaming_elapsed(self) -> float:
        with self._lock:
            running = [s for s in self._streamers if s.is_running]
            return running[0].elapsed_seconds if running else 0.0

    @property
    def dropped_frames(self) -> int:
        total = 0
        with self._lock:
            if self._recorder is not None:
                total += self._recorder.dropped_frames
            for s in self._streamers:
                total += s.dropped_frames
        return total

    def check_errors(self) -> Optional[str]:
        with self._lock:
            for st in self._streamers:
                if not st.is_running and st.last_error:
                    err = f"Stream stopped: {st.last_error}"
                    st.last_error = ""
                    return err
            if self._recorder is not None and not self._recorder.is_running and self._recorder.last_error:
                err = f"Recording stopped: {self._recorder.last_error}"
                self._recorder.last_error = ""
                return err
        return None

    def shutdown(self) -> None:
        self.stop_streaming()
        self.stop_recording()
