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


_HW_ENCODER_CACHE: dict[bool, str] = {}


def detect_best_encoder(prefer_hevc: bool = False) -> str:
    """Probe FFmpeg for a working GPU encoder (NVENC/QSV/AMF/VideoToolbox), falling back to libx264/libx265."""
    cached = _HW_ENCODER_CACHE.get(prefer_hevc)
    if cached is not None:
        return cached

    fallback = "libx265" if prefer_hevc else "libx264"
    ffmpeg_bin = find_ffmpeg()
    if not ffmpeg_bin:
        _HW_ENCODER_CACHE[prefer_hevc] = fallback
        return fallback

    candidates = (
        ["hevc_nvenc", "hevc_videotoolbox", "hevc_qsv", "hevc_amf"]
        if prefer_hevc
        else ["h264_nvenc", "h264_videotoolbox", "h264_qsv", "h264_amf"]
    )
    try:
        enc_list = subprocess.run(
            [ffmpeg_bin, "-hide_banner", "-encoders"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=5,
            **_no_window_kwargs(),
        )
        available_txt = (enc_list.stdout or "") + (enc_list.stderr or "")
    except Exception:
        _HW_ENCODER_CACHE[prefer_hevc] = fallback
        return fallback

    for enc in candidates:
        if enc not in available_txt:
            continue
        # 1-frame smoke test ensures actual GPU hardware & driver exist (not just compiled into FFmpeg)
        try:
            probe = subprocess.run(
                [
                    ffmpeg_bin, "-hide_banner", "-loglevel", "error",
                    "-f", "lavfi", "-i", "color=c=black:s=256x256:d=0.05",
                    "-frames:v", "1", "-c:v", enc, "-f", "null", "-",
                ],
                capture_output=True,
                timeout=4,
                **_no_window_kwargs(),
            )
            if probe.returncode == 0:
                _HW_ENCODER_CACHE[prefer_hevc] = enc
                return enc
        except Exception:
            continue

    _HW_ENCODER_CACHE[prefer_hevc] = fallback
    return fallback


def _sanitize_filename(name: str) -> str:
    """Strip Windows-illegal filename characters."""
    cleaned = "".join("_" if c in '<>:"/\\|?*' else c for c in name).strip().strip(".")
    return cleaned or "recording"


def _build_video_encoder_args(
    mode: str, codec: str, preset: str, bitrate_kbps: int, crf: Optional[int], gop: int
) -> List[str]:
    """Return encoder-specific FFmpeg video flags for software and GPU hardware encoders."""
    args = ["-c:v", codec, "-pix_fmt", "yuv420p", "-g", str(gop)]

    if codec in ("h264_nvenc", "hevc_nvenc"):
        args += ["-preset", "p4", "-tune", "ll" if mode == "stream" else "hq"]
        if mode == "record" and crf is not None:
            args += ["-rc", "vbr", "-cq", str(max(12, min(32, int(crf)))), "-b:v", "0", "-maxrate", f"{bitrate_kbps}k", "-bufsize", f"{bitrate_kbps * 2}k"]
        else:
            args += ["-rc", "cbr", "-b:v", f"{bitrate_kbps}k", "-maxrate", f"{bitrate_kbps}k", "-bufsize", f"{bitrate_kbps * 2}k"]
        return args

    if codec in ("h264_amf", "hevc_amf"):
        args += ["-quality", "speed" if mode == "stream" else "balanced", "-b:v", f"{bitrate_kbps}k", "-maxrate", f"{bitrate_kbps}k", "-bufsize", f"{bitrate_kbps * 2}k"]
        return args

    if codec in ("h264_qsv", "hevc_qsv"):
        args += ["-preset", "veryfast", "-b:v", f"{bitrate_kbps}k", "-maxrate", f"{bitrate_kbps}k", "-bufsize", f"{bitrate_kbps * 2}k"]
        return args

    if codec in ("h264_videotoolbox", "hevc_videotoolbox"):
        args += ["-realtime", "true", "-b:v", f"{bitrate_kbps}k", "-maxrate", f"{bitrate_kbps}k", "-bufsize", f"{bitrate_kbps * 2}k"]
        return args

    # Software x264 / x265
    args += ["-preset", preset]
    if mode == "record" and crf is not None and codec in ("libx264", "libx265"):
        args += [
            "-crf", str(max(10, min(32, int(crf)))),
            "-maxrate", f"{bitrate_kbps}k",
            "-bufsize", f"{bitrate_kbps * 2}k",
        ]
    else:
        args += [
            "-b:v", f"{bitrate_kbps}k",
            "-maxrate", f"{bitrate_kbps}k",
            "-bufsize", f"{bitrate_kbps * 2}k",
        ]
    if mode == "stream" and codec == "libx264":
        args += ["-tune", "zerolatency"]
    return args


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
        audio_track_titles: Optional[List[str]] = None,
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
        self.audio_track_titles: List[str] = list(audio_track_titles) if audio_track_titles else ["Full Mix"]

        self._proc: Optional[subprocess.Popen] = None
        self._video_queue: queue.Queue[Optional[np.ndarray]] = queue.Queue(maxsize=60)
        self._audio_queues: List[queue.Queue[Optional[bytes]]] = [
            queue.Queue(maxsize=160) for _ in self.audio_track_titles
        ]
        self._audio_queue = self._audio_queues[0]
        self._latest_frame_lock = threading.Lock()
        self._latest_frame_arr: Optional[np.ndarray] = None
        self._stop_video_event = threading.Event()
        self._video_thread: Optional[threading.Thread] = None
        self._audio_threads: List[threading.Thread] = []
        self._stderr_thread: Optional[threading.Thread] = None
        self._stderr_tail: Deque[str] = deque(maxlen=25)

        self._audio_r_fds: List[Optional[int]] = [None] * len(self.audio_track_titles)
        self._audio_w_fds: List[Optional[int]] = [None] * len(self.audio_track_titles)
        self._audio_tcp_servers: List[Optional[socket.socket]] = [None] * len(self.audio_track_titles)
        self._audio_tcp_conns: List[Optional[socket.socket]] = [None] * len(self.audio_track_titles)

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

        n_tracks = len(self.audio_track_titles)
        pass_fds_list: List[int] = []
        audio_uris: List[str] = []

        for idx in range(n_tracks):
            if os.name != "nt":
                r_fd, w_fd = os.pipe()
                self._audio_r_fds[idx] = r_fd
                self._audio_w_fds[idx] = w_fd
                audio_uris.append(f"pipe:{r_fd}")
                pass_fds_list.append(r_fd)
            else:
                srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
                    srv.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
                srv.bind(("127.0.0.1", 0))
                port = srv.getsockname()[1]
                srv.listen(1)
                srv.settimeout(5.0)
                self._audio_tcp_servers[idx] = srv
                audio_uris.append(f"tcp://127.0.0.1:{port}")

        pass_fds = tuple(pass_fds_list)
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
        ]
        for uri in audio_uris:
            cmd += [
                "-thread_queue_size", "512",
                "-f", "s16le",
                "-ar", str(self.sample_rate),
                "-ac", str(self.audio_channels),
                "-i", uri,
            ]

        cmd += ["-map", "0:v:0"]
        for idx in range(n_tracks):
            cmd += ["-map", f"{idx + 1}:a:0"]
        if n_tracks > 1:
            for idx, title in enumerate(self.audio_track_titles):
                cmd += [f"-metadata:s:a:{idx}", f"title={title}"]

        cmd += _build_video_encoder_args(
            self.mode, self.video_codec, self.preset, self.video_bitrate_kbps, self.crf, gop
        )

        cmd += [
            "-c:a", "aac",
            "-b:a", f"{self.audio_bitrate_kbps}k",
            "-ar", str(self.sample_rate),
        ]

        if self.mode == "stream":
            fmt = "mpegts" if self.target.lower().startswith(("srt://", "udp://")) else "flv"
            cmd += ["-f", fmt, self.target]
        else:
            if self.container.lower() in ("mp4", "mov"):
                cmd += ["-movflags", "+faststart"]
            cmd.append(self.target)

        try:
            self._proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                pass_fds=pass_fds,
                bufsize=0,
                **_no_window_kwargs(),
            )
        except Exception:
            for idx in range(n_tracks):
                for fd_list in (self._audio_r_fds, self._audio_w_fds):
                    fd = fd_list[idx]
                    if fd is not None:
                        try:
                            os.close(fd)
                        except OSError:
                            pass
                        fd_list[idx] = None
                srv = self._audio_tcp_servers[idx]
                if srv is not None:
                    try:
                        srv.close()
                    except Exception:
                        pass
                    self._audio_tcp_servers[idx] = None
            raise

        for idx in range(n_tracks):
            r_fd = self._audio_r_fds[idx]
            if r_fd is not None:
                try:
                    os.close(r_fd)
                except OSError:
                    pass
                self._audio_r_fds[idx] = None

        self._running = True
        self._paused = False
        self._stop_video_event.clear()
        self._latest_frame_arr = None
        self._start_time = time.perf_counter()
        self._paused_accum = 0.0
        self.frames_written = 0
        self.dropped_frames = 0
        self.last_error = ""

        self._stderr_thread = threading.Thread(target=self._stderr_reader, daemon=True)
        self._stderr_thread.start()
        self._video_thread = threading.Thread(target=self._video_writer, daemon=True)
        self._video_thread.start()
        self._audio_threads = []
        for idx in range(n_tracks):
            t = threading.Thread(target=self._audio_writer_track, args=(idx,), daemon=True)
            t.start()
            self._audio_threads.append(t)

    def push_video_frame(self, frame_bgr: np.ndarray, _ts: float = 0.0) -> None:
        if not self._running or self._paused:
            return
        if self._proc is not None and self._proc.poll() is not None:
            self._running = False
            return
        if frame_bgr.shape[1] != self.width or frame_bgr.shape[0] != self.height:
            interp = cv2.INTER_AREA if (self.width < frame_bgr.shape[1]) else cv2.INTER_LINEAR
            frame_bgr = cv2.resize(frame_bgr, (self.width, self.height), interpolation=interp)
        if not frame_bgr.flags["C_CONTIGUOUS"]:
            frame_bgr = np.ascontiguousarray(frame_bgr)

        if self.realtime_pace:
            # Zero-copy reference swap (avoids 6.2 MB tobytes() copy on compositor thread!)
            with self._latest_frame_lock:
                self._latest_frame_arr = frame_bgr
        else:
            # Offline flush (ReplayBuffer.save_replay): block with backpressure so ZERO frames are dropped!
            while self._running and (self._proc is None or self._proc.poll() is None):
                try:
                    self._video_queue.put(frame_bgr, timeout=0.25)
                    return
                except queue.Full:
                    continue

    def _push_track_queue(self, idx: int, pcm_bytes: bytes) -> None:
        q = self._audio_queues[idx]
        if self.realtime_pace:
            try:
                q.put_nowait(pcm_bytes)
            except queue.Full:
                pass
        else:
            while self._running and (self._proc is None or self._proc.poll() is None):
                try:
                    q.put(pcm_bytes, timeout=0.25)
                    return
                except queue.Full:
                    continue

    def push_audio_pcm(self, pcm_bytes: bytes) -> None:
        if not self._running or self._paused:
            return
        if self._proc is not None and self._proc.poll() is not None:
            return
        self._push_track_queue(0, pcm_bytes)

    def push_audio_tracks(self, full_pcm: bytes, mic_pcm: bytes, game_pcm: bytes) -> None:
        if not self._running or self._paused:
            return
        if self._proc is not None and self._proc.poll() is not None:
            return
        tracks = (full_pcm, mic_pcm, game_pcm)
        for idx in range(min(len(self._audio_queues), len(tracks))):
            self._push_track_queue(idx, tracks[idx])

    def _video_writer(self) -> None:
        assert self._proc is not None and self._proc.stdin is not None
        stdin = self._proc.stdin
        winmm = None
        if os.name == "nt" and self.realtime_pace:
            try:
                import ctypes

                winmm = ctypes.windll.winmm
                winmm.timeBeginPeriod(1)
            except Exception:
                winmm = None
        try:
            if self.realtime_pace:
                interval = 1.0 / float(self.fps)
                next_tick = time.perf_counter()
                while not self._stop_video_event.is_set():
                    if not self._paused:
                        with self._latest_frame_lock:
                            frame = self._latest_frame_arr
                        if frame is not None:
                            stdin.write(memoryview(frame))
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
                    stdin.write(memoryview(item))
                    self.frames_written += 1
        except (BrokenPipeError, OSError) as exc:
            if self._running:
                self.last_error = f"Video pipe closed: {exc}"
            self._running = False
        finally:
            if winmm is not None:
                try:
                    winmm.timeEndPeriod(1)
                except Exception:
                    pass
            try:
                stdin.flush()
                stdin.close()
            except Exception:
                pass

    def _audio_writer_track(self, idx: int) -> None:
        conn: Optional[socket.socket] = None
        srv = self._audio_tcp_servers[idx]
        q = self._audio_queues[idx]
        try:
            if srv is not None:
                try:
                    conn, _ = srv.accept()
                    self._audio_tcp_conns[idx] = conn
                except Exception as exc:
                    if self._running:
                        self.last_error = f"Audio TCP handshake failed (track {idx + 1}): {exc}"
                    return

            while True:
                item = q.get()
                if item is None:
                    break
                w_fd = self._audio_w_fds[idx]
                if w_fd is not None:
                    mv = memoryview(item)
                    total = 0
                    while total < len(mv):
                        written = os.write(w_fd, mv[total:])
                        if written <= 0:
                            break
                        total += written
                elif conn is not None:
                    conn.sendall(item)
        except (BrokenPipeError, OSError) as exc:
            if self._running:
                self.last_error = f"Audio pipe closed (track {idx + 1}): {exc}"
        finally:
            w_fd = self._audio_w_fds[idx]
            if w_fd is not None:
                try:
                    os.close(w_fd)
                except OSError:
                    pass
                self._audio_w_fds[idx] = None
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass
            self._audio_tcp_conns[idx] = None
            srv = self._audio_tcp_servers[idx]
            if srv is not None:
                try:
                    srv.close()
                except Exception:
                    pass
                self._audio_tcp_servers[idx] = None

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
        finally:
            try:
                if self._proc is not None and self._proc.stderr is not None:
                    self._proc.stderr.close()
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
        # Unblock Windows TCP accept() immediately if FFmpeg exited before connecting
        for idx, srv in enumerate(self._audio_tcp_servers):
            if srv is not None and self._audio_tcp_conns[idx] is None:
                try:
                    srv.close()
                except Exception:
                    pass

        for q in [self._video_queue, *self._audio_queues]:
            try:
                q.put(None, timeout=1.0)
            except queue.Full:
                while not q.empty():
                    try:
                        q.get_nowait()
                    except queue.Empty:
                        break
                try:
                    q.put_nowait(None)
                except queue.Full:
                    pass

        if self._video_thread is not None and self._video_thread.is_alive():
            self._video_thread.join(timeout=4.0)
        for t in self._audio_threads:
            if t.is_alive():
                t.join(timeout=4.0)

        rc = 0
        if self._proc is not None:
            try:
                rc = self._proc.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                try:
                    if self._proc.stdin is not None:
                        self._proc.stdin.close()
                except Exception:
                    pass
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
    """Coordinates Local Recording, Multi-RTMP Restreaming, Virtual Camera, and optional stream auto-archiving."""

    def __init__(self, compositor: SceneCompositor, mixer: AudioMixer):
        from pyobs.core.virtual_cam import VirtualCameraOutput

        self.compositor = compositor
        self.mixer = mixer
        self._lock = threading.RLock()
        self._recorder: Optional[FFmpegOutputPipeline] = None
        self._streamers: List[FFmpegOutputPipeline] = []
        self.virtual_cam = VirtualCameraOutput()
        self._stream_archive_path: str = ""
        self.last_recording_path: str = ""
        self.last_error: str = ""

    def start_virtual_cam(self, video: VideoSettings) -> Tuple[bool, str]:
        with self._lock:
            if self.virtual_cam.is_running:
                return True, f"Virtual Camera LIVE ({self.virtual_cam.device_name})"
            ok, msg = self.virtual_cam.start(
                width=video.output_width,
                height=video.output_height,
                fps=min(60, max(15, int(video.fps))),
            )
            if ok:
                self.compositor.add_program_callback(self.virtual_cam.push_frame)
            return ok, msg

    def stop_virtual_cam(self) -> None:
        with self._lock:
            self.compositor.remove_program_callback(self.virtual_cam.push_frame)
            self.virtual_cam.stop()

    @property
    def is_virtual_cam_active(self) -> bool:
        return self.virtual_cam.is_running

    def _cleanup_dead_recorder(self) -> None:
        if self._recorder is not None and not self._recorder.is_running:
            dead = self._recorder
            self._recorder = None
            self.compositor.remove_program_callback(dead.push_video_frame)
            self.mixer.remove_pcm_callback(dead.push_audio_pcm)
            self.mixer.remove_multitrack_callback(dead.push_audio_tracks)
            dead.stop(timeout=2.0)

    def _cleanup_dead_streamers(self) -> None:
        alive: List[FFmpegOutputPipeline] = []
        for st in self._streamers:
            if st.is_running:
                alive.append(st)
            else:
                self.compositor.remove_program_callback(st.push_video_frame)
                self.mixer.remove_pcm_callback(st.push_audio_pcm)
                st.stop(timeout=2.0)
        self._streamers = alive

    def start_recording(
        self,
        video: VideoSettings,
        rec: RecordingSettings,
        audio: AudioSettings,
        explicit_path: Optional[str] = None,
    ) -> str:
        with self._lock:
            self._cleanup_dead_recorder()
            if self._recorder is not None and self._recorder.is_running:
                return self.last_recording_path

            if explicit_path:
                out_path = explicit_path
            else:
                out_dir = rec.output_dir or os.path.join(os.path.expanduser("~"), "Videos", "Studio One")
                os.makedirs(out_dir, exist_ok=True)
                stem = _sanitize_filename(datetime.now().strftime(rec.filename_pattern or "recording_%Y-%m-%d_%H-%M-%S"))
                ext = (rec.container or "mp4").lstrip(".")
                out_path = os.path.join(out_dir, f"{stem}.{ext}")

            codec = rec.video_codec
            if codec in ("auto", ""):
                codec = detect_best_encoder(prefer_hevc=bool(rec.use_hevc))
            elif rec.use_hevc and codec == "libx264":
                codec = detect_best_encoder(prefer_hevc=True)
            elif codec == "libx264":
                # Auto-upgrade to verified GPU hardware H.264 if available (huge CPU win!)
                codec = detect_best_encoder(prefer_hevc=False)

            use_multitrack = bool(rec.separate_audio_tracks)
            track_titles = (
                ["Full Mix", "Mic & Voice FX", "Game & Desktop"]
                if use_multitrack
                else ["Full Mix"]
            )

            pipeline = FFmpegOutputPipeline(
                mode="record",
                target=out_path,
                width=video.output_width,
                height=video.output_height,
                fps=video.fps,
                sample_rate=audio.sample_rate,
                audio_channels=audio.channels,
                video_codec=codec,
                preset=rec.preset,
                video_bitrate_kbps=rec.video_bitrate_kbps,
                audio_bitrate_kbps=rec.audio_bitrate_kbps,
                container=rec.container,
                crf=rec.crf,
                audio_track_titles=track_titles,
            )
            pipeline.start()
            self._recorder = pipeline
            self.last_recording_path = out_path
            self.compositor.add_program_callback(pipeline.push_video_frame)
            if use_multitrack:
                self.mixer.add_multitrack_callback(pipeline.push_audio_tracks)
            else:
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
        self.mixer.remove_multitrack_callback(rec.push_audio_tracks)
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
            self._cleanup_dead_streamers()
            if self.is_streaming:
                return [s.target for s in self._streamers]

            urls = stream.active_urls()
            if not urls:
                raise ValueError("Please configure at least one valid RTMP/RTMPS URL and stream key in Settings → Stream.")

            stream_codec = detect_best_encoder(prefer_hevc=False)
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
                        video_codec=stream_codec,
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
        self.stop_virtual_cam()
        self.stop_streaming()
        self.stop_recording()
