"""Post-recording & post-stream FFmpeg Video Compressor (Discord 10/25/50/100MB, Social, Archive)."""

from __future__ import annotations

import os
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

from pyobs.core.output import _no_window_kwargs, find_ffmpeg


@dataclass
class CompressionPreset:
    id: str
    label: str
    description: str
    target_mb: Optional[float]      # None for CRF-only archive mode
    crf: int = 24
    max_height: Optional[int] = None
    suffix: str = "_compressed"


COMPRESSION_PRESETS: List[CompressionPreset] = [
    CompressionPreset(
        id="discord_10mb",
        label="Discord Free (< 10 MB)",
        description="Auto-sized strictly under 10 MB for free Discord uploads",
        target_mb=9.3,
        max_height=720,
        suffix="_discord10mb",
    ),
    CompressionPreset(
        id="discord_25mb",
        label="Discord Basic (< 25 MB)",
        description="Crisp quality sized under 25 MB for Discord Nitro Basic",
        target_mb=23.5,
        max_height=1080,
        suffix="_discord25mb",
    ),
    CompressionPreset(
        id="discord_50mb",
        label="Discord Nitro (< 50 MB)",
        description="High-bitrate 1080p clip under 50 MB",
        target_mb=47.5,
        max_height=1080,
        suffix="_discord50mb",
    ),
    CompressionPreset(
        id="discord_100mb",
        label="Discord Nitro Max (< 100 MB)",
        description="Ultra-crisp clip under 100 MB",
        target_mb=95.0,
        max_height=1080,
        suffix="_discord100mb",
    ),
    CompressionPreset(
        id="whatsapp_16mb",
        label="WhatsApp / Mobile (< 16 MB)",
        description="Mobile-friendly H.264 MP4 under 16 MB",
        target_mb=15.0,
        max_height=720,
        suffix="_mobile16mb",
    ),
    CompressionPreset(
        id="archive_small",
        label="Smart Small Archive (CRF 25)",
        description="50–75% smaller file with strong visual quality (no hard size cap)",
        target_mb=None,
        crf=25,
        max_height=1080,
        suffix="_small",
    ),
]

COMPRESSION_PRESET_MAP: Dict[str, CompressionPreset] = {p.id: p for p in COMPRESSION_PRESETS}


@dataclass
class VideoInfo:
    path: str
    size_bytes: int
    duration_sec: float
    width: int
    height: int

    @property
    def size_mb(self) -> float:
        return self.size_bytes / (1024.0 * 1024.0)


@dataclass
class CompressionResult:
    input_path: str
    output_path: str
    original_bytes: int
    compressed_bytes: int
    duration_sec: float

    @property
    def saved_pct(self) -> float:
        if self.original_bytes <= 0:
            return 0.0
        return max(0.0, (1.0 - self.compressed_bytes / float(self.original_bytes)) * 100.0)


def probe_video_info(video_path: str) -> VideoInfo:
    """Inspect duration and resolution using ffmpeg stderr (works without ffprobe in standalone builds)."""
    size_bytes = os.path.getsize(video_path) if os.path.isfile(video_path) else 0
    duration = 0.0
    width, height = 1920, 1080

    ffmpeg_bin = find_ffmpeg()
    if ffmpeg_bin and os.path.isfile(video_path):
        try:
            proc = subprocess.run(
                [ffmpeg_bin, "-hide_banner", "-i", video_path],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=12,
                **_no_window_kwargs(),
            )
            txt = proc.stderr or ""
            m_dur = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", txt)
            if m_dur:
                duration = int(m_dur.group(1)) * 3600 + int(m_dur.group(2)) * 60 + float(m_dur.group(3))
            m_res = re.search(r"Video:.*?,\s*(\d{2,5})x(\d{2,5})", txt)
            if m_res:
                width = int(m_res.group(1))
                height = int(m_res.group(2))
        except Exception:
            pass

    return VideoInfo(
        path=video_path,
        size_bytes=size_bytes,
        duration_sec=max(0.5, duration),
        width=width,
        height=height,
    )


def _compute_target_bitrates(target_mb: float, duration_sec: float) -> Tuple[int, int, Optional[int]]:
    """Return (video_kbps, audio_kbps, recommended_max_height) to hit target_mb reliably."""
    # Reserve ~7% for MP4 container overhead + rate-control margin so Discord strict limits never overshoot
    total_kbps = (target_mb * 0.93 * 8192.0) / max(1.0, duration_sec)
    if total_kbps < 260:
        audio_kbps = 48
    elif total_kbps < 650:
        audio_kbps = 64
    elif total_kbps < 1400:
        audio_kbps = 96
    else:
        audio_kbps = 128

    video_kbps = max(120, int(total_kbps - audio_kbps))
    if video_kbps < 450:
        rec_h = 480
    elif video_kbps < 1200:
        rec_h = 720
    else:
        rec_h = 1080
    return video_kbps, audio_kbps, rec_h


def compress_video(
    input_path: str,
    preset_id: str = "discord_10mb",
    custom_target_mb: Optional[float] = None,
    output_path: Optional[str] = None,
    progress_callback: Optional[Callable[[float, str], None]] = None,
    cancel_event=None,
) -> CompressionResult:
    """Compress a video file using FFmpeg with deadlock-free progress streaming & cancellation."""
    import threading

    ffmpeg_bin = find_ffmpeg()
    if not ffmpeg_bin:
        raise RuntimeError("FFmpeg not found.")
    if not os.path.isfile(input_path):
        raise FileNotFoundError(f"Input video not found: {input_path}")

    info = probe_video_info(input_path)
    preset = COMPRESSION_PRESET_MAP.get(preset_id)
    target_mb = custom_target_mb if custom_target_mb is not None else (preset.target_mb if preset else 9.3)
    suffix = f"_{int(custom_target_mb)}mb" if custom_target_mb is not None else (preset.suffix if preset else "_compressed")

    src_p = Path(input_path).resolve()
    out_p = Path(output_path).resolve() if output_path else src_p.with_name(f"{src_p.stem}{suffix}.mp4")
    if out_p == src_p:
        out_p = src_p.with_name(f"{src_p.stem}_compressed.mp4")

    cmd: List[str] = [
        ffmpeg_bin,
        "-y",
        "-hide_banner",
        "-loglevel", "error",
        "-i", str(src_p),
    ]

    vf_filters: List[str] = []

    if target_mb is not None:
        v_kbps, a_kbps, rec_h = _compute_target_bitrates(target_mb, info.duration_sec)
        # Only apply preset max_height when NOT using a custom target MB (fixes 25/50MB clamped to 720p!)
        max_h = min(rec_h, preset.max_height) if (custom_target_mb is None and preset and preset.max_height) else rec_h
        if info.height > max_h:
            vf_filters.append(f"scale=-2:{max_h}:flags=lanczos")
        if vf_filters:
            cmd += ["-vf", ",".join(vf_filters)]
        cmd += [
            "-c:v", "libx264",
            "-preset", "fast",
            "-pix_fmt", "yuv420p",
            "-b:v", f"{v_kbps}k",
            "-maxrate", f"{int(v_kbps * 1.1)}k",
            "-bufsize", f"{int(v_kbps * 2)}k",
            "-c:a", "aac",
            "-b:a", f"{a_kbps}k",
            "-movflags", "+faststart",
        ]
    else:
        crf = preset.crf if preset else 25
        if preset and preset.max_height and info.height > preset.max_height:
            vf_filters.append(f"scale=-2:{preset.max_height}:flags=lanczos")
        if vf_filters:
            cmd += ["-vf", ",".join(vf_filters)]
        cmd += [
            "-c:v", "libx264",
            "-preset", "fast",
            "-crf", str(crf),
            "-pix_fmt", "yuv420p",
            "-c:a", "aac",
            "-b:a", "128k",
            "-movflags", "+faststart",
        ]

    cmd += ["-progress", "pipe:1", "-nostats", str(out_p)]

    if progress_callback:
        progress_callback(0.0, "Starting FFmpeg compression...")

    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
        **_no_window_kwargs(),
    )

    # Drain stderr concurrently so FFmpeg never deadlocks on full Windows 4KB pipe buffer
    stderr_chunks: List[str] = []

    def _drain_stderr() -> None:
        if proc.stderr is None:
            return
        try:
            for chunk in proc.stderr:
                stderr_chunks.append(chunk)
        except Exception:
            pass

    err_thr = threading.Thread(target=_drain_stderr, daemon=True)
    err_thr.start()

    try:
        assert proc.stdout is not None
        for line in proc.stdout:
            if cancel_event is not None and cancel_event.is_set():
                proc.terminate()
                raise RuntimeError("Compression cancelled.")
            line = line.strip()
            if line.startswith("out_time_us="):
                try:
                    us = int(line.split("=", 1)[1])
                    cur_sec = us / 1_000_000.0
                    pct = min(99.0, max(0.0, (cur_sec / info.duration_sec) * 100.0))
                    if progress_callback:
                        progress_callback(pct, f"Compressing... {pct:.0f}%")
                except ValueError:
                    pass
            elif line == "progress=end" and progress_callback:
                progress_callback(100.0, "Finalizing MP4...")

        rc = proc.wait()
        err_thr.join(timeout=2.0)
    except Exception:
        try:
            proc.terminate()
            proc.wait(timeout=2.0)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass
        raise
    finally:
        for pipe_stream in (proc.stdout, proc.stderr):
            if pipe_stream is not None:
                try:
                    pipe_stream.close()
                except Exception:
                    pass

    if rc != 0:
        err = "".join(stderr_chunks).strip()
        raise RuntimeError(f"Compression failed (exit {rc}): {err[-300:]}")

    out_size = os.path.getsize(out_p) if out_p.is_file() else 0
    if progress_callback:
        progress_callback(100.0, "Compression complete!")

    return CompressionResult(
        input_path=str(src_p),
        output_path=str(out_p),
        original_bytes=info.size_bytes,
        compressed_bytes=out_size,
        duration_sec=info.duration_sec,
    )
