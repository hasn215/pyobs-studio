"""Clips & Screenshots library scanner, lossless FFmpeg trimmer, OS clipboard copy, and system helpers."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import psutil

from pyobs.core.compressor import compress_video, probe_video_info
from pyobs.core.output import _no_window_kwargs, find_ffmpeg


VIDEO_EXTS = (".mp4", ".mkv", ".mov", ".flv", ".webm")
IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".webp")


@dataclass
class MediaItem:
    path: str
    name: str
    category: str       # e.g. "Desktop" or detected game folder name
    size_bytes: int
    mtime: float
    thumb_path: str = ""

    @property
    def size_mb(self) -> float:
        return self.size_bytes / (1024.0 * 1024.0)


def _thumbs_dir(base_dir: str) -> Path:
    p = Path(base_dir) / ".thumbs"
    p.mkdir(parents=True, exist_ok=True)
    return p


def _thumb_cache_path(video_path: str, base_dir: str) -> Optional[Path]:
    import hashlib

    vp = Path(video_path)
    if not vp.is_file():
        return None
    stat = vp.stat()
    tdir = _thumbs_dir(base_dir)
    phash = hashlib.md5(str(vp).encode("utf-8", errors="ignore")).hexdigest()[:8]
    return tdir / f"{vp.stem}_{phash}_{int(stat.st_mtime)}.jpg"


def get_cached_thumbnail(video_path: str, base_dir: str) -> str:
    """Return cached JPEG thumbnail path if already generated, else empty string (no decoding)."""
    thumb = _thumb_cache_path(video_path, base_dir)
    if thumb is not None and thumb.is_file():
        return str(thumb)
    return ""


def ensure_video_thumbnail(video_path: str, base_dir: str) -> str:
    """Extract and cache a crisp 320x180 JPEG thumbnail for a video clip (Windows Unicode-safe)."""
    vp = Path(video_path)
    thumb = _thumb_cache_path(video_path, base_dir)
    if thumb is None:
        return ""
    if thumb.is_file():
        return str(thumb)

    cap = cv2.VideoCapture(str(vp))
    try:
        if not cap.isOpened():
            return ""
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if total > 10:
            cap.set(cv2.CAP_PROP_POS_FRAMES, min(total // 3, 45))
        ok, frame = cap.read()
        if not ok or frame is None:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = cap.read()
        if ok and frame is not None:
            resized = cv2.resize(frame, (320, 180), interpolation=cv2.INTER_AREA)
            ok_enc, buf = cv2.imencode(".jpg", resized, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
            if ok_enc:
                thumb.write_bytes(buf.tobytes())
                return str(thumb)
    finally:
        cap.release()
    return ""


def scan_clips(base_dir: str, category_filter: str = "All", generate_thumbs: bool = True) -> List[MediaItem]:
    """Recursively scan recorded clips sorted newest-first."""
    root = Path(base_dir)
    if not root.is_dir():
        return []
    items: List[MediaItem] = []
    for p in root.rglob("*"):
        if not p.is_file() or p.suffix.lower() not in VIDEO_EXTS:
            continue
        if any(part.startswith(".") for part in p.relative_to(root).parts):
            continue
        rel_parent = p.parent.relative_to(root)
        category = rel_parent.parts[0] if rel_parent.parts else "Desktop"
        if category_filter not in ("All", "All games") and category != category_filter:
            continue
        st = p.stat()
        thumb_path = ensure_video_thumbnail(str(p), base_dir) if generate_thumbs else ""
        items.append(
            MediaItem(
                path=str(p),
                name=p.stem,
                category=category,
                size_bytes=st.st_size,
                mtime=st.st_mtime,
                thumb_path=thumb_path,
            )
        )
    items.sort(key=lambda x: x.mtime, reverse=True)
    return items


def scan_screenshots(base_dir: str, category_filter: str = "All") -> List[MediaItem]:
    """Recursively scan captured screenshots sorted newest-first."""
    root = Path(base_dir)
    if not root.is_dir():
        return []
    items: List[MediaItem] = []
    for p in root.rglob("*"):
        if not p.is_file() or p.suffix.lower() not in IMAGE_EXTS:
            continue
        if any(part.startswith(".") for part in p.relative_to(root).parts):
            continue
        rel_parent = p.parent.relative_to(root)
        category = rel_parent.parts[0] if rel_parent.parts else "Desktop"
        if category_filter not in ("All", "All games") and category != category_filter:
            continue
        st = p.stat()
        items.append(
            MediaItem(
                path=str(p),
                name=p.stem,
                category=category,
                size_bytes=st.st_size,
                mtime=st.st_mtime,
                thumb_path=str(p),
            )
        )
    items.sort(key=lambda x: x.mtime, reverse=True)
    return items


def list_categories(base_dir: str) -> List[str]:
    root = Path(base_dir)
    if not root.is_dir():
        return ["All"]
    cats = set()
    for p in root.rglob("*"):
        if p.is_file() and p.suffix.lower() in VIDEO_EXTS + IMAGE_EXTS:
            if any(part.startswith(".") for part in p.relative_to(root).parts):
                continue
            rel_parent = p.parent.relative_to(root)
            cats.add(rel_parent.parts[0] if rel_parent.parts else "Desktop")
    return ["All"] + sorted(cats)


def trim_video_lossless(
    input_path: str,
    start_sec: float,
    end_sec: float,
    output_path: Optional[str] = None,
) -> str:
    """Losslessly trim a video clip using FFmpeg stream copy (finishes in ~1 second with original quality)."""
    ffmpeg_bin = find_ffmpeg()
    if not ffmpeg_bin:
        raise RuntimeError("FFmpeg not found.")
    src = Path(input_path)
    if not src.is_file():
        raise FileNotFoundError(f"Video not found: {input_path}")

    s = max(0.0, float(start_sec))
    e = max(s + 0.2, float(end_sec))
    dur = e - s

    if output_path:
        dst = Path(output_path)
    else:
        idx = 1
        while True:
            cand = src.with_name(f"{src.stem}_trim{idx}{src.suffix}")
            if not cand.exists():
                dst = cand
                break
            idx += 1

    is_mp4_mov = dst.suffix.lower() in (".mp4", ".mov")
    cmd = [
        ffmpeg_bin,
        "-y",
        "-hide_banner",
        "-loglevel", "error",
        "-ss", f"{s:.3f}",
        "-i", str(src),
        "-t", f"{dur:.3f}",
        "-c", "copy",
        "-avoid_negative_ts", "make_zero",
    ]
    if is_mp4_mov:
        cmd += ["-movflags", "+faststart"]
    cmd.append(str(dst))

    res = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=60,
        **_no_window_kwargs(),
    )
    if res.returncode != 0 or not dst.is_file() or dst.stat().st_size < 1024:
        cmd_fb = [
            ffmpeg_bin,
            "-y",
            "-hide_banner",
            "-loglevel", "error",
            "-ss", f"{s:.3f}",
            "-i", str(src),
            "-t", f"{dur:.3f}",
            "-c:v", "libx264",
            "-preset", "veryfast",
            "-crf", "18",
            "-c:a", "aac",
            "-b:a", "160k",
        ]
        if is_mp4_mov:
            cmd_fb += ["-movflags", "+faststart"]
        cmd_fb.append(str(dst))
        subprocess.run(
            cmd_fb,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=180,
            check=True,
            **_no_window_kwargs(),
        )
    return str(dst)


def prepare_discord_copy(clip_path: str, max_mb: float = 9.5, cancel_event=None) -> Tuple[str, bool]:
    """Return (ready_file_path, was_compressed) ensuring file is under max_mb for Discord paste."""
    p = Path(clip_path)
    if not p.is_file():
        raise FileNotFoundError(f"Clip not found: {clip_path}")
    src_st = p.stat()
    size_mb = src_st.st_size / (1024.0 * 1024.0)
    if size_mb <= max_mb:
        return str(p), False

    cache_dir = p.parent / ".discord_copies"
    cache_dir.mkdir(parents=True, exist_ok=True)
    out = cache_dir / f"{p.stem}_discord{int(round(max_mb))}mb.mp4"
    # Instant cache hit if we already compressed this exact clip to this size!
    if out.is_file() and out.stat().st_mtime >= src_st.st_mtime and out.stat().st_size > 1024:
        if (out.stat().st_size / (1024.0 * 1024.0)) <= max_mb * 1.04:
            return str(out), True

    res = compress_video(str(p), custom_target_mb=max_mb, output_path=str(out), cancel_event=cancel_event)
    return res.output_path, True


def copy_file_to_clipboard(file_path: str) -> bool:
    """Place a local file (video or image) onto the OS clipboard so Ctrl+V pastes it into Discord."""
    try:
        from PyQt6.QtCore import QMimeData, QUrl
        from PyQt6.QtGui import QImage
        from PyQt6.QtWidgets import QApplication

        app = QApplication.instance()
        if app is None:
            return False
        cb = app.clipboard()
        p = Path(file_path).resolve()
        if not p.is_file():
            return False

        mime = QMimeData()
        mime.setUrls([QUrl.fromLocalFile(str(p))])
        if p.suffix.lower() in IMAGE_EXTS:
            img = QImage(str(p))
            if not img.isNull():
                mime.setImageData(img)
        cb.setMimeData(mime)
        return True
    except Exception:
        return False


def detect_foreground_category() -> str:
    """Detect the currently focused game/application name on Windows (fallback: 'Desktop')."""
    if os.name == "nt":
        try:
            import ctypes

            user32 = ctypes.windll.user32
            hwnd = user32.GetForegroundWindow()
            if hwnd:
                pid = ctypes.c_ulong()
                user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
                if pid.value:
                    proc = psutil.Process(pid.value)
                    name = Path(proc.name()).stem
                    skip = {"explorer", "studio-one", "python", "pythonw", "searchhost", "shellexperiencehost"}
                    if name and name.lower() not in skip:
                        return "".join(c for c in name if c.isalnum() or c in (" ", "_", "-")).strip() or "Desktop"
        except Exception:
            pass
    return "Desktop"


def set_start_with_windows(enabled: bool) -> Tuple[bool, str]:
    """Configure Windows autostart registry entry when running on Windows."""
    if os.name != "nt":
        return False, "Auto-start toggle applies on Windows."
    try:
        import winreg  # type: ignore

        key_path = r"Software\Microsoft\Windows\CurrentVersion\Run"
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, key_path, 0, winreg.KEY_SET_VALUE) as key:
            if enabled:
                if getattr(sys, "frozen", False):
                    exe = f'"{sys.executable}"'
                else:
                    pyw = Path(sys.executable).with_name("pythonw.exe")
                    interp = str(pyw) if pyw.is_file() else sys.executable
                    exe = f'"{interp}" "{Path(__file__).resolve().parents[2] / "main.py"}"'
                winreg.SetValueEx(key, "StudioOne", 0, winreg.REG_SZ, exe)
            else:
                try:
                    winreg.DeleteValue(key, "StudioOne")
                except FileNotFoundError:
                    pass
        return True, "Start with Windows updated."
    except Exception as exc:
        return False, f"Could not update Windows startup: {exc}"


def optimize_performance(set_high_priority: bool = True, close_competing: bool = False) -> str:
    """Boost process priority and optionally close heavy competing recorders (OBS, Medal, Overwolf)."""
    notes: List[str] = []
    if set_high_priority:
        try:
            me = psutil.Process(os.getpid())
            if os.name == "nt":
                me.nice(psutil.ABOVE_NORMAL_PRIORITY_CLASS)
            else:
                me.nice(-2)
            notes.append("Raised studio priority")
        except Exception:
            notes.append("Priority unchanged (standard permissions)")

    if close_competing:
        targets = {"obs64.exe", "obs32.exe", "medal.exe", "medalencoder.exe", "overwolf.exe", "outplayed.exe"}
        closed = []
        for proc in psutil.process_iter(["name"]):
            try:
                pname = (proc.info.get("name") or "").lower()
                if pname in targets:
                    proc.terminate()
                    closed.append(proc.info["name"])
            except Exception:
                pass
        if closed:
            notes.append(f"Closed competing apps: {', '.join(closed)}")
        else:
            notes.append("No competing recorders running")
    return "  •  ".join(notes) or "Optimized!"


def _parse_semver(ver: str) -> Tuple[int, ...]:
    import re

    nums = [int(m) for m in re.findall(r"\d+", ver.split("-", 1)[0])]
    return tuple(nums) if nums else (0,)


def check_github_updates(repo: str = "hasn215/studio-one", current_version: str = "3.0.0") -> Tuple[bool, str, str]:
    """Check GitHub Releases for a newer version. Returns (has_update, latest_tag, release_url)."""
    url = f"https://api.github.com/repos/{repo}/releases/latest"
    req = urllib.request.Request(url, headers={"User-Agent": "StudioOne-Updater"})
    try:
        with urllib.request.urlopen(req, timeout=6) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        tag = str(data.get("tag_name", "")).lstrip("v")
        html_url = str(data.get("html_url", f"https://github.com/{repo}/releases"))
        return (_parse_semver(tag) > _parse_semver(current_version)), f"v{tag}" if tag else current_version, html_url
    except Exception as exc:
        return False, f"Offline ({exc.__class__.__name__})", f"https://github.com/{repo}/releases"


# ---------------------------------------------------------------------------
# Auto-Clip Highlights: Audio-Spike Detection, 9:16 Shorts Export & Game Detection
# ---------------------------------------------------------------------------
_KNOWN_GAME_SUBSTRINGS = (
    "valorant", "fortnite", "minecraft", "javaw", "cs2", "csgo", "r5apex",
    "cod", "warzone", "league", "overwatch", "rocketleague", "gta5", "gtav",
    "eldenring", "robloxplayerbeta", "dota2", "pubg", "rainbowsix", "destiny2",
    "cyberpunk2077", "bg3", "palworld", "helldivers", "marvel", "deadlock",
    "among us", "terraria", "rustclient", "escapefromtarkov", "bf2042",
)


def is_known_game_name(proc_name: str) -> bool:
    low = (proc_name or "").strip().lower()
    if not low:
        return False
    return any(g in low for g in _KNOWN_GAME_SUBSTRINGS)


def detect_active_game() -> Optional[str]:
    """Return active game name if a known game is currently focused (or running foreground on Windows)."""
    fg = detect_foreground_category()
    if fg and fg != "Desktop" and is_known_game_name(fg):
        return fg
    if psutil is not None:
        try:
            for p in psutil.process_iter(["name"]):
                nm = str(p.info.get("name") or "")
                if is_known_game_name(nm):
                    return Path(nm).stem
        except Exception:
            pass
    return None


def detect_audio_spikes(
    video_path: str,
    max_spikes: int = 8,
    min_gap_sec: float = 2.0,
) -> List[float]:
    """Scan a clip's audio track with FFmpeg (8 kHz mono) and return timestamps (seconds) of loud hype/clutch moments."""
    import numpy as np
    from pyobs.core.output import _no_window_kwargs, find_ffmpeg

    if not video_path or not os.path.isfile(video_path):
        return []
    ffmpeg_bin = find_ffmpeg()
    if not ffmpeg_bin:
        return []
    try:
        proc = subprocess.run(
            [
                ffmpeg_bin,
                "-v", "error",
                "-i", video_path,
                "-vn",
                "-ac", "1",
                "-ar", "8000",
                "-f", "f32le",
                "pipe:1",
            ],
            capture_output=True,
            timeout=20,
            **_no_window_kwargs(),
        )
        if proc.returncode != 0 or not proc.stdout:
            return []
        pcm = np.frombuffer(proc.stdout, dtype=np.float32)
        win = 2000  # 0.25s windows at 8 kHz
        n_win = len(pcm) // win
        if n_win < 3:
            return []
        frames = pcm[: n_win * win].reshape(n_win, win)
        rms = np.sqrt(np.mean(frames * frames, axis=1))
        med = float(np.median(rms))
        std = float(np.std(rms))
        peak = float(np.max(rms))
        if peak < 0.015:
            return []
        # Adaptive spike threshold: clearly louder than median ambient audio
        thresh = max(med * 1.9, med + 1.35 * std, peak * 0.45)
        order = np.argsort(rms)[::-1]
        chosen: List[float] = []
        for idx in order:
            val = float(rms[idx])
            if val < thresh:
                break
            ts = round(float(idx) * 0.25 + 0.125, 2)
            if all(abs(ts - prev) >= min_gap_sec for prev in chosen):
                chosen.append(ts)
                if len(chosen) >= max_spikes:
                    break
        chosen.sort()
        return chosen
    except Exception:
        return []


def export_vertical_clip(
    input_path: str,
    start_sec: float,
    end_sec: float,
    out_path: Optional[str] = None,
    style: str = "blur_fill",
    width: int = 1080,
    height: int = 1920,
) -> str:
    """Export a trimmed clip as 9:16 TikTok / YouTube Shorts / Reels vertical MP4.

    style:
      - 'blur_fill': zoomed blurred background + crisp centered gameplay
      - 'crop_center': clean fullscreen center vertical crop
    """
    from pyobs.core.output import _no_window_kwargs, find_ffmpeg

    ffmpeg_bin = find_ffmpeg()
    if not ffmpeg_bin:
        raise RuntimeError("FFmpeg not found.")
    if not os.path.isfile(input_path):
        raise FileNotFoundError(input_path)

    src = Path(input_path)
    start_sec = max(0.0, float(start_sec))
    dur = max(0.2, float(end_sec) - start_sec)

    if out_path is None:
        base = src.with_name(f"{src.stem}_shorts_9x16.mp4")
        cand = base
        idx = 2
        while cand.exists():
            cand = src.with_name(f"{src.stem}_shorts_9x16_{idx}.mp4")
            idx += 1
        out_path = str(cand)

    w = max(360, int(width) - (int(width) % 2))
    h = max(640, int(height) - (int(height) % 2))

    if style == "crop_center":
        vf = f"scale={w}:{h}:force_original_aspect_ratio=increase,crop={w}:{h},setsar=1"
        filter_args = ["-vf", vf]
    else:
        fc = (
            f"[0:v]split=2[bg][fg];"
            f"[bg]scale={w}:{h}:force_original_aspect_ratio=increase,crop={w}:{h},boxblur=24:4[bgb];"
            f"[fg]scale={w}:-2:flags=lanczos[fgs];"
            f"[bgb][fgs]overlay=(W-w)/2:(H-h)/2,setsar=1[vout]"
        )
        filter_args = ["-filter_complex", fc, "-map", "[vout]", "-map", "0:a:0?"]

    cmd = [
        ffmpeg_bin, "-y", "-v", "error",
        "-ss", f"{start_sec:.3f}",
        "-i", str(src),
        "-t", f"{dur:.3f}",
        *filter_args,
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "160k",
        "-movflags", "+faststart",
        out_path,
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=180, **_no_window_kwargs())
    if res.returncode != 0 or not os.path.isfile(out_path):
        raise RuntimeError(res.stderr.strip() or "Vertical 9:16 export failed")
    return out_path
