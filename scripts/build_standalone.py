"""Cross-platform PyInstaller builder for Studio One (bundles FFmpeg, PortAudio, 30 real sounds, Chromium, and Face Cascade)."""

from __future__ import annotations

import importlib.util
import os
import platform
import shutil
import stat
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BUILD_DIR = ROOT / "build"
DIST_DIR = ROOT / "dist"
RELEASE_DIR = ROOT / "release"


def _resolve_ffmpeg() -> Path:
    """Locate a static ffmpeg binary via imageio-ffmpeg or system PATH."""
    try:
        import imageio_ffmpeg  # type: ignore

        src = Path(imageio_ffmpeg.get_ffmpeg_exe())
        if src.is_file():
            return src
    except Exception:
        pass

    found = shutil.which("ffmpeg")
    if found:
        return Path(found)
    raise RuntimeError("Could not find ffmpeg. Install imageio-ffmpeg or ffmpeg on PATH.")


def _stage_ffmpeg() -> Path:
    src = _resolve_ffmpeg()
    staging = BUILD_DIR / "ffmpeg_bin"
    staging.mkdir(parents=True, exist_ok=True)
    exe_name = "ffmpeg.exe" if os.name == "nt" else "ffmpeg"
    dst = staging / exe_name
    shutil.copy2(src, dst)
    if os.name != "nt":
        dst.chmod(dst.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    print(f"Bundling FFmpeg from: {src} -> {dst}")
    return dst


def _resolve_haar_cascade() -> Path | None:
    try:
        import cv2

        xml = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
        if xml.is_file():
            return xml
    except Exception:
        pass
    return None


def build() -> Path:
    ffmpeg_bin = _stage_ffmpeg()
    haar_xml = _resolve_haar_cascade()
    sep = ";" if os.name == "nt" else ":"

    # Note: Do NOT pass --collect-data PyQt6; PyInstaller's built-in PyQt6 hook handles
    # required plugins/frameworks cleanly and avoids macOS .framework symlink collisions.
    cmd = [
        sys.executable,
        "-m",
        "PyInstaller",
        "--noconfirm",
        "--clean",
        "--windowed",
        "--onedir",
        "--name",
        "Studio-One",
        "--add-binary",
        f"{ffmpeg_bin}{sep}bin",
        "--hidden-import",
        "PyQt6.QtCore",
        "--hidden-import",
        "PyQt6.QtGui",
        "--hidden-import",
        "PyQt6.QtWidgets",
        "--hidden-import",
        "cv2",
        "--hidden-import",
        "mss",
        "--hidden-import",
        "sounddevice",
        "--hidden-import",
        "psutil",
    ]

    if haar_xml is not None:
        cmd += ["--add-data", f"{haar_xml}{sep}cv2/data"]

    icon_png = ROOT / "assets" / "studio_one.png"
    icon_ico = ROOT / "assets" / "studio_one.ico"
    icon_icns = ROOT / "assets" / "studio_one.icns"
    sounds_dir = ROOT / "assets" / "sounds"
    if icon_png.is_file():
        cmd += ["--add-data", f"{icon_png}{sep}assets"]
    if sounds_dir.is_dir():
        cmd += ["--add-data", f"{sounds_dir}{sep}assets/sounds"]
    if platform.system().lower() == "windows" and icon_ico.is_file():
        cmd += ["--icon", str(icon_ico)]
    elif platform.system().lower() == "darwin" and icon_icns.is_file():
        cmd += ["--icon", str(icon_icns)]

    if importlib.util.find_spec("PyQt6.QtWebEngineWidgets") is not None:
        cmd += [
            "--hidden-import", "PyQt6.QtWebEngineWidgets",
            "--hidden-import", "PyQt6.QtWebEngineCore",
            "--hidden-import", "PyQt6.QtNetwork",
            "--hidden-import", "PyQt6.QtWebChannel",
        ]

    if importlib.util.find_spec("pyvirtualcam") is not None:
        cmd += ["--hidden-import", "pyvirtualcam"]

    if platform.system().lower() == "windows" and importlib.util.find_spec("bettercam") is not None:
        cmd += [
            "--hidden-import", "bettercam",
            "--hidden-import", "comtypes",
            "--collect-submodules", "bettercam",
        ]

    if platform.system().lower() == "windows" and importlib.util.find_spec("pycaw") is not None:
        cmd += [
            "--hidden-import", "pycaw",
            "--collect-submodules", "pycaw",
        ]

    if importlib.util.find_spec("_sounddevice_data") is not None:
        cmd += ["--collect-binaries", "_sounddevice_data"]

    cmd.append(str(ROOT / "main.py"))

    print("Running PyInstaller:", " ".join(cmd))
    subprocess.run(cmd, cwd=ROOT, check=True)

    RELEASE_DIR.mkdir(parents=True, exist_ok=True)
    sys_name = platform.system().lower()
    arch = platform.machine().lower()

    if sys_name == "windows":
        archive = RELEASE_DIR / "Studio-One-Windows.zip"
        src_dir = DIST_DIR / "Studio-One"
        _zip_directory(src_dir, archive, root_folder="Studio-One")
        print(f"Created Windows archive: {archive}")
        return archive

    if sys_name == "darwin":
        archive = RELEASE_DIR / f"Studio-One-macOS-{arch}.zip"
        app_bundle = DIST_DIR / "Studio-One.app"
        subprocess.run(
            ["ditto", "-c", "-k", "--sequesterRsrc", "--keepParent", str(app_bundle), str(archive)],
            check=True,
        )
        print(f"Created macOS archive: {archive}")
        return archive

    archive = RELEASE_DIR / f"Studio-One-Linux-{arch}.tar.gz"
    src_dir = DIST_DIR / "Studio-One"
    with tarfile.open(archive, "w:gz") as tf:
        tf.add(src_dir, arcname="Studio-One")
    print(f"Created Linux archive: {archive}")
    return archive


def _zip_directory(folder: Path, out_zip: Path, root_folder: str) -> None:
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for path in sorted(folder.rglob("*")):
            if path.is_file():
                rel = Path(root_folder) / path.relative_to(folder)
                zf.write(path, rel.as_posix())


if __name__ == "__main__":
    build()
