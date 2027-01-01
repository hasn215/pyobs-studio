"""Cross-platform PyInstaller builder for PyOBS Studio (bundles FFmpeg + PortAudio)."""

from __future__ import annotations

import os
import platform
import shutil
import stat
import subprocess
import sys
import zipfile
import tarfile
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
    """Copy ffmpeg to a clean staging path with canonical filename (ffmpeg or ffmpeg.exe)."""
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


def build() -> Path:
    ffmpeg_bin = _stage_ffmpeg()
    sep = ";" if os.name == "nt" else ":"

    import importlib.util

    cmd = [
        sys.executable,
        "-m",
        "PyInstaller",
        "--noconfirm",
        "--clean",
        "--windowed",
        "--onedir",
        "--name",
        "PyOBS-Studio",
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
        "--collect-data",
        "PyQt6",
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
        archive = RELEASE_DIR / "PyOBS-Studio-Windows.zip"
        src_dir = DIST_DIR / "PyOBS-Studio"
        _zip_directory(src_dir, archive, root_folder="PyOBS-Studio")
        print(f"Created Windows archive: {archive}")
        return archive

    if sys_name == "darwin":
        archive = RELEASE_DIR / f"PyOBS-Studio-macOS-{arch}.zip"
        app_bundle = DIST_DIR / "PyOBS-Studio.app"
        # Use ditto on macOS to preserve .app symlinks & permissions cleanly
        subprocess.run(
            ["ditto", "-c", "-k", "--sequesterRsrc", "--keepParent", str(app_bundle), str(archive)],
            check=True,
        )
        print(f"Created macOS archive: {archive}")
        return archive

    archive = RELEASE_DIR / f"PyOBS-Studio-Linux-{arch}.tar.gz"
    src_dir = DIST_DIR / "PyOBS-Studio"
    with tarfile.open(archive, "w:gz") as tf:
        tf.add(src_dir, arcname="PyOBS-Studio")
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
