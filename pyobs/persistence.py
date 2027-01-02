"""JSON persistence for studio scene collections and settings."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
import time
from pathlib import Path
from typing import Optional

from pyobs.models import StudioProject


def default_config_dir() -> Path:
    xdg = os.environ.get("XDG_CONFIG_HOME")
    base = Path(xdg) if xdg else Path.home() / ".config"
    path = base / "studio-one"
    path.mkdir(parents=True, exist_ok=True)
    return path


def default_recordings_dir() -> str:
    rec = Path.home() / "Videos" / "Studio One"
    try:
        rec.mkdir(parents=True, exist_ok=True)
    except OSError:
        rec = Path.home() / "StudioOne"
        rec.mkdir(parents=True, exist_ok=True)
    return str(rec)


def default_project_path() -> Path:
    return default_config_dir() / "studio_project.json"


def save_project(project: StudioProject, path: Optional[str | Path] = None) -> Path:
    target = Path(path) if path else default_project_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(target.parent), suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(project.to_dict(), f, indent=2)
            f.flush()
            try:
                os.fsync(f.fileno())
            except OSError:
                pass
        # Retry atomic replace briefly on Windows (Defender/OneDrive can lock target momentarily)
        for attempt in range(4):
            try:
                os.replace(tmp_path, target)
                break
            except PermissionError:
                if attempt == 3:
                    raise
                time.sleep(0.05 * (attempt + 1))
    except Exception:
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except OSError:
            pass
        raise
    return target


def load_project(path: Optional[str | Path] = None) -> StudioProject:
    target = Path(path) if path else default_project_path()
    if path is None and not target.is_file():
        # Seamless one-time migration from legacy ~/.config/pyobs-studio/studio_project.json
        xdg = os.environ.get("XDG_CONFIG_HOME")
        base = Path(xdg) if xdg else Path.home() / ".config"
        legacy = base / "pyobs-studio" / "studio_project.json"
        if legacy.is_file():
            try:
                shutil.copy2(legacy, target)
            except Exception:
                target = legacy
    if target.is_file():
        try:
            with open(target, "r", encoding="utf-8") as f:
                data = json.load(f)
            proj = StudioProject.from_dict(data)
            if not proj.recording.output_dir:
                proj.recording.output_dir = default_recordings_dir()
            if proj.scenes:
                return proj
        except Exception:
            try:
                backup = target.with_name(f"{target.name}.corrupt.{int(time.time())}")
                shutil.copy2(target, backup)
            except Exception:
                pass
    return StudioProject.create_default(recordings_dir=default_recordings_dir())
