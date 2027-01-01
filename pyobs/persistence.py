"""JSON persistence for studio scene collections and settings."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Optional

from pyobs.models import StudioProject


def default_config_dir() -> Path:
    xdg = os.environ.get("XDG_CONFIG_HOME")
    base = Path(xdg) if xdg else Path.home() / ".config"
    path = base / "pyobs-studio"
    path.mkdir(parents=True, exist_ok=True)
    return path


def default_recordings_dir() -> str:
    rec = Path.home() / "Videos" / "PyOBS"
    rec.mkdir(parents=True, exist_ok=True)
    return str(rec)


def default_project_path() -> Path:
    return default_config_dir() / "studio_project.json"


def save_project(project: StudioProject, path: Optional[str | Path] = None) -> Path:
    target = Path(path) if path else default_project_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(project.to_dict(), f, indent=2)
    os.replace(tmp, target)
    return target


def load_project(path: Optional[str | Path] = None) -> StudioProject:
    target = Path(path) if path else default_project_path()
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
            pass
    return StudioProject.create_default(recordings_dir=default_recordings_dir())
