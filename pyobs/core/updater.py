"""In-app GitHub Releases Auto-Updater for Studio One.

Checks `https://api.github.com/repos/hasn215/studio-one/releases/latest`, compares semantic
versions, downloads the right platform package with live progress & SHA-256 integrity check,
and launches the Windows 1-click Inno Setup updater (or opens the downloaded macOS/Linux bundle).
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import subprocess
import sys
import tempfile
import threading
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

GITHUB_REPO = "hasn215/studio-one"
RELEASES_API_URL = f"https://api.github.com/repos/{GITHUB_REPO}/releases/latest"
RELEASES_WEB_URL = f"https://github.com/{GITHUB_REPO}/releases/latest"


@dataclass
class ReleaseInfo:
    version: str
    tag_name: str
    title: str
    notes: str
    html_url: str
    asset_name: str = ""
    download_url: str = ""
    asset_size: int = 0
    asset_sha256: str = ""


def parse_version(version_str: str) -> Tuple[int, ...]:
    """Parse version string like 'v3.5.0' or '3.10.2-beta' into comparable integer tuple."""
    nums = [int(x) for x in re.findall(r"\d+", str(version_str or ""))]
    return tuple(nums[:4]) if nums else (0, 0, 0)


def is_newer_version(latest: str, current: str) -> bool:
    """Return True strictly when `latest` is a higher semantic version than `current`."""
    a = list(parse_version(latest))
    b = list(parse_version(current))
    n = max(len(a), len(b))
    a.extend([0] * (n - len(a)))
    b.extend([0] * (n - len(b)))
    return tuple(a) > tuple(b)


def select_platform_asset(assets: List[Dict[str, Any]], sys_name: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """Select the best downloadable release asset for the current operating system."""
    plat = (sys_name or platform.system()).lower()
    by_name = [(str(a.get("name", "")), a) for a in assets if a.get("browser_download_url")]

    if plat == "windows":
        for name, asset in by_name:
            if name.lower().endswith("setup.exe"):
                return asset
        for name, asset in by_name:
            if "windows" in name.lower() and name.lower().endswith(".zip"):
                return asset
    elif plat == "darwin":
        for name, asset in by_name:
            if "macos" in name.lower() and name.lower().endswith(".zip"):
                return asset
    else:
        for name, asset in by_name:
            if "linux" in name.lower() and (name.lower().endswith(".tar.gz") or name.lower().endswith(".appimage")):
                return asset

    return by_name[0][1] if by_name else None


def check_for_updates(
    current_version: str,
    api_url: str = RELEASES_API_URL,
    timeout: float = 8.0,
) -> Tuple[Optional[ReleaseInfo], str]:
    """Query GitHub Releases for a newer Studio One version.

    Returns (ReleaseInfo_if_update_available_else_None, status_message).
    """
    headers = {
        "User-Agent": f"Studio-One/{current_version} (+https://github.com/{GITHUB_REPO})",
        "Accept": "application/vnd.github+json",
    }
    try:
        req = urllib.request.Request(api_url, headers=headers)
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8", errors="replace"))
    except Exception as exc:
        return None, f"Could not check GitHub for updates: {exc}"

    tag = str(data.get("tag_name") or "").strip()
    if not tag:
        return None, "No published releases found on GitHub yet."

    clean_ver = tag.lstrip("vV")
    if not is_newer_version(clean_ver, current_version):
        return None, f"You're up to date! Studio One v{current_version} is the latest version."

    assets = data.get("assets") or []
    picked = select_platform_asset(assets)
    sha256 = ""
    if picked:
        digest = str(picked.get("digest") or "")
        if digest.lower().startswith("sha256:"):
            sha256 = digest.split(":", 1)[1].strip().lower()

    info = ReleaseInfo(
        version=clean_ver,
        tag_name=tag,
        title=str(data.get("name") or f"Studio One {tag}"),
        notes=str(data.get("body") or "Bug fixes and improvements."),
        html_url=str(data.get("html_url") or RELEASES_WEB_URL),
        asset_name=str(picked.get("name", "")) if picked else "",
        download_url=str(picked.get("browser_download_url", "")) if picked else "",
        asset_size=int(picked.get("size", 0)) if picked else 0,
        asset_sha256=sha256,
    )
    return info, f"Update available: {info.title}"


def download_update(
    release: ReleaseInfo,
    dest_dir: Optional[str] = None,
    progress_cb: Optional[Callable[[int, int], None]] = None,
    cancel_event: Optional[threading.Event] = None,
    timeout: float = 30.0,
) -> Path:
    """Stream a release installer/archive to disk with progress reporting and optional SHA-256 verification."""
    if not release.download_url:
        raise RuntimeError("No downloadable asset URL for this platform.")

    target_dir = Path(dest_dir) if dest_dir else (Path(tempfile.gettempdir()) / "studio-one-updates")
    target_dir.mkdir(parents=True, exist_ok=True)
    fname = os.path.basename(release.asset_name) or f"Studio-One-{release.version}.bin"
    out_path = target_dir / fname
    part_path = target_dir / f"{fname}.part"

    headers = {"User-Agent": f"Studio-One-Updater/{release.version}"}
    req = urllib.request.Request(release.download_url, headers=headers)
    hasher = hashlib.sha256()
    downloaded = 0

    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            total = int(resp.headers.get("Content-Length") or release.asset_size or 0)
            with open(part_path, "wb") as fh:
                while True:
                    if cancel_event is not None and cancel_event.is_set():
                        raise InterruptedError("Update download cancelled")
                    chunk = resp.read(65536)
                    if not chunk:
                        break
                    fh.write(chunk)
                    hasher.update(chunk)
                    downloaded += len(chunk)
                    if progress_cb is not None:
                        progress_cb(downloaded, total)
        if release.asset_sha256:
            got = hasher.hexdigest().lower()
            if got != release.asset_sha256.lower():
                raise RuntimeError(f"Download integrity check failed (SHA-256 mismatch: {got[:12]} != {release.asset_sha256[:12]})")
        part_path.replace(out_path)
        return out_path
    except Exception:
        part_path.unlink(missing_ok=True)
        raise


def launch_downloaded_update(installer_path: Path) -> Tuple[bool, str, bool]:
    """Launch the downloaded installer or open the downloaded package folder.

    Returns (ok, status_message, should_close_app).
    """
    p = Path(installer_path)
    if not p.is_file():
        return False, f"Downloaded update file not found: {p}", False

    sys_name = platform.system().lower()
    try:
        if sys_name == "windows" and p.suffix.lower() == ".exe":
            # Inno Setup upgrades Studio One cleanly in-place and relaunches automatically
            subprocess.Popen(
                [str(p), "/CLOSEAPPLICATIONS", "/RESTARTAPPLICATIONS"],
                close_fds=True,
            )
            return True, "Launching Studio One installer — app will close to finish updating...", True
        if sys_name == "darwin":
            subprocess.Popen(["open", "-R", str(p)])
            return True, f"Update downloaded to {p}. Extract and replace Studio-One.app to finish.", False
        if sys_name == "windows":
            subprocess.Popen(["explorer", "/select,", str(p)])
            return True, f"Update downloaded to {p}. Extract to finish updating.", False
        subprocess.Popen(["xdg-open", str(p.parent)])
        return True, f"Update downloaded to {p}. Extract the archive to finish updating.", False
    except Exception as exc:
        return False, f"Update downloaded to {p}, but could not auto-launch: {exc}", False
