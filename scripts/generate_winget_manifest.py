"""Generate WinGet 1.6 package manifests for Studio One (Hasn215.StudioOne).

Usage:
  python scripts/generate_winget_manifest.py --version 3.1.0 --sha256 <HEX_SHA256>
  python scripts/generate_winget_manifest.py --version 3.1.0 --from-release
"""

from __future__ import annotations

import argparse
import hashlib
import urllib.request
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MANIFEST_SCHEMA = "1.6.0"
PACKAGE_ID = "Hasn215.StudioOne"
REPO = "hasn215/studio-one"


def _compute_remote_sha256(url: str) -> str:
    h = hashlib.sha256()
    with urllib.request.urlopen(url, timeout=120) as resp:
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest().upper()


def generate_manifests(version: str, sha256: str, out_dir: Path | None = None) -> Path:
    version = version.lstrip("v")
    tag = f"v{version}"
    installer_url = f"https://github.com/{REPO}/releases/download/{tag}/Studio-One-Setup.exe"
    target = out_dir or (ROOT / "packaging" / "winget" / "manifests" / "h" / "Hasn215" / "StudioOne" / version)
    target.mkdir(parents=True, exist_ok=True)

    version_yaml = f"""# yaml-language-server: $schema=https://aka.ms/winget-manifest.version.{MANIFEST_SCHEMA}.schema.json

PackageIdentifier: {PACKAGE_ID}
PackageVersion: {version}
DefaultLocale: en-US
ManifestType: version
ManifestVersion: {MANIFEST_SCHEMA}
"""

    installer_yaml = f"""# yaml-language-server: $schema=https://aka.ms/winget-manifest.installer.{MANIFEST_SCHEMA}.schema.json

PackageIdentifier: {PACKAGE_ID}
PackageVersion: {version}
InstallerLocale: en-US
InstallerType: inno
Scope: user
InstallModes:
  - interactive
  - silent
  - silentWithProgress
UpgradeBehavior: install
ReleaseDate: {date.today().isoformat()}
Installers:
  - Architecture: x64
    InstallerUrl: {installer_url}
    InstallerSha256: {sha256.upper()}
ManifestType: installer
ManifestVersion: {MANIFEST_SCHEMA}
"""

    locale_yaml = f"""# yaml-language-server: $schema=https://aka.ms/winget-manifest.defaultLocale.{MANIFEST_SCHEMA}.schema.json

PackageIdentifier: {PACKAGE_ID}
PackageVersion: {version}
PackageLocale: en-US
Publisher: hasn215
PublisherUrl: https://github.com/hasn215
PublisherSupportUrl: https://github.com/{REPO}/issues
PackageName: Studio One
PackageUrl: https://github.com/{REPO}
License: MIT
LicenseUrl: https://github.com/{REPO}
ShortDescription: Calm, user-friendly game recorder, lossless clips trimmer, 12-voice changer, Discord compressor, and live broadcaster.
Description: |-
  Studio One is a free, open-source desktop studio designed as an effortless alternative to OBS and Medal.
  Features sharp 1080p60/4K desktop & game recording, Instant Replay buffer, a visual Clips Gallery with
  1-second lossless FFmpeg trimming, 1-click Copy for Discord (< 10 MB auto-compress to clipboard),
  a real-time 12-voice changer & 8-pad soundboard, and Multi-RTMP live streaming.
Moniker: studio-one
Tags:
  - screen-recorder
  - obs-alternative
  - clipping
  - game-recorder
  - voice-changer
  - discord
  - streaming
  - video-trimmer
ReleaseNotesUrl: https://github.com/{REPO}/releases/tag/{tag}
ManifestType: defaultLocale
ManifestVersion: {MANIFEST_SCHEMA}
"""

    (target / f"{PACKAGE_ID}.yaml").write_text(version_yaml, encoding="utf-8")
    (target / f"{PACKAGE_ID}.installer.yaml").write_text(installer_yaml, encoding="utf-8")
    (target / f"{PACKAGE_ID}.locale.en-US.yaml").write_text(locale_yaml, encoding="utf-8")
    return target


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate WinGet manifests for Studio One.")
    parser.add_argument("--version", required=True, help="Release version, e.g. 3.1.0")
    parser.add_argument("--sha256", default="", help="Installer SHA256 hex digest")
    parser.add_argument("--from-release", action="store_true", help="Download release installer to compute SHA256")
    args = parser.parse_args()

    sha = args.sha256.strip()
    if args.from_release and not sha:
        tag = f"v{args.version.lstrip('v')}"
        url = f"https://github.com/{REPO}/releases/download/{tag}/Studio-One-Setup.exe"
        print(f"Downloading {url} to compute SHA256...")
        sha = _compute_remote_sha256(url)
        print(f"SHA256: {sha}")
    if not sha:
        raise SystemExit("Provide --sha256 or --from-release")

    out = generate_manifests(args.version, sha)
    print(f"Wrote WinGet manifests to: {out}")


if __name__ == "__main__":
    main()
