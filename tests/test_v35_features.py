"""Comprehensive tests for Studio One v3.5.0:
- 30 real recorded soundboard clips & legacy 8-pad project auto-upgrade
- 26-voice formant-tuned Voice Changer (Woman, Man, Anime, Narrator, Gigachad, Xbox Mic, etc.) + real voice preview
- Virtual Camera Output non-blocking RGB sender thread
- Per-App Audio enumeration & AudioChannelConfigDialog UI
- In-app GitHub Auto-Updater version comparison, asset selection, SHA-256 download verification, and UpdateDialog
- Studio One branding & persistence paths
"""

from __future__ import annotations

import hashlib
import http.server
import json
import os
import socketserver
import threading
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from PyQt6.QtWidgets import QApplication

from pyobs.core.app_audio import list_audio_applications
from pyobs.core.audio import AudioMixer
from pyobs.core.soundboard import (
    BUILTIN_SOUND_CATALOG,
    resolve_sound_asset,
    resolve_voice_preview_asset,
    synthesize_builtin_sfx,
)
from pyobs.core.updater import (
    ReleaseInfo,
    check_for_updates,
    download_update,
    is_newer_version,
    select_platform_asset,
)
from pyobs.core.virtual_cam import VirtualCameraOutput
from pyobs.core.voice_changer import (
    VOICE_PRESETS,
    VOICE_PRESET_MAP,
    VoiceChangerProcessor,
    synthesize_voice_preview_clip,
)
from pyobs.models import (
    AudioChannelConfig,
    SoundPadConfig,
    StudioProject,
    VoiceChangerConfig,
    default_soundboard_pads,
)
from pyobs.persistence import default_config_dir, default_recordings_dir
from pyobs.ui.audio_mixer_widget import AudioChannelConfigDialog
from pyobs.ui.dialogs import UpdateDialog
from pyobs.ui.main_window import MainWindow


def test_30_real_soundboard_clips_bundled_and_legacy_auto_upgrade():
    assert len(BUILTIN_SOUND_CATALOG) == 30
    pads = default_soundboard_pads()
    assert len(pads) == 30

    # Every one of the 30 sounds must resolve to a real bundled .ogg file on disk
    for pad in pads:
        asset = resolve_sound_asset(pad.builtin_sfx)
        assert asset is not None and os.path.isfile(asset), f"Missing real audio asset for {pad.builtin_sfx}"
        assert os.path.getsize(asset) > 2000

    # Legacy 8-pad saved project auto-upgrades seamlessly to the 30 real sounds
    legacy_data = {
        "collection_name": "Old Project",
        "scenes": [],
        "soundboard": [
            {"name": "Airhorn", "builtin_sfx": "airhorn", "file_path": ""},
            {"name": "Applause", "builtin_sfx": "applause", "file_path": ""},
            {"name": "Ding!", "builtin_sfx": "ding", "file_path": ""},
        ],
    }
    upgraded = StudioProject.from_dict(legacy_data)
    assert len(upgraded.soundboard) == 30
    assert upgraded.soundboard[0].builtin_sfx == "airhorn"

    # Real voice preview sample exists
    vsample = resolve_voice_preview_asset()
    assert vsample is not None and os.path.isfile(vsample)


def test_26_voice_changer_presets_including_woman_and_man():
    assert len(VOICE_PRESETS) >= 24
    for required in ("woman", "man", "anime_girl", "narrator", "gigachad", "xbox_mic", "whisper_asmr", "dark_lord"):
        assert required in VOICE_PRESET_MAP

    sr = 48000
    t = np.linspace(0, 0.25, sr // 4, dtype=np.float32)
    dry = np.stack([0.35 * np.sin(2 * np.pi * 165.0 * t)] * 2, axis=1)

    for pid, _, _, _, _ in VOICE_PRESETS:
        proc = VoiceChangerProcessor(sr)
        cfg = VoiceChangerConfig(enabled=(pid != "normal"), preset=pid, mix=1.0)
        out = proc.process(dry, cfg)
        assert out.shape == dry.shape
        assert np.all(np.isfinite(out))
        assert float(np.max(np.abs(out))) <= 1.001

    # Auditioning Woman & Man on the real bundled human voice sample produces valid audio
    woman_clip = synthesize_voice_preview_clip("woman", sample_rate=sr)
    man_clip = synthesize_voice_preview_clip("man", sample_rate=sr)
    assert woman_clip.ndim == 2 and woman_clip.shape[1] == 2
    assert man_clip.ndim == 2 and man_clip.shape[1] == 2
    assert float(np.max(np.abs(woman_clip))) > 0.05
    assert float(np.max(np.abs(man_clip))) > 0.05
    assert not np.allclose(woman_clip[:4096], man_clip[:4096])


def test_virtual_camera_output_sends_rgb_frames_non_blocking():
    sent_frames = []

    class _FakeVCam:
        device = "Studio One Test Cam"

        def __init__(self, width, height, fps):
            self.width = width
            self.height = height
            self.fps = fps
            self.closed = False

        def send(self, rgb):
            sent_frames.append(rgb.copy())

        def sleep_until_next_frame(self):
            time.sleep(0.005)

        def close(self):
            self.closed = True

    vcam = VirtualCameraOutput(cam_factory=lambda width, height, fps: _FakeVCam(width, height, fps))
    ok, msg = vcam.start(width=640, height=360, fps=30)
    assert ok is True and "Studio One Test Cam" in msg
    assert vcam.is_running is True

    # Feed a BGR frame (pure blue in BGR -> pure blue in RGB at index 2)
    bgr = np.zeros((720, 1280, 3), dtype=np.uint8)
    bgr[:, :, 0] = 250  # B=250, G=0, R=0
    vcam.push_frame(bgr)

    deadline = time.perf_counter() + 2.0
    while time.perf_counter() < deadline and not sent_frames:
        time.sleep(0.01)

    vcam.stop()
    assert vcam.is_running is False
    assert len(sent_frames) >= 1
    rgb = sent_frames[0]
    assert rgb.shape == (360, 640, 3)
    assert int(rgb[10, 10, 2]) > 240 and int(rgb[10, 10, 0]) < 10


def test_per_app_audio_discovery_and_dialog_ui():
    app = QApplication.instance() or QApplication(["studio-one-test"])
    apps = list_audio_applications()
    assert isinstance(apps, list)

    dlg = AudioChannelConfigDialog(default_type="app_audio")
    assert dlg.type_combo.currentData() == "app_audio"
    assert dlg.app_combo.isEnabled() is True
    assert dlg.device_combo.isEnabled() is False
    dlg.app_combo.setEditText("VALORANT.exe")
    cfg = dlg.apply_to(AudioChannelConfig())
    assert cfg.channel_type == "app_audio"
    assert cfg.app_process_name == "VALORANT.exe"
    assert "VALORANT.exe" in cfg.name
    dlg.close()

    # AudioMixer handles app_audio cleanly even on non-Windows without crashing
    mixer = AudioMixer([cfg], sample_rate=48000, num_channels=2)
    blk, _ = mixer.mix_block(1024)
    assert blk.shape == (1024, 2)
    mixer.stop()
    app.processEvents()


def test_in_app_updater_version_check_download_sha256_and_ui(tmp_path: Path):
    app = QApplication.instance() or QApplication(["studio-one-test"])

    assert is_newer_version("3.5.0", "3.4.0") is True
    assert is_newer_version("3.10.0", "3.9.9") is True
    assert is_newer_version("3.5.0", "3.5.0") is False
    assert is_newer_version("3.4.0", "3.5.0") is False

    assets = [
        {"name": "Studio-One-Linux-x86_64.tar.gz", "browser_download_url": "https://example.com/linux.tar.gz"},
        {"name": "Studio-One-macOS-arm64.zip", "browser_download_url": "https://example.com/macos.zip"},
        {"name": "Studio-One-Setup.exe", "browser_download_url": "https://example.com/setup.exe"},
        {"name": "Studio-One-Windows.zip", "browser_download_url": "https://example.com/win.zip"},
    ]
    assert select_platform_asset(assets, sys_name="Windows")["name"] == "Studio-One-Setup.exe"
    assert select_platform_asset(assets, sys_name="Darwin")["name"] == "Studio-One-macOS-arm64.zip"
    assert select_platform_asset(assets, sys_name="Linux")["name"] == "Studio-One-Linux-x86_64.tar.gz"

    # Spin up local HTTP server simulating GitHub Releases API + asset download with SHA-256
    payload = b"STUDIO_ONE_FAKE_INSTALLER_PAYLOAD" * 512
    digest = hashlib.sha256(payload).hexdigest()

    class _Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == "/releases/latest":
                body = json.dumps({
                    "tag_name": "v9.9.9",
                    "name": "Studio One v9.9.9",
                    "body": "Major test update",
                    "html_url": "https://github.com/hasn215/studio-one/releases/tag/v9.9.9",
                    "assets": [
                        {
                            "name": "Studio-One-Linux-x86_64.tar.gz",
                            "browser_download_url": f"http://127.0.0.1:{self.server.server_address[1]}/download/pkg.tar.gz",
                            "size": len(payload),
                            "digest": f"sha256:{digest}",
                        }
                    ],
                }).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(body)
            elif self.path == "/download/pkg.tar.gz":
                self.send_response(200)
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
            else:
                self.send_response(404)
                self.end_headers()

        def log_message(self, format, *args):
            pass

    srv = socketserver.TCPServer(("127.0.0.1", 0), _Handler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        info, msg = check_for_updates("3.5.0", api_url=f"http://127.0.0.1:{port}/releases/latest")
        assert info is not None and info.version == "9.9.9"
        assert info.asset_sha256 == digest

        progress_ticks = []
        downloaded = download_update(
            info,
            dest_dir=str(tmp_path),
            progress_cb=lambda got, tot: progress_ticks.append((got, tot)),
        )
        assert downloaded.is_file()
        assert downloaded.read_bytes() == payload
        assert progress_ticks and progress_ticks[-1][0] == len(payload)

        # UpdateDialog instantiates cleanly
        dlg = UpdateDialog(info, current_version="3.5.0")
        assert dlg.btn_install.isEnabled() is True
        dlg.close()
    finally:
        srv.shutdown()
        srv.server_close()

    # MainWindow exposes Virtual Cam + Update pill + Studio One branding paths
    assert "studio-one" in str(default_config_dir()).lower()
    assert "pyobs" not in default_recordings_dir().lower()
    proj = StudioProject.create_default(recordings_dir=str(tmp_path))
    win = MainWindow(project=proj, auto_start_engines=False)
    assert hasattr(win, "btn_virtual_cam")
    assert hasattr(win, "btn_update_pill")
    assert len(proj.soundboard) == 30
    win.close()
    app.processEvents()
