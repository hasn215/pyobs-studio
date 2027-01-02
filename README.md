<div align="center">
  <img src="assets/studio_one.png" alt="Studio One" width="92" />
  <h1>Studio One</h1>
  <p><strong>Calm, ultra-user-friendly Game Recorder, Lossless Clips Trimmer, 12-Voice Changer, Discord Compressor &amp; Live Broadcaster.</strong></p>
  <p>Built to feel effortless — <em>not</em> like an airplane cockpit. <strong>100% Free &amp; Open Source. Zero Python or FFmpeg setup required.</strong></p>

  <p>
    <a href="https://github.com/hasn215/studio-one/releases/latest">
      <img src="https://img.shields.io/github/v/release/hasn215/studio-one?style=for-the-badge&color=f97316&label=Download%20Latest" alt="Latest Release" />
    </a>
    <a href="https://github.com/hasn215/studio-one/releases">
      <img src="https://img.shields.io/github/downloads/hasn215/studio-one/total?style=for-the-badge&color=1f2937&label=Downloads" alt="Total Downloads" />
    </a>
    <a href="https://github.com/hasn215/studio-one/actions/workflows/build-release.yml">
      <img src="https://img.shields.io/github/actions/workflow/status/hasn215/studio-one/build-release.yml?style=for-the-badge&label=CI%20Build" alt="Build Status" />
    </a>
    <a href="LICENSE">
      <img src="https://img.shields.io/github/license/hasn215/studio-one?style=for-the-badge&color=2563eb" alt="MIT License" />
    </a>
  </p>

  <h3>
    <a href="https://github.com/hasn215/studio-one/releases/latest">⬇ Download Studio One for Windows (1-Click Installer)</a>
    &nbsp;&nbsp;•&nbsp;&nbsp;
    <a href="https://github.com/hasn215/studio-one/releases/latest">macOS &amp; Linux</a>
  </h3>

  <br />
  <img src="docs/screenshots/studio-one-tour.gif" alt="Studio One Tour" width="900" />
</div>

---

## ⚡ Download & Install (No Python or FFmpeg Needed)

Everything (Python, FFmpeg, PortAudio, and Face Tracking) is bundled inside the standalone download:

| Platform | Download | How to Run |
| :--- | :--- | :--- |
| **Windows (Recommended)** | [**`Studio-One-Setup.exe`**](https://github.com/hasn215/studio-one/releases/latest) | **1-click installer** — no Admin/UAC required. Adds Start Menu & Desktop shortcuts and clean uninstaller. |
| **Windows (Portable)** | [**`Studio-One-Windows.zip`**](https://github.com/hasn215/studio-one/releases/latest) | Unzip anywhere and double-click `Studio-One.exe`. |
| **macOS (Apple Silicon)** | [**`Studio-One-macOS-arm64.zip`**](https://github.com/hasn215/studio-one/releases/latest) | Unzip and open `Studio-One.app`. |
| **Linux (x86_64)** | [**`Studio-One-Linux-x86_64.tar.gz`**](https://github.com/hasn215/studio-one/releases/latest) | Extract and run `./Studio-One/Studio-One`. |

> **WinGet package manifests** are included in [`packaging/winget/`](packaging/winget/) and generated automatically via [`scripts/generate_winget_manifest.py`](scripts/generate_winget_manifest.py) so `Studio-One-Setup.exe` is ready for `winget` distribution.

---

## ✨ Why Studio One?

- **⚡ Windows DXGI GPU Screen Capture (Up to 240 FPS)** — Uses Windows D3D11/DXGI Desktop Duplication directly from the GPU compositor with near-zero idle CPU and seamless fallback to `mss`.
- **🌐 Live Chromium Browser Source (Alerts, Chat & Widgets)** — Drop in StreamElements, Streamlabs, chat boxes, or built-in transparent HTML/CSS/JS widgets with true alpha transparency, Custom CSS injection, and a live **Interact** window.
- **📋 1-Click Copy for Discord (`Ctrl+F7`)** — Automatically shrinks your last clip to fit Discord's file limit (`< 10 MB` Free, `25 MB` Basic, `50 / 100 MB` Nitro) and copies the file straight to your clipboard. Just hit **`Ctrl+V`** in Discord.
- **✂️ Visual Clips Gallery & 1-Second Lossless Trimmer** — Browse every clip by game/app (`All games`, `Desktop`, or auto-detected game folders). Click any clip, drag the dual orange handles, and hit **Save clip** to trim **losslessly in ~1 second** via FFmpeg stream copy.
- **🎙️ Built-in 12-Voice Real-Time Voice Changer** — Switch live between *Studio Radio Host*, *Deep Bass / Titan*, *Chipmunk*, *Cyber Robot*, *Dark Demon*, *Walkie-Talkie*, *Megaphone*, *Sci-Fi Alien*, *Cathedral*, *8-Bit Retro*, and *Lo-Fi Telephone* — with **Test Voice**, **Hear Myself**, **Pitch Trim**, per-channel **Audio DSP** (Noise Gate, Compressor, 3-Band EQ), and an **8-Pad Soundboard**.
- **📺 Sharp 1080p60 / 4K Quality Modes (Zero Blurry Screen Shares)** — 1-click presets (`Studio Sharp 1080p60`, `1080p30`, `720p60`, `Lossless`, up to **4K 2160p / 240 FPS / HEVC H.265**) with crisp text sharpening and wallclock A/V sync.
- **⏪ Instant Replay Buffer** — Always-ready rolling replay (`10s` to `5:00` in RAM or Disk) saved instantly with **`Ctrl+F10`**.
- **📡 Multi-RTMP Streaming & Phone Remote** — Stream simultaneously to **Twitch + YouTube + Kick**, switch to **9:16 Vertical** mode, control Studio One from your phone over Wi-Fi, and keep it running quietly in your **System Tray**.

---

## 📸 Inside Studio One

| Live Studio (Calm, Non-OBS Canvas) | Visual Clips Gallery (Sorted by Game) |
| :---: | :---: |
| ![Live Studio](docs/screenshots/live-studio.png) | ![Clips Gallery](docs/screenshots/clips-gallery.png) |

| 1-Second Lossless Clip Trimmer | 12-Voice Real-Time Voice Changer & DSP |
| :---: | :---: |
| ![Clip Trimmer](docs/screenshots/clip-trimmer.png) | ![Audio & Voice Changer](docs/screenshots/audio-voice.png) |

<details>
<summary><strong>🎚️ See Recording &amp; Quality Settings</strong></summary>
<br />
<img src="docs/screenshots/recording-quality.png" alt="Recording & Quality Settings" width="880" />
</details>

---

## 🛡️ Security, Trust & Windows SmartScreen FAQ

**Why does Windows say *"Windows protected your PC"* on first install?**

Studio One is a **100% free, indie open-source project** and does not pay for a ~$400/year commercial EV code-signing certificate. Windows SmartScreen automatically flags *any* new unsigned `.exe` until enough people install it.

- **How to install:** Click **`More info`** → **`Run anyway`**.
- **100% Transparent Builds:** Every single `.exe`, `.app`, and `.tar.gz` on the Releases page is compiled publicly from this repository's exact source code by [**GitHub Actions**](https://github.com/hasn215/studio-one/actions/workflows/build-release.yml) — never uploaded from a private machine.
- **Verify it yourself:** You can inspect every line of code in this repo, check the public build log for each release, or scan any download on [VirusTotal](https://www.virustotal.com/).

---

## ⌨️ Default Keyboard Shortcuts

All shortcuts can be customized on the **Hotkeys** page:

| Action | Default Shortcut |
| :--- | :--- |
| Save Instant Replay | `Ctrl+F10` |
| Start / Stop Recording | `Ctrl+F9` |
| Copy Last Clip for Discord (`Ctrl+V`) | `Ctrl+F7` |
| Take Screenshot | `Ctrl+F11` |
| Mute / Unmute Audio | `Ctrl+F6` |
| Toggle Voice Changer | `Ctrl+Shift+V` |
| Start / Stop Live Stream | `Ctrl+Shift+S` |
| Toggle Dual Stage | `Ctrl+Shift+M` |
| Trigger Transition | `Ctrl+Space` |
| Undo / Redo Layer Edit | `Ctrl+Z` / `Ctrl+Y` |
| Nudge Selected Layer (1 px / 10 px) | `Arrow Keys` / `Shift + Arrow` |

---

## 🛠️ Building From Source (Developers)

```bash
git clone https://github.com/hasn215/studio-one.git
cd studio-one
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python main.py
```

- Run test suite: `pytest -v`
- Build standalone package locally: `python scripts/build_standalone.py`
- Build Windows 1-click installer (requires [Inno Setup 6](https://jrsoftware.org/isinfo.php)): `iscc installer/studio_one.iss`

---

## 📄 License

MIT License — see [LICENSE](LICENSE). Free forever, open source, and community-driven.
