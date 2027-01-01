# Studio One (`v2.0.1`)

A custom, standalone live streaming, screen recording, voice-changing, and video compression desktop studio built with **Python**, **PyQt6**, **OpenCV**, **NumPy**, **Pillow**, **sounddevice**, and **FFmpeg**.

> **Zero setup required:** Download ready-to-run standalone builds for **Windows (`.exe`)**, **macOS (`.app`)**, and **Linux** (with Python, FFmpeg, PortAudio, and Face Tracking bundled inside) from the [Releases](https://github.com/hasn215/pyobs-studio/releases) page.

---

## Highlights & Features

### Bespoke Studio Layout & Themes
- **Top Studio Command Bar:** 1-click **Quality Mode** switcher, **Dual Stage (Studio Mode)**, **9:16 Vertical** canvas toggle (TikTok / Shorts / Reels), alignment **Grid**, live telemetry (`LIVE`, `REC`, `FPS`, `CPU`), **4 switchable themes** (*Midnight Electric*, *Cyber Neon*, *Broadcast Amber*, *Emerald Slate*), and Settings.
- **Left Scene & Layer Rail:** Stacked **Scenes** and **Layers** cards with inline visibility eye, lock, and effect-count badges.
- **Interactive Center Hero Stage:** Click foreground-to-background to select layers, drag with magnetic snapping guides, resize via 8 handles (`Shift` locks aspect ratio, `Alt` disables snapping), nudge pixel-by-pixel with **Arrow keys** (`Shift + Arrow` = 10 px), remove with **Delete**, and **Undo / Redo (`Ctrl+Z` / `Ctrl+Y`)**.
- **Right Multi-Tool Command Deck:** Tabbed **🎙 Voice FX**, **🎚 Mixer**, **🎛 Pads**, and **📊 Live** panels.
- **Bottom Floating Broadcast Transport Console:** Live **Voice FX Quick Pill**, **GO LIVE**, **RECORD (+ Pause)**, **REPLAY (30s)**, **SNAP**, **COMPRESS**, and **Master Stereo VU Meter**.

### Sharp Desktop Capture & Quality Modes
- Native **1920×1080** canvas with **60 Hz** `mss` display capture, sharp `INTER_AREA` downscaling, optional desktop text sharpening, smooth canvas rendering, and wallclock-paced CFR encoding to keep video and 48 kHz audio locked in sync.
- **5 One-Click Quality Modes:**
  - **Lossless Master (1080p60)** — CRF 14 / up to 28 Mbps
  - **Ultra Crisp (1080p60)** — CRF 17 / up to 16 Mbps
  - **Studio Sharp (1080p30)** — CRF 18 / up to 12 Mbps *(default)*
  - **Balanced (720p60)** — CRF 20 / up to 7.5 Mbps
  - **Low CPU (720p30)** — CRF 23 / `ultrafast`

### Real-Time Built-In Voice Changer (12 Voices) & Pro Audio DSP
- **12 Ready-to-Use Voices** powered by click-free stateful RBJ biquad IIR filters and real-time pitch shifting:
  *Normal*, *Studio Radio Host*, *Deep Bass / Titan*, *Chipmunk / Helium*, *Cyber Robot*, *Dark Demon*, *Walkie-Talkie Radio*, *Megaphone / PA*, *Sci-Fi Alien*, *Cathedral / Cave*, *8-Bit Retro Mic*, and *Lo-Fi Telephone*.
- Includes **▶ Test Voice** live auditioning, **Hear Myself** live monitor toggle (use headphones), manual **Pitch Trim (`-12` to `+12 st`)**, and **Effect Mix**.
- **Per-Channel Audio DSP:** Noise Gate, Broadcast Compressor, High-Pass rumble filter, 3-Band EQ (Low/Mid/High), Lip-Sync Offset (`0–950 ms`), and stereo dB VU meters with peak hold.
- **Broadcast Soundboard:** 8 instant built-in SFX pads (*Airhorn, Applause, Ding!, Whoosh, Rimshot, Bass Drop, Alert Chime, Victory!*) plus right-click to bind custom `.mp3` / `.wav` / `.ogg` / `.flac` clips.

### Post-Recording & Post-Stream Video Compressor
- Automatically prompts after finishing a recording (or archived stream), or open anytime via **🗜 COMPRESS** on the bottom bar.
- **Presets:** Keep Normal, **Discord Free (< 10 MB)**, **Discord Basic (< 25 MB)**, **Discord Nitro (< 50 MB / < 100 MB)**, **WhatsApp / Mobile (< 16 MB)**, **Smart Small Archive (CRF 25)**, or any **Custom Target Size (MB)** with a live progress bar, Copy Path, and before/after savings readout.

### Overlays, Smart Filters, Multi-RTMP & Phone Remote
- **10 Layer Types:** Display Capture, Webcam, Image (alpha), Text Overlay, **Countdown Timer / Clock / Stopwatch** (with pause/reset), **Animated Scrolling Ticker**, **Image Slideshow**, Color/Gradient Backdrop, Media Video, and Broadcast Test Feeds (SMPTE / Studio Cam / Green Screen).
- **10 Effect Filters** (with live transparency checkerboard preview): **Chroma Key**, **Shape Mask & Glow Border** (Circle, Rounded, Hexagon, Diamond), **Background Blur** (no green screen), **Auto-Frame Face Tracking**, Color Correction, Sharpen, Gaussian Blur, Crop/Pad, Flip/Mirror, and Vignette.
- **10 Scene Transitions:** Cut, Fade, Slide (Left/Right/Up/Down), Wipe (Left/Right), Dip to Black, and Zoom.
- **Instant Replay Buffer (`⏪ REPLAY`):** Rolling 5–120s ring buffer with 1-click clip saving and instant Discord compression.
- **Multi-RTMP Restreaming:** Stream simultaneously to Twitch, YouTube, Kick, and Custom RTMP destinations, with optional local stream archiving.
- **Phone / Tablet Wi-Fi Remote Deck:** Built-in local web controller (`http://<your-local-ip>:8765`) for switching scenes, firing soundboard pads, toggling Voice Changer presets, and triggering Record / Replay / Snapshot from your phone.

---

## Download & Launch (No Python Required)

1. Open the [**Releases**](https://github.com/hasn215/pyobs-studio/releases) page and download the package for your OS:
   - **Windows:** `Studio-One-Windows.zip` → unzip and double-click **`Studio-One.exe`** *(if SmartScreen appears on first launch, click **More info → Run anyway**)*
   - **macOS (Apple Silicon):** `Studio-One-macOS-arm64.zip` → unzip and open **`Studio-One.app`**
   - **Linux:** `Studio-One-Linux-x86_64.tar.gz` → extract and run `./Studio-One/Studio-One`

---

## Running From Source (Developers)

### Prerequisites
- Python 3.10+
- `ffmpeg` on `PATH` (and `libportaudio2` on Linux)

```bash
python3 -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python main.py
```

### Running Tests
```bash
pytest -v
```

### Building a Standalone Package Locally
```bash
pip install pyinstaller imageio-ffmpeg
python scripts/build_standalone.py
```

---

## Default Keyboard Shortcuts

| Action | Shortcut |
| --- | --- |
| Start / Stop Recording | `Ctrl+Shift+R` |
| Start / Stop Live Stream | `Ctrl+Shift+S` |
| Arm / Save Instant Replay | `Ctrl+Shift+B` |
| Take PNG Snapshot | `Ctrl+Shift+P` |
| Toggle Voice Changer | `Ctrl+Shift+V` |
| Toggle Dual Stage (Studio Mode) | `Ctrl+Shift+M` |
| Trigger Scene Transition | `Ctrl+Space` |
| Mute / Unmute All Audio | `Ctrl+Shift+U` |
| Fit / Center Selected Layer | `Ctrl+F` / `Ctrl+D` |
| Nudge Selected Layer (1 px / 10 px) | `Arrow Keys` / `Shift + Arrow` |
| Delete Selected Layer | `Delete` |
| Undo / Redo | `Ctrl+Z` / `Ctrl+Y` |
| Save Project / Open Settings | `Ctrl+S` / `Ctrl+,` |
