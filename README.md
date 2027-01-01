# PyOBS Studio

A custom OBS-inspired live streaming and recording desktop studio built with **Python**, **PyQt6**, **OpenCV**, **NumPy**, **Pillow**, **sounddevice**, and **FFmpeg**.

## Features

- **Classic Broadcast Dark Studio UI**: Dockable panels for **Scenes**, **Sources**, **Audio Mixer**, **Scene Transitions**, and **Controls**, plus a live status bar (`LIVE`, `REC`, `CPU %`, `FPS`, `Dropped`).
- **Studio Mode (Preview + Program)**: Edit and stage your next scene on the left **PREVIEW** canvas without affecting live output, then push live with **Transition ➔** or **Quick Cut** (with optional scene swap).
- **Interactive Canvas Editing**: Click foreground-to-background to select sources, drag to move with magnetic snapping guides, resize via 8 OBS-style handles (hold `Shift` to lock aspect ratio, `Alt` to disable snapping), and right-click for Transform, Order, Lock, Hide, Properties, and Filters.
- **Rich Source Types**:
  - **Display Capture** (`mss` multi-monitor screen capture)
  - **Video Capture Device** (`cv2.VideoCapture` webcam)
  - **Image** (PNG/JPG/WEBP/GIF with alpha channel)
  - **Text Overlay** (styled titles & lower-thirds with font size, bold, outline, alignment, and semi-transparent rounded background)
  - **Color Source** (solid or vertical gradient)
  - **Media Source** (local MP4/MKV/MOV/WEBM video playback with loop & speed)
  - **Broadcast Test Feed** (SMPTE bars + live timecode, Studio Cam mock, and Green Screen test subject)
- **Real-Time Filter Pipeline** (with live checkerboard preview in the Filters dialog):
  - **Chroma Key** (YCbCr green/blue/custom color keying with Similarity, Smoothness, and Spill Reduction)
  - **Color Correction** (Brightness, Contrast, Saturation, Gamma, Hue Shift, Opacity)
  - **Gaussian Blur**, **Sharpen**, **Crop / Pad**, **Flip / Mirror**, **Vignette**
- **10 Scene Transitions**: Cut, Fade, Slide (Left/Right/Up/Down), Wipe (Left/Right), Dip to Black, and Zoom with configurable duration.
- **Stereo Audio Mixer**: Per-channel stereo L/R dB VU meters with peak hold, volume sliders (`-∞ dB` to `+3.5 dB`), mute toggles, real mic/loopback device capture, and broadcast test-tone generator.
- **Simultaneous Recording & RTMP Live Streaming**:
  - Local recording via FFmpeg (`MP4`, `MKV`, `MOV`, `FLV`) with pause/resume, configurable codec (`libx264`, `libx265`, `h264_nvenc`, `h264_vaapi`), preset, and bitrates.
  - RTMP / RTMPS streaming presets for **Twitch**, **YouTube**, **Kick**, and **Custom RTMP**.
- **Persistence & Hotkeys**: Auto-saves scene collections & settings to JSON (`~/.config/pyobs-studio/studio_project.json`), import/export JSON collections, and customizable keyboard shortcuts.

## Quick Start

### Prerequisites
- Python 3.10+
- `ffmpeg` installed and available on `PATH`

### Run
```bash
cd pyobs-studio
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python main.py
```

## Default Hotkeys
| Action | Default Shortcut |
| --- | --- |
| Start / Stop Recording | `Ctrl+Shift+R` |
| Start / Stop Streaming | `Ctrl+Shift+S` |
| Toggle Studio Mode | `Ctrl+Shift+M` |
| Trigger Transition | `Ctrl+Space` |
| Mute / Unmute All Audio | `Ctrl+Shift+U` |
| Fit Source to Screen | `Ctrl+F` |
| Center Source on Screen | `Ctrl+D` |
| Reset Source Transform | `Ctrl+R` |
| Save Scene Collection | `Ctrl+S` |
| Open Settings | `Ctrl+,` |

## Running Tests
```bash
.venv/bin/pytest -v
```
