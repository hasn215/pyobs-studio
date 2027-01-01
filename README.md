# Studio One (`v3.0.0`)

A calm, ultra-user-friendly **Game Recorder, Clips & Trimmer Studio, 12-Voice Changer, Discord Compressor, and Live Broadcaster** — designed to feel effortless (not cluttered like OBS), with zero Python or FFmpeg setup required.

> **Ready-to-run standalone downloads** for **Windows (`.exe`)**, **macOS (`.app`)**, and **Linux** (with Python, FFmpeg, PortAudio, and Face Tracking bundled inside) are on the [Releases](https://github.com/hasn215/pyobs-studio/releases) page.

---

## Why Studio One v3.0?

### Calm, Modern Sidebar Navigation (Not OBS's Cluttered Docks)
- **● Live Studio** — Spacious preview canvas with big, obvious controls (**Record**, **Replay**, **Copy for Discord**, **Snap**, **Compress**, **Go Live**), 1-click **Quality Mode**, **9:16 Vertical** mode, **Dual Stage**, and a clean collapsible **Scenes & Layers** drawer.
- **▶ Clips Gallery & Lossless Trimmer** — Visual thumbnail grid of all your clips sorted by game/app (`All games`, `Desktop`, or auto-detected game folders). Click any clip to play it inline, drag the dual orange start/end handles, and click **Save clip** to trim **losslessly in ~1 second** via FFmpeg stream copy — or click **📋 Copy for Discord** to auto-fit under Discord's file limit and paste with **`Ctrl+V`** straight into Discord!
- **🖼 Screenshots Gallery** — Visual gallery of every captured screenshot with 1-click **Copy Image** (`Ctrl+V` into Discord) and delete.
- **🎙 Audio & Voice Changer (12 Built-in Voices)** — Click-free real-time voice changer (*Normal*, *Studio Radio Host*, *Deep Bass / Titan*, *Chipmunk / Helium*, *Cyber Robot*, *Dark Demon*, *Walkie-Talkie Radio*, *Megaphone / PA*, *Sci-Fi Alien*, *Cathedral / Cave*, *8-Bit Retro Mic*, *Lo-Fi Telephone*) with **▶ Test Voice**, **Hear Myself**, **Pitch Trim**, **Effect Mix**, per-channel **Audio DSP** (Noise Gate, Compressor, 3-Band EQ, Lip-Sync Offset), **Separate Audio Tracks**, **Notification Chimes**, and an **8-Pad Soundboard** (built-in SFX + custom `.mp3`/`.wav`).
- **🎚 Recording & Quality** — Clean card layout with smooth pill toggle switches: Instant Replay duration slider (`10s` to `5:00` with live RAM estimate, RAM/Disk mode), Monitor picker, **Stretch to fill**, **Show mouse**, **Quality Mode presets**, **Bit rate slider (4–60 Mbps)**, up to **4K (2160p)** & **240 FPS**, and **Smaller video (HEVC / H.265)** toggle.
- **⌨ Hotkeys** — Click-to-rebind shortcut cards (`Ctrl+F10` Save Replay, `Ctrl+F9` Record, `Ctrl+F7` Copy Last Clip for Discord, `Ctrl+F11` Screenshot, `Ctrl+F6` Mute, `Ctrl+Shift+V` Voice Changer).
- **⚙ Settings & System Tray** — **Start with Windows**, **Sort clips by game**, **Discord Copy Size** (`10 / 20 / 25 / 50 MB`), **Ask to compress after recording**, **Multi-RTMP Restreaming** (Twitch + YouTube + Kick simultaneously), **Optimize Performance / High Priority**, **Phone / Tablet Wi-Fi Remote Deck**, **4 Themes** (*Studio Ember*, *Midnight Electric*, *Cyber Neon*, *Emerald Slate*), **GitHub Update Checker**, and a **System Tray** quick menu near the clock.

---

## Download & Launch (No Python Needed)

1. Open [**Releases**](https://github.com/hasn215/pyobs-studio/releases) and download your OS archive:
   - **Windows:** `Studio-One-Windows.zip` → unzip and double-click **`Studio-One.exe`** *(if SmartScreen prompts on first launch, click **More info → Run anyway**)*
   - **macOS (Apple Silicon):** `Studio-One-macOS-arm64.zip` → unzip and open **`Studio-One.app`**
   - **Linux:** `Studio-One-Linux-x86_64.tar.gz` → extract and run `./Studio-One/Studio-One`

---

## Default Keyboard Shortcuts

| Action | Default Shortcut |
| --- | --- |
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

## Running From Source (Developers)

```bash
python3 -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python main.py
```

Run tests with `pytest -v`, or build a standalone executable locally with `python scripts/build_standalone.py`.
