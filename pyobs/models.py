"""Core configuration and scene data models for PyOBS Studio."""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field, asdict
from enum import Enum
from typing import Any, Dict, List, Optional


class SourceType(str, Enum):
    SCREEN = "screen"
    WEBCAM = "webcam"
    IMAGE = "image"
    TEXT = "text"
    COLOR = "color"
    MEDIA = "media"
    TEST_PATTERN = "test_pattern"


class FilterType(str, Enum):
    CHROMA_KEY = "chroma_key"
    COLOR_CORRECTION = "color_correction"
    BLUR = "blur"
    SHARPEN = "sharpen"
    CROP = "crop"
    FLIP = "flip"
    VIGNETTE = "vignette"


class TransitionType(str, Enum):
    CUT = "cut"
    FADE = "fade"
    SLIDE_LEFT = "slide_left"
    SLIDE_RIGHT = "slide_right"
    SLIDE_UP = "slide_up"
    SLIDE_DOWN = "slide_down"
    WIPE_LEFT = "wipe_left"
    WIPE_RIGHT = "wipe_right"
    DIP_TO_BLACK = "dip_to_black"
    ZOOM = "zoom"


def _new_id() -> str:
    return uuid.uuid4().hex[:10]


@dataclass
class FilterConfig:
    id: str = field(default_factory=_new_id)
    name: str = "Filter"
    filter_type: str = FilterType.COLOR_CORRECTION.value
    enabled: bool = True
    params: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def create_default(cls, filter_type: FilterType, name: Optional[str] = None) -> "FilterConfig":
        defaults: Dict[FilterType, Dict[str, Any]] = {
            FilterType.CHROMA_KEY: {
                "key_color": "#00ff00",
                "similarity": 40,       # 1..100
                "smoothness": 12,       # 0..100
                "spill_reduction": 35,  # 0..100
            },
            FilterType.COLOR_CORRECTION: {
                "brightness": 0.0,      # -1.0..1.0
                "contrast": 1.0,        # 0.0..3.0
                "saturation": 1.0,      # 0.0..3.0
                "gamma": 1.0,           # 0.2..3.0
                "hue_shift": 0,         # -180..180
                "opacity": 1.0,         # 0.0..1.0
            },
            FilterType.BLUR: {
                "strength": 9,          # odd kernel 1..51
            },
            FilterType.SHARPEN: {
                "amount": 1.0,          # 0.0..3.0
            },
            FilterType.CROP: {
                "left": 0,
                "right": 0,
                "top": 0,
                "bottom": 0,
            },
            FilterType.FLIP: {
                "horizontal": True,
                "vertical": False,
            },
            FilterType.VIGNETTE: {
                "strength": 0.45,       # 0.0..1.0
            },
        }
        labels = {
            FilterType.CHROMA_KEY: "Chroma Key",
            FilterType.COLOR_CORRECTION: "Color Correction",
            FilterType.BLUR: "Gaussian Blur",
            FilterType.SHARPEN: "Sharpen",
            FilterType.CROP: "Crop / Pad",
            FilterType.FLIP: "Flip / Mirror",
            FilterType.VIGNETTE: "Vignette",
        }
        return cls(
            name=name or labels.get(filter_type, filter_type.value),
            filter_type=filter_type.value,
            enabled=True,
            params=dict(defaults.get(filter_type, {})),
        )

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "FilterConfig":
        return cls(
            id=data.get("id", _new_id()),
            name=data.get("name", "Filter"),
            filter_type=data.get("filter_type", FilterType.COLOR_CORRECTION.value),
            enabled=bool(data.get("enabled", True)),
            params=dict(data.get("params", {})),
        )


@dataclass
class SourceConfig:
    id: str = field(default_factory=_new_id)
    name: str = "Source"
    source_type: str = SourceType.COLOR.value
    visible: bool = True
    locked: bool = False
    x: float = 0.0
    y: float = 0.0
    width: float = 1280.0
    height: float = 720.0
    rotation: float = 0.0
    opacity: float = 1.0
    settings: Dict[str, Any] = field(default_factory=dict)
    filters: List[FilterConfig] = field(default_factory=list)

    @classmethod
    def default_settings(cls, source_type: SourceType) -> Dict[str, Any]:
        if source_type == SourceType.SCREEN:
            return {"monitor_index": 1, "capture_cursor": True}
        if source_type == SourceType.WEBCAM:
            return {"device_index": 0, "width": 1280, "height": 720, "fps": 30}
        if source_type == SourceType.IMAGE:
            return {"path": "", "keep_aspect": True}
        if source_type == SourceType.TEXT:
            return {
                "text": "LIVE BROADCAST",
                "font_size": 52,
                "color": "#ffffff",
                "bg_color": "#000000",
                "bg_opacity": 0.45,
                "outline_color": "#000000",
                "outline_width": 2,
                "align": "center",
                "bold": True,
                "padding": 18,
            }
        if source_type == SourceType.COLOR:
            return {"color": "#1d2b44", "gradient": False, "color2": "#0e1525"}
        if source_type == SourceType.MEDIA:
            return {"path": "", "loop": True, "speed": 1.0, "paused": False}
        if source_type == SourceType.TEST_PATTERN:
            return {"mode": "smpte", "show_clock": True, "label": "PYOBS STUDIO"}
        return {}

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "source_type": self.source_type,
            "visible": self.visible,
            "locked": self.locked,
            "x": self.x,
            "y": self.y,
            "width": self.width,
            "height": self.height,
            "rotation": self.rotation,
            "opacity": self.opacity,
            "settings": dict(self.settings),
            "filters": [f.to_dict() for f in self.filters],
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SourceConfig":
        return cls(
            id=data.get("id", _new_id()),
            name=data.get("name", "Source"),
            source_type=data.get("source_type", SourceType.COLOR.value),
            visible=bool(data.get("visible", True)),
            locked=bool(data.get("locked", False)),
            x=float(data.get("x", 0.0)),
            y=float(data.get("y", 0.0)),
            width=float(data.get("width", 1280.0)),
            height=float(data.get("height", 720.0)),
            rotation=float(data.get("rotation", 0.0)),
            opacity=float(data.get("opacity", 1.0)),
            settings=dict(data.get("settings", {})),
            filters=[FilterConfig.from_dict(f) for f in data.get("filters", [])],
        )


@dataclass
class SceneConfig:
    id: str = field(default_factory=_new_id)
    name: str = "Scene"
    sources: List[SourceConfig] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "sources": [s.to_dict() for s in self.sources],
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SceneConfig":
        return cls(
            id=data.get("id", _new_id()),
            name=data.get("name", "Scene"),
            sources=[SourceConfig.from_dict(s) for s in data.get("sources", [])],
        )


@dataclass
class AudioChannelConfig:
    id: str = field(default_factory=_new_id)
    name: str = "Mic / Aux"
    channel_type: str = "microphone"  # microphone | desktop | test_tone
    device_index: Optional[int] = None
    volume: float = 0.85              # 0.0..1.5 (1.0 = 0 dB)
    muted: bool = False
    monitoring: bool = False
    frequency: float = 440.0          # for test_tone

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "AudioChannelConfig":
        return cls(
            id=data.get("id", _new_id()),
            name=data.get("name", "Audio"),
            channel_type=data.get("channel_type", "microphone"),
            device_index=data.get("device_index"),
            volume=float(data.get("volume", 0.85)),
            muted=bool(data.get("muted", False)),
            monitoring=bool(data.get("monitoring", False)),
            frequency=float(data.get("frequency", 440.0)),
        )


@dataclass
class TransitionConfig:
    transition_type: str = TransitionType.FADE.value
    duration_ms: int = 400

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "TransitionConfig":
        return cls(
            transition_type=data.get("transition_type", TransitionType.FADE.value),
            duration_ms=int(data.get("duration_ms", 400)),
        )


@dataclass
class VideoSettings:
    canvas_width: int = 1280
    canvas_height: int = 720
    output_width: int = 1280
    output_height: int = 720
    fps: int = 30

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "VideoSettings":
        return cls(
            canvas_width=int(data.get("canvas_width", 1280)),
            canvas_height=int(data.get("canvas_height", 720)),
            output_width=int(data.get("output_width", 1280)),
            output_height=int(data.get("output_height", 720)),
            fps=int(data.get("fps", 30)),
        )


@dataclass
class RecordingSettings:
    output_dir: str = ""
    container: str = "mp4"          # mp4 | mkv | flv | mov
    video_codec: str = "libx264"    # libx264 | libx265 | h264_nvenc | h264_vaapi
    preset: str = "veryfast"        # ultrafast | superfast | veryfast | faster | fast | medium
    video_bitrate_kbps: int = 6000
    audio_bitrate_kbps: int = 160
    filename_pattern: str = "recording_%Y-%m-%d_%H-%M-%S"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "RecordingSettings":
        return cls(
            output_dir=data.get("output_dir", ""),
            container=data.get("container", "mp4"),
            video_codec=data.get("video_codec", "libx264"),
            preset=data.get("preset", "veryfast"),
            video_bitrate_kbps=int(data.get("video_bitrate_kbps", 6000)),
            audio_bitrate_kbps=int(data.get("audio_bitrate_kbps", 160)),
            filename_pattern=data.get("filename_pattern", "recording_%Y-%m-%d_%H-%M-%S"),
        )


@dataclass
class StreamSettings:
    service: str = "Custom RTMP"    # Twitch | YouTube | Kick | Custom RTMP
    server_url: str = "rtmp://live.twitch.tv/app"
    stream_key: str = ""
    video_bitrate_kbps: int = 4500
    audio_bitrate_kbps: int = 128
    preset: str = "veryfast"
    keyframe_interval_sec: int = 2

    def full_rtmp_url(self) -> str:
        base = self.server_url.rstrip("/")
        if self.stream_key:
            return f"{base}/{self.stream_key}"
        return base

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "StreamSettings":
        return cls(
            service=data.get("service", "Custom RTMP"),
            server_url=data.get("server_url", "rtmp://live.twitch.tv/app"),
            stream_key=data.get("stream_key", ""),
            video_bitrate_kbps=int(data.get("video_bitrate_kbps", 4500)),
            audio_bitrate_kbps=int(data.get("audio_bitrate_kbps", 128)),
            preset=data.get("preset", "veryfast"),
            keyframe_interval_sec=int(data.get("keyframe_interval_sec", 2)),
        )


@dataclass
class AudioSettings:
    sample_rate: int = 48000
    channels: int = 2

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "AudioSettings":
        return cls(
            sample_rate=int(data.get("sample_rate", 48000)),
            channels=int(data.get("channels", 2)),
        )


@dataclass
class HotkeySettings:
    toggle_recording: str = "Ctrl+Shift+R"
    toggle_streaming: str = "Ctrl+Shift+S"
    toggle_studio_mode: str = "Ctrl+Shift+M"
    trigger_transition: str = "Ctrl+Space"
    mute_all: str = "Ctrl+Shift+U"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "HotkeySettings":
        return cls(
            toggle_recording=data.get("toggle_recording", "Ctrl+Shift+R"),
            toggle_streaming=data.get("toggle_streaming", "Ctrl+Shift+S"),
            toggle_studio_mode=data.get("toggle_studio_mode", "Ctrl+Shift+M"),
            trigger_transition=data.get("trigger_transition", "Ctrl+Space"),
            mute_all=data.get("mute_all", "Ctrl+Shift+U"),
        )


@dataclass
class StudioProject:
    collection_name: str = "Default Studio"
    scenes: List[SceneConfig] = field(default_factory=list)
    active_program_scene_id: str = ""
    active_preview_scene_id: str = ""
    studio_mode: bool = False
    transition: TransitionConfig = field(default_factory=TransitionConfig)
    audio_channels: List[AudioChannelConfig] = field(default_factory=list)
    video: VideoSettings = field(default_factory=VideoSettings)
    recording: RecordingSettings = field(default_factory=RecordingSettings)
    stream: StreamSettings = field(default_factory=StreamSettings)
    audio: AudioSettings = field(default_factory=AudioSettings)
    hotkeys: HotkeySettings = field(default_factory=HotkeySettings)

    def get_scene(self, scene_id: str) -> Optional[SceneConfig]:
        for s in self.scenes:
            if s.id == scene_id:
                return s
        return None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "collection_name": self.collection_name,
            "scenes": [s.to_dict() for s in self.scenes],
            "active_program_scene_id": self.active_program_scene_id,
            "active_preview_scene_id": self.active_preview_scene_id,
            "studio_mode": self.studio_mode,
            "transition": self.transition.to_dict(),
            "audio_channels": [a.to_dict() for a in self.audio_channels],
            "video": self.video.to_dict(),
            "recording": self.recording.to_dict(),
            "stream": self.stream.to_dict(),
            "audio": self.audio.to_dict(),
            "hotkeys": self.hotkeys.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "StudioProject":
        scenes = [SceneConfig.from_dict(s) for s in data.get("scenes", [])]
        prog_id = data.get("active_program_scene_id", "")
        prev_id = data.get("active_preview_scene_id", "")
        if scenes:
            ids = {s.id for s in scenes}
            if prog_id not in ids:
                prog_id = scenes[0].id
            if prev_id not in ids:
                prev_id = scenes[0].id
        return cls(
            collection_name=data.get("collection_name", "Default Studio"),
            scenes=scenes,
            active_program_scene_id=prog_id,
            active_preview_scene_id=prev_id,
            studio_mode=bool(data.get("studio_mode", False)),
            transition=TransitionConfig.from_dict(data.get("transition", {})),
            audio_channels=[AudioChannelConfig.from_dict(a) for a in data.get("audio_channels", [])],
            video=VideoSettings.from_dict(data.get("video", {})),
            recording=RecordingSettings.from_dict(data.get("recording", {})),
            stream=StreamSettings.from_dict(data.get("stream", {})),
            audio=AudioSettings.from_dict(data.get("audio", {})),
            hotkeys=HotkeySettings.from_dict(data.get("hotkeys", {})),
        )

    @classmethod
    def create_default(cls, recordings_dir: str = "") -> "StudioProject":
        """Create a ready-to-use multi-scene studio preset."""
        # Scene 1: Main Broadcast
        bg_color = SourceConfig(
            name="Studio Backdrop",
            source_type=SourceType.COLOR.value,
            x=0, y=0, width=1280, height=720,
            settings={"color": "#111625", "gradient": True, "color2": "#1c2842"},
        )
        screen_or_pattern = SourceConfig(
            name="Main Display (Test Feed)",
            source_type=SourceType.TEST_PATTERN.value,
            x=60, y=55, width=880, height=495,
            settings={"mode": "smpte", "show_clock": True, "label": "DISPLAY FEED"},
        )
        cam_placeholder = SourceConfig(
            name="Camera PiP",
            source_type=SourceType.TEST_PATTERN.value,
            x=965, y=55, width=260, height=180,
            settings={"mode": "studio_cam", "show_clock": False, "label": "CAM 1"},
        )
        lower_third = SourceConfig(
            name="Lower Third Banner",
            source_type=SourceType.TEXT.value,
            x=60, y=585, width=740, height=84,
            settings={
                "text": "PYOBS STUDIO  •  LIVE BROADCAST",
                "font_size": 32,
                "color": "#f4f7ff",
                "bg_color": "#2b5ce6",
                "bg_opacity": 0.88,
                "outline_color": "#0b1224",
                "outline_width": 2,
                "align": "left",
                "bold": True,
                "padding": 20,
            },
        )
        scene_main = SceneConfig(
            name="Main Broadcast",
            sources=[bg_color, screen_or_pattern, cam_placeholder, lower_third],
        )

        # Scene 2: Starting Soon
        starting_bg = SourceConfig(
            name="Gradient Background",
            source_type=SourceType.COLOR.value,
            x=0, y=0, width=1280, height=720,
            settings={"color": "#1a1033", "gradient": True, "color2": "#0d223d"},
        )
        starting_title = SourceConfig(
            name="Starting Soon Title",
            source_type=SourceType.TEXT.value,
            x=190, y=250, width=900, height=140,
            settings={
                "text": "STREAM STARTING SOON",
                "font_size": 60,
                "color": "#ffffff",
                "bg_color": "#000000",
                "bg_opacity": 0.0,
                "outline_color": "#4c7ef3",
                "outline_width": 3,
                "align": "center",
                "bold": True,
                "padding": 16,
            },
        )
        starting_sub = SourceConfig(
            name="Subtitle",
            source_type=SourceType.TEXT.value,
            x=290, y=405, width=700, height=70,
            settings={
                "text": "Powered by PyOBS Studio  •  1280x720 @ 30 FPS",
                "font_size": 26,
                "color": "#b7c4e0",
                "bg_color": "#000000",
                "bg_opacity": 0.35,
                "outline_color": "#000000",
                "outline_width": 1,
                "align": "center",
                "bold": False,
                "padding": 14,
            },
        )
        scene_starting = SceneConfig(
            name="Starting Soon",
            sources=[starting_bg, starting_title, starting_sub],
        )

        # Scene 3: Be Right Back
        brb_bg = SourceConfig(
            name="BRB Backdrop",
            source_type=SourceType.COLOR.value,
            x=0, y=0, width=1280, height=720,
            settings={"color": "#1b141a", "gradient": True, "color2": "#2b1628"},
        )
        brb_title = SourceConfig(
            name="BRB Message",
            source_type=SourceType.TEXT.value,
            x=240, y=280, width=800, height=130,
            settings={
                "text": "BE RIGHT BACK",
                "font_size": 64,
                "color": "#ffdf70",
                "bg_color": "#000000",
                "bg_opacity": 0.35,
                "outline_color": "#000000",
                "outline_width": 3,
                "align": "center",
                "bold": True,
                "padding": 18,
            },
        )
        scene_brb = SceneConfig(
            name="Be Right Back",
            sources=[brb_bg, brb_title],
        )

        audio_channels = [
            AudioChannelConfig(name="Desktop Audio", channel_type="desktop", volume=0.80, muted=False),
            AudioChannelConfig(name="Mic / Aux", channel_type="microphone", volume=0.90, muted=False),
        ]

        return cls(
            collection_name="Default Studio",
            scenes=[scene_main, scene_starting, scene_brb],
            active_program_scene_id=scene_main.id,
            active_preview_scene_id=scene_starting.id,
            studio_mode=False,
            transition=TransitionConfig(transition_type=TransitionType.FADE.value, duration_ms=450),
            audio_channels=audio_channels,
            recording=RecordingSettings(output_dir=recordings_dir),
        )
