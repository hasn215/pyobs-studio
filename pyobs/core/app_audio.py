"""Per-App Audio Capture & Windows Audio Session discovery for Studio One.

Allows recording or streaming a specific game/application (e.g. VALORANT.exe, Minecraft, Chrome)
without capturing Discord or background apps.
- On Windows 10 (2004+) / Windows 11: discovers active audio sessions via `pycaw` and captures
  isolated process audio via WASAPI Process Loopback (`AUDIOCLIENT_ACTIVATION_TYPE_PROCESS_LOOPBACK`),
  with automatic fallback to system loopback if process loopback is unavailable on older Windows.
- On Linux/macOS: enumerates active user apps via `psutil` and binds cleanly to available audio capture.
"""

from __future__ import annotations

import ctypes
import os
import threading
import time
from dataclasses import dataclass
from typing import Callable, List, Optional, Tuple

import numpy as np

try:
    import psutil
except Exception:
    psutil = None


@dataclass
class AudioAppInfo:
    process_name: str
    pid: int
    display_name: str
    has_active_audio: bool = False


_IGNORED_PROCS = {
    "system", "idle", "registry", "smss.exe", "csrss.exe", "wininit.exe", "services.exe",
    "lsass.exe", "svchost.exe", "fontdrvhost.exe", "dwm.exe", "conhost.exe", "explorer.exe",
    "audiodg.exe", "searchhost.exe", "shellexperiencehost.exe", "runtimebroker.exe",
    "taskmgr.exe", "studio-one.exe", "python.exe", "pythonw.exe", "systemd", "dbus-daemon",
}


def list_audio_applications() -> List[AudioAppInfo]:
    """Return running applications (audio-active Windows sessions listed first)."""
    apps: List[AudioAppInfo] = []
    seen_names: set[str] = set()

    # 1. Windows WASAPI active audio sessions via pycaw (exact apps currently playing audio!)
    if os.name == "nt":
        try:
            from pycaw.pycaw import AudioUtilities  # type: ignore

            for sess in AudioUtilities.GetAllSessions():
                proc = getattr(sess, "Process", None)
                if proc is None:
                    continue
                try:
                    pname = proc.name()
                    pid = int(proc.pid)
                except Exception:
                    continue
                low = pname.lower()
                if not pname or low in _IGNORED_PROCS or low in seen_names:
                    continue
                seen_names.add(low)
                nice = os.path.splitext(pname)[0].replace("_", " ")
                apps.append(AudioAppInfo(process_name=pname, pid=pid, display_name=f"🔊 {nice} ({pname})", has_active_audio=True))
        except Exception:
            pass

    # 2. Running user apps via psutil so users can pick a game even before it plays sound
    if psutil is not None:
        try:
            for p in psutil.process_iter(["pid", "name"]):
                info = p.info
                pname = str(info.get("name") or "")
                low = pname.lower()
                if not pname or low in _IGNORED_PROCS or low in seen_names:
                    continue
                if os.name == "nt" and not low.endswith(".exe"):
                    continue
                if os.name != "nt" and ("/" in low or low.startswith(("kworker", "ksoftirq", "kthread", "rcu_", "migration", "cpuhp", "idle_inject", "irq/"))):
                    continue
                seen_names.add(low)
                nice = os.path.splitext(pname)[0]
                apps.append(AudioAppInfo(process_name=pname, pid=int(info.get("pid") or 0), display_name=f"{nice} ({pname})", has_active_audio=False))
                if len(apps) >= 40:
                    break
        except Exception:
            pass

    apps.sort(key=lambda a: (not a.has_active_audio, a.process_name.lower()))
    return apps


def find_process_pid(process_name: str, fallback_pid: Optional[int] = None) -> Optional[int]:
    """Resolve current live PID for a target process executable name."""
    target = (process_name or "").strip().lower()
    if psutil is not None:
        if fallback_pid:
            try:
                p = psutil.Process(int(fallback_pid))
                if p.is_running() and (not target or p.name().lower() == target):
                    return int(fallback_pid)
            except Exception:
                pass
        if target:
            # Prefer a process that has an active Windows audio session if pycaw is present
            if os.name == "nt":
                try:
                    from pycaw.pycaw import AudioUtilities  # type: ignore

                    for sess in AudioUtilities.GetAllSessions():
                        proc = getattr(sess, "Process", None)
                        if proc is not None and proc.name().lower() == target:
                            return int(proc.pid)
                except Exception:
                    pass
            try:
                for p in psutil.process_iter(["pid", "name"]):
                    if str(p.info.get("name") or "").lower() == target:
                        return int(p.info["pid"])
            except Exception:
                pass
    return fallback_pid


def set_windows_app_muted(process_name: str, muted: bool) -> bool:
    """Mute or unmute a specific Windows app session (e.g. mute Discord during recording)."""
    if os.name != "nt" or not process_name:
        return False
    target = process_name.strip().lower()
    changed = False
    try:
        from pycaw.pycaw import AudioUtilities  # type: ignore

        for sess in AudioUtilities.GetAllSessions():
            proc = getattr(sess, "Process", None)
            if proc is not None and proc.name().lower() == target:
                vol = getattr(sess, "SimpleAudioVolume", None)
                if vol is not None:
                    vol.SetMute(1 if muted else 0, None)
                    changed = True
    except Exception:
        return False
    return changed


class WindowsProcessLoopbackCapture:
    """Captures audio strictly from one Windows process tree via WASAPI Process Loopback (Win10 2004+ / Win11).

    Falls back cleanly (returns False from start()) on non-Windows or unsupported systems so
    AudioMixer can use standard device loopback transparently.
    """

    def __init__(
        self,
        process_name: str,
        pid: Optional[int],
        sample_rate: int,
        channels: int,
        on_samples: Callable[[np.ndarray], None],
    ):
        self.process_name = process_name
        self.pid = pid
        self.sample_rate = int(sample_rate)
        self.channels = int(channels)
        self._on_samples = on_samples
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.active: bool = False
        self.status: str = ""

    def start(self) -> bool:
        if os.name != "nt":
            self.status = "WASAPI Process Loopback is Windows 10/11 only"
            return False
        live_pid = find_process_pid(self.process_name, self.pid)
        if not live_pid:
            self.status = f"Waiting for {self.process_name or 'app'}..."
            return False
        self.pid = live_pid
        self._stop_event.clear()
        ready_evt = threading.Event()
        ok_flag = [False]

        def _worker() -> None:
            self._run_wasapi_loopback(live_pid, ready_evt, ok_flag)

        self._thread = threading.Thread(target=_worker, name=f"wasapi-app-{live_pid}", daemon=True)
        self._thread.start()
        ready_evt.wait(timeout=1.5)
        self.active = bool(ok_flag[0])
        return self.active

    def _run_wasapi_loopback(self, target_pid: int, ready_evt: threading.Event, ok_flag: List[bool]) -> None:
        """Use Windows ActivateAudioInterfaceAsync with AUDIOCLIENT_ACTIVATION_TYPE_PROCESS_LOOPBACK."""
        try:
            import comtypes  # type: ignore
            from ctypes import wintypes

            comtypes.CoInitializeEx(comtypes.COINIT_MULTITHREADED)
        except Exception as exc:
            self.status = f"COM init unavailable: {exc}"
            ready_evt.set()
            return

        audio_client = None
        capture_client = None
        try:
            from ctypes import POINTER, Structure, byref, c_int32, c_uint16, c_uint32, c_uint64, c_void_p, cast, sizeof
            import comtypes
            from comtypes import GUID, IUnknown, COMMETHOD

            # Constants for Windows 10 2004+ Process Loopback
            VIRTUAL_AUDIO_DEVICE_PROCESS_LOOPBACK = "VAD\\Process_Loopback"
            AUDIOCLIENT_ACTIVATION_TYPE_PROCESS_LOOPBACK = 1
            PROCESS_LOOPBACK_MODE_INCLUDE_TARGET_PROCESS_TREE = 0
            AUDCLNT_SHAREMODE_SHARED = 0
            AUDCLNT_STREAMFLAGS_LOOPBACK = 0x00020000
            AUDCLNT_STREAMFLAGS_AUTOCONVERTPCM = 0x80000000
            AUDCLNT_STREAMFLAGS_SRC_DEFAULT_QUALITY = 0x08000000
            WAVE_FORMAT_IEEE_FLOAT = 3
            VT_BLOB = 65

            class AUDIOCLIENT_PROCESS_LOOPBACK_PARAMS(Structure):
                _fields_ = [
                    ("TargetProcessId", c_uint32),
                    ("ProcessLoopbackMode", c_uint32),
                ]

            class AUDIOCLIENT_ACTIVATION_PARAMS(Structure):
                _fields_ = [
                    ("ActivationType", c_uint32),
                    ("ProcessLoopbackParams", AUDIOCLIENT_PROCESS_LOOPBACK_PARAMS),
                ]

            class BLOB(Structure):
                _fields_ = [
                    ("cbSize", c_uint32),
                    ("pBlobData", c_void_p),
                ]

            class PROPVARIANT_BLOB(Structure):
                _fields_ = [
                    ("vt", c_uint16),
                    ("wReserved1", c_uint16),
                    ("wReserved2", c_uint16),
                    ("wReserved3", c_uint16),
                    ("blob", BLOB),
                ]

            class WAVEFORMATEX(Structure):
                _fields_ = [
                    ("wFormatTag", c_uint16),
                    ("nChannels", c_uint16),
                    ("nSamplesPerSec", c_uint32),
                    ("nAvgBytesPerSec", c_uint32),
                    ("nBlockAlign", c_uint16),
                    ("wBitsPerSample", c_uint16),
                    ("cbSize", c_uint16),
                ]

            IID_IAudioClient = GUID("{1CB9AD4C-DBFA-4c32-B178-C2F568A703B2}")
            IID_IAudioCaptureClient = GUID("{C8ADBD64-E71E-48a0-A4DE-185C395CD317}")
            IID_IActivateAudioInterfaceAsyncOperation = GUID("{72A22D78-CDE4-431D-B8CC-843A71199B6D}")
            IID_IActivateAudioInterfaceCompletionHandler = GUID("{41D949AB-9862-444A-80F6-C261334DA5EB}")
            IID_IAgileObject = GUID("{94EA2B94-E9CC-49E0-C0FF-EE64CA8F5B90}")

            class IAudioClient(IUnknown):
                _iid_ = IID_IAudioClient
                _methods_ = [
                    COMMETHOD([], ctypes.HRESULT, "Initialize",
                              (["in"], c_uint32, "ShareMode"),
                              (["in"], c_uint32, "StreamFlags"),
                              (["in"], c_uint64, "hnsBufferDuration"),
                              (["in"], c_uint64, "hnsPeriodicity"),
                              (["in"], POINTER(WAVEFORMATEX), "pFormat"),
                              (["in"], c_void_p, "AudioSessionGuid")),
                    COMMETHOD([], ctypes.HRESULT, "GetBufferSize", (["out"], POINTER(c_uint32), "pNumBufferFrames")),
                    COMMETHOD([], ctypes.HRESULT, "GetStreamLatency", (["out"], POINTER(c_uint64), "phnsLatency")),
                    COMMETHOD([], ctypes.HRESULT, "GetCurrentPadding", (["out"], POINTER(c_uint32), "pNumPaddingFrames")),
                    COMMETHOD([], ctypes.HRESULT, "IsFormatSupported",
                              (["in"], c_uint32, "ShareMode"), (["in"], c_void_p, "pFormat"), (["out"], POINTER(c_void_p), "ppClosest")),
                    COMMETHOD([], ctypes.HRESULT, "GetMixFormat", (["out"], POINTER(c_void_p), "ppDeviceFormat")),
                    COMMETHOD([], ctypes.HRESULT, "GetDevicePeriod", (["out"], POINTER(c_uint64), "pDef"), (["out"], POINTER(c_uint64), "pMin")),
                    COMMETHOD([], ctypes.HRESULT, "Start"),
                    COMMETHOD([], ctypes.HRESULT, "Stop"),
                    COMMETHOD([], ctypes.HRESULT, "Reset"),
                    COMMETHOD([], ctypes.HRESULT, "SetEventHandle", (["in"], c_void_p, "eventHandle")),
                    COMMETHOD([], ctypes.HRESULT, "GetService",
                              (["in"], POINTER(GUID), "riid"), (["out"], POINTER(c_void_p), "ppv")),
                ]

            class IAudioCaptureClient(IUnknown):
                _iid_ = IID_IAudioCaptureClient
                _methods_ = [
                    COMMETHOD([], ctypes.HRESULT, "GetBuffer",
                              (["out"], POINTER(c_void_p), "ppData"),
                              (["out"], POINTER(c_uint32), "pNumFramesToRead"),
                              (["out"], POINTER(c_uint32), "pdwFlags"),
                              (["out"], POINTER(c_uint64), "pu64DevicePosition"),
                              (["out"], POINTER(c_uint64), "pu64QPCPosition")),
                    COMMETHOD([], ctypes.HRESULT, "ReleaseBuffer", (["in"], c_uint32, "NumFramesRead")),
                    COMMETHOD([], ctypes.HRESULT, "GetNextPacketSize", (["out"], POINTER(c_uint32), "pNumFramesInNextPacket")),
                ]

            class IActivateAudioInterfaceAsyncOperation(IUnknown):
                _iid_ = IID_IActivateAudioInterfaceAsyncOperation
                _methods_ = [
                    COMMETHOD([], ctypes.HRESULT, "GetActivateResult",
                              (["out"], POINTER(ctypes.HRESULT), "activateResult"),
                              (["out"], POINTER(POINTER(IUnknown)), "activatedInterface")),
                ]

            class IActivateAudioInterfaceCompletionHandler(IUnknown):
                _iid_ = IID_IActivateAudioInterfaceCompletionHandler
                _methods_ = [
                    COMMETHOD([], ctypes.HRESULT, "ActivateCompleted",
                              (["in"], POINTER(IActivateAudioInterfaceAsyncOperation), "activateOperation")),
                ]

            class IAgileObject(IUnknown):
                _iid_ = IID_IAgileObject
                _methods_ = []

            done_evt = threading.Event()
            holder: List[Optional[IUnknown]] = [None]
            hr_holder: List[int] = [-1]

            class _Handler(comtypes.COMObject):
                _com_interfaces_ = [IActivateAudioInterfaceCompletionHandler, IAgileObject]

                def ActivateCompleted(self, op):
                    try:
                        act_hr, unk = op.GetActivateResult()
                        hr_holder[0] = int(act_hr)
                        holder[0] = unk
                    except Exception:
                        hr_holder[0] = -1
                    finally:
                        done_evt.set()
                    return 0

            params = AUDIOCLIENT_ACTIVATION_PARAMS(
                ActivationType=AUDIOCLIENT_ACTIVATION_TYPE_PROCESS_LOOPBACK,
                ProcessLoopbackParams=AUDIOCLIENT_PROCESS_LOOPBACK_PARAMS(
                    TargetProcessId=int(target_pid),
                    ProcessLoopbackMode=PROCESS_LOOPBACK_MODE_INCLUDE_TARGET_PROCESS_TREE,
                ),
            )
            prop = PROPVARIANT_BLOB(
                vt=VT_BLOB,
                blob=BLOB(cbSize=sizeof(params), pBlobData=ctypes.addressof(params)),
            )

            mmdevapi = ctypes.windll.mmdevapi
            mmdevapi.ActivateAudioInterfaceAsync.argtypes = [
                ctypes.c_wchar_p,
                POINTER(GUID),
                POINTER(PROPVARIANT_BLOB),
                POINTER(IActivateAudioInterfaceCompletionHandler),
                POINTER(POINTER(IActivateAudioInterfaceAsyncOperation)),
            ]
            mmdevapi.ActivateAudioInterfaceAsync.restype = ctypes.HRESULT

            handler = _Handler()
            op_ptr = POINTER(IActivateAudioInterfaceAsyncOperation)()
            mmdevapi.ActivateAudioInterfaceAsync(
                VIRTUAL_AUDIO_DEVICE_PROCESS_LOOPBACK,
                byref(IID_IAudioClient),
                byref(prop),
                handler.QueryInterface(IActivateAudioInterfaceCompletionHandler),
                byref(op_ptr),
            )

            if not done_evt.wait(timeout=1.2) or holder[0] is None or hr_holder[0] < 0:
                self.status = "Process loopback activation failed"
                ready_evt.set()
                return

            audio_client = holder[0].QueryInterface(IAudioClient)
            wfx = WAVEFORMATEX(
                wFormatTag=WAVE_FORMAT_IEEE_FLOAT,
                nChannels=self.channels,
                nSamplesPerSec=self.sample_rate,
                wBitsPerSample=32,
                nBlockAlign=self.channels * 4,
                nAvgBytesPerSec=self.sample_rate * self.channels * 4,
                cbSize=0,
            )
            flags = (
                AUDCLNT_STREAMFLAGS_LOOPBACK
                | AUDCLNT_STREAMFLAGS_AUTOCONVERTPCM
                | AUDCLNT_STREAMFLAGS_SRC_DEFAULT_QUALITY
            )
            audio_client.Initialize(AUDCLNT_SHAREMODE_SHARED, flags, 500_000, 0, byref(wfx), None)
            raw_cap = audio_client.GetService(byref(IID_IAudioCaptureClient))
            capture_client = cast(raw_cap, POINTER(IAudioCaptureClient))
            audio_client.Start()

            self.status = f"App Audio: {self.process_name}"
            ok_flag[0] = True
            ready_evt.set()

            AUDCLNT_BUFFERFLAGS_SILENT = 0x2
            while not self._stop_event.is_set():
                pkt = capture_client.GetNextPacketSize()
                if pkt == 0:
                    self._stop_event.wait(0.008)
                    continue
                while pkt > 0 and not self._stop_event.is_set():
                    data_ptr, n_frames, bflags, _devpos, _qpc = capture_client.GetBuffer()
                    try:
                        if n_frames > 0:
                            if bflags & AUDCLNT_BUFFERFLAGS_SILENT or not data_ptr:
                                arr = np.zeros((n_frames, self.channels), dtype=np.float32)
                            else:
                                n_floats = int(n_frames) * self.channels
                                buf = (ctypes.c_float * n_floats).from_address(int(data_ptr))
                                arr = np.ctypeslib.as_array(buf).reshape(n_frames, self.channels).copy()
                            self._on_samples(arr)
                    finally:
                        capture_client.ReleaseBuffer(n_frames)
                    pkt = capture_client.GetNextPacketSize()
        except Exception as exc:
            self.status = f"App capture fallback: {exc}"
            if not ready_evt.is_set():
                ready_evt.set()
        finally:
            if audio_client is not None:
                try:
                    audio_client.Stop()
                except Exception:
                    pass
            try:
                import comtypes  # type: ignore

                comtypes.CoUninitialize()
            except Exception:
                pass
            self.active = False

    def stop(self) -> None:
        self._stop_event.set()
        t = self._thread
        self._thread = None
        if t is not None and t.is_alive():
            t.join(timeout=1.2)
        self.active = False
