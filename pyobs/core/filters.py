"""Real-time BGRA video filter pipeline (Chroma Key, Color Correction, Blur, etc.)."""

from __future__ import annotations

from typing import List, Tuple

import cv2
import numpy as np

from pyobs.models import FilterConfig, FilterType


def parse_hex_color_bgr(hex_color: str) -> Tuple[int, int, int]:
    """Parse '#RRGGBB' into (B, G, R) 0..255 tuple."""
    s = (hex_color or "#00ff00").strip().lstrip("#")
    if len(s) == 3:
        s = "".join(c * 2 for c in s)
    if len(s) != 6:
        return (0, 255, 0)
    try:
        r = int(s[0:2], 16)
        g = int(s[2:4], 16)
        b = int(s[4:6], 16)
        return (b, g, r)
    except ValueError:
        return (0, 255, 0)


def apply_chroma_key(frame_bgra: np.ndarray, params: dict) -> np.ndarray:
    """Apply YCbCr-based chroma key (green/blue/custom screen) with smooth alpha and spill reduction."""
    if frame_bgra.size == 0:
        return frame_bgra

    key_bgr = parse_hex_color_bgr(params.get("key_color", "#00ff00"))
    similarity = float(params.get("similarity", 40))       # 1..100
    smoothness = float(params.get("smoothness", 12))       # 0..100
    spill = float(params.get("spill_reduction", 35))       # 0..100

    out = frame_bgra.copy()
    bgr = out[:, :, :3]

    # Convert BGR -> YCrCb for illumination-invariant chroma distance
    ycrcb = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb).astype(np.float32)
    key_pixel = np.uint8([[list(key_bgr)]])
    key_ycrcb = cv2.cvtColor(key_pixel, cv2.COLOR_BGR2YCrCb).astype(np.float32)[0, 0]

    d_cr = ycrcb[:, :, 1] - key_ycrcb[1]
    d_cb = ycrcb[:, :, 2] - key_ycrcb[2]
    dist = np.sqrt(d_cr * d_cr + d_cb * d_cb)

    # Map similarity (1..100) and smoothness (0..100) to CbCr distance thresholds
    sim_thresh = max(1.0, similarity * 1.45)
    smooth_band = max(1.0, smoothness * 1.25)

    alpha_mask = np.clip((dist - sim_thresh) / smooth_band, 0.0, 1.0)

    # Combine with existing alpha channel
    orig_alpha = out[:, :, 3].astype(np.float32) / 255.0
    final_alpha = np.clip(orig_alpha * alpha_mask, 0.0, 1.0)
    out[:, :, 3] = (final_alpha * 255.0).astype(np.uint8)

    # Spill reduction: desaturate pixels close to the key color
    if spill > 0.0:
        spill_band = sim_thresh + smooth_band * 1.8 + (spill * 0.9)
        spill_factor = np.clip((dist - sim_thresh) / max(1.0, spill_band - sim_thresh), 0.0, 1.0)
        strength = min(1.0, spill / 100.0)
        desat_weight = (1.0 - spill_factor) * strength
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
        bgr_f = bgr.astype(np.float32)
        for c in range(3):
            bgr_f[:, :, c] = bgr_f[:, :, c] * (1.0 - desat_weight) + gray * desat_weight
        out[:, :, :3] = np.clip(bgr_f, 0, 255).astype(np.uint8)

    return out


def apply_color_correction(frame_bgra: np.ndarray, params: dict) -> np.ndarray:
    """Apply brightness, contrast, saturation, gamma, hue shift, and opacity."""
    if frame_bgra.size == 0:
        return frame_bgra

    brightness = float(params.get("brightness", 0.0))      # -1..1
    contrast = float(params.get("contrast", 1.0))          # 0..3
    saturation = float(params.get("saturation", 1.0))      # 0..3
    gamma = max(0.1, float(params.get("gamma", 1.0)))      # 0.2..3
    hue_shift = float(params.get("hue_shift", 0.0))        # -180..180
    opacity = float(params.get("opacity", 1.0))            # 0..1

    out = frame_bgra.copy()
    bgr = out[:, :, :3].astype(np.float32)

    # Contrast around midpoint 127.5 + brightness offset
    if contrast != 1.0 or brightness != 0.0:
        bgr = (bgr - 127.5) * contrast + 127.5 + (brightness * 255.0)
        bgr = np.clip(bgr, 0.0, 255.0)

    # Gamma correction
    if abs(gamma - 1.0) > 1e-3:
        inv_gamma = 1.0 / gamma
        bgr = np.power(bgr / 255.0, inv_gamma) * 255.0

    bgr_u8 = np.clip(bgr, 0, 255).astype(np.uint8)

    # Saturation and hue shift in HSV
    if abs(saturation - 1.0) > 1e-3 or abs(hue_shift) > 0.5:
        hsv = cv2.cvtColor(bgr_u8, cv2.COLOR_BGR2HSV).astype(np.float32)
        if abs(hue_shift) > 0.5:
            # OpenCV hue range is 0..179 (2 deg per step)
            hsv[:, :, 0] = (hsv[:, :, 0] + (hue_shift / 2.0)) % 180.0
        if abs(saturation - 1.0) > 1e-3:
            hsv[:, :, 1] = np.clip(hsv[:, :, 1] * saturation, 0.0, 255.0)
        bgr_u8 = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

    out[:, :, :3] = bgr_u8

    if opacity < 0.999:
        out[:, :, 3] = np.clip(out[:, :, 3].astype(np.float32) * max(0.0, opacity), 0, 255).astype(np.uint8)

    return out


def apply_blur(frame_bgra: np.ndarray, params: dict) -> np.ndarray:
    strength = int(params.get("strength", 9))
    k = max(1, strength)
    if k % 2 == 0:
        k += 1
    if k <= 1:
        return frame_bgra
    return cv2.GaussianBlur(frame_bgra, (k, k), 0)


def apply_sharpen(frame_bgra: np.ndarray, params: dict) -> np.ndarray:
    amount = float(params.get("amount", 1.0))
    if amount <= 0.01:
        return frame_bgra
    out = frame_bgra.copy()
    bgr = out[:, :, :3]
    blurred = cv2.GaussianBlur(bgr, (0, 0), 2.0)
    sharpened = cv2.addWeighted(bgr, 1.0 + amount, blurred, -amount, 0)
    out[:, :, :3] = sharpened
    return out


def apply_crop(frame_bgra: np.ndarray, params: dict) -> np.ndarray:
    h, w = frame_bgra.shape[:2]
    left = max(0, int(params.get("left", 0)))
    right = max(0, int(params.get("right", 0)))
    top = max(0, int(params.get("top", 0)))
    bottom = max(0, int(params.get("bottom", 0)))

    x1 = min(left, w - 2)
    x2 = max(x1 + 2, w - right)
    y1 = min(top, h - 2)
    y2 = max(y1 + 2, h - bottom)
    if x1 == 0 and y1 == 0 and x2 == w and y2 == h:
        return frame_bgra
    return frame_bgra[y1:y2, x1:x2].copy()


def apply_flip(frame_bgra: np.ndarray, params: dict) -> np.ndarray:
    horiz = bool(params.get("horizontal", True))
    vert = bool(params.get("vertical", False))
    if horiz and vert:
        return cv2.flip(frame_bgra, -1)
    if horiz:
        return cv2.flip(frame_bgra, 1)
    if vert:
        return cv2.flip(frame_bgra, 0)
    return frame_bgra


def apply_vignette(frame_bgra: np.ndarray, params: dict) -> np.ndarray:
    strength = float(params.get("strength", 0.45))
    if strength <= 0.01:
        return frame_bgra
    h, w = frame_bgra.shape[:2]
    yy, xx = np.ogrid[:h, :w]
    cy, cx = h / 2.0, w / 2.0
    norm_dist = np.sqrt(((xx - cx) / max(1.0, cx)) ** 2 + ((yy - cy) / max(1.0, cy)) ** 2)
    mask = np.clip(1.0 - (norm_dist ** 2) * strength * 0.65, 0.0, 1.0).astype(np.float32)
    out = frame_bgra.copy()
    out[:, :, :3] = np.clip(out[:, :, :3].astype(np.float32) * mask[:, :, None], 0, 255).astype(np.uint8)
    return out


_FILTER_DISPATCH = {
    FilterType.CHROMA_KEY.value: apply_chroma_key,
    FilterType.COLOR_CORRECTION.value: apply_color_correction,
    FilterType.BLUR.value: apply_blur,
    FilterType.SHARPEN.value: apply_sharpen,
    FilterType.CROP.value: apply_crop,
    FilterType.FLIP.value: apply_flip,
    FilterType.VIGNETTE.value: apply_vignette,
}


def apply_filters(frame_bgra: np.ndarray, filters: List[FilterConfig]) -> np.ndarray:
    """Apply all enabled filters in order to a BGRA frame."""
    result = frame_bgra
    for flt in filters:
        if not flt.enabled:
            continue
        fn = _FILTER_DISPATCH.get(flt.filter_type)
        if fn is not None:
            result = fn(result, flt.params)
    return result
