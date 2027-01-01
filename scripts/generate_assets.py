"""Generate crisp brand icons (PNG, ICO, ICNS) for Studio One using Pillow + NumPy."""

from __future__ import annotations

from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

ROOT = Path(__file__).resolve().parent.parent
ASSETS_DIR = ROOT / "assets"


def render_studio_one_icon(size: int = 1024) -> Image.Image:
    """Render a sleek rounded-square Ember-orange & charcoal Studio One icon."""
    s = size
    # Base transparent canvas
    img = Image.new("RGBA", (s, s), (0, 0, 0, 0))

    # Rounded dark charcoal card background with subtle diagonal sheen
    yy, xx = np.mgrid[0:s, 0:s].astype(np.float32)
    nx = xx / s
    ny = yy / s

    # Deep charcoal gradient (#1b1d23 -> #0f1014) with warm subtle ember glow in bottom-right
    r = 28 - 13 * ny + 22 * np.exp(-((nx - 0.72) ** 2 + (ny - 0.72) ** 2) / 0.24)
    g = 30 - 14 * ny + 8 * np.exp(-((nx - 0.72) ** 2 + (ny - 0.72) ** 2) / 0.24)
    b = 36 - 16 * ny + 3 * np.exp(-((nx - 0.72) ** 2 + (ny - 0.72) ** 2) / 0.24)

    bg_arr = np.stack(
        [np.clip(r, 0, 255), np.clip(g, 0, 255), np.clip(b, 0, 255), np.full_like(r, 255)],
        axis=-1,
    ).astype(np.uint8)
    bg = Image.fromarray(bg_arr, mode="RGBA")

    # Rounded-square mask (iOS/macOS/Windows 11 squircle proportion)
    pad = int(s * 0.06)
    radius = int(s * 0.22)
    mask = Image.new("L", (s, s), 0)
    mdraw = ImageDraw.Draw(mask)
    mdraw.rounded_rectangle([pad, pad, s - pad, s - pad], radius=radius, fill=255)
    img.paste(bg, (0, 0), mask)

    # Subtle outer border stroke on rounded card
    border_layer = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    bdraw = ImageDraw.Draw(border_layer)
    bdraw.rounded_rectangle(
        [pad + 3, pad + 3, s - pad - 3, s - pad - 3],
        radius=radius - 2,
        outline=(255, 255, 255, 26),
        width=max(2, int(s * 0.008)),
    )
    img = Image.alpha_composite(img, border_layer)

    # Soft ember halo behind the center mark
    glow = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    gdraw = ImageDraw.Draw(glow)
    cx, cy = s // 2, s // 2
    halo_r = int(s * 0.29)
    gdraw.ellipse(
        [cx - halo_r, cy - halo_r, cx + halo_r, cy + halo_r],
        fill=(249, 115, 22, 95),
    )
    glow = glow.filter(ImageFilter.GaussianBlur(radius=int(s * 0.07)))
    img = Image.alpha_composite(img, glow)

    # Vibrant Ember Gradient Ring (represents live recording / instant replay ring)
    ring_mask = Image.new("L", (s, s), 0)
    rdraw = ImageDraw.Draw(ring_mask)
    outer_r = int(s * 0.32)
    ring_w = int(s * 0.068)
    rdraw.ellipse(
        [cx - outer_r, cy - outer_r, cx + outer_r, cy + outer_r],
        outline=255,
        width=ring_w,
    )

    # Orange-to-amber gradient fill for the ring (#fb923c -> #ea580c)
    gr = 251 - 17 * ny
    gg = 146 - 58 * ny
    gb = 60 - 48 * ny
    grad_arr = np.stack(
        [np.clip(gr, 0, 255), np.clip(gg, 0, 255), np.clip(gb, 0, 255), np.full_like(gr, 255)],
        axis=-1,
    ).astype(np.uint8)
    grad_img = Image.fromarray(grad_arr, mode="RGBA")
    ring_layer = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    ring_layer.paste(grad_img, (0, 0), ring_mask)
    img = Image.alpha_composite(img, ring_layer)

    # Crisp white rounded Play / Clip triangle inside the ring (exact SDF for smooth corners)
    ax, ay = cx - s * 0.068, cy - s * 0.115
    bx, by = cx + s * 0.118, float(cy)
    dx_t, dy_t = cx - s * 0.068, cy + s * 0.115

    def _sd_triangle(px: np.ndarray, py: np.ndarray) -> np.ndarray:
        pts_xy = [(ax, ay), (bx, by), (dx_t, dy_t)]
        d_sq = np.full_like(px, 1e18)
        s_sign = np.full_like(px, -1e18)
        for i in range(3):
            x0, y0 = pts_xy[i]
            x1, y1 = pts_xy[(i + 1) % 3]
            ex, ey = x1 - x0, y1 - y0
            vx, vy = px - x0, py - y0
            t = np.clip((vx * ex + vy * ey) / (ex * ex + ey * ey), 0.0, 1.0)
            pqx, pqy = vx - ex * t, vy - ey * t
            d_sq = np.minimum(d_sq, pqx * pqx + pqy * pqy)
            cross = vx * ey - vy * ex
            s_sign = np.maximum(s_sign, cross)
        # Inside triangle if all cross products have same sign (clockwise in image coords -> cross <= 0)
        sign = np.where(s_sign <= 0.0, -1.0, 1.0)
        return sign * np.sqrt(d_sq)

    corner_r = s * 0.024
    sdf = _sd_triangle(xx, yy) - corner_r
    alpha = np.clip(0.5 - sdf / 1.5, 0.0, 1.0) * 250.0
    tri_arr = np.zeros((s, s, 4), dtype=np.uint8)
    tri_arr[..., 0] = 255
    tri_arr[..., 1] = 255
    tri_arr[..., 2] = 255
    tri_arr[..., 3] = alpha.astype(np.uint8)
    img = Image.alpha_composite(img, Image.fromarray(tri_arr, mode="RGBA"))

    # Small glowing live REC dot at top-right of the card
    dot_layer = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    ddraw = ImageDraw.Draw(dot_layer)
    dx, dy = int(s * 0.77), int(s * 0.23)
    dr = int(s * 0.042)
    ddraw.ellipse([dx - dr, dy - dr, dx + dr, dy + dr], fill=(239, 68, 68, 255))
    img = Image.alpha_composite(img, dot_layer)

    return img


def main() -> None:
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    master = render_studio_one_icon(1024)

    png_path = ASSETS_DIR / "studio_one.png"
    master.resize((512, 512), Image.Resampling.LANCZOS).save(png_path, format="PNG")
    print(f"Wrote {png_path}")

    ico_path = ASSETS_DIR / "studio_one.ico"
    master.save(
        ico_path,
        format="ICO",
        sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)],
    )
    print(f"Wrote {ico_path}")

    try:
        icns_path = ASSETS_DIR / "studio_one.icns"
        master.save(icns_path, format="ICNS")
        print(f"Wrote {icns_path}")
    except Exception as exc:
        print(f"ICNS generation skipped ({exc}); macOS PyInstaller will convert studio_one.png")


if __name__ == "__main__":
    main()
