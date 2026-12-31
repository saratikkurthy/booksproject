"""Photographic scene backdrops + cinematic overlays (no cartoon shapes).

Used when no user photo and no local AI image model is available: fractal
clouds, atmospheric haze, textured ridges, mist, water light and bokeh,
finished with film grain + vignette.  It is a photographic *atmosphere*,
not people acting -- the pipeline logs that honestly and prefers, in
order, user photos, then local AI photoreal images, then this backdrop.
"""
from __future__ import annotations
import math, random
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from .art import font, wrap_text

# mood -> (sky top, sky horizon, sun, far ridge, near ridge, water)
MOODS = {
    "cinematic": ((38, 62, 110), (246, 178, 96), (255, 214, 140), (92, 104, 118), (38, 56, 48), (70, 110, 140)),
    "temple":    ((30, 40, 96), (250, 170, 80), (255, 205, 110), (96, 88, 104), (42, 50, 44), (66, 96, 128)),
    "nature":    ((86, 150, 205), (214, 238, 214), (255, 240, 190), (110, 150, 130), (44, 92, 58), (80, 150, 180)),
    "night":     ((6, 10, 34), (40, 52, 104), (235, 240, 255), (34, 44, 74), (12, 20, 36), (22, 40, 74)),
    "minimal":   ((196, 200, 206), (246, 236, 214), (255, 226, 170), (168, 164, 150), (104, 102, 88), (150, 164, 170)),
    "kids":      ((86, 150, 205), (214, 238, 214), (255, 240, 190), (110, 150, 130), (44, 92, 58), (80, 150, 180)),
}

NIGHT_WORDS = ("రాత్రి", "చీకటి", "నక్షత్ర", "night", "dark", "stars", "moon", "చంద్ర")
DAWN_WORDS = ("ఉదయం", "సూర్యోదయం", "తెల్లవార", "dawn", "sunrise", "morning")
DUSK_WORDS = ("సాయంత్రం", "సూర్యాస్తమయం", "dusk", "sunset", "evening")
WATER_WORDS = ("నది", "సరస్సు", "నీరు", "సముద్రం", "river", "lake", "water", "sea", "pond")
LIGHT_WORDS = ("దీప", "వెలుగు", "జ్యోతి", "lamp", "diya", "light", "flame")


def _fbm(w: int, h: int, rng: np.random.Generator, octaves: int = 5) -> np.ndarray:
    """Fractal value noise in [0,1], shape (h,w)."""
    out = np.zeros((h, w), dtype=np.float32)
    amp, total = 1.0, 0.0
    for o in range(octaves):
        gw, gh = max(2, 3 * 2 ** o), max(2, 2 * 2 ** o)
        small = rng.random((gh, gw)).astype(np.float32)
        img = Image.fromarray((small * 255).astype(np.uint8)).resize(
            (w, h), Image.BICUBIC).filter(ImageFilter.GaussianBlur(2))
        out += np.asarray(img, dtype=np.float32) / 255.0 * amp
        total += amp
        amp *= 0.55
    out /= total
    lo, hi = out.min(), out.max()
    return (out - lo) / max(1e-6, hi - lo)


def _ridge(w: int, rng: np.random.Generator) -> np.ndarray:
    """1-D fractal ridge line in [0,1]."""
    out = np.zeros(w, dtype=np.float32)
    amp, total = 1.0, 0.0
    for o in range(5):
        n = 3 * 2 ** o
        pts = rng.random(n).astype(np.float32)
        out += np.interp(np.linspace(0, n - 1, w), np.arange(n), pts) * amp
        total += amp
        amp *= 0.55
    out /= total
    return (out - out.min()) / max(1e-6, out.max() - out.min())


def _blend(base: np.ndarray, color, alpha: np.ndarray) -> np.ndarray:
    c = np.array(color, dtype=np.float32)
    a = alpha[..., None]
    return base * (1 - a) + c * a


def render_backdrop(w: int, h: int, style: str = "cinematic", seed: int = 1,
                    visual_hint: str = "", narration: str = "") -> Image.Image:
    text = f"{visual_hint} {narration}"
    mood = style if style in MOODS else "cinematic"
    if any(k in text for k in NIGHT_WORDS):
        mood = "night"
    elif mood == "night":
        mood = "cinematic"
    sky_top, sky_hor, sun_col, far_col, near_col, water_col = MOODS[mood]
    if any(k in text for k in DAWN_WORDS) and mood != "night":
        sky_top, sky_hor = (70, 96, 150), (252, 196, 130)
    if any(k in text for k in DUSK_WORDS) and mood != "night":
        sky_top, sky_hor = (52, 52, 110), (246, 140, 84)

    rng = np.random.default_rng(seed * 104729 + 17)
    yy = np.linspace(0, 1, h, dtype=np.float32)[:, None] * np.ones((1, w), np.float32)
    horizon = 0.66
    t = np.clip(yy / horizon, 0, 1)[..., None]
    img = (np.array(sky_top, np.float32) * (1 - t) + np.array(sky_hor, np.float32) * t)

    # sun / moon glow (soft radial, photographic)
    sx, sy = w * float(rng.uniform(0.62, 0.82)), h * (0.20 if mood == "night" else 0.52)
    xx = np.linspace(0, 1, w, dtype=np.float32)[None, :] * np.ones((h, 1), np.float32)
    dist = np.sqrt(((xx - sx / w) * w / h) ** 2 + (yy - sy / h) ** 2)
    glow = np.exp(-dist * (5.5 if mood == "night" else 3.2)).astype(np.float32)
    img = _blend(img, sun_col, np.clip(glow * 0.85, 0, 1))
    disc = np.clip(1 - dist / (0.035 if mood == "night" else 0.055), 0, 1) ** 1.5
    img = _blend(img, (255, 252, 240), disc.astype(np.float32))

    # fractal clouds, lit from the sun side
    clouds = _fbm(w, h, rng, 6)
    cloud_a = np.clip((clouds - 0.52) * 2.6, 0, 1) * np.clip(1 - yy / (horizon + 0.12), 0, 1)
    cloud_a = np.asarray(Image.fromarray((cloud_a * 255).astype(np.uint8)).filter(
        ImageFilter.GaussianBlur(max(2, w // 220))), np.float32) / 255.0
    lit = np.clip(glow * 1.4, 0, 1)
    cloud_col = (np.array((238, 240, 246), np.float32) * (1 - lit[..., None])
                 + np.array(sun_col, np.float32) * lit[..., None])
    if mood == "night":
        cloud_col *= 0.35
    img = img * (1 - cloud_a[..., None] * 0.8) + cloud_col * (cloud_a[..., None] * 0.8)

    if mood == "night":  # soft stars
        stars = (rng.random((h, w)) > 0.9993) & (yy < 0.55)
        img[stars] = np.maximum(img[stars], 210)

    # ridges with atmospheric haze + texture (no hard cartoon outline:
    # edges are blurred and colours hazed toward the sky)
    texture = _fbm(w, h, rng, 6)
    for base, amp, col, haze, tex_amt in (
            (horizon, 0.16, far_col, 0.55, 0.16),
            (0.80, 0.13, near_col, 0.22, 0.38)):
        ridge = base - _ridge(w, rng) * amp
        mask = (yy > ridge[None, :]).astype(np.float32)
        mask = np.asarray(Image.fromarray((mask * 255).astype(np.uint8)).filter(
            ImageFilter.GaussianBlur(max(1, w // 640))), np.float32) / 255.0
        hazed = tuple(int(c * (1 - haze) + s * haze) for c, s in zip(col, sky_hor))
        layer = np.ones((h, w, 3), np.float32) * np.array(hazed, np.float32)
        layer *= (0.82 + texture[..., None] * tex_amt * 2)
        # slope light: brighter where texture rises
        layer *= (0.90 + np.gradient(texture, axis=0)[..., None] * 3.4)
        fine = rng.normal(0, 1.8, (h, w)).astype(np.float32)
        layer += fine[..., None]
        img = img * (1 - mask[..., None]) + np.clip(layer, 0, 255) * mask[..., None]
        # mist band along the ridge
        mist = np.exp(-np.abs(yy - ridge[None, :]) * 22) * (0.35 if mood != "night" else 0.18)
        img = _blend(img, sky_hor, mist.astype(np.float32))

    # water foreground with sun glitter path
    if any(k in text for k in WATER_WORDS) or mood in ("cinematic", "temple"):
        wy = 0.86
        mask = np.clip((yy - wy) / 0.05, 0, 1).astype(np.float32)
        streak = _fbm(w, max(8, h // 6), rng, 4)
        streak = np.asarray(Image.fromarray((streak * 255).astype(np.uint8)).resize((w, h)))
        streak = np.asarray(Image.fromarray(streak).filter(
            ImageFilter.GaussianBlur((max(4, w // 90), 1))), np.float32) / 255.0
        water = np.ones((h, w, 3), np.float32) * np.array(water_col, np.float32)
        water *= (0.75 + streak[..., None] * 0.6)
        glitter = np.exp(-np.abs(xx - sx / w) * 9) * np.clip((yy - wy) * 6, 0, 1)
        water = _blend(water, sun_col, np.clip(glitter * (0.25 + streak * 0.75), 0, 1).astype(np.float32))
        img = img * (1 - mask[..., None]) + water * mask[..., None]

    # warm bokeh lights (diyas / village lights) -- soft, out of focus
    if any(k in text for k in LIGHT_WORDS) or mood == "night":
        layer = Image.new("RGB", (w, h), (0, 0, 0))
        d = ImageDraw.Draw(layer)
        r = random.Random(seed * 31 + 5)
        for _ in range(46):
            cx, cy = r.uniform(0.04, 0.96) * w, r.uniform(0.72, 0.97) * h
            rad = r.uniform(3, 15) * (w / 1280)
            warm = (255, int(r.uniform(170, 215)), int(r.uniform(80, 130)))
            d.ellipse([cx - rad, cy - rad, cx + rad, cy + rad], fill=warm)
        layer = layer.filter(ImageFilter.GaussianBlur(max(3, w // 160)))
        img = np.clip(img + np.asarray(layer, np.float32) * 0.9, 0, 255)

    out = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))
    from PIL import ImageEnhance
    out = out.filter(ImageFilter.UnsharpMask(radius=2, percent=65, threshold=2))
    return ImageEnhance.Color(out).enhance(1.06)


def cover_crop(img: Image.Image, w: int, h: int) -> Image.Image:
    """Resize+crop a photo/AI image to exactly w x h (no distortion)."""
    img = img.convert("RGB")
    scale = max(w / img.width, h / img.height)
    nw, nh = max(w, int(img.width * scale + 0.5)), max(h, int(img.height * scale + 0.5))
    img = img.resize((nw, nh), Image.LANCZOS)
    x, y = (nw - w) // 2, (nh - h) // 2
    return img.crop((x, y, x + w, y + h))


def cinematic_overlay(w: int, h: int, title: str = "", subtitle: str = "",
                      big: bool = False, footer: str = "") -> Image.Image:
    """Film-style text: bottom gradient scrim + white Telugu text, no boxes."""
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    unit = min(w, h)
    if big:
        # darken whole frame slightly, centred title with soft shadow
        d.rectangle([0, 0, w, h], fill=(8, 10, 24, 92))
        fnt = font(int(unit * 0.088), bold=True, serif=True)
        lines = wrap_text(d, title, fnt, int(w * 0.86))
        lh = int(unit * 0.12)
        y = h // 2 - lh * len(lines) // 2
        for line in lines:
            tw = d.textlength(line, font=fnt)
            d.text(((w - tw) / 2 + 2, y + 3), line, font=fnt, fill=(0, 0, 0, 170))
            d.text(((w - tw) / 2, y), line, font=fnt, fill=(255, 250, 235, 255))
            y += lh
        # thin gold rule under title
        rw = int(w * 0.16)
        d.rectangle([w / 2 - rw / 2, y + unit * 0.02, w / 2 + rw / 2, y + unit * 0.02 + 3],
                    fill=(232, 184, 96, 255))
        if footer:
            ff = font(int(unit * 0.04))
            tw = d.textlength(footer, font=ff)
            d.text(((w - tw) / 2, y + unit * 0.055), footer, font=ff, fill=(240, 226, 196, 235))
        return img
    if title:
        fnt = font(int(unit * 0.046), bold=True, serif=True)
        lines = wrap_text(d, title, fnt, int(w * 0.88))[:2]
        lh = int(unit * 0.064)
        # top scrim
        scrim_h = int(h * 0.04 + lh * len(lines) + unit * 0.05)
        grad = np.zeros((scrim_h, w), np.uint8)
        grad[:] = ((1 - np.linspace(0, 1, scrim_h)) ** 1.4 * 150).astype(np.uint8)[:, None]
        img.alpha_composite(Image.merge("RGBA", (
            Image.new("L", (w, scrim_h), 6), Image.new("L", (w, scrim_h), 8),
            Image.new("L", (w, scrim_h), 20), Image.fromarray(grad))), (0, 0))
        y = int(h * 0.035)
        for line in lines:
            tw = d.textlength(line, font=fnt)
            d.text(((w - tw) / 2 + 2, y + 2), line, font=fnt, fill=(0, 0, 0, 180))
            d.text(((w - tw) / 2, y), line, font=fnt, fill=(255, 250, 235, 255))
            y += lh
    if subtitle:
        fnt = font(int(unit * 0.045))
        lines = wrap_text(d, subtitle, fnt, int(w * 0.88))[:4]
        lh = int(unit * 0.064)
        box_h = lh * len(lines)
        scrim_h = int(box_h + h * 0.09)
        grad = np.zeros((scrim_h, w), np.uint8)
        grad[:] = (np.linspace(0, 1, scrim_h) ** 1.4 * 185).astype(np.uint8)[:, None]
        img.alpha_composite(Image.merge("RGBA", (
            Image.new("L", (w, scrim_h), 4), Image.new("L", (w, scrim_h), 6),
            Image.new("L", (w, scrim_h), 16), Image.fromarray(grad))), (0, h - scrim_h))
        y = h - int(h * 0.04) - box_h
        for line in lines:
            tw = d.textlength(line, font=fnt)
            d.text(((w - tw) / 2 + 2, y + 2), line, font=fnt, fill=(0, 0, 0, 190))
            d.text(((w - tw) / 2, y), line, font=fnt, fill=(255, 255, 255, 255))
            y += lh
    return img


def mist_layer(w: int, h: int, seed: int = 3) -> Image.Image:
    """Large soft drifting mist (RGBA), wider than frame for parallax pan."""
    rng = np.random.default_rng(seed * 7717)
    noise = _fbm(w, h, rng, 5)
    yy = np.linspace(0, 1, h, dtype=np.float32)[:, None]
    alpha = np.clip((noise - 0.45) * 1.8, 0, 1) * np.exp(-np.abs(yy - 0.72) * 4.5)
    a = Image.fromarray((alpha * 105).astype(np.uint8)).filter(
        ImageFilter.GaussianBlur(max(6, w // 90)))
    return Image.merge("RGBA", (Image.new("L", (w, h), 246), Image.new("L", (w, h), 240),
                                Image.new("L", (w, h), 228), a))


def grain_tiles(w: int, h: int, count: int = 8, seed: int = 11) -> list[Image.Image]:
    """Subtle film-grain tiles cycled per frame."""
    rng = np.random.default_rng(seed)
    tiles = []
    small_w, small_h = max(160, w // 4), max(90, h // 4)
    for _ in range(count):
        noise = rng.normal(128, 26, (small_h, small_w)).clip(0, 255).astype(np.uint8)
        tile = Image.fromarray(noise).resize((w, h), Image.BILINEAR)
        tiles.append(Image.merge("RGBA", (tile, tile, tile,
                                          Image.new("L", (w, h), 14))))
    return tiles


def bokeh_sprite(size: int = 64) -> Image.Image:
    """One soft out-of-focus light disc, pasted at varying scale/alpha."""
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    dist = np.sqrt((xx - size / 2) ** 2 + (yy - size / 2) ** 2) / (size / 2)
    alpha = np.clip(1 - dist, 0, 1) ** 2 * 255
    return Image.merge("RGBA", (Image.new("L", (size, size), 255),
                                Image.new("L", (size, size), 214),
                                Image.new("L", (size, size), 150),
                                Image.fromarray(alpha.astype(np.uint8))))
