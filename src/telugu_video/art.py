"""Procedural animated-scene artwork (no external images, fully local).

Each scene gets a layered illustration: sky gradient, sun/moon, hills,
river, temple silhouette, trees, diyas, lotus, birds/stars and simple
character silhouettes. ffmpeg adds Ken Burns motion + sparkle overlay;
title/subtitle text is a separate transparent overlay so Telugu shaping
stays crisp (Pillow + libraqm) and does not zoom.
"""
from __future__ import annotations
import math, random
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont, ImageFilter

ROOT = Path(__file__).resolve().parents[2]
FONT_DIRS = [ROOT / "fonts", Path("/usr/share/fonts/truetype/noto")]

STYLES = {
    "temple":  dict(sky=((24, 32, 84), (245, 166, 66)), hill=(46, 64, 52), hill2=(30, 46, 40),
                    accent=(255, 205, 92), ink=(255, 248, 230), card=(20, 18, 40, 205), motif="temple"),
    "nature":  dict(sky=((110, 190, 235), (225, 248, 220)), hill=(74, 140, 84), hill2=(46, 104, 62),
                    accent=(255, 214, 90), ink=(18, 42, 28), card=(255, 255, 255, 215), motif="river"),
    "night":   dict(sky=((8, 12, 44), (52, 62, 130)), hill=(22, 30, 58), hill2=(14, 20, 42),
                    accent=(255, 226, 150), ink=(240, 242, 255), card=(10, 12, 34, 215), motif="night"),
    "kids":    dict(sky=((90, 200, 250), (255, 240, 190)), hill=(110, 200, 110), hill2=(70, 165, 90),
                    accent=(255, 110, 140), ink=(40, 30, 80), card=(255, 255, 255, 220), motif="kids"),
    "minimal": dict(sky=((250, 246, 235), (240, 228, 200)), hill=(214, 196, 160), hill2=(190, 168, 128),
                    accent=(176, 120, 40), ink=(70, 50, 25), card=(255, 252, 244, 225), motif="minimal"),
}


def font(size: int, bold: bool = False, serif: bool = False) -> ImageFont.FreeTypeFont:
    names = []
    if serif:
        names = ["NotoSerifTelugu-Bold.ttf" if bold else "NotoSerifTelugu-Regular.ttf"]
    names += ["NotoSansTelugu-Bold.ttf" if bold else "NotoSansTelugu-Regular.ttf"]
    for d in FONT_DIRS:
        for n in names:
            p = d / n
            if p.exists():
                return ImageFont.truetype(str(p), size)
    # system fallbacks (Mac/Windows)
    for p in ["/System/Library/Fonts/KohinoorTelugu.ttc", "C:/Windows/Fonts/Nirmala.ttf",
              "C:/Windows/Fonts/gautami.ttf"]:
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def _lerp(a, b, t):
    return tuple(int(a[i] + (b[i] - a[i]) * t) for i in range(3))


def _gradient(w, h, top, bottom):
    img = Image.new("RGB", (w, h))
    d = ImageDraw.Draw(img)
    for y in range(h):
        d.line([(0, y), (w, y)], fill=_lerp(top, bottom, y / max(1, h - 1)))
    return img


def _temple(d, cx, base, s, color, accent):
    # gopuram: stacked tapering tiers + finial + doorway glow
    tiers = 6
    for i in range(tiers):
        tw = s * (1.0 - i * 0.13); th = s * 0.16
        y = base - (i + 1) * th
        d.polygon([(cx - tw / 2, base - i * th), (cx + tw / 2, base - i * th),
                   (cx + tw * 0.38, y), (cx - tw * 0.38, y)], fill=color)
        for k in range(-2, 3):
            d.ellipse([cx + k * tw / 6 - 3, y + th * 0.35, cx + k * tw / 6 + 3, y + th * 0.35 + 6], fill=accent)
    top = base - tiers * s * 0.16
    d.polygon([(cx - s * 0.06, top), (cx + s * 0.06, top), (cx, top - s * 0.22)], fill=accent)
    d.ellipse([cx - 5, top - s * 0.26, cx + 5, top - s * 0.26 + 10], fill=accent)
    dw, dh = s * 0.20, s * 0.34
    d.rounded_rectangle([cx - dw / 2, base - dh, cx + dw / 2, base], radius=int(dw / 2), fill=accent)


def _tree(d, x, base, s, color, leaf):
    d.polygon([(x - s * 0.05, base), (x + s * 0.05, base), (x + s * 0.02, base - s * 0.55),
               (x - s * 0.02, base - s * 0.55)], fill=color)
    for dx, dy, r in [(0, -0.78, 0.34), (-0.24, -0.62, 0.25), (0.24, -0.62, 0.25)]:
        d.ellipse([x + dx * s - r * s, base + dy * s - r * s, x + dx * s + r * s, base + dy * s + r * s], fill=leaf)


def _person(d, x, base, s, color, accent, pose=0):
    # simple dignified silhouette: head, torso robe, arm
    hr = s * 0.11
    d.ellipse([x - hr, base - s, x + hr, base - s + 2 * hr], fill=color)
    d.polygon([(x - s * 0.20, base), (x + s * 0.20, base), (x + s * 0.11, base - s * 0.72),
               (x - s * 0.11, base - s * 0.72)], fill=color)
    d.line([(x - s * 0.11, base - s * 0.66), (x + s * 0.11, base - s * 0.40)], fill=accent, width=max(3, int(s * 0.035)))
    arm_y = base - s * (0.62 if pose % 2 == 0 else 0.48)
    d.line([(x + s * 0.10, base - s * 0.68), (x + s * 0.34, arm_y)], fill=color, width=max(4, int(s * 0.06)))
    d.line([(x - s * 0.10, base - s * 0.68), (x - s * 0.30, base - s * 0.42)], fill=color, width=max(4, int(s * 0.06)))


def _diya(d, x, y, s, accent):
    d.polygon([(x - s, y), (x + s, y), (x + s * 0.55, y + s * 0.55), (x - s * 0.55, y + s * 0.55)], fill=(120, 60, 30))
    d.ellipse([x - s * 0.22, y - s * 0.85, x + s * 0.22, y - s * 0.05], fill=accent)
    d.ellipse([x - s * 0.10, y - s * 0.55, x + s * 0.10, y - s * 0.05], fill=(255, 246, 200))


def render_scene(w: int, h: int, style: str, seed: int, visual_hint: str = "") -> Image.Image:
    st = STYLES.get(style, STYLES["temple"])
    rng = random.Random(seed * 7919 + 13)
    img = _gradient(w, h, st["sky"][0], st["sky"][1])
    d = ImageDraw.Draw(img, "RGBA")
    horizon = int(h * 0.72)
    # sun / moon with glow
    sx, sy = int(w * rng.uniform(0.68, 0.84)), int(h * rng.uniform(0.16, 0.28))
    r = int(min(w, h) * 0.075)
    for gr, alpha in [(r * 3, 36), (r * 2, 60), (r, 255)]:
        col = st["accent"] + (alpha,) if alpha < 255 else (255, 240, 200)
        d.ellipse([sx - gr, sy - gr, sx + gr, sy + gr], fill=col)
    if st["motif"] == "night":
        for _ in range(140):
            x, y = rng.randrange(w), rng.randrange(int(h * 0.55))
            rr = rng.choice([1, 1, 2])
            d.ellipse([x - rr, y - rr, x + rr, y + rr], fill=(255, 255, 255, rng.randrange(120, 255)))
    # birds
    for _ in range(5):
        bx, by, bs = rng.uniform(0.08, 0.6) * w, rng.uniform(0.10, 0.32) * h, rng.uniform(10, 20)
        d.arc([bx - bs, by - bs * 0.5, bx, by + bs * 0.5], 200, 340, fill=(30, 30, 40, 200), width=3)
        d.arc([bx, by - bs * 0.5, bx + bs, by + bs * 0.5], 200, 340, fill=(30, 30, 40, 200), width=3)
    # hills (two layers)
    for layer, (col, amp, base_y) in enumerate([(st["hill"], 0.10, horizon), (st["hill2"], 0.06, int(h * 0.84))]):
        pts = [(0, h)]
        for x in range(0, w + 40, 40):
            pts.append((x, base_y - abs(math.sin(x / w * math.pi * (1.6 + layer) + seed)) * h * amp))
        pts.append((w, h))
        d.polygon(pts, fill=col)
    ground = int(h * 0.90)
    # river band
    if st["motif"] in ("river", "temple", "kids"):
        d.polygon([(0, h), (w * 0.30, ground), (w * 0.52, ground), (w * 0.78, h)],
                  fill=(90, 170, 220, 170))
        for i in range(7):
            yy = ground + (h - ground) * (i + 1) / 8
            d.line([(w * (0.34 + i * 0.012), yy), (w * (0.50 + i * 0.02), yy)], fill=(255, 255, 255, 130), width=3)
    # temple + trees + people (position varies per scene)
    dark = tuple(max(0, c - 25) for c in st["hill2"])
    if st["motif"] in ("temple", "night", "minimal"):
        _temple(d, int(w * rng.uniform(0.22, 0.34)), ground, min(w, h) * 0.52, dark, st["accent"])
    for tx in (0.08, 0.90, 0.80):
        _tree(d, int(w * tx), ground, min(w, h) * rng.uniform(0.30, 0.42), (70, 48, 30), st["hill"])
    people = 1 + (seed % 3)
    for i in range(people):
        _person(d, int(w * (0.58 + i * 0.11)), ground, min(w, h) * rng.uniform(0.30, 0.38),
                dark, st["accent"], pose=i + seed)
    # diyas row + lotus dots
    for i in range(5):
        _diya(d, int(w * (0.14 + i * 0.18)), int(h * 0.955), min(w, h) * 0.022, st["accent"])
    # soft vignette
    vig = Image.new("L", (w, h), 0)
    vd = ImageDraw.Draw(vig)
    vd.ellipse([-w * 0.25, -h * 0.25, w * 1.25, h * 1.25], fill=255)
    vig = vig.filter(ImageFilter.GaussianBlur(min(w, h) // 6))
    img = Image.composite(img, Image.new("RGB", (w, h), (10, 10, 20)), vig.point(lambda v: 90 + v * 165 // 255))
    return img


def wrap_text(draw: ImageDraw.ImageDraw, text: str, fnt, max_w: int) -> list[str]:
    lines: list[str] = []
    for para in text.split("\n"):
        words, cur = para.split(), ""
        for word in words:
            trial = (cur + " " + word).strip()
            if draw.textlength(trial, font=fnt) <= max_w or not cur:
                cur = trial
            else:
                lines.append(cur); cur = word
        if cur:
            lines.append(cur)
    return lines


def render_text_overlay(w, h, style, title="", subtitle="", big=False, footer=""):
    """Transparent overlay: scene title (top) + subtitle card (bottom)."""
    st = STYLES.get(style, STYLES["temple"])
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    unit = min(w, h)
    if big:  # title / end card, centred
        fnt = font(int(unit * 0.085), bold=True, serif=True)
        lines = wrap_text(d, title, fnt, int(w * 0.84))
        lh = int(unit * 0.115)
        y = h // 2 - lh * len(lines) // 2
        pad = int(unit * 0.05)
        d.rounded_rectangle([w * 0.06, y - pad, w * 0.94, y + lh * len(lines) + pad],
                            radius=int(unit * 0.03), fill=st["card"], outline=st["accent"] + (255,), width=3)
        for line in lines:
            tw = d.textlength(line, font=fnt)
            d.text(((w - tw) / 2, y), line, font=fnt, fill=st["ink"] + (255,))
            y += lh
        if footer:
            ff = font(int(unit * 0.038))
            tw = d.textlength(footer, font=ff)
            d.text(((w - tw) / 2, y + pad * 0.4), footer, font=ff, fill=st["accent"] + (255,))
        return img
    if title:
        fnt = font(int(unit * 0.052), bold=True, serif=True)
        lines = wrap_text(d, title, fnt, int(w * 0.86))[:2]
        lh = int(unit * 0.072)
        pad = int(unit * 0.028)
        box_h = lh * len(lines) + pad * 2
        d.rounded_rectangle([w * 0.05, h * 0.04, w * 0.95, h * 0.04 + box_h],
                            radius=int(unit * 0.025), fill=st["card"], outline=st["accent"] + (255,), width=2)
        y = h * 0.04 + pad
        for line in lines:
            tw = d.textlength(line, font=fnt)
            d.text(((w - tw) / 2, y), line, font=fnt, fill=st["ink"] + (255,))
            y += lh
    if subtitle:
        fnt = font(int(unit * 0.044))
        lines = wrap_text(d, subtitle, fnt, int(w * 0.86))[:4]
        lh = int(unit * 0.062)
        pad = int(unit * 0.026)
        box_h = lh * len(lines) + pad * 2
        top = h - h * 0.035 - box_h
        d.rounded_rectangle([w * 0.05, top, w * 0.95, top + box_h],
                            radius=int(unit * 0.025), fill=st["card"])
        y = top + pad
        for line in lines:
            tw = d.textlength(line, font=fnt)
            d.text(((w - tw) / 2, y), line, font=fnt, fill=st["ink"] + (255,))
            y += lh
    return img


def render_sparkles(w, h, frames=72, seed=7):
    """Transparent rising-sparkle loop frames (list of RGBA images)."""
    rng = random.Random(seed)
    parts = [(rng.uniform(0, w), rng.uniform(0, h), rng.uniform(6, 20), rng.uniform(1.5, 3.5),
              rng.uniform(0, 6.28)) for _ in range(46)]
    out = []
    for f in range(frames):
        img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        d = ImageDraw.Draw(img)
        t = f / frames
        for x, y, speed, r, phase in parts:
            yy = (y - t * speed * 10) % h
            xx = x + math.sin(t * 6.28 + phase) * 14
            alpha = int(90 + 120 * (0.5 + 0.5 * math.sin(t * 12.56 + phase)))
            d.ellipse([xx - r, yy - r, xx + r, yy + r], fill=(255, 224, 150, alpha))
        out.append(img)
    return out
