"""Draws the app icons: a soft sound wave inside a warm circle."""
from PIL import Image, ImageDraw
import math

def icon(size, maskable=False, bg=(251, 246, 241, 255)):
    s = 4 * size  # draw big, then downscale for smooth edges
    im = Image.new("RGBA", (s, s), bg)
    d = ImageDraw.Draw(im)
    r = s * (0.36 if maskable else 0.46)
    c = s / 2
    d.ellipse([c - r, c - r, c + r, c + r], fill=(232, 135, 91, 255))
    # sound bars
    heights = [0.28, 0.52, 0.8, 0.52, 0.28]
    w = r * 0.13
    gap = r * 0.11
    total = len(heights) * w + (len(heights) - 1) * gap
    x = c - total / 2
    for h in heights:
        hh = r * h
        d.rounded_rectangle([x, c - hh / 2, x + w, c + hh / 2], radius=w / 2, fill=(255, 255, 255, 255))
        x += w + gap
    return im.resize((size, size), Image.LANCZOS)

icon(192).save("../docs/icons/icon-192.png")
icon(512).save("../docs/icons/icon-512.png")
icon(512, maskable=True).save("../docs/icons/icon-maskable-512.png")
icon(180).convert("RGB").save("../docs/icons/apple-touch-icon.png")
print("icons ok")
