"""The hpcqc icon (blue rounded square, white rising line - the GUI's favicon) as a multi-size .ico."""

import sys

from PIL import Image, ImageDraw


def draw(n):
    s = 4 * n  # supersample, then downscale
    im = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    d.rounded_rectangle([0, 0, s - 1, s - 1], radius=s // 4, fill=(42, 111, 219, 255))
    pts = [(0.25, 0.667), (0.417, 0.375), (0.583, 0.542), (0.75, 0.292)]
    d.line([(x * s, y * s) for x, y in pts], fill="white", width=max(4, s // 12), joint="curve")
    for x, y in pts[::3]:
        r = s // 24
        d.ellipse([x * s - r, y * s - r, x * s + r, y * s + r], fill="white")
    return im.resize((n, n), Image.LANCZOS)


big = draw(256)
big.save(sys.argv[1], sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)])
print("  icon", sys.argv[1])
