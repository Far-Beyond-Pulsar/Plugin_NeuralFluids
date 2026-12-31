#!/usr/bin/env python3
"""Draws icon.png for the Extensions window. Run: `python tools/make_icon.py` (needs pillow)."""

from pathlib import Path

from PIL import Image, ImageDraw

SIZE, SCALE = 128, 4


def main():
    side = SIZE * SCALE
    gradient = Image.new("RGBA", (side, side))
    pen = ImageDraw.Draw(gradient)
    for y in range(side):
        t = y / side
        pen.line([(0, y), (side, y)], fill=(int(193 - 74 * t), int(146 - 66 * t), int(255 - 46 * t), 255))
    mask = Image.new("L", (side, side), 0)
    ImageDraw.Draw(mask).rounded_rectangle([0, 0, side - 1, side - 1], radius=24 * SCALE, fill=255)
    icon = Image.new("RGBA", (side, side), (0, 0, 0, 0))
    icon.paste(gradient, (0, 0), mask)
    pen = ImageDraw.Draw(icon)

    def disc(x, y, radius, colour):
        box = [(x - radius) * SCALE, (y - radius) * SCALE, (x + radius) * SCALE, (y + radius) * SCALE]
        pen.ellipse(box, fill=colour)

    # A cloud of particles joined like a small network.
    nodes = [(34, 80, 17), (60, 64, 23), (90, 74, 19), (68, 88, 16), (50, 38, 6), (84, 34, 8), (102, 52, 5)]
    for start, end in ((4, 1), (5, 1), (5, 2), (6, 5), (6, 2), (4, 5)):
        ends = [tuple(c * SCALE for c in nodes[i][:2]) for i in (start, end)]
        pen.line(ends, fill=(255, 255, 255, 190), width=3 * SCALE)
    for x, y, radius in nodes:
        disc(x, y, radius, (255, 255, 255, 255))
    icon.resize((SIZE, SIZE), Image.LANCZOS).save(Path(__file__).resolve().parent.parent / "icon.png")


if __name__ == "__main__":
    main()
