"""WCAG relative luminance for the actual opaque body and control palettes."""

import re
from pathlib import Path

css = (Path(__file__).resolve().parents[1] / "phase9/ui/tokens.css").read_text()
colors = dict(re.findall(r"--([\w-]+): (#[0-9a-f]{6});", css))


def luminance(name):
    rgb = [int(colors[name][i : i + 2], 16) / 255 for i in (1, 3, 5)]
    return sum(
        w * (v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4)
        for w, v in zip((0.2126, 0.7152, 0.0722), rgb)
    )


def check(fg, bg):
    low, high = sorted((luminance(fg), luminance(bg)))
    assert (high + 0.05) / (low + 0.05) >= 4.5, (fg, bg)


for surface in ("bg", "surface", "bg-elev-1", "bg-elev-2"):
    for ink in (
        "text",
        "text-muted",
        "text-subtle",
        "accent",
        "danger",
        "warn",
        "info",
    ):
        check(ink, surface)
for accent in ("accent", "accent-hover"):
    check("accent-contrast", accent)
check("text", "record")
