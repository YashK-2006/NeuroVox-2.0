"""Compare perceptual snapshots of stable, reduced-motion screens on the same browser."""

import json
import math
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "Runtime Images/ui-overhaul"
REFERENCE = ROOT / "tools/ui/visual-reference.json"
ROUTES = [
    "signin",
    "dashboard",
    "guide",
    "voice",
    "study",
    "history",
    "results",
    "terms",
    "privacy",
    "admin-login",
    "styleguide",
]


def signatures():
    return {
        image.stem: Image.open(image)
        .convert("RGB")
        .resize((12, 8), Image.Resampling.BOX)
        .tobytes()
        .hex()
        for image in sorted((OUT / "after").glob("*-reduce-*.jpg"))
        if image.stem.split("-reduce-")[1] in ROUTES
    }


def verify():
    current = signatures()
    expected = json.loads(REFERENCE.read_text())
    assert current.keys() == expected.keys(), "Missing or added visual reference"
    for name, reference in expected.items():
        a, b = bytes.fromhex(reference), bytes.fromhex(current[name])
        rms = math.sqrt(sum((l - r) ** 2 for l, r in zip(a, b)) / len(a)) / 255
        assert rms <= 0.035, (
            f"{name} changed visually (RMS {rms:.3f}); review the screenshots"
        )


def sheets():
    for size in (1440, 1024, 768, 390):
        routes = ROUTES + [
            "story",
            "error",
            "loading",
            "quality-failed",
            "demo-result",
            "history-1",
            "history-2",
        ]
        canvas = Image.new("RGB", (1000, ((len(routes) + 1) // 2) * 200), "#111b22")
        draw = ImageDraw.Draw(canvas)
        for i, route in enumerate(routes):
            x = (i % 2) * 500
            y = i // 2 * 200
            draw.text((x + 8, y + 2), route + "    BEFORE  /  AFTER", fill="white")
            for j, stage in enumerate(("before", "after")):
                source = OUT / stage / f"{size}-reduce-{route}.jpg"
                if source.exists():
                    with Image.open(source) as img:
                        img.thumbnail((240, 176))
                        canvas.paste(img, (x + 5 + j * 248, y + 20))
        canvas.save(OUT / f"review-{size}.jpg", quality=86)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--approve",
        action="store_true",
        help="Replace reviewed references after visual inspection",
    )
    args = parser.parse_args()
    sheets()
    if args.approve:
        REFERENCE.write_text(json.dumps(signatures(), indent=2) + "\n")
    else:
        verify()
