"""Guard shipped component styles and markup; source SVG geometry/brand artwork is exempt."""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ui = ROOT / "phase9/ui"
account = ROOT / "accounts/workspace"
styles = sorted(ui.glob("*.css")) + [account / "gateway.css", account / "surfaces.css"]
issues = []
patterns = {
    "literal paint": r"#[0-9a-fA-F]{3,8}\b|\b(?:rgb|hsl)a?\(",
    "pixel font": r"font(?:-size)?:[^;{}]*\dpx",
    "literal duration": r"(?<![\w.-])(?:[1-9]\d*|\d*\.\d+)(?:ms|s)\b",
    "specificity override": r"!\s*important",
    "unscaled spacing": r"(?:^|[;{])\s*(?:gap|padding|margin)(?:-[\w-]+)?:[^;{}]*(?<![\w-])\d+(?:px|rem)\b",
}
for file in styles:
    if file.name == "tokens.css":
        continue
    sheet = re.sub(r"/\*.*?\*/", "", file.read_text(), flags=re.S)
    for name, pattern in patterns.items():
        for m in re.finditer(pattern, sheet):
            issues.append(
                f"{file.name}:{sheet.count(chr(10), 0, m.start()) + 1} {name}: {m[0]}"
            )
for file in [*ui.glob("*.html"), account / "gateway.html"]:
    if re.search(r"\sstyle\s*=", file.read_text()):
        issues.append(f"{file.name}: move static inline style into the shared sheet")
if issues:
    raise SystemExit("\n".join(issues))
