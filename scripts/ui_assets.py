"""Check that all shipped workspace fragments can be assembled and decoded."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ui = ROOT / "phase9/ui"
template = (ui / "workspace.html").read_text()
for marker, filename in (
    ("STYLEGUIDE", "styleguide.html"),
    ("PROJECT STORY", "home.html"),
    ("MOTOR SCREENS", "motor.html"),
    ("PASSAGE GUIDE", "passage_guide.html"),
    ("MODEL PANEL", "figshare_panel.html"),
    ("MOTOR CSS", "motor.css"),
):
    template = template.replace(f"<!-- {marker} -->", (ui / filename).read_text())
assert 'id="voicePage"' in template and 'id="dashboardPage"' in template
