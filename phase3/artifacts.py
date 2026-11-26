"""Portable run metadata and self-describing Phase 3 artifacts."""
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import platform

from phase2.dataset import FILE, HASHES, ROOT
from .config import CONFIG


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


class Artifacts:
    def __init__(self, root):
        self.root = Path(root)
        self.meta = {"git_revision": "refs/tags/phase-03^{commit}", "data_sha256": HASHES[FILE],
                     "manifest_sha256": digest(ROOT/"split_manifest.csv"), "python": platform.python_version(),
                     "libraries": {n: version(n) for n in ("numpy", "pandas", "matplotlib", "Pillow")},
                     "config": CONFIG}
        self.metadata_text = json.dumps(self.meta, sort_keys=True, separators=(",", ":"))
        self.rows = {}

    def path(self, name):
        p = self.root/name
        p.parent.mkdir(parents=True, exist_ok=True)
        return p

    def csv(self, name, frame, index=False):
        # A single metadata line leaves the analytical schema clean, even for empty cohorts.
        with self.path(name).open("w", newline="", encoding="utf-8") as f:
            f.write("# " + self.metadata_text + "\n")
            frame.to_csv(f, index=index)
        self.rows[name] = len(frame)

    def md(self, name, text):
        self.path(name).write_text(text.rstrip() + "\n\n<!-- run-provenance " + self.metadata_text + " -->\n")

    def json(self, name, values):
        self.path(name).write_text(json.dumps({"provenance": self.meta, **values}, indent=2)+"\n")

    def fig(self, name, fig):
        fig.savefig(self.path(name), dpi=150, bbox_inches="tight", metadata={"Description": self.metadata_text})

    def ledger(self):
        files = {p.relative_to(self.root).as_posix(): digest(p) for p in sorted(self.root.rglob("*")) if p.is_file()}
        self.json("reports/phase_03/artifacts.json", {"artifacts": {
            name: {"sha256": value, **({"rows": self.rows[name]} if name in self.rows else {})}
            for name, value in files.items()}})
