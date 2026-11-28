"""Reproduce the complete experiment from the documented local release assets."""

import platform
import subprocess
import sys
from importlib import metadata

from shortvoice.common import PRIVATE, PUBLIC, ROOT, digest, save, setup


def run():
    setup()
    from shortvoice.schema import run as schema

    schema()
    stages = [
        "inventory",
        "extraction pilot",
        "extraction all",
        "audit",
        "encoder",
        "model",
        "evaluation",
        "verify",
        "report",
    ]
    for stage in stages:
        module, *args = stage.split()
        subprocess.run(
            [sys.executable, "-m", "shortvoice." + module, *args], cwd=ROOT, check=True
        )
    path = ROOT / "docs/short_voice_protocol.md"
    save(
        PUBLIC / "provenance.json",
        {
            "seed": 42,
            "python": platform.python_version(),
            "checkout_at_run": subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
            ).strip(),
            "source_sha256": {
                p.name: digest(p.read_bytes())
                for p in sorted((ROOT / "shortvoice").glob("*.py"))
            },
            "protocol_sha256": digest(path.read_bytes()),
            "versions": {
                n: metadata.version(n)
                for n in [
                    "numpy",
                    "pandas",
                    "scipy",
                    "scikit-learn",
                    "torch",
                    "transformers",
                    "soundfile",
                    "praat-parselmouth",
                    "matplotlib",
                    "joblib",
                ]
            },
            "split_sha256": digest((PRIVATE / "speaker_split.csv").read_bytes()),
            "bundle_sha256": digest((PRIVATE / "frozen.joblib").read_bytes()),
        },
    )


if __name__ == "__main__":
    run()
