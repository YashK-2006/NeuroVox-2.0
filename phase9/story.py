"""Read aggregate artifacts for the introduction without opening participant data."""

import csv
import hashlib
import json
from pathlib import Path

REPORTS = Path(__file__).resolve().parents[1] / "reports"


def story_facts():
    def lines(name, checksum):
        raw = (REPORTS / name).read_bytes()
        if hashlib.sha256(raw).hexdigest() != checksum:
            raise ValueError(f"Project story source checksum mismatch: {name}")
        return raw.decode().splitlines()

    split = list(
        csv.DictReader(
            lines(
                "phase_02/split_summary.csv",
                "dad351f4dee18ad480404be7844b9d83b6b519ea311225d333c0d2c4d756b017",
            )
        )
    )
    acoustic = csv.DictReader(
        lines(
            "phase_02/acoustic_summary.csv",
            "2e158137cae9ae898877e8a00f1d34efedd690a03ba7a1c5cf6588c44967dd5f",
        )
    )
    provenance = lines(
        "phase_03/partition_counts.csv",
        "103c2affe34cde4cef0b88d90f4a3a5488d55949fa868ebc8fcd655dc29d6566",
    )[0]
    return {
        "recordings": sum(int(r["recordings"]) for r in split),
        "patients": {r["partition"]: int(r["patients"]) for r in split},
        "features": len({r["feature"] for r in acoustic}),
        "horizon": json.loads(provenance.removeprefix("# "))["config"]["horizon"],
    }
