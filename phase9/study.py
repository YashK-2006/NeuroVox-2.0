"""The app reads only the two registered Phase 8 aggregate tables."""

import csv
from hashlib import sha256
from io import StringIO
from pathlib import Path

FOLDER = Path(__file__).resolve().parents[1] / "reports/phase_08"
HASHES = {
    "paired_comparisons.csv": "adc912b73fb555db92707a7a9dba94e1f1eac734bf8f24add061537d0e65209e",
    "intervals.csv": "3b59bb8ca65d8061dcb884ea0aece3269572ec34a1d067a3a6a6198bb6cb58f4",
}


def study_rows():
    values = {}
    for name, expected in HASHES.items():
        blob = (FOLDER / name).read_bytes()
        if sha256(blob).hexdigest() != expected:
            raise ValueError("Saved Phase 8 aggregate checksum mismatch")
        for row in csv.DictReader(StringIO(blob.decode().split("\n", 1)[1])):
            if row["partition"] not in ("test", "validation") or row["subset"] != "all":
                continue
            key = (row["partition"], row["task"])
            if name == "intervals.csv" or row["registered_comparator"] == "True":
                values.setdefault(key, {}).update(row)
    return [values[p, t] for p in ("test", "validation") for t in ("T1", "T2")]


def screening_tables():
    """Read the committed speaker-level endpoint tables, independently of Phase 8."""
    groups = []
    for folder, title, context in [
        ("short_voice", "PC-GITA · short windows", "Acoustic model A. Speaker scores average usable takes from the shortened vowel release."),
        ("italian_long_voice", "Italian · app recording protocol", "Exploratory acoustic model. One prespecified sustained vowel per speaker, PD versus older controls. Rates use scored speakers."),
    ]:
        rows = []
        try:
            with (FOLDER.parent / folder / "performance.csv").open() as source:
                for r in csv.DictReader(source):
                    if folder == "short_voice":
                        if (r["model"], r["cohort"], r["level"]) != ("A", "own", "speaker"):
                            continue
                        split = "Test"
                        counts = [sum(int(r[f"{label}_{field}"]) for label in ("HC", "PD")) for field in ("scored", "eligible")]
                    else:
                        if r["model"] != "exploratory acoustic":
                            continue
                        split = r["partition"].title()
                        counts = [r["scored"], r["eligible"]]
                    rates = [f"{float(r[k]):.1%}" if r[k] else "Undefined" for k in ("sensitivity", "specificity", "balanced_accuracy")]
                    rows.append([split, f"{counts[0]} / {counts[1]}", *rates])
        except (OSError, ValueError, KeyError):
            rows = []
        groups.append(dict(title=title, context=context, rows=rows))
    return groups
