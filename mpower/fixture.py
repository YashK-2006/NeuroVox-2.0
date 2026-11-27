"""Create deterministic artificial metadata and audio outside the repository."""

import argparse
import json
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from phase9.test_acoustics import synthetic_vowel, wav

from .cohort import DX, FILE, ID, ITEMS, KEY, SEED, TIME
from .source import private


def create(folder):
    folder = private(folder)
    folder.mkdir(mode=0o700, exist_ok=False, parents=True)
    (folder / "audio").mkdir()
    rng = np.random.default_rng(SEED)
    d, v, m, f = [], [], [], []
    for i in range(40):
        pid = f"fixture-{i:03d}"
        base = date(2020, 1, 1) + timedelta(days=i % 6)
        diagnosis = "true" if i % 2 else "false"
        d.append(
            {
                ID: pid,
                KEY: f"d{i}",
                TIME: str(base),
                DX: diagnosis,
                "age": "" if i % 9 == 0 else 35 + i,
                "gender": ["Female", "Male", "Prefer not to answer"][i % 3],
            }
        )
        # Independent waveform randomness, with artificial labels and no intended disease signal.
        days = [1, 2, 5, 10][(i // 2) % 4]
        for j, offset in enumerate(np.linspace(0, 28, days, dtype=int)):
            for take in range(2 if i % 5 == 0 and j == 0 else 1):
                key = f"r{i}-{j}-{take}"
                when = f"{base + timedelta(days=int(offset))}T12:0{take}:00Z"
                row = {
                    ID: pid,
                    KEY: key,
                    TIME: when,
                    FILE: key,
                    "medTimepoint": [
                        "Immediately before Parkinson medication",
                        "Just after Parkinson medication (at your best)",
                        "Another time",
                        "I don't take Parkinson medications",
                        "",
                    ][i % 5],
                }
                v.append(row)
                y = synthetic_vowel(float(rng.uniform(145, 162)), seconds=1.25)
                y += rng.normal(0, 0.0013, len(y))
                path = folder / "audio" / (key + ".wav")
                path.write_bytes(wav(y))
                f.append({FILE: key, "path": str(path.relative_to(folder))})
        for j in range(2 if i % 3 else 1):
            m.append(
                {
                    ID: pid,
                    KEY: f"s{i}-{j}",
                    TIME: str(base + timedelta(days=28 * j)),
                    **{k: int(rng.integers(0, 5)) for k in ITEMS},
                    "MDS-UPDRS1.3": 0,
                }
            )
    # Known bad joins, duplicates, incomplete surveys, real QC failures and same-day repeats.
    d.extend([{**d[0], ID: "conflict", DX: x} for x in ("true", "false")])
    d.append({**d[0], ID: "unknown", DX: ""})
    m.append({**m[0], KEY: "partial", ITEMS[0]: ""})
    v.extend(
        [
            {**v[0], ID: person, KEY: f"bad-{person}", FILE: f"bad-{person}"}
            for person in ("conflict", "unknown", "no-survey", "")
        ]
    )
    v.extend(
        [
            dict(v[0]),
            {**v[0], KEY: "repeat-handle"},
            {**v[1], KEY: "no-handle", FILE: ""},
            {**v[2], KEY: "missing-file", FILE: "lost"},
            {**v[3], KEY: "no-date", TIME: "bad", FILE: "nodat"},
        ]
    )
    for reason, y in [
        ("silence", np.zeros(20000)),
        ("clipped", np.ones(20000)),
        ("wrong_vowel", synthetic_vowel(formants=(300, 800, 2300))),
    ]:
        v.append({**v[5], KEY: reason, FILE: reason})
        path = folder / "audio" / (reason + ".wav")
        path.write_bytes(wav(y))
        f.append({FILE: reason, "path": str(path.relative_to(folder))})
    for name, rows in [("voice", v), ("demographics", d), ("mds", m), ("file_map", f)]:
        pd.DataFrame(rows).to_csv(folder / (name + ".csv"), index=False)
    (folder / "synthetic_fixture.json").write_text(
        json.dumps({"seed": SEED, "artificial": True}) + "\n"
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    create(ap.parse_args().folder)
