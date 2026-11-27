"""Read one approved release locally. Initial inventory reads filenames and metadata only."""

import csv
import hashlib
import re

import numpy as np
import pandas as pd
import parselmouth
from sklearn.model_selection import train_test_split

from phase9.acoustics import MAX_BYTES, Retake
from screening.features import INPUTS, extract

SEED = 42
NAME = re.compile(r"(HC|PD)_([^_]+)_(\d{4})\.wav", re.IGNORECASE)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def metadata_groups(root):
    groups = {}
    for group in ("PD", "HC"):
        path = root / "metadata" / f"metadata_{group.lower()}.csv"
        with path.open(encoding="utf-8-sig", newline="") as fh:
            reader = csv.DictReader(fh)
            if "ID" not in (reader.fieldnames or ()):
                raise ValueError(f"Expected ID column in {path.name}")
            for row in reader:
                raw = row["ID"].strip()
                if not re.fullmatch(r"\d{1,4}(?:\.0+)?", raw):
                    raise ValueError(f"Invalid participant ID in {path.name}: {raw!r}")
                sid = raw.split(".")[0].zfill(4)
                if groups.setdefault(sid, group) != group:
                    raise ValueError(f"Conflicting cohort labels for {sid}")
    return groups


def inventory(root):
    groups = metadata_groups(root)
    rows = []
    seen = set()
    for path in sorted((root / "audios").rglob("*")):
        if (
            not path.is_file()
            or path.suffix.lower() != ".wav"
            or path.name.startswith("._")
        ):
            continue
        match = NAME.fullmatch(path.name)
        if not match:
            raise ValueError(f"Unrecognized recording identifier: {path.name}")
        group, task, sid = match.groups()
        group, task = group.upper(), task.upper()
        key = (sid, task)
        if key in seen or groups.get(sid) != group:
            raise ValueError(f"Duplicate recording or metadata mismatch: {path.name}")
        seen.add(key)
        rows.append(
            {
                "path": path.relative_to(root).as_posix(),
                "participant": sid,
                "group": group,
                "task": task,
                "sustained_a": task in ("A1", "A2", "A3"),
            }
        )
    if not rows:
        raise ValueError("Expected an unpacked NeuroVoz release with audios/*.wav")
    manifest = pd.DataFrame(rows)
    candidates = manifest[manifest.sustained_a]
    speakers = (
        candidates[["participant", "group"]]
        .drop_duplicates()
        .sort_values("participant")
        .reset_index(drop=True)
    )
    dev, test = train_test_split(
        speakers.participant, test_size=0.25, random_state=SEED, stratify=speakers.group
    )
    assert set(dev).isdisjoint(test) and set(dev) | set(test) == set(
        speakers.participant
    )
    speakers["partition"] = np.where(
        speakers.participant.isin(test), "test", "development"
    )
    manifest = manifest.merge(
        speakers[["participant", "partition"]],
        how="left",
        on="participant",
        validate="many_to_one",
    )
    counts = candidates.groupby("participant").size()
    roster = pd.DataFrame(
        [
            {
                "participant": k,
                "group": v,
                "candidate_recordings": int(counts.get(k, 0)),
            }
            for k, v in sorted(groups.items())
        ]
    )
    return manifest, speakers, roster


def extract_partition(root, manifest, partition):
    rows = []
    for row in manifest.loc[
        (manifest.partition == partition) & manifest.sustained_a
    ].to_dict("records"):
        path = root / row["path"]
        entry = {**row, "usable": False, "reason": "", "sha256": ""}
        try:
            if path.stat().st_size > MAX_BYTES:
                raise Retake("Choose a nonempty WAV file under 12 MiB.")
            raw = path.read_bytes()
            entry["sha256"] = hashlib.sha256(raw).hexdigest()
            result, values = extract(raw)
            entry.update(zip(INPUTS, values, strict=True))
            entry.update(
                usable=True,
                start_sample=result["start_sample"],
                end_sample=result["end_sample"],
                rate=result["sample_rate"],
            )
        except (Retake, parselmouth.PraatError) as exc:
            entry["reason"] = str(exc)
        rows.append(entry)
    table = pd.DataFrame(rows)
    for name in INPUTS:
        if name not in table:
            table[name] = np.nan
    return table


def check_duplicate_audio(*tables):
    hashes = pd.concat([t.sha256 for t in tables]).dropna()
    hashes = hashes[hashes != ""]
    if hashes.duplicated().any():
        raise ValueError(
            "Identical WAV payloads in distinct recording rows; resolve corpus identity before scoring."
        )


def cohort_counts(table):
    rows = []
    for group in ("HC", "PD"):
        base = table[table.group == group]
        good = base[base.usable]
        rows.append(
            {
                "group": group,
                "candidate_participants": base.participant.nunique(),
                "usable_participants": good.participant.nunique(),
                "candidate_recordings": len(base),
                "usable_recordings": len(good),
            }
        )
    return pd.DataFrame(rows)
