"""Audit loose files, nested archives and official generated assets by decoded signal."""

import json
import re
from collections import Counter
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import pandas as pd
import soundfile as sf

from augmentation.run import GEN, SNAPSHOT, wavs
from mpower.cohort import ID, split
from shortvoice.common import (
    BASE,
    PRIVATE,
    PUBLIC,
    ROOT,
    SNAPSHOT_PATH,
    SOURCE,
    SOURCE_NAME,
    digest,
    save,
    setup,
)


def signal_id(rate, channels, data):
    return digest(f"{rate},{channels}:".encode() + data.astype("<f8").tobytes())


def identify(name):
    m = re.fullmatch(
        r"(AVPEPUDEA(C?)\d{4})([aeiou])(\d+)_shortened\.wav", Path(name).name
    )
    if not m:
        raise ValueError("Unexpected real recording identifier")
    speaker, control, vowel, take = m.groups()
    return speaker, "HC" if control else "PD", vowel, int(take)


def run():
    setup()
    snapshot = SNAPSHOT_PATH
    assert digest(snapshot.read_bytes()) == SNAPSHOT
    previous = json.loads(
        (ROOT / "reports/figshare_augmentation/evaluation.json").read_text()
    )["snapshot"]["nested"]
    records, by_raw, locations, archive_log = {}, {}, [], []
    (PRIVATE / "wav").mkdir(exist_ok=True)

    def add(blob, member, source, kind=None, group=None):
        raw = digest(blob)
        if raw in by_raw:
            signal = by_raw[raw]
        else:
            with sf.SoundFile(BytesIO(blob)) as f:
                data = f.read(dtype="float64", always_2d=True)
                signal = signal_id(f.samplerate, f.channels, data)
                info = {
                    "rate": f.samplerate,
                    "channels": f.channels,
                    "sample_format": f.subtype,
                    "samples": len(data),
                    "duration": len(data) / f.samplerate,
                }
            if signal not in records:
                speaker, take, vowel, donor = "", "", "", ""
                if kind == "real":
                    speaker, label, vowel, take = identify(member)
                    assert label == group
                    (PRIVATE / "wav" / (signal + ".wav")).write_bytes(blob)
                elif kind == "generated":
                    original = re.sub(
                        r"_iter[0-9]+_generated\.wav$", ".wav", Path(member).name
                    )
                    donor, label, vowel, take = identify(original)
                    assert label == group
                records[signal] = dict(
                    clip=signal,
                    file_sha256=raw,
                    source_type=kind or "unresolved",
                    source=source,
                    group=group,
                    speaker=speaker,
                    take=take,
                    vowel=vowel,
                    source_donor=donor,
                    member=member,
                    label_basis="checksum-verified class archive"
                    if kind
                    else "unverified",
                    speaker_basis="cohort-prefixed filename token"
                    if kind == "real"
                    else "unverified",
                    **info,
                )
            by_raw[raw] = signal
        known = records[signal]
        if kind and (known["group"] != group or known["source_type"] != kind):
            raise ValueError("Conflicting class/provenance for identical audio")
        if kind == "real" and identify(member) != (
            known["speaker"],
            group,
            known["vowel"],
            known["take"],
        ):
            raise ValueError("Identical audio assigned different speakers/takes")
        locations.append((source, member, raw, signal))

    def scan(z, source, kind, group):
        members = wavs(z)
        for member in members:
            add(z.read(member), member, source, kind, group)
        return len(members)

    for p in sorted((SOURCE / "data").rglob("*.zip")):
        key = str(Path(SOURCE_NAME) / p.relative_to(SOURCE))
        expected = previous[key]["sha256"]
        assert digest(p.read_bytes()) == expected
        group = "HC" if p.name.startswith("control") else "PD"
        with ZipFile(p) as z:
            n = scan(z, str(p.relative_to(SOURCE)), "real", group)
        archive_log.append(
            {"source": str(p.relative_to(SOURCE)), "sha256": expected, "wavs": n}
        )
    assert len(archive_log) == len(previous)
    for p in sorted(SOURCE.rglob("*.wav")):
        if "__MACOSX" not in p.parts and not p.name.startswith("._"):
            blob = p.read_bytes()
            add(blob, p.name, str(p.relative_to(SOURCE).parent))
            known = records[by_raw[digest(blob)]]
            if known["source_type"] == "real":
                assert identify(p.name) == (
                    known["speaker"],
                    known["group"],
                    known["vowel"],
                    known["take"],
                )
    for group, (label, expected) in GEN.items():
        p = (
            BASE
            / "augmentation/source"
            / f"pretrained_40_1e5_BigVSAN_generated_{label}.zip"
        )
        assert digest(p.read_bytes()) == expected
        with ZipFile(p) as z:
            n = scan(z, p.name, "generated", group)
        archive_log.append({"source": p.name, "sha256": expected, "wavs": n})
    df = pd.DataFrame(records.values()).sort_values("clip")
    df.to_csv(PRIVATE / "inventory.csv", index=False)
    loc = pd.DataFrame(locations, columns=["source", "member", "sha256", "clip"])
    loc.to_csv(PRIVATE / "occurrences.csv", index=False)
    real = df.query("source_type=='real' and vowel=='a'").copy()
    assert not real.duplicated(["speaker", "take"]).any()
    people = (
        real[["speaker", "group"]].drop_duplicates().rename(columns={"speaker": ID})
    )
    manifest = split(people).rename(columns={ID: "speaker"}).reset_index(drop=True)
    path = PRIVATE / "speaker_split.csv"
    if path.exists():
        pd.testing.assert_frame_equal(pd.read_csv(path), manifest)
    else:
        manifest.to_csv(path, index=False)
    eligible = real.merge(
        manifest, on=["speaker", "group"], validate="many_to_one"
    ).sort_values(["speaker", "take"])
    eligible.to_csv(PRIVATE / "eligible.csv", index=False)
    eligible.groupby(["partition", "group"]).agg(
        speakers=("speaker", "nunique"), takes=("clip", "size")
    ).to_csv(PUBLIC / "split.csv")
    df.groupby(
        [
            "source_type",
            "group",
            "rate",
            "sample_format",
            "channels",
            "samples",
            "duration",
        ],
        dropna=False,
    ).size().rename("distinct_audio").to_csv(PUBLIC / "inventory_formats.csv")
    summary = {
        "snapshot_sha256": SNAPSHOT,
        "archives": archive_log,
        "occurrences": len(loc),
        "distinct_file_hashes": len(by_raw),
        "distinct_decoded": len(df),
        "exact_duplicate_occurrences": len(loc) - len(by_raw),
        "header_only_duplicates": len(by_raw) - len(df),
        "unresolved": int(df.source_type.eq("unresolved").sum()),
        "takes_per_speaker": {
            g: dict(sorted(Counter(map(str, x.groupby("speaker").size())).items()))
            for g, x in real.groupby("group")
        },
        "real_vowels": df.query("source_type=='real'").vowel.value_counts().to_dict(),
        "split_sha256": digest(path.read_bytes()),
    }
    save(PUBLIC / "inventory.json", summary)
    print(
        eligible.groupby(["partition", "group"]).size(),
        summary["takes_per_speaker"],
        summary["unresolved"],
    )


if __name__ == "__main__":
    run()
