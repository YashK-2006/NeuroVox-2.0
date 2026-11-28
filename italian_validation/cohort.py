"""Inventory material in the ZIP without unpacking identifying paths into the repo."""

from collections import Counter
from datetime import datetime
from io import BytesIO
from math import gcd
from pathlib import PurePosixPath
import re
from zipfile import ZipFile
from xml.etree import ElementTree as ET

import numpy as np
import pandas as pd
from scipy.signal import resample_poly
import soundfile as sf

from augmentation.run import wavs
from phase9.acoustics import Sample
from shortvoice.acoustics import track, extract
from shortvoice.common import digest, BASE
from shortvoice.inventory import signal_id
from italian_validation.freeze import OLD, FEATURES

GROUPS = {
    "22 elderly healthy control": "HC",
    "28 people with parkinson's disease": "PD",
    "15 young healthy control": "YHC",
}
CONDITIONS = {1: "maximal sustained phonation", 2: "five-second sustained phonation"}
RATE = 24000
N = 11520


def codes(blob):
    with ZipFile(BytesIO(blob)) as z:
        strings = [
            "".join(x.itertext()) for x in ET.fromstring(z.read("xl/sharedStrings.xml"))
        ]
        rows = ET.fromstring(z.read("xl/worksheets/sheet1.xml")).findall(".//{*}row")
        table = {}
        for row in rows:
            vals = []
            for cell in row.findall("{*}c"):
                value = cell.findtext("{*}v")
                vals.append(strings[int(value)] if cell.get("t") == "s" else value)
            if vals and vals[0]:
                table[vals[0]] = vals[1] if len(vals) > 1 else None
        if "VA2" not in table or not re.search(
            r"phonation.*[‘'’]a[‘'’]", str(table.get("VA1")), re.I
        ):
            raise ValueError(
                "Unable to verify VA1/VA2 task mapping against FILE CODES.xlsx"
            )
        return set(table)


def layout(z):
    visits = {}
    rows = []
    workbooks = {}
    counts = Counter()
    members = wavs(z)
    for member in z.namelist():
        path = PurePosixPath(member.replace(chr(92), "/"))
        if path.name.casefold() != "file codes.xlsx":
            continue
        g = GROUPS.get(path.parent.name.casefold())
        if g:
            workbooks[g] = codes(z.read(member))
    if set(workbooks) != set(GROUPS.values()):
        raise ValueError("Missing cohort codebooks")
    for member in members:
        path = PurePosixPath(member.replace(chr(92), "/"))
        parts = path.parts
        i = next((i for i, part in enumerate(parts) if part.casefold() in GROUPS), None)
        parents = parts[i + 1 : -1] if i is not None else ()
        g = GROUPS[parts[i].casefold()] if i is not None else None
        if not (
            len(parents) == 1
            or (
                g == "PD" and len(parents) == 2 and re.fullmatch(r"\d+-\d+", parents[0])
            )
        ):
            raise ValueError("Unrecognized WAV layout")
        folder = " ".join(parents[-1].casefold().split())
        visit = digest(str(path.parent).encode())[:20]
        entry = visits.setdefault(
            visit, dict(group=g, folder=folder, codes=set(), times=[], letters=set())
        )
        counts[g] += 1
        if not path.name.upper().startswith("VA"):
            continue
        m = re.fullmatch(
            r"VA([12])(.+?)(\d{2}[MF])(\d{10}|\d{12})\.*\.wav", path.name, re.I
        )
        if not m or "VA" + m[1] not in workbooks[g]:
            raise ValueError("Unknown vowel filename structure")
        clock = datetime.strptime(
            m[4], "%d%m%y%H%M" if len(m[4]) == 10 else "%d%m%Y%H%M"
        )
        code = m[2].casefold()
        key = "".join(sorted(code)) + m[3].casefold()
        entry["codes"].add(code + m[3].casefold())
        entry["letters"].add(key)
        entry["times"].append(clock)
        rows.append(
            dict(
                visit=visit,
                group=g,
                member=member,
                take=int(m[1]),
                condition=CONDITIONS[int(m[1])],
                recorded_time=clock.isoformat(timespec="minutes"),
            )
        )
    roster = []
    for visit, e in visits.items():
        if len(e["letters"]) > 1 or len(e["codes"]) > 1:
            raise ValueError("Inconsistent within-visit identity")
        token = next(iter(e["letters"]), visit)
        speaker = digest("|".join([e["group"], e["folder"], token]).encode())[:20]
        roster.append(
            dict(
                visit=visit,
                speaker=speaker,
                group=e["group"],
                code_hash=digest(next(iter(e["codes"]), visit).encode()),
                linkage_hash=digest((e["folder"] + "|" + token).encode()),
                visit_time=min(e["times"]).isoformat(timespec="minutes")
                if e["times"]
                else "",
            )
        )
    roster = pd.DataFrame(roster).sort_values(["speaker", "visit_time", "visit"])
    if roster.groupby("linkage_hash").group.nunique().gt(1).any():
        raise ValueError("Unresolved cross-label identity")
    if roster.duplicated(["speaker", "visit_time"]).any():
        raise ValueError("Ambiguous visit ordering")
    roster["visit_order"] = roster.groupby("speaker").cumcount() + 1
    d = pd.DataFrame(rows).merge(
        roster[["visit", "speaker", "visit_order"]], on="visit", validate="many_to_one"
    )
    return (
        roster,
        d.sort_values(["speaker", "visit_order", "take", "member"]).reset_index(
            drop=True
        ),
        counts,
    )


def decoded(blob):
    with sf.SoundFile(BytesIO(blob)) as f:
        data = f.read(dtype="float64", always_2d=True)
        if (
            f.format not in {"WAV", "WAVEX", "RF64"}
            or f.channels not in (1, 2)
            or not 8000 <= f.samplerate <= 96000
            or len(data) == 0
            or not np.isfinite(data).all()
            or np.abs(data).max() > 8
        ):
            raise ValueError("unsupported_or_invalid_wav")
        return data, f.samplerate, f.subtype


def window(data, rate, raw):
    mono = data.mean(axis=1)
    if rate != RATE:
        div = gcd(rate, RATE)
        mono = resample_poly(mono, RATE // div, rate // div)
    s = Sample(mono, RATE, float((np.abs(mono) >= 0.99).mean()), raw)
    _, _, (a, b) = track(s)
    if b <= a:
        return None, dict(full_voiced_start=a, full_voiced_stop=b)
    left = min(max((a + b - N) // 2, 0), max(0, len(mono) - N))
    x = mono[left : left + N]
    return Sample(x, RATE, float((np.abs(x) >= 0.99).mean()), raw), dict(
        full_voiced_start=a,
        full_voiced_stop=b,
        window_start=left,
        window_stop=left + len(x),
        window_hash=signal_id(RATE, 1, x[:, None]),
    )


def prior_hashes():
    inventory = pd.read_csv(OLD / "inventory.csv")
    raw = set(inventory.file_sha256)
    signals = set(inventory["clip"])
    windows = set()
    # All PC-GITA files already have the target duration, rate and channel count.
    real = inventory.query("source_type=='real'")
    assert ((real.rate == RATE) & (real.channels == 1) & (real.samples == N)).all()
    windows.update(real["clip"])
    fig = 0
    for g in ["HC", "PD"]:
        with ZipFile(BASE / "augmentation/source" / (g + "_AH.zip")) as z:
            for name in wavs(z):
                blob = z.read(name)
                h = digest(blob)
                raw.add(h)
                data, sr, _ = decoded(blob)
                signals.add(signal_id(sr, data.shape[1], data))
                _, meta = window(data, sr, h)
                if meta.get("window_hash"):
                    windows.add(meta["window_hash"])
                fig += 1
    return (
        raw,
        signals,
        windows,
        dict(
            PC_GITA_real=len(real),
            generated=len(inventory) - len(real),
            Figshare_real=fig,
        ),
    )


def measurements(z, layout_rows):
    rows = []
    for r in layout_rows.to_dict("records"):
        blob = z.read(r["member"])
        h = digest(blob)
        row = {
            **r,
            "file_hash": h,
            "reason": "",
            "signal_hash": "",
            "window_hash": "",
            **dict.fromkeys(FEATURES, np.nan),
        }
        try:
            data, sr, subtype = decoded(blob)
            row.update(
                rate=sr,
                channels=data.shape[1],
                subtype=subtype,
                samples=len(data),
                duration=len(data) / sr,
                signal_hash=signal_id(sr, data.shape[1], data),
            )
            s, meta = window(data, sr, h)
            row.update(meta)
            if s is None:
                row["reason"] = "no_full_file_voicing"
            else:
                features, _ = extract(s)
                row.update(
                    {k: features[k] for k in FEATURES},
                    inner_voiced_start=features["start_sample"],
                    inner_voiced_stop=features["end_sample"],
                    voiced_s=features["voiced_s"],
                )
                if not features["end_sample"] > features["start_sample"]:
                    row["reason"] = "no_voicing_in_window"
                elif sum(np.isfinite(row[k]) for k in FEATURES) < 2:
                    row["reason"] = "fewer_than_two_acoustic_measurements"
        except (sf.LibsndfileError, ValueError, RuntimeError) as exc:
            row["reason"] = "decode_or_measurement_failure:" + type(exc).__name__
        rows.append(row)
    return pd.DataFrame(rows)


def check_duplicates(d, priors):
    raw, signals, windows, _ = priors
    conflicts = set()
    within = set()
    overlap = set(
        d.loc[
            d.file_hash.isin(raw)
            | d.signal_hash.isin(signals)
            | d.window_hash.isin(windows),
            "speaker",
        ]
    )
    dup_counts = {}
    for field in ["file_hash", "signal_hash", "window_hash"]:
        series = d.loc[d[field].ne(""), field]
        dup_counts[field + "_duplicate_copies"] = int(series.duplicated().sum())
        for _, group in d.loc[series.index[series.duplicated(keep=False)]].groupby(
            field
        ):
            if group.speaker.nunique() > 1:
                conflicts.update(group.speaker)
            else:
                within.update(
                    group.sort_values(["visit_order", "take", "member"]).index[1:]
                )
    d.loc[sorted(within), "reason"] = "duplicate_within_speaker"
    slots = d[d.reason.ne("duplicate_within_speaker")].groupby(["visit", "take"]).size()
    bad_slots = set(slots[slots > 1].index)
    for i, r in d.iterrows():
        if (r.visit, r["take"]) in bad_slots:
            d.at[i, "reason"] = "ambiguous_take_order"
    d.loc[d.speaker.isin(conflicts), "reason"] = "duplicate_across_speakers"
    d.loc[d.speaker.isin(overlap), "reason"] = "overlap_with_previous_corpus"
    return {
        **dup_counts,
        "conflicting_speakers": len(conflicts),
        "previous_overlap_speakers": len(overlap),
        "within_speaker_repeated_copies": len(within),
    }
