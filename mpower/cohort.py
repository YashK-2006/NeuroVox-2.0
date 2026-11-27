"""Study fields, conservative joins, and stratification before audio access."""

from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

VOICE = "syn5511444"
DEMO = "syn5511429"
MDS = "syn65877491"
FILE = "audio_audio.m4a"
DX = "professional-diagnosis"
ID = "healthCode"
TIME = "createdOn"
KEY = "recordId"
ITEMS = [f"MDS-UPDRS2.{i}" for i in (1, 4, 5, 6, 7, 8, 9, 10, 12, 13)]
BASE = [KEY, ID, TIME]
COLUMNS = {
    "voice": [*BASE, FILE, "medTimepoint"],
    "demographics": [*BASE, DX, "age", "gender"],
}
SEED = 42


def read(path, cols=()):
    df = pd.read_csv(path, dtype=str, keep_default_na=False).apply(
        lambda col: col.str.strip()
    )
    missing = set(cols) - set(df)
    if missing:
        raise ValueError(f"{Path(path).name} is missing fields: {sorted(missing)}")
    return df


def days(series):
    """Synapse DATE (epoch milliseconds) or ISO export. Naive ISO values use UTC."""
    epoch = series.str.fullmatch(r"-?\d{11,14}")
    stamp = pd.to_datetime(
        series.mask(epoch), utc=True, errors="coerce", format="ISO8601"
    )
    ms = pd.to_numeric(series.where(epoch), errors="coerce")
    stamp = stamp.where(
        ~epoch, pd.to_datetime(ms, unit="ms", utc=True, errors="coerce")
    )
    return stamp.dt.strftime("%Y-%m-%d").fillna("")


def split(people):
    rng = np.random.default_rng(SEED)
    result = []
    for label, block in people.groupby("group", sort=True):
        ids = block[ID].drop_duplicates().sort_values().to_numpy(copy=True)
        rng.shuffle(ids)
        if len(ids) < 3:
            raise ValueError("Each label needs at least three candidate participants")
        # Largest remainder, then ensure each partition is represented.
        expected = len(ids) * np.array([0.6, 0.1, 0.3])
        n = np.floor(expected).astype(int)
        for i in np.argsort(-(expected - n), kind="stable")[: len(ids) - n.sum()]:
            n[i] += 1
        for i in np.flatnonzero(n == 0):
            n[np.argmax(n)] -= 1
            n[i] = 1
        result.extend(
            zip(
                ids,
                [label] * len(ids),
                np.repeat(["train", "validation", "test"], n),
                strict=True,
            )
        )
    manifest = pd.DataFrame(result, columns=[ID, "group", "partition"]).sort_values(ID)
    if manifest[ID].duplicated().any() or set(manifest[ID]) != set(people[ID]):
        raise ValueError("Participant isolation failed")
    return manifest


def inventory(source):
    voice = read(source / "voice.csv", COLUMNS["voice"])
    demo = read(source / "demographics.csv", COLUMNS["demographics"])
    audit = Counter(
        survey_rows=len(demo),
        voice_rows=len(voice),
        missing_survey_id=int(demo[ID].eq("").sum()),
    )
    responses = []
    for pid, df in demo[demo[ID].ne("")].groupby(ID):
        dx = (
            df[DX]
            .str.lower()
            .map(
                {
                    "true": "PD",
                    "yes": "PD",
                    "1": "PD",
                    "false": "control",
                    "no": "control",
                    "0": "control",
                }
            )
        )
        labels = dx.dropna().unique()
        group = (
            ("absent_diagnosis" if not len(labels) else "conflicting_diagnosis")
            if len(labels) != 1
            else labels[0]
        )
        age = pd.to_numeric(df.age, errors="coerce")
        age = age[age.between(18, 110)]
        sex = set(df.gender.str.lower()) & {"male", "female"}
        responses.append(
            [
                pid,
                group,
                age.median() if len(age) else np.nan,
                next(iter(sex)) if len(sex) == 1 else "unknown",
            ]
        )
    labels = pd.DataFrame(responses, columns=[ID, "group", "age", "sex"])
    audit.update(
        {
            f"survey_people_{g}": int(v)
            for g, v in labels.groupby("group").size().items()
        }
    )
    voice = voice.merge(labels, on=ID, how="left", validate="many_to_one")
    voice["day"] = days(voice[TIME])
    voice["reason"] = ""
    for mask, reason in [
        (voice[ID].eq(""), "missing_voice_id"),
        (voice.group.isna(), "no_demographic_join"),
        (voice.group.eq("absent_diagnosis"), "absent_diagnosis"),
        (voice.group.eq("conflicting_diagnosis"), "conflicting_diagnosis"),
    ]:
        mask &= voice.reason.eq("")
        audit[reason] += int(mask.sum())
        voice.loc[mask, "reason"] = reason
    linked = voice[voice.reason.eq("")].copy()
    # Inspect conflicting owners before removing any duplicate metadata rows.
    conflict_record = voice.groupby(KEY)[[ID, FILE, TIME]].nunique().max(axis=1)
    conflict_handle = voice.groupby(FILE)[ID].nunique()
    linked = linked.sort_values([ID, TIME, KEY, FILE], kind="stable")
    for mask, reason in [
        (linked[KEY].eq(""), "missing_record_id"),
        (
            linked[KEY].isin(conflict_record[conflict_record.gt(1)].index),
            "conflicting_record",
        ),
        (linked.duplicated(KEY), "duplicate_record"),
        (linked[FILE].eq(""), "missing_handle"),
        (
            linked[FILE].isin(conflict_handle[conflict_handle.gt(1)].index),
            "shared_handle",
        ),
        (linked.day.eq(""), "invalid_timestamp"),
    ]:
        linked.loc[mask & linked.reason.eq(""), "reason"] = reason
    valid = linked.reason.eq("")
    linked.loc[linked.loc[valid].duplicated(FILE).loc[lambda s: s].index, "reason"] = (
        "duplicate_handle"
    )
    audit["linked_rows"] = len(linked)
    audit.update(
        {f"metadata_{k}": int(v) for k, v in linked.reason.value_counts().items() if k}
    )
    # Record-level denominators include metadata failures; extra copies of the same event are counted in audit only.
    clips = linked[
        ~linked.reason.isin(
            ["duplicate_record", "conflicting_record", "missing_record_id"]
        )
    ].copy()
    manifest = split(clips[[ID, "group"]].drop_duplicates())
    clips = clips.merge(manifest, on=[ID, "group"], validate="many_to_one").sort_values(
        ["partition", ID, "day", KEY]
    )
    return clips.reset_index(drop=True), manifest, dict(audit)
