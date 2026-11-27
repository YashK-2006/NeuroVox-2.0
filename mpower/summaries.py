"""Aggregate-only quality, within-person variation and survey feasibility."""

import os

os.environ["MPLBACKEND"] = "Agg"
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from screening.features import INPUTS

from .cohort import ID, ITEMS, KEY, TIME, days, read


def quality(rows):
    counts, volumes = [], []
    for partition, block in [("all", rows), *rows.groupby("partition")]:
        for group, grp in block.groupby("group"):
            for stage, df in [("candidate", grp), ("usable", grp[grp.reason.eq("")])]:
                roster = grp[ID].unique()
                n = df.groupby(ID).size().reindex(roster, fill_value=0)
                d = (
                    df[df.day.ne("")]
                    .groupby(ID)
                    .day.nunique()
                    .reindex(roster, fill_value=0)
                )
                counts.append(
                    {
                        "partition": partition,
                        "group": group,
                        "stage": stage,
                        "people": int(n.gt(0).sum()),
                        "clips": len(df),
                        "patient_days": d.sum(),
                        "median_clips": n.median(),
                        "median_days": d.median(),
                        "people_2days": d.ge(2).sum(),
                        "people_5days": d.ge(5).sum(),
                        "people_10days": d.ge(10).sum(),
                        "pass_fraction": len(df) / len(grp),
                    }
                )
                if partition == "all":
                    for k, v in d.value_counts().sort_index().items():
                        volumes.append([group, stage, k, v])
    reasons = (
        rows.assign(outcome=rows.reason.replace("", "usable"))
        .groupby(["partition", "group", "outcome"])
        .size()
        .reset_index(name="clips")
    )
    return (
        pd.DataFrame(counts),
        reasons,
        pd.DataFrame(volumes, columns=["group", "stage", "days", "people"]),
    )


def medication(rows):
    # Do not publish arbitrary source text in aggregate reports.
    names = {
        "immediately before parkinson medication": "before",
        "just after parkinson medication (at your best)": "after",
        "another time": "other time",
        "i don't take parkinson medications": "no PD medication",
        "i don't take parkinson medication": "no PD medication",
        "": "missing",
    }
    labels = (
        rows.medTimepoint.str.lower()
        .str.replace("’", "'", regex=False)
        .map(names)
        .fillna("other/unknown")
    )
    df = rows.assign(timing=labels, usable=rows.reason.eq(""))
    return (
        df.groupby(["partition", "group", "timing"])
        .agg(
            clips=(KEY, "size"), usable_clips=("usable", "sum"), people=(ID, "nunique")
        )
        .reset_index()
    )


def repeatability(pred, threshold):
    cols = [*INPUTS, "acoustic"]
    daily = (
        pred.groupby([ID, "group", "day"], as_index=False)[cols]
        .mean()
        .sort_values([ID, "day"])
    )
    rows, flips, spread = [], [], []
    for group, grp in daily.groupby("group"):
        obs = grp.groupby(ID)
        sd = obs[cols].std(ddof=1).dropna()
        for key in cols:
            q = sd[key].quantile([0.25, 0.5, 0.75]).to_numpy()
            rows.append([group, key, len(sd), sd[key].mean(), *q])
        switch = []
        for _, person in obs:
            if len(person) < 2:
                continue
            flags = person.acoustic.to_numpy() >= threshold
            switch.append((flags[1:] != flags[:-1]).mean())
        flips.append(
            [
                group,
                len(switch),
                sum(x > 0 for x in switch),
                np.mean(switch) if switch else np.nan,
            ]
        )
        spread.extend((group, s) for s in sd.acoustic)
    return (
        pd.DataFrame(
            rows,
            columns=[
                "group",
                "measure",
                "repeat_speakers",
                "mean_within_sd",
                "q25",
                "median_within_sd",
                "q75",
            ],
        ),
        pd.DataFrame(
            flips,
            columns=[
                "group",
                "repeat_speakers",
                "ever_switched",
                "mean_adjacent_switch_fraction",
            ],
        ),
        pd.DataFrame(spread, columns=["group", "score_sd"]),
    )


def progression(path, usable):
    if not path.exists():
        return {"status": "survey unavailable"}, pd.DataFrame(
            columns=["item", "valid_rows", "invalid_nonempty_rows"]
        )
    df = read(path, [ID, TIME, KEY, *ITEMS])
    original = len(df)
    df = df.drop_duplicates()
    duplicate_copies = original - len(df)
    conflicts = df[KEY].duplicated(keep=False)
    conflict_rows = int(conflicts.sum())
    df = df[~conflicts & df[KEY].ne("") & df[ID].ne("")].copy()
    df["day"] = days(df[TIME])
    columns = [k for k in df if k.startswith("MDS-UPDRS")]
    valid = pd.DataFrame(index=df.index)
    items = []
    for key in columns:
        value = pd.to_numeric(df[key], errors="coerce")
        ok = value.isin([0, 1, 2, 3, 4])
        valid[key] = ok
        items.append([key, int(ok.sum()), int((df[key].ne("") & ~ok).sum())])
    complete = df[valid[ITEMS].all(axis=1) & df.day.ne("")].copy()
    voice = {k: set(v.day) for k, v in usable.groupby(ID)}
    repeated = pairs = voice_any = origin_overlap = both_overlap = 0
    for pid, grp in complete.groupby(ID):
        dates = sorted(grp.day.unique())
        repeated += len(dates) >= 2
        voiced = voice.get(pid, set())
        voice_any += bool(voiced & set(dates))
        offsets = np.array(dates, dtype="datetime64[D]").astype(int)
        has_pair = has_origin = has_both = False
        for i, t in enumerate(offsets):
            left, right = np.searchsorted(offsets, [t + 24, t + 33])
            if right > left:
                j = left + int(np.argmin(abs(offsets[left:right] - t - 28)))
                has_pair = True
                if dates[i] in voiced:
                    has_origin = True
                    has_both |= dates[j] in voiced
        pairs += has_pair
        origin_overlap += has_origin
        both_overlap += has_both
    return {
        "status": "available",
        "survey_rows": original,
        "exact_duplicate_rows": duplicate_copies,
        "conflicting_id_rows": conflict_rows,
        "dated_rows": int(df.day.ne("").sum()),
        "first_date": df.loc[df.day.ne(""), "day"].min()
        if df.day.ne("").any()
        else None,
        "last_date": df.loc[df.day.ne(""), "day"].max()
        if df.day.ne("").any()
        else None,
        "complete_item_rows": len(complete),
        "complete_people": complete[ID].nunique(),
        "repeated_complete_people": repeated,
        "people_with_same_day_voice": voice_any,
        "people_with_24_32_day_pair": pairs,
        "pair_and_origin_voice_people": origin_overlap,
        "pair_and_both_days_voice_people": both_overlap,
    }, pd.DataFrame(items, columns=["item", "valid_rows", "invalid_nonempty_rows"])


def plots(out, volume, reasons, spread, title):
    for name, label, xlabel, ylabel in [
        (
            "recording_days",
            "Usable recording days",
            "Distinct UTC recording days",
            "Participants",
        ),
        (
            "quality_exclusions",
            "Audio and metadata exclusions",
            "Excluded recordings",
            "Reason",
        ),
        (
            "score_variation",
            "Within-person screening score variation",
            "Within-person SD of daily log-odds",
            "Test participants",
        ),
    ]:
        fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
        if name == "recording_days":
            for group, g in volume[volume.stage == "usable"].groupby("group"):
                ax.plot(g.days, g.people, marker="o", label=group)
        elif name == "quality_exclusions":
            table = (
                reasons[reasons.outcome != "usable"]
                .groupby(["outcome", "group"])
                .clips.sum()
                .unstack(fill_value=0)
            )
            if len(table):
                table.plot.barh(ax=ax)
        else:
            bins = (
                np.histogram_bin_edges(spread.score_sd, bins=10) if len(spread) else []
            )
            for group, g in spread.groupby("group"):
                ax.hist(
                    g.score_sd, bins=bins, histtype="step", linewidth=2, label=group
                )
        ax.set(title=f"{title} · {label}", xlabel=xlabel, ylabel=ylabel)
        if ax.get_legend_handles_labels()[0]:
            ax.legend()
        else:
            ax.text(
                0.5,
                0.5,
                "No eligible observations",
                transform=ax.transAxes,
                ha="center",
            )
        fig.savefig(out / (name + ".png"), dpi=140)
        plt.close(fig)
