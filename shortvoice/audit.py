"""Summarize measurement support and repeatability independently of predictions."""

import os

os.environ["MPLBACKEND"] = "Agg"
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from shortvoice.acoustics import CORE, UNITS, track
from shortvoice.common import PRIVATE, PUBLIC, setup
from shortvoice.extraction import sample_for
from shortvoice.model import repeat_stats

DURATION = [-0.01, 0.199999, 0.299999, 0.399999, 1]
LABELS = ["<0.20", "0.20–<0.30", "0.30–<0.40", "≥0.40"]
COLORS = {"HC": "#186a92", "PD": "#bf622b"}


def chart(name):
    plt.savefig(PUBLIC / (name + ".png"), dpi=160, bbox_inches="tight")
    plt.close()


def run():
    setup()
    d = pd.read_csv(PRIVATE / "features.csv")
    dev = d.query("partition!='test'").copy()
    dev["voiced_bin"] = pd.cut(dev.voiced_s, DURATION, labels=LABELS)
    dev["pairs_bin"] = pd.cut(
        dev.admissible_pairs,
        [-1, 19, 39, 79, np.inf],
        labels=["0–19", "20–39", "40–79", "80+"],
    )
    avail = []
    for scope, cols, data in [
        ("all_clips", ["group"], d),
        ("development", ["group"], dev),
        ("voiced_seconds", ["group", "voiced_bin"], dev),
        ("period_pairs", ["group", "pairs_bin"], dev),
    ]:
        for key, x in data.groupby(cols, observed=True):
            for name in UNITS:
                v = x[name].notna()
                avail.append(
                    {
                        "scope": scope,
                        "group": key[0],
                        "bin": key[-1] if len(cols) > 1 else "all",
                        "feature": name,
                        "valid_clips": int(v.sum()),
                        "clips": len(x),
                        "pct": 100 * v.mean(),
                        "valid_speakers": x.loc[v, "speaker"].nunique(),
                        "speakers": x.speaker.nunique(),
                        "speaker_pct": 100
                        * x.loc[v, "speaker"].nunique()
                        / x.speaker.nunique(),
                    }
                )
    pd.DataFrame(avail).to_csv(PUBLIC / "availability.csv", index=False)
    reasons = []
    for (partition, group), x in d.groupby(["partition", "group"]):
        for name in UNITS:
            for reason, count in (
                x[name + "_reason"]
                .astype("string")
                .fillna("defined")
                .value_counts()
                .items()
            ):
                reasons.append(
                    {
                        "partition": partition,
                        "group": group,
                        "feature": name,
                        "reason": reason,
                        "count": count,
                    }
                )
    pd.DataFrame(reasons).to_csv(PUBLIC / "measurement_outcomes.csv", index=False)
    repeats = []
    for g, x in [("combined", dev), *dev.groupby("group")]:
        for name in UNITS:
            ds = repeat_stats(x, name)
            iqr = x[name].quantile(0.75) - x[name].quantile(0.25)
            repeats.append(
                {
                    "group": g,
                    "feature": name,
                    "unit": UNITS[name],
                    "repeat_speakers": len(ds),
                    "median_abs_diff": np.median(ds),
                    "q25": np.quantile(ds, 0.25),
                    "q75": np.quantile(ds, 0.75),
                    "clip_iqr": iqr,
                    "delta_over_iqr": np.median(ds) / iqr,
                }
            )
    pd.DataFrame(repeats).to_csv(PUBLIC / "repeatability.csv", index=False)
    dev[list(UNITS)].corr(method="spearman").rename_axis("feature").to_csv(
        PUBLIC / "correlations.csv"
    )

    def octave(clip):
        times, hz, _ = track(sample_for(clip))
        del times
        pairs = (hz[:-1] > 0) & (hz[1:] > 0)
        return bool((np.abs(np.log2(hz[1:][pairs] / hz[:-1][pairs])) > 0.8).any())

    dev["pitch_jump"] = dev["clip"].map(octave)
    extremes = []
    for name in CORE:
        low, high = dev[name].quantile([0.01, 0.99])
        for tail, x in [
            ("bottom_1pct", dev[dev[name] <= low]),
            ("top_1pct", dev[dev[name] >= high]),
        ]:
            extremes.append(
                {
                    "feature": name,
                    "tail": tail,
                    "clips": len(x),
                    "minimum": x[name].min(),
                    "maximum": x[name].max(),
                    "near_clipping": int((x.clipping >= 0.005).sum()),
                    "below_minus50": int((x.rms_dbfs < -50).sum()),
                    "min_period_pairs": x.admissible_pairs.min(),
                    "max_period_pairs": x.admissible_pairs.max(),
                    "octave_like_jumps": int(x.pitch_jump.sum()),
                    "near_pitch_limit": int(((x.Pitch < 66) | (x.Pitch > 540)).sum()),
                }
            )
    pd.DataFrame(extremes).to_csv(PUBLIC / "extremes.csv", index=False)
    diagnostics = []
    for g, x in dev.groupby("group"):
        diagnostics.append(
            {
                "group": g,
                "clips": len(x),
                "below_minus50": int((x.rms_dbfs < -50).sum()),
                "median_dbfs": x.rms_dbfs.median(),
                "near_clipping": int((x.clipping >= 0.005).sum()),
                "median_voiced_s": x.voiced_s.median(),
                "min_pulses": x.pulses.min(),
                "median_pulses": x.pulses.median(),
                "max_pulses": x.pulses.max(),
                "min_pairs": x.admissible_pairs.min(),
                "median_pairs": x.admissible_pairs.median(),
                "max_pairs": x.admissible_pairs.max(),
            }
        )
    pd.DataFrame(diagnostics).to_csv(PUBLIC / "signal_quality.csv", index=False)
    short = (
        d[d.voiced_s.between(0.20, 0.30)]
        .groupby(["partition", "group"])
        .agg(speakers=("speaker", "nunique"), takes=("clip", "size"))
    )
    short.reindex(d.groupby(["partition", "group"]).size().index, fill_value=0).to_csv(
        PUBLIC / "natural_short_intervals.csv"
    )
    counts = []
    for g, x in [("all", d), *d.groupby("group")]:
        counts.append(
            {
                "group": g,
                "clips": len(x),
                "file_min": x.file_s.min(),
                "file_max": x.file_s.max(),
                "voiced_min": x.voiced_s.min(),
                "voiced_median": x.voiced_s.median(),
                "voiced_max": x.voiced_s.max(),
                "below_020": int((x.voiced_s < 0.20).sum()),
                "from_020_to_030": int(x.voiced_s.between(0.20, 0.30).sum()),
                "voiced_at_max": int((x.voiced_s == x.voiced_s.max()).sum()),
            }
        )
    pd.DataFrame(counts).to_csv(PUBLIC / "durations.csv", index=False)
    crops = pd.read_csv(PRIVATE / "crops.csv")
    matched = set(crops.loc[crops.length.eq(0.30), "clip"])
    windows = []
    for length, x in crops.groupby("length"):
        orig = dev.set_index("clip")
        y = x.set_index("clip")
        for g, ids in dev.groupby("group").groups.items():
            cohort = dev.loc[ids, "clip"]
            qual = cohort[cohort.isin(y.index)]
            use = qual[qual.isin(matched)]
            for name in CORE:
                delta = (y.loc[use, name] - orig.loc[use, name]).abs()
                windows.append(
                    {
                        "crop_s": length,
                        "group": g,
                        "feature": name,
                        "unit": UNITS[name],
                        "development": len(cohort),
                        "qualifying": len(qual),
                        "matched": len(use),
                        "valid_pairs": delta.count(),
                        "median_abs_diff_vs_full": delta.median(),
                        "q75_abs_diff_vs_full": delta.quantile(0.75),
                    }
                )
    pd.DataFrame(windows).to_csv(PUBLIC / "matched_windows.csv", index=False)
    # A joint count plot remains legible when every file has identical length.
    fig, ax = plt.subplots(figsize=(7, 3.6), layout="constrained")
    for (g, x), marker, offset in zip(d.groupby("group"), ["o", "x"], [-0.001, 0.001]):
        n = x.groupby(["file_s", "voiced_s"]).size().reset_index(name="n")
        ax.scatter(
            n.file_s + offset,
            n.voiced_s,
            s=18 + 6 * n.n,
            marker=marker,
            alpha=0.65,
            c=COLORS[g],
            label=g,
        )
    ax.set(
        xlabel="WAV duration (s) · symbols offset for legibility",
        ylabel="Longest continuous voicing (s)",
        title=f"File length and pitch-supported time · {len(d)} original takes",
        xticks=[0.48],
        xlim=(0.472, 0.488),
    )
    ax.legend(title="Area scales with count")
    chart("durations")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.7), layout="constrained")
    for ax, (g, x) in zip(axes, dev.groupby("group")):
        table = x.groupby("voiced_bin", observed=False)[CORE].count().T
        bins = x.groupby("voiced_bin", observed=False).size()
        rate = table.div(bins.replace(0, np.nan), axis=1)
        ax.imshow(rate, aspect="auto", vmin=0, vmax=1, cmap="Blues")
        for i in range(len(CORE)):
            for j, n in enumerate(bins):
                ax.text(
                    j,
                    i,
                    f"{int(table.iloc[i, j])}/{n}" if n else "—",
                    ha="center",
                    va="center",
                    color="white" if n and rate.iloc[i, j] > 0.6 else "black",
                    fontsize=8,
                )
        ax.set(
            xticks=range(4),
            xticklabels=LABELS,
            yticks=range(5),
            yticklabels=CORE,
            title=g + " development takes",
            xlabel="Continuous voicing (s)",
        )
    chart("availability")
    fig, axes = plt.subplots(1, 5, figsize=(10, 3.4), layout="constrained")
    for ax, name in zip(axes, CORE):
        for j, (g, x) in enumerate(dev.groupby("group")):
            vals = repeat_stats(x, name)
            ax.boxplot([vals], positions=[j], widths=0.55, showfliers=True)
        ax.set(
            xticks=[0, 1],
            xticklabels=["HC", "PD"],
            title=name,
            ylabel=f"Absolute take difference ({UNITS[name]})",
        )
    fig.suptitle(
        "Each point in the distribution is one speaker’s median pair difference"
    )
    chart("repeatability")


if __name__ == "__main__":
    run()
