"""PNG exports. Only Figure 1 accepts aggregate holdout counts."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MaxNLocator, NullLocator
import numpy as np

from .dataset import FEATURES, FIG, ID, JITTER, REP, SHIMMER

BLUE = "#236182"
TEAL = "#187668"
ORANGE = "#aa5526"
COLORS = [BLUE, ORANGE, TEAL]
NAMES = ["01_split", "02_coverage", "03_motor_updrs", "04_acoustics", "05_acoustic_trends", "06_correlation"]
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#798995", "axes.titlelocation": "left", "axes.titleweight": "bold",
                     "text.color": "#1d3542", "axes.labelcolor": "#1d3542", "axes.axisbelow": True,
                     "legend.frameon": False, "savefig.facecolor": "white"})


def finish(fig, number, title):
    fig.suptitle(title, fontsize=17, fontweight="bold")
    fig.savefig(FIG / (NAMES[number-1] + ".png"), dpi=160, bbox_inches="tight", pad_inches=.18)
    plt.close(fig)


def split_plot(summary):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.3), layout="constrained")
    for ax, metric in zip(axes, ["patients", "recordings"]):
        counts = summary[metric]
        bars = ax.bar(summary.index.str.title(), counts, color=COLORS, width=.6)
        labels = [f"{n:,} ({p:.1f}%)" for n, p in zip(counts, summary[metric+"_pct"])]
        ax.bar_label(bars, labels=labels, padding=5)
        ax.set(ylim=(0, counts.max()*1.22), ylabel=metric.capitalize(), title=f"{counts.sum():,} {metric}")
        ax.grid(axis="y", alpha=.15)
    finish(fig, 1, "Patient assignment and recording volume")


def coverage_plot(days, patients):
    fig, (left, right) = plt.subplots(1, 2, sharey=True, figsize=(12, 7.4), width_ratios=[1, 2.3], layout="constrained")
    order = patients.sort_values(["recordings", ID]).index
    positions = np.arange(len(order))
    bars = left.barh(positions, patients.loc[order, "recordings"], color=BLUE, height=.65)
    left.bar_label(bars, padding=3, fontsize=8)
    left.set(yticks=positions, yticklabels=order, ylabel="Training patient ID", xlabel="Recordings", xlim=(0, 195))
    for y, subject in enumerate(order):
        subset = days[days[ID].eq(subject)]
        right.scatter(subset.day, [y]*len(subset), marker="|", s=65, color=TEAL)
    right.set(xlabel="Elapsed day since recruitment", title=f"{len(days)} observed patient-days")
    right.grid(axis="x", alpha=.2)
    left.set_title(f"{patients.recordings.sum():,} recordings")
    finish(fig, 2, f"Recording coverage across {len(patients)} training patients")


def line(ax, series, color, label):
    # Keep observed points visible and break line segments across gaps longer than two weeks.
    for _, segment in series.groupby(series.index.to_series().diff().gt(14).cumsum()):
        ax.plot(segment.index, segment.values, linewidth=1, color=color, alpha=.8)
    ax.scatter(series.index, series, s=14, color=color, label=label, zorder=3)


def motor_plot(train, daily, examples):
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.6), layout="constrained")
    left.hist(train.motor_UPDRS, bins=24, color=BLUE, edgecolor="white")
    left.set(xlabel="Interpolated motor UPDRS (points)", ylabel="Recordings", title=f"{len(train):,} training recordings")
    for subject, color in zip(examples, COLORS):
        series = daily.loc[subject, "motor_UPDRS"]
        line(right, series, color, f"ID {subject} · {len(series)} days")
    right.set(xlabel="Elapsed day since recruitment", ylabel="Interpolated motor UPDRS (points)",
              title="Median score on each observed day")
    right.legend(fontsize=9)
    finish(fig, 3, "Distribution and trajectories of interpolated motor scores")


def distribution_plot(train, medians):
    fig, axes = plt.subplots(4, 4, figsize=(15, 11.5), layout="constrained", sharey=True)
    units = {"HNR": "dB", "Shimmer(dB)": "dB", "Jitter(Abs)": "original file scale",
             "Jitter(%)": "original file scale", "DFA": "exponent", "RPDE": "index", "PPE": "index"}
    for i, (feature, ax) in enumerate(zip(FEATURES, axes.flat)):
        for values, color, label in [(train[feature], BLUE, "Recordings"), (medians[feature], ORANGE, "Patient medians")]:
            ordered = np.sort(values.dropna())
            ax.step(np.r_[ordered[0], ordered], np.arange(len(ordered)+1)/len(ordered),
                    where="post", color=color, label=label, lw=1.8)
        log = feature in JITTER + SHIMMER + ["NHR"]
        if log:
            ax.set_xscale("log")
            ax.xaxis.set_minor_locator(NullLocator())
            lower, upper = train[feature].min(), train[feature].max()
            ax.set_xticks(np.geomspace(lower, upper, 4))
            ax.xaxis.set_major_formatter(FuncFormatter(lambda v, pos: f"{v:.2g}"))
        else:
            ax.xaxis.set_major_locator(MaxNLocator(4))
        ax.set(title=feature, xlabel=units.get(feature, "ratio") + (" · log scale" if log else ""),
               yticks=[0, .25, .5, .75, 1])
        if i % 4 == 0:
            ax.set_ylabel("Cumulative fraction")
        ax.grid(axis="y", alpha=.18)
    fig.legend(*axes.flat[0].get_legend_handles_labels(), loc="outside lower center", ncol=2)
    finish(fig, 4, f"Acoustic distributions across {len(train):,} recordings and {len(medians)} training patient medians")


def trends_plot(daily, examples):
    fig, axes = plt.subplots(3, 2, sharex=True, figsize=(12, 8.6), layout="constrained")
    for feature, (left, right), unit in zip(REP, axes, ["file scale", "ratio", "dB"]):
        right.axhline(0, color="#718087", linewidth=.8, linestyle="--")
        for subject, color in zip(examples, COLORS):
            values = daily.loc[subject, feature]
            label = f"ID {subject} · {len(values)} days"
            line(left, values, color, label)
            line(right, values - values.iloc[0], color, label)
        left.set_ylabel(f"{feature} ({unit})")
        right.set_ylabel(f"Change ({unit})")
        for ax in (left, right):
            ax.grid(axis="y", alpha=.18)
    axes[0,0].set_title("Daily median")
    axes[0,1].set_title("Daily median minus first-day median")
    for ax in axes[-1]:
        ax.set_xlabel("Elapsed day since recruitment")
    fig.legend(*axes[0,0].get_legend_handles_labels(), loc="outside lower center", ncol=3)
    finish(fig, 5, "Within-patient changes in pitch variation, amplitude variation, and HNR")


def correlation_plot(corr, n):
    fig, ax = plt.subplots(figsize=(12.2, 10.5), layout="constrained")
    matrix = corr.to_numpy()
    triangle = np.triu(np.ones_like(matrix, dtype=bool), k=1)
    im = ax.imshow(np.ma.masked_where(triangle, matrix), vmin=-1, vmax=1, cmap="RdBu_r")
    for i, j in zip(*np.tril_indices(len(corr))):
        value = matrix[i,j]
        ax.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=8,
                color="white" if abs(value) > .68 else "#152731")
    ax.set(xticks=np.arange(len(corr)), yticks=np.arange(len(corr)), yticklabels=corr.index)
    ax.set_xticklabels(corr.columns, rotation=60, ha="right")
    fig.colorbar(im, ax=ax, shrink=.58, label="Spearman rank correlation")
    finish(fig, 6, f"Acoustic correlations across {n} training patient medians")
