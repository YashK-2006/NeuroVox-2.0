import argparse
import os

os.environ["MPLBACKEND"] = "Agg"
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from phase9.acoustics import Retake, Sample, decode, prepare
from shortvoice.acoustics import CORE, extract, track
from shortvoice.common import PRIVATE, PUBLIC, setup


def sample_for(clip):
    return decode((PRIVATE / "wav" / (clip + ".wav")).read_bytes())


def waveform_figure(examples, path):
    fig, axes = plt.subplots(
        len(examples),
        1,
        figsize=(8, 2.45 * len(examples)),
        squeeze=False,
        layout="constrained",
    )
    for ax, (title, sample) in zip(axes[:, 0], examples):
        times, freq, bounds = track(sample)
        row, pulses = extract(sample, (times, freq, bounds))
        ax.plot(
            np.arange(len(sample.mono)) / sample.rate,
            sample.mono,
            lw=0.6,
            color="#234565",
        )
        ax.axvspan(
            bounds[0] / sample.rate,
            bounds[1] / sample.rate,
            color="#13ad95",
            alpha=0.18,
            label="Selected voice",
        )
        ax.plot(
            pulses,
            np.full(len(pulses), 0.95),
            "|",
            transform=ax.get_xaxis_transform(),
            color="#ca531c",
            label="Pulses",
        )
        ax.scatter(
            times[freq > 0],
            np.full((freq > 0).sum(), 0.06),
            s=5,
            transform=ax.get_xaxis_transform(),
            color="#179174",
            label="Voiced frames",
        )
        ax.set(
            title=f"{title} · {row['used_s']:.2f} s selected · {row['pulses']} pulses",
            xlabel="Time (s)",
            ylabel="Amplitude (FS)",
        )
    axes[0, 0].legend(fontsize=8, ncols=3)
    fig.savefig(path, dpi=155)
    plt.close(fig)


def run(mode):
    setup()
    d = pd.read_csv(PRIVATE / "eligible.csv")
    if mode == "pilot":
        d = d.query("partition=='train'").groupby("group").head(9)
    rows, crops = [], []
    examples = []
    for r in d.itertuples():
        sample = sample_for(r.clip)
        tr = track(sample)
        row, _ = extract(sample, tr)
        rows.append(dict(clip=r.clip, **row))
        if mode == "pilot" and not any(
            title.startswith(r.group) for title, _ in examples
        ):
            examples.append((r.group + " training take", sample))
        if mode != "pilot" and r.partition != "test":
            for length in [0.20, 0.25, 0.30]:
                n = round(length * sample.rate)
                i, j = tr[2]
                if j - i >= n:
                    start = (i + j - n) // 2
                    crop, _ = extract(sample, tr, (start, start + n))
                    crops.append(dict(clip=r.clip, length=length, **crop))
    result = d.merge(pd.DataFrame(rows), on="clip", validate="one_to_one")
    if mode == "pilot":
        waveform_figure(examples, PRIVATE / "pilot.png")
        result.to_csv(PRIVATE / "pilot.csv", index=False)
        print(result.groupby("group")[CORE].count())
        print("Shared live retake for pilot:", end=" ")
        try:
            prepare(examples[0][1])
        except Retake as exc:
            print(exc)
        else:
            raise AssertionError("Expected short live retake")
    else:
        result.to_csv(PRIVATE / "features.csv", index=False)
        pd.DataFrame(crops).to_csv(PRIVATE / "crops.csv", index=False)
        dev = result.query("partition!='test'")
        complete = dev[CORE].notna().all(axis=1)
        examples = [
            ("All five core measurements", sample_for(dev[complete].iloc[0]["clip"]))
        ]
        if (~complete).any():
            bad = dev[~complete].sort_values("voiced_s").iloc[0]
            examples.append(("Incomplete extraction", sample_for(bad["clip"])))
        else:
            examples.append(
                (
                    "Shortest detected development interval",
                    sample_for(dev.sort_values("voiced_s").iloc[0]["clip"]),
                )
            )
            ref = examples[0][1]
            examples.append(
                (
                    "Unsuccessful control (constructed silence)",
                    Sample(np.zeros_like(ref.mono), ref.rate, 0.0, "fixture"),
                )
            )
        waveform_figure(examples, PUBLIC / "waveforms.png")
        print(result.groupby("group")[CORE].count())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["pilot", "all"])
    run(p.parse_args().mode)
