"""Rebuild the two opening illustrations from the published Phase 9 reference WAV."""

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from scipy.io import wavfile
from scipy.signal import stft

ROOT = Path(__file__).resolve().parents[1]


def render(path):
    reference = json.loads((ROOT / "reports/phase_09/verification.json").read_text())[
        "source_audio"
    ]
    if hashlib.sha256(path.read_bytes()).hexdigest() != reference["wav_sha256"]:
        raise ValueError("Expected the documented P01_VWL.wav reference recording")
    rate, samples = wavfile.read(path)
    mono = samples.astype(float).mean(axis=1) / -float(np.iinfo(samples.dtype).min)
    duration = len(mono) / rate
    folder = ROOT / "phase9/ui/story"
    for mode in ("frequency", "amplitude"):
        fig, ax = plt.subplots(figsize=(6, 2.65), dpi=156, facecolor="#101728")
        fig.subplots_adjust(left=0.119, right=0.985, top=0.92, bottom=0.225)
        ax.set_facecolor("#101728")
        if mode == "frequency":
            f, t, z = stft(mono, rate, nperseg=1024, noverlap=832)
            db = 20 * np.log10(np.maximum(abs(z) / abs(z).max(), 1e-8))
            colors = LinearSegmentedColormap.from_list(
                "voice",
                ["#101728", "#21264d", "#55499d", "#9382f0", "#89e4ff", "#d2fff1"],
            )
            ax.pcolormesh(
                t,
                f / 1000,
                db,
                vmin=-66,
                vmax=0,
                cmap=colors,
                shading="auto",
                rasterized=True,
            )
            ax.set(ylim=(0, 3), yticks=[0, 1, 2, 3], ylabel="Frequency (kHz)")
        else:
            blocks = np.array_split(mono, 1050)
            t = (np.arange(len(blocks)) + 0.5) * duration / len(blocks)
            ax.fill_between(
                t,
                [v.min() for v in blocks],
                [v.max() for v in blocks],
                color="#81e5d4",
                linewidth=0,
            )
            ax.set(ylim=(-1, 1), yticks=[-1, 0, 1], ylabel="Amplitude")
        ax.set(
            xlim=(0, duration), xticks=np.arange(int(duration) + 1), xlabel="Time (s)"
        )
        ax.tick_params(colors="#c4d2e8", labelsize=11, length=0, pad=4)
        ax.xaxis.label.set(color="#cad7ea", size=11)
        ax.yaxis.label.set(color="#cad7ea", size=11)
        ax.spines[:].set_visible(False)
        ax.grid(color="#d2e2ff", alpha=0.14, linewidth=0.5)
        fig.savefig(folder / f"{mode}.png")
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wav", type=Path)
    render(parser.parse_args().wav)
