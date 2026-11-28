"""Render a Markdown summary from an existing aggregate results directory."""

import argparse
import json
from pathlib import Path

import pandas as pd


def render(folder):
    info = json.loads((folder / "evaluation.json").read_text())
    qc = pd.read_csv(folder / "quality.csv")
    examples = pd.read_csv(folder / "examples.csv")
    table = (
        qc.assign(usable=qc.clips.where(qc.reason == "usable", 0))
        .groupby(["source", "group", "partition"])[["clips", "usable"]]
        .sum()
    )
    lines = [
        "# Figshare screening and synthetic augmentation experiment",
        "",
        "The Figshare test metrics apply only to speakers whose recording passed the Phase 9 quality and sustained-vowel checks. Unusable clips are abstentions.",
        "",
        "| Source | Class | Split | Candidates | Usable |",
        "|---|---|---|---:|---:|",
    ]
    for (source, group, part), r in table.iterrows():
        lines.append(f"| {source} | {group} | {part} | {r.clips} | {r.usable} |")
    lines.extend(["", "## Real-speaker results", ""])
    for arm, m in info["models"].items():
        lines.append(
            f"Model {arm} used {m['real_train']} real and {m['generated_train']} generated training clips. The frozen log-odds threshold was {m['threshold']}. On usable test speakers it produced {m['tp']} true positives, {m['fn']} false negatives, {m['tn']} true negatives and {m['fp']} false positives."
        )
        lines.append("")
        for metric in ("sensitivity", "specificity", "balanced_accuracy", "roc_auc"):
            value = m[metric]
            lines.append(
                f"- {metric.replace('_', ' ')} = {value:.3f}"
                if value is not None
                else f"- {metric} unestimable"
            )
        lines.append("")
    lines += [
        info["augmentation_status"] + ".",
        "",
        "The source ZIP packages real PC-GITA control and PD archives. The nested archive under synthetic_signals matches the real PD archive byte-for-byte. The authors separately distribute the generated WAVs as tagged GitHub assets. The release text describes 1,000 generated clips per class. The table reports all actual audio members after excluding macOS sidecars. Generated assets were candidates solely for training. There is no synthetic test score.",
        "",
        "The generated WAV headers specify mono signed 16-bit PCM at 24 kHz. Every clip is 11,520 samples (0.48 seconds). Phase 9 requires at least 0.70 seconds of continuous voicing. Signal-level checks run first, so some short clips report low level. Figshare distributes mono float WAVs at 8 kHz. The recording filenames match the demographic workbook’s Sample ID and label, with one recording per participant as described in the study.",
        "",
        "## Accepted training examples",
        "",
        "| Class | Segment (s) | Median voiced pitch (Hz) | Jitter (%) | Shimmer (%) | HNR (dB) | NHR (ratio) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in examples.to_dict("records"):
        lines.append(
            f"| {r['group']} | {r['start']:.3f}–{r['end']:.3f} | {r['pitch_hz']:.2f} | {r['Jitter']:.3f} | {r['Shimmer']:.3f} | {r['HNR']:.2f} | {r['NHR']:.5f} |"
        )
    lines += [
        "",
        "The small validation and usable test cohorts, telephone channel and high retake rate limit the result. The study supplies no live microphone screening validation. The app displays **Screening unavailable**.",
        "",
        "[Quality exclusions](quality.csv) · [Formats](formats.csv) · [Evaluation and nested archive inventory](evaluation.json) · [Protocol and commands](../../docs/figshare_augmentation.md)",
    ]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    folder = parser.parse_args().folder
    (folder / "report.md").write_text(render(folder))
