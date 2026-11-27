"""Evaluate raw VocalSet long tones and fixed two-second excerpts on unseen singers."""

import argparse
import csv
import sys
from io import BytesIO
from pathlib import Path

import numpy as np
import parselmouth as pm
import soundfile as sf

from phase9.acoustics import CEILING, FLOOR, STEP, Retake, decode, prepare
from phase9.build_vowel_gate import HELD, VOWELS
from phase9.spoken_vowels import read_nsp


def excerpt(sample):
    sound = pm.Sound(sample.mono, sample.rate)
    pitch = sound.to_pitch_ac(time_step=STEP, pitch_floor=FLOOR, pitch_ceiling=CEILING)
    edges = np.diff(
        np.r_[False, pitch.selected_array["frequency"] > 0, False].astype(int)
    )
    starts = np.where(edges == 1)[0]
    ends = np.where(edges == -1)[0]
    if not len(starts):
        return None
    longest = int(np.argmax(ends - starts))
    center = (pitch.xs()[starts[longest]] + pitch.xs()[ends[longest] - 1]) / 2
    i = max(0, round((center - 1) * sample.rate))
    buf = BytesIO()
    sf.write(
        buf,
        sample.mono[i : i + 2 * sample.rate],
        sample.rate,
        format="WAV",
        subtype="FLOAT",
    )
    return decode(buf.getvalue())


def evaluate(folder):
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["singer", "vowel", "input", "accepted", "reason"])
    for speaker in sorted(HELD):
        for vowel in VOWELS:
            sample = decode(
                (folder / f"{speaker}_long_straight_{vowel}.wav").read_bytes()
            )
            for kind, clip in [("full", sample), ("2s", excerpt(sample))]:
                try:
                    if clip is None:
                        raise Retake("No voiced excerpt")
                    prepare(clip)
                    writer.writerow([speaker, vowel, kind, 1, ""])
                except Retake as exc:
                    writer.writerow([speaker, vowel, kind, 0, str(exc)])


def evaluate_spoken(folder):
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["session", "vowel", "accepted", "reason"])
    paths = sorted(folder.glob("*-?_n.nsp"))
    if not paths:
        raise ValueError("No normal-pitch NSP files")
    for path in paths:
        session, task = path.stem.split("-")
        try:
            prepare(read_nsp(path))
            passed = 1
            reason = ""
        except Retake as exc:
            passed = 0
            reason = str(exc)
        writer.writerow([session, task[0], passed, reason])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--spoken", action="store_true")
    args = parser.parse_args()
    (evaluate_spoken if args.spoken else evaluate)(args.folder)
