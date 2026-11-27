"""Fit the local input checker on VocalSet singing and normal-pitch Saarbrücken vowels."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import parselmouth as pm
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from phase9.acoustics import CEILING, FLOOR, STEP, decode
from phase9.spoken_vowels import read_nsp
from phase9.vowel import MODEL, voiced_frames

# Chosen prior to fitting or evaluating, evenly sampling the singer-number sequence.
HELD = {"f2", "f5", "f8", "m2", "m5", "m8"}
SINGERS = {*(f"f{i}" for i in range(1, 10)), *(f"m{i}" for i in range(1, 12))}
VOWELS = "aeiou"


def build(folder, spoken, output):
    x, y, w, files = [], [], [], {}
    labelled = [
        (folder / f"{speaker}_long_straight_{vowel}.wav", vowel)
        for speaker in sorted(SINGERS - HELD)
        for vowel in VOWELS
    ]
    spoken_files = [
        spoken / f"{session}-{vowel}_n.nsp"
        for session in [
            "9",
            "40",
            "48",
            "100",
            "156",
            "739",
            "804",
            "941",
            "961",
            "986",
            "994",
            "1027",
            "1029",
            "1031",
            "1036",
            "1071",
            "1098",
            "1110",
            "1128",
            "1144",
            "1170",
            "1208",
            "1344",
            "1354",
            "1585",
            "1844",
            "1851",
            "1883",
            "2041",
            "2054",
            "2108",
            "2259",
        ]
        for vowel in "aiu"
    ]
    labelled.extend((p, p.stem.split("-")[1][0]) for p in spoken_files)
    for path, vowel in labelled:
        sample = read_nsp(path) if path.suffix == ".nsp" else decode(path.read_bytes())
        sound = pm.Sound(sample.mono, sample.rate)
        pitch = sound.to_pitch_ac(
            time_step=STEP, pitch_floor=FLOOR, pitch_ceiling=CEILING
        )
        _, features, harmonics, _ = voiced_frames(sound, pitch)
        features = features[harmonics >= 0.05]
        if len(features) < 8:
            continue
        x.extend(features)
        y.extend([vowel] * len(features))
        w.extend([1 / len(features)] * len(features))
        files[path.name] = sha256(path.read_bytes()).hexdigest()
    x = np.array(x)
    w = np.array(w)
    y = np.array(y)
    # Give each vowel equal total weight, and each recording of that vowel equal weight.
    for vowel in VOWELS:
        w[y == vowel] *= len(labelled) / (len(VOWELS) * w[y == vowel].sum())
    scaler = StandardScaler().fit(x, sample_weight=w)
    classifier = LogisticRegression(C=5, max_iter=1000, random_state=42).fit(
        scaler.transform(x), y, sample_weight=w
    )
    m = {
        "version": "sustained-a-1",
        "source": "https://doi.org/10.5281/zenodo.1442513",
        "license": "CC BY 4.0",
        "spoken_source": "https://doi.org/10.5281/zenodo.16874898",
        "train_sha256": files,
        "held_out_singers": sorted(HELD),
        "classes": classifier.classes_.tolist(),
        "mean": scaler.mean_.tolist(),
        "scale": scaler.scale_.tolist(),
        "weights": classifier.coef_.tolist(),
        "bias": classifier.intercept_.tolist(),
    }
    output.write_text(json.dumps(m, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("spoken", type=Path)
    parser.add_argument("--output", type=Path, default=MODEL)
    args = parser.parse_args()
    build(args.folder, args.spoken, args.output)
