"""Reproduce the UCI ingestion, patient split, training audit, figures and report."""
from hashlib import sha256
import json
import re

import numpy as np
import pandas as pd
from PIL import Image

from phase2.audit import audit
from phase2.dataset import FIG, ID, RAW, REPORT, ROOT, SEED, ingest, partition
from phase2.figures import (NAMES, correlation_plot, coverage_plot, distribution_plot,
                            motor_plot, split_plot, trends_plot)
from phase2.report import write_report


def main():
    REPORT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    train, summary = partition(ingest())
    split_plot(summary)
    train, days, patients, examples, medians, acoustics, daily, spread, corr, quality = audit(train)
    coverage_plot(days, patients)
    motor_plot(train, daily, examples)
    distribution_plot(train, medians)
    trends_plot(daily, examples)
    correlation_plot(corr, len(medians))
    write_report(summary, train, days, patients, examples, acoustics, daily, spread, corr, quality)

    manifest = pd.read_csv(ROOT / "split_manifest.csv")
    allowed = set(manifest.loc[manifest.partition.eq("train"), ID])
    assert set(train[ID]) == set(days[ID]) == set(patients.index) == set(medians.index) == allowed
    assert set(daily.index.get_level_values(ID)) == allowed and set(examples) <= allowed
    for name in ["patient_coverage", "patient_acoustic_medians", "recording_days", "acoustic_review_flags"]:
        assert set(pd.read_csv(REPORT / f"{name}.csv")[ID]) <= allowed
    assert np.all(acoustics.valid + acoustics.missing_or_nonfinite == len(train))
    assert days.recordings.sum() == patients.recordings.sum() == len(train)
    for name in NAMES:
        with Image.open(FIG / (name + ".png")) as picture:
            assert picture.format == "PNG" and min(picture.size) >= 600
            picture.load()
    narrative = (REPORT / "audit_report.md").read_text()
    for target in re.findall(r'\]\(([^)]+)\)', narrative):
        if not target.startswith("https://"):
            assert (REPORT / target).is_file(), target
    assert (RAW / "provenance.json").exists() and (ROOT / "README.md").exists()
    verification = {"seed": SEED, "split_method": "PCG64 permutation of sorted numeric IDs, first 25 train, next 13 test, last 4 validation",
                    "manifest_sha256": sha256((ROOT / "split_manifest.csv").read_bytes()).hexdigest(),
                    "input_recordings": int(summary.recordings.sum()), "mapped_recordings": int(summary.recordings.sum()),
                    "distinct_assigned_patients": len(manifest), "overlapping_patients": int(manifest[ID].duplicated().sum()),
                    "exploratory_ids": sorted(allowed), "example_ids_in_coverage_order": examples,
                    "exploratory_recordings": len(train), "exploratory_patient_days": len(days),
                    "train_quality": quality, "verified_png_files": [n + ".png" for n in NAMES]}
    (REPORT / "verification.json").write_text(json.dumps(verification, indent=2) + "\n")
    print(summary.to_string(float_format=lambda v: f"{v:.2f}"))
    print(f"Verified {len(NAMES)} figures. Manifest SHA-256 {verification['manifest_sha256']}")
    print(REPORT / "audit_report.md")


if __name__ == "__main__":
    main()
