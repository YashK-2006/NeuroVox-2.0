"""Three private stages: index, fit and freeze, then evaluate the held-out cohort."""

import argparse
import contextlib
import fcntl
import json
import os
import platform
import subprocess
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import pandas as pd

from screening.corpus import (
    SEED,
    check_duplicate_audio,
    cohort_counts,
    digest,
    extract_partition,
    inventory,
)
from screening.features import INPUTS, SCHEMA
from screening.model import evaluate, gate, participant_scores, scores, select

ROOT = Path(__file__).resolve().parents[1]


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def read_table(path):
    return pd.read_csv(path, dtype={"participant": str})


def csv_out(frame, dest):
    frame.to_csv(dest, index=False)


def inputs():
    paths = [
        *(
            ROOT / "screening" / name
            for name in ("corpus.py", "features.py", "model.py", "workflow.py")
        ),
        ROOT / "screening/schema_v1.json",
        ROOT / "phase9/acoustics.py",
        ROOT / "phase9/vowel.py",
        ROOT / "phase9/vowel_model.json",
        ROOT / "docs/screening_protocol.md",
        ROOT / "requirements-screening.txt",
    ]
    return {str(p.relative_to(ROOT)): digest(p) for p in paths}


def versions():
    return {
        "python": platform.python_version(),
        **{
            k: version(k)
            for k in (
                "praat-parselmouth",
                "soundfile",
                "numpy",
                "scipy",
                "pandas",
                "scikit-learn",
                "joblib",
            )
        },
    }


def file_hashes(folder):
    return {f.name: digest(f) for f in sorted(folder.iterdir()) if f.is_file()}


@contextlib.contextmanager
def stage(out, name):
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".screening.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (out / name).exists():
            raise FileExistsError(
                f"{name} already exists; refusing to replace this stage"
            )
        with TemporaryDirectory(dir=out) as tmp:
            current = Path(tmp) / name
            current.mkdir()
            yield current
            current.rename(out / name)


def audit(root, out):
    with stage(out, "index") as dest:
        manifest, speakers, roster = inventory(root)
        csv_out(manifest, dest / "recording_manifest.csv")
        csv_out(speakers, dest / "split_manifest.csv")
        csv_out(roster, dest / "participant_roster.csv")
        save_json(
            dest / "source.json",
            {
                "doi": "10.5281/zenodo.13647600",
                "seed": SEED,
                "audio_root": str(root),
                "metadata": {
                    g: digest(root / "metadata" / f"metadata_{g}.csv")
                    for g in ("hc", "pd")
                },
            },
        )
        save_json(dest / "manifest_hashes.json", file_hashes(dest))


def check_index(root, out):
    idx = out / "index"
    hashes = json.loads((idx / "manifest_hashes.json").read_text())
    if any(digest(idx / k) != v for k, v in hashes.items()):
        raise ValueError("Index checksum mismatch")
    source = json.loads((idx / "source.json").read_text())
    if source["audio_root"] != str(root) or any(
        digest(root / "metadata" / f"metadata_{g}.csv") != v
        for g, v in source["metadata"].items()
    ):
        raise ValueError("Source path or cohort metadata mismatch")
    manifest = read_table(idx / "recording_manifest.csv")
    speakers = read_table(idx / "split_manifest.csv")
    if speakers.participant.duplicated().any():
        raise ValueError("Participant assigned more than once")
    expected = speakers.set_index("participant").partition
    candidates = manifest[manifest.sustained_a]
    if (
        set(expected.index) != set(candidates.participant)
        or not candidates.participant.map(expected).eq(candidates.partition).all()
    ):
        raise ValueError("Recording and speaker partitions disagree")
    return manifest


def extract(root, manifest, partition, dest):
    table = extract_partition(root, manifest, partition)
    csv_out(table, dest / "extraction.csv")
    counts = cohort_counts(table)
    csv_out(counts, dest / "cohort_counts.csv")
    rejected = (
        table[~table.usable]
        .groupby(["group", "reason"])
        .size()
        .rename("recordings")
        .reset_index()
    )
    csv_out(rejected, dest / "exclusions.csv")
    return table, counts


def train(root, out):
    with stage(out, "freeze") as dest:
        manifest = check_index(root, out)
        data, _ = extract(root, manifest, "development", dest)
        check_duplicate_audio(data)
        good = data[data.usable]
        models, c, log, folds = select(good)
        csv_out(log, dest / "cv_candidates.csv")
        csv_out(folds, dest / "cv_participants.csv")
        filename = dest / "estimators.joblib"
        joblib.dump(models, filename)
        reloaded = joblib.load(filename)
        for name in models:
            if not np.array_equal(
                scores(models, good)[name], scores(reloaded, good)[name]
            ):
                raise ValueError("Model reload changed development scores")
        save_json(
            dest / "freeze.json",
            {
                "schema": SCHEMA,
                "features": INPUTS,
                "selected_C": c,
                "positive_logit_threshold": 0,
                "participant_aggregation": "mean decision score",
                "seed": SEED,
                "versions": versions(),
                "configuration_hashes": inputs(),
                "index_hashes": file_hashes(out / "index"),
                "development_artifact_hashes": file_hashes(dest),
                "git_commit": subprocess.check_output(
                    ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
                ).strip(),
            },
        )


def final(root, out):
    with stage(out, "evaluation") as dest:
        frozen = out / "freeze"
        freeze = json.loads((frozen / "freeze.json").read_text())
        if (
            freeze["configuration_hashes"] != inputs()
            or freeze["index_hashes"] != file_hashes(out / "index")
            or freeze["versions"] != versions()
            or any(
                digest(frozen / k) != v
                for k, v in freeze["development_artifact_hashes"].items()
            )
        ):
            raise ValueError("Frozen code, data, environment or estimators differ")
        manifest = check_index(root, out)
        models = joblib.load(frozen / "estimators.joblib")
        test, counts = extract(root, manifest, "test", dest)
        dev = read_table(frozen / "extraction.csv")
        if set(dev.participant) & set(test.participant):
            raise ValueError("Participant overlap")
        check_duplicate_audio(dev, test)
        predictions = scores(models, test[test.usable])
        participants = participant_scores(predictions)
        csv_out(predictions, dest / "recording_scores.csv")
        csv_out(participants, dest / "participant_scores.csv")
        results = evaluate(predictions)
        csv_out(results, dest / "metrics.csv")
        reasons = gate(counts, results)
        save_json(
            dest / "demo_gate.json",
            {
                "passed": not reasons,
                "reasons": reasons,
                "calibrated": False,
                "freeze_sha256": digest(frozen / "freeze.json"),
            },
        )
        card = [
            "# NeuroVoz screening model card",
            "",
            "Seed-42 L2 logistic regression on Phase 9 acoustic measurements of sustained /a/.",
            f"Selected C = {freeze['selected_C']}. The decision threshold is zero log-odds. Repeat scores are averaged per speaker.",
            "",
            "## Cohort counts",
            "",
            "Development",
            "",
            read_table(frozen / "cohort_counts.csv").to_csv(index=False),
            "Test",
            "",
            counts.to_csv(index=False),
            "## Held-out results",
            "",
            results.to_csv(index=False),
            "The uncertainty bounds use stratified speaker-cluster bootstrap resampling. Performance is conditional on passing audio quality checks.",
            "",
            "## Research demo",
            "",
            "Performance gate passed."
            if not reasons
            else "Screening unavailable. " + "; ".join(reasons),
            "No probability calibration was fitted. The corpus used a clinical headset in Castilian Spanish speakers. Home microphone and prospective screening performance are unknown.",
            "See exclusions.csv and the frozen protocol for coverage and the complete rule.",
        ]
        (dest / "model_card.md").write_text("\n".join(card) + "\n")
        save_json(dest / "artifact_hashes.json", file_hashes(dest))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["index", "train", "evaluate"])
    parser.add_argument(
        "--corpus",
        required=True,
        type=Path,
        help="Approved v3 directory containing audios and metadata",
    )
    parser.add_argument(
        "--work", required=True, type=Path, help="Private output directory outside Git"
    )
    args = parser.parse_args()
    root, out = args.corpus.resolve(), args.work.resolve()
    if "PHASE8_UNLOCK" in os.environ:
        parser.error("PHASE8_UNLOCK must be unset")
    if (
        out.is_relative_to(ROOT)
        or root.is_relative_to(ROOT)
        or out.is_relative_to(root)
        or root.is_relative_to(out)
    ):
        parser.error(
            "Use separate private corpus and output folders outside the checkout"
        )
    if not (root / "audios").is_dir() or not (root / "metadata").is_dir():
        parser.error(
            "Approved unpacked NeuroVoz v3 corpus missing: expected audios/ and metadata/"
        )
    {"index": audit, "train": train, "evaluate": final}[args.stage](root, out)


if __name__ == "__main__":
    main()
