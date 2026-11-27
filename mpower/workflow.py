"""Resumable private mPower benchmark. Run with python -m mpower.workflow --help."""

import argparse
import fcntl
import json
import os
import sqlite3
import subprocess
from contextlib import closing
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from screening.corpus import digest
from screening.features import INPUTS, SCHEMA
from screening.workflow import save_json, stage, versions

from .audio import measure
from .cohort import FILE, ID, KEY, SEED, inventory, read
from .models import NAMES, evaluate, fit, predictions, score
from .source import ROOT, connection, fetch_tables, private, remote_files
from .summaries import medication, plots, progression, quality, repeatability


def manifest(source):
    files = [
        source / "voice.csv",
        source / "demographics.csv",
        *(
            p
            for p in (
                source / "mds.csv",
                source / "file_map.csv",
                source / "synthetic_fixture.json",
            )
            if p.exists()
        ),
    ]
    code = [
        *sorted((ROOT / "mpower").glob("*.py")),
        ROOT / "screening/features.py",
        ROOT / "screening/model.py",
        ROOT / "screening/schema_v1.json",
        ROOT / "phase9/acoustics.py",
        ROOT / "phase9/vowel.py",
        ROOT / "phase9/vowel_model.json",
        ROOT / "docs/mpower.md",
        ROOT / "requirements-mpower.txt",
    ]
    return {
        "source_root": str(source),
        "source_sha256": {p.name: digest(p) for p in files},
        "code_sha256": {str(p.relative_to(ROOT)): digest(p) for p in code},
        "seed": SEED,
        "versions": {
            **versions(),
            **{k: version(k) for k in ("synapseclient", "matplotlib", "av")},
        },
    }


def load_map(source):
    path = source / "file_map.csv"
    if not path.exists():
        return None
    m = read(path, [FILE, "path"])
    if m[FILE].duplicated().any():
        raise ValueError("Duplicate handles in local file map")
    return {k: private(source / v) for k, v in zip(m[FILE], m.path, strict=True) if v}


def extract_batches(rows, source, work, db, batch_size):
    cached = {r[0] for r in db.execute("SELECT record FROM results")}
    pending = rows[rows.reason.eq("") & ~rows[KEY].isin(cached)]
    local = load_map(source)
    syn = connection(work / "synapse-cache") if local is None and len(pending) else None
    for start in range(0, len(pending), batch_size):
        batch = pending.iloc[start : start + batch_size]
        files = local if local is not None else remote_files(syn, batch)
        with db:
            for _, r in batch.iterrows():
                path = files.get(r[FILE])
                result = measure(path)
                if path and path.is_file():
                    result["source_sha256"] = digest(path)
                db.execute(
                    "INSERT INTO results VALUES (?,?)",
                    (r[KEY], json.dumps(result, allow_nan=False)),
                )
    records = []
    stored = dict(db.execute("SELECT record,value FROM results"))
    for r in rows.to_dict("records"):
        result = json.loads(stored[r[KEY]]) if not r["reason"] else {}
        records.append({**r, **result})
    frame = pd.DataFrame(records).reindex(
        columns=[
            *rows.columns,
            "pcm_hash",
            "source_sha256",
            "start_sample",
            "end_sample",
            *INPUTS,
        ]
    )
    return frame


def deduplicate(rows):
    good = rows.reason.eq("")
    subset = rows[good].sort_values([ID, "day", KEY])
    if subset.groupby("pcm_hash")[ID].nunique().gt(1).any():
        raise ValueError(
            "Identical decoded audio across participants; evaluation stopped for provenance review"
        )
    duplicate = subset.duplicated("pcm_hash")
    frame = rows.copy()
    frame.loc[subset.index[duplicate], "reason"] = "duplicate_pcm"
    return frame


def as_markdown(df):
    def fmt(v):
        if pd.isna(v):
            return "—"
        return f"{v:.4g}" if isinstance(v, (float, np.floating)) else str(v)

    return "\n".join(
        [
            "| " + " | ".join(df.columns) + " |",
            "| " + " | ".join(["---"] * len(df.columns)) + " |",
            *[
                "| " + " | ".join(map(fmt, row)) + " |"
                for row in df.itertuples(index=False, name=None)
            ],
        ]
    )


def report(out, label, count, metrics, flip, prog):
    hold = metrics[
        (metrics.level == "single_recording")
        & metrics.model.str.startswith("acoustic minus")
    ]
    if label == "SYNTHETIC FIXTURE":
        evidence = "Simulated audio and artificial labels only. These results establish software behavior. Evidence for clinical discrimination, repeatability and a separate microphone validation study is pending real mPower data."
    elif len(hold) == 2 and hold.ci_low.gt(0).all():
        evidence = "Single-recording balanced accuracy exceeded both references with positive lower paired bounds on usable samples. This supports investigating a separate microphone validation study. Review group-specific retake rates before recruiting."
    else:
        evidence = "Single-recording evidence for incremental acoustic value over both references is inconclusive. Different microphones, self-reported labels and quality exclusions limit transfer."
    text = [
        f"# {label} · mPower benchmark",
        evidence,
        "## Recruitment and coverage",
        "A day is the UTC calendar day of the recording timestamp. Median clips and days include zero for candidate speakers with no usable recordings.",
        as_markdown(count),
        "## Screening on unseen people",
        "Each person contributes total weight one at both levels. Confusion entries in metrics.csv include speaker-equivalent counts and unweighted raw counts. Intervals are stratified speaker bootstrap percentiles.",
        as_markdown(
            metrics[
                metrics.metric.isin(
                    [
                        "sensitivity",
                        "specificity",
                        "balanced_accuracy",
                        "roc_auc",
                        "balanced_accuracy_gain",
                    ]
                )
            ]
        ),
        "## Repeated days",
        as_markdown(flip),
        "Daily values are arithmetic means. The within-SD distribution uses one estimate per person with multiple days. Adjacent observed days can be many calendar days apart.",
        "![Usable recording days](recording_days.png)",
        "![Exclusions](quality_exclusions.png)",
        "![Within-person variation](score_variation.png)",
        "## Survey feasibility",
        as_markdown(pd.DataFrame(prog.items(), columns=["measure", "value"])),
        "Only complete, comparable self-reported Part II subset observations count for pairing. The study did not administer clinician-rated motor Part III through this survey. No progression model was fitted.",
        "## Interpretation",
        "Age and sex may discriminate the enrolled groups. Medication timing, recording environment, repeat participation, self-report and the sustained-vowel quality filter affect who is represented. Single-recording outcomes condition on passing quality. These results do not establish performance on a new microphone.",
    ]
    (out / "report.md").write_text("\n\n".join(text) + "\n")
    (out / "model_card.md").write_text(
        f"# {label} · acoustic benchmark model\n\n"
        + evidence
        + "\n\nThe model uses the eleven schema-listed acoustic inputs, a training-weighted standardizer and L2 logistic regression. The demographics comparator fits age and sex separately. Participant prediction averages signed clip scores before applying the frozen threshold. No probability calibration or diagnostic use was evaluated. See frozen_choices.json, metrics.csv and cohort_counts.csv for model settings, uncertainty and coverage. The Streamlit app continues to display its existing screening status.\n"
    )


def run(source, work, cmd, batch_size=32, draws=2000):
    if "PHASE8_UNLOCK" in os.environ:
        raise RuntimeError("PHASE8_UNLOCK must be unset")
    source, work = private(source), private(work)
    if source == work or source.is_relative_to(work) or work.is_relative_to(source):
        raise ValueError("Keep source and run directories separate")
    if batch_size < 1 or draws < 1:
        raise ValueError("Positive batch size and bootstrap count required")
    work.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (
        (work / ".mpower.lock").open("a+") as lock,
        closing(sqlite3.connect(work / "features.sqlite")) as db,
    ):
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        db.execute(
            "CREATE TABLE IF NOT EXISTS results (record TEXT PRIMARY KEY, value TEXT NOT NULL)"
        )
        index = work / "index"
        identity = manifest(source)
        if not index.exists():
            clips, people, audit = inventory(source)
            with stage(work, "index") as dest:
                people.to_csv(dest / "split_manifest.csv", index=False)
                clips.to_csv(dest / "clips.csv", index=False)
                save_json(dest / "audit.json", audit)
                save_json(dest / "identity.json", identity)
                save_json(
                    dest / "checksums.json", {p.name: digest(p) for p in dest.iterdir()}
                )
        if any(
            digest(index / k) != v
            for k, v in json.loads((index / "checksums.json").read_text()).items()
        ):
            raise ValueError("Index checksum mismatch")
        if identity != json.loads((index / "identity.json").read_text()):
            raise ValueError(
                "Source, code or environment changed; use a new private run"
            )
        clips = read(index / "clips.csv")
        if cmd == "index":
            return
        if cmd == "evaluate" and (work / "evaluation").exists():
            raise FileExistsError("An evaluation already exists for this run")
        pilot = work / "pilot.json"
        if not pilot.exists():
            candidates = clips[clips.partition.eq("train") & clips.reason.eq("")].head(
                3
            )
            first = extract_batches(candidates, source, work, db, batch_size=3)
            decoded = int(first.pcm_hash.notna().sum())
            if not decoded:
                raise ValueError(
                    "Pilot failed to decode any training phonation files; inspect file mapping and input format"
                )
            save_json(
                pilot,
                {
                    "clips": len(first),
                    "decoded": decoded,
                    "usable": int(first.reason.eq("").sum()),
                },
            )
        if cmd == "pilot":
            return
        development = clips[clips.partition.ne("test")]
        dev = deduplicate(extract_batches(development, source, work, db, batch_size))
        usable = dev[dev.reason.eq("")]
        dev_digest = sha256(
            dev.sort_values(KEY).to_csv(index=False).encode()
        ).hexdigest()
        freeze = work / "freeze"
        if not freeze.exists():
            models, log = fit(
                usable[usable.partition.eq("train")],
                usable[usable.partition.eq("validation")],
            )
            with stage(work, "freeze") as dest:
                joblib.dump(models, dest / "models.joblib")
                check = joblib.load(dest / "models.joblib")
                for name in NAMES:
                    if not np.array_equal(
                        score(name, models[name], usable),
                        score(name, check[name], usable),
                    ):
                        raise ValueError("Reloaded predictions differ")
                log.to_csv(dest / "selection.csv", index=False)
                save_json(
                    dest / "choices.json",
                    {
                        n: {k: v for k, v in p.items() if k != "estimator"}
                        for n, p in models.items()
                    },
                )
                save_json(
                    dest / "provenance.json",
                    {
                        "git_base": subprocess.check_output(
                            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
                        ).strip(),
                        "index": digest(index / "checksums.json"),
                        "development_extract_sha256": dev_digest,
                        "aggregation": "mean decision score, positive at or above threshold",
                        "model_reload_identical": True,
                    },
                )
                save_json(
                    dest / "checksums.json", {p.name: digest(p) for p in dest.iterdir()}
                )
        if (
            json.loads((freeze / "provenance.json").read_text())[
                "development_extract_sha256"
            ]
            != dev_digest
        ):
            raise ValueError("Development extraction changed after freeze")
        if cmd == "train":
            return
        if any(
            digest(freeze / k) != v
            for k, v in json.loads((freeze / "checksums.json").read_text()).items()
        ) or json.loads((freeze / "provenance.json").read_text())["index"] != digest(
            index / "checksums.json"
        ):
            raise ValueError("Frozen configuration integrity failure")
        with stage(work, "evaluation") as dest:
            models = joblib.load(freeze / "models.joblib")
            test = extract_batches(
                clips[clips.partition.eq("test")], source, work, db, batch_size
            )
            all_rows = deduplicate(pd.concat([dev, test], ignore_index=True))
            test = all_rows[all_rows.partition.eq("test") & all_rows.reason.eq("")]
            pred = predictions(models, test)
            pred.to_csv(dest / "private_predictions.csv", index=False)
            out = dest / "aggregate"
            out.mkdir()
            count, excl, volume = quality(all_rows)
            metrics = evaluate(pred, models, draws)
            repeat, flip, spread = repeatability(pred, models["acoustic"]["threshold"])
            prog, items = progression(
                source / "mds.csv", all_rows[all_rows.reason.eq("")]
            )
            label = (
                "SYNTHETIC FIXTURE"
                if (source / "synthetic_fixture.json").exists()
                else "mPower real cohort"
            )
            for name, df in {
                "cohort_counts": count,
                "quality_outcomes": excl,
                "recording_days": volume,
                "metrics": metrics,
                "within_person_sd": repeat,
                "switching": flip,
                "medication_timing": medication(all_rows),
                "survey_items": items,
            }.items():
                df.insert(0, "source", label)
                df.to_csv(out / (name + ".csv"), index=False)
            save_json(
                out / "feature_schema.json",
                dict(
                    SCHEMA,
                    version="mpower-app-v1",
                    extractor="phase9.acoustics.analyze via screening.features.extract",
                ),
            )
            save_json(out / "survey_feasibility.json", dict(source=label, **prog))
            save_json(
                out / "cohort_audit.json",
                dict(source=label, **json.loads((index / "audit.json").read_text())),
            )
            save_json(
                out / "frozen_choices.json",
                dict(source=label, **json.loads((freeze / "choices.json").read_text())),
            )
            save_json(
                out / "verification.json",
                {
                    "source": label,
                    "freeze_sha256": digest(freeze / "checksums.json"),
                    "seed": SEED,
                    "bootstrap_draws": draws,
                    "split_disjoint": not set(dev[ID]) & set(test[ID]),
                    "model_reload_identical": True,
                    "pilot": json.loads(pilot.read_text()),
                    "all_candidate_rows_accounted_for": len(all_rows) == len(clips),
                    "code_sha256": identity["code_sha256"],
                    "versions": identity["versions"],
                },
            )
            plots(out, volume, excl, spread, label)
            report(out, label, count, metrics, flip, prog)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage", choices=["fetch", "index", "pilot", "train", "evaluate"])
    ap.add_argument("--source", type=Path, required=True)
    ap.add_argument("--work", type=Path)
    ap.add_argument("--batch-size", type=int, default=32)
    a = ap.parse_args()
    os.umask(0o077)
    if "PHASE8_UNLOCK" in os.environ:
        ap.error("PHASE8_UNLOCK must be unset")
    if a.stage == "fetch":
        fetch_tables(a.source)
    elif a.work:
        run(a.source, a.work, a.stage, a.batch_size)
    else:
        ap.error("--work is required for this stage")


if __name__ == "__main__":
    main()
