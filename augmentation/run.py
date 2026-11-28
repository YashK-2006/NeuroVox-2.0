"""Compare a real-only fit and synthetic augmentation through the Phase 9 audio path."""

import argparse
import json
import os
import re
import tempfile
from collections import Counter
from hashlib import md5, sha256
from io import BytesIO
from pathlib import Path
from urllib.request import urlopen
from xml.etree import ElementTree
from zipfile import ZipFile

import joblib
import numpy as np
import pandas as pd
import parselmouth as pm
import soundfile as sf
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from mpower.cohort import ID, split
from phase9.acoustics import CEILING, FLOOR, STEP, Retake, decode
from screening.features import INPUTS, extract

ROOT = Path(__file__).resolve().parents[1]
GITHUB = "https://github.com/ardominguezm/parkinson-tda-rmt-spectral/releases/download/v1.0.0-synthetic-data/"
FIG = {
    "Demographics_age_sex.xlsx": (41836707, "15bfde0fcb441c55dcd2fc3138c3a672"),
    "PD_AH.zip": (41836710, "2e525e419abdad509e5cbf201e30ef36"),
    "HC_AH.zip": (41836713, "55fd33d365380372dcfbae4f7f520246"),
}
GEN = {
    "HC": (
        "control",
        "24170356c8ca2c438aacd73a2dc22f7ffc40bb48a39ef2832399078317cbd3ef",
    ),
    "PD": (
        "pathological",
        "5212d4252866f1103fa7ce2f822ff18c4ef35dc09bb1f5beb5f70397a79738b1",
    ),
}
SNAPSHOT = "c2cfac20480a7d9448ab0270ec930bca91c68ad443ec0c49b64ab565b60a2639"


def dump(path, obj):
    path.write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n")


def fetch(folder, name, url, expected, alg):
    path = folder / name
    if not path.exists():
        with (
            tempfile.NamedTemporaryFile(dir=folder) as tmp,
            urlopen(url, timeout=120) as src,
        ):
            while chunk := src.read(1024 * 1024):
                tmp.write(chunk)
            tmp.flush()
            if alg(Path(tmp.name).read_bytes()).hexdigest() != expected:
                raise ValueError("Download checksum mismatch: " + name)
            os.link(tmp.name, path)
    if alg(path.read_bytes()).hexdigest() != expected:
        raise ValueError("Local checksum mismatch: " + name)
    return path


def wavs(z):
    members = [
        n
        for n in z.namelist()
        if n.lower().endswith(".wav")
        and "__MACOSX" not in Path(n).parts
        and not Path(n).name.startswith("._")
    ]
    if len(set(members)) != len(members):
        raise ValueError("Duplicate archive member names")
    return sorted(members)


def snapshot(path):
    if sha256(path.read_bytes()).hexdigest() != SNAPSHOT:
        raise ValueError("Unexpected Zenodo archive")
    nested = {}
    with ZipFile(path) as outer:
        members = outer.namelist()
        for n in members:
            if not n.endswith(".zip"):
                continue
            raw = outer.read(n)
            with ZipFile(BytesIO(raw)) as inner:
                counts = Counter()
                names = wavs(inner)
                reasons = Counter()
                for member in names:
                    blob = inner.read(member)
                    info = sf.info(BytesIO(blob))
                    reasons[process(blob)["reason"]] += 1
                    counts[
                        f"{info.samplerate}Hz/{info.subtype}/{info.channels}ch/{info.frames}frames"
                    ] += 1
                nested[n] = {
                    "audio": len(names),
                    "members": len(inner.namelist()),
                    "formats": dict(counts),
                    "phase9_outcomes": dict(reasons),
                    "sha256": sha256(raw).hexdigest(),
                }
    return {
        "sha256": SNAPSHOT,
        "md5": md5(path.read_bytes()).hexdigest(),
        "members": members,
        "nested": nested,
    }


def roster(folder):
    for n, (fid, h) in FIG.items():
        fetch(folder, n, f"https://ndownloader.figshare.com/files/{fid}", h, md5)
    with ZipFile(folder / "Demographics_age_sex.xlsx") as z:
        ss = [
            "".join(e.itertext())
            for e in ElementTree.fromstring(z.read("xl/sharedStrings.xml"))
        ]
        rows = ElementTree.fromstring(z.read("xl/worksheets/sheet1.xml")).findall(
            ".//{*}row"
        )
        pairs = [[ss[int(c.findtext("{*}v"))].strip() for c in row[:2]] for row in rows]
    if pairs[0] != ["Sample ID", "Label"]:
        raise ValueError("Unexpected workbook columns")
    people = pd.DataFrame(pairs[1:], columns=[ID, "group"]).replace(
        {"group": {"PwPD": "PD"}}
    )
    if people[ID].duplicated().any() or set(people.group) != {"HC", "PD"}:
        raise ValueError("Invalid participant mapping")
    records = []
    for g in ("HC", "PD"):
        archive = folder / f"{g}_AH.zip"
        with ZipFile(archive) as z:
            records.extend((Path(n).stem, g, n, archive) for n in wavs(z))
    table = pd.DataFrame(records, columns=[ID, "group", "member", "archive"])
    merged = table.merge(
        split(people),
        on=[ID, "group"],
        how="outer",
        validate="one_to_one",
        indicator=True,
    )
    if not merged._merge.eq("both").all():
        raise ValueError("Figshare WAV/label join failed")
    return merged.drop(columns="_merge")


def process(blob):
    info = sf.info(BytesIO(blob))
    row = {
        "rate": info.samplerate,
        "frames": info.frames,
        "channels": info.channels,
        "encoding": info.subtype,
        "sha256": sha256(blob).hexdigest(),
        "reason": "usable",
    }
    try:
        result, vector = extract(blob)
    except (Retake, pm.PraatError) as exc:
        row["reason"] = re.sub(r"^\d+(\.\d+)?% of frames.*", "Clipping", str(exc))
        return row
    sample = decode(blob)
    i, j = result["start_sample"], result["end_sample"]
    pitch = pm.Sound(sample.mono[i:j], sample.rate).to_pitch_ac(
        time_step=STEP, pitch_floor=FLOOR, pitch_ceiling=CEILING
    )
    freq = pitch.selected_array["frequency"]
    row.update(zip(INPUTS, vector.tolist(), strict=True))
    row.update(
        start=i / sample.rate,
        end=j / sample.rate,
        pitch_hz=float(np.median(freq[freq > 0])) if (freq > 0).any() else None,
    )
    return row


def process_rows(table, pilot_dir=None):
    records = []
    for archive, block in table.groupby("archive", sort=False):
        with ZipFile(archive) as z:
            for r in block.to_dict("records"):
                blob = z.read(r["member"])
                result = process(blob)
                if (
                    pilot_dir
                    and result["reason"] == "usable"
                    and not (pilot_dir / "pilot.wav").exists()
                ):
                    (pilot_dir / "pilot.wav").write_bytes(blob)
                records.append({**r, **result})
    return pd.DataFrame(records)


def fit(train, generated, val):
    data = pd.concat([train, generated], ignore_index=True)
    weights = np.ones(len(data))
    for g, group in generated.groupby("group"):
        weights[(data.source == "BigVSAN") & (data.group == g)] = (
            train.group == g
        ).sum() / len(group)
    pipe = make_pipeline(
        StandardScaler(), LogisticRegression(C=1, random_state=42, max_iter=3000)
    )
    pipe.fit(
        data[INPUTS],
        data.group.eq("PD").astype(int),
        standardscaler__sample_weight=weights,
        logisticregression__sample_weight=weights,
    )
    threshold = 0.0
    if val.group.nunique() == 2:
        scores = pipe.decision_function(val[INPUTS])
        threshold = max(
            (0.0, -0.5, 0.5, -1.0, 1.0),
            key=lambda t: balanced_accuracy_score(val.group.eq("PD"), scores >= t),
        )
    return {
        "model": pipe,
        "threshold": threshold,
        "features": INPUTS,
        "real_train": len(train),
        "generated_train": len(generated),
    }


def evaluate(work, real, audit):
    result_dir = work / "results"
    if result_dir.exists():
        raise FileExistsError("Completed results already exist; use a fresh run")
    with tempfile.TemporaryDirectory(dir=work) as tmp:
        dest = Path(tmp) / "results"
        dest.mkdir()
        real.to_csv(dest / "split_manifest.csv", index=False)
        gen = []
        for g, (word, h) in GEN.items():
            name = f"pretrained_40_1e5_BigVSAN_generated_{word}.zip"
            p = fetch(work / "source", name, GITHUB + name, h, sha256)
            with ZipFile(p) as z:
                members = wavs(z)
                (dest / (word + "_contents.txt")).write_text(
                    "\n".join(z.namelist()) + "\n"
                )
                for n in members:
                    gen.append(
                        {
                            ID: Path(n).stem,
                            "group": g,
                            "archive": p,
                            "member": n,
                            "partition": "train",
                            "source": "BigVSAN",
                        }
                    )
        gen = pd.DataFrame(gen)
        gen_pilot = gen.groupby("group").head(3)
        process_rows(gen_pilot).to_csv(dest / "generator_pilot.csv", index=False)
        synthetic = process_rows(gen)
        dev = process_rows(real[real.partition != "test"])
        usable = dev[dev.reason == "usable"]
        train, val = (
            usable[usable.partition == "train"],
            usable[usable.partition == "validation"],
        )
        extra = synthetic[synthetic.reason == "usable"]
        arms = {"A": fit(train, extra.iloc[:0], val)}
        if len(extra):
            arms["B"] = fit(train, extra, val)
        joblib.dump(arms, dest / "frozen.joblib")
        frozen = joblib.load(dest / "frozen.joblib")
        for name, pack in arms.items():
            np.testing.assert_array_equal(
                pack["model"].decision_function(train[INPUTS]),
                frozen[name]["model"].decision_function(train[INPUTS]),
            )
        test = process_rows(real[real.partition == "test"])
        if (
            set(test.sha256) & (set(dev.sha256) | set(synthetic.sha256))
            or real[ID].duplicated().any()
        ):
            raise ValueError("Overlapping real evaluation recordings")
        scored = test[test.reason == "usable"].copy()
        y = scored.group.eq("PD").to_numpy()
        metrics = {}
        for name, pack in frozen.items():
            score = (
                pack["model"].decision_function(scored[INPUTS])
                if len(scored)
                else np.array([])
            )
            prediction = score >= pack["threshold"]
            tn, fp, fn, tp = (
                confusion_matrix(y, prediction, labels=[False, True]).ravel().tolist()
            )
            sens = tp / (tp + fn) if tp + fn else None
            spec = tn / (tn + fp) if tn + fp else None
            metrics[name] = {k: v for k, v in pack.items() if k != "model"}
            metrics[name].update(
                tn=tn,
                fp=fp,
                fn=fn,
                tp=tp,
                sensitivity=sens,
                specificity=spec,
                balanced_accuracy=(sens + spec) / 2
                if None not in (sens, spec)
                else None,
                roc_auc=float(roc_auc_score(y, score)) if len(set(y)) == 2 else None,
            )
            scored[name + "_score"] = score
        scored.to_csv(dest / "test_predictions.csv", index=False)
        all_rows = pd.concat([dev, test, synthetic], ignore_index=True)
        all_rows.to_csv(dest / "clip_results.csv", index=False)
        agg = dest / "aggregate"
        agg.mkdir()
        keys = ["source", "partition", "group"]
        all_rows.groupby([*keys, "reason"]).size().reset_index(name="clips").to_csv(
            agg / "quality.csv", index=False
        )
        all_rows.groupby(
            ["source", "group", "rate", "channels", "encoding", "frames"]
        ).size().reset_index(name="clips").to_csv(agg / "formats.csv", index=False)
        examples = pd.concat([train, extra]).groupby(["source", "group"]).head(1)
        examples[
            [
                "source",
                "group",
                "start",
                "end",
                "pitch_hz",
                "Jitter",
                "Shimmer",
                "HNR",
                "NHR",
            ]
        ].to_csv(agg / "examples.csv", index=False)
        dump(
            agg / "evaluation.json",
            {
                "test_cohort": "Figshare real participants",
                "models": metrics,
                "frozen_sha256": sha256(
                    (dest / "frozen.joblib").read_bytes()
                ).hexdigest(),
                "seed": 42,
                "augmentation_status": "evaluated"
                if len(extra)
                else "No compatible generated clips; B would duplicate A",
                "figshare_md5": {k: v[1] for k, v in FIG.items()},
                "generated_sha256": {k: v[1] for k, v in GEN.items()},
                "snapshot": audit,
            },
        )
        dest.rename(result_dir)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["pilot", "evaluate"])
    parser.add_argument("--zip", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    args = parser.parse_args()
    work = args.work.expanduser().resolve()
    if work.is_relative_to(ROOT) or "PHASE8_UNLOCK" in os.environ:
        parser.error("Use private storage outside the checkout and unset PHASE8_UNLOCK")
    os.umask(0o077)
    (work / "source").mkdir(parents=True, exist_ok=True)
    audit = snapshot(args.zip)
    real = roster(work / "source").assign(source="Figshare")
    if args.stage == "pilot":
        pilot = real[real.partition == "train"].sort_values(ID).groupby("group").head(6)
        rows = process_rows(pilot, work)
        rows.to_csv(work / "pilot.csv", index=False)
        print(rows.groupby(["group", "reason"]).size().to_string())
    else:
        evaluate(work, real, audit)


if __name__ == "__main__":
    main()
