"""Offline Italian app-protocol experiment. Run as python -m italian_validation.long_voice."""
from collections import defaultdict
import fcntl
import json
import os
from pathlib import Path
import re
import unicodedata
from tempfile import TemporaryDirectory
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import joblib
import numpy as np
import pandas as pd
import parselmouth as pm
from parselmouth.praat import call
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from phase9 import acoustics as app
from shortvoice.common import ROOT, save, digest
from shortvoice.inventory import signal_id
from italian_validation.cohort import decoded, window, extract
from italian_validation.freeze import WORK, OLD, FEATURES, file_hash, frozen, locked
from italian_validation.run import PREP, SCORED, verify_score

DATA = ROOT / "datsets/italian/Italian Parkinson's Voice and Speech"
RUN = WORK / "long_voice_v1"
PUBLIC = ROOT / "reports/italian_long_voice"
PLAN = ROOT / "docs/italian_long_voice_protocol.md"
DEM = ["age", "male"]


def measurement(blob):
    try:
        sample = app.decode(blob)
        analysis = app.analyze(sample)
        segment = pm.Sound(sample.mono[analysis["start_sample"]:analysis["end_sample"]], sample.rate)
        pitch = segment.to_pitch_ac(time_step=app.STEP, pitch_floor=app.FLOOR, pitch_ceiling=app.CEILING)
        hz = pitch.selected_array["frequency"]
        pulses = call(segment, "To PointProcess (periodic, cc)", app.FLOOR, app.CEILING)
        row = {r["name"]: r["value"] for r in analysis["rows"]}
        row.update(Pitch=float(np.median(hz[hz > 0])) if (hz > 0).any() else None,
                   pulses=int(call(pulses, "Get number of points")),
                   start_sample=analysis["start_sample"], end_sample=analysis["end_sample"])
        if row["pulses"] < 10 or any(pd.isna(row[k]) for k in FEATURES):
            return {**row, "reason": "pulse count or required measurement"}
        return {**row, "reason": ""}
    except app.Retake as exc:
        return {"reason": str(exc)}


def predict_wav(blob, bundle):
    row = measurement(blob)
    if row["reason"]:
        return {"status": "insufficient recording quality", "reason": row["reason"]}
    score = bundle["acoustic"].decision_function(pd.DataFrame([row])[FEATURES])[0]
    return {"status": "scored", "research_score": float(score)}


def demographics():
    lookup = defaultdict(set)
    for group, filename, cols in [("HC", "Tab 3.xlsx", "ABCD"), ("PD", "TAB 5.xlsx", "BCDE")]:
        path, = DATA.rglob(filename)
        with ZipFile(path) as z:
            strings = ["".join(x.itertext()) for x in ET.fromstring(z.read("xl/sharedStrings.xml"))]
            rows = ET.fromstring(z.read("xl/worksheets/sheet1.xml")).findall(".//{*}row")
            for row in rows[2:]:
                cells = {}
                for cell in row.findall("{*}c"):
                    v = cell.findtext("{*}v")
                    cells[re.sub(r"\d+", "", cell.get("r"))] = strings[int(v)] if cell.get("t") == "s" else v
                name, surname, sex, age = [cells.get(k) for k in cols]
                if name and surname and sex and age and str(age).isdigit():
                    key = " ".join((name.strip() + " " + surname.strip()[0]).lower().split())
                    lookup[group, key].add((int(age), sex.strip().upper()))
    return lookup


def inventory(stage):
    reg, receipt = verify_score()
    old_split = OLD / "speaker_split.csv"
    assert file_hash(old_split) == json.loads((OLD/"freeze.json").read_text())["split_hash"]
    split_file = WORK / "local_training/split.csv"
    assert file_hash(split_file) == json.loads((ROOT/"reports/italian_training/verification.json").read_text())["split_sha256"]
    splits = pd.read_csv(split_file)
    visits = pd.read_csv(PREP/"speaker_visits.csv")
    candidates = pd.read_csv(PREP/"features.csv", keep_default_na=False)
    assert splits.speaker.is_unique
    assert not set(splits.speaker) & set(pd.read_csv(old_split).speaker)
    unknown = visits.groupby("speaker").code_hash.nunique().loc[lambda s: s > 1].index
    splits = splits[~splits.speaker.isin(unknown)].copy()
    splits.to_csv(stage/"split.csv", index=False)
    roster = visits.merge(splits, how="left", on=["group","speaker"])
    roster.to_csv(stage/"roster.csv", index=False)
    manifest = candidates.merge(splits, how="left", on=["speaker","group"])
    manifest["corpus"] = "Italian Parkinson's Voice and Speech"
    manifest["diagnosis"] = manifest.group.map({"HC": "healthy control", "PD":"Parkinson's disease"})
    manifest["control_age_group"] = manifest.group.map({"HC":"older","PD":"inapplicable"})
    manifest["vowel"] = "a"
    manifest[DEM] = np.nan
    lookup = demographics()
    paths = {unicodedata.normalize("NFC",str(p.relative_to(DATA))) for p in DATA.rglob("*.wav") if p.name.upper().startswith("VA")}
    assert paths == set(manifest.member) and manifest.member.is_unique
    for i, r in manifest.iterrows():
        p = DATA/r.member
        blob = p.read_bytes()
        audio, rate, _ = decoded(blob)
        assert digest(blob) == r.file_hash and signal_id(rate, audio.shape[1], audio) == r.signal_hash
        candidates_demo = lookup[r.group, " ".join(p.parent.name.lower().split())]
        sex = re.search(r"\d{2}([MF])\d{10,12}\.*\.wav$", p.name, re.I)[1].upper()
        manifest.at[i, "male"] = int(sex == "M")
        ages = {age for age, s in candidates_demo if s == sex}
        if len(ages) == 1:
            manifest.at[i, "age"] = ages.pop()
    assert not manifest.signal_hash.duplicated().any()
    assert manifest.reason.eq("").all() and not reg["duplicate_audit"]["previous_overlap_speakers"]
    manifest["eligible"] = manifest.partition.notna()
    manifest["exclusion"] = np.where(manifest.eligible, "", "unresolved visit identity")
    manifest = manifest.drop(columns=FEATURES)
    manifest.to_csv(stage/"manifest.csv", index=False)
    save(stage/"registration.json", dict(protocol=file_hash(PLAN), code=file_hash(Path(__file__)),
         extractor={s:file_hash(ROOT/s) for s in ["phase9/acoustics.py","phase9/vowel.py","phase9/vowel_model.json"]},
         split=file_hash(stage/"split.csv"), pilot_split=file_hash(split_file), pc_split=file_hash(old_split),
         manifest=file_hash(stage/"manifest.csv"), external_receipt=receipt, corpus=reg["mirror_revision"],
         archive_sha256=reg["source_sha256"], license="CC BY 4.0", settings=app.SETTINGS,
         minimum_pulses=10, units=["Hz","%","%","dB"], predictors=FEATURES, threshold=0))
    return manifest[manifest.eligible].copy()


def external(d, stage):
    arm, prior, _ = frozen()
    scores = pd.read_csv(SCORED/"scores.csv", converters={"score":float})
    selected = d.query("visit_order == 1 and take == 1").merge(scores[["visit","take","score"]], on=["visit","take"], validate="one_to_one")
    inputs = []
    for r in selected.itertuples():
        data, rate, _ = decoded((DATA/r.member).read_bytes())
        sample, meta = window(data, rate, r.file_hash)
        assert meta["window_hash"] == r.window_hash
        row, _ = extract(sample)
        assert sum(np.isfinite(row[k]) for k in FEATURES) >= 2
        inputs.append(row)
    raw_scores = arm["pipeline"].decision_function(pd.DataFrame(inputs)[FEATURES])
    np.testing.assert_allclose(raw_scores, selected.score, rtol=0, atol=1e-12)
    selected["score"] = raw_scores
    selected["prior"] = 0.0  # verified equal frozen priors and strict positive cutoff
    selected.to_csv(stage/"external.csv", index=False)


def measured(d):
    return pd.concat([d.reset_index(drop=True), pd.DataFrame([
        measurement((DATA/name).read_bytes()) for name in d.member
    ])], axis=1)


def logistic(c):
    return make_pipeline(StandardScaler(), LogisticRegression(C=c, random_state=42, max_iter=3000))


def fit(d, stage):
    train = d.query("partition == 'train' and visit_order == 1 and take == 2")
    assert train.speaker.is_unique
    x = measured(train.drop(columns="reason"))
    x.to_csv(stage/"train.csv", index=False)
    ok = x[x.reason.eq("")].copy()
    y = ok.group.eq("PD")
    counts = y.value_counts()
    if len(counts) != 2:
        raise ValueError("Cannot fit a binary exploratory model")
    nfolds = min(5,int(counts.min())) if counts.min() >= 2 else 0
    logs = []
    ok["fold"] = np.nan
    for c in ([0.01, 0.1, 1., 10.] if nfolds else []):
        folds = StratifiedKFold(nfolds, shuffle=True, random_state=42)
        pred = np.zeros(len(ok), dtype=bool)
        for fold, (i, j) in enumerate(folds.split(ok, y)):
            model = logistic(c).fit(ok.iloc[i][FEATURES], y.iloc[i])
            pred[j] = model.decision_function(ok.iloc[j][FEATURES]) > 0
            ok.loc[ok.index[j], "fold"] = fold
        logs.append(dict(C=c, balanced_accuracy=balanced_accuracy_score(y,pred)))
    ok[["speaker","fold"]].to_csv(stage/"folds.csv", index=False)
    pd.DataFrame(logs, columns=["C","balanced_accuracy"]).to_csv(stage/"selection.csv", index=False)
    c = max(logs,key=lambda r:r["balanced_accuracy"])["C"] if logs else 1.
    model = logistic(c).fit(ok[FEATURES], y)
    demo = train.dropna(subset=DEM)
    prior = DummyClassifier(strategy="prior").fit(np.ones((len(train),1)),train.group.eq("PD"))
    bundle = dict(acoustic=model, prevalence=prior, demographics=logistic(1).fit(demo[DEM],demo.group.eq("PD")),
                  features=FEATURES, threshold=0.)
    joblib.dump(bundle, stage/"pipeline.joblib")
    save(stage/"freeze.json",dict(C=c, train_scored=ok.groupby("group").size().to_dict(),
         prior_fit=len(train), demographic_fit=len(demo), bundle_sha256=file_hash(stage/"pipeline.joblib"),
         registration_sha256=file_hash(stage/"registration.json"), cv_folds=nfolds,
         amendment=file_hash(ROOT/"docs/italian_long_voice_amendment.md")))


def evaluate(d, stage):
    bundle = joblib.load(stage/"pipeline.joblib")
    held = d.query("partition != 'train' and visit_order == 1").drop(columns="reason")
    x = measured(held)
    ok = x.reason.eq("")
    x["status"] = np.where(ok, "scored", "insufficient recording quality")
    x.loc[ok,"score"] = bundle["acoustic"].decision_function(x.loc[ok,FEATURES])
    p = bundle["prevalence"].class_prior_[1]
    x.loc[ok,"prior"] = np.log(p/(1-p))
    matched = ok & x[DEM].notna().all(axis=1)
    x.loc[matched,"demographic"] = bundle["demographics"].decision_function(x.loc[matched,DEM])
    x.to_csv(stage/"held_out.csv", index=False)
    example = x[ok & x.partition.eq("test") & x["take"].eq(2)].sort_values("speaker").iloc[:1]
    if len(example):
        r = example.iloc[0]
        model = bundle["acoustic"]
        terms = model[0].transform(example[FEATURES])[0] * model[1].coef_[0]
        intercept = model[1].intercept_[0]
        prediction = predict_wav((DATA/r.member).read_bytes(), joblib.load(stage/"pipeline.joblib"))
        np.testing.assert_allclose([terms.sum()+intercept,prediction["research_score"]],r.score,rtol=0,atol=1e-12)
        save(stage/"example.json", dict(speaker=r.speaker, sha256=r.file_hash, score=r.score,
             intercept=intercept, contributions=dict(zip(FEATURES,terms)), reload=prediction))


def run():
    locked()
    if not RUN.exists():
        with TemporaryDirectory(dir=WORK) as tmp:
            stage = Path(tmp)/"run"
            stage.mkdir(mode=0o700)
            d = inventory(stage)
            external(d, stage)
            fit(d, stage)
            evaluate(d, stage)
            save(stage/"checksums.json",{p.name:file_hash(p) for p in stage.iterdir()})
            stage.rename(RUN)
    for name,h in json.loads((RUN/"checksums.json").read_text()).items():
        assert file_hash(RUN/name) == h
    from italian_validation.long_voice_report import publish
    publish()


if __name__ == "__main__":
    os.umask(0o077)
    with (WORK/"long_voice_v1.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        run()
