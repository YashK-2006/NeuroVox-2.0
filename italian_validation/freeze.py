"""Verify the original commit, fitted components and deployment contract."""

import hashlib
import importlib.metadata
import json
import os
import subprocess

import joblib
import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from shortvoice.acoustics import UNITS
from shortvoice.common import ROOT, BASE, digest
from shortvoice.model import scorable

REF = "f712b2b11edc485016093c225885029b543c4757"
OLD = BASE / "short-voice/run"
WORK = BASE / "italian"
OUT = ROOT / "reports/italian_validation"
PROTOCOL = ROOT / "docs/italian_validation_protocol.md"
FEATURES = ["Pitch", "Jitter", "Shimmer", "HNR"]
DATA_SHA = "3c4cd221345f7a81f0eeaceedf44dedbfd33b08ecd18ab5a3307edefcfbacfed"
REV = "26008aa5918bf294bb3bd3fd4095ba69f01d4178"
ARCHIVE = WORK / "source/italian.zip"
SOURCE_URL = (
    "https://huggingface.co/datasets/birgermoell/Italian_Parkinsons_Voice_and_Speech/resolve/"
    + REV
    + "/italian_parkinson/Italian%20Parkinson%27s%20Voice%20and%20speech.zip"
)
OFFICIAL = "https://doi.org/10.21227/aw6b-tg17"


def file_hash(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def locked():
    if "PHASE8_UNLOCK" in os.environ:
        raise RuntimeError("PHASE8_UNLOCK must be absent")


def frozen():
    import pandas as pd

    locked()
    records = {}
    for name in [
        "shortvoice/acoustics.py",
        "shortvoice/model.py",
        "shortvoice/inventory.py",
        "shortvoice/evaluation.py",
        "phase9/acoustics.py",
        "screening/features.py",
        "screening/schema_v1.json",
        "docs/short_voice_protocol.md",
        "reports/short_voice/provenance.json",
        "reports/short_voice/feature_schema_v1.json",
        "reports/short_voice/report.md",
        "reports/short_voice/model_card.md",
        "reports/short_voice/performance.csv",
    ]:
        baseline = subprocess.check_output(["git", "show", f"{REF}:{name}"], cwd=ROOT)
        records[name] = digest(baseline)
        if file_hash(ROOT / name) != records[name]:
            raise ValueError("Frozen source changed: " + name)
    prior = json.loads((ROOT / "reports/short_voice/provenance.json").read_text())
    sha = file_hash(OLD / "frozen.joblib")
    config = json.loads((OLD / "freeze.json").read_text())
    if not sha == prior["bundle_sha256"] == config["bundle_sha256"]:
        raise ValueError("Saved bundle SHA-256 mismatch")
    bundle = joblib.load(OLD / "frozen.joblib")
    arm = bundle["A"]
    pipe = arm["pipeline"]
    dummy = bundle["dummy"]
    schema = json.loads(
        (ROOT / "reports/short_voice/feature_schema_v1.json").read_text()
    )
    units = {x["name"]: x["unit"] for x in schema["fields"]}
    assert (
        arm["features"]
        == config["models"]["A"]["inputs"]
        == list(pipe.feature_names_in_)
        == FEATURES
    )
    assert (
        [units[k] for k in FEATURES]
        == [UNITS[k] for k in FEATURES]
        == ["Hz", "%", "%", "dB"]
    )
    assert arm["threshold"] == config["models"]["A"]["threshold"] == 0
    imp, scale, head = pipe["impute"], pipe["scale"], pipe["logit"]
    assert isinstance(imp, SimpleImputer) and imp.strategy == "median"
    assert isinstance(scale, StandardScaler) and scale.with_mean and scale.with_std
    assert isinstance(head, LogisticRegression) and head.C == 1 and head.l1_ratio == 0
    assert head.classes_.tolist() == [False, True] and head.coef_.shape == (1, 4)
    assert (
        isinstance(dummy, DummyClassifier)
        and dummy.strategy == "prior"
        and dummy.class_prior_.tolist() == [0.5, 0.5]
    )
    assert not dummy.predict([[1]])[0]
    assert scorable(
        pd.DataFrame(
            [[1, 2, np.nan, np.nan], [1, np.nan, np.nan, np.nan]], columns=FEATURES
        ),
        FEATURES,
        "A",
    ).tolist() == [True, False]
    versions = {
        n: importlib.metadata.version(n)
        for n in [
            "numpy",
            "pandas",
            "scipy",
            "scikit-learn",
            "soundfile",
            "praat-parselmouth",
            "joblib",
        ]
    }
    assert all(v == prior["versions"][k] for k, v in versions.items())
    metadata = dict(
        reference_commit=REF,
        bundle_sha256=sha,
        threshold=arm["threshold"],
        units={k: units[k] for k in FEATURES},
        feature_order=FEATURES,
        imputation_medians=imp.statistics_.tolist(),
        scaler_mean=scale.mean_.tolist(),
        scaler_scale=scale.scale_.tolist(),
        coef=head.coef_[0].tolist(),
        intercept=float(head.intercept_[0]),
        prior=dummy.class_prior_.tolist(),
        versions=versions,
        frozen_files=records,
    )
    return arm, dummy, metadata
