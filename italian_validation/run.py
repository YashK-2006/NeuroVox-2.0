"""Prepare once, score once, and rebuild aggregate reports from the saved predictions."""

import argparse
import fcntl
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from shutil import copyfileobj
from zipfile import ZipFile

import numpy as np
import pandas as pd

from shortvoice.common import save
from shortvoice.model import scores
from italian_validation.cohort import (
    layout,
    measurements,
    prior_hashes,
    check_duplicates,
)
from italian_validation.freeze import (
    ARCHIVE,
    DATA_SHA,
    FEATURES,
    OUT,
    PROTOCOL,
    REV,
    SOURCE_URL,
    WORK,
    file_hash,
    frozen,
    locked,
)

PREP = WORK / "prepared"
SCORED = WORK / "scored"


def implementation():
    return {
        p.name: file_hash(p)
        for p in sorted(Path(__file__).parent.glob("*.py"))
        if p.name in {"freeze.py", "cohort.py", "run.py", "report.py"}
    }


def source():
    ARCHIVE.parent.mkdir(parents=True, exist_ok=True)
    if not ARCHIVE.exists():
        temp = ARCHIVE.with_suffix(".part")
        with urlopen(SOURCE_URL, timeout=120) as response, temp.open("wb") as out:
            copyfileobj(response, out)
        if file_hash(temp) != DATA_SHA:
            raise ValueError("Mirror download checksum mismatch")
        temp.replace(ARCHIVE)
    if file_hash(ARCHIVE) != DATA_SHA:
        raise ValueError("Unexpected Italian archive SHA-256")


def registration():
    locked()
    published = json.loads((OUT / "registration.json").read_text())
    if (
        published["protocol_sha256"] != file_hash(PROTOCOL)
        or published["implementation"] != implementation()
    ):
        raise ValueError("Registered protocol or analysis code changed")
    for name, checksum in published["private_files"].items():
        if file_hash(PREP / name) != checksum:
            raise ValueError("Registered manifest changed: " + name)
    if published["bundle_sha256"] != frozen()[2]["bundle_sha256"]:
        raise ValueError("Bundle integrity failed")
    return published


def prepare():
    source()
    if PREP.exists():
        if not (OUT / "registration.json").exists():
            save(
                OUT / "registration.json",
                json.loads((PREP / "registration.json").read_text()),
            )
        registration()
        return
    arm, _, info = frozen()
    del arm
    priors = prior_hashes()
    with ZipFile(ARCHIVE) as z:
        people, d, counts = layout(z)
        features = measurements(z, d)
    duplicates = check_duplicates(features, priors)
    linked = people.groupby("speaker").filter(lambda s: len(s) > 1).groupby("speaker")
    info.update(
        doi="10.21227/aw6b-tg17",
        distribution="attributed public mirror",
        mirror_revision=REV,
        source_sha256=DATA_SHA,
        bytes=ARCHIVE.stat().st_size,
        publisher_hash_available=False,
        official_access="IEEE DataPort sign-in for the ZIP",
        protocol_sha256=file_hash(PROTOCOL),
        implementation=implementation(),
        all_wavs_by_cohort=dict(counts),
        compared_corpora=priors[3],
        duplicate_audit=duplicates,
        exact_code_links=int((linked.code_hash.nunique() == 1).sum()),
        reordered_code_links=int((linked.code_hash.nunique() > 1).sum()),
        external_scores_computed_at_registration=0,
    )
    with TemporaryDirectory(dir=WORK) as tmp:
        staging = Path(tmp) / "prepared"
        staging.mkdir()
        features.to_csv(staging / "features.csv", index=False)
        people.to_csv(staging / "speaker_visits.csv", index=False)
        info["private_files"] = {p.name: file_hash(p) for p in staging.iterdir()}
        save(staging / "registration.json", info)
        staging.rename(PREP)
    save(OUT / "registration.json", info)
    print("Cohort, classifier and evaluation rules registered before scoring.")


def evaluate():
    reg = registration()
    if SCORED.exists():
        print("Using the existing scoring receipt.")
        return
    arm, dummy, _ = frozen()
    d = pd.read_csv(PREP / "features.csv", keep_default_na=False)
    d = d[d.group.isin(["HC", "PD"])].copy()
    for f in FEATURES:
        d[f] = pd.to_numeric(d[f], errors="coerce")
    scoreable = d.reason.eq("")
    d["score"] = np.nan
    d["dummy_score"] = np.nan
    if scoreable.any():
        d.loc[scoreable, "score"] = scores(
            d.loc[scoreable], arm["pipeline"], FEATURES, "A"
        )
        if d.loc[scoreable, "score"].isna().any():
            raise ValueError("Eligibility drift between registration and scoring")
        prob = dummy.predict_proba(np.ones((scoreable.sum(), 1)))[:, 1]
        d.loc[scoreable, "dummy_score"] = np.log(prob / (1 - prob))
    with TemporaryDirectory(dir=WORK) as tmp:
        staging = Path(tmp) / "scored"
        staging.mkdir()
        keep = [
            "speaker",
            "visit",
            "visit_order",
            "group",
            "take",
            "reason",
            "score",
            "dummy_score",
        ]
        d[keep].to_csv(staging / "scores.csv", index=False)
        save(
            staging / "receipt.json",
            dict(
                scoring_batches=1,
                bundle_sha256=reg["bundle_sha256"],
                registration_sha256=file_hash(OUT / "registration.json"),
                predictions_sha256=file_hash(staging / "scores.csv"),
                evaluated_takes=len(d),
                scorable_takes=int(scoreable.sum()),
                uci_unlock="unset",
            ),
        )
        staging.rename(SCORED)
    print("One-time scoring complete. Further summaries read the saved decisions.")


def verify_score():
    reg = registration()
    audit = json.loads((SCORED / "receipt.json").read_text())
    assert audit["scoring_batches"] == 1 and audit["uci_unlock"] == "unset"
    assert audit["predictions_sha256"] == file_hash(SCORED / "scores.csv")
    assert (
        audit["registration_sha256"] == file_hash(OUT / "registration.json")
        and audit["bundle_sha256"] == reg["bundle_sha256"]
    )
    return reg, audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["prepare", "evaluate", "report", "verify"])
    mode = parser.parse_args().mode
    locked()
    WORK.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    with (WORK / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if mode == "prepare":
            prepare()
        else:
            from italian_validation.report import publish, verify

            if mode == "evaluate":
                evaluate()
            reg, receipt = verify_score()
            if mode in {"evaluate", "report"}:
                publish(reg, receipt)
            verify(reg, receipt)


if __name__ == "__main__":
    main()
