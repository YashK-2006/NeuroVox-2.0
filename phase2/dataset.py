"""Read the pinned UCI release and partition patients before any exploration."""
from datetime import datetime
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw"
REPORT = ROOT / "reports/phase_02"
FIG = ROOT / "reports/figures/phase_02"
PAGE = "https://archive.ics.uci.edu/dataset/189/parkinsons+telemonitoring"
URL = "https://archive.ics.uci.edu/static/public/189/parkinsons+telemonitoring.zip"
FILE = "parkinsons_updrs.data"
HASHES = {
    FILE: "f2c7d5025dec4e92e7feae367a5f7ccf58789a10ac6b54bdf15976c599f9dd39",
    "parkinsons_updrs.names": "744dc2835eab5c0fc744c638e5e6b05e656788f60f8aa2aba9d48e21c629f7c2",
}
ID = "subject#"
JITTER = ["Jitter(%)", "Jitter(Abs)", "Jitter:RAP", "Jitter:PPQ5", "Jitter:DDP"]
SHIMMER = ["Shimmer", "Shimmer(dB)", "Shimmer:APQ3", "Shimmer:APQ5", "Shimmer:APQ11", "Shimmer:DDA"]
FEATURES = JITTER + SHIMMER + ["NHR", "HNR", "RPDE", "DFA", "PPE"]
REP = ["Jitter(%)", "Shimmer", "HNR"]
PARTS = ["train", "test", "validation"]
SEED = 42


def ingest():
    RAW.mkdir(parents=True, exist_ok=True)
    provenance = RAW / "provenance.json"
    for name, expected in HASHES.items():
        path = RAW / name
        if path.exists() and sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Existing {name} differs from the pinned UCI member. Inspect it before proceeding.")
    if not provenance.exists() or any(not (RAW / n).exists() for n in HASHES):
        with urlopen(URL, timeout=60) as response:
            archive = response.read()
        with ZipFile(BytesIO(archive)) as source:
            members = {name: source.read(name) for name in HASHES}
        for name, data in members.items():
            if sha256(data).hexdigest() != HASHES[name]:
                raise ValueError(f"UCI member {name} differs from the pinned release")
        for name, data in members.items():
            if not (RAW / name).exists():
                (RAW / name).write_bytes(data)
        provenance.write_text(json.dumps({
            "dataset": "Parkinsons Telemonitoring", "creators": "Athanasios Tsanas and Max Little",
            "doi": "10.24432/C5ZS3N", "license": "CC BY 4.0", "landing_page": PAGE,
            "source_url": URL, "filename": FILE, "sha256": HASHES[FILE],
            "retrieved_at": datetime.now(ZoneInfo("Asia/Kolkata")).isoformat(timespec="seconds"),
            "archive_sha256": sha256(archive).hexdigest(), "members_sha256": HASHES,
        }, indent=2) + "\n")
    meta = json.loads(provenance.read_text())
    if (meta["sha256"], meta["source_url"], meta["members_sha256"]) != (HASHES[FILE], URL, HASHES):
        raise ValueError("Provenance and pinned UCI release disagree")
    df = pd.read_csv(RAW / FILE)
    expected_columns = [ID, "age", "sex", "test_time", "motor_UPDRS", "total_UPDRS"] + FEATURES
    if df.columns.tolist() != expected_columns or (len(df), df[ID].nunique()) != (5875, 42):
        raise ValueError(f"UCI release discrepancy: {df.shape}, {df[ID].nunique()} IDs, {df.columns.tolist()}")
    return df


def partition(df):
    ids = np.random.Generator(np.random.PCG64(SEED)).permutation(sorted(df[ID].unique()))
    expected = pd.DataFrame({ID: ids, "partition": np.repeat(PARTS, [25, 13, 4])}).sort_values(ID, ignore_index=True)
    path = ROOT / "split_manifest.csv"
    if path.exists():
        manifest = pd.read_csv(path).sort_values(ID, ignore_index=True)
        pd.testing.assert_frame_equal(manifest, expected, obj="existing patient assignment")
    else:
        expected.to_csv(path, index=False)
        manifest = expected
    assert manifest[ID].is_unique and set(manifest[ID]) == set(df[ID])
    labels = df[ID].map(manifest.set_index(ID)["partition"])
    assert labels.notna().all()
    summary = pd.DataFrame({"patients": manifest.partition.value_counts(), "recordings": labels.value_counts()}).loc[PARTS]
    summary.index.name = "partition"
    for col in ["patients", "recordings"]:
        summary[col + "_pct"] = summary[col] * 100 / summary[col].sum()
    summary.to_csv(REPORT / "split_summary.csv")
    train = df.loc[labels.eq("train")].copy()
    train_ids = set(manifest.loc[manifest.partition.eq("train"), ID])
    assert set(train[ID]) == train_ids and len(train) == summary.loc["train", "recordings"]
    assert train_ids.isdisjoint(manifest.loc[manifest.partition.ne("train"), ID])
    return train, summary
