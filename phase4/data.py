"""Checksum-verified Phase 3 inputs with a fail-closed holdout guard."""
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path

import pandas as pd

from phase2.dataset import ID, ROOT

LEDGER = Path("reports/phase_03/artifacts.json")
TABLES = Path("data/processed/phase_03")
KEYS = [ID, "day"]


def _verified_csv(name, root):
    if name not in {"train.csv", "test.csv", "validation.csv", "features_registry.csv"}:
        raise ValueError("Unknown Phase 3 table")
    if name in {"test.csv", "validation.csv"} and os.getenv("PHASE8_UNLOCK") != "1":
        raise PermissionError(f"Locked partition: {name}")
    ledger = json.loads((root / LEDGER).read_text())
    rel = TABLES / name
    entry = ledger["artifacts"][rel.as_posix()]
    payload = (root / rel).read_bytes()
    if sha256(payload).hexdigest() != entry["sha256"]:
        raise ValueError(f"Phase 3 checksum mismatch: {rel}")
    header = payload.split(b"\n", 1)[0]
    if not header.startswith(b"# ") or json.loads(header[2:]) != ledger["provenance"]:
        raise ValueError(f"Phase 3 provenance mismatch: {rel}")
    frame = pd.read_csv(BytesIO(payload), skiprows=1)
    if len(frame) != entry["rows"]:
        raise ValueError(f"Phase 3 row count mismatch: {rel}")
    return frame


def load_table(partition, *, root=ROOT):
    if partition not in ("train", "test", "validation"):
        raise ValueError("Unknown partition")
    table = _verified_csv(partition+".csv", root)
    manifest = pd.read_csv(root/"split_manifest.csv")
    ids = manifest.loc[manifest.partition.eq(partition), ID]
    if set(table[ID]) != set(ids) or table.duplicated(KEYS).any():
        raise ValueError("Patient membership or day keys disagree with the frozen partition")
    return table.sort_values(KEYS, ignore_index=True)


def load_registry():
    return _verified_csv("features_registry.csv", ROOT)
