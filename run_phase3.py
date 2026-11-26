"""Build, test, reproduce and publish Phase 3 without writing to Phase 2."""
import os
os.environ["MPLBACKEND"] = "Agg"

from hashlib import sha256
import json
from pathlib import Path
from shutil import copyfile
import subprocess
from tempfile import TemporaryDirectory, NamedTemporaryFile

import pandas as pd

from phase2.dataset import ID, PARTS, REPORT, ROOT, ingest
from phase3.artifacts import Artifacts, digest
from phase3.patient_days import build_partition, registry
from phase3.reporting import DATA, OUT, report
from phase3.verify import verify


def generate(destination):
    store = Artifacts(destination)
    raw = ingest()
    frozen = json.loads((REPORT/"verification.json").read_text())
    if store.meta["manifest_sha256"] != frozen["manifest_sha256"]:
        raise ValueError("Manifest differs from Phase 2 verification")
    manifest = pd.read_csv(ROOT/"split_manifest.csv").set_index(ID).partition
    assert manifest.value_counts().to_dict() == dict(zip(PARTS,[25,13,4]))
    train_ids = set(manifest.index[manifest.eq("train")])
    assert train_ids == set(frozen["exploratory_ids"])
    assignment = raw[ID].map(manifest)
    tables, detail = {}, {}
    names = registry()
    for part in PARTS:
        tables[part], detail[part] = build_partition(raw[assignment.eq(part)])
        name = DATA + part + ".csv"
        store.csv(name, tables[part], index=True)
        saved = pd.read_csv(store.root/name, skiprows=1)
        assert len(saved) == len(tables[part]) and set(saved[ID]) == set(manifest.index[manifest.eq(part)])
        assert not saved.duplicated([ID, "day"]).any()
    store.csv(DATA+"features_registry.csv",names)
    checks = verify(raw, manifest, tables, names, pd.read_csv(REPORT/"split_summary.csv",index_col=0),
                    pd.read_csv(REPORT/"recording_days.csv"))
    assert len(tables["train"]) == frozen["exploratory_patient_days"]
    checks["determinism"] = "Publication requires two complete byte-identical staged runs."
    store.json(OUT+"verification.json", checks)
    report(store, tables, detail["train"], names, frozen["example_ids_in_coverage_order"][1], checks)
    store.ledger()


def fingerprints(folder):
    return {p.relative_to(folder): digest(p) for p in folder.rglob("*") if p.is_file()}


def resolved_revision():
    proc = subprocess.run(["git","rev-parse","--verify","--quiet","refs/tags/phase-03^{commit}"],
                          cwd=ROOT,capture_output=True,text=True)
    if proc.returncode:
        return None
    rev = proc.stdout.strip()
    # Refuse to describe a local code or input edit as the tagged release.
    inputs = ["run_phase3.py","phase3","phase2/dataset.py","requirements.txt","split_manifest.csv",
              "data/raw","reports/phase_02/verification.json","reports/phase_02/split_summary.csv",
              "reports/phase_02/recording_days.csv"]
    subprocess.run(["git","diff","--quiet",rev,"--",*inputs],cwd=ROOT,check=True)
    return rev


def main():
    rev = resolved_revision()
    with TemporaryDirectory() as a, TemporaryDirectory() as b:
        first, second = Path(a), Path(b)
        generate(first)
        generate(second)
        hashes = fingerprints(first)
        if hashes != fingerprints(second):
            raise RuntimeError("Phase 3 outputs differ across repeated runs")
        for rel, expected in hashes.items():
            dest = ROOT/rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile(dir=dest.parent,delete=False) as f:
                tmp = Path(f.name)
            copyfile(first/rel,tmp)
            tmp.replace(dest)
            if digest(dest) != expected:
                raise OSError(f"Published file failed checksum: {dest}")
        receipt = Artifacts(ROOT)
        receipt.json(OUT+"run_provenance.json", {
            "git_commit":rev, "git_revision_resolved":rev is not None, "byte_identical_complete_runs":2,
            "artifact_sha256":{str(k):v for k,v in sorted(hashes.items())},
            "ledger_sha256":sha256((ROOT/(OUT+"artifacts.json")).read_bytes()).hexdigest()})
        print(pd.read_csv(ROOT/(OUT+"partition_counts.csv"),skiprows=1).to_string(index=False))
        print(f"All checks passed. {len(hashes)} byte-identical artifacts across two complete runs.")
        print(ROOT/(OUT+"phase_03_report.md"))


if __name__ == "__main__":
    main()
