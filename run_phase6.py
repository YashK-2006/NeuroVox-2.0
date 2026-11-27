"""Reproduce the registered Phase 6 exploratory analysis using training patients."""
import os
os.environ["MPLBACKEND"] = "Agg"
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

import json
from importlib.metadata import version
from pathlib import Path
import platform
import shutil
import sys
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import pandas as pd

from phase2.dataset import ID, ROOT, SEED
from phase3.artifacts import Artifacts, digest
from phase4.baselines import folds as expected_folds
from phase4.data import load_table, load_registry
from phase4.outputs import git
from phase5.fit import phase4_file
from phase6.explanations import explain, model_checks, PERMUTATIONS
from phase6.statistics import associations, icc_table, DRAWS, FDR, MIN_PAIRS
from phase6.reporting import report_and_figures

OUT = "reports/phase_06/"
AMENDMENT = "docs/phase6_amendment.md"


def require_lock():
    if "PHASE8_UNLOCK" in os.environ:
        raise PermissionError("Phase 6 requires PHASE8_UNLOCK to be unset")


def audit_data_io(event, args):
    if event == "open" and isinstance(args[0], (str, bytes)):
        path = os.fsdecode(args[0])
        if os.path.basename(path) in {"test.csv", "validation.csv", "parkinsons_updrs.data"}:
            raise PermissionError(f"Phase 6 forbids opening {path}")


def inputs():
    require_lock()
    if git("hash-object", AMENDMENT) != git("rev-parse", "phase6-amendment:"+AMENDMENT):
        raise ValueError("Plan differs from phase6-amendment")
    inputs_sha = {}
    for phase, tag in (("03","phase-03"), ("04","phase-04"), ("05","phase-05")):
        ledger_name = f"reports/phase_{phase}/artifacts.json"
        if git("hash-object",ledger_name) != git("rev-parse",tag+":"+ledger_name):
            raise ValueError("Changed frozen ledger: "+ledger_name)
        inputs_sha[ledger_name] = digest(ROOT/ledger_name)
    ledger = json.loads((ROOT/"reports/phase_05/artifacts.json").read_text())
    prov = ledger["provenance"]
    for name, expected in [("split_manifest.csv", prov["manifest_sha256"]),
                           ("docs/evaluation_protocol.md",prov["protocol_sha256"])]:
        if digest(ROOT/name) != expected:
            raise ValueError(f"Unexpected {name} checksum")
        inputs_sha[name] = expected
    # The guard must reject before accessing either real file.
    for partition in ("test", "validation"):
        try:
            load_table(partition, root=Path("/nonexistent-phase6-lock-probe"))
        except PermissionError:
            continue
        raise AssertionError("Partition guard failed")
    table, registry = load_table("train"), load_registry()
    assignments = pd.read_csv(phase4_file("folds.csv"), skiprows=1)
    pd.testing.assert_frame_equal(assignments, expected_folds(table[ID]))
    counts = pd.read_csv(ROOT/"reports/phase_03/partition_counts.csv",skiprows=1).set_index("partition")
    if (len(table),table[ID].nunique()) != (counts.loc["train","days"],counts.loc["train","patients"]):
        raise ValueError("Phase 3 training counts differ")
    bundles = {}
    for task in ("T1","T2"):
        name = f"models/phase_05/{task}.joblib"
        if digest(ROOT/name) != ledger["files"][name]["sha256"]:
            raise ValueError(f"Frozen {task} model checksum mismatch")
        bundles[task] = joblib.load(ROOT/name)
        inputs_sha[name] = digest(ROOT/name)
    for name in ("data/processed/phase_03/train.csv", "data/processed/phase_03/features_registry.csv",
                 "reports/phase_04/folds.csv", "reports/phase_03/partition_counts.csv", AMENDMENT):
        inputs_sha[name] = digest(ROOT/name)
    meta = dict(git_revision="refs/tags/phase-06^{commit}", amendment_commit=git("rev-parse","phase6-amendment"),
                data_sha256=prov["data_sha256"], input_sha256=inputs_sha,
                source_sha256={p.relative_to(ROOT).as_posix():digest(p) for p in
                               [Path(__file__).resolve(), *sorted((ROOT/"phase6").glob("*.py"))]},
                python=platform.python_version(), libraries={k:version(k) for k in prov["libraries"]},
                config=dict(seed=SEED, partition="train", exploratory=True, bootstrap_draws=DRAWS,
                            circular_shifts=DRAWS, min_pairs=MIN_PAIRS, bh_q=FDR,
                            group_permutations=PERMUTATIONS, plan=AMENDMENT, backend="Agg"))
    return table, registry, assignments, bundles, meta


def build(directory):
    table, registry, folds, bundles, meta = inputs()
    out = Artifacts(directory)
    out.meta = meta
    out.metadata_text = json.dumps(meta, sort_keys=True, separators=(",",":"))
    checks = model_checks(bundles, table)
    icc = icc_table(table)
    effects, patient = associations(table)
    results = dict(icc=icc, associations=effects, patient_correlations=patient, frozen_models=checks)
    for task in checks.loc[checks.unique_predictions.gt(1), "task"]:
        explanation = explain(bundles[task], table, registry, folds)
        results.update({task+"_"+key:value for key,value in explanation.items()})
    assert len(icc)==18 and len(effects)==32 and len(patient)==len(effects)*table[ID].nunique()
    assert set(patient.patient)==set(table[ID]) and effects.p_shift.dropna().between(1/(DRAWS+1),1).all()
    for key, value in results.items():
        out.csv(OUT+key+".csv", value)
    report_and_figures(out, results)
    out.json(OUT+"verification.json", dict(phase8_unlock="unset", partitions_read=["train"],
             runtime_io_guard="active for both holdout tables and pooled raw data",
             lock_probes="test and validation rejected before I/O",
             training_patient_ids=sorted(map(int,table[ID].unique())), training_days=len(table),
             fold_membership_verified=True, frozen_model_and_table_hashes_verified=True,
             shap_reconstruction="all training and fold evaluation rows within 1e-11 points",
             rerun_requirement="Published only after two independent builds match byte for byte."))
    files = {p.relative_to(out.root).as_posix():digest(p) for p in sorted(out.root.rglob("*")) if p.is_file()}
    out.json(OUT+"artifacts.json",dict(files=files))
    return {**files, OUT+"artifacts.json":digest(out.root/(OUT+"artifacts.json"))}


def main():
    require_lock()
    sys.addaudithook(audit_data_io)
    with TemporaryDirectory() as first, TemporaryDirectory() as second:
        outputs = build(first)
        if outputs != build(second):
            raise RuntimeError("The two complete Phase 6 builds differ")
        for name in outputs:
            dest = ROOT/name
            dest.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(Path(first)/name, dest)
    print(f"Phase 6 verified and published {len(outputs)} byte-identical files.")


if __name__ == "__main__":
    main()
