"""Leave-one-patient-out motor UPDRS ranges using locked training inputs."""
import os
os.environ["MPLBACKEND"] = "Agg"
for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","VECLIB_MAXIMUM_THREADS","MKL_NUM_THREADS"):
    os.environ[key] = "1"

import gzip
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import platform
import subprocess
import sys
from tempfile import TemporaryDirectory, NamedTemporaryFile

import joblib
import pandas as pd

from phase2.dataset import ROOT, ID, SEED
from phase3.artifacts import Artifacts, digest
from phase4.baselines import TASKS
from phase4.data import load_table
from phase4.outputs import git
from phase7.ranges import run_task, summarize
from phase7.report import OUT, render

BASE = "27dc5a0b69ff5b40a3e4b705f81261da8d043a80"
PROTOCOL = "docs/phase7_protocol.md"
PROTOCOL_BLOB = "035166f5e9597dfa253aeb020992c02ceb95a858"
FROZEN = ["data","models","split_manifest.csv","docs/evaluation_protocol.md","docs/phase6_amendment.md",
          "reports/phase_02","reports/phase_03","reports/phase_04","reports/phase_05",
          "reports/phase_05_extension","reports/phase_06","reports/figures/phase_02",
          "reports/figures/phase_03","reports/figures/phase_04","reports/figures/phase_06",
          "phase2","phase3","phase4","phase5","phase5_extension","phase6"]


def guard_io(event, args):
    if event == "open" and isinstance(args[0], (str,bytes)):
        if Path(os.fsdecode(args[0])).name in {"test.csv","validation.csv","parkinsons_updrs.data"}:
            raise PermissionError("Phase 7 forbids reading either holdout or the pooled raw data")


def check_inputs():
    if "PHASE8_UNLOCK" in os.environ:
        raise PermissionError("Phase 7 requires PHASE8_UNLOCK unset")
    if git("rev-parse","phase-06") != BASE or git("hash-object",PROTOCOL) != PROTOCOL_BLOB:
        raise ValueError("The starting tag or written protocol differs from the Phase 7 specification")
    subprocess.run(["git","merge-base","--is-ancestor",BASE,"HEAD"],cwd=ROOT,check=True)
    subprocess.run(["git","diff","--quiet",BASE,"--",*FROZEN],cwd=ROOT,check=True)
    for partition in ("test","validation"):
        try:
            load_table(partition,root=Path("/nonexistent-phase7-lock-probe"))
        except PermissionError:
            continue
        raise AssertionError("Partition guard failed")


def load_inputs():
    check_inputs()
    frame = load_table("train")
    ledger = json.loads((ROOT/"reports/phase_05/artifacts.json").read_text())
    config_file = "models/phase_05/frozen_config.json"
    config = json.loads((ROOT/config_file).read_text())
    checksums = {PROTOCOL:digest(ROOT/PROTOCOL), config_file:digest(ROOT/config_file),
                 "split_manifest.csv":digest(ROOT/"split_manifest.csv"),
                 "data/processed/phase_03/train.csv":digest(ROOT/"data/processed/phase_03/train.csv")}
    if checksums[config_file] != ledger["files"][config_file]["sha256"]:
        raise ValueError("Changed frozen config")
    bundles = {}
    for task,target in TASKS.items():
        name = f"models/phase_05/{task}.joblib"
        checksums[name] = digest(ROOT/name)
        if checksums[name] != ledger["files"][name]["sha256"]:
            raise ValueError("Changed frozen model")
        bundle = joblib.load(ROOT/name)
        if bundle["task"] != task or bundle["features"] != config["features"] or bundle["options"] != config["options"]:
            raise ValueError("Bundle disagrees with the frozen configuration")
        if frame.loc[frame[target].notna(),ID].nunique() != 25:
            raise ValueError("Expected 25 eligible training patients")
        bundles[task] = bundle
    sources = [Path(__file__).resolve(),*sorted((ROOT/"phase7").glob("*.py"))]
    meta = dict(base_commit=BASE, git_revision="refs/tags/phase-07^{commit}", python=platform.python_version(),
                libraries={k:version(k) for k in ledger["provenance"]["libraries"]},
                data_sha256=ledger["provenance"]["data_sha256"], input_sha256=checksums,
                source_sha256={p.relative_to(ROOT).as_posix():digest(p) for p in sources},
                config=dict(seed=SEED,partition="train",protocol=PROTOCOL,protocol_blob=PROTOCOL_BLOB,
                            quantile="inverse patient-weighted absolute-error CDF at 0.90",target=TASKS,
                            model=config["estimator_settings"], preprocessor="phase5.models.parameters/transform",
                            feature_order=config_file, inner_exclusions=2, outer_exclusions=1, backend="Agg"))
    return frame, bundles, meta


def build(folder):
    table,bundles,meta = load_inputs()
    out = Artifacts(folder)
    out.meta = meta
    out.metadata_text = json.dumps(meta,sort_keys=True,separators=(",",":"))
    outer, calibration, logs, preps = [], [], [], {}
    for task in ("T1","T2"):
        daily, inner, log, prep = run_task(table, bundles[task])
        outer.append(daily)
        calibration.append(inner)
        logs.append(log)
        preps.update(prep)
    daily = pd.concat(outer,ignore_index=True)
    inner = pd.concat(calibration,ignore_index=True)
    log = pd.concat(logs,ignore_index=True)
    patient, summary = summarize(daily)
    for name, frame in (("daily_errors",daily),("calibration_errors",inner),("fits",log),
                        ("patients",patient),("summary",summary)):
        out.csv(OUT+name+".csv",frame)
    payload = json.dumps({"provenance":meta,"ordered_features":bundles["T1"]["features"],"fits":preps},
                         separators=(",",":"),sort_keys=True).encode()
    out.path(OUT+"preprocessing.json.gz").write_bytes(gzip.compress(payload,mtime=0))
    render(out,daily,patient,summary,log)
    check_inputs()
    out.json(OUT+"verification.json",dict(phase8_unlock="unset",tables_read=["train"],seed=SEED,
             starting_tag="phase-06",prior_artifacts_check="tracked inputs, code and artifacts match the starting tag",
             train_patients=sorted(map(int,table[ID].unique())), training_days=len(table),
             fit_counts=log.stage.value_counts().to_dict(), warnings_logged=int(log.warnings.ne("[]").sum()),
             calibration_keys_unique=True, outer_keys_reconciled=True,
             lock_checks="Runtime I/O guard and synthetic partition probes active",
             repeated_build="All files must match byte-for-byte before publication"))
    files = {p.relative_to(folder).as_posix():digest(p) for p in sorted(Path(folder).rglob("*")) if p.is_file()}
    out.json(OUT+"artifacts.json",{"files":files})
    files[OUT+"artifacts.json"] = digest(out.path(OUT+"artifacts.json"))
    return files


def main():
    sys.addaudithook(guard_io)
    with TemporaryDirectory() as first, TemporaryDirectory() as repeat:
        files = build(first)
        if files != build(repeat):
            raise RuntimeError("Repeated builds differ")
        for name, checksum in files.items():
            data = (Path(first)/name).read_bytes()
            if sha256(data).hexdigest() != checksum:
                raise ValueError("Staged result changed during publication")
            dest = ROOT/name
            dest.parent.mkdir(parents=True,exist_ok=True)
            with NamedTemporaryFile(dir=dest.parent,delete=False) as staging:
                staging.write(data)
            os.replace(staging.name,dest)
    print(f"Verified {len(files)} byte-identical Phase 7 files.")


if __name__=="__main__":
    main()
