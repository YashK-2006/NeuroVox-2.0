"""Prepare on training data, evaluate holdouts once, or audit saved outputs while locked."""
import os
os.environ["MPLBACKEND"]="Agg"
for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","VECLIB_MAXIMUM_THREADS","MKL_NUM_THREADS"):
    os.environ[key]="1"

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import pandas as pd
from PIL import Image

from phase2.dataset import ROOT, ID, SEED
from phase3.artifacts import Artifacts, digest
from phase4.baselines import TASKS
from phase4.data import load_table
from phase4.metrics import best_baseline
from phase4.outputs import git
from run_phase7 import load_inputs as locked_training_inputs
from phase8.evaluation import COMPARATOR, fit_baselines, predict_partition, summarize
from phase8.reporting import OUT, FIG, render

BASE="5820d626d5b917ec2ac584f5c9aa5350f8aa88d7"
TAG="pre-test-freeze-v2"
PLAN="docs/phase8_protocol.md"
STATE="phase8/training_state.json"
PARTITIONS=("test","validation")
LOCK="PHASE8_UNLOCK"


def require_locked():
    if LOCK in os.environ:
        raise PermissionError("Start with PHASE8_UNLOCK unset. Only the final reader manages it.")


class ReadGuard:
    def __init__(self):
        self.allowed=None
        self.reads=[]

    def hook(self,event,args):
        if event!="open" or not isinstance(args[0],(str,bytes)):
            return
        path=Path(os.fsdecode(args[0]))
        if path.name=="parkinsons_updrs.data":
            raise PermissionError("Pooled raw data are outside this evaluation")
        if path.name in ("test.csv","validation.csv"):
            if (os.getenv(LOCK)!="1" or path.resolve()!=self.allowed or path.stem in self.reads):
                raise PermissionError("Holdout read outside the one-time window")
            self.reads.append(path.stem)
            self.allowed=None


def original_integrity():
    if git("rev-parse","phase-07")!=BASE:
        raise ValueError("Expected the registered Phase 7 starting revision")
    # Compare all previously tracked paths, including the signed-off scientific code.
    paths=git("ls-tree","-r","--name-only",BASE).splitlines()
    subprocess.run(["git","diff","--quiet",BASE,"--",*paths],cwd=ROOT,check=True)


def require_freeze():
    tip=git("rev-parse",TAG)
    if git("rev-parse","HEAD")!=tip or git("rev-parse",TAG+"^")!=git("rev-parse","pre-test-freeze"):
        raise ValueError("Final evaluation requires the exact pre-test-freeze checkout")
    if git("rev-parse","pre-test-freeze^")!=BASE:
        raise ValueError("Initial freeze does not extend the Phase 7 tag")
    for name, initial in ((STATE,"models/phase_08/training_state.json"),(PLAN,PLAN)):
        if git("hash-object",name)!=git("rev-parse","pre-test-freeze:"+initial):
            raise ValueError("Freeze correction changed registered parameters or analysis plan")
    subprocess.run(["git","diff","--quiet",tip,"--"],cwd=ROOT,check=True)
    return tip


def training_inputs():
    original_integrity()
    train,bundles,metadata=locked_training_inputs()
    records={}
    for phase,name in (("04","baselines.csv"),("05","decision.csv"),("07","summary.csv"),
                       ("03","partition_counts.csv")):
        ledger=json.loads((ROOT/f"reports/phase_{phase}/artifacts.json").read_text())
        rel=f"reports/phase_{phase}/{name}"
        entry=ledger.get("files",ledger.get("artifacts",{}))[rel]
        expected=entry["sha256"] if isinstance(entry,dict) else entry
        if digest(ROOT/rel)!=expected:
            raise ValueError("Changed frozen source: "+rel)
        if name=="summary.csv":
            # Python float() round-trips the original Phase 7 CSV decimals.
            columns=("all_training_reference_radius","all_training_reference_width")
            frame=pd.read_csv(ROOT/rel,skiprows=1,dtype={key:str for key in columns})
            for key in columns:
                frame[key]=frame[key].map(float)
            records[name]=frame
        else:
            records[name]=pd.read_csv(ROOT/rel,skiprows=1)
        metadata["input_sha256"][rel]=expected
    for task,method in COMPARATOR.items():
        selected=records["decision.csv"].set_index("task").loc[task,"baseline"]
        if method!=selected or best_baseline(records["baselines.csv"],task)!=method:
            raise ValueError("Registered comparator disagrees with the training record")
    manifest=pd.read_csv(ROOT/"split_manifest.csv")
    if (not manifest[ID].is_unique or manifest.partition.value_counts().to_dict()!=
            {"train":25,"test":13,"validation":4} or set(train[ID])!=set(manifest.query("partition=='train'")[ID])):
        raise ValueError("Split manifest or training membership mismatch")
    return train,bundles,metadata,records,manifest


def make_state(train,meta,records):
    sizes=records["summary.csv"].query("subset=='all'").set_index("task")
    for task,r in sizes.iterrows():
        if r.all_training_reference_width!=2*r.all_training_reference_radius:
            raise ValueError("Phase 7 width and radius mismatch")
    return dict(base_commit=BASE,seed=SEED,data_sha256=meta["data_sha256"],libraries=meta["libraries"],
                python=meta["python"],protocol_sha256=digest(ROOT/PLAN),input_sha256=meta["input_sha256"],
                comparator=COMPARATOR,baselines=fit_baselines(train),
                radii=sizes.all_training_reference_radius.to_dict())


def prepare():
    require_locked()
    if git("rev-parse","HEAD")!=BASE or (ROOT/OUT).exists():
        raise RuntimeError("Preparation is restricted to the Phase 7 pre-freeze checkout")
    train,_,meta,records,_=training_inputs()
    state=make_state(train,meta,records)
    path=ROOT/STATE
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(state,indent=2,sort_keys=True)+"\n")


def load_state(meta):
    state=json.loads((ROOT/STATE).read_text())
    if (state["input_sha256"]!=meta["input_sha256"] or state["protocol_sha256"]!=digest(ROOT/PLAN)
            or state["comparator"]!=COMPARATOR or state["libraries"]!=meta["libraries"]
            or state["python"]!=meta["python"]):
        raise ValueError("Prepared training state, environment or protocol mismatch")
    return state


def writer(folder,meta,state,freeze):
    out=Artifacts(folder)
    out.meta=dict(base_commit=BASE,pre_test_freeze_commit=freeze,data_sha256=meta["data_sha256"],
                  python=meta["python"],libraries=meta["libraries"],input_sha256=meta["input_sha256"],
                  source_sha256={p.relative_to(ROOT).as_posix():digest(p) for p in
                                 [Path(__file__).resolve(),*sorted((ROOT/"phase8").glob("*.py"))]},
                  training_state_sha256=digest(ROOT/STATE),phase8_protocol_sha256=digest(ROOT/PLAN),
                  config=dict(seed=SEED,comparators=COMPARATOR,bootstrap_draws=2000,
                              required_relative_improvement=.05,paired_ci_upper_below=0,
                              radii=state["radii"],eligibility="all and exact28",backend="Agg"))
    out.metadata_text=json.dumps(out.meta,sort_keys=True,separators=(",",":"))
    return out


def calculate(out, predictions,bundles,state):
    out.csv(OUT+"predictions.csv",predictions)
    tables=summarize(predictions,state["radii"])
    for key,frame in tables.items():
        out.csv(OUT+key+".csv",frame)
    render(out,tables,bundles,state)


def check():
    require_locked()
    train,bundles,meta,records,manifest=training_inputs()
    state=load_state(meta)
    for part in PARTITIONS:
        try:
            load_table(part,root=Path("/nonexistent-phase8-guard-probe"))
        except PermissionError:
            continue
        raise AssertionError("Locked-loader check failed")
    ids=sorted(train[ID].unique())
    with TemporaryDirectory() as scratch:
        out=writer(scratch,meta,state,"training-only rehearsal")
        # Surrogate partitions are disjoint groups of training patients, never saved as scientific results.
        pred=pd.concat([predict_partition(part,train[train[ID].isin(group)],state,bundles)
                        for part,group in zip(PARTITIONS,(ids[:13],ids[13:17]))],ignore_index=True)
        calculate(out,pred,bundles,state)
        assert len(list((Path(scratch)/FIG).glob("*.png")))==2
    print("Locked rehearsal passed using only training patients.")


def final(guard):
    require_locked()
    freeze=require_freeze()
    train,bundles,meta,records,manifest=training_inputs()
    state=load_state(meta)
    out=writer(ROOT,meta,state,freeze)
    outdir=ROOT/OUT
    # An exclusive directory survives a crash and prevents re-opening either holdout.
    outdir.mkdir(exist_ok=False)
    started=datetime.now(timezone.utc).isoformat()
    out.json(OUT+"start.json",dict(started_utc=started,mode="one-time final",unlock_before="unset"))
    counts=records["partition_counts.csv"].set_index("partition")
    frames={}
    try:
        os.environ[LOCK]="1"
        for part in PARTITIONS:
            guard.allowed=(ROOT/f"data/processed/phase_03/{part}.csv").resolve()
            frames[part]=load_table(part)
    finally:
        guard.allowed=None
        os.environ.pop(LOCK,None)
    require_locked()
    if guard.reads!=list(PARTITIONS):
        raise AssertionError("Unexpected holdout read count")
    predictions=[]
    for part,rows in frames.items():
        expected=counts.loc[part]
        if (set(rows[ID])!=set(manifest.loc[manifest.partition.eq(part),ID]) or
                (len(rows),rows[ID].nunique(),rows.change_motor_UPDRS.count())!=
                (expected.days,expected.patients,expected.matched)):
            raise ValueError("Holdout structure differs from Phase 3")
        predictions.append(predict_partition(part,rows,state,bundles))
    calculate(out,pd.concat(predictions,ignore_index=True),bundles,state)
    original_integrity()
    require_locked()
    out.json(OUT+"verification.json",dict(started_utc=started,completed_utc=datetime.now(timezone.utc).isoformat(),
             process_id=os.getpid(),holdout_reads=guard.reads,unlock_before="unset",
             unlock_scope="Two checksum-verified load_table calls in the final process only",
             unlock_during_scoring_and_after="unset",prior_tracked_files_match_phase07=True,
             holdout_hashes_verified_on_read={k:json.loads((ROOT/"reports/phase_03/artifacts.json").read_text())
                ["artifacts"][f"data/processed/phase_03/{k}.csv"]["sha256"] for k in PARTITIONS},
             manifest_ids={k:sorted(map(int,v[ID].unique())) for k,v in frames.items()},
             training_patient_count=train[ID].nunique(),model_refits_on_holdouts=0,interval_recalibrations=0))
    files={p.relative_to(ROOT).as_posix():digest(p) for folder in (outdir,ROOT/FIG)
           for p in sorted(folder.iterdir()) if p.is_file()}
    out.json(OUT+"artifacts.json",dict(files=files))
    verify()
    print("Final predictions and reports saved. Holdout reads:",guard.reads)


def verify():
    require_locked()
    original_integrity()
    ledger=json.loads((ROOT/OUT/"artifacts.json").read_text())
    if ledger["provenance"]["pre_test_freeze_commit"]!=git("rev-parse",TAG):
        raise ValueError("Receipt registration mismatch")
    for name,checksum in ledger["files"].items():
        if digest(ROOT/name)!=checksum:
            raise ValueError("Published artifact changed: "+name)
        if name.endswith(".png"):
            with Image.open(ROOT/name) as image:
                image.verify()
    receipt=json.loads((ROOT/OUT/"verification.json").read_text())
    if receipt["holdout_reads"]!=list(PARTITIONS) or receipt["unlock_during_scoring_and_after"]!="unset":
        raise AssertionError("Final access receipt mismatch")
    saved=pd.read_csv(ROOT/OUT/"predictions.csv",skiprows=1)
    pairs=pd.read_csv(ROOT/OUT/"paired_comparisons.csv",skiprows=1)
    ranges=pd.read_csv(ROOT/OUT/"intervals.csv",skiprows=1)
    manifest=pd.read_csv(ROOT/"split_manifest.csv")
    for part in PARTITIONS:
        selected=saved[saved.partition.eq(part)]
        if set(selected[ID])!=set(manifest.loc[manifest.partition.eq(part),ID]):
            raise AssertionError("Published predictions disagree with manifest")
        for task, method in COMPARATOR.items():
            data=selected[selected.task.eq(task)]
            pred=data.pivot(index=[ID,"day"],columns="model",values="predicted")
            v=data[data.model.eq("frozen")].set_index([ID,"day"]).sort_index()
            errors=pred.sub(v.observed,axis=0).abs().mean()
            row=pairs[(pairs.partition==part)&(pairs.task==task)&(pairs.subset=="all")&(pairs.comparator==method)].iloc[0]
            if abs(errors["frozen"]-row.model_mae)>1e-10 or abs(errors[method]-row.baseline_mae)>1e-10:
                raise AssertionError("Reported MAEs disagree with saved predictions")
            coverage=v.observed.between(v.lower,v.upper).groupby(level=ID).mean().mean()
            interval=ranges[(ranges.partition==part)&(ranges.task==task)&(ranges.subset=="all")].iloc[0]
            if abs(coverage-interval.patient_macro_coverage)>1e-10:
                raise AssertionError("Reported coverage disagrees with saved predictions")
    print("Saved hashes, figures, membership, registered MAEs, interval coverage and earlier artifacts verified while locked.")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("prepare","check","final","verify"))
    args=parser.parse_args()
    require_locked()
    guard=ReadGuard()
    sys.addaudithook(guard.hook)
    if args.mode=="final":
        final(guard)
    else:
        {"prepare":prepare,"check":check,"verify":verify}[args.mode]()
