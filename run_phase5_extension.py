"""Reproduce the preregistered post-Phase-5 search without opening either holdout."""
import os
for name in ["OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","VECLIB_MAXIMUM_THREADS","MKL_NUM_THREADS"]:
    os.environ[name]="1"
os.environ["MPLBACKEND"]="Agg"
import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory, NamedTemporaryFile

import pandas as pd
from joblib import Parallel, delayed, parallel_config

from phase2.dataset import ROOT, ID
from phase3.artifacts import digest
from phase4.data import load_table
from phase4.baselines import TASKS
from phase4.metrics import summaries,voice_decision
from phase4.outputs import git
from phase5.fit import phase4_file
from phase5.nested import PRIMARY
from phase5.results import outputs
from phase5_extension.grid import GRID
from phase5_extension.run import outer_run

OUT="reports/phase_05_extension/"


def main():
    for name in ["docs/evaluation_amendment_v2.md","phase5_extension/grid.py"]:
        assert git("hash-object",name)==git("rev-parse","phase5-search-v2:"+name)
    counts=pd.Series([f for f,p in GRID]).value_counts()
    assert counts.eq(20).all() and len(GRID)==80
    table=load_table("train")
    frozen=json.loads(phase4_file("feature_sets.json").read_text())
    table.attrs["columns"]=frozen["REDUCED"]
    folds=pd.read_csv(phase4_file("folds.csv"),skiprows=1)
    work=[(g[ID].tolist(),t,r,f) for (r,f),g in folds.groupby(["repeat","fold"]) for t in TASKS]
    with parallel_config(backend="loky",inner_max_num_threads=1):
        result=Parallel(n_jobs=4,verbose=10)(delayed(outer_run)(table,*args) for args in work)
    oof=pd.concat([r[0] for r in result],ignore_index=True)
    logs=pd.DataFrame([v for r in result for v in r[1]])
    prep={k:v for r in result for k,v in r[2].items()}
    selection=pd.DataFrame([v for r in result for v in r[3]])
    for task,model in oof.groupby(["task","model"]):
        assert len(model)==3*table[TASKS[task[0]]].notna().sum()
        assert not model.duplicated([ID,"day","repeat"]).any()
    for key,record in prep.items():
        task,r,f,stage=key.split("/")
        held=set(folds.loc[folds["repeat"].eq(int(r))&folds.fold.eq(int(f)),ID])
        train_ids=set(record["fit_ids"])
        eval_ids=set(record["evaluation_ids"])
        assert train_ids.isdisjoint(eval_ids)
        if stage.startswith("inner"):
            assert not (train_ids|eval_ids)&held
            assert train_ids|eval_ids == set(table[ID])-held
        else:
            assert eval_ids==held and train_ids==set(table[ID])-held
    for _,selected in selection.groupby(["task","repeat","fold"]):
        assert selected.loc[selected.selected,"config"].tolist()==[int(selected.loc[selected.inner_mae.idxmin(),"config"])]
    scores,patients=summaries(oof)
    base=pd.read_csv(phase4_file("oof_predictions.csv"),skiprows=1)
    baseline_scores=pd.read_csv(phase4_file("baselines.csv"),skiprows=1)
    decisions=[]
    for task in TASKS:
        rows=oof[oof.task.eq(task)&oof.model.eq(PRIMARY)]
        d=voice_decision(rows,base,baseline_scores,task)
        d.update(task=task,voice_mae=float((rows.predicted-rows.observed).abs().mean()))
        decisions.append(d)
    decisions=pd.DataFrame(decisions)
    with TemporaryDirectory() as temporary:
        folder=Path(temporary)
        out=outputs(folder)
        out.meta["git_revision"]="refs/tags/phase5-extension^{commit}"
        out.meta["amendment_commit"]=git("rev-parse","phase5-search-v2")
        out.meta["config"].update(grid=GRID,configuration_source="docs/evaluation_amendment_v2.md",freeze_task=None)
        out.meta["source_sha256"].update({str(p.relative_to(ROOT)):digest(p) for p in
            [ROOT/"run_phase5_extension.py",*sorted((ROOT/"phase5_extension").glob("*.py"))]})
        out.metadata_text=json.dumps(out.meta,sort_keys=True,separators=(",",":"))
        for name,frame in [("predictions",oof),("fit_log",logs),("selection",selection),("metrics",scores),
                           ("patient_errors",patients),("decision",decisions)]:
            out.csv(OUT+name+".csv",frame)
        out.json(OUT+"verification.json",dict(total_candidates=len(GRID),configurations_per_family=counts.to_dict(),
                 outer_patient_isolation=True,inner_patient_isolation=True,
                 complete_outer_predictions=True,selection_uses_inner_mae_only=True))
        out.path(OUT+"preprocessing.json.gz").write_bytes(gzip.compress(json.dumps(
            {"provenance":out.meta,"records":prep},sort_keys=True).encode(),mtime=0))
        lines=[]
        for d in decisions.itertuples():
            lines.append(f"| {d.task} | {d.baseline} | {d.voice_mae:.4f} | {d.relative_improvement*100:+.2f}% | "
                         f"{d.mae_difference:+.4f} [{d.ci_low:+.4f}, {d.ci_high:+.4f}] | {d.adds_value} |")
        family=scores[scores.subset.eq("all")].pivot(index="model",columns="task",values="mae")
        family_lines="\n".join(f"| {name} | {r.T2:.4f} | {r.T1:.4f} |" for name,r in family.iterrows())
        out.md(OUT+"report.md",f"""# Expanded voice-model search

The original Phase 5 search covered two configurations per family. This extension used twenty per family, with the grid frozen before fitting under amendment v2. It broadens shrinkage, tree complexity and loss functions while keeping the original patient partitions and comparison rule.

| Task | Comparator | Expanded voice MAE | Relative improvement | Paired MAE difference [95% CI] | Passes rule |
|---|---|---:|---:|---|---|
{chr(10).join(lines)}

Positive improvement favors voice. A claim requires at least 5% lower MAE and a paired interval strictly below zero. The overall procedure selects family and settings using only the inner patients. Family-specific outer results below are exploratory comparisons.

| Procedure | T2 MAE | T1 MAE |
|---|---:|---:|
{family_lines}

All {len(logs)} fits are logged. The run retained {int(logs.warnings.ne('').sum())} warning-bearing fits. The same 15 outer folds and three inner folds were used across both tasks. [Full metrics](metrics.csv) · [Selection](selection.csv) · [Run log](fit_log.csv)

This extension was designed after inspecting the original Phase 5 outcomes, so its training-CV findings are exploratory. Confidence intervals condition on the available outer predictions and do not adjust for repeated research decisions. The frozen original models remain documented with their original results. Test and validation are still reserved for the final phase. No verified clinical-visit sensitivity can be estimated from this release.

Reproduce with `.venv/bin/python run_phase5_extension.py`. [Amendment](../../docs/evaluation_amendment_v2.md)
""")
        out.json(OUT+"artifacts.json",{"files":{p.relative_to(folder).as_posix():digest(p) for p in sorted(folder.rglob("*")) if p.is_file()}})
        for p in folder.rglob("*"):
            if p.is_file():
                dest=ROOT/p.relative_to(folder)
                dest.parent.mkdir(parents=True,exist_ok=True)
                with NamedTemporaryFile(dir=dest.parent,delete=False) as f:f.write(p.read_bytes())
                Path(f.name).replace(dest)
    print(decisions.to_string(index=False))
if __name__=="__main__":
    main()
