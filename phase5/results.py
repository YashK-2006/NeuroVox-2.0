"""Evaluate staged training predictions using the frozen Phase 4 decision logic."""
import gzip
from importlib.metadata import version
import json

import joblib
import numpy as np
import pandas as pd

from phase2.dataset import ID, ROOT
from phase3.artifacts import digest
from phase4.baselines import TASKS
from phase4.data import load_table
from phase4.metrics import summaries, voice_decision, paired_mae
from phase4.outputs import Outputs, git
from .fit import phase4_file
from .models import GRID, predict_frozen
from .nested import PRIMARY

OUT = "reports/phase_05/"
MODELS = "models/phase_05/"
REGISTRATION = "4d96a410da85cbfdd76c73792c70d1da126ab8d6"


def check_registration():
    if git("hash-object","docs/phase_05_plan.md") != REGISTRATION:
        raise ValueError("Phase 5 registration changed")
    if git("hash-object","docs/evaluation_protocol.md") != git("rev-parse","protocol-v1:docs/evaluation_protocol.md"):
        raise ValueError("Phase 4 protocol changed")


def outputs(root):
    out = Outputs(root)
    out.meta.update(git_revision="refs/tags/phase-05^{commit}",phase4_commit=git("rev-parse","phase-04"),
                    registration_blob=REGISTRATION)
    out.meta["config"].update(grid=GRID,inner_folds=3,configuration_source="docs/phase_05_plan.md",
                              primary=PRIMARY,freeze_task="T2")
    out.meta["libraries"].update({p:version(p) for p in ["scikit-learn","scipy","lightgbm","joblib","threadpoolctl"]})
    out.meta["source_sha256"].update({str(p.relative_to(ROOT)):digest(p) for p in
                                      [ROOT/"run_phase5.py",*sorted((ROOT/"phase5").glob("*.py"))]})
    out.metadata_text=json.dumps(out.meta,sort_keys=True,separators=(",",":"))
    return out


def sensitivity():
    ledger=json.loads((ROOT/"reports/phase_03/artifacts.json").read_text())
    result=[]
    for name in ["verified_nowcast","verified_consecutive_changes"]:
        rel=f"reports/phase_03/{name}.csv"
        assert digest(ROOT/rel)==ledger["artifacts"][rel]["sha256"]
        cohort=pd.read_csv(ROOT/rel,skiprows=1)
        if len(cohort):
            raise ValueError("Verified cohorts changed; preregister their evaluation before fitting")
        result.append(dict(cohort=name,rows=len(cohort),patients=cohort[ID].nunique(),mae=np.nan,
                           ci_low=np.nan,ci_high=np.nan,status="No independently verified clinic visits"))
    return pd.DataFrame(result)


def audit_run(table,inputs,oof,logs,preps,selection,bundles):
    folds=pd.read_csv(phase4_file("folds.csv"),skiprows=1)
    all_ids=set(table[ID])
    for (repeat,fold),group in logs.groupby(["repeat","fold"]):
        outer_ids=set(folds.loc[folds["repeat"].eq(repeat)&folds.fold.eq(fold),ID])
        for key in group.prep_key.unique():
            prep=preps[key]
            fit,ev=set(prep["fit_ids"]),set(prep["eval_ids"])
            assert fit.isdisjoint(ev)
            stage=key.split("/")[-1]
            if stage.startswith("inner"):
                assert fit|ev == all_ids-outer_ids
            elif stage=="outer":
                assert ev==outer_ids and fit==all_ids-outer_ids
            else:
                assert stage=="refit" and fit==all_ids and not ev
    for (task,name,r,f),entries in selection.groupby(["task","features","repeat","fold"]):
        assert list(entries.config)==list(range(len(GRID)))
        best=entries.loc[entries.inner_mae.idxmin(),"config"]
        assert entries.loc[entries.selected,"config"].tolist()==[best]
    for (task,name),pred in oof.groupby(["task","model"]):
        assert len(pred)==3*table[TASKS[task]].notna().sum()
        assert not pred.duplicated([ID,"day","repeat"]).any()
        merged=pred.merge(folds,on=[ID,"repeat"],validate="many_to_one",suffixes=("","_expected"))
        assert len(merged)==len(pred) and merged.fold.eq(merged.fold_expected).all()
    for task,bundle in bundles.items():
        assert bundle["features"]==inputs[PRIMARY] and bundle["config"]==bundles["T2"]["config"]
    return dict(no_outer_ids_in_inner_selection=True,complete_outer_coverage=True,logged_fits=len(logs),
                outer_splits=len(folds.groupby(["repeat","fold"])),frozen_config_shared=True)


def evaluate(out, result):
    inputs,oof,logs,preps,selection,bundles=result
    table=load_table("train")
    verification=audit_run(table,inputs,oof,logs,preps,selection,bundles)
    base=pd.read_csv(phase4_file("oof_predictions.csv"),skiprows=1)
    baseline_scores=pd.read_csv(phase4_file("baselines.csv"),skiprows=1)
    time=base[base.model.eq("time")]
    scores,patients=summaries(pd.concat([oof,time],ignore_index=True))
    decisions=[]
    comparisons=[]
    patient_pairs=[]
    for task in TASKS:
        p=oof[oof.task.eq(task)]
        primary=p[p.model.eq(PRIMARY)]
        d=voice_decision(primary,base,baseline_scores,task)
        b=base[base.task.eq(task)&base.model.eq(d["baseline"])]
        decisions.append(dict(task=task,**d,voice_mae=(primary.predicted-primary.observed).abs().mean(),
                              baseline_mae=(b.predicted-b.observed).abs().mean()))
        for name, rows in p.groupby("model"):
            for subset,a,ref in [("all",rows,b),("exact28",rows[rows.exact28],b[b.exact28])]:
                delta,lo,hi=paired_mae(a,ref)
                comparisons.append((task,name,subset,d["baseline"],delta,lo,hi))
        patient_best=b.assign(ae=(b.predicted-b.observed).abs()).groupby(ID).ae.mean()
        patient_voice=patients[patients.model.eq(PRIMARY)&patients.task.eq(task)&patients.subset.eq("all")].set_index(ID)
        patient_pairs.append(patient_voice.assign(baseline=d["baseline"],baseline_mae=patient_best,
                                                  mae_difference=patient_voice.mae-patient_best).reset_index())
    comparisons=pd.DataFrame(comparisons,columns=["task","model","subset","baseline","mae_difference","ci_low","ci_high"])
    paired_patients=pd.concat(patient_pairs,ignore_index=True)
    decisions=pd.DataFrame(decisions)
    for name,frame in [("outer_predictions",oof),("fit_log",logs),("selection",selection),("metrics",scores),
                       ("patient_errors",patients),("paired_patient_errors",paired_patients),("paired_comparisons",comparisons),
                       ("decision",decisions),("real_visits",sensitivity())]:
        out.csv(OUT+name+".csv",frame)
    out.json(OUT+"features.json",inputs)
    payload=json.dumps({"provenance":out.meta,"preprocessing":preps},separators=(",",":"),sort_keys=True)
    out.path(OUT+"preprocessing.json.gz").write_bytes(gzip.compress(payload.encode(),compresslevel=4,mtime=0))
    for task,bundle in bundles.items():
        bundle["provenance"]=out.meta
        path=out.path(MODELS+task+".joblib")
        joblib.dump(bundle,path,compress=3)
        np.testing.assert_array_equal(predict_frozen(bundle,table),predict_frozen(joblib.load(path),table))
    frozen=bundles["T2"]
    out.json(MODELS+"frozen_config.json",dict(family=frozen["family"],config=frozen["config"],options=frozen["options"],
                                              estimator_settings=frozen["estimator"].get_params(),features=frozen["features"],
                                              selection_task="T2",decision=decisions.to_dict("records"),
                                              training_patients=sorted(map(int,table[ID].unique()))))
    out.json(OUT+"verification.json",dict(**verification,serialization_predictions_identical=True))
    fit_summary={}
    for task,bundle in bundles.items():
        forecast=predict_frozen(bundle,table)
        model=bundle["estimator"]
        fit_summary[task]=dict(min_prediction=float(forecast.min()),max_prediction=float(forecast.max()),
                               nonzero_coefficients=int(np.count_nonzero(model.coef_)) if hasattr(model,"coef_") else None)
    out.json(MODELS+"fit_summary.json",fit_summary)
    write_report(out, scores,decisions,paired_patients,selection,logs,frozen,fit_summary)
    files = {}
    for path in sorted(out.root.rglob("*")):
        if path.is_file():
            name=path.relative_to(out.root).as_posix()
            files[name]={"sha256":digest(path)}
            if name in out.rows:
                files[name]["rows"]=out.rows[name]
    out.json(OUT+"artifacts.json",{"files":files})


def write_report(out,scores,decisions,patients,selection,logs,frozen,fit_summary):
    def rowtext(d):
        return (f"| {d.task} | {d.baseline} | {d.baseline_mae:.4f} | {d.voice_mae:.4f} | "
                f"{100*d.relative_improvement:+.2f}% | {d.mae_difference:+.4f} [{d.ci_low:+.4f}, {d.ci_high:+.4f}] | "
                f"{'Yes' if d.adds_value else 'No'} |")
    rows="\n".join(rowtext(d) for d in decisions.itertuples())
    means=scores[scores.subset.eq("all")].pivot(index="model",columns="task",values="mae")
    by_model="\n".join(f"| {n} | {r.T2:.4f} | {r.T1:.4f} |" for n,r in means.iterrows())
    details=[]
    for task in TASKS:
        g=patients[patients.task.eq(task)].set_index(ID)
        exact=scores[scores.task.eq(task)&scores.model.eq(PRIMARY)&scores.subset.eq("exact28")].iloc[0]
        chosen=selection[selection.task.eq(task)&selection.features.eq(PRIMARY)&selection.selected&selection["repeat"].gt(0)]
        families=chosen.config.map(lambda i:GRID[i][0]).value_counts()
        details.append(f"**{task}.** Across {len(g)} patients, {int(g.mae_difference.lt(0).sum())} had lower MAE with voice. "
                       f"Patient-macro voice MAE was {g.mae.mean():.4f} points. Individual voice MAEs ranged from "
                       f"{g.mae.min():.3f} (ID {g.mae.idxmin()}) to {g.mae.max():.3f} (ID {g.mae.idxmax()}). "
                       f"On {exact.origins} exact-28 origins the voice MAE was {exact.mae:.4f} "
                       f"[{exact.mae_lo:.4f}, {exact.mae_hi:.4f}]. "
                       f"Outer folds selected {', '.join(f'{n} in {v}' for n,v in families.items())}.")
    primary=scores[scores.subset.eq("all")&scores.model.eq(PRIMARY)].set_index("task")
    t2=fit_summary["T2"]
    shrinkage=(f"The frozen T2 fit has zero nonzero coefficients and returns the same predicted change "
               f"({t2['min_prediction']:+.4f} points) at every input. There is no patient-specific variation "
               f"for a later explanation to attribute. The T1 fit has {fit_summary['T1']['nonzero_coefficients']} nonzero "
               "coefficients across the augmented inputs." if t2["nonzero_coefficients"]==0 else
               f"Frozen T2 predictions span {t2['min_prediction']:.4f} to {t2['max_prediction']:.4f} on training inputs.")
    out.md(OUT+"report.md",f"""# Phase 5 · Does voice improve prediction on unseen patients?

The primary REDUCED procedure {'passed' if decisions.iloc[0].adds_value else 'did not pass'} the registered T2 decision rule. The table reports pooled out-of-fold error in motor UPDRS points. Positive relative improvement favors voice. A claim requires at least 5% improvement and a paired patient-cluster interval strictly below zero for voice MAE minus baseline MAE.

| Task | Phase 4 comparator | Comparator MAE | Voice MAE | Relative improvement | Paired difference [95% CI] | Adds value |
|---|---|---:|---:|---:|---|---|
{rows}

T2 uses {primary.loc['T2','origins']} matched training origins. Secondary T1 uses {primary.loc['T1','origins']} patient-days. The grid was registered before fitting. Within each outer fit partition, three grouped inner folds selected the family and settings by pooled MAE. The best configuration per family also generated separate REDUCED outer predictions. [Registration](../../docs/phase_05_plan.md) · [Decision values](decision.csv) · [Paired comparisons](paired_comparisons.csv)

## Models and ablations

| Inputs or family | Full-cohort T2 MAE | Full-cohort T1 MAE |
|---|---:|---:|
{by_model}

Time-only predictions come directly from Phase 4. FULL, REDUCED and COMPACT contain static and time variables. The today and history ablations use the REDUCED acoustic families. Each REDUCED family row tunes only that family inside the outer fit patients. Family, ablation and exact-horizon comparisons are exploratory. The primary procedure and final input set stay fixed regardless of their ranking. [Feature groups](features.json) · [Full metrics and patient-cluster intervals](metrics.csv)

## Patient variation and sensitivity

{chr(10).join(chr(10)+d+chr(10) for d in details)}

The UCI release has no independently verified clinic visits. The verified-visit cohorts contain zero evaluable subjects, so their MAE and patient-level intervals are undefined. Clinical-history inputs are unavailable for the same reason. Retrospective candidate visits cannot supply this evidence. The label-informed ceiling references remain separate in the Phase 4 report. [Patient-level comparisons](paired_patient_errors.csv) · [Sensitivity status](real_visits.csv)

## Freeze and limits

The all-training grouped T2 selection froze **{frozen['family']}** with {json.dumps(frozen['options'],sort_keys=True)}. The same ordered REDUCED columns and configuration were used for two fits with distinct task targets and fold-independent final training preprocessing. The selection log includes {len(logs)} fits, including nested, outer and final fits, and {int(logs.warnings.ne('').sum())} recorded fit warnings. [Selection scores](selection.csv) · [Fit log](fit_log.csv) · [Frozen configuration and settings](../../models/phase_05/frozen_config.json)

{shrinkage} [Serialized-fit checks](../../models/phase_05/fit_summary.json)

Nested estimates apply to the selection procedure. T1's nested procedure selects for T1, while its final fit shares the primary T2 configuration. Neither final fit has an independent performance estimate yet. Inference is limited to the training cohort and interpolated targets. T2 describes change on the released clinical curve. Patient-cluster intervals condition on the outer predictions and the fixed comparator. Phase 5 ends here.
""")
