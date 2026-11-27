"""Frozen train-fitted baseline predictions and paired patient-cluster summaries."""
import numpy as np
import pandas as pd

from phase2.dataset import ID
from phase4.baselines import INPUTS, KEYS, METHODS, TASKS, LinearBaseline
from phase4.metrics import METRICS, cluster_draws, distribution, paired_mae
from phase5.models import predict_frozen

COMPARATOR = {"T2":"time","T1":"mean"}
VOICE = "frozen"


def fit_baselines(train):
    fits = {}
    for task, target in TASKS.items():
        eligible = train[train[target].notna()]
        for method in METHODS[task]:
            inputs = INPUTS.get(method, [])
            if inputs:
                fitted = LinearBaseline().fit(eligible[inputs],eligible[target])
                params = fitted.parameters()
            else:
                params = {"constant":float(eligible[target].mean()) if method=="mean" else 0.}
            fits[f"{task}/{method}"] = dict(inputs=inputs, parameters=params, fit_days=len(eligible),
                                             fit_patients=sorted(map(int,eligible[ID].unique())))
    return fits


def baseline_predict(fit, rows):
    if not fit["inputs"]:
        return np.full(len(rows),fit["parameters"]["constant"])
    model = LinearBaseline()
    for name, value in fit["parameters"].items():
        setattr(model,name,np.asarray(value))
    return model.predict(rows[fit["inputs"]])


def predict_partition(partition, table, state, models):
    frames = []
    for task,target in TASKS.items():
        rows = table.loc[table[target].notna()]
        predictions = {VOICE:predict_frozen(models[task],rows)}
        for method in METHODS[task]:
            predictions[method] = baseline_predict(state["baselines"][f"{task}/{method}"],rows)
        radius = state["radii"][task]
        for method,pred in predictions.items():
            if not np.isfinite(pred).all() or not np.isfinite(rows[target]).all():
                raise ValueError("Nonfinite prediction or outcome")
            part = rows[KEYS+["actual_horizon_days"]].copy()
            part = part.assign(partition=partition,task=task,model=method,observed=rows[target],predicted=pred,
                               signed_error=pred-rows[target],abs_error=np.abs(pred-rows[target]))
            if method == VOICE:
                part["lower"],part["upper"] = pred-radius,pred+radius
            frames.append(part)
    result = pd.concat(frames, ignore_index=True)
    if result.duplicated(KEYS+["task","model"]).any():
        raise ValueError("Duplicate evaluation keys")
    return result


def rule(baseline_mae, delta, upper):
    improvement = -delta/baseline_mae if baseline_mae>0 else np.nan
    return improvement, bool(improvement>=.05 and upper<0)


def summarize(predictions, radii):
    metrics, comparisons, intervals, patients = [], [], [], []
    for partition in ("test","validation","pooled"):
        part = predictions if partition=="pooled" else predictions[predictions.partition.eq(partition)]
        for task in TASKS:
            all_days = part[part.task.eq(task)]
            for subset, data in (("all",all_days),("exact28",all_days[all_days.actual_horizon_days.eq(28)])):
                if data.empty:
                    continue
                voice = data[data.model.eq(VOICE)].assign(repeat=1,fold=1)
                count = voice[ID].nunique()
                info = dict(partition=partition,task=task,subset=subset,patients=count,days=len(voice))
                draws = np.vstack((np.ones(count,dtype=int),cluster_draws(count)))
                for method,model in data.groupby("model"):
                    values = distribution(model,draws)
                    stats = dict(**info, model=method)
                    for name,v in zip(METRICS,values.T):
                        finite = v[1:][np.isfinite(v[1:])]
                        low, high = np.quantile(finite,[.025,.975]) if len(finite) else (np.nan,np.nan)
                        stats.update({name:v[0],name+"_lo":low,name+"_hi":high,name+"_finite":len(finite)})
                    metrics.append(stats)
                    is_voice = method==VOICE
                    for pid,group in model.groupby(ID):
                        indiv = dict(partition=partition,task=task,subset=subset,model=method,
                                     patient=int(pid),days=len(group),mae=group.abs_error.mean(),
                                     signed_error_mean=group.signed_error.mean(),rmse=np.sqrt((group.signed_error**2).mean()))
                        if is_voice:
                            covered = group.observed.between(group.lower,group.upper)
                            indiv.update(covered_days=int(covered.sum()),coverage=covered.mean(),
                                         including_zero=((group.lower<=0)&(group.upper>=0)).mean() if task=="T2" else np.nan)
                        patients.append(indiv)
                    if is_voice:
                        continue
                    diff, lo, hi = paired_mae(voice,model.assign(repeat=1,fold=1))
                    improvement, passed = rule(stats["mae"],diff,hi)
                    registered = method==COMPARATOR[task]
                    role = ("registered primary" if task=="T2" else "registered secondary") if (
                        registered and partition=="test" and subset=="all") else "descriptive"
                    comparisons.append(dict(**info,comparator=method,registered_comparator=registered,role=role,
                                            model_mae=voice.abs_error.mean(),baseline_mae=stats["mae"],
                                            mae_difference=diff,ci_low=lo,ci_high=hi,relative_improvement=improvement,
                                            passes_numeric_rule=passed if registered else None))
                v = voice.assign(covered=voice.observed.between(voice.lower,voice.upper),
                                 includes_zero=(voice.lower<=0)&(voice.upper>=0))
                by_patient = v.groupby(ID)[["covered","includes_zero"]].mean()
                coverage = by_patient.covered.to_numpy()
                coverage_draws = draws[1:]@coverage/count
                ci = np.quantile(coverage_draws,[.025,.975])
                intervals.append(dict(**info,radius=radii[task],width=2*radii[task],
                                      covered_days=int(v.covered.sum()),patient_macro_coverage=coverage.mean(),
                                      coverage_lo=ci[0],coverage_hi=ci[1],
                                      worst_patient_coverage=coverage.min(),best_patient_coverage=coverage.max(),
                                      fraction_including_zero=by_patient.includes_zero.mean() if task=="T2" else np.nan))
    return dict(metrics=pd.DataFrame(metrics), paired_comparisons=pd.DataFrame(comparisons),
                intervals=pd.DataFrame(intervals), per_patient=pd.DataFrame(patients))
