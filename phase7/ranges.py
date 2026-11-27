"""Patient-balanced descriptive ranges with nested patient exclusions."""
from itertools import combinations
import json
from math import lcm
import warnings

import numpy as np
import pandas as pd
from sklearn.base import clone

from phase2.dataset import ID
from phase4.baselines import TASKS
from phase5.models import parameters, transform


def patient_quantile(values, patients, numerator=9, denominator=10):
    """Inverse mixture ECDF with exact integer masses, including threshold ties."""
    frame = pd.DataFrame({"value": np.asarray(values), "patient": np.asarray(patients)})
    if frame.empty or frame.isna().any().any() or not np.isfinite(frame.value).all():
        raise ValueError("Quantile requires finite observations and patient IDs")
    counts = frame.patient.value_counts()
    common = lcm(*map(int,counts))
    mass = {p: common // int(n) for p,n in counts.items()}
    threshold = numerator * len(counts) * common
    cumulative = 0
    for value, patient in frame.sort_values("value").itertuples(index=False, name=None):
        cumulative += mass[patient]
        if denominator * cumulative >= threshold:
            return float(value)
    raise ValueError("Invalid quantile threshold")


def run_task(table, bundle):
    task = bundle["task"]
    target = TASKS[task]
    rows = table.loc[table[target].notna()].reset_index(drop=True)
    names = bundle["features"]
    x = rows[names].to_numpy(float)
    y = rows[target].to_numpy(float)
    ids = rows[ID].to_numpy(int)
    patients = sorted(map(int, np.unique(ids)))
    outer, calibration, logs = [], [], []
    preprocessing = {}
    for excluded in [(p,) for p in patients] + list(combinations(patients, 2)):
        evaluate = np.isin(ids, excluded)
        fit = ~evaluate
        fit_ids = sorted(map(int, np.unique(ids[fit])))
        if set(fit_ids) != set(patients).difference(excluded):
            raise AssertionError("Evaluation patient in fit")
        key = task+"_"+"_".join(map(str,excluded))
        prep = parameters(x[fit])
        model = clone(bundle["estimator"])
        with warnings.catch_warnings(record=True) as seen:
            warnings.simplefilter("always")
            model.fit(transform(x[fit], prep, bundle["family"]), y[fit])
        pred = model.predict(transform(x[evaluate], prep, bundle["family"]))
        if not np.isfinite(pred).all():
            raise ValueError("Nonfinite predictions")
        result = rows.loc[evaluate, [ID,"day","actual_horizon_days"]].copy()
        result = result.assign(task=task, fit_id=key, observed=y[evaluate], prediction=pred,
                               signed_error=pred-y[evaluate], abs_error=abs(pred-y[evaluate]))
        if len(excluded) == 1:
            outer.append(result)
        else:
            # When i is the outer patient, its radius uses only the errors of j.
            result["outer_patient"] = np.where(result[ID]==excluded[0], excluded[1], excluded[0])
            calibration.append(result)
        logs.append(dict(task=task, fit_id=key, stage="outer" if len(excluded)==1 else "calibration",
                         fit_ids=json.dumps(fit_ids), excluded_ids=json.dumps(excluded), fit_days=int(fit.sum()),
                         fit_patients=len(fit_ids), prediction_days=len(pred), iterations=int(model.n_iter_),
                         intercept=float(model.intercept_), nonzero=int(np.count_nonzero(model.coef_)),
                         constant_on_evaluated_days=np.unique(pred).size==1,
                         warnings=json.dumps([str(w.message) for w in seen])))
        preprocessing[key] = {n:v.tolist() for n,v in prep.items()}

    daily = pd.concat(outer, ignore_index=True)
    inner = pd.concat(calibration, ignore_index=True)
    if daily.duplicated([ID,"day"]).any() or len(daily)!=len(rows):
        raise AssertionError("Outer days do not reconcile")
    if inner.duplicated(["outer_patient",ID,"day"]).any() or len(inner)!=len(rows)*(len(patients)-1):
        raise AssertionError("Calibration days do not reconcile")
    radii = {}
    for patient, sample in inner.groupby("outer_patient"):
        if set(sample[ID]) != set(patients)-{patient} or len(sample) != int((ids!=patient).sum()):
            raise AssertionError("Wrong calibration population")
        radii[patient] = patient_quantile(sample.abs_error, sample[ID])
    daily["radius"] = daily[ID].map(radii)
    daily["lower"] = daily.prediction-daily.radius
    daily["upper"] = daily.prediction+daily.radius
    daily["covered"] = daily.abs_error <= daily.radius
    daily["includes_zero"] = daily.prediction.abs() <= daily.radius
    return daily, inner, pd.DataFrame(logs), preprocessing


def summarize(daily):
    all_patients, summary = [], []
    for task, task_rows in daily.groupby("task"):
        reference = patient_quantile(task_rows.abs_error, task_rows[ID])
        for subset, part in (("all",task_rows), ("exact28",task_rows[task_rows.actual_horizon_days.eq(28)])):
            groups = part.groupby(ID)
            patient = groups.agg(days=("covered","size"), days_covered=("covered","sum"),
                                 coverage=("covered","mean"), radius=("radius","first"),
                                 mae=("abs_error","mean"), mean_signed_error=("signed_error","mean"),
                                 fraction_including_zero=("includes_zero","mean")).reset_index()
            patient["width"] = 2*patient.radius
            patient["task"], patient["subset"] = task, subset
            all_patients.append(patient)
            summary.append(dict(task=task, subset=subset, patients=len(patient), days=len(part),
                                all_training_reference_radius=reference, all_training_reference_width=2*reference,
                                evaluated_width_mean=patient.width.mean(), evaluated_width_min=patient.width.min(),
                                evaluated_width_median=patient.width.median(), evaluated_width_max=patient.width.max(),
                                patient_macro_coverage=patient.coverage.mean(), min_patient_coverage=patient.coverage.min(),
                                median_patient_coverage=patient.coverage.median(), max_patient_coverage=patient.coverage.max(),
                                macro_fraction_including_zero=patient.fraction_including_zero.mean(),
                                observed_p05=patient_quantile(part.observed,part[ID],5,100),
                                observed_p95=patient_quantile(part.observed,part[ID],95,100)))
    return pd.concat(all_patients, ignore_index=True), pd.DataFrame(summary)
