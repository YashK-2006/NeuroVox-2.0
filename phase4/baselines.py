"""Frozen grouped splits, deployable baselines and out-of-fold predictions."""
import json
import numpy as np
import pandas as pd

from phase2.dataset import FEATURES, ID, SEED

TASKS = {"T2": "change_motor_UPDRS", "T1": "motor_UPDRS"}
METHODS = {"T2": ("mean","zero","time","static_time"), "T1": ("mean","time","static_time")}
TIME = ["days_since_recruitment"]
STATIC_TIME = ["age", "sex", *TIME]
INPUTS = {"time": TIME, "static_time": STATIC_TIME}
KEYS = [ID, "day"]
COMPACT = {"Jitter(%)","Shimmer","NHR","HNR","RPDE","DFA","PPE"}


def feature_sets(registry):
    voice = registry.loc[registry.group.isin(["voice_today","voice_history"]), "name"].tolist()
    shared = {"n_takes","observed_days_7d","observed_days_14d","observed_days_28d"}
    assert len(voice) == 116 and set(STATIC_TIME) == set(registry.loc[registry.group.isin(["static","time"]),"name"])
    sets = {}
    for name, families in [("FULL",set(FEATURES)), ("REDUCED",set(FEATURES)-{"Jitter:DDP","Shimmer:DDA"}),
                           ("COMPACT",COMPACT)]:
        selected = [col for col in voice if col in shared or col.split("__")[0] in families]
        sets[name] = selected + STATIC_TIME
    return sets


def folds(patient_ids):
    ids = np.unique(patient_ids)
    rows = []
    for repeat, stream in enumerate(np.random.SeedSequence(SEED).spawn(3), 1):
        permutation = np.random.Generator(np.random.PCG64(stream)).permutation(ids)
        for fold, group in enumerate(np.array_split(permutation, 5), 1):
            rows.extend((repeat,fold,int(i)) for i in group)
    return pd.DataFrame(rows, columns=["repeat","fold",ID])


class LinearBaseline:
    """Fold-owned median imputation, indicators, standardization and OLS."""
    @staticmethod
    def augment(values, medians):
        missing = np.isnan(values)
        return np.column_stack((np.where(missing,medians,values),missing.astype(float)))

    def fit(self, x, y):
        self.medians = x.median().fillna(0.).to_numpy(dtype=float)
        augmented = self.augment(x.to_numpy(dtype=float), self.medians)
        self.center = augmented.mean(axis=0)
        self.scale = augmented.std(axis=0)
        self.scale[self.scale == 0] = 1.
        design = self.design(x)
        self.coef = np.linalg.lstsq(design, y.to_numpy(), rcond=None)[0]
        return self

    def design(self, x):
        z = (self.augment(x.to_numpy(dtype=float),self.medians)-self.center)/self.scale
        return np.column_stack((np.ones(len(z)),z))

    def predict(self, x):
        return self.design(x) @ self.coef

    def parameters(self):
        return {key:value.tolist() for key,value in vars(self).items()}


def prediction_rows(evaluation, task, model, repeat, fold, predicted):
    frame = evaluation[KEYS].copy()
    frame["task"] = task
    frame["model"] = model
    frame["repeat"] = repeat
    frame["fold"] = fold
    frame["exact28"] = evaluation.actual_horizon_days.eq(28)
    frame["observed"] = evaluation[TASKS[task]]
    frame["predicted"] = predicted
    return frame


def cross_validate(table, assignments):
    predictions, logs = [], []
    for (repeat,fold), group in assignments.groupby(["repeat","fold"]):
        is_eval = table[ID].isin(group[ID])
        for task, target in TASKS.items():
            valid = table[target].notna()
            fit, evaluation = table[valid & ~is_eval], table[valid & is_eval]
            for method in METHODS[task]:
                inputs = INPUTS.get(method, [])
                if inputs:
                    estimator = LinearBaseline().fit(fit[inputs],fit[target])
                    predicted = estimator.predict(evaluation[inputs])
                    parameters = estimator.parameters()
                else:
                    constant = float(fit[target].mean()) if method == "mean" else 0.
                    predicted = np.full(len(evaluation),constant)
                    parameters = {"constant":constant}
                predictions.append(prediction_rows(evaluation,task,method,repeat,fold,predicted))
                logs.append((repeat,fold,task,method,",".join(inputs),len(fit),len(evaluation),
                             " ".join(map(str,sorted(fit[ID].unique()))),
                             " ".join(map(str,sorted(evaluation[ID].unique()))),json.dumps(parameters,sort_keys=True)))
    return pd.concat(predictions,ignore_index=True),pd.DataFrame(logs,columns=[
        "repeat","fold","task","model","predictors","fit_rows","evaluation_rows","fit_patients","evaluation_patients","parameters"])


def ceiling_references(table, assignments):
    ordered = table.sort_values(KEYS)
    grouped = ordered.groupby(ID)
    previous = grouped.motor_UPDRS.shift()
    past_slope = (previous-grouped.motor_UPDRS.shift(2))/(grouped.day.shift()-grouped.day.shift(2))
    result = []
    for task, name, estimate in [("T1","C2",previous),("T2","C1",28*past_slope)]:
        available = ordered[TASKS[task]].notna() & estimate.notna()
        rows = prediction_rows(ordered.loc[available],task,name,0,0,estimate.loc[available])
        result.append(rows.drop(columns=["repeat","fold"]).merge(assignments,on=ID,validate="many_to_many"))
    return pd.concat(result,ignore_index=True)
