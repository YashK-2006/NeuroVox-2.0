"""Exact interventional SHAP and grouped raw-input permutation for frozen linear fits."""
from itertools import combinations
import json

import numpy as np
import pandas as pd
from sklearn.base import clone

from phase2.dataset import ID, SEED
from phase4.baselines import TASKS, KEYS
from phase5.models import parameters, transform, predict_frozen

PERMUTATIONS = 100


def linear_shap(model, design, background):
    center = background.mean(axis=0)
    base = float(model.intercept_ + center @ model.coef_)
    phi = (design - center) * model.coef_
    values, indicators = np.hsplit(phi, 2)
    combined = values + indicators
    np.testing.assert_allclose(base + combined.sum(axis=1), model.predict(design), atol=1e-11, rtol=0)
    return base, combined


def stability(bundle, data, folds):
    x = data[bundle["features"]].to_numpy(float)
    y = data[TASKS[bundle["task"]]].to_numpy()
    rows, fit_log, comparisons = [], [], []
    for (repeat, fold), group in folds.groupby(["repeat", "fold"]):
        held = data[ID].isin(group[ID]).to_numpy()
        prep = parameters(x[~held])
        background = transform(x[~held], prep, bundle["family"])
        model = clone(bundle["estimator"]).fit(background, y[~held])
        _, phi = linear_shap(model, transform(x[held], prep, bundle["family"]), background)
        importance = pd.Series(abs(phi).mean(axis=0), index=bundle["features"], name="mean_abs_shap")
        rank = importance.rank(ascending=False, method="average").rename("rank")
        rows.append(pd.concat([importance, rank], axis=1).rename_axis("feature").reset_index()
                    .assign(repeat=repeat, fold=fold))
        fit_log.append(dict(task=bundle["task"], repeat=repeat, fold=fold, family=bundle["family"],
                            config=json.dumps(bundle["options"], sort_keys=True), fit_rows=(~held).sum(),
                            eval_rows=held.sum(), fit_patients=json.dumps(sorted(set(data.loc[~held, ID]))),
                            eval_patients=json.dumps(sorted(set(data.loc[held, ID]))),
                            iterations=model.n_iter_, nonzero_coefficients=np.count_nonzero(model.coef_)))
    ranks = pd.concat(rows, ignore_index=True)
    wide = ranks.pivot(index="feature", columns=["repeat","fold"], values="rank")
    for a, b in combinations(wide.columns, 2):
        # Pearson of average ranks is Spearman; constant rank vectors have undefined agreement.
        rho = wide[a].corr(wide[b]) if min(wide[a].nunique(), wide[b].nunique()) > 1 else np.nan
        comparisons.append(dict(repeat_a=a[0], fold_a=a[1], repeat_b=b[0], fold_b=b[1], spearman=rho))
    return ranks, pd.DataFrame(comparisons), pd.DataFrame(fit_log)


def explain(bundle, table, registry, folds):
    names = bundle["features"]
    data = table.loc[table[TASKS[bundle["task"]]].notna()]
    x = data[names].to_numpy(float)
    y = data[TASKS[bundle["task"]]].to_numpy()
    design = transform(x, bundle["preprocessing"], bundle["family"])
    model = bundle["estimator"]
    base, phi = linear_shap(model, design, design)
    predictions = predict_frozen(bundle, data)
    local = pd.concat([data[KEYS].reset_index(drop=True).assign(base=base, prediction=predictions),
                       pd.DataFrame(phi, columns=names)], axis=1)
    groups = registry.set_index("name").loc[names, "group"]
    global_shap = pd.DataFrame(dict(feature=names, group=groups.to_numpy(), mean_abs_shap=abs(phi).mean(axis=0)))
    global_shap = global_shap.sort_values("mean_abs_shap", ascending=False, kind="stable")
    base_mae = abs(y-predictions).mean()
    perm_rows = []
    rng = np.random.default_rng(SEED)
    donors = [rng.permutation(len(x)) for _ in range(PERMUTATIONS)]
    for group in groups.unique():
        cols = groups.eq(group).to_numpy()
        shuffled = x.copy()
        for index, donor in enumerate(donors, 1):
            shuffled[:, cols] = x[donor][:, cols]
            p = model.predict(transform(shuffled, bundle["preprocessing"], bundle["family"]))
            perm_rows.append(dict(group=group, draw=index, base_mae=base_mae,
                                  delta_mae=abs(p-y).mean()-base_mae))
    perm = pd.DataFrame(perm_rows)
    perm_summary = perm.groupby("group").delta_mae.agg(
        mean="mean", sd="std", p025=lambda v:v.quantile(.025), p975=lambda v:v.quantile(.975)).reset_index()
    ranks, agreement, fit_log = stability(bundle, data, folds)
    return dict(local_shap=local, global_shap=global_shap, group_permutations=perm,
                group_importance=perm_summary, fold_ranks=ranks, rank_agreement=agreement, fit_log=fit_log)


def model_checks(bundles, table):
    rows = []
    for task, bundle in bundles.items():
        preds = predict_frozen(bundle, table)
        unique = np.unique(preds)
        if not np.isfinite(preds).all():
            raise ValueError("Nonfinite frozen predictions")
        # Shift first to avoid roundoff-induced variance for a constant array.
        variance = (preds-preds[0]).var()
        rows.append(dict(task=task, training_days=len(preds), unique_predictions=len(unique),
                         minimum=unique[0], maximum=unique[-1], population_variance=variance,
                         nonzero_coefficients=np.count_nonzero(bundle["estimator"].coef_)))
    checks = pd.DataFrame(rows)
    t2 = checks.set_index("task").loc["T2"]
    if t2.unique_predictions != 1 or t2.nonzero_coefficients != 0 or t2.population_variance != 0:
        raise ValueError("T2 disagrees with its frozen Phase 5 constant-fit receipt")
    return checks
