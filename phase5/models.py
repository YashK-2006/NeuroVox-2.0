"""Fold-local preprocessing and the preregistered candidate estimators."""
import numpy as np
from lightgbm import LGBMRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import ElasticNet, Ridge

from phase2.dataset import SEED

GRID = [
    ("ridge", {"alpha":10.}), ("ridge", {"alpha":1000.}),
    ("elastic_net", {"alpha":.1,"l1_ratio":.5}), ("elastic_net", {"alpha":1.,"l1_ratio":.5}),
    ("random_forest", {"min_samples_leaf":5}), ("random_forest", {"min_samples_leaf":20}),
    ("lightgbm", {"num_leaves":3}), ("lightgbm", {"num_leaves":7}),
]
FAMILIES = list(dict.fromkeys(family for family,_ in GRID))


def parameters(x):
    """Fit-fold medians and pooled scale of augmented linear design."""
    valid = np.isfinite(x).any(axis=0)
    medians = np.zeros(x.shape[1])
    medians[valid] = np.nanmedian(x[:,valid],axis=0)
    z = augment(x,medians)
    scale = z.std(axis=0)
    scale[scale == 0] = 1
    return dict(medians=medians,center=z.mean(axis=0),scale=scale)


def augment(x,medians):
    missing = np.isnan(x)
    return np.column_stack([np.where(missing,medians,x),missing])


def transform(x,prep,family):
    if family == "lightgbm":
        return x
    z = augment(x,prep["medians"])
    if family == "random_forest":
        return z
    return (z-prep["center"])/prep["scale"]


def estimator(index):
    family, options = GRID[index]
    if family == "ridge":
        return Ridge(solver="cholesky",**options)
    if family == "elastic_net":
        return ElasticNet(selection="cyclic",max_iter=20000,tol=.0001,random_state=SEED,**options)
    if family == "random_forest":
        return RandomForestRegressor(n_estimators=48,max_features="sqrt",bootstrap=True,n_jobs=1,random_state=SEED,**options)
    return LGBMRegressor(n_estimators=48,learning_rate=.05,min_child_samples=15,deterministic=True,
                         force_col_wise=True,n_jobs=1,random_state=SEED,verbosity=-1,**options)


def predict(model, design):
    if isinstance(model,LGBMRegressor):
        return model.booster_.predict(design,num_threads=1)
    return model.predict(design)


def predict_frozen(bundle, patient_days):
    """Score supplied rows with the training fit's exact feature order and transformations."""
    x = patient_days.loc[:,bundle["features"]].to_numpy(dtype=float)
    return predict(bundle["estimator"],transform(x,bundle["preprocessing"],bundle["family"]))
