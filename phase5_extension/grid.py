"""Exactly twenty prespecified configurations per family, including the initial pair."""
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge, ElasticNet
from lightgbm import LGBMRegressor
from phase2.dataset import SEED
from phase5.models import GRID as ORIGINAL

GRID = [(f,dict(p)) for f,p in ORIGINAL[:2]]
GRID += [("ridge",dict(alpha=float(a))) for a in np.logspace(-2,6,18)]
GRID += [("elastic_net",dict(alpha=a,l1_ratio=l)) for a in [.01,.03,.1,.3,1.] for l in [.05,.2,.5,.9]]
GRID += [(f,dict(p)) for f,p in ORIGINAL[4:6]]
GRID += [("random_forest",dict(min_samples_leaf=leaf,max_features=frac,criterion=loss))
         for leaf in [2,8,24] for frac in [.3,1.] for loss in ["squared_error","absolute_error"]][:18]
# Twelve above plus six additional strong/weak smoothing settings.
GRID += [("random_forest",dict(min_samples_leaf=leaf,max_features="sqrt",criterion=loss))
         for leaf in [1,10,30] for loss in ["squared_error","absolute_error"]]
GRID += [(f,dict(p)) for f,p in ORIGINAL[6:]]
GRID += [("lightgbm",dict(num_leaves=leaf,n_estimators=n,objective=loss))
         for leaf in [3,7,15] for n in [48,150,300] for loss in ["regression","regression_l1"]]


def factory(index):
    family,params=GRID[index]
    if family=="ridge":
        return Ridge(solver="cholesky",**params)
    if family=="elastic_net":
        return ElasticNet(selection="cyclic",tol=.0001,max_iter=20000,random_state=SEED,**params)
    if family=="random_forest":
        settings=dict(n_estimators=48,max_features="sqrt",bootstrap=True,n_jobs=1,random_state=SEED)
        settings.update(params)
        return RandomForestRegressor(**settings)
    settings=dict(n_estimators=48,learning_rate=.05,min_child_samples=15,deterministic=True,
                  force_col_wise=True,n_jobs=1,random_state=SEED,verbosity=-1)
    settings.update(params)
    return LGBMRegressor(**settings)
