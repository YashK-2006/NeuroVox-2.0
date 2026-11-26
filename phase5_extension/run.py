"""Exploratory expanded nested search, using only the guarded training loader."""
import json
import warnings
import numpy as np
import pandas as pd

from phase2.dataset import ID
from phase4.baselines import TASKS, prediction_rows
from phase5.models import parameters, transform, predict, FAMILIES
from phase5.nested import partitions, choose, PRIMARY
from .grid import GRID, factory


def outer_run(table, evaluation_ids, task, repeat, fold):
    target=TASKS[task]
    eligible=table[table[target].notna()]
    fit=eligible[~eligible[ID].isin(evaluation_ids)]
    evaluation=eligible[eligible[ID].isin(evaluation_ids)]
    columns=table.attrs["columns"]
    x=fit[columns].to_numpy(float)
    y=fit[target].to_numpy()
    patient=fit[ID].to_numpy()
    losses=np.zeros(len(GRID))
    logs=[]
    prep_log={}
    def train(indices, xtrain, ytrain, xtest, train_ids, test_ids, stage, truth=None):
        assert set(train_ids).isdisjoint(test_ids)
        prep=parameters(xtrain)
        key=f"{task}/{repeat}/{fold}/{stage}"
        prep_log[key]=dict(fit_ids=sorted(set(map(int,train_ids))),evaluation_ids=sorted(set(map(int,test_ids))),
                           **{k:v.tolist() for k,v in prep.items()})
        predictions={}
        for i in indices:
            family,params=GRID[i]
            model=factory(i)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                model.fit(transform(xtrain,prep,family),ytrain)
            predicted=predict(model,transform(xtest,prep,family))
            assert np.isfinite(predicted).all()
            loss=None if truth is None else float(np.abs(truth-predicted).sum())
            if loss is not None: losses[i]+=loss
            logs.append(dict(task=task,repeat=repeat,fold=fold,stage=stage,config=i,family=family,
                             parameters=json.dumps(params,sort_keys=True),preprocessing=key,fit_rows=len(ytrain),
                             evaluation_rows=len(predicted),inner_absolute_error_sum=loss,
                             warnings=" | ".join(sorted({str(w.message) for w in caught}))))
            predictions[i]=predicted
        return predictions
    for k,ids in enumerate(partitions(patient,repeat,fold),1):
        mask=np.isin(patient,ids)
        train(range(len(GRID)),x[~mask],y[~mask],x[mask],patient[~mask],patient[mask],f"inner{k}",y[mask])
    losses/=len(fit)
    winners={PRIMARY:choose(losses,range(len(GRID)))}
    winners.update({"REDUCED_"+f:choose(losses,[i for i,(family,_) in enumerate(GRID) if family==f]) for f in FAMILIES})
    forecasts=train(sorted(set(winners.values())),x,y,evaluation[columns].to_numpy(float),patient,evaluation[ID],"outer")
    rows=[prediction_rows(evaluation,task,name,repeat,fold,forecasts[i]).assign(config=i) for name,i in winners.items()]
    selection=[dict(task=task,repeat=repeat,fold=fold,config=i,inner_mae=v,selected=i==winners[PRIMARY])
               for i,v in enumerate(losses)]
    return pd.concat(rows),logs,prep_log,selection
