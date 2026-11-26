"""Patient-grouped model selection. Only the caller handles outer outcomes."""
import json
import warnings
import numpy as np
import pandas as pd

from phase2.dataset import ID, SEED
from phase4.baselines import STATIC_TIME, TASKS, prediction_rows
from .models import FAMILIES, GRID, estimator, parameters, predict, transform

PRIMARY = "REDUCED_voice_time_static"


def ablations(frozen, registry):
    reduced = frozen["REDUCED"]
    today = [n for n in reduced if n in set(registry.loc[registry.group.eq("voice_today"),"name"])]
    voice = [n for n in reduced if n not in STATIC_TIME]
    return {PRIMARY:reduced, "FULL":frozen["FULL"], "COMPACT":frozen["COMPACT"], "today":today,
            "today_time":today+["days_since_recruitment"], "today_history":voice,
            "today_history_time":voice+["days_since_recruitment"]}


def partitions(ids,repeat,fold):
    rng = np.random.default_rng(np.random.SeedSequence([SEED,repeat,fold]))
    return np.array_split(rng.permutation(np.unique(ids)),3)


def choose(losses,indices):
    return min(indices,key=lambda i:(losses[i],i))


def experiment(table, groups, task, name, columns, repeat, fold, final=False):
    ycol = TASKS[task]
    eligible = table[table[ycol].notna()]
    eval_mask = eligible[ID].isin(groups)
    fit, outer = eligible[~eval_mask],eligible[eval_mask]
    if final:
        assert len(outer)==0 and name==PRIMARY and task=="T2"
    else:
        assert len(outer) and set(fit[ID]).isdisjoint(outer[ID])
    x, y = fit[columns].to_numpy(float), fit[ycol].to_numpy()
    prefix = f"{task}/{name}/{repeat}/{fold}"
    logs, prep_log, oof = [],{},[]
    losses = np.zeros(len(GRID))
    all_ids = fit[ID].to_numpy()
    splits = partitions(all_ids,repeat,fold)
    assert len(np.unique(np.concatenate(splits))) == sum(map(len,splits)) == len(set(all_ids))

    def fit_stage(x_train, y_train, x_eval, train_ids, eval_ids, stage, indices, inner_y=None):
        prep = parameters(x_train)
        key = f"{prefix}/{stage}"
        prep_log[key] = dict(columns=name,fit_ids=sorted(set(map(int,train_ids))),eval_ids=sorted(set(map(int,eval_ids))),
                             **{n:v.tolist() for n,v in prep.items()})
        outputs = {}
        for i in indices:
            family,options = GRID[i]
            model = estimator(i)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                model.fit(transform(x_train,prep,family),y_train)
            pred = predict(model,transform(x_eval,prep,family))
            if not np.isfinite(pred).all():
                raise ArithmeticError("Non-finite predictions at "+key)
            sae = None if inner_y is None else float(np.abs(inner_y-pred).sum())
            logs.append(dict(task=task,features=name,repeat=repeat,fold=fold,stage=stage,
                             prep_key=key,config=i,family=family,options=json.dumps(options,sort_keys=True),
                             fit_rows=len(y_train),evaluation_rows=len(pred),inner_sae=sae,
                             warnings=" | ".join(sorted({str(w.message) for w in caught}))))
            if sae is not None:
                losses[i] += sae
            outputs[i] = pred
        return outputs

    for k, test_ids in enumerate(splits,1):
        test = np.isin(all_ids,test_ids)
        fit_stage(x[~test],y[~test],x[test],all_ids[~test],all_ids[test],f"inner{k}",range(len(GRID)),y[test])
    losses /= len(y)
    winner = choose(losses,range(len(GRID)))
    if not final:
        selected = {name:winner}
        if name==PRIMARY:
            for family in FAMILIES:
                selected["REDUCED_"+family] = choose(losses,[i for i,(f,_) in enumerate(GRID) if f==family])
        results = fit_stage(x,y,outer[columns].to_numpy(float),all_ids,outer[ID],"outer",sorted(set(selected.values())))
        for label,i in selected.items():
            oof.append(prediction_rows(outer,task,label,repeat,fold,results[i]).assign(config=i))
    selection = [dict(task=task,features=name,repeat=repeat,fold=fold,config=i,inner_mae=float(mae),selected=i==winner)
                 for i,mae in enumerate(losses)]
    return oof,logs,prep_log,selection
