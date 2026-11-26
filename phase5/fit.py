"""Build the registered training fits and return a full run ledger."""
import json
import numpy as np
import pandas as pd
from joblib import Parallel, delayed, parallel_config
from phase2.dataset import ID, ROOT
from phase3.artifacts import digest
from phase4.baselines import TASKS, feature_sets, folds
from phase4.data import load_table, load_registry
from .models import GRID, estimator, parameters, transform
from .nested import PRIMARY, ablations, experiment


def phase4_file(name):
    folder = ROOT/"reports/phase_04"
    path = folder/name
    ledger = json.loads((folder/"artifacts.json").read_text())
    if digest(path)!=ledger["files"]["reports/phase_04/"+name]["sha256"]:
        raise ValueError(f"Phase 4 checksum mismatch: {name}")
    return path


def fit_all(jobs=4):
    table, registry = load_table("train"),load_registry()
    frozen = json.loads(phase4_file("feature_sets.json").read_text())
    sets = feature_sets(registry)
    assert all(sets[k]==frozen[k] for k in sets)
    inputs = ablations(sets,registry)
    assignment = pd.read_csv(phase4_file("folds.csv"),skiprows=1)
    pd.testing.assert_frame_equal(assignment,folds(table[ID]))
    tasks = [(ids[ID].tolist(),task,name,columns,r,f) for (r,f),ids in assignment.groupby(["repeat","fold"])
             for task in TASKS for name,columns in inputs.items()]
    with parallel_config(backend="loky",inner_max_num_threads=1):
        results = Parallel(n_jobs=jobs,batch_size=1)(delayed(experiment)(table,*args) for args in tasks)
    results.append(experiment(table,[],"T2",PRIMARY,inputs[PRIMARY],0,0,final=True))
    predictions, logs, preps, selections = [],[],{},[]
    for oof,log,prep,selection in results:
        predictions.extend(oof)
        logs.extend(log)
        preps.update(prep)
        selections.extend(selection)
    i = next(r["config"] for r in results[-1][-1] if r["selected"])
    family,opts = GRID[i]
    bundles = {}
    for task,target in TASKS.items():
        fit = table[table[target].notna()]
        x = fit[inputs[PRIMARY]].to_numpy(float)
        prep = parameters(x)
        model = estimator(i).fit(transform(x,prep,family),fit[target].to_numpy())
        key = f"{task}/{PRIMARY}/0/0/refit"
        bundles[task]=dict(task=task,config=i,family=family,options=opts,features=inputs[PRIMARY],
                           preprocessing=prep,estimator=model)
        preps[key]=dict(columns=PRIMARY,fit_ids=sorted(map(int,fit[ID].unique())),eval_ids=[],
                        **{n:v.tolist() for n,v in prep.items()})
        logs.append(dict(task=task,features=PRIMARY,repeat=0,fold=0,stage="refit",prep_key=key,config=i,
                         family=family,options=json.dumps(opts,sort_keys=True),fit_rows=len(x),evaluation_rows=0,
                         inner_sae=None,warnings=""))
    return inputs,pd.concat(predictions,ignore_index=True),pd.DataFrame(logs),preps,pd.DataFrame(selections),bundles
