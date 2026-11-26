"""Regression checks for patient isolation, uncertainty and baseline eligibility."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd

from phase2.dataset import ID, ROOT
from .baselines import cross_validate, LinearBaseline, METHODS, TASKS
from .data import LEDGER, TABLES, load_table
from .metrics import best_baseline, cluster_draws, distribution, paired_mae, voice_decision


def loader_checks():
    with TemporaryDirectory() as tmp, patch.dict(os.environ,{"PHASE8_UNLOCK":"0"}):
        root = Path(tmp)
        for name in ["test","validation"]:
            try:
                load_table(name,root=root)
            except PermissionError:
                pass
            else:
                raise AssertionError("Locked load reached file I/O")
        with patch.dict(os.environ,{"PHASE8_UNLOCK":"1"}):
            for name in ["test","validation"]:
                try:
                    load_table(name,root=root)
                except FileNotFoundError:
                    pass
                else:
                    raise AssertionError("Expected a missing synthetic ledger")
        (root/LEDGER).parent.mkdir(parents=True)
        (root/LEDGER).write_bytes((ROOT/LEDGER).read_bytes())
        (root/TABLES).mkdir(parents=True)
        (root/TABLES/"train.csv").write_bytes(b"# {}\nsubject#,day\n")
        try:
            load_table("train",root=root)
        except ValueError as e:
            assert "checksum mismatch" in str(e)
        else:
            raise AssertionError("Corrupt input accepted")


def metric_checks():
    toy = pd.DataFrame({ID:[1,1,2],"observed":[0.,2.,4.],"predicted":[0.,0.,2.]})
    draws = cluster_draws(2)
    np.testing.assert_array_equal(draws,cluster_draws(2))
    actual = distribution(toy,np.array([[1,1],[2,1],[0,2]]))
    np.testing.assert_allclose(actual[0],[4/3,np.sqrt(8/3),0.,np.sqrt(3)/2,1.5])
    expanded = toy.iloc[[0,1,0,1,2]]
    corr = np.corrcoef(expanded.observed.rank(),expanded.predicted.rank())[0,1]
    np.testing.assert_allclose(actual[1,3],corr)
    assert np.isnan(actual[2,2]) and np.isnan(actual[2,3])
    assert np.isnan(distribution(toy.assign(predicted=0),np.ones((1,2)))[0,3])
    decimal_constant = toy.assign(observed=[.123456789, .123456789, 11.2])
    assert np.isnan(distribution(decimal_constant, np.array([[2,0]]))[0,2])
    a = toy.assign(day=[0,7,0],repeat=1,fold=[1,1,2])
    b = a.assign(predicted=a.observed)
    result = paired_mae(b,a)
    assert np.isclose(result[0],-4/3) and result[2] < 0 and result == paired_mae(b,a)
    try:
        paired_mae(b.iloc[1:],a)
    except ValueError:
        pass
    else:
        raise AssertionError("Misaligned pairing accepted")


def preprocessing_checks(table, assignments, logs):
    # Perturb both labels and predictors in an evaluation fold through the production fit entry point.
    group = assignments.query("repeat == 1 and fold == 1")
    changed = table.copy()
    mask = changed[ID].isin(group[ID])
    fields = ["days_since_recruitment","age","sex",*TASKS.values()]
    changed.loc[mask,fields] = 1e6
    _, changed_logs = cross_validate(changed,group)
    base = logs.query("repeat == 1 and fold == 1")
    assert changed_logs.parameters.tolist() == base.parameters.tolist()
    x = pd.DataFrame({"a":[0.,2.,np.nan],"b":[np.nan]*3})
    fit = LinearBaseline().fit(x,pd.Series([1.,2.,3.]))
    np.testing.assert_array_equal(fit.medians,[1.,0.])
    before = fit.parameters()
    fitted = fit.predict(pd.DataFrame({"a":[np.nan,1e8],"b":[np.nan,-1e8]}))
    assert np.isfinite(fitted).all() and fit.parameters() == before


def verify(table, assignments, oof, logs, diagnostics, scores):
    loader_checks()
    metric_checks()
    preprocessing_checks(table,assignments,logs)
    assert assignments.groupby(["repeat",ID]).size().eq(1).all()
    assert assignments.groupby(["repeat","fold"]).size().eq(5).all()
    assert len(assignments.groupby(["repeat","fold"])) == 15
    for _,log in logs.iterrows():
        fit = set(log.fit_patients.split())
        evaluation = set(log.evaluation_patients.split())
        assert len(fit)==20 and len(evaluation)==5 and not fit & evaluation
    for (task,model), rows in oof.groupby(["task","model"]):
        assert model in METHODS[task]
        assert len(rows)==3*table[TASKS[task]].notna().sum()
        assert rows.groupby([ID,"day"])["repeat"].nunique().eq(3).all()
    assert set(diagnostics.model) == {"C1","C2"}
    assert set(scores.model).isdisjoint(diagnostics.model)
    # Even a perfect ceiling metric may never qualify as comparator or voice candidate.
    fake = pd.concat([scores,pd.DataFrame([dict(task="T2",model="C1",mae=-1,subset="all")])])
    assert best_baseline(fake,"T2") == best_baseline(scores,"T2")
    try:
        voice_decision(diagnostics[diagnostics.task.eq("T2")],oof,scores,"T2")
    except ValueError:
        pass
    else:
        raise AssertionError("Diagnostic predictions entered the voice decision")
    sorted_table = table.sort_values([ID,"day"])
    for (task,model), group in diagnostics[diagnostics["repeat"].eq(1)].groupby(["task","model"]):
        for _,r in group.iterrows():
            earlier = sorted_table[sorted_table[ID].eq(r[ID]) & sorted_table.day.lt(r.day)]
            last = earlier.iloc[-1]
            if task == "T2":
                prev = earlier.iloc[-2]
                expected = 28*(last.motor_UPDRS-prev.motor_UPDRS)/(last.day-prev.day)
            else:
                expected = last.motor_UPDRS
            assert np.isclose(expected,r.predicted)
    return {"loader_provenance_and_checksum":"passed", "holdout_guard_before_io":"passed",
            "disjoint_patient_splits":15,"evaluation_noise_fit_parameter_invariance":"passed",
            "toy_metrics_and_weighted_tie_ranks":"passed","bootstrap_and_paired_alignment":"passed",
            "separate_diagnostic_eligibility_and_formulas":"passed","run_log_rows":len(logs)}
