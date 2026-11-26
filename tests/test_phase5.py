"""Phase 5 isolation, model selection, allowlist and provenance regression tests."""
import unittest
import numpy as np
import pandas as pd

from phase2.dataset import ID
from phase4.baselines import feature_sets
from phase4.data import load_registry, load_table
from phase5.nested import PRIMARY, ablations, experiment, partitions, choose
from phase5.models import GRID, parameters, transform
from phase5.results import check_registration, sensitivity


class Phase5Tests(unittest.TestCase):
    def test_registration_and_inputs(self):
        check_registration()
        registry=load_registry()
        inputs=ablations(feature_sets(registry),registry)
        allowed=set(registry.loc[registry.group.ne("clinical_history"),"name"])
        for cols in inputs.values():
            self.assertTrue(set(cols)<=allowed)
            self.assertEqual(len(cols),len(set(cols)))
        self.assertTrue(set(inputs["today"])<set(inputs["today_history"]))
        self.assertTrue(set(inputs[PRIMARY]) < set(inputs["FULL"]))
        self.assertFalse(any("DDP" in f or "DDA" in f for f in inputs[PRIMARY]))
        self.assertEqual(len(GRID),8)
        self.assertTrue(sensitivity().rows.eq(0).all())

    def test_inner_patients_and_ties(self):
        ids=np.arange(20)
        a,b=partitions(ids,2,4),partitions(ids[::-1],2,4)
        self.assertEqual(set(np.concatenate(a)),set(ids))
        self.assertEqual(sum(len(k) for k in a),len(ids))
        for first,second in zip(a,b):
            np.testing.assert_array_equal(first,second)
        self.assertEqual(choose([.5,.5,.6],[1,0,2]),0)

    def test_transform(self):
        x=np.array([[1.,np.nan],[3.,np.nan],[np.nan,np.nan]])
        p=parameters(x)
        np.testing.assert_array_equal(p['medians'],[2,0])
        self.assertTrue(np.isnan(transform(x,p,"lightgbm")[0,1]))
        np.testing.assert_array_equal(transform(x,p,"random_forest")[:,2],[0,0,1])
        np.testing.assert_allclose(transform(x,p,"ridge").mean(axis=0),0,atol=1e-15)

    def test_outer_perturbation_does_not_select_models(self):
        table=load_table("train")
        ids=sorted(table[ID].unique())[:5]
        args=(ids,"T2","toy",["HNR"],1,1)
        _,logs,preps,selection=experiment(table,*args)
        changed=table.copy()
        out=table[ID].isin(ids)
        changed.loc[out,"HNR"]+=10000
        changed.loc[out & table.change_motor_UPDRS.notna(),"change_motor_UPDRS"]+=10000
        _,logs2,preps2,selection2=experiment(changed,*args)
        self.assertEqual(preps,preps2)
        self.assertEqual(logs,logs2)
        self.assertEqual(selection,selection2)
