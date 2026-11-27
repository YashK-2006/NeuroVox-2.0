"""Pre-freeze regression checks using only fixture and training records."""
import json
import os
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from phase2.dataset import ID, ROOT
from phase8.evaluation import baseline_predict, fit_baselines, rule, summarize
from run_phase8 import ReadGuard, STATE, require_locked


class FinalEvaluationTests(unittest.TestCase):
    def test_registered_rule(self):
        self.assertTrue(rule(2.,-.1,-.0001)[1])
        self.assertFalse(rule(2.,-.099,-.0001)[1])
        self.assertFalse(rule(2.,-.1,0.)[1])
        self.assertFalse(rule(0.,-.1,-.01)[1])

    def test_unlocked_environment_is_refused_and_ordinary_reads_locked(self):
        require_locked()
        guard=ReadGuard()
        for filename in ("test.csv","validation.csv","parkinsons_updrs.data"):
            with self.assertRaises(PermissionError):
                guard.hook("open",(filename,))
        self.assertEqual(guard.reads,[])
        with patch.dict(os.environ,{"PHASE8_UNLOCK":"disabled"}):
            with self.assertRaises(PermissionError):
                require_locked()

    def test_training_only_baselines(self):
        frame=pd.DataFrame({ID:[2,3,3,4], "age":[40,50,50,60], "sex":[0,1,1,1],
                            "days_since_recruitment":[0.,1.,2.,3.],"motor_UPDRS":[7.,9.,11.,13.],
                            "change_motor_UPDRS":[1.,4.,7.,np.nan]})
        state=fit_baselines(frame)
        np.testing.assert_allclose(baseline_predict(state["T2/time"],frame),[1,4,7,10])
        np.testing.assert_array_equal(baseline_predict(state["T1/mean"],frame),[10]*4)
        self.assertEqual(state["T2/time"]["fit_days"],3)

    def test_patient_weighting_and_paired_ci(self):
        # Patient 1 has three covered days. Patient 2 has one uncovered day.
        data=[]
        for partition,ids in (("test",(1,2)),("validation",(3,4))):
            for task in ("T1","T2"):
                for pid,n,target in ((ids[0],3,.5),(ids[1],1,2.)):
                    for day in range(n):
                        for model,p in (("frozen",0.),("time" if task=="T2" else "mean",1.)):
                            data.append(dict(partition=partition,task=task,model=model,observed=target,
                                             predicted=p,abs_error=abs(target-p),signed_error=p-target,
                                             actual_horizon_days=28 if day==0 else 27,day=day,
                                             lower=-1.,upper=1.,**{ID:pid}))
        res=summarize(pd.DataFrame(data),{"T1":1., "T2":1.})
        comp=res["paired_comparisons"].query("partition=='test' and subset=='all' and task=='T2'").iloc[0]
        self.assertAlmostEqual(comp.mae_difference,.25)
        self.assertAlmostEqual(comp.ci_low,0.)
        self.assertAlmostEqual(comp.ci_high,1.)
        ci=res["intervals"].query("partition=='test' and subset=='all' and task=='T2'").iloc[0]
        self.assertEqual(ci.patient_macro_coverage,.5)
        self.assertEqual(ci.covered_days,3)
        self.assertEqual(ci.fraction_including_zero,1.)
        m=res["metrics"].query("model=='frozen'")
        self.assertTrue(m.spearman.isna().all())
        self.assertTrue(m.spearman_finite.eq(0).all())

    def test_persisted_radii_roundtrip(self):
        state=json.loads((ROOT/STATE).read_text())
        src=pd.read_csv(ROOT/"reports/phase_07/summary.csv",skiprows=1,dtype=str)
        for row in src[src.subset=="all"].itertuples():
            self.assertEqual(float(row.all_training_reference_radius),state["radii"][row.task])
