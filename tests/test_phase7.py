"""Verify range construction and isolation of each evaluation patient's outcomes."""
import json
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.linear_model import ElasticNet

from phase2.dataset import ID, ROOT
from phase7.ranges import patient_quantile, run_task
from run_phase7 import check_inputs, guard_io


class RangeTests(unittest.TestCase):
    def test_patient_weighting_and_quantile_boundary(self):
        # A pooled percentile is zero here. Equal patient mass puts 50% at ten.
        self.assertEqual(patient_quantile([0]*100+[10],[1]*100+[2]),10)
        self.assertEqual(patient_quantile(range(1,11),[3]*10),9)
        self.assertEqual(patient_quantile([0,0,2,3],[1,1,2,2],1,2),0)

    def test_nested_calibration_isolated_from_evaluation_outcomes(self):
        ids = np.repeat(range(5),6)
        time = np.tile(np.arange(6),5)
        x = ids + time * .3
        frame = pd.DataFrame({ID:ids,"day":time,"motor_UPDRS":2*x+time+ids**2,"voice":x.astype(float),
                              "actual_horizon_days":28})
        frame.loc[time==3,"voice"] = np.nan
        bundle = dict(task="T1",features=["voice"],family="elastic_net",
                      estimator=ElasticNet(alpha=.2,l1_ratio=.5,random_state=42))
        daily, inner, fits, prep = run_task(frame,bundle)
        changed = frame.copy()
        changed.loc[changed[ID]==1,"motor_UPDRS"] += 400
        other, other_inner, _, other_prep = run_task(changed,bundle)
        held = daily[ID].eq(1)
        cols = ["prediction","radius","lower","upper"]
        pd.testing.assert_frame_equal(daily.loc[held,cols],other.loc[held,cols])
        pd.testing.assert_frame_equal(inner[inner.outer_patient==1],other_inner[other_inner.outer_patient==1])
        for fit in fits.itertuples():
            excluded = set(json.loads(fit.excluded_ids))
            self.assertTrue(excluded.isdisjoint(json.loads(fit.fit_ids)))
            if 1 in excluded:
                self.assertEqual(prep[fit.fit_id],other_prep[fit.fit_id])
        self.assertTrue(np.all(other.loc[held,"abs_error"]>300))
        self.assertFalse(hasattr(bundle["estimator"],"coef_"))

    def test_output_membership_and_nested_error_assignment(self):
        folder = ROOT/"reports/phase_07"
        fits = pd.read_csv(folder/"fits.csv",skiprows=1).set_index("fit_id")
        outer = pd.read_csv(folder/"daily_errors.csv",skiprows=1)
        inner = pd.read_csv(folder/"calibration_errors.csv",skiprows=1)
        for key,g in inner.groupby("fit_id"):
            excluded = set(json.loads(fits.at[key,"excluded_ids"]))
            self.assertTrue((g[ID]!=g.outer_patient).all())
            self.assertEqual(excluded,set(g[ID]))
            self.assertEqual(excluded,set(g.outer_patient))
            self.assertTrue(excluded.isdisjoint(json.loads(fits.at[key,"fit_ids"])))
        for (task,patient),g in outer.groupby(["task",ID]):
            a = inner[(inner.task==task)&(inner.outer_patient==patient)].copy()
            # Independent calculation of the weighted empirical CDF.
            a["mass"] = 1/a.groupby(ID).day.transform("size")/a[ID].nunique()
            a = a.sort_values("abs_error")
            radius = a.loc[a.mass.cumsum().ge(.9-1e-12),"abs_error"].iloc[0]
            np.testing.assert_allclose(g.radius,radius)
            np.testing.assert_allclose(g.abs_error,(g.prediction-g.observed).abs())
            np.testing.assert_array_equal(g.covered,g.abs_error.le(g.radius))

    def test_lock(self):
        # Synthetic state only. Exercise the early refusal without enabling the unlock.
        with patch.dict("os.environ",{"PHASE8_UNLOCK":"0"}):
            with self.assertRaises(PermissionError):
                check_inputs()
        for name in ("test.csv","validation.csv","parkinsons_updrs.data"):
            with self.assertRaises(PermissionError):
                guard_io("open",(name,))
