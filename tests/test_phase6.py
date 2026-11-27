"""Independent checks of the Phase 6 estimands and release checks."""
from pathlib import Path
import json
import unittest

import numpy as np
import pandas as pd

from phase2.dataset import ROOT, SEED
from phase3.artifacts import digest
from phase6.statistics import components, patient_test, DRAWS, MIN_PAIRS
from run_phase6 import audit_data_io


class Phase6Tests(unittest.TestCase):
    def test_icc_unequal_and_duplicate_clusters(self):
        # Clusters [0,2] and [3,4,5]. MSB=10.8, MSW=4/3 and n0=2.4.
        n, means, ss = np.array([2,3]), np.array([1.,4.]), np.array([2.,2.])
        raw, within, icc = components(n,means,ss)
        between = (10.8-4/3)/2.4
        np.testing.assert_allclose([raw,within,icc],[between,4/3,between/(between+4/3)])
        draws = np.array([[0,0],[0,1]])
        raw, within, icc = components(n[draws],means[draws],ss[draws])
        np.testing.assert_allclose([raw[0],within[0],icc[0]],[-1,2,0])

    def test_shift_matches_explicit_roll_and_separate_time_trends(self):
        time = np.arange(12.)**1.4
        a = np.sin(time)
        b = np.cos(time)
        frame = pd.DataFrame(dict(days_since_recruitment=time, HNR=a+time,
                                  motor_UPDRS=10-3*time+b, HNR__slope_28d=a, change_motor_UPDRS=b))
        for task in ("T1","T2"):
            x,y = a,b
            if task=="T1":
                design = np.column_stack((np.ones(len(time)),time))
                x,y = [v-design@np.linalg.lstsq(design,v,rcond=None)[0] for v in (a,b)]
            row, shifted = patient_test(frame,task,"HNR",8)
            expected = [np.corrcoef(x,np.roll(y,i))[0,1] for i in range(len(x))]
            offsets = np.random.default_rng([SEED,int(task[1:]),8,len(x)]).integers(len(x),size=DRAWS)
            np.testing.assert_allclose(shifted, np.asarray(expected)[offsets], atol=1e-13)
            self.assertAlmostEqual(row["r"], expected[0])
        flat = frame.assign(motor_UPDRS=1+time)
        self.assertEqual(patient_test(flat,"T1","HNR",8)[0]["reason"],"constant_outcome")
        self.assertEqual(patient_test(frame.iloc[:MIN_PAIRS-1],"T2","HNR",8)[0]["reason"],"too_few_pairs")

    def test_published_bh_and_pointwise_intervals(self):
        folder = ROOT/"reports/phase_06"
        effects = pd.read_csv(folder/"associations.csv",skiprows=1)
        details = pd.read_csv(folder/"patient_correlations.csv",skiprows=1)
        self.assertEqual(len(effects),32)
        ordered = effects.sort_values("p_shift")
        ratios = ordered.p_shift.to_numpy()*len(ordered)/np.arange(1,len(ordered)+1)
        np.testing.assert_allclose(np.minimum.accumulate(ratios[::-1])[::-1].clip(max=1),ordered.q_bh)
        np.testing.assert_allclose(effects.p_shift,(1+effects.null_extreme)/(1+DRAWS))
        for row in effects.itertuples():
            selected=details[(details.task==row.task)&(details.feature==row.feature)&(details.reason=="eligible")]
            self.assertEqual(len(selected),row.eligible)
            self.assertAlmostEqual(selected.r.mean(),row.mean_r)
            self.assertTrue(selected.pairs.ge(MIN_PAIRS).all())
        icc = pd.read_csv(folder/"icc.csv",skiprows=1)
        self.assertTrue(icc.finite_draws.eq(DRAWS).all())
        np.testing.assert_allclose(icc.within_lo+icc.icc_hi,1)
        np.testing.assert_allclose(icc.within_hi+icc.icc_lo,1)

    def test_explanations_and_integrity(self):
        folder = ROOT/"reports/phase_06"
        tbl = pd.read_csv(folder/"T1_local_shap.csv",skiprows=1)
        contributions = tbl.drop(columns=["subject#","day","base","prediction"])
        np.testing.assert_allclose(tbl.base+contributions.sum(axis=1),tbl.prediction,atol=1e-11,rtol=0)
        for file, checksum in json.loads((folder/"artifacts.json").read_text())["files"].items():
            self.assertEqual(digest(ROOT/file),checksum,file)
        for blocked in ("test.csv","validation.csv","parkinsons_updrs.data"):
            with self.assertRaises(PermissionError):
                audit_data_io("open",(str(Path("anywhere")/blocked),))
