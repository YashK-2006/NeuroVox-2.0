"""Fast individual checks. run_phase4.py additionally exercises the complete two-run workflow."""
import unittest

import numpy as np
import pandas as pd

from phase2.dataset import ID
from phase4.baselines import METHODS, cross_validate, folds, ceiling_references
from phase4.checks import loader_checks, metric_checks, preprocessing_checks
from phase4.data import load_table
from phase4.metrics import voice_decision


class Phase4Tests(unittest.TestCase):
    def test_verified_training_load_and_holdout_guard(self):
        loader_checks()
        training = load_table("train")
        self.assertEqual(training[ID].nunique(),25)
        self.assertFalse(training.duplicated([ID,"day"]).any())

    def test_grouped_folds(self):
        ids = np.arange(25)
        a = folds(ids)
        pd.testing.assert_frame_equal(a,folds(ids[::-1]))
        self.assertTrue(a.groupby(["repeat",ID]).size().eq(1).all())
        self.assertTrue(a.groupby(["repeat","fold"]).size().eq(5).all())

    def test_fold_preprocessing_invariance(self):
        frame = load_table("train")
        group = folds(frame[ID]).query("repeat == 1 and fold == 1")
        _, logs = cross_validate(frame,group)
        preprocessing_checks(frame,group,logs)

    def test_metrics_and_paired_bootstrap(self):
        metric_checks()

    def test_ceiling_uses_strictly_earlier_observations(self):
        frame = pd.DataFrame({ID:[1,1,1,1],"day":[0,7,21,28],"motor_UPDRS":[3.,5.,6.,50.],
                              "change_motor_UPDRS":[1.]*4,"actual_horizon_days":[28]*4})
        assignments = pd.DataFrame({ID:[1],"fold":[1],"repeat":[1]})
        ceiling = ceiling_references(frame,assignments).set_index(["model","day"])
        self.assertEqual(ceiling.at[("C1",28),"predicted"],2.)
        self.assertEqual(ceiling.at[("C2",28),"predicted"],6.)
        self.assertTrue(set(ceiling.index.get_level_values("model")).isdisjoint(METHODS["T2"]))

    def test_voice_decision_requires_effect_size_and_paired_evidence(self):
        base = pd.DataFrame({ID:[1,2,3],"day":0,"repeat":1,"fold":[1,2,3],
                             "observed":0.,"predicted":1.,"task":"T2","model":"mean"})
        scores = pd.DataFrame({"task":"T2","subset":"all","model":METHODS["T2"],"mae":[1.,2.,2.,2.]})
        def decide(predictions):
            # Supplied toy forecasts exercise arithmetic only. No voice estimator is fitted.
            rows = base.assign(model="REDUCED_voice_time_static",predicted=predictions)
            return voice_decision(rows,base,scores,"T2")["adds_value"]
        self.assertTrue(decide([.94,.94,.94]))
        self.assertFalse(decide([.96,.96,.96]))
        self.assertFalse(decide([0.,0.,2.]))

if __name__ == "__main__":
    unittest.main()
