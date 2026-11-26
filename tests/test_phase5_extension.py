import unittest
from collections import Counter
from unittest.mock import patch
import numpy as np

from phase4.data import load_table
from phase5.models import GRID as ORIGINAL
from phase5_extension.grid import GRID,factory
from phase5_extension.run import outer_run

class ExpandedSearchTests(unittest.TestCase):
    def test_budget_and_original_candidates(self):
        self.assertEqual(Counter(f for f,p in GRID),dict(ridge=20,elastic_net=20,random_forest=20,lightgbm=20))
        for item in ORIGINAL:
            self.assertIn(item,GRID)
        for family in dict(GRID):
            options=[factory(i).get_params() for i,(f,p) in enumerate(GRID) if f==family]
            self.assertEqual(len({str(sorted(p.items())) for p in options}),20)

    def test_outer_outcomes_cannot_select(self):
        table=load_table("train")
        table.attrs["columns"]=["HNR"]
        ids=sorted(table["subject#"].unique())[:5]
        # Exercise the production engine with one actual configuration per family.
        small=[GRID[i] for i in [0,20,40,60]]
        changed=table.copy()
        valid=changed["subject#"].isin(ids) & changed.change_motor_UPDRS.notna()
        changed.loc[valid,"change_motor_UPDRS"]+=999.
        def build(index):
            original=[0,20,40,60][index]
            return factory(original)
        with patch("phase5_extension.run.GRID",small),patch("phase5_extension.run.factory",build):
            a=outer_run(table,ids,"T2",1,1)
            b=outer_run(changed,ids,"T2",1,1)
        self.assertEqual(a[1:],b[1:])
        np.testing.assert_array_equal(a[0].predicted,b[0].predicted)
