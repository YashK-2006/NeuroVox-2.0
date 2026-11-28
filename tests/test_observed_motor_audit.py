"""Controlled linkage cases. No fixtures enter the scientific report."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd
import soundfile as sf

from longitudinal.audit import TABLES, audit


class MotorAuditTest(unittest.TestCase):
    def test_missing_source_is_unknown(self):
        with TemporaryDirectory() as tmp:
            result = audit(Path(tmp))
        self.assertEqual(len(result["missing_files_or_columns"]), 3)
        self.assertIsNone(result["horizons"][0]["comparable_patients"])
        self.assertIsNone(result["selected_days"])

    def test_observation_timing_treatment_and_unique_people(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            people, voices, exams = [], [], []
            for i in range(50):
                pid = str(i)
                people.append([pid, "PD", "20" if i == 1 else "never"])
                # Encode a distinct, finite software-test waveform.
                sf.write(root / (pid+".wav"), np.linspace(0,.1+i/1000,200), 8000)
                voices.append([pid, "v"+pid, 1 if i==2 else -7, "sustained_a", "real", pid+".wav", "yes"])
                for j,day in enumerate([0,27,29,91,182]):
                    exams.append([pid, f"{pid}-{j}", day, "baseline" if j==0 else "followup",
                        "MDS-UPDRS-III", "v1", "video" if day==91 else "in_person",
                        "clinician", "interpolated" if day==182 else "observed",
                        27 if day==91 else 33, 8+j, "ON" if i==1 and j else "untreated"])
            for name,data in zip(TABLES,[people,voices,exams]):
                pd.DataFrame(data,columns=TABLES[name].split()).to_csv(root/(name+".csv"),index=False)
            pairs=[]
            result=audit(root,pairs)
            json.dumps(result,allow_nan=False)
            h=result["horizons"][0]
            self.assertEqual((h["linked_patients"],h["linked_pairs"]),(49,98))
            self.assertEqual((h["comparable_patients"],h["comparable_pairs"]),(48,96))
            self.assertEqual(len(pairs),48)
            self.assertTrue(all(p["actual_days"]==27 and p["change_points"]==1 for p in pairs))
            self.assertEqual(result["horizons"][1]["linked_pairs"],0)
            self.assertEqual(result["horizons"][2]["linked_pairs"],0)
            self.assertIsNone(result["selected_days"])
            self.assertEqual(result["initiation_timing"]["initiated between examinations"],2)
            # Restore comparability and check that the prespecified horizon activates.
            people[1][-1]="never"
            voices[2][2]=0
            for exam in exams:
                exam[-1]="untreated"
            for name,data in zip(TABLES,[people,voices,exams]):
                pd.DataFrame(data,columns=TABLES[name].split()).to_csv(root/(name+".csv"),index=False)
            self.assertEqual(audit(root)["selected_days"],28)
