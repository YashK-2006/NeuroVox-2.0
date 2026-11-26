"""Leakage, matching, partition and history checks run by the Phase 3 entry point."""
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from phase2.dataset import FEATURES, ID, PARTS, SEED
from .config import CONFIG
from .anchors import candidates
from .patient_days import KEYS, build_partition, build_targets, eligible_at_boundary, history


def check_matches(scores, targets):
    for subject, values in scores.groupby(level=ID):
        lookup = values.droplevel(ID).to_dict()
        for day, value in lookup.items():
            row = targets.loc[(subject, day)]
            assert row.motor_UPDRS == value
            eligible = [s for s in lookup if 24 <= s-day <= 32]
            if eligible:
                s = min(eligible, key=lambda d: (abs(d-day-28), d))
                assert row.match_status == "matched" and row.follow_up_day == s
                assert row.actual_horizon_days == s-day and row.future_motor_UPDRS == lookup[s]
                assert row.change_motor_UPDRS == lookup[s]-value
            else:
                assert row.match_status == ("insufficient_followup" if max(lookup)-day < 24 else "sampling_gap")
                assert row[["follow_up_day", "actual_horizon_days", "future_motor_UPDRS", "change_motor_UPDRS"]].isna().all()


def synthetic():
    events = [(1,-5,4), (1,22,2), (1,24,7), (2,0,6), (2,24,9), (3,0,2), (3,32,3),
              (4,0,2), (4,23,1), (4,33,5)]
    scores = pd.Series([v for _, _, v in events], index=pd.MultiIndex.from_tuples(
        [(i, d) for i, d, _ in events], names=KEYS))
    targets = build_targets(scores)
    check_matches(scores, targets)
    assert targets.loc[(1,-5), "follow_up_day"] == 22
    assert not eligible_at_boundary(targets, 21, "progression").loc[(1,-5)]
    assert eligible_at_boundary(targets, 22, "progression").loc[(1,-5)]
    days = [0, 3, 7, 28, 61]
    idx = pd.MultiIndex.from_product([[1], days], names=KEYS)
    data = pd.DataFrame(np.tile(np.array([100., 6., 14., 56., 122.])[:,None], (1,len(FEATURES))), index=idx, columns=FEATURES)
    f = history(data)
    assert f.loc[(1,3), ["HNR__baseline_delta","HNR__slope_28d"]].isna().all()
    assert f.loc[(1,7), "HNR__baseline_delta"] == 0 and f.loc[(1,28), "HNR__baseline_delta"] == 42
    assert f.loc[(1,7), "observed_days_7d"] == 2 and f.loc[(1,28), "observed_days_28d"] == 3
    assert np.isclose(f.loc[(1,28), "HNR__slope_28d"], 2)
    assert np.isnan(f.loc[(1,61), "HNR__slope_28d"])

    visit_days = np.array([0, 49, 88, 95, 131, 178])
    curve = pd.DataFrame({"days_since_recruitment":visit_days,
                          "motor_UPDRS":np.minimum(visit_days, 90)*.1},
                         index=pd.MultiIndex.from_product([[1],visit_days],names=KEYS))
    bends = candidates(curve)
    assert bends.index.tolist() == [(1,0),(1,88),(1,178)]
    assert bends.loc[(1,88),"last_vertex_day"] == 95
    assert candidates(curve.assign(motor_UPDRS=3.)).index.tolist() == [(1,0),(1,178)]


def assert_same_bits(left, right):
    a = left.to_numpy(dtype=np.float64)
    b = right.to_numpy(dtype=np.float64)
    assert a.tobytes() == b.tobytes(), "At least one registered feature changed"


def verify(raw, manifest, tables, registered, phase2_counts, train_daily):
    synthetic()
    rng = np.random.default_rng(SEED)
    predictors = registered.name.tolist()
    assignment = raw[ID].map(manifest)
    assert set(raw[ID]) == set(manifest.index) and assignment.notna().all()
    assert manifest.index.is_unique and set(manifest.unique()) == set(PARTS)
    seen = set()
    for part, table in tables.items():
        records = raw[assignment.eq(part)]
        ids = set(table.index.get_level_values(ID))
        assert ids == set(manifest.index[manifest.eq(part)]) and ids.isdisjoint(seen)
        seen.update(ids)
        assert table.index.is_unique and len(table) == records.groupby([ID, np.floor(records.test_time)]).ngroups
        assert len(ids) == phase2_counts.loc[part, "patients"]
        assert table.n_takes.sum() == len(records) == phase2_counts.loc[part, "recordings"]
        assert table.columns.is_unique and registered.name.is_unique and set(predictors) <= set(table)
        assert set(table.columns).isdisjoint(["total_UPDRS"])
        assert table[registered.loc[registered.group.eq("clinical_history"), "name"]].isna().all().all()
    assert seen == set(manifest.index)
    train = tables["train"]
    pd.testing.assert_series_equal(train.n_takes, train_daily.set_index(KEYS).recordings, check_names=False)
    check_matches(raw[assignment.eq("train")].groupby([ID, np.floor(raw.test_time).astype(int).rename("day")]).motor_UPDRS.median(), train)
    tested = 0
    for subject, records in raw[assignment.eq("train")].groupby(ID):
        days = np.floor(records.test_time).astype(int)
        daily = train.loc[subject]
        choices = daily.index[1:-1]
        for t in rng.choice(choices, size=CONFIG["random_cutoffs_per_training_patient"], replace=False):
            ref = daily.loc[t, predictors]
            candidate_days = daily.index[daily.is_candidate_anchor_day]
            for mask, columns in [(days > t, FEATURES + ["motor_UPDRS","total_UPDRS"]),
                                  ((days < t) & ~days.isin(candidate_days), ["motor_UPDRS","total_UPDRS"]),
                                  (days < t, ["motor_UPDRS","total_UPDRS"])]:
                changed = records.copy()
                changed.loc[mask, columns] = rng.normal(1e6, 1e4, size=(mask.sum(), len(columns)))
                rebuilt, _ = build_partition(changed)
                assert_same_bits(ref, rebuilt.loc[(subject,t),predictors])
            tested += 1
    with TemporaryDirectory() as temp:
        path = Path(temp)/"mutated.csv"
        changed = raw.copy()
        held = assignment.ne("train")
        cols = FEATURES + ["motor_UPDRS", "total_UPDRS"]
        changed.loc[held, cols] = rng.normal(1e6, 1e4, size=(held.sum(),len(cols)))
        changed.to_csv(path, index=False)
        alternate = pd.read_csv(path)
        rebuilt = {part: build_partition(alternate[alternate[ID].map(manifest).eq(part)])[0] for part in PARTS}
        assert rebuilt["train"].to_csv().encode() == train.to_csv().encode()
    return {"synthetic_irregular_matching":"passed", "three_day_baseline_and_windows":"passed",
            "candidate_localization_and_flat_curve":"passed",
            "partition_and_phase2_reconciliation":"passed", "brute_force_training_targets": len(train),
            "random_training_cutoffs_each_perturbation":tested, "future_noise_feature_bytes":"identical",
            "past_non_candidate_label_noise_feature_bytes":"identical", "all_past_label_noise_feature_bytes":"identical",
            "holdout_replacement_train_csv_bytes":"identical"}
