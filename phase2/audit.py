"""Training-only recording, day, and patient summaries for the Phase 2 figures."""
import numpy as np
import pandas as pd

from .dataset import FEATURES, ID, JITTER, REP, REPORT, SHIMMER


def coverage(train):
    if not np.isfinite(train["test_time"]).all():
        raise ValueError("Cannot assign a recording day to a non-finite timestamp")
    train = train.assign(day=np.floor(train.test_time).astype(int))
    groups = train.groupby([ID, "day"], sort=True)
    days = groups.size().rename("recordings").reset_index()
    days["gap_days"] = days.groupby(ID).day.diff()
    patients = days.groupby(ID).agg(recordings=("recordings", "sum"), days=("day", "size"),
                                    first_day=("day", "min"), last_day=("day", "max"),
                                    median_gap=("gap_days", "median"), max_gap=("gap_days", "max"))
    patients["span_days"] = patients.last_day - patients.first_day
    ranked = patients.sort_values(["days", "span_days", ID])
    examples = ranked.index[[0, len(ranked)//2, -1]].tolist()
    patients["example"] = patients.index.isin(examples)
    patients.to_csv(REPORT / "patient_coverage.csv")
    days.to_csv(REPORT / "recording_days.csv", index=False)
    return train, days, patients, examples


def acoustic_summary(train, medians):
    rows, flagged = [], []
    for feature in FEATURES:
        values = train[feature].dropna()
        counts = train.loc[values.index].groupby(ID)[ID].transform("size")
        # Each patient's valid recordings share one unit of empirical probability mass.
        order = values.sort_values(kind="stable").index
        cumulative = (1 / counts.loc[order]).cumsum()
        balanced_median = values.loc[order].iloc[cumulative.searchsorted(cumulative.iloc[-1] / 2)]
        p01, q1, median, q3, p99 = values.quantile([.01, .25, .5, .75, .99])
        iqr = q3 - q1
        outside = values[(values < q1 - 1.5*iqr) | (values > q3 + 1.5*iqr)]
        for idx, value in outside.items():
            flagged.append((idx + 1, int(train.at[idx, ID]), train.at[idx, "test_time"], feature, value))
        family = "Jitter" if feature in JITTER else "Shimmer" if feature in SHIMMER else feature
        rows.append(dict(family=family, feature=feature, valid=len(values), missing_or_nonfinite=len(train)-len(values),
                         minimum=values.min(), p01=p01, q1=q1, median=median, q3=q3, iqr=iqr, p99=p99,
                         maximum=values.max(), tukey_flags=len(outside), equal_patient_weight_median=balanced_median,
                         median_of_patient_medians=medians[feature].median(), patient_median_q1=medians[feature].quantile(.25),
                         patient_median_q3=medians[feature].quantile(.75)))
    result = pd.DataFrame(rows).set_index("feature")
    result.to_csv(REPORT / "acoustic_summary.csv")
    pd.DataFrame(flagged, columns=["source_record_number", ID, "test_time", "feature", "value"]).to_csv(
        REPORT / "acoustic_review_flags.csv", index=False)
    return result


def audit(train):
    original = train
    train, days, patients, examples = coverage(train)
    quality = pd.DataFrame({"missing": original.isna().sum(), "infinite": np.isinf(original).sum(),
                            "minimum": original.replace([np.inf, -np.inf], np.nan).min(),
                            "maximum": original.replace([np.inf, -np.inf], np.nan).max()})
    quality.index.name = "column"
    quality.to_csv(REPORT / "column_quality.csv")
    train = train.replace([np.inf, -np.inf], np.nan)
    medians = train.groupby(ID)[FEATURES].median()
    medians.to_csv(REPORT / "patient_acoustic_medians.csv")
    acoustics = acoustic_summary(train, medians)
    grouped = train.groupby([ID, "day"])
    measures = FEATURES + ["motor_UPDRS", "total_UPDRS"]
    daily = grouped[measures].median()
    spread = (grouped[measures].max() - grouped[measures].min()).loc[grouped.size().gt(1)]
    spread.describe(percentiles=[.5, .9]).T.rename(columns={"50%": "median_range", "90%": "p90_range"}).to_csv(
        REPORT / "within_day_ranges.csv")
    time_counts = train.groupby([ID, "test_time"]).size()
    timestamp_repeats = time_counts[time_counts.gt(1)]
    quality_counts = dict(
        missing=int(quality.missing.sum()), infinite=int(quality.infinite.sum()),
        exact_extra=int(original.duplicated().sum()), exact_rows=int(original.duplicated(keep=False).sum()),
        repeated_times=len(timestamp_repeats), rows_at_repeated_times=int(timestamp_repeats.sum()),
        same_day_groups=len(spread), rows_on_repeated_days=int(days.loc[days.recordings.gt(1), "recordings"].sum()),
        negative_time_rows=int((train.test_time < 0).sum()), negative_time_ids=train.loc[train.test_time < 0, ID].unique().tolist(),
    )
    corr = medians.corr(method="spearman")
    corr.to_csv(REPORT / "acoustic_spearman.csv")
    return train, days, patients, examples, medians, acoustics, daily, spread, corr, quality_counts
