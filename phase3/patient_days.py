"""Patient-day provenance, acoustic histories, and independently constructed targets."""
import numpy as np
import pandas as pd

from phase2.dataset import FEATURES, ID
from .config import BASELINE_DAYS, WINDOWS, MIN_SLOPE_DAYS, HORIZON, TOLERANCE
from .anchors import annotate

KEYS = [ID, "day"]

def slopes(days, values):
    """OLS slope per elapsed day, using only days with a finite value in each column."""
    valid = np.isfinite(values)
    count = valid.sum(axis=0)
    mean_day = (days[:, None] * valid).sum(axis=0) / np.maximum(count, 1)
    centered = (days[:, None] - mean_day) * valid
    denominator = (centered ** 2).sum(axis=0)
    numerator = (centered * np.where(valid, values, 0)).sum(axis=0)
    return np.divide(numerator, denominator, out=np.full(values.shape[1], np.nan),
                     where=(count >= MIN_SLOPE_DAYS) & (denominator > 0))


def build_targets(motor):
    """Construct outcomes separately from the predictor matrix."""
    motor = motor.sort_index()
    records = []
    for _, scores in motor.groupby(level=ID, sort=True):
        days = scores.index.get_level_values("day").to_numpy()
        values = scores.to_numpy()
        for i, day in enumerate(days):
            desired = day + HORIZON
            left = days.searchsorted(desired - TOLERANCE)
            right = days.searchsorted(desired + TOLERANCE, side="right")
            if left == right:
                reason = "insufficient_followup" if days[-1] < desired - TOLERANCE else "sampling_gap"
                records.append((values[i], None, None, np.nan, np.nan, reason))
                continue
            # Sorted candidates and first argmin implement the earlier-day tie rule.
            chosen = left + np.argmin(np.abs(days[left:right] - desired))
            records.append((values[i], days[chosen], days[chosen] - day,
                            values[chosen], values[chosen] - values[i], "matched"))
    targets = pd.DataFrame(records, index=motor.index, columns=[
        "motor_UPDRS", "follow_up_day", "actual_horizon_days",
        "future_motor_UPDRS", "change_motor_UPDRS", "match_status"])
    return targets.astype({"follow_up_day": "Int64", "actual_horizon_days": "Int64"})


def eligible_at_boundary(targets, last_day, task):
    """Select rows whose required label day has arrived by an inclusive elapsed-day boundary."""
    origin_available = targets.index.get_level_values("day") <= last_day
    if task == "current":
        return origin_available & targets.motor_UPDRS.notna()
    if task == "progression":
        return (origin_available & targets.follow_up_day.le(last_day).fillna(False)
                & targets.change_motor_UPDRS.notna())
    raise ValueError("task must be 'current' or 'progression'")


def registry():
    rows = []
    def add(name, group, meaning, window):
        rows.append((name, group, meaning, window))
    add("age", "static", "Age in years", "observed by t")
    add("sex", "static", "Released demographic code", "observed by t")
    add("days_since_recruitment", "time", "Median fractional test_time", "day t")
    add("n_takes", "voice_today", "Number of source recordings", "day t")
    for name in FEATURES:
        add(name, "voice_today", "Daily median of " + name, "day t")
        add(name+"__iqr", "voice_today", "Q75 minus Q25 of " + name, "day t")
        add(name+"__baseline_delta", "voice_history", "Daily median minus frozen three-day median of " + name,
            "first 3 observed days through t; missing until day 3 of observation")
        for w in WINDOWS:
            add(f"{name}__median_{w}d", "voice_history", "Median of observed daily medians of " + name, f"(t-{w},t]")
        add(name+"__slope_28d", "voice_history", "OLS slope of " + name + " per elapsed day, at least 3 valid days", "(t-28,t]")
    for w in WINDOWS:
        add(f"observed_days_{w}d", "voice_history", "Number of distinct observed patient-days", f"(t-{w},t]")
    for name, meaning in [
            ("last_anchor_motor_UPDRS", "Motor score at latest confirmed clinical assessment"),
            ("days_since_last_anchor", "Elapsed days since latest confirmed clinical assessment"),
            ("last_two_anchor_slope", "Change in independently confirmed scores per elapsed day")]:
        add(name, "clinical_history", meaning + " (unavailable in UCI)", "available clinic visits through t")
    return pd.DataFrame(rows, columns=["name", "group", "definition", "causal_window"])


def aggregate(recordings):
    frame = recordings.assign(day=np.floor(recordings.test_time).astype(int), source=recordings.index + 1)
    grouped = frame.groupby(KEYS, sort=True)
    if (frame.groupby(ID)[["age", "sex"]].nunique() > 1).any().any():
        raise ValueError("Inconsistent age or sex for a patient")
    daily = grouped[FEATURES].median()
    summary = grouped.agg(n_takes=("source", "size"), source_record_numbers=("source", lambda s: " ".join(map(str, s))),
                          days_since_recruitment=("test_time", "median"), age=("age","first"), sex=("sex","first"),
                          first_test_time=("test_time","min"), last_test_time=("test_time","max"))
    spread = grouped[FEATURES].quantile(.75) - grouped[FEATURES].quantile(.25)
    summary["within_day_motor_range"] = grouped.motor_UPDRS.max() - grouped.motor_UPDRS.min()
    summary["pre_recruitment"] = summary.index.get_level_values("day") < 0
    return daily.join(summary).join(spread.add_suffix("__iqr")), grouped.motor_UPDRS.median()


def history(voice):
    names = FEATURES
    columns = ([n+"__baseline_delta" for n in names] +
               [f"{n}__median_{w}d" for w in WINDOWS for n in names] +
               [n+"__slope_28d" for n in names] + [f"observed_days_{w}d" for w in WINDOWS])
    rows = []
    for _, patient in voice.sort_index().groupby(level=ID):
        days = patient.index.get_level_values("day").to_numpy()
        values = patient[names].to_numpy()
        for i, day in enumerate(days):
            delta = (values[i] - np.median(values[:BASELINE_DAYS], axis=0) if i+1 >= BASELINE_DAYS
                     else np.full(len(names), np.nan))
            starts = [days.searchsorted(day-w, side="right") for w in WINDOWS]
            medians = [np.nanmedian(values[a:i+1], axis=0) for a in starts]
            begin = starts[-1]
            slope = slopes(days[begin:i+1], values[begin:i+1])
            rows.append(np.concatenate([delta, *medians, slope, [i+1-a for a in starts]]))
    result = pd.DataFrame(rows, columns=columns, index=voice.sort_index().index)
    for w in WINDOWS:
        col = f"observed_days_{w}d"
        result[col] = result[col].astype(int)
    return result


def build_partition(recordings):
    daily, motor = aggregate(recordings)
    table = daily.join(history(daily[FEATURES])).join(build_targets(motor))
    table["history_days_observed"] = table.groupby(level=ID).cumcount() + 1
    table["first_day"] = table.history_days_observed.eq(1)
    day = table.index.get_level_values("day").to_series(index=table.index)
    table["days_since_previous"] = day.groupby(level=ID).diff()
    details = annotate(table)
    return table, details
