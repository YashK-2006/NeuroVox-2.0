"""Retrospective annotations from the label curve. Never registered as predictors."""
import numpy as np
import pandas as pd

from phase2.dataset import ID
from .config import BEND_THRESHOLD, SCHEDULE_TOLERANCE


def candidates(daily):
    rows = []
    for subject, p in daily.groupby(level=ID):
        days = p.index.get_level_values("day").to_numpy()
        x = p.days_since_recruitment.to_numpy()
        y = p.motor_UPDRS.to_numpy()
        derivatives = np.diff(y) / np.diff(x)
        changes = np.diff(derivatives)
        flagged = np.flatnonzero(np.abs(changes) > BEND_THRESHOLD) + 1
        vertices = [(0, "first", 0, "observed_boundary", 0, 0)]
        for block in np.split(flagged, np.flatnonzero(np.diff(flagged) > 1)+1):
            if len(block) == 0:
                continue
            left, right = block[0], block[-1]
            start_slope, end_slope = derivatives[left-1], derivatives[right]
            delta = start_slope - end_slope
            intersection = np.nan if abs(delta) <= BEND_THRESHOLD else (
                x[left] + (y[right] - y[left] + end_slope*(x[left] - x[right])) / delta)
            if x[left]-1e-8 <= intersection <= x[right]+1e-8:
                loc = block[np.argmin(np.abs(x[block]-intersection))]
                method = "multi_vertex_intersection" if len(block) > 1 else "single_vertex"
            else:
                loc = block[np.argmax(np.abs(changes[block-1]))]
                method = "largest_change_fallback"
            vertices.append((loc, "bend", 90, method, left, right))
        if len(p) > 1:
            vertices.append((len(p)-1, "last", 180, "observed_boundary", len(p)-1, len(p)-1))
        for i, kind, nominal, method, left, right in vertices:
            offset = int(days[i]) - nominal
            rows.append((subject, days[i], kind, nominal, offset, abs(offset) <= SCHEDULE_TOLERANCE,
                         method, days[left], days[right]))
    return pd.DataFrame(rows, columns=[ID, "day", "kind", "nominal_day", "offset_days", "near_schedule",
                                        "localization", "first_vertex_day", "last_vertex_day"]).set_index([ID, "day"])


def annotate(table):
    details = candidates(table)
    table["is_candidate_anchor_day"] = table.index.isin(details.index)
    flag = table.is_candidate_anchor_day
    day = table.index.get_level_values("day").to_series(index=table.index)
    previous = day.where(flag).groupby(level=ID).ffill()
    table["last_candidate_anchor_day"] = previous.astype("Int64")
    table["last_candidate_motor_UPDRS"] = table.motor_UPDRS.where(flag).groupby(level=ID).ffill()
    table["days_since_last_candidate"] = day - previous
    table["is_anchor_day"] = pd.Series(pd.NA, index=table.index, dtype="boolean")
    # No independently confirmed clinic dates and scores are released with the UCI file.
    table["last_anchor_day"] = pd.Series(pd.NA, index=table.index, dtype="Int64")
    for name in ["last_anchor_motor_UPDRS", "days_since_last_anchor", "last_two_anchor_slope"]:
        table[name] = np.nan
    table["follow_up_is_anchor_day"] = pd.Series(pd.NA, index=table.index, dtype="boolean")
    matched = table.follow_up_day.notna()
    follow_keys = pd.MultiIndex.from_arrays([table.index.get_level_values(ID)[matched],
                                             table.loc[matched, "follow_up_day"].astype(int)])
    endpoint = pd.Series(pd.NA, index=table.index, dtype="boolean")
    endpoint.loc[matched] = follow_keys.isin(details.index)
    table["follow_up_is_candidate_anchor_day"] = endpoint
    return details
