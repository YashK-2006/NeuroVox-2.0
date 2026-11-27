"""One-way random-intercept variance estimates and patient-level time-series tests."""
import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control

from phase2.dataset import FEATURES, ID, SEED
from phase4.baselines import TASKS

DRAWS = 2000
MIN_PAIRS = 10
FDR = .10


def cluster_draws(count):
    return np.random.default_rng(SEED).integers(count, size=(DRAWS, count))


def components(n, means, ss):
    """Rows in the last axis are separate clusters, including repeat bootstrap draws."""
    k = n.shape[-1]
    total = n.sum(axis=-1)
    grand = (n * means).sum(axis=-1) / total
    ms_between = (n * (means - np.expand_dims(grand, -1)) ** 2).sum(axis=-1) / (k - 1)
    within = ss.sum(axis=-1) / (total - k)
    n0 = (total - (n**2).sum(axis=-1) / total) / (k - 1)
    signed = (ms_between - within) / n0
    between = np.maximum(0, signed)
    with np.errstate(invalid="ignore"):
        fraction = between / (within + between)
    return signed, within, fraction


def icc_table(table):
    rows = []
    for name in [*FEATURES, *TASKS.values()]:
        groups = [vals[np.isfinite(vals)] for _, vals in table.groupby(ID)[name]]
        groups = [g.to_numpy() for g in groups if len(g)]
        n = np.array([len(g) for g in groups])
        means = np.array([g.mean() for g in groups])
        ss = np.array([np.sum((g - g.mean())**2) for g in groups])
        signed, within, fraction = components(n, means, ss)
        draws = cluster_draws(len(n))
        boot = components(n[draws], means[draws], ss[draws])[2]
        lo, hi = np.nanquantile(boot, [.025, .975])
        rows.append(dict(measure=name, patients=len(n), days=n.sum(), between_variance_raw=signed,
                         between_variance=max(0, signed), within_variance=within, icc=fraction,
                         icc_lo=lo, icc_hi=hi, within_fraction=1-fraction,
                         within_lo=1-hi, within_hi=1-lo, finite_draws=np.isfinite(boot).sum()))
    return pd.DataFrame(rows)


def centered(values, time=None):
    centered_values = values - values.mean()
    if time is not None:
        elapsed = time - time.mean()
        centered_values -= elapsed * ((elapsed @ centered_values) / (elapsed @ elapsed))
    return centered_values


def patient_test(days, task, feature, patient):
    xcol = feature if task == "T1" else feature + "__slope_28d"
    paired = days[[xcol, TASKS[task], "days_since_recruitment"]].to_numpy(float)
    pairs = paired[np.isfinite(paired).all(axis=1)]
    n = len(pairs)
    row = dict(task=task, feature=feature, patient=patient, pairs=n, reason="too_few_pairs",
               outcome_sd=np.nan, r=np.nan)
    if n < MIN_PAIRS:
        return row, None
    x, y, time = pairs.T
    trend = time if task == "T1" else None
    a, b = centered(x, trend), centered(y, trend)
    row["outcome_sd"] = b.std(ddof=1)
    norms = np.linalg.norm(a), np.linalg.norm(b)
    for norm, raw, reason in zip(norms, (x, y), ("constant_acoustic", "constant_outcome")):
        if norm <= 1e-12 * max(1., np.linalg.norm(raw)):
            row["reason"] = reason
            return row, None
    correlations = np.array([a @ np.roll(b, shift) for shift in range(n)]) / np.prod(norms)
    row.update(reason="eligible", r=correlations[0])
    rng = np.random.default_rng([SEED, int(task[1:]), int(patient), n])
    return row, correlations[rng.integers(n, size=DRAWS)]


def associations(table):
    details, effects = [], []
    for task in ("T1", "T2"):
        for feature in FEATURES:
            usable, shifts = [], []
            for patient, days in table.groupby(ID, sort=True):
                row, shifted = patient_test(days.sort_values("day"), task, feature, patient)
                details.append(row)
                if shifted is not None:
                    usable.append(row)
                    shifts.append(shifted)
            rs = np.array([r["r"] for r in usable])
            result = dict(task=task, feature=feature, eligible=len(rs),
                          usable_pairs=sum(r["pairs"] for r in usable), positive=(rs>0).sum(),
                          negative=(rs<0).sum(), mean_r=np.nan, median_r=np.nan, lo=np.nan, hi=np.nan,
                          null_extreme=np.nan, p_shift=np.nan)
            if len(rs):
                boot = rs[cluster_draws(len(rs))].mean(axis=1)
                lo, hi = np.quantile(boot, [.025, .975])
                null = np.mean(shifts, axis=0)
                extreme = (np.abs(null) >= abs(rs.mean()) - 1e-14).sum()
                result.update(mean_r=rs.mean(), median_r=np.median(rs), lo=lo, hi=hi,
                              null_extreme=extreme, p_shift=(1+extreme)/(1+DRAWS))
            effects.append(result)
    effects = pd.DataFrame(effects)
    effects["q_bh"] = false_discovery_control(effects.p_shift.fillna(1).to_numpy(), method="bh")
    effects["passes_q10"] = effects.q_bh <= FDR
    return effects, pd.DataFrame(details)
