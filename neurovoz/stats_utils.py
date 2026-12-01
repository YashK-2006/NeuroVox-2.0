"""Statistical inference helpers: Cliff's delta, bootstrap CIs, BH-FDR, and VIF."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from neurovoz.constants import BOOTSTRAP_DRAWS, FDR_ALPHA, SEED


def cliffs_delta(x_pos: np.ndarray, x_neg: np.ndarray) -> float:
    """Compute Cliff's delta = P(X_pos > X_neg) - P(X_pos < X_neg)."""
    x_pos = np.asarray(x_pos, dtype=float)
    x_neg = np.asarray(x_neg, dtype=float)
    x_pos = x_pos[np.isfinite(x_pos)]
    x_neg = x_neg[np.isfinite(x_neg)]
    if len(x_pos) == 0 or len(x_neg) == 0:
        return float("nan")
    diff = x_pos[:, None] - x_neg[None, :]
    return float((np.sum(diff > 0) - np.sum(diff < 0)) / (len(x_pos) * len(x_neg)))


def cliffs_delta_ci(
    x_pos: np.ndarray,
    x_neg: np.ndarray,
    *,
    draws: int = BOOTSTRAP_DRAWS,
    seed: int = SEED,
) -> tuple[float, float, float]:
    """Return Cliff's delta with stratified bootstrap 95% CI."""
    x_pos = np.asarray(x_pos, dtype=float)
    x_neg = np.asarray(x_neg, dtype=float)
    x_pos = x_pos[np.isfinite(x_pos)]
    x_neg = x_neg[np.isfinite(x_neg)]
    delta = cliffs_delta(x_pos, x_neg)
    if len(x_pos) < 2 or len(x_neg) < 2:
        return delta, float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    boot = np.empty(draws, dtype=float)
    for b in range(draws):
        bp = rng.choice(x_pos, size=len(x_pos), replace=True)
        bn = rng.choice(x_neg, size=len(x_neg), replace=True)
        boot[b] = cliffs_delta(bp, bn)
    return delta, float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))


def benjamini_hochberg(p_values: np.ndarray, *, alpha: float = FDR_ALPHA) -> tuple[np.ndarray, np.ndarray]:
    """Return BH-FDR adjusted q-values and boolean rejection flags, preserving NaNs."""
    p = np.asarray(p_values, dtype=float)
    q = np.full_like(p, np.nan)
    rej = np.zeros(len(p), dtype=bool)
    valid = np.isfinite(p)
    m = int(valid.sum())
    if m == 0:
        return q, rej
    pv = p[valid]
    order = np.argsort(pv)
    ranked = pv[order]
    raw_q = ranked * m / (np.arange(1, m + 1))
    adj_q = np.minimum.accumulate(raw_q[::-1])[::-1]
    adj_q = np.clip(adj_q, 0.0, 1.0)
    unsort = np.empty_like(adj_q)
    unsort[order] = adj_q
    q[valid] = unsort
    rej[valid] = unsort <= alpha
    return q, rej


def mannwhitney_effect(
    x_pos: np.ndarray,
    x_neg: np.ndarray,
    *,
    draws: int = BOOTSTRAP_DRAWS,
    seed: int = SEED,
) -> dict[str, float]:
    """Compute Mann-Whitney U p-value, Cliff's delta + 95% CI, and single-feature AUROC."""
    xp = np.asarray(x_pos, dtype=float)
    xn = np.asarray(x_neg, dtype=float)
    xp = xp[np.isfinite(xp)]
    xn = xn[np.isfinite(xn)]
    if len(xp) < 2 or len(xn) < 2:
        return {
            "n_pd": len(xp),
            "n_hc": len(xn),
            "pd_median": float(np.median(xp)) if len(xp) else float("nan"),
            "hc_median": float(np.median(xn)) if len(xn) else float("nan"),
            "cliffs_delta": float("nan"),
            "ci_low": float("nan"),
            "ci_high": float("nan"),
            "p_value": float("nan"),
            "auroc_dir": float("nan"),
        }
    u_res = stats.mannwhitneyu(xp, xn, alternative="two-sided")
    delta, lo, hi = cliffs_delta_ci(xp, xn, draws=draws, seed=seed)
    auroc_raw = float(u_res.statistic / (len(xp) * len(xn)))
    return {
        "n_pd": float(len(xp)),
        "n_hc": float(len(xn)),
        "pd_median": float(np.median(xp)),
        "hc_median": float(np.median(xn)),
        "cliffs_delta": delta,
        "ci_low": lo,
        "ci_high": hi,
        "p_value": float(u_res.pvalue),
        "auroc_dir": max(auroc_raw, 1.0 - auroc_raw),
    }


def compute_vif(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Compute Variance Inflation Factor per standardized numeric column."""
    sub = df[cols].copy()
    sub = sub.fillna(sub.median())
    # Drop zero-variance columns cleanly
    stds = sub.std(ddof=0)
    keep = [c for c in cols if float(stds[c]) > 1e-12]
    x = ((sub[keep] - sub[keep].mean()) / stds[keep]).to_numpy(dtype=float)
    rows = []
    for idx, name in enumerate(keep):
        y = x[:, idx]
        others = np.delete(x, idx, axis=1)
        design = np.column_stack([np.ones(len(y)), others])
        coef, *_ = np.linalg.lstsq(design, y, rcond=None)
        pred = design @ coef
        ss_res = float(np.sum((y - pred) ** 2))
        ss_tot = float(np.sum((y - np.mean(y)) ** 2))
        r2 = 1.0 - ss_res / max(ss_tot, 1e-12)
        vif = float(1.0 / max(1.0 - r2, 1e-6))
        rows.append({"feature": name, "vif": vif, "r2_with_others": float(r2)})
    return pd.DataFrame(rows).sort_values("vif", ascending=False).reset_index(drop=True)
