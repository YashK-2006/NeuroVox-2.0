"""Shared metrics, threshold selection, calibration, and speaker-cluster bootstrap CIs."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    matthews_corrcoef,
    roc_auc_score,
)

from neurovoz.constants import BOOTSTRAP_DRAWS, SEED

METRIC_NAMES: tuple[str, ...] = (
    "balanced_accuracy",
    "sensitivity",
    "specificity",
    "auroc",
    "auprc",
    "mcc",
    "brier",
    "ece",
)


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, *, n_bins: int = 10) -> float:
    """Compute uniform-bin Expected Calibration Error."""
    if len(y_true) == 0:
        return float("nan")
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = float(len(y_true))
    for b in range(n_bins):
        if b == n_bins - 1:
            mask = (y_prob >= edges[b]) & (y_prob <= edges[b + 1])
        else:
            mask = (y_prob >= edges[b]) & (y_prob < edges[b + 1])
        cnt = int(mask.sum())
        if cnt > 0:
            ece += (cnt / n) * abs(float(np.mean(y_true[mask])) - float(np.mean(y_prob[mask])))
    return float(ece)


def compute_binary_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    *,
    threshold: float = 0.5,
) -> dict[str, float]:
    """Compute full suite of binary classification and calibration metrics."""
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.clip(np.asarray(y_prob, dtype=float), 0.0, 1.0)
    y_pred = (y_prob >= threshold).astype(int)

    if len(np.unique(y_true)) < 2:
        return {k: float("nan") for k in (*METRIC_NAMES, "tn", "fp", "fn", "tp")}

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    sens = float(tp / (tp + fn)) if (tp + fn) > 0 else float("nan")
    spec = float(tn / (tn + fp)) if (tn + fp) > 0 else float("nan")
    bacc = float(balanced_accuracy_score(y_true, y_pred))
    auroc = float(roc_auc_score(y_true, y_prob))
    auprc = float(average_precision_score(y_true, y_prob))
    mcc = float(matthews_corrcoef(y_true, y_pred))
    brier = float(brier_score_loss(y_true, y_prob))
    ece = expected_calibration_error(y_true, y_prob)
    return {
        "balanced_accuracy": bacc,
        "sensitivity": sens,
        "specificity": spec,
        "auroc": auroc,
        "auprc": auprc,
        "mcc": mcc,
        "brier": brier,
        "ece": ece,
        "tn": float(tn),
        "fp": float(fp),
        "fn": float(fn),
        "tp": float(tp),
    }


def select_youden_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Choose threshold maximizing Youden's J, breaking ties closest to 0.50."""
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    uniq = np.unique(y_prob)
    if len(uniq) == 1:
        return float(uniq[0])
    mids = 0.5 * (uniq[:-1] + uniq[1:])
    candidates = np.unique(np.r_[uniq, mids])

    best_j = -np.inf
    best_t = 0.5
    for t in candidates:
        pred = (y_prob >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
        sens = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        j = sens + spec - 1.0
        if j > best_j + 1e-12 or (abs(j - best_j) <= 1e-12 and abs(t - 0.5) < abs(best_t - 0.5)):
            best_j = float(j)
            best_t = float(t)
    return best_t


def select_spec_threshold(
    y_true: np.ndarray, y_prob: np.ndarray, *, min_specificity: float = 0.90
) -> float:
    """Choose lowest threshold achieving at least min_specificity on development data."""
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    candidates = np.sort(np.unique(y_prob))
    for t in candidates:
        pred = (y_prob >= t).astype(int)
        tn, fp, _, _ = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
        spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        if spec >= min_specificity - 1e-12:
            return float(t)
    return float(candidates[-1])


def speaker_bootstrap_summary(
    df: pd.DataFrame,
    *,
    prob_col: str = "prob",
    threshold: float = 0.5,
    draws: int = BOOTSTRAP_DRAWS,
    seed: int = SEED,
    speaker_col: str = "speaker_id",
    y_col: str = "y",
) -> dict[str, Any]:
    """Compute point estimates and 95% speaker-cluster bootstrap CIs."""
    point = compute_binary_metrics(df[y_col].to_numpy(), df[prob_col].to_numpy(), threshold=threshold)
    hc_groups = [g for _, g in df[df[y_col] == 0].groupby(speaker_col, sort=True)]
    pd_groups = [g for _, g in df[df[y_col] == 1].groupby(speaker_col, sort=True)]
    n_hc, n_pd = len(hc_groups), len(pd_groups)

    if n_hc < 2 or n_pd < 2:
        return {
            m: {"value": point[m], "ci_low": float("nan"), "ci_high": float("nan")}
            for m in METRIC_NAMES
        }

    rng = np.random.default_rng(seed)
    boot_vals: dict[str, list[float]] = {m: [] for m in METRIC_NAMES}
    hc_y = [g[y_col].to_numpy() for g in hc_groups]
    hc_p = [g[prob_col].to_numpy() for g in hc_groups]
    pd_y = [g[y_col].to_numpy() for g in pd_groups]
    pd_p = [g[prob_col].to_numpy() for g in pd_groups]

    for _ in range(draws):
        i0 = rng.integers(0, n_hc, size=n_hc)
        i1 = rng.integers(0, n_pd, size=n_pd)
        yb = np.concatenate([hc_y[i] for i in i0] + [pd_y[i] for i in i1])
        pb = np.concatenate([hc_p[i] for i in i0] + [pd_p[i] for i in i1])
        res = compute_binary_metrics(yb, pb, threshold=threshold)
        for m in METRIC_NAMES:
            boot_vals[m].append(res[m])

    out: dict[str, Any] = {}
    for m in METRIC_NAMES:
        arr = np.asarray(boot_vals[m], dtype=float)
        arr = arr[np.isfinite(arr)]
        lo, hi = (float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))) if len(arr) else (float("nan"), float("nan"))
        out[m] = {"value": float(point[m]), "ci_low": lo, "ci_high": hi}
    out["confusion"] = {k: float(point[k]) for k in ("tn", "fp", "fn", "tp")}
    return out
