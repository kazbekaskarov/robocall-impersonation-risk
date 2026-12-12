"""Recording-level evaluation metrics with bootstrap confidence intervals."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
                             confusion_matrix, f1_score, precision_score, recall_score,
                             roc_auc_score)


def metrics_at(y: np.ndarray, p: np.ndarray, thr: float) -> dict:
    yhat = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, yhat, labels=[0, 1]).ravel()
    return {
        "accuracy": accuracy_score(y, yhat),
        "precision": precision_score(y, yhat, zero_division=0),
        "recall_sensitivity": recall_score(y, yhat, zero_division=0),
        "specificity": tn / (tn + fp) if (tn + fp) else np.nan,
        "f1": f1_score(y, yhat, zero_division=0),
        "f1_class0": f1_score(1 - y, 1 - yhat, zero_division=0),
        "macro_f1": f1_score(y, yhat, average="macro", zero_division=0),
        "balanced_accuracy": balanced_accuracy_score(y, yhat),
        "roc_auc": roc_auc_score(y, p) if len(np.unique(y)) > 1 else np.nan,
        "pr_auc": average_precision_score(y, p) if len(np.unique(y)) > 1 else np.nan,
        "pr_auc_class0": average_precision_score(1 - y, 1 - p) if len(np.unique(y)) > 1 else np.nan,
        "tp": int(tp), "tn": int(tn), "fp": int(fp), "fn": int(fn), "threshold": float(thr),
    }


CI_KEYS = ["accuracy", "precision", "recall_sensitivity", "specificity", "f1", "f1_class0",
           "macro_f1", "balanced_accuracy", "roc_auc", "pr_auc", "pr_auc_class0"]


def bootstrap_ci(y, p, thr, n_boot: int = 2000, seed: int = 0, groups=None, alpha: float = 0.05) -> dict:
    """Percentile bootstrap. If ``groups`` is given, whole leakage groups are resampled
    (cluster bootstrap), which respects the dependence between near-duplicate calls."""
    rng = np.random.default_rng(seed)
    n = len(y)
    if groups is not None:
        ug = np.unique(groups)
        members = {g: np.where(groups == g)[0] for g in ug}
    vals = {k: [] for k in CI_KEYS}
    for _ in range(n_boot):
        if groups is None:
            ix = rng.integers(0, n, n)
        else:
            ix = np.concatenate([members[g] for g in rng.choice(ug, len(ug), replace=True)])
        if len(np.unique(y[ix])) < 2:
            continue
        m = metrics_at(y[ix], p[ix], thr)
        for k in CI_KEYS:
            vals[k].append(m[k])
    return {k: (float(np.nanpercentile(v, 100 * alpha / 2)), float(np.nanpercentile(v, 100 * (1 - alpha / 2))))
            for k, v in vals.items()}


def paired_bootstrap_delta(y, p_a, thr_a, p_b, thr_b, key="macro_f1", n_boot=2000, seed=0):
    """Distribution of metric(A) - metric(B) on identical resamples; returns mean, 95% CI and
    the fraction of resamples in which A is not better than B (one-sided p-value proxy)."""
    rng = np.random.default_rng(seed)
    n = len(y)
    d = []
    for _ in range(n_boot):
        ix = rng.integers(0, n, n)
        if len(np.unique(y[ix])) < 2:
            continue
        d.append(metrics_at(y[ix], p_a[ix], thr_a)[key] - metrics_at(y[ix], p_b[ix], thr_b)[key])
    d = np.array(d)
    return {"mean_delta": float(d.mean()), "ci95": (float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))),
            "p_A_not_better": float((d <= 0).mean())}


def fmt_ci(m: dict, ci: dict, key: str) -> str:
    lo, hi = ci[key]
    return f"{m[key]:.3f} ({lo:.3f}-{hi:.3f})"
