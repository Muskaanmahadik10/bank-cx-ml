"""Uncertainty and significance: bootstrap CIs, paired bootstrap, McNemar's test.

Every metric reported in the README goes through `bootstrap_ci`; every model comparison through
`paired_bootstrap` (any metric) and, for classifiers compared on accuracy, `mcnemar`.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from scipy.stats import binomtest

N_BOOT = 1000
SEED = 2026


def _indices(n: int, n_boot: int, seed: int, strata: np.ndarray | None = None) -> np.ndarray:
    """Bootstrap row indices, shape (n_boot, n). With `strata`, resample within each stratum
    (keeps the class balance of a binary target fixed, so AUC is always defined)."""
    rng = np.random.default_rng(seed)
    if strata is None:
        return rng.integers(0, n, size=(n_boot, n))
    out = np.empty((n_boot, n), dtype=np.int64)
    pos = 0
    for s in np.unique(strata):
        members = np.flatnonzero(strata == s)
        out[:, pos : pos + len(members)] = rng.choice(members, size=(n_boot, len(members)), replace=True)
        pos += len(members)
    return out


def bootstrap_ci(metric: Callable, *arrays, n_boot: int = N_BOOT, seed: int = SEED, alpha: float = 0.05,
                 strata=None) -> dict:
    """Point estimate and percentile CI of metric(*arrays) over rows resampled with replacement."""
    arrs = [np.asarray(a) for a in arrays]
    point = float(metric(*arrs))
    idx = _indices(len(arrs[0]), n_boot, seed, None if strata is None else np.asarray(strata))
    vals = np.array([metric(*(a[i] for a in arrs)) for i in idx], dtype=float)
    lo, hi = np.nanpercentile(vals, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return {"value": point, "ci_low": float(lo), "ci_high": float(hi), "n_boot": n_boot}


def paired_bootstrap(metric: Callable, y, pred_a, pred_b, n_boot: int = N_BOOT, seed: int = SEED,
                     alpha: float = 0.05, strata=None) -> dict:
    """Difference metric(y, a) - metric(y, b) on the same resampled rows.

    p-value: two-sided, from the share of bootstrap differences on the other side of 0
    (the usual percentile-bootstrap test; minimum resolvable p is 2 / n_boot).
    """
    y, a, b = np.asarray(y), np.asarray(pred_a), np.asarray(pred_b)
    point = float(metric(y, a) - metric(y, b))
    idx = _indices(len(y), n_boot, seed, None if strata is None else np.asarray(strata))
    diffs = np.array([metric(y[i], a[i]) - metric(y[i], b[i]) for i in idx], dtype=float)
    lo, hi = np.percentile(diffs, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    p = 2 * min((diffs <= 0).mean(), (diffs >= 0).mean())
    return {"diff": point, "ci_low": float(lo), "ci_high": float(hi), "p_value": float(min(1.0, max(p, 2 / n_boot))),
            "n_boot": n_boot}


def mcnemar(y, pred_a, pred_b) -> dict:
    """Exact McNemar test on the discordant pairs (a right / b wrong vs a wrong / b right)."""
    y, a, b = np.asarray(y), np.asarray(pred_a), np.asarray(pred_b)
    ra, rb = a == y, b == y
    n01, n10 = int((ra & ~rb).sum()), int((~ra & rb).sum())
    p = 1.0 if n01 + n10 == 0 else float(binomtest(n01, n01 + n10, 0.5).pvalue)
    return {"a_right_b_wrong": n01, "a_wrong_b_right": n10, "p_value": p}


def fmt_ci(d: dict, digits: int = 3, pct: bool = False) -> str:
    """'0.912 [0.902, 0.921]' (or percentages)."""
    if pct:
        return f"{100 * d['value']:.1f} % [{100 * d['ci_low']:.1f}, {100 * d['ci_high']:.1f}]"
    return f"{d['value']:.{digits}f} [{d['ci_low']:.{digits}f}, {d['ci_high']:.{digits}f}]"


def fmt_diff(d: dict, digits: int = 3) -> str:
    return f"{d['diff']:+.{digits}f} [{d['ci_low']:+.{digits}f}, {d['ci_high']:+.{digits}f}]"


def fmt_p(p: float) -> str:
    return "< 0.001" if p < 0.001 else f"{p:.3f}"
