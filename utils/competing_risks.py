"""Cumulative incidence with a competing event (Aalen-Johansen), exact and fast enough to bootstrap.

Used for the fever curves of notebook 12 (C4, C5). Event codes as in notebook 04:
1 = event of interest (first fever), 2 = competing event (death before fever), 0 = censored.
Unlike lifelines' AalenJohansenFitter this does not jitter tied times; ties are handled exactly
(all events at a time use the number at risk just before it). Point estimates therefore match
lifelines to within its jitter (checked in tests/test_competing_risks.py).
"""

from __future__ import annotations

import numpy as np


def aalen_johansen(time: np.ndarray, code: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(distinct event times, cumulative incidence of code 1 just after each time)."""
    time = np.asarray(time, float)
    code = np.asarray(code, int)
    if len(time) == 0:
        return np.array([]), np.array([])
    order = np.argsort(time, kind="stable")
    t, c = time[order], code[order]
    uniq, start = np.unique(t, return_index=True)
    n_at_risk = len(t) - start
    d1 = np.add.reduceat((c == 1).astype(int), start)
    d2 = np.add.reduceat((c == 2).astype(int), start)
    surv_before = np.concatenate([[1.0], np.cumprod(1 - (d1 + d2) / n_at_risk)[:-1]])
    cif = np.cumsum(surv_before * d1 / n_at_risk)
    keep = (d1 + d2) > 0
    return uniq[keep], cif[keep]


def cif_on_grid(time, code, grid) -> np.ndarray:
    """Cumulative incidence of code 1 at each grid time (step function, right-continuous)."""
    t, cif = aalen_johansen(time, code)
    idx = np.searchsorted(t, np.asarray(grid, float), side="right") - 1
    return np.where(idx >= 0, cif[np.clip(idx, 0, None)] if len(cif) else 0.0, 0.0)


def cif_auc_pct(time, code, tmax: float = 72) -> float:
    """Area under the cumulative-incidence curve over [0, tmax], as % of the maximum (100% x tmax).

    Reads as the average % of patients who have already had the event, across 0-tmax hours.
    """
    t, cif = aalen_johansen(time, code)
    inside = t < tmax
    t, cif = t[inside], cif[inside]
    if len(t) == 0:
        return 0.0
    widths = np.diff(np.concatenate([t, [tmax]]))
    return float(100 * np.sum(cif * widths) / tmax)


def bootstrap_auc_ci(time, code, tmax: float, reps: int, seed: int) -> tuple[float, float]:
    """95% percentile bootstrap CI of cif_auc_pct (patients resampled with replacement)."""
    time, code = np.asarray(time, float), np.asarray(code, int)
    rng = np.random.default_rng(seed)
    n = len(time)
    stats = np.empty(reps)
    for r in range(reps):
        i = rng.integers(0, n, n)
        stats[r] = cif_auc_pct(time[i], code[i], tmax)
    lo, hi = np.percentile(stats, [2.5, 97.5])
    return float(lo), float(hi)
