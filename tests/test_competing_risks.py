"""Exact Aalen-Johansen cumulative incidence and its area under the curve."""

import warnings

import numpy as np
import pytest
from lifelines import AalenJohansenFitter

from utils.competing_risks import aalen_johansen, bootstrap_auc_ci, cif_auc_pct, cif_on_grid


def test_no_competing_events_equals_one_minus_km():
    # 4 patients, events at 1, 2; censored at 3, 4: CIF(2) = 1 - (3/4)(2/3) = 0.5
    t, cif = aalen_johansen([1, 2, 3, 4], [1, 1, 0, 0])
    assert list(t) == [1, 2] and cif == pytest.approx([0.25, 0.5])


def test_competing_event_lowers_cif():
    # death at 1 removes a patient who can no longer have fever
    _, cif = aalen_johansen([1, 2, 3], [2, 1, 0])
    assert cif[-1] == pytest.approx((2 / 3) * (1 / 2))


def test_matches_lifelines_on_random_data():
    rng = np.random.default_rng(1)
    t = np.round(rng.uniform(0, 72, 300), 1)
    code = rng.choice([0, 1, 2], 300, p=[0.4, 0.4, 0.2])
    grid = np.arange(73)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        aj = AalenJohansenFitter(calculate_variance=False, seed=0).fit(t, code, event_of_interest=1)
    ref = aj.cumulative_density_.iloc[:, 0]
    ref = ref.reindex(ref.index.union(grid)).ffill().reindex(grid).fillna(0).to_numpy()
    assert np.max(np.abs(cif_on_grid(t, code, grid) - ref)) < 0.01  # lifelines jitters tied times


def test_auc_of_a_known_step():
    # one of two patients febrile at hour 36, other censored at 72: CIF = 0.5 from 36 to 72
    assert cif_auc_pct([36, 72], [1, 0], tmax=72) == pytest.approx(25.0)
    assert cif_auc_pct([80], [1], tmax=72) == 0.0


def test_bootstrap_ci_brackets_estimate_and_is_reproducible():
    rng = np.random.default_rng(2)
    t = rng.uniform(0, 72, 200)
    code = rng.choice([0, 1, 2], 200)
    est = cif_auc_pct(t, code)
    lo, hi = bootstrap_auc_ci(t, code, 72, reps=200, seed=5)
    assert lo < est < hi
    assert (lo, hi) == bootstrap_auc_ci(t, code, 72, reps=200, seed=5)
