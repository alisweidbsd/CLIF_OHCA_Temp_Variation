"""Helpers for notebook 12 (fever by arrival year: sections C4, C5).

Work on the main study's patient-level working files (TTM-proxy window 0-48 h, fever >= 38.0 C)
in memory; nothing here writes to disk.

    window_flags          nadir and both TTM proxies over a window [start_h, end_h)
    fever_cif_ci          cumulative incidence of first fever with a pointwise 95% CI (C4)
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from lifelines import AalenJohansenFitter

from utils.temp_features import nadir, sustained_low


# ---------------------------------------------------------------------------
# TTM proxies over a window [start_h, end_h)
# ---------------------------------------------------------------------------

def window_flags(temps: pd.DataFrame, hourly: pd.DataFrame, ids, start_h: int, end_h: int,
                 nadir_cut_c: float) -> pd.DataFrame:
    """Per encounter: nadir in the window, hours with a median <= 34 C, and both TTM proxies.
    No kept reading in the window -> has_temp False (not classified in survival comparisons)."""
    out = pd.DataFrame(index=pd.Index(ids, name="encounter_id"))
    out = out.join(nadir(temps, end_h=end_h, start_h=start_h).set_index("encounter_id"))
    win = hourly[(hourly["hour"] >= start_h) & (hourly["hour"] < end_h)]
    out["hours_le34"] = win[win["median"] <= 34].groupby("encounter_id").size().reindex(out.index, fill_value=0)
    out["has_temp"] = out["nadir_c"].notna()
    out["nadir_low"] = out["nadir_c"].le(nadir_cut_c)
    cooled = sustained_low(hourly, max_c=34, min_hours=6, end_h=end_h, start_h=start_h)
    out["sustained"] = out.index.isin(cooled.index)
    return out


# ---------------------------------------------------------------------------
# Fever: cumulative incidence with a 95% CI (C4)
# ---------------------------------------------------------------------------

def fever_cif_ci(time_h, fever, died_first, grid) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Cumulative incidence of first fever on grid with a pointwise 95% CI (lifelines
    Aalen-Johansen, delta method; the curve is notebook 04b's, one per arrival year)."""
    if not np.asarray(fever).any():
        z = np.zeros(len(grid))
        return z, z, z
    code = np.where(fever, 1, np.where(died_first, 2, 0))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        aj = AalenJohansenFitter(calculate_variance=True, seed=0).fit(time_h, code, event_of_interest=1)

    def on_grid(s):
        return s.reindex(s.index.union(grid)).ffill().reindex(grid).fillna(0).to_numpy()

    cif = on_grid(aj.cumulative_density_.iloc[:, 0])
    ci = aj.confidence_interval_
    # lifelines 0.30 labels the two columns the wrong way round; take min / max instead of names.
    lo = on_grid(ci.min(axis=1)).clip(0, 1)
    hi = on_grid(ci.max(axis=1)).clip(0, 1)
    lo[cif == 0], hi[cif == 0] = 0, 0
    return cif, lo, hi
