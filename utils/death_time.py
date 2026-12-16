"""Time of death for each cohort encounter, in hours after time zero (notebooks 04 and 05).

Why: at some sites `patient.death_dttm` holds a date only, stored as 00:00:00 site time. At one
site this was a large share of the cohort's death_dttm values, and some of them fell before ED
arrival. Taking such a value as the time of death moves deaths up to a day
early, which shifts time-to-event results (04b, the 08 landmarks). For patients discharged
`Expired`, discharge_dttm is the documented time of death.

Rule (the in-hospital death *flag* is unchanged - only the *time* changes):
  * In-hospital death: discharge_category = Expired, or a death_dttm from 24 h before time zero
    to discharge + 24 h.
  * Time of an in-hospital death: death_dttm if it is a real clock time (not exactly 00:00:00
    site time) and not before time zero - for Expired patients the earlier of it and
    discharge_dttm; otherwise discharge_dttm.
  * Time of any death (30-day / overall death): the in-hospital death time, else death_dttm
    (deaths after discharge, where a date is precise enough).
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def is_date_only(ts: pd.Series, timezone: str) -> pd.Series:
    """True where a timestamp is exactly 00:00:00 in site time (a date stored without a time)."""
    local = ts.dt.tz_convert(timezone)
    return ts.notna() & (local.dt.hour == 0) & (local.dt.minute == 0) & (local.dt.second == 0)


def death_times(cohort: pd.DataFrame, timezone: str) -> pd.DataFrame:
    """Per encounter (index of `cohort`): in_hosp_death, in_hosp_death_h, death_any_h,
    death_time_source. `cohort` needs death_dttm, time_zero_dttm, discharge_h, discharge_category."""
    c = cohort
    death_h = (c["death_dttm"] - c["time_zero_dttm"]).dt.total_seconds() / 3600
    disp = c["discharge_category"].astype("string").str.strip().str.lower()
    expired = disp.eq("expired").fillna(False).astype(bool)
    in_stay = death_h.le(c["discharge_h"] + 24) & death_h.ge(-24)
    in_hosp = expired | in_stay.fillna(False)
    precise = death_h.notna() & ~is_date_only(c["death_dttm"], timezone) & death_h.ge(0)

    use_death = in_hosp & in_stay.fillna(False) & precise
    t_in = pd.Series(np.where(use_death, np.where(expired, np.fmin(death_h, c["discharge_h"]), death_h),
                              c["discharge_h"]), index=c.index).where(in_hosp)
    out = pd.DataFrame(index=c.index)
    out["in_hosp_death"] = in_hosp
    out["in_hosp_death_h"] = t_in
    out["death_any_h"] = t_in.where(in_hosp, death_h)
    out["death_time_source"] = np.select(
        [use_death, in_hosp, death_h.notna()],
        ["death_dttm", "discharge_dttm", "death_dttm (after the stay)"], default="")
    return out
