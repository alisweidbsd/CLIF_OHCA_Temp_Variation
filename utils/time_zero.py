"""Time zero (ED arrival) for each encounter.

Study rule (config time_zero_rule = "ed_or_first_vital", the default since 2026-11-05):
time zero = whichever comes first of

* the ED arrival timestamp: the earliest ADT in_dttm with location_category = 'ed', and
* the first physiologic vital sign (heart rate, SBP, DBP, MAP, SpO2, respiratory rate,
  temperature - not height / weight, which are often copied from an earlier visit with
  their old time) charted no more than time_zero_vital_lookback_min minutes (default 60)
  before that timestamp.

Vital signs charted earlier than the look-back do not move time zero; the encounter is
flagged (vital_before_lookback) because such records usually belong to an earlier part of
the stay, not to this arrival. time_zero_rule = "adt_ed" reproduces the original definition
(ADT timestamp only). Outside-hospital transfers (no ED arrival) keep the hospital
admission time.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from utils.clif_io import connect, table_sql
from utils.config import StudyConfig

PHYSIOLOGIC_VITALS = ("heart_rate", "sbp", "dbp", "map", "spo2", "respiratory_rate", "temp_c")
SOURCE_ED, SOURCE_VITAL, SOURCE_OSH = (
    "ED arrival", "first vital sign before ED arrival", "hospital admission (OSH transfer)")


def first_vitals_near_arrival(
    cfg: StudyConfig, arrivals: pd.DataFrame, encounter_map: pd.DataFrame, lookback_min: float, con=None
) -> pd.DataFrame:
    """Per encounter (index encounter_id), from its linked hospitalizations:

    first_vital_dttm       first physiologic vital (non-missing value) charted at or after
                           ED arrival - lookback_min (any time after);
    vital_before_lookback  True if any physiologic vital was charted before that.

    arrivals: columns encounter_id, ed_arrival_dttm (UTC). Aggregated inside DuckDB.
    """
    con = con or connect()
    emap = encounter_map.merge(arrivals[["encounter_id", "ed_arrival_dttm"]], on="encounter_id")
    epoch = pd.Timestamp("1970-01-01", tz="UTC")
    con.register("_arrivals", pd.DataFrame({
        "hospitalization_id": emap["hospitalization_id"].astype(str),
        "encounter_id": emap["encounter_id"].astype(str),
        "cut_ms": ((emap["ed_arrival_dttm"] - epoch).dt.total_seconds() - 60 * lookback_min) * 1000,
    }))
    cats = ", ".join(f"'{c}'" for c in PHYSIOLOGIC_VITALS)
    vitals = table_sql(cfg, "vitals", ["hospitalization_id", "recorded_dttm", "vital_category", "vital_value"], con)
    out = con.execute(f"""
        SELECT a.encounter_id,
               min(CASE WHEN epoch_ms(v.recorded_dttm) >= a.cut_ms THEN epoch_ms(v.recorded_dttm) END) AS first_ms,
               bool_or(epoch_ms(v.recorded_dttm) < a.cut_ms) AS vital_before_lookback
        FROM {vitals} v JOIN _arrivals a USING (hospitalization_id)
        WHERE v.vital_category IN ({cats}) AND v.vital_value IS NOT NULL AND v.recorded_dttm IS NOT NULL
        GROUP BY 1""").df()
    con.unregister("_arrivals")
    out["first_vital_dttm"] = pd.to_datetime(out["first_ms"], unit="ms", utc=True)
    out["vital_before_lookback"] = out["vital_before_lookback"].astype(bool)
    return out.drop(columns="first_ms").set_index("encounter_id")


def time_zero_from(
    ed_arrival: pd.Series, first_vital: pd.Series, admission: pd.Series, rule: str
) -> tuple[pd.Series, np.ndarray]:
    """(time zero, source) per encounter; all inputs share the encounter index.

    first_vital must already respect the look-back (see first_vitals_near_arrival); it only
    moves time zero when it is earlier than the ED arrival timestamp.
    """
    if rule == "adt_ed":
        use_vital = pd.Series(False, index=ed_arrival.index)
    elif rule == "ed_or_first_vital":
        use_vital = (first_vital.notna() & ed_arrival.notna() & (first_vital < ed_arrival)).astype(bool)
    else:
        raise ValueError(f"unknown time_zero_rule {rule!r}")
    time_zero = ed_arrival.where(~use_vital, first_vital).fillna(admission)
    source = np.select([use_vital.to_numpy(), ed_arrival.notna().to_numpy()], [SOURCE_VITAL, SOURCE_ED], SOURCE_OSH)
    return time_zero, source
