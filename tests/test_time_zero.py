"""Time zero = ED arrival timestamp or first vital sign (<= 60 min before it), whichever is first."""

import pandas as pd
import pytest

from utils.config import StudyConfig
from utils.time_zero import SOURCE_ED, SOURCE_OSH, SOURCE_VITAL, first_vitals_near_arrival, time_zero_from

T = lambda s: pd.Timestamp(s, tz="UTC")  # noqa: E731


def test_rule_takes_the_earlier_and_keeps_osh_admission():
    idx = ["vital_first", "ed_first", "no_vital", "osh"]
    ed = pd.Series([T("2020-01-01 10:00"), T("2020-01-01 10:00"), T("2020-01-01 10:00"), pd.NaT], index=idx)
    vital = pd.Series([T("2020-01-01 09:40"), T("2020-01-01 10:05"), pd.NaT, T("2020-01-01 08:00")], index=idx)
    adm = pd.Series([T("2020-01-01 09:00")] * 4, index=idx)
    tz, src = time_zero_from(ed, vital, adm, "ed_or_first_vital")
    assert tz.tolist() == [T("2020-01-01 09:40"), T("2020-01-01 10:00"), T("2020-01-01 10:00"), T("2020-01-01 09:00")]
    assert list(src) == [SOURCE_VITAL, SOURCE_ED, SOURCE_ED, SOURCE_OSH]
    tz_old, src_old = time_zero_from(ed, vital, adm, "adt_ed")   # original definition
    assert tz_old.tolist() == [T("2020-01-01 10:00")] * 3 + [T("2020-01-01 09:00")]
    with pytest.raises(ValueError):
        time_zero_from(ed, vital, adm, "first_vital")


def test_first_vitals_respect_lookback_and_ignore_height_weight(tmp_path):
    vitals = pd.DataFrame({
        "hospitalization_id": ["h1", "h1", "h1", "h2", "h2", "h3"],
        "recorded_dttm": [T("2020-01-01 07:00"),   # h1: 3 h before ED -> ignored, flags the encounter
                          T("2020-01-01 09:30"),   # h1: 30 min before -> first vital in window
                          T("2020-01-01 10:10"),
                          T("2020-01-01 09:50"),   # h2: weight only before ED -> not a physiologic vital
                          T("2020-01-01 10:20"),   # h2: first physiologic vital, after ED
                          T("2020-01-01 09:55")],  # h3: value missing -> ignored
        "vital_category": ["heart_rate", "spo2", "sbp", "weight_kg", "heart_rate", "map"],
        "vital_value": [80.0, 95.0, 120.0, 70.0, 90.0, None],
    })
    vitals.to_parquet(tmp_path / "clif_vitals.parquet", index=False)
    cfg = StudyConfig(site_name="TEST", data_directory=tmp_path, timezone="America/Chicago", cohort_mode="ohca_icd",
                      analysis_cohort="primary", include_osh_transfers=False, require_imv_primary=True,
                      temp_c_bounds=(30.0, 44.0), fever_threshold_c=37.7, landmark_hours=(24, 72),
                      bootstrap_reps=10, seed=1)
    emap = pd.DataFrame({"hospitalization_id": ["h1", "h2", "h3"], "encounter_id": ["e1", "e2", "e3"]})
    arrivals = pd.DataFrame({"encounter_id": ["e1", "e2", "e3"], "ed_arrival_dttm": [T("2020-01-01 10:00")] * 3})
    out = first_vitals_near_arrival(cfg, arrivals, emap, lookback_min=60)
    assert out.loc["e1", "first_vital_dttm"] == T("2020-01-01 09:30") and out.loc["e1", "vital_before_lookback"]
    assert out.loc["e2", "first_vital_dttm"] == T("2020-01-01 10:20") and not out.loc["e2", "vital_before_lookback"]
    assert "e3" not in out.index
