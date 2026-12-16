"""Time of death: a date-only death_dttm (00:00 site time) is replaced by discharge_dttm."""

import pandas as pd
import pytest

from utils.death_time import death_times, is_date_only

TZ = "America/Chicago"
T0 = pd.Timestamp("2024-03-05 14:00", tz=TZ).tz_convert("UTC")   # ED arrival


def case(death_local, discharge_h, category):
    d = None if death_local is None else pd.Timestamp(death_local, tz=TZ).tz_convert("UTC")
    return {"death_dttm": d, "time_zero_dttm": T0, "discharge_h": discharge_h, "discharge_category": category}


@pytest.fixture
def times():
    cohort = pd.DataFrame([
        case("2024-03-07 00:00", 40.0, "Expired"),     # date only, 2 days later -> discharge time
        case("2024-03-06 10:00", 22.0, "Expired"),     # real clock time before discharge -> death time
        case("2024-03-05 00:00", 30.0, "Expired"),     # date only, before ED arrival -> discharge time
        case(None, 50.0, "Expired"),                    # no death_dttm -> discharge time
        case("2024-03-20 08:30", 100.0, "Home"),       # death after the stay: not in hospital
        case("2024-03-06 20:00", 25.0, "Hospice"),     # died 5 h after discharge: in hospital, death time
        case(None, 60.0, "Home"),                       # alive
    ], index=pd.Index([f"e{i}" for i in range(7)], name="encounter_id"))
    cohort["death_dttm"] = pd.to_datetime(cohort["death_dttm"], utc=True)
    return death_times(cohort, TZ)


def test_date_only_detection():
    s = pd.Series(pd.to_datetime(["2024-03-07 06:00", "2024-03-07 12:34"], utc=True))  # 00:00 and 06:34 Chicago
    assert is_date_only(s, TZ).tolist() == [True, False]


def test_in_hospital_flag_is_unchanged(times):
    assert times["in_hosp_death"].tolist() == [True, True, True, True, False, True, False]


def test_time_of_death(times):
    t = times["in_hosp_death_h"]
    assert t["e0"] == 40.0          # date only -> discharge
    assert t["e1"] == 20.0          # 10:00 next day = 20 h after 14:00 arrival
    assert t["e2"] == 30.0          # never before ED arrival
    assert t["e3"] == 50.0
    assert t["e5"] == 30.0          # 20:00 next day = 30 h (after a 25 h stay)
    assert pd.isna(t["e4"]) and pd.isna(t["e6"])


def test_any_death_uses_death_dttm_after_the_stay(times):
    a = times["death_any_h"]
    assert a["e0"] == 40.0 and a["e4"] == pytest.approx((pd.Timestamp("2024-03-20 08:30", tz=TZ) - T0).total_seconds() / 3600)
    assert pd.isna(a["e6"])
    assert (a.dropna() >= 0).all()   # no death before time zero
    assert times["death_time_source"].tolist() == [
        "discharge_dttm", "death_dttm", "discharge_dttm", "discharge_dttm", "death_dttm (after the stay)", "death_dttm", ""]
