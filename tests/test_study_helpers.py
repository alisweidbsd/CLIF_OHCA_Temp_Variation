"""Unit tests on small hand-built tables (no CLIF data needed)."""

import numpy as np
import pandas as pd
import pytest

from utils.clif_io import resolve_table_path
from utils.codes import flag_code_paths
from utils.config import assign_era
from utils.outputs import fmt_n_pct, small_cell_violations, suppress_small
from utils.temp_features import (
    hourly_bins,
    landmark_frame,
    nadir,
    sustained_low,
    temperature_band,
    tertiles,
    time_to_first_fever,
    variability_metrics,
)


# --- cohort codes ----------------------------------------------------------

def test_cardiac_arrest_codes_require_poa_and_ignore_dots():
    dx = pd.DataFrame({
        "hospitalization_id": ["a", "b", "c", "d", "e"],
        "diagnosis_code": ["I46.9", "I469", "427.5", "I46.9", "I21.4"],
        "diagnosis_code_format": ["ICD10CM", "ICD-10-CM", "ICD9CM", "ICD10CM", "ICD10CM"],
        "poa_present": [1, 1, 1, 0, 1],
    })
    flags = flag_code_paths(dx).set_index("hospitalization_id")
    assert flags.loc["a", "cardiac_arrest"]
    assert flags.loc["b", "cardiac_arrest"]           # no dot, hyphenated format
    assert flags.loc["c", "cardiac_arrest_ICD9CM"]    # ICD-9 427.5
    assert "d" not in flags.index                     # not present on admission
    assert not flags.loc["e", "cardiac_arrest"]       # MI is not arrest


def test_expanded_code_paths():
    dx = pd.DataFrame({
        "hospitalization_id": ["v", "g"],
        "diagnosis_code": ["I49.01", "348.1"],
        "diagnosis_code_format": ["ICD10CM", "ICD9CM"],
        "poa_present": [1, 1],
    })
    flags = flag_code_paths(dx).set_index("hospitalization_id")
    assert flags.loc["v", "vf_vfl"] and not flags.loc["v", "cardiac_arrest"]
    assert flags.loc["g", "anoxic_brain_injury"]


# --- file resolver -----------------------------------------------------------

def test_resolver_does_not_confuse_patient_tables(tmp_path):
    for name in ["clif_patient.parquet", "clif_patient_assessments.parquet",
                 "clif_vitals_2.1_beta.parquet", "clif_labs_2.1_concept.parquet"]:
        (tmp_path / name).touch()
    assert resolve_table_path(tmp_path, "patient").name == "clif_patient.parquet"
    assert resolve_table_path(tmp_path, "vitals").name == "clif_vitals_2.1_beta.parquet"
    assert resolve_table_path(tmp_path, "labs").name == "clif_labs_2.1_concept.parquet"
    with pytest.raises(FileNotFoundError):
        resolve_table_path(tmp_path, "adt")


def test_resolver_is_case_insensitive_and_explains_misses(tmp_path):
    (tmp_path / "CLIF_Hospitalization.parquet").touch()
    (tmp_path / "patient.parquet").touch()          # missing the clif_ prefix
    (tmp_path / "tables").mkdir()
    assert resolve_table_path(tmp_path, "hospitalization").name == "CLIF_Hospitalization.parquet"
    with pytest.raises(FileNotFoundError, match=r"patient\.parquet.*Subfolders: tables/"):
        resolve_table_path(tmp_path, "patient")


def _cfg_for(data_dir):
    from utils.config import StudyConfig
    return StudyConfig(site_name="TEST", data_directory=data_dir, timezone="America/Chicago",
                       cohort_mode="ohca_icd", analysis_cohort="primary", include_osh_transfers=False,
                       require_imv_primary=True, temp_c_bounds=(30.0, 44.0), fever_threshold_c=37.7,
                       landmark_hours=(24, 72), bootstrap_reps=10, seed=1)


def test_read_table_makes_every_dttm_utc(tmp_path):
    import duckdb
    from utils.clif_io import read_table
    duckdb.execute(f"""
        COPY (SELECT 123::BIGINT AS hospitalization_id,
                     TIMESTAMPTZ '2020-01-01 12:00:00+00' AS utc_dttm,
                     TIMESTAMP '2020-01-01 06:00:00' AS naive_dttm,
                     CAST(TIMESTAMP '2020-01-01 06:00:00' AS TIMESTAMP_NS) AS naive_ns_dttm,
                     DATE '2020-01-01' AS date_dttm)
        TO '{tmp_path / "clif_hospitalization.parquet"}' (FORMAT parquet)""")
    df = read_table(_cfg_for(tmp_path), "hospitalization")
    assert df["hospitalization_id"].dtype == "string"
    for col in ["utc_dttm", "naive_dttm", "naive_ns_dttm", "date_dttm"]:
        assert str(df[col].dt.tz) == "UTC", col
    assert df["utc_dttm"][0] == pd.Timestamp("2020-01-01 12:00", tz="UTC")
    assert df["naive_dttm"][0] == pd.Timestamp("2020-01-01 12:00", tz="UTC")     # 06:00 Chicago (CST)
    assert df["naive_ns_dttm"][0] == pd.Timestamp("2020-01-01 12:00", tz="UTC")
    assert df["date_dttm"][0] == pd.Timestamp("2020-01-01 06:00", tz="UTC")      # local midnight


def test_read_table_keeps_zone_on_nanosecond_utc(tmp_path):
    # DuckDB 2.0 reports these as TIMESTAMPTZ_NS and would hand them to pandas without a zone.
    import pyarrow as pa
    import pyarrow.parquet as pq
    from utils.clif_io import read_table
    ts = pd.Timestamp("2020-07-01 12:00", tz="UTC")
    pq.write_table(pa.table({
        "hospitalization_id": ["1"],
        "admission_dttm": pa.array([ts.value], type=pa.timestamp("ns", tz="UTC")),
    }), tmp_path / "clif_hospitalization.parquet")
    df = read_table(_cfg_for(tmp_path), "hospitalization")
    assert df["admission_dttm"][0] == ts   # same instant, not shifted by the site zone


def test_table_sql_allows_interval_math_on_nanosecond_utc(tmp_path):
    import duckdb
    import pyarrow as pa
    import pyarrow.parquet as pq
    from utils.clif_io import connect, table_sql
    ts = pd.Timestamp("2020-07-01 12:00", tz="UTC")
    pq.write_table(pa.table({
        "patient_id": pa.array([7], type=pa.int64()),
        "discharge_dttm": pa.array([ts.value], type=pa.timestamp("ns", tz="UTC")),
    }), tmp_path / "clif_hospitalization.parquet")
    con = connect()
    sub = table_sql(_cfg_for(tmp_path), "hospitalization", ["patient_id", "discharge_dttm"], con)
    pid, plus_day = con.execute(f"SELECT patient_id, discharge_dttm + INTERVAL 1 DAY FROM {sub}").fetchone()
    assert pid == "7"
    assert plus_day.isoformat() == "2020-07-02T12:00:00+00:00"
    with pytest.raises(duckdb.BinderException):   # what failed at the site before the fix
        con.execute(f"SELECT discharge_dttm + INTERVAL 1 DAY FROM read_parquet('{tmp_path / 'clif_hospitalization.parquet'}')")


def test_read_table_rejects_text_dttm(tmp_path):
    import duckdb
    from utils.clif_io import read_table
    duckdb.execute(f"""COPY (SELECT 1 AS hospitalization_id, '2020-01-01 06:00' AS admission_dttm)
                       TO '{tmp_path / "clif_hospitalization.parquet"}' (FORMAT parquet)""")
    with pytest.raises(TypeError, match="admission_dttm.*VARCHAR"):
        read_table(_cfg_for(tmp_path), "hospitalization")


def test_resolver_rejects_ambiguous_files(tmp_path):
    (tmp_path / "clif_adt.parquet").touch()
    (tmp_path / "clif_adt_2.1_beta.parquet").touch()
    with pytest.raises(ValueError):
        resolve_table_path(tmp_path, "adt")


# --- temperature metrics -----------------------------------------------------

def _temps(values, hours, enc="e1"):
    return pd.DataFrame({"encounter_id": enc, "hours": hours, "vital_value": values})


def test_hourly_bins_use_median_within_hour():
    t = _temps([36.0, 37.0, 38.0, 35.0], [0.1, 0.5, 0.9, 1.2])
    h = hourly_bins(t, end_h=24)
    assert h.loc[h.hour == 0, "median"].item() == 37.0
    assert h.loc[h.hour == 0, "n"].item() == 3


def test_variability_known_sequence():
    # hourly medians 36, 37, 36 at hours 0, 1, 3 -> |1| + |1| over 3 h elapsed
    t = _temps([36.0, 37.0, 36.0], [0.0, 1.0, 3.0])
    m = variability_metrics(t, end_h=24).iloc[0]
    assert m["arv_c_per_h"] == pytest.approx(2 / 3)
    assert m["sd_c"] == pytest.approx(np.std([36, 37, 36], ddof=1))
    assert m["cv_pct"] == pytest.approx(m["sd_c"] / np.mean([36, 37, 36]) * 100)
    assert m["readings_per_hour"] == pytest.approx(3 / 4)


def test_variability_needs_three_hours():
    m = variability_metrics(_temps([36.0, 37.0], [0.0, 1.0]), end_h=24).iloc[0]
    assert np.isnan(m["sd_c"]) and np.isnan(m["arv_c_per_h"])


def test_nadir_first_24h_only():
    t = _temps([36.0, 33.5, 33.5, 31.0], [1.0, 5.0, 6.0, 30.0])
    n = nadir(t, end_h=24).iloc[0]
    assert n["nadir_c"] == 33.5 and n["hours_to_nadir"] == 5.0


def test_time_to_fever_event_and_censoring():
    t = pd.concat([
        _temps([37.0, 37.8], [1.0, 10.0], "febrile"),
        _temps([37.7, 37.0], [2.0, 3.0], "at_threshold"),   # 37.7 is not > 37.7
        _temps([38.5], [50.0], "fever_after_discharge"),
    ])
    end = pd.Series({"febrile": 100.0, "at_threshold": 100.0, "fever_after_discharge": 40.0})
    f = time_to_first_fever(t, end, threshold=37.7).set_index("encounter_id")
    assert f.loc["febrile", "fever_event"] and f.loc["febrile", "fever_time_h"] == 10.0
    assert not f.loc["at_threshold", "fever_event"] and f.loc["at_threshold", "fever_time_h"] == 72
    assert not f.loc["fever_after_discharge", "fever_event"]
    assert f.loc["fever_after_discharge", "fever_time_h"] == 40.0


def test_temperature_bands_edges():
    b = temperature_band(pd.Series([31.9, 32.0, 36.0, 37.7, 37.71]), threshold=37.7)
    assert list(b) == ["<32", "32–34", "36–37.5", "37.5–37.7", ">37.7"]


def test_landmark_excludes_early_events_and_discharges():
    df = pd.DataFrame({
        "encounter_id": ["early_death", "early_discharge", "discharged_then_died", "late_death", "alive"],
        "event_h": [10.0, np.nan, 216.0, 100.0, np.nan],
        "discharge_h": [10.0, 20.0, 20.0, 100.0, 200.0],
    })
    all_rows, kept = landmark_frame(df, landmark_h=24)
    reasons = all_rows.set_index("encounter_id")["lm_excluded"]
    assert reasons["early_death"] == "event before landmark"
    assert reasons["early_discharge"] == "discharged before landmark"
    # Discharged before the landmark and died later (a 30-day death): excluded like any early
    # discharge, so who is kept does not depend on the outcome.
    assert reasons["discharged_then_died"] == "discharged before landmark"
    kept = kept.set_index("encounter_id")
    assert kept.loc["late_death", "lm_event"] and kept.loc["late_death", "lm_time_h"] == 76
    assert not kept.loc["alive", "lm_event"] and kept.loc["alive", "lm_time_h"] == 720 - 24


def test_sustained_low_needs_six_hours_in_first_24h():
    hourly = pd.DataFrame({
        "encounter_id": ["cooled"] * 6 + ["brief"] * 5 + ["late"] * 6,
        "hour": list(range(6)) + list(range(5)) + list(range(24, 30)),
        "median": [33.0] * 6 + [33.5] * 5 + [33.0] * 6,
    })
    s = sustained_low(hourly)
    assert s.get("cooled", False)
    assert not s.get("brief", False)   # only 5 h
    assert not s.get("late", False)    # after 24 h


def test_tertiles_equal_sized():
    t = tertiles(pd.Series([1, 1, 1, 2, 2, 2, 3, 3, 3.0]))
    assert t.value_counts().tolist() == [3, 3, 3]


# --- eras --------------------------------------------------------------------

def test_assign_era():
    trials = ({"date": "2013-11-17", "label": "TTM1"}, {"date": "2021-06-17", "label": "TTM2"})
    dates = pd.Series(pd.to_datetime(["2010-01-01", "2013-11-17", "2022-01-01"]).tz_localize("America/Chicago"))
    assert list(assign_era(dates, trials).astype(str)) == ["Before TTM1", "After TTM1", "After TTM2"]


# --- small-cell protection ----------------------------------------------------

def test_small_cells_are_formatted_and_detected():
    assert fmt_n_pct(5, 100) == "<11 (—)"
    assert fmt_n_pct(50, 100) == "50 (50.0%)"
    bad = pd.DataFrame({"Variable": ["x"], "Overall": ["7 (3.0%)"]})
    assert small_cell_violations(bad)
    ok = pd.DataFrame({"Variable": ["x"], "Overall": ["<11 (—)"], "Median": ["36.9 [36.5–37.3]"]})
    assert not small_cell_violations(ok)


def test_suppress_small_blanks_stats():
    df = pd.DataFrame({"hour": [0, 1], "n": [5, 50], "median": [36.0, 37.0]})
    out = suppress_small(df, ["n"], ["median"])
    assert np.isnan(out.loc[0, "median"]) and out.loc[1, "median"] == 37.0
    assert not small_cell_violations(out.drop(columns="note"))
