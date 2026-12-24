"""The same patients, stored the way CLIF 2.1 asks or in the formats some sites use: category values in lower case
('imv', 'icd10cm'), the present-on-admission flag as Y / N, IDs as decimals in some tables. Notebook 01 must build
the same cohort from both; when nobody qualifies it must say so, after writing its tables. All patients are invented.
"""

import importlib.util
import json
from datetime import timedelta
from types import SimpleNamespace

import pandas as pd
import pytest

from utils.clif_io import connect, read_table, table_exists, table_sql
from utils.codes import is_present_on_admission
from utils.config import ENV_CONFIG_OVERRIDES, ENV_CONFIG_PATH, OUTPUT_PARTS, PROJECT_ROOT, load_config

N, NOT_POA = 24, 4   # invented patients; for the last 4 the arrest code is not present on admission


def _write_site(folder, other_formats=False, diagnosis="I46.9"):
    """Everyone arrives by ED, is ventilated at 1 h, in the ICU at 2 h and discharged at 96 h."""
    ids = list(range(1, N + 1))

    def at(hours):
        return [pd.Timestamp("2024-03-01 12:00", tz="UTC") + timedelta(days=i, hours=hours) for i in range(N)]

    tables = {
        "patient": {"patient_id": ids, "sex_category": ["Female", "Male"] * (N // 2), "race_category": "White",
                    "ethnicity_category": "Non-Hispanic", "death_dttm": pd.Series(pd.NaT, range(N), "datetime64[us, UTC]")},
        "hospitalization": {"patient_id": ids, "hospitalization_id": ids, "admission_dttm": at(0),
                            "discharge_dttm": at(96), "age_at_admission": 60, "admission_type_category": "ed",
                            "discharge_category": ["Expired", "Home"] * (N // 2)},
        "adt": {"hospitalization_id": ids * 2, "in_dttm": at(0) + at(2), "out_dttm": at(2) + at(72),
                "location_category": ["ed"] * N + ["icu"] * N},
        "vitals": {"hospitalization_id": ids, "recorded_dttm": at(1), "vital_category": "temp_c", "vital_value": 36.5},
        "hospital_diagnosis": {"hospitalization_id": ids, "diagnosis_code": diagnosis, "diagnosis_code_format": "ICD10CM",
                               "poa_present": [1] * (N - NOT_POA) + [0] * NOT_POA},
        "respiratory_support": {"hospitalization_id": ids, "recorded_dttm": at(1), "device_category": "IMV"},
    }
    folder.mkdir(parents=True)
    for name, columns in tables.items():
        df = pd.DataFrame(columns)
        if other_formats:
            df = df.apply(lambda s: s.str.lower() if pd.api.types.is_string_dtype(s) else s)
            if name == "hospital_diagnosis":
                df["poa_present"] = df["poa_present"].map({1: "y", 0: "n"})
            if name in ("hospital_diagnosis", "respiratory_support", "vitals"):
                df["hospitalization_id"] = df["hospitalization_id"].astype(float)
        df.to_parquet(folder / f"clif_{name}.parquet", index=False)


@pytest.fixture
def run_01(tmp_path, monkeypatch):
    """run_01(site, **_write_site options) runs notebook 01 on that site and returns its analysis cohort."""
    def _run(site, **options):
        _write_site(tmp_path / site / "data", **options)
        template = json.loads((PROJECT_ROOT / "config" / "config_template.json").read_text(encoding="utf-8"))
        config = tmp_path / site / "config.json"
        config.write_text(json.dumps(template | {
            "site_name": site, "data_directory": str(tmp_path / site / "data"),
            "final_dir": str(tmp_path / site / "final"), "intermediate_dir": str(tmp_path / site / "work")}), encoding="utf-8")
        monkeypatch.setenv(ENV_CONFIG_PATH, str(config))
        monkeypatch.delenv(ENV_CONFIG_OVERRIDES, raising=False)
        spec = importlib.util.spec_from_file_location("nb01", PROJECT_ROOT / "code" / "01_cohort.py")
        notebook = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(notebook)
        return notebook.app.run()[1]["analysis_cohort"]
    return _run


def test_other_formats_give_the_same_cohort(run_01):
    clif, other = run_01("CLIF"), run_01("OTHER", other_formats=True)
    assert len(clif) == N - NOT_POA
    pd.testing.assert_frame_equal(other, clif)


def test_empty_cohort_stops_with_the_reason_after_the_tables_are_written(run_01, tmp_path):
    with pytest.raises(AssertionError, match="analysis cohort is empty"):
        run_01("NOARREST", diagnosis="I21.9")
    folder = tmp_path / "NOARREST" / "final" / OUTPUT_PARTS["main"]
    assert (folder / "NOARREST_01b_cohort_funnel.csv").exists()       # shows which step removed everyone


def test_present_on_admission_flag():
    yes, no = [1, 1.0, "1", "1.0", "Y", "y ", "Yes", True], [0, 0.0, "0", "N", "n", "", "U", "W", None, False]
    assert is_present_on_admission(pd.Series(yes, dtype=object)).all()
    assert not is_present_on_admission(pd.Series(no, dtype=object)).any()
    assert is_present_on_admission(pd.Series([1, None, 0])).tolist() == [True, False, False]     # stored as 1.0 / 0.0


def test_optional_table_without_a_needed_column_is_skipped(tmp_path):
    cfg = SimpleNamespace(data_directory=tmp_path)
    labs = pd.DataFrame({"hospitalization_id": ["1"], "Lab_Collect_Dttm": [pd.Timestamp("2024-03-01", tz="UTC")],
                         "lab_category": ["lactate"], "lab_value_numeric": [2.0]})
    assert not table_exists(cfg, "labs")
    labs.drop(columns="Lab_Collect_Dttm").to_parquet(tmp_path / "clif_labs.parquet")
    assert not table_exists(cfg, "labs")
    labs.to_parquet(tmp_path / "clif_labs.parquet")       # a column name in another letter case is found
    assert table_exists(cfg, "labs")


def test_decimal_ids_read_as_whole_numbers(run_01, tmp_path):
    run_01("OTHER", other_formats=True)
    cfg, con = load_config(), connect()
    kept = read_table(cfg, "vitals", ["hospitalization_id", "vital_value"], hospitalization_ids=["7"], con=con)
    assert kept["hospitalization_id"].tolist() == ["7"]
    ids = con.execute(f"SELECT DISTINCT hospitalization_id FROM {table_sql(cfg, 'vitals', ['hospitalization_id'], con)}")
    assert {i for (i,) in ids.fetchall()} == {str(i) for i in range(1, N + 1)}
