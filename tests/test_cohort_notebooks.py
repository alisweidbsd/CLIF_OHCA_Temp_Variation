"""Notebooks 00 and 01, run on a tiny made-up site (24 invented patients).

* a site that stores category values in lower case ('imv', 'expired', 'icd10cm') gets the same cohort
  as a site using the CLIF 2.1 spelling;
* no ED arrivals (00) or an empty cohort (01) stop with the reason, after the tables that explain it
  are written - not with "NaTType does not support strftime" from formatting a missing date.
"""

import importlib.util
import json
from datetime import timedelta

import pandas as pd
import pytest

from utils.config import ENV_CONFIG_OVERRIDES, ENV_CONFIG_PATH, OUTPUT_PARTS, PROJECT_ROOT

N = 24


def _write_site(folder, lower_case=False, ed="ed", diagnosis="I46.9"):
    """Every required CLIF table: N patients arrive by ED, are ventilated at 1 h and in the ICU at 2 h."""
    ids = [str(i + 1) for i in range(N)]

    def at(hours):
        return [pd.Timestamp("2024-03-01 12:00", tz="UTC") + timedelta(days=i, hours=hours) for i in range(N)]

    tables = {
        "patient": {"patient_id": ids, "sex_category": ["Female", "Male"] * (N // 2), "race_category": ["White"] * N,
                    "ethnicity_category": ["Non-Hispanic"] * N,
                    "death_dttm": pd.Series(pd.NaT, range(N), "datetime64[us, UTC]")},
        "hospitalization": {"patient_id": ids, "hospitalization_id": ids, "admission_dttm": at(0),
                            "discharge_dttm": at(96), "age_at_admission": [60] * N,
                            "admission_type_category": ["ed"] * N,
                            "discharge_category": ["Expired", "Home"] * (N // 2)},
        "adt": {"hospitalization_id": ids * 2, "in_dttm": at(0) + at(2), "out_dttm": at(2) + at(72),
                "location_category": [ed] * N + ["icu"] * N},
        "vitals": {"hospitalization_id": ids, "recorded_dttm": at(1), "vital_category": ["temp_c"] * N,
                   "vital_value": [36.5] * N},
        "hospital_diagnosis": {"hospitalization_id": ids, "diagnosis_code": [diagnosis] * N,
                               "diagnosis_code_format": ["ICD10CM"] * N, "poa_present": [1] * N},
        "respiratory_support": {"hospitalization_id": ids, "recorded_dttm": at(1), "device_category": ["IMV"] * N},
        "patient_assessments": {"hospitalization_id": ids, "recorded_dttm": at(1),
                                "assessment_category": ["gcs_total"] * N, "numerical_value": [3.0] * N},
        "medication_admin_continuous": {"hospitalization_id": ids, "admin_dttm": at(1),
                                        "med_category": ["norepinephrine"] * N, "med_dose": [0.1] * N,
                                        "mar_action_group": ["administered"] * N},
    }
    folder.mkdir()
    for name, columns in tables.items():
        df = pd.DataFrame(columns)
        if lower_case:
            df = df.apply(lambda s: s.str.lower() if s.dtype == object else s)
        df.to_parquet(folder / f"clif_{name}.parquet", index=False)


@pytest.fixture
def run(tmp_path, monkeypatch):
    """run(notebook, site name, **_write_site options) -> (the notebook's variables, its shared folder)."""
    def _run(notebook, site, **options):
        root = tmp_path / site
        if not root.exists():
            root.mkdir()
            _write_site(root / "data", **options)
            (root / "config.json").write_text(json.dumps({
                "site_name": site, "data_directory": str(root / "data"), "timezone": "America/New_York",
                "cohort_mode": "ohca_icd", "include_osh_transfers": False, "require_imv_primary": True,
                "temp_c_bounds": [30, 44], "fever_threshold_c": 38.0, "landmark_hours": [24, 72],
                "bootstrap_reps": 10, "seed": 1, "trial_dates": [{"date": "2021-06-17", "label": "TTM2"}],
                "final_dir": str(root / "final"), "intermediate_dir": str(root / "work")}), encoding="utf-8")
        monkeypatch.setenv(ENV_CONFIG_PATH, str(root / "config.json"))
        monkeypatch.delenv(ENV_CONFIG_OVERRIDES, raising=False)
        spec = importlib.util.spec_from_file_location("notebook", PROJECT_ROOT / "code" / notebook)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module.app.run()[1], root / "final" / OUTPUT_PARTS["main"]
    return _run


def test_lower_case_site_gets_the_same_cohort(run):
    cohorts = {}
    for site, lower_case in (("CLIF", False), ("LOWER", True)):
        run("00_data_checks.py", site, lower_case=lower_case)
        cohorts[site] = run("01_cohort.py", site)[0]["analysis_cohort"]
    assert len(cohorts["CLIF"]) == N
    pd.testing.assert_frame_equal(cohorts["LOWER"], cohorts["CLIF"])


def test_no_ed_arrivals_stops_with_the_reason_after_the_tables_are_written(run, tmp_path):
    with pytest.raises(AssertionError, match="No ED arrivals found"):
        run("00_data_checks.py", "NOED", ed="emergency")
    folder = tmp_path / "NOED" / "final" / OUTPUT_PARTS["main"]
    values = pd.read_csv(folder / "NOED_00c_mcide_category_check.csv").query("Table == 'adt'")["Value"]
    assert "emergency" in set(values)                      # the table that shows the site what to map
    span = pd.read_csv(folder / "NOED_00d_data_date_span.csv").set_index("Measure")["Value"]
    assert span["First ED arrival (month, site time)"] == "none found"


def test_empty_cohort_stops_with_the_reason_after_the_tables_are_written(run, tmp_path):
    with pytest.raises(AssertionError, match="analysis cohort is empty"):
        run("01_cohort.py", "NOARREST", diagnosis="I21.9")
    folder = tmp_path / "NOARREST" / "final" / OUTPUT_PARTS["main"]
    assert (folder / "NOARREST_01b_cohort_funnel.csv").exists()
    settings = pd.read_csv(folder / "NOARREST_01a_cohort_definition.csv").set_index("Setting")["Value"]
    assert settings["Study period (ED arrivals in cohort)"].startswith("no patients")
