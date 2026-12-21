"""Category values in another letter case ('imv', 'female', 'icd10cm') are read as the CLIF 2.1
spelling, and column names are matched in any case (utils/clif_io.py)."""

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from utils.clif_io import (
    _canonical_source,
    connect,
    mcide_permissible_values,
    read_table,
    table_schema,
    table_sql,
)
from utils.config import StudyConfig


def _cfg(data_dir):
    return StudyConfig(site_name="TEST", data_directory=data_dir, timezone="America/Chicago",
                       cohort_mode="ohca_icd", analysis_cohort="primary", include_osh_transfers=False,
                       require_imv_primary=True, temp_c_bounds=(30.0, 44.0), fever_threshold_c=37.7,
                       landmark_hours=(24, 72), bootstrap_reps=10, seed=1)


def _write(path, columns):
    pq.write_table(pa.table(columns), path)


def test_lowercase_device_category_is_read_as_clif_and_found_by_where(tmp_path):
    _write(tmp_path / "clif_respiratory_support.parquet", {
        "hospitalization_id": ["1", "2", "3", "4"],
        "device_category": ["imv", " IMV ", "room air", "Ventilator-ish"],
    })
    df = read_table(_cfg(tmp_path), "respiratory_support", ["hospitalization_id", "device_category"])
    assert df["device_category"].tolist() == ["IMV", "IMV", "Room Air", "Ventilator-ish"]  # unknown kept
    imv = read_table(_cfg(tmp_path), "respiratory_support", ["hospitalization_id"],
                     where="device_category = 'IMV'")
    assert imv["hospitalization_id"].tolist() == ["1", "2"]


def test_sex_discharge_and_code_format_values(tmp_path):
    _write(tmp_path / "clif_patient.parquet", {
        "patient_id": ["1", "2", "3"], "sex_category": ["female", "MALE", None]})
    _write(tmp_path / "clif_hospitalization.parquet", {
        "hospitalization_id": ["1", "2", "3"], "discharge_category": [" EXPIRED ", "hospice", "home"]})
    _write(tmp_path / "clif_hospital_diagnosis.parquet", {
        "hospitalization_id": ["1", "2", "3"],
        "diagnosis_code_format": ["icd10cm", "ICD-10-CM", "icd9"]})
    cfg = _cfg(tmp_path)
    sex = read_table(cfg, "patient", ["patient_id", "sex_category"])["sex_category"]
    assert sex.tolist()[:2] == ["Female", "Male"] and pd.isna(sex.iloc[2])
    assert read_table(cfg, "hospitalization", ["discharge_category"])["discharge_category"].tolist() == [
        "Expired", "Hospice", "Home"]
    # '-' and '.' are ignored in *_code_format columns; 'icd9' is not a CLIF value and stays as it is.
    assert read_table(cfg, "hospital_diagnosis", ["diagnosis_code_format"])[
        "diagnosis_code_format"].tolist() == ["ICD10CM", "ICD10CM", "icd9"]


def test_table_sql_returns_clif_spelling(tmp_path):
    _write(tmp_path / "clif_hospitalization.parquet", {
        "patient_id": ["1", "2"], "discharge_category": ["expired", "Expired"]})
    con = connect()
    sub = table_sql(_cfg(tmp_path), "hospitalization", ["patient_id", "discharge_category"], con)
    n = con.execute(f"SELECT count(*) FROM {sub} WHERE discharge_category = 'Expired'").fetchone()[0]
    assert n == 2


def test_files_already_in_clif_spelling_are_read_with_the_plain_query(tmp_path):
    path = tmp_path / "clif_respiratory_support.parquet"
    _write(path, {"hospitalization_id": ["1"], "device_category": ["IMV"]})
    con = connect()
    schema = table_schema(con, path)
    src = _canonical_source(con, path, "respiratory_support", schema, ["device_category"])
    assert src == "read_parquet(?)"


def test_only_columns_the_query_uses_are_rewritten(tmp_path):
    path = tmp_path / "clif_respiratory_support.parquet"
    _write(path, {"hospitalization_id": ["1"], "device_category": ["imv"], "mode_category": ["x"]})
    con = connect()
    schema = table_schema(con, path)
    assert _canonical_source(con, path, "respiratory_support", schema, ["hospitalization_id"]) == "read_parquet(?)"
    assert "CASE" in _canonical_source(con, path, "respiratory_support", schema, ["hospitalization_id"],
                                       where="device_category = 'IMV'")


def test_mixed_case_column_names_are_found(tmp_path):
    _write(tmp_path / "clif_patient.parquet", {
        "Patient_ID": ["1", "2"], "Sex_Category": ["female", "Male"]})
    df = read_table(_cfg(tmp_path), "patient", ["patient_id", "sex_category"],
                    where="sex_category = 'Female'")
    assert list(df.columns) == ["patient_id", "sex_category"]
    assert df["patient_id"].tolist() == ["1"] and df["sex_category"].tolist() == ["Female"]
    assert df["patient_id"].dtype == "string"


def test_permissible_values_for_a_table_without_a_clifpy_schema_is_none():
    assert mcide_permissible_values("key_icu_orders", "anything") is None
    assert "IMV" in mcide_permissible_values("respiratory_support", "device_category")
