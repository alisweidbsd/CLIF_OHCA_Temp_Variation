"""Notebook 00 on a tiny made-up site (one invented patient).

Without an ED arrival there is no first or last ED month to show. The notebook must still write its tables
and then stop with the reason, not with "NaTType does not support strftime" from formatting a missing date.
"""

import importlib.util
import json

import pandas as pd
import pytest

from utils.clif_io import OPTIONAL_TABLES, REQUIRED_COLUMNS
from utils.config import ENV_CONFIG_OVERRIDES, ENV_CONFIG_PATH, OUTPUT_PARTS, PROJECT_ROOT


@pytest.fixture
def run_00(tmp_path, monkeypatch):
    """run_00(location_category, in_dttm) runs notebook 00 on a site whose only adt row holds those values."""
    def _run(location, in_dttm):
        data = tmp_path / "data"
        data.mkdir()
        for table in REQUIRED_COLUMNS.keys() - set(OPTIONAL_TABLES):
            row = {c: pd.Timestamp("2024-03-01 12:00", tz="UTC") if c.endswith("_dttm") else "1"
                   for c in REQUIRED_COLUMNS[table]}
            if table == "adt":
                row |= {"location_category": location, "in_dttm": pd.to_datetime(in_dttm, utc=True)}
            pd.DataFrame([row]).to_parquet(data / f"clif_{table}.parquet", index=False)
        template = json.loads((PROJECT_ROOT / "config" / "config_template.json").read_text(encoding="utf-8"))
        (tmp_path / "config.json").write_text(json.dumps(template | {
            "site_name": "TEST", "data_directory": str(data), "final_dir": str(tmp_path / "final"),
            "intermediate_dir": str(tmp_path / "work")}), encoding="utf-8")
        monkeypatch.setenv(ENV_CONFIG_PATH, str(tmp_path / "config.json"))
        monkeypatch.delenv(ENV_CONFIG_OVERRIDES, raising=False)
        spec = importlib.util.spec_from_file_location("nb00", PROJECT_ROOT / "code" / "00_data_checks.py")
        notebook = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(notebook)
        notebook.app.run()
    return _run


def _shared(tmp_path, name):
    return pd.read_csv(tmp_path / "final" / OUTPUT_PARTS["main"] / f"TEST_{name}.csv")


@pytest.mark.parametrize("location, in_dttm", [("emergency", "2024-03-01 12:00"), ("ed", None)])
def test_no_ed_arrivals_stops_with_the_reason_after_the_tables_are_written(run_00, tmp_path, location, in_dttm):
    with pytest.raises(AssertionError, match="No ED arrivals found"):
        run_00(location, in_dttm)
    assert set(_shared(tmp_path, "00d_data_date_span")["Value"][:2]) == {"none found"}
    found = _shared(tmp_path, "00c_mcide_category_check").query("Table == 'adt'")["Value"]
    assert location in set(found)                          # shows the site which label it uses


def test_ed_arrivals_are_reported_by_month(run_00, tmp_path):
    run_00("ed", "2024-03-01 12:00")
    assert list(_shared(tmp_path, "00d_data_date_span")["Value"][:2]) == ["2024-03", "2024-03"]
