"""The kit's shared-output layout: one subfolder per part, the audit expands a site bundle into its
parts, and notebook 12's tables cannot reveal a small year by subtraction from the cohort size."""

import importlib.util
import json

import pandas as pd
import pytest

from utils.config import OUTPUT_PARTS, PROJECT_ROOT, load_config
from utils.disclosure_specs import audit_tables, protect_tables


@pytest.fixture
def cfg(tmp_path):
    path = tmp_path / "config.json"
    path.write_text(json.dumps({
        "site_name": "TEST", "data_directory": str(tmp_path), "timezone": "America/Chicago",
        "cohort_mode": "synthetic_standin", "include_osh_transfers": False, "require_imv_primary": True,
        "temp_c_bounds": [30, 44], "fever_threshold_c": 38.0, "fever_inclusive": True,
        "landmark_hours": [24, 72], "bootstrap_reps": 10, "seed": 1, "final_dir": str(tmp_path / "final")}))
    return load_config(path)


def test_every_part_writes_to_its_own_subfolder(cfg, tmp_path):
    for part, folder in OUTPUT_PARTS.items():
        assert cfg.for_part(part).final_dir == tmp_path / "final" / folder
        assert cfg.for_part(part).final_root == cfg.final_root
    assert cfg.final_dir == tmp_path / "final" / OUTPUT_PARTS["main"]
    with pytest.raises(ValueError):
        cfg.for_part("99")


def _audit_module():
    spec = importlib.util.spec_from_file_location("d2", PROJECT_ROOT / "code" / "D2_disclosure_audit.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_audit_expands_a_site_bundle_into_its_parts(tmp_path):
    d2 = _audit_module()
    bundle = tmp_path / "SITE"
    for f in ("00-10_main_study", "12_fever_by_year"):
        (bundle / f).mkdir(parents=True)
    loose = tmp_path / "loose"
    loose.mkdir()
    (loose / "X_01b_cohort_funnel.csv").write_text("a\n1\n")
    assert d2.expand([bundle]) == [bundle / "00-10_main_study", bundle / "12_fever_by_year"]
    assert d2.expand([loose]) == [loose]


def _c5a(small="5"):
    return pd.DataFrame({"Arrival year": ["2019", "2020", "2021", "All years"],
                         "Encounters": ["200", "suppressed (n<11)" if small == "5" else small, "300", "505"],
                         "Fever AUC 0–72 h (%)": [20.0, None, 22.0, 21.0]})


def test_fever_auc_year_cannot_be_derived_from_the_total():
    # 505 - 200 - 300 = 5: the hidden year would be revealed by the all-years row.
    t = {"C5a_fever_auc_by_year": _c5a()}
    assert audit_tables(t, {"N": 505})
    out = protect_tables(t, {"N": 505})
    assert not audit_tables(out, {"N": 505})
