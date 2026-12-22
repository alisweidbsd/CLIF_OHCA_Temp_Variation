"""Checks added after the pre-distribution review (December 2026). All numbers are invented.

* site codes the audit cannot read are refused, and the audit never passes a folder it skipped;
* the audit flags a 1-10 count that is shown outright;
* 10a quarters cannot be read off 02a's per-year counts, nor 10f's patients per quarter;
* 07a: the subgroups of a split add up to all patients, so one hidden subgroup hides another;
* the pooling notebook's helpers cope with one site and with unreadable site folders.
"""

import importlib.util
import json

import numpy as np
import pandas as pd
import pytest

from utils import pooling
from utils.config import ENV_CONFIG_OVERRIDES, ENV_CONFIG_PATH, PROJECT_ROOT, load_config
from utils.disclosure_specs import audit_tables, protect_tables
from utils.outputs import small_cell_violations

BASE = {
    "site_name": "TEST", "timezone": "America/Chicago", "cohort_mode": "synthetic_standin",
    "include_osh_transfers": False, "require_imv_primary": True, "temp_c_bounds": [30, 44],
    "fever_threshold_c": 38.0, "landmark_hours": [24, 72], "bootstrap_reps": 10, "seed": 1,
}


def _config(tmp_path, monkeypatch, **changes):
    monkeypatch.delenv(ENV_CONFIG_PATH, raising=False)
    monkeypatch.delenv(ENV_CONFIG_OVERRIDES, raising=False)
    path = tmp_path / "config.json"
    path.write_text(json.dumps(BASE | {"data_directory": str(tmp_path)} | changes), encoding="utf-8")
    return load_config(path)


@pytest.mark.parametrize("name", ["Penn", "UC_DAVIS", "RUSH-1", "ucmc", "UC MC", ""])
def test_site_name_must_be_capitals_and_digits(tmp_path, monkeypatch, name):
    with pytest.raises(ValueError, match="site_name"):
        _config(tmp_path, monkeypatch, site_name=name)


def test_site_name_accepted(tmp_path, monkeypatch):
    assert _config(tmp_path, monkeypatch, site_name="RUSH1").file_prefix == "SYNTHETIC"   # synthetic mode


def test_landmarks_must_include_24_and_72(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="24 and 72"):
        _config(tmp_path, monkeypatch, landmark_hours=[48, 72])
    assert _config(tmp_path, monkeypatch, landmark_hours=[24, 48, 72]).landmark_hours == (24, 48, 72)


def _d2():
    spec = importlib.util.spec_from_file_location("d2", PROJECT_ROOT / "code" / "D2_disclosure_audit.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_audit_fails_on_files_it_cannot_read(tmp_path, capsys):
    d2 = _d2()
    part = tmp_path / "00-10_main_study"
    part.mkdir()
    pd.DataFrame({"n": [5]}).to_csv(part / "Penn_04a_fever.csv", index=False)
    assert d2.main([part]) == 1
    assert "could not be audited" in capsys.readouterr().out


def test_audit_fails_on_an_empty_folder(tmp_path):
    assert _d2().main([tmp_path]) == 1


def test_audit_flags_a_shown_small_count(tmp_path, capsys):
    d2 = _d2()
    part = tmp_path / "00-10_main_study"
    part.mkdir()
    pd.DataFrame({"Measure": ["x"], "Deaths": [7]}).to_csv(part / "SITE_09z_test.csv", index=False)
    assert d2.main([part]) == 1
    assert "shown count of 1-10" in capsys.readouterr().out


def test_count_columns_include_deaths_and_readings():
    assert small_cell_violations(pd.DataFrame({"Deaths": [7]}))
    assert small_cell_violations(pd.DataFrame({"Readings": ["7"]}))
    assert not small_cell_violations(pd.DataFrame({"Readings per hour, median [IQR]": ["3 [2–5]"]}))


# ----- 10a / 10f against 02a ----------------------------------------------------------------------

def _10a(nadir_pct, n=(40, 40, 40, 40)):
    q = [f"2019Q{i}" for i in range(1, 5)]
    return pd.DataFrame({"quarter": q, "quarter_start": ["2019-01-01"] * 4, "n": list(n),
                         "% nadir ≤ 34 °C (0–48 h)": nadir_pct, "note": [""] * 4})


def test_10a_quarter_cannot_be_read_off_02a():
    # 02a shows 2019's nadir count (52); three quarters show 15 each, so the fourth is 52 - 45 = 7.
    t = {"10a_quarterly_temp_management": _10a([37.5, 37.5, 37.5, np.nan])}
    pub = {"N": 160, "by_year": {"2019": {"Encounters": 160, "nadir": 52, "paralytic": None}}}
    assert audit_tables(t, pub)
    out = protect_tables(t, pub)
    assert audit_tables(out, pub) == []
    assert out["10a_quarterly_temp_management"]["% nadir ≤ 34 °C (0–48 h)"].isna().sum() >= 2


def _10a_with_a_small_quarter(nadir_pct):
    """The first quarter has 7 patients, so its n and every percentage are blank (cohort N = 127)."""
    return {"10a_quarterly_temp_management": _10a([np.nan, *nadir_pct], n=(pd.NA, 40, 40, 40)).astype({"n": "Int64"})}


def test_10a_small_quarter_is_not_the_cohort_minus_the_others():
    t = _10a_with_a_small_quarter([37.5, 37.5, 37.5])
    assert audit_tables(t, {"N": 127})                     # 127 - (40 + 40 + 40) = 7
    out = protect_tables(t, {"N": 127})
    assert audit_tables(out, {"N": 127}) == []
    assert out["10a_quarterly_temp_management"]["n"].isna().sum() == 2


def test_10a_small_quarter_with_a_count_of_zero_does_not_stop_the_notebook():
    # Nobody at the site had the indicator, so the small quarter's count works out as 0. That is not a
    # count of 1-10: nothing to hide (this used to raise "Cannot protect ...").
    pub = {"N": 127, "indicator_totals": {"nadir": 0}}
    out = protect_tables(_10a_with_a_small_quarter([0.0, 0.0, 0.0]), pub)
    assert audit_tables(out, pub) == []
    assert out["10a_quarterly_temp_management"]["% nadir ≤ 34 °C (0–48 h)"].tolist()[1:] == [0.0, 0.0, 0.0]


def test_10a_small_quarter_with_a_count_of_1_to_10_is_still_protected():
    pub = {"N": 127, "indicator_totals": {"nadir": 50}}    # 50 - (15 + 15 + 15) = 5 in the small quarter
    t = _10a_with_a_small_quarter([37.5, 37.5, 37.5])
    assert any("nadir" in line for line in audit_tables(t, pub))
    out = protect_tables(t, pub)
    assert audit_tables(out, pub) == []


def _10f(survived, died, all_n):
    rows = []
    for period, bin_ in [*[(f"2019Q{i}", "Quarter") for i in range(1, 5)], ("2019", "Year")]:
        k = int(period[-1]) - 1 if bin_ == "Quarter" else 4
        for group, n in (("All patients", all_n[k]), ("Survived to discharge", survived[k]),
                         ("Died in hospital", died[k])):
            rows.append({"time_bin": bin_, "period": period, "window": "0–72 h", "group": group, "n": n,
                         "median_c": 36.5, "ci_low": 36.0, "ci_high": 37.0, "note": ""})
    return pd.DataFrame(rows).astype({"n": "Int64"})


def test_10f_quarters_add_up_to_the_year():
    # Survivors: 20 + 20 + 20 + hidden = 66 shown for the year -> the hidden quarter is 6.
    f = _10f(survived=[20, 20, 20, pd.NA, 66], died=[20, 20, 20, 34, 94], all_n=[40, 40, 40, 40, 160])
    t = {"10f_mean_temp_by_survival": f}
    assert audit_tables(t, {})
    out = protect_tables(t, {})
    assert audit_tables(out, {}) == []


def test_10f_links_to_10a_mortality():
    # 10a hides one quarter's mortality; 10f shows that quarter's deaths: the link must be protected.
    a = _10a([50.0] * 4).assign(**{"In-hospital mortality (%)": [50.0, 50.0, 50.0, np.nan]})
    f = _10f(survived=[20, 20, 20, pd.NA, pd.NA], died=[20, 20, 20, 34, pd.NA], all_n=[40, 40, 40, 40, 160])
    t = {"10a_quarterly_temp_management": a, "10f_mean_temp_by_survival": f}
    pub = {"N": 160, "indicator_totals": {"death": 94}}
    assert audit_tables(t, pub)
    assert audit_tables(protect_tables(t, pub), pub) == []


# ----- 07a ------------------------------------------------------------------------------------------

def test_07a_hidden_subgroup_hides_its_complement():
    rows = []
    for hour in (0, 1):
        for sg, lvl, n in (("All patients", "All patients", 100), ("TTM proxy: continuous paralytic",
                                                                    "No continuous paralytic", 95),
                           ("TTM proxy: continuous paralytic", "Continuous paralytic ≤ 72 h", pd.NA)):
            rows.append({"outcome": "In-hospital death (primary)", "subgrouping": sg, "subgroup": lvl,
                         "group": "Died in hospital", "hour": hour, "n": n, "median": 36.0, "note": ""})
    t = {"07a_hourly_median_temp_by_outcome": pd.DataFrame(rows).astype({"n": "Int64"})}
    assert audit_tables(t, {})                       # 100 - 95 = 5 paralytic patients
    out = protect_tables(t, {})["07a_hourly_median_temp_by_outcome"]
    assert audit_tables({"07a_hourly_median_temp_by_outcome": out}, {}) == []
    assert out.loc[out["subgroup"] == "All patients", "n"].notna().all()     # the total stays
    assert out.loc[out["subgroup"] == "No continuous paralytic", "n"].isna().all()
    assert out["median"].notna().all()                                       # medians stay


# ----- pooling --------------------------------------------------------------------------------------

def test_pool_curves_with_one_site_is_empty_but_numeric():
    curves = pd.DataFrame({"site": ["A", "A"], "arrival_year": ["All years"] * 2, "hour": [0, 1],
                           "cif": [0.0, 0.1], "se": [0.0, 0.01], "n0": [100, 100], "at_risk": [100, 90]})
    pooled = pooling.pool_curves(curves)
    assert pooled.empty
    assert pd.api.types.is_float_dtype(pooled["lo"]) and pd.api.types.is_float_dtype(pooled["cif"])
    auc = pooling.pool_auc(pd.DataFrame({"site": ["A"], "arrival_year": ["2019"], "n": [100], "auc": [30.0],
                                         "lo": [28.0], "hi": [32.0], "se": [1.0]}))
    assert auc.empty and pd.api.types.is_float_dtype(auc["hi"])


def test_unreadable_site_folders_are_reported(tmp_path):
    (tmp_path / "Penn").mkdir()
    pd.DataFrame({"x": [1]}).to_csv(tmp_path / "Penn" / "Penn_04b_fever.csv", index=False)
    (tmp_path / "RUSH1").mkdir()
    pd.DataFrame({"x": [1]}).to_csv(tmp_path / "RUSH1" / "RUSH1_04b_fever.csv", index=False)
    assert pooling.unreadable_sites(tmp_path) == ["Penn"]
    assert list(pooling.load_sites(tmp_path)) == ["RUSH1"]
