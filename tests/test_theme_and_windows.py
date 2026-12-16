"""Colour rules (TTM blue / not TTM red) and the window-start option of the TTM proxies."""

import pandas as pd

from utils import theme
from utils.temp_features import nadir, sustained_low


def test_ttm_labels_get_blue_and_come_first():
    domain, colors = theme.group_colors(["Not TTM proxy (< 6 h)", "TTM proxy (≥ 6 h ≤ 34 °C)"])
    assert domain == ["TTM proxy (≥ 6 h ≤ 34 °C)", "Not TTM proxy (< 6 h)"]
    assert colors == [theme.LAKE, theme.MAROON]


def test_nadir_and_paralytic_labels():
    d, c = theme.group_colors(["> 34 °C", "≤ 34 °C", "No continuous paralytic", "Continuous paralytic ≤ 72 h"])
    assert dict(zip(d, c)) == {"≤ 34 °C": theme.LAKE, "Continuous paralytic ≤ 72 h": theme.LAKE,
                               "> 34 °C": theme.MAROON, "No continuous paralytic": theme.MAROON}


def test_other_labels_use_fixed_roles_then_categorical_order():
    d, c = theme.group_colors(["Survived to discharge", "Died in hospital", "Fever", "T1 (lowest)", "T2"])
    m = dict(zip(d, c))
    assert m["Survived to discharge"] == theme.SURVIVED_COLOR and m["Died in hospital"] == theme.DIED_COLOR
    assert m["Fever"] == theme.FEVER_COLOR
    assert [m["T1 (lowest)"], m["T2"]] == theme.CATEGORICAL[:2]


def test_years_keep_calendar_order():
    d, c = theme.year_colors([2020, 2018, 2019])
    assert d == ["2018", "2019", "2020"] and c == theme.YEAR_COLORS[:3]


HOURLY = pd.DataFrame({"encounter_id": ["a"] * 10 + ["b"] * 10,
                       "hour": list(range(10)) * 2,
                       "median": [33.0] * 10 + [33.0] * 3 + [37.0] * 7})
TEMPS = pd.DataFrame({"encounter_id": ["a", "a", "b", "b"], "hours": [0.5, 13.0, 1.0, 14.0],
                      "vital_value": [33.5, 36.0, 37.0, 33.8]})


def test_start_h_default_reproduces_previous_behaviour():
    assert list(sustained_low(HOURLY, end_h=48).index) == ["a"]
    assert nadir(TEMPS, end_h=48).set_index("encounter_id")["nadir_c"].to_dict() == {"a": 33.5, "b": 33.8}


def test_start_h_drops_early_hours():
    # 'a' has 10 cold hours from hour 0; counted from hour 5 only 5 remain (< 6)
    assert sustained_low(HOURLY, end_h=48, start_h=5).empty
    n = nadir(TEMPS, end_h=48, start_h=12).set_index("encounter_id")["nadir_c"].to_dict()
    assert n == {"a": 36.0, "b": 33.8}

