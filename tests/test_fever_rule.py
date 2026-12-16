"""Fever rule: '> threshold' by default, '>= threshold' with inclusive=True (the study's fever_inclusive setting)."""

import pandas as pd

from utils.temp_features import band_labels, is_fever, temperature_band, time_in_band, time_to_first_fever


def test_default_is_strictly_above_and_inclusive_counts_the_threshold():
    v = pd.Series([37.9, 38.0, 38.1])
    assert is_fever(v, 38.0).tolist() == [False, False, True]
    assert is_fever(v, 38.0, inclusive=True).tolist() == [False, True, True]


def test_time_to_first_fever_inclusive():
    temps = pd.DataFrame({"encounter_id": ["a", "a", "b"], "hours": [2.0, 5.0, 3.0],
                          "vital_value": [38.0, 38.4, 37.9]})
    end = pd.Series({"a": 72.0, "b": 72.0})
    strict = time_to_first_fever(temps, end, 38.0).set_index("encounter_id")
    incl = time_to_first_fever(temps, end, 38.0, inclusive=True).set_index("encounter_id")
    assert strict.loc["a", "fever_time_h"] == 5.0 and incl.loc["a", "fever_time_h"] == 2.0
    assert not strict.loc["b", "fever_event"] and not incl.loc["b", "fever_event"]


def test_band_edges_follow_the_rule():
    v = pd.Series([37.6, 38.0, 38.2, None])
    assert band_labels(38.0)[-1] == ">38" and band_labels(38.0, inclusive=True)[-1] == "≥38"
    assert temperature_band(v, 38.0).tolist()[:3] == ["37.5–38", "37.5–38", ">38"]
    assert temperature_band(v, 38.0, inclusive=True).tolist()[:3] == ["37.5–38", "≥38", "≥38"]
    assert temperature_band(v, 38.0).iloc[3] is None


def test_time_in_band_inclusive_columns():
    hourly = pd.DataFrame({"encounter_id": ["a", "a"], "hour": [0, 1], "median": [37.0, 38.0]})
    out = time_in_band(hourly, 38.0, inclusive=True).set_index("encounter_id")
    assert out.loc["a", "pct_time_≥38"] == 50.0 and out.loc["a", "pct_time_36–37.5"] == 50.0
