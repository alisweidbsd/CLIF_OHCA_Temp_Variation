"""Notebook 12 helpers: TTM-proxy flags over a window starting after time zero."""

import pandas as pd

from utils import fever_by_year as fever


def test_window_flags_from_12h_drop_arrival_cold():
    hourly = pd.DataFrame({"encounter_id": ["a"] * 8 + ["b"] * 20, "hour": list(range(8)) + list(range(20)),
                           "median": [33.0] * 8 + [37.0] * 4 + [33.0] * 16})
    temps = hourly.rename(columns={"hour": "hours", "median": "vital_value"})
    f0 = fever.window_flags(temps, hourly, ["a", "b"], 0, 48, 34)
    f12 = fever.window_flags(temps, hourly, ["a", "b"], 12, 48, 34)
    assert f0["sustained"].tolist() == [True, True]
    assert f12["sustained"].tolist() == [False, True] and not f12.loc["a", "has_temp"]
