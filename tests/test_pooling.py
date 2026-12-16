"""Coordinating-center pooling: random-effects meta-analysis against a published result, and
population-weighted pooling of fever curves / AUCs."""

import numpy as np
import pandas as pd
import pytest

from utils import pooling

# BCG vaccine trials (Colditz et al. 1994; metafor's dat.bcg): tpos, tneg, cpos, cneg.
BCG = [(4, 119, 11, 128), (6, 300, 29, 274), (3, 228, 11, 209), (62, 13536, 248, 12619), (33, 5036, 47, 5761),
       (180, 1361, 372, 1079), (8, 2537, 10, 619), (505, 87886, 499, 87892), (29, 7470, 45, 7232),
       (17, 1699, 65, 1600), (186, 50448, 141, 27197), (5, 2493, 3, 2338), (27, 16886, 29, 17825)]


def test_reml_matches_the_published_bcg_meta_analysis():
    a, b, c, d = (np.array(x, float) for x in zip(*BCG))
    y = np.log((a / (a + b)) / (c / (c + d)))
    v = 1 / a - 1 / (a + b) + 1 / c - 1 / (c + d)
    m = pooling.meta_analysis(y, np.sqrt(v))
    assert m["tau2"] == pytest.approx(0.3132, abs=2e-3)       # metafor rma(method = "REML")
    assert m["est"] == pytest.approx(-0.7145, abs=2e-3)
    assert m["lo"] < m["est"] < m["hi"] and m["pi_lo"] < m["lo"]


def test_identical_sites_give_no_heterogeneity_and_the_floored_hk_interval():
    m = pooling.meta_analysis([0.3, 0.3, 0.3], [0.1, 0.1, 0.1])
    assert m["tau2"] == 0 and m["i2"] == 0
    half = (m["hi"] - m["lo"]) / 2
    from scipy import stats
    assert half == pytest.approx(stats.t.ppf(0.975, 2) * 0.1 / np.sqrt(3))


def _curve(site, n0, cif, hide_after=None):
    hours = np.arange(5)
    at_risk = np.full(5, float(n0))
    c = np.full(5, cif)
    if hide_after is not None:
        c[hours > hide_after] = np.nan
    return pd.DataFrame({"site": site, "arrival_year": "2020", "hour": hours, "n0": n0, "at_risk": at_risk,
                         "cif": c, "se": 0.01})


def test_pooled_curve_is_the_population_weighted_mean_and_stops_where_a_site_is_hidden():
    curves = pd.concat([_curve("A", 300, 0.2), _curve("B", 100, 0.6, hide_after=2)], ignore_index=True)
    p = pooling.pool_curves(curves)
    assert p["hour"].max() == 2
    assert p["cif"].iloc[0] == pytest.approx(0.75 * 0.2 + 0.25 * 0.6)
    assert p["n0"].iloc[0] == 400 and p["sites"].iloc[0] == 2
    assert p["lo"].iloc[0] < p["cif"].iloc[0] < p["hi"].iloc[0]
    assert pooling.pool_curves(curves[curves["site"] == "A"]).empty   # one site: nothing pooled


def test_pooled_auc_weights_by_patients():
    auc = pd.DataFrame({"site": ["A", "B"], "arrival_year": ["2020", "2020"], "n": [300, 100],
                        "auc": [20.0, 40.0], "lo": [18.0, 36.0], "hi": [22.0, 44.0], "se": [1.0, 2.0]})
    p = pooling.pool_auc(auc)
    assert p.loc[0, "auc"] == pytest.approx(25.0)
    assert p.loc[0, "n"] == 400


def test_site_files_are_found_by_code_in_any_layout(tmp_path):
    (tmp_path / "12_fever_by_year").mkdir()
    pd.DataFrame({"x": [1]}).to_csv(tmp_path / "12_fever_by_year" / "SITE_C5a_fever_auc_by_year.csv", index=False)
    pd.DataFrame({"x": [1]}).to_csv(tmp_path / "SITE_04b_time_to_first_fever.csv", index=False)
    pd.DataFrame({"x": [1]}).to_csv(tmp_path / "notes.csv", index=False)
    assert set(pooling.load_site(tmp_path)) == {"C5a", "04b"}
    assert pooling.to_number("1,234") == 1234 and np.isnan(pooling.to_number("suppressed (n<11)"))


def _cox_table(nadir_hr, nadir_se, patients="1,000", fever_label="≥ 38 °C", adjusted="age_per10, male"):
    """A notebook-08d-shaped table: two fitted models and one 'not fitted' row (blank HR)."""
    def ci(hr, se):
        return round(hr * np.exp(-1.959964 * se), 3), round(hr * np.exp(1.959964 * se), 3)
    (nl, nh), (fl, fh) = ci(nadir_hr, nadir_se), ci(1.2, 0.1)
    return pd.DataFrame({
        "Landmark (h)": [72, 72, 24], "Outcome": ["In-hospital death (primary)"] * 3,
        "Exposure": ["Nadir ≤ 34 °C (0–48 h)", f"Any fever {fever_label} (0–72 h)", "Nadir ≤ 34 °C (0–48 h)"],
        "Unit": ["yes vs no", "yes vs no", np.nan], "Patients": [patients, "1,000", np.nan],
        "Events": ["200", "200", np.nan], "HR": [nadir_hr, 1.2, np.nan], "95% CI low": [nl, fl, np.nan],
        "95% CI high": [nh, fh, np.nan], "p-value": ["0.01", "0.07", np.nan],
        "Adjusted for": [adjusted, adjusted, np.nan], "Note": ["exploratory", "exploratory", "not fitted"]})


KEYS = ["Landmark (h)", "Outcome", "Exposure", "Unit"]


def test_08d_rows_give_the_log_hr_and_se_back_and_drop_models_not_fitted():
    rows = pooling.meta_rows({"A": {"08d": _cox_table(0.6, 0.2)}}, "08d", KEYS, "HR")
    assert len(rows) == 2 and set(rows["Landmark (h)"]) == {72}
    nadir = rows[rows["Exposure"].str.startswith("Nadir")].iloc[0]
    assert nadir["log_hr"] == pytest.approx(np.log(0.6))
    assert nadir["se"] == pytest.approx(0.2, abs=2e-3)          # from the CI rounded to 3 decimals
    assert {"Patients", "Events", "Adjusted for"} <= set(rows.columns)


def test_08d_pooling_needs_two_sites_with_the_same_definition():
    sites = {"A": {"08d": _cox_table(0.6, 0.2)},
             "B": {"08d": _cox_table(0.6, 0.2, patients="suppressed", fever_label="≥ 38.3 °C",
                                     adjusted="age_per10, male, first_temp_c")}}
    pooled = pooling.pool_hrs(pooling.meta_rows(sites, "08d", KEYS, "HR"), KEYS, min_sites=2)
    assert len(pooled) == 1                                     # the fever models differ in threshold
    row = pooled.iloc[0]
    assert row["Exposure"].startswith("Nadir") and row["Sites"] == 2
    assert row["Pooled HR"] == pytest.approx(0.6, abs=1e-3)     # two identical sites
    assert row["Events"] == 400
    assert pd.isna(row["Patients"])                             # site B hid its count: no partial sum
    assert row["Adjusted for"].startswith("differs")
    assert row["95% CI low"] < 0.6 < row["95% CI high"]
