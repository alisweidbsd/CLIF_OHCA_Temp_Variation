import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium", app_title="11 · How temperature is measured")


@app.cell
def _():
    # Imports. Study helpers live in utils/ (installed into the environment by `uv sync`);
    # the helpers used only by this notebook are in utils/measurement.py.
    import altair as alt
    import marimo as mo
    import numpy as np
    import pandas as pd
    from scipy.stats import ks_2samp

    from utils import measurement as meas
    from utils import theme
    from utils.clif_io import connect, load_analysis_cohort, read_intermediate
    from utils.config import load_config
    from utils.outputs import (
        MIN_CELL,
        SUPPRESSED,
        fmt_count,
        fmt_median_iqr,
        fmt_n_pct,
        fmt_p,
        protect_tables,
        synthetic_banner,
        update_manifest,
        write_svg,
        write_table,
    )

    alt.data_transformers.disable_max_rows()
    return (
        MIN_CELL,
        SUPPRESSED,
        alt,
        connect,
        fmt_count,
        fmt_median_iqr,
        fmt_n_pct,
        fmt_p,
        ks_2samp,
        load_analysis_cohort,
        load_config,
        meas,
        mo,
        np,
        pd,
        protect_tables,
        read_intermediate,
        synthetic_banner,
        theme,
        update_manifest,
        write_svg,
        write_table,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # 11 · How temperature is measured (B5, B6, B7, B9)

    Four descriptive checks of the temperature data that every other notebook relies on. The
    section codes (B5–B9) are kept from the mentor review that asked for them (November 2026), so
    the file names match earlier results.

    | Section | Question | Shared outputs |
    |---|---|---|
    | B5 | Where is temperature measured (core, tympanic, …)? | `B5a_temp_site_values.csv`, `B5b_temp_site_by_group.csv`, `B5c_temp_site_share_by_year.svg` |
    | B6 | How often is temperature missing; how many patients arrive cold; who has a brief dip below 34 °C? | `B6a_temperature_availability.csv`, `B6b_first_temperature.csv`, `B6c_low_nadir_groups.csv` |
    | B7 | Do the temperature distributions of survivors and non-survivors (and TTM vs not) overlap? | `B7a_percentile_curves.csv`, `B7b` / `B7c` figures, `B7d_distribution_tests.csv` |
    | B9 | How does the ED timestamp compare with the first clinical records? | `B9a_time_zero_vs_first_documentation.csv`, `B9b_first_documentation_offset.csv/.svg`, `B9c_earliest_arrival_evidence_no_limit.csv` |

    **Needs:** notebooks 00–10 run first (this notebook reads their patient-level working files in
    `output/intermediate_phi/`). **Writes:** aggregate files only, to
    `output/final_no_phi/11_temperature_measurement/`, each explained in `B0_output_guide.md`.
    Every table passes the small-cell rule (no count of 1–10, directly or by subtraction).

    **TTM proxy** in this notebook = at least 6 hourly medians ≤ 34 °C in 0–48 h (as notebooks
    02, 07 and 08).
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Load.** Settings from `config/config.json`; the analysis cohort and the patient-level files
    written by notebooks 00–10. Stops with instructions if they have not run yet.
    """)
    return


@app.cell
def _(connect, load_analysis_cohort, load_config, read_intermediate):
    cfg = load_config()
    if not (cfg.intermediate_dir / "temp_features.parquet").exists():
        raise FileNotFoundError(f"{cfg.intermediate_dir} has no temp_features.parquet: run the main study first "
                                "(uv run python run_all.py, or notebooks 00-10 one by one).")
    out_cfg = cfg.for_part("11")   # same settings, shared files go to final_no_phi/11_temperature_measurement/
    con = connect()
    cohort = load_analysis_cohort(cfg)
    ids = cohort["encounter_id"]
    # Patient-level inputs (stay in memory; nothing patient-level is written by this notebook).
    temps = read_intermediate(cfg, "temps_clean").query("encounter_id in @ids")    # kept readings, 0-72 h
    hourly = read_intermediate(cfg, "temp_hourly").query("encounter_id in @ids")   # hourly medians
    features = read_intermediate(cfg, "temp_features").set_index("encounter_id")
    outcomes = read_intermediate(cfg, "outcomes").set_index("encounter_id")
    baseline = read_intermediate(cfg, "baseline").set_index("encounter_id")
    year = cohort.set_index("encounter_id")["arrival_year"]
    WINDOW_H = cfg.ttm_proxy_window_h   # 48 h in the study
    return (
        WINDOW_H,
        baseline,
        cfg,
        cohort,
        con,
        features,
        hourly,
        ids,
        out_cfg,
        outcomes,
        temps,
        year,
    )


@app.cell
def _(cfg, synthetic_banner):
    synthetic_banner(cfg)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **TTM-proxy flags** per patient for the 0–24 h and 0–48 h windows (B6c compares both), and
    every raw temperature reading 0–72 h with its measurement site (B5, B6).
    """)
    return


@app.cell
def _(cfg, hourly, ids, meas, temps):
    proxies = {_w: meas.proxy_flags(temps, hourly, ids, _w, cfg.nadir_cut_c) for _w in (24, 48)}
    proxy48 = proxies[48]
    return proxies, proxy48


@app.cell
def _(cfg, cohort, con, meas):
    raw = meas.add_site_groups(meas.load_raw_temps(cfg, cohort, con, end_h=72))
    return (raw,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## B5 · Where is temperature measured — core or tympanic?

    CLIF 2.1 stores every temperature as `vital_category = temp_c`. The measurement site is only
    in two optional free-text columns, `meas_site_name` and `vital_name`, which each site fills
    (or not) from its own EHR. **The study notebooks pool every `temp_c` reading, whatever the
    site.** This section reads those columns for the cohort's raw readings (0–72 h) and groups
    them by keyword (`SITE_RULES` in `utils/measurement.py`): **Core** (bladder, esophageal,
    rectal, intravascular / PA catheter, nasopharyngeal, "core"), **Tympanic**, **Other
    non-core** (temporal artery, oral, axillary, skin) and **Not stated / unclear**.

    **Sites: check B5a.** If a local label is grouped wrongly, edit `SITE_RULES` and rerun.

    **B5a** — every distinct site label, with its group (labels on < 11 readings show counts
    suppressed).
    """)
    return


@app.cell
def _(fmt_count, pd, raw):
    _g = raw.fillna({"meas_site_name": "(blank)", "vital_name": "(blank)"}).groupby(
        ["meas_site_name", "vital_name", "site_detail", "site_group"])
    _t = _g.agg(readings=("vital_value", "size"), encounters=("encounter_id", "nunique")).reset_index()
    _t = _t.sort_values("readings", ascending=False)
    b5_values = pd.DataFrame({
        "meas_site_name": _t["meas_site_name"], "vital_name": _t["vital_name"],
        "Mapped site": _t["site_detail"], "Site group": _t["site_group"],
        "Readings": [fmt_count(_n) for _n in _t["readings"]],
        "Encounters": [fmt_count(_n) for _n in _t["encounters"]],
    })
    b5_values
    return (b5_values,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **B5b** — how often each site group is used: share of readings, and encounters with at
    least one reading from that group; for all years, each arrival year, and by TTM proxy.
    """)
    return


@app.cell
def _(MIN_CELL, SUPPRESSED, fmt_n_pct, meas, pd, proxy48, raw):
    _proxy = raw["encounter_id"].map(proxy48["sustained"].map({True: meas.proxy_label(), False: "Not TTM proxy"}))
    _sets = [("All years", raw)] + [(str(_y), _d) for _y, _d in raw.groupby("arrival_year")] + [
        (_p, raw[_proxy == _p]) for _p in (meas.proxy_label(), "Not TTM proxy")]
    _rows = []
    for _label, _d in _sets:
        _n_enc = _d["encounter_id"].nunique()
        _few = 0 < _n_enc < MIN_CELL  # readings from < 11 patients: nothing shown for this group
        for _grp in meas.SITE_GROUPS:
            _s = _d[_d["site_group"] == _grp]
            _rows.append({"Group": _label, "Site group": _grp,
                          "Readings, n (% of readings in group)": SUPPRESSED if _few else fmt_n_pct(len(_s), len(_d)),
                          "Encounters with ≥ 1 reading, n (%)": fmt_n_pct(_s["encounter_id"].nunique(), _n_enc),
                          # plotting helpers for B5c (dropped before the table is written)
                          "_share": None if _few or not len(_d) else 100 * len(_s) / len(_d),
                          "_n": 0 if _few else len(_s)})
    b5_by_group = pd.DataFrame(_rows)
    return (b5_by_group,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **B5c figure** — share of readings by site group per arrival year (segments with 1–10
    readings left out).
    """)
    return


@app.cell
def _(alt, b5_by_group, meas, raw):
    _years = [str(_y) for _y in sorted(raw["arrival_year"].unique())]
    _d = b5_by_group[b5_by_group["Group"].isin(_years) & b5_by_group["_share"].notna()
                     & ~b5_by_group["_n"].between(1, 10)]
    b5_chart = alt.Chart(_d).mark_bar(stroke="#FFFFFF", strokeWidth=2).encode(
        x=alt.X("Group:N", title="Arrival year", sort=_years, axis=alt.Axis(labelAngle=0)),
        y=alt.Y("_share:Q", title="% of temperature readings", stack="zero"),
        color=alt.Color("Site group:N", sort=meas.SITE_GROUPS,
                        scale=alt.Scale(domain=meas.SITE_GROUPS, range=meas.SITE_COLORS)),
        order=alt.Order("_order:Q"),
        tooltip=["Group", "Site group", alt.Tooltip("_share:Q", format=".1f", title="% of readings")],
    ).transform_calculate(
        _order=f"indexof({meas.SITE_GROUPS!r}, datum['Site group'])"
    ).properties(width=420, height=260, title=alt.TitleParams(
        "Where temperature was measured, by arrival year (readings 0–72 h after ED arrival)",
        subtitle=["Site from the free-text meas_site_name / vital_name columns, grouped by keyword (mapping: B5a).",
                  "Core = bladder, esophageal, rectal, intravascular/PA, nasopharyngeal, 'core'.",
                  "Years with < 11 patients and segments with 1–10 readings are left out."]))
    b5_chart
    return (b5_chart,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## B6 · Missing temperatures, patients who arrive cold, and the brief-dip group

    **What is already reported.** `06c` gives % missing for every Table 1 variable; `03b` /
    `03d` count missing and implausible readings; `03c` shows how often temperature is charted.

    **How the main study handles these cases.**

    * **No temperature in the window**: nadir is missing. In 02a/02b and 10 the patient stays in
      the denominator and counts as **not** meeting the nadir or sustained proxy; in 08 and 09
      they are left out of the nadir comparison. SD / ARV need ≥ 3 hourly medians.
    * **Arriving cold** (spontaneous post-arrest hypothermia, cold exposure): not handled
      separately in notebooks 00–10. Such a patient counts as nadir ≤ 34 °C even if never
      actively cooled, and meets the TTM proxy if they stay ≤ 34 °C for 6 hours. B6b and B6c
      measure how common this is.
    * **Brief dip** (02b: nadir ≤ 34 °C but < 6 hourly medians ≤ 34 °C): B6c profiles this group
      against the sustained group.

    **B6a** — temperature data availability (raw = any reading; kept = within the plausible range).
    """)
    return


@app.cell
def _(
    WINDOW_H,
    features,
    fmt_median_iqr,
    fmt_n_pct,
    pd,
    proxy48,
    raw,
    temps,
    year,
):
    def _availability(_ids):
        _n, _r, _k = len(_ids), raw[raw["encounter_id"].isin(_ids)], temps[temps["encounter_id"].isin(_ids)]
        _out = {}
        for _w in (12, 24, 48, 72):
            _out[f"No raw temperature, 0–{_w} h"] = fmt_n_pct(_n - _r.loc[_r["hours"] < _w, "encounter_id"].nunique(), _n)
            _out[f"No kept temperature, 0–{_w} h"] = fmt_n_pct(_n - _k.loc[_k["hours"] < _w, "encounter_id"].nunique(), _n)
        _first = _r.groupby("encounter_id")["hours"].min()
        _out["Hours from ED arrival to first temperature, median [IQR]"] = fmt_median_iqr(_first, 2)
        for _h in (1, 2, 6):
            _out[f"First temperature within {_h} h"] = fmt_n_pct(_first.lt(_h).sum(), _n)
        _f = features.loc[_ids]
        _out[f"Nadir 0–{WINDOW_H} h missing"] = fmt_n_pct(proxy48.loc[_ids, "nadir_c"].isna().sum(), _n)
        for _w in (24, 72):
            _out[f"SD/ARV 0–{_w} h missing (< 3 hourly bins)"] = fmt_n_pct(_f[f"sd_c_{_w}h"].isna().sum(), _n)
        return _out

    _cols = {"All years": _availability(year.index)}
    _cols |= {str(_y): _availability(_g.index) for _y, _g in year.groupby(year)}
    b6_availability = pd.DataFrame(_cols).rename_axis("Measure").reset_index()
    b6_availability
    return (b6_availability,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **B6b** — the first kept temperature: distribution, and "arrived cold" (first kept reading
    ≤ 34 °C and taken within 2 h of ED arrival), for everyone and by TTM proxy.
    """)
    return


@app.cell
def _(features, fmt_n_pct, meas, np, pd, proxy48, temps):
    # First kept reading per patient (ties at the same time: the lowest value, as notebook 04).
    _first = (temps.sort_values(["encounter_id", "hours", "vital_value"], kind="stable")
              .groupby("encounter_id").head(1).set_index("encounter_id"))
    _f = features[["first_temp_c"]].join(_first["hours"].rename("first_h")).join(proxy48["sustained"])
    _v = _f["first_temp_c"]
    _labels = ["≤ 32", "> 32 to ≤ 34", "> 34 to ≤ 35", "> 35 to ≤ 36", "> 36 to ≤ 37.5",
               "> 37.5 to < 38 (no fever)", "≥ 38 (fever)"]
    _conds = [_v <= 32, _v <= 34, _v <= 35, _v <= 36, _v <= 37.5, _v < 38, _v >= 38]
    _f["band"] = pd.Series(np.select(_conds, _labels, default=None), index=_f.index)
    _f["cold_arrival"] = _f["first_temp_c"].le(34) & _f["first_h"].lt(2)
    _sets = {"All": _f, meas.proxy_label(): _f[_f["sustained"]], "Not TTM proxy": _f[~_f["sustained"]]}
    _rows = [{"Measure": f"First kept temperature {_b} °C",
              **{_k: fmt_n_pct(_d["band"].eq(_b).sum(), len(_d)) for _k, _d in _sets.items()}} for _b in _labels]
    _rows.append({"Measure": "No kept temperature 0–72 h",
                  **{_k: fmt_n_pct(_d["first_temp_c"].isna().sum(), len(_d)) for _k, _d in _sets.items()}})
    _rows.append({"Measure": "Arrived cold: first kept reading ≤ 34 °C within 2 h of ED arrival",
                  **{_k: fmt_n_pct(_d["cold_arrival"].sum(), len(_d)) for _k, _d in _sets.items()}})
    b6_first_temp = pd.DataFrame(_rows)
    b6_first_temp
    return (b6_first_temp,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **B6c** — four groups per window (0–24 h and 0–48 h): sustained (≥ 6 hourly medians
    ≤ 34 °C), brief dip (nadir ≤ 34 °C but < 6 such hours), nadir > 34 °C, and no reading in the
    window. First, one profile row per patient and window (in memory only).
    """)
    return


@app.cell
def _(baseline, cfg, ids, outcomes, pd, proxies, raw, temps):
    _first = (temps.sort_values(["encounter_id", "hours", "vital_value"], kind="stable")
              .groupby("encounter_id").head(1).set_index("encounter_id"))
    _first_h = _first["hours"]
    # Same definition as B6b: first kept reading <= 34 C and taken within 2 h of ED arrival.
    _cold = (_first["vital_value"].le(cfg.nadir_cut_c) & _first_h.lt(2))
    # Measurement site of each raw reading, to look up where the nadir was measured.
    _site = raw.drop_duplicates(["encounter_id", "hours", "vital_value"]).set_index(
        ["encounter_id", "hours", "vital_value"])["site_group"]
    _profiles = []
    for _w in (24, 48):
        _p = proxies[_w].copy()
        _p["group"] = "Nadir > 34 °C"
        _p.loc[~_p["has_temp"], "group"] = "No reading in window"
        _p.loc[_p["nadir_low"] & ~_p["sustained"], "group"] = f"Brief dip: nadir ≤ {cfg.nadir_cut_label} °C, < 6 h"
        _p.loc[_p["sustained"], "group"] = "Sustained: ≥ 6 h ≤ 34 °C"
        _low = temps[(temps["hours"] < _w) & (temps["vital_value"] <= cfg.nadir_cut_c)].groupby("encounter_id").size()
        _p["n_low_readings"] = _low.reindex(_p.index, fill_value=0)
        _p["nadir_is_first"] = _p["hours_to_nadir"].eq(_first_h.reindex(_p.index))
        _p["cold_arrival"] = _cold.reindex(_p.index, fill_value=False)
        _key = pd.MultiIndex.from_arrays([_p.index, _p["hours_to_nadir"], _p["nadir_c"]])
        _p["nadir_site"] = _site.reindex(_key).to_numpy()
        _p["paralytic_72h"] = baseline["paralytic_72h"].reindex(_p.index).astype(bool)
        _p["in_hosp_death"] = outcomes["in_hosp_death"].reindex(_p.index).astype(bool)
        _profiles.append(_p.assign(window=f"0–{_w} h"))
    low_profiles = pd.concat(_profiles)
    assert low_profiles.groupby("window").size().eq(len(ids)).all()   # every patient once per window
    return (low_profiles,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **B6c table** — n (%) or median [IQR] per group; percentages are within each group.
    """)
    return


@app.cell
def _(fmt_median_iqr, fmt_n_pct, low_profiles, meas, pd):
    _order = ["Sustained: ≥ 6 h ≤ 34 °C", "Brief dip", "Nadir > 34 °C", "No reading in window"]
    _rows = []
    for (_w, _grp), _d in low_profiles.groupby(["window", "group"]):
        _n, _all = len(_d), (low_profiles["window"] == _w).sum()
        _r = {"Window": _w, "Group": _grp, "Encounters, n (% of cohort)": fmt_n_pct(_n, _all),
              "Arrived cold (first kept reading ≤ 34 °C within 2 h)": fmt_n_pct(_d["cold_arrival"].sum(), _n),
              "Nadir is the first reading": fmt_n_pct(_d["nadir_is_first"].sum(), _n),
              "Only one reading ≤ 34 °C": fmt_n_pct(_d["n_low_readings"].eq(1).sum(), _n)}
        for _lab, _lo, _hi in [("0", 0, 0), ("1", 1, 1), ("2–3", 2, 3), ("4–5", 4, 5), ("≥ 6", 6, 999)]:
            _r[f"Hourly medians ≤ 34 °C: {_lab}"] = fmt_n_pct(_d["hours_le34"].between(_lo, _hi).sum(), _n)
        _r["Hours to nadir, median [IQR]"] = fmt_median_iqr(_d["hours_to_nadir"], 1)
        _r["Nadir (°C), median [IQR]"] = fmt_median_iqr(_d["nadir_c"], 1)
        for _s in meas.SITE_GROUPS:
            _r[f"Nadir measured at: {_s}"] = fmt_n_pct(_d["nadir_site"].eq(_s).sum(), _n)
        _r["Continuous paralytic ≤ 72 h"] = fmt_n_pct(_d["paralytic_72h"].sum(), _n)
        _r["In-hospital death"] = fmt_n_pct(_d["in_hosp_death"].sum(), _n)
        _rows.append(_r)
    _t = pd.DataFrame(_rows)
    _t["_o"] = _t["Group"].map(lambda g: next(i for i, o in enumerate(_order) if g.startswith(o)))
    b6_low_groups = _t.sort_values(["Window", "_o"]).drop(columns="_o").reset_index(drop=True)
    b6_low_groups
    return (b6_low_groups,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## B7 · Cumulative distributions and overlap

    An **empirical cumulative distribution** plots, for each value of a temperature metric, the %
    of patients at or below it. Two groups whose curves lie on top of each other have the same
    distribution; a horizontal gap means one group runs colder or warmer. Shown for survivors vs
    non-survivors and TTM proxy vs not.

    *Privacy.* A full ECDF is the sorted patient values, so the curves are drawn through the
    **5th–95th percentiles** (19 points) of each group with ≥ 11 patients — the same kind of
    statistic as a median or IQR. **Kolmogorov–Smirnov D** = the largest vertical gap between the
    two curves (0 = identical, 1 = no overlap), with its p-value. The TTM-proxy comparison of
    nadir differs by construction (the proxy is defined from temperature).

    **B7a / B7d** — percentile curves and the KS tests.
    """)
    return


@app.cell
def _(
    WINDOW_H,
    features,
    fmt_count,
    fmt_median_iqr,
    fmt_p,
    ks_2samp,
    meas,
    outcomes,
    pd,
    proxy48,
):
    _metrics = {f"Nadir, 0–{WINDOW_H} h (°C)": proxy48["nadir_c"], "First temperature (°C)": features["first_temp_c"],
                "Mean of hourly medians, 0–24 h (°C)": features["mean_c_24h"],
                "Mean of hourly medians, 0–72 h (°C)": features["mean_c_72h"],
                "SD of hourly medians, 0–24 h (°C)": features["sd_c_24h"]}
    _comparisons = {
        "Survival": outcomes["in_hosp_death"].astype(bool).map({True: "Died in hospital", False: "Survived to discharge"}),
        "TTM proxy": proxy48["sustained"].map({True: meas.proxy_label(), False: "Not TTM proxy"}),
    }
    _curves, _tests = [], []
    for _cname, _grp in _comparisons.items():
        for _mname, _vals in _metrics.items():
            _by = {_g: _vals.reindex(_v.index).dropna() for _g, _v in _grp.groupby(_grp)}
            for _g, _v in _by.items():
                _c = meas.percentile_curve(_v)          # None for groups < 11
                if _c is not None:
                    _curves.append(_c.assign(comparison=_cname, metric=_mname, group=_g))
            _pairs = (list(_by.items()) + [("—", pd.Series(dtype=float))] * 2)[:2]
            (_ga, _a), (_gb, _b) = _pairs
            _ok = min(len(_a), len(_b)) >= 11
            _ks = ks_2samp(_a, _b) if _ok else None
            _tests.append({"Comparison": _cname, "Metric": _mname,
                           "Group A": _ga, "n A": fmt_count(len(_a)), "Median A": fmt_median_iqr(_a, 2),
                           "Group B": _gb, "n B": fmt_count(len(_b)), "Median B": fmt_median_iqr(_b, 2),
                           "KS D (0 = same, 1 = no overlap)": round(float(_ks.statistic), 3) if _ok else None,
                           "p-value": fmt_p(_ks.pvalue) if _ok else "not tested (group < 11)"})
    b7_curves = pd.concat(_curves, ignore_index=True)[["comparison", "metric", "group", "n", "percentile", "value"]]
    b7_tests = pd.DataFrame(_tests)
    b7_tests
    return b7_curves, b7_tests


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **B7b / B7c figures** — one small panel per metric; x = metric value, y = cumulative %.
    """)
    return


@app.cell
def _(alt, b7_curves, meas, theme):
    _comp_titles = {"Survival": "in-hospital survival", "TTM proxy": meas.proxy_label()}
    _extra = {"TTM proxy": ["The TTM proxy is defined from temperature, so its nadir is low by construction."]}

    def _ecdf_chart(_comp):
        _d = b7_curves[b7_curves["comparison"] == _comp]
        _groups = list(dict.fromkeys(_d["group"]))
        return alt.Chart(_d).mark_line(point=alt.OverlayMarkDef(size=30), strokeWidth=2).encode(
            x=alt.X("value:Q", title=None, scale=alt.Scale(zero=False)),
            y=alt.Y("percentile:Q", title="Cumulative % of patients"),
            color=alt.Color("group:N", title=None, scale=theme.group_scale(_groups),
                            legend=alt.Legend(orient="bottom", labelLimit=0)),
            tooltip=["metric", "group", "n", "percentile", "value"],
        ).properties(width=220, height=170).facet(facet=alt.Facet("metric:N", title=None), columns=3).resolve_scale(
            x="independent").properties(title=alt.TitleParams(
                f"Cumulative distributions by {_comp_titles[_comp]} (5th–95th percentile of each group)",
                subtitle=["Each curve: for a value on the x-axis, the % of that group's patients at or below it.",
                          "Curves on top of each other = same distribution (full overlap); a curve to the left = that group runs lower.",
                          "How much they overlap: KS D in B7d (0 = identical, 1 = no overlap). Groups with < 11 patients not drawn."]
                         + _extra.get(_comp, [])))

    b7_charts = {"Survival": _ecdf_chart("Survival"), "TTM proxy": _ecdf_chart("TTM proxy")}
    b7_charts["Survival"]
    return (b7_charts,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## B9 · How is ED arrival (time zero) defined, and is it accurate?

    **Study time zero** (notebook 01, output 01g) = the **ED arrival timestamp** (earliest ADT
    `in_dttm` with `location_category = ed`) **or the first vital sign, whichever is first**; a
    vital sign counts only if charted ≤ 60 min before the timestamp. The ADT timestamp alone is
    usually registration / bed assignment: close to, but not always, the door time.

    **Check.** For each cohort encounter, minutes from the **ADT ED timestamp** to the first record
    in other CLIF tables, looking 24 h either side (negative = documented *before* the ADT time).
    The row "Study time zero" shows how far the study definition moves time zero. Tables a site
    does not have are skipped.

    First, the first record per source and encounter (in memory only).
    """)
    return


@app.cell
def _(cfg, cohort, con, meas):
    docs = meas.first_documentation(cfg, cohort, con, max_h=24)
    docs[meas.EARLIEST_CLINICAL] = docs[[_c for _c in meas.CLINICAL_EVIDENCE if _c in docs]].min(axis=1)
    return (docs,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **B9a** — per source: encounters with a record within ± 24 h, minutes relative to ED
    arrival (median [IQR]) and how often it came earlier or later.
    """)
    return


@app.cell
def _(docs, fmt_count, fmt_median_iqr, fmt_n_pct, pd):
    _bands = [("> 60 min before", -1e9, -60), ("15–60 min before", -60, -15), ("within ± 15 min", -15, 15),
              ("15–60 min after", 15, 60), ("> 60 min after", 60, 1e9)]
    _rows = []
    for _src in docs.columns:
        _m = docs[_src].dropna()
        _r = {"Source": _src, "Encounters with a record (± 24 h)": fmt_count(len(_m)),
              "Minutes from ED arrival, median [IQR]": fmt_median_iqr(_m, 0)}
        for _lab, _lo, _hi in _bands:
            _r[_lab] = fmt_n_pct(((_m >= _lo) & (_m < _hi)).sum(), len(_m))
        _rows.append(_r)
    b9_summary = pd.DataFrame(_rows)
    b9_summary
    return (b9_summary,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **B9b** — distribution of minutes from ED arrival to the earliest clinical record
    (physiologic vital sign, lab collected, medication, respiratory support or assessment; height
    / weight are left out because they are often copied from an earlier visit with their old
    time). 15-minute bins, −4 h to +4 h; outside that range pooled at the ends; bins with 1–10
    encounters suppressed.
    """)
    return


@app.cell
def _(alt, docs, meas, np, pd, theme):
    _m = docs[meas.EARLIEST_CLINICAL].dropna().clip(-240, 239.999)
    _edges = np.arange(-240, 241, 15)
    _counts = pd.cut(_m, _edges, right=False).value_counts().sort_index()
    b9_hist = pd.DataFrame({"bin_start_min": _edges[:-1], "bin_end_min": _edges[1:], "encounters": _counts.to_numpy()})
    b9_hist["encounters"] = b9_hist["encounters"].astype("Int64").where(~b9_hist["encounters"].between(1, 10))

    def b9_chart_from(hist):
        """B9b figure; called again in the write cell with the protected B9b table."""
        _bars = alt.Chart(hist).mark_bar(color=theme.BAR_COLOR, stroke="#FFFFFF", strokeWidth=1).encode(
            x=alt.X("bin_start_min:Q", bin="binned", title="Minutes from ADT ED arrival to first clinical documentation",
                    scale=alt.Scale(domain=[-240, 240])),
            x2="bin_end_min:Q",
            y=alt.Y("encounters:Q", title="Encounters"), tooltip=["bin_start_min", "bin_end_min", "encounters"])
        _zero = alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(color=meas.INK).encode(x="x:Q")
        return alt.layer(_bars, _zero).properties(
            width=600, height=240, title=alt.TitleParams(
                "Minutes from ED arrival (ADT timestamp) to the first clinical record",
                subtitle=["First record among physiologic vitals (not height/weight), labs (collected), medications,",
                          "respiratory support and patient assessments, ± 24 h.",
                          "Negative = documented before the ADT ED time. 15-min bins; beyond ± 4 h pooled in the end bins;",
                          "bins with 1–10 encounters suppressed. Detail per source: B9a."]))

    _b9_chart = b9_chart_from(b9_hist)
    _b9_chart
    return b9_chart_from, b9_hist


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **B9c · Earliest evidence of arrival with no look-back limit.** For each encounter, the
    earliest of: the ADT ED time, the hospital admission time, and the first clinical record (as
    in B9b) — looking back without any time limit across the encounter's linked hospitalizations.
    Records more than 4 h before the ADT ED time may belong to an earlier visit or a transfer
    rather than this arrival.
    """)
    return


@app.cell
def _(cfg, cohort, con, fmt_median_iqr, fmt_n_pct, meas, pd):
    _all = meas.first_documentation(cfg, cohort, con, max_h=24 * 3650)  # ~10 years = no limit
    _cands = _all[[_c for _c in [meas.ADMISSION, *meas.CLINICAL_EVIDENCE] if _c in _all]]
    _cands = _cands.assign(**{"ADT ED arrival time": 0.0})
    _earliest = _cands.min(axis=1)
    _before = -_earliest.clip(upper=0)  # minutes earlier than the ADT ED time (0 = ADT is earliest)
    _n = len(_earliest)
    _bands = {
        "ADT ED time is the earliest evidence": _before.eq(0),
        "Up to 15 min before": _before.gt(0) & _before.le(15),
        "15–60 min before": _before.gt(15) & _before.le(60),
        "1–4 h before": _before.gt(60) & _before.le(240),
        "4–24 h before": _before.gt(240) & _before.le(1440),
        "1–7 days before": _before.gt(1440) & _before.le(10080),
        "> 7 days before": _before.gt(10080),
    }
    _sec = "How far before the ADT ED time is the earliest evidence?"
    _rows = [{"Section": _sec, "Measure": _lab, "Encounters, n (%)": fmt_n_pct(_m.sum(), _n)}
             for _lab, _m in _bands.items()]
    _moved = _before[_before > 0]
    _rows.append({"Section": _sec, "Measure": "Minutes earlier, among patients whose time zero would move, median [IQR]",
                  "Encounters, n (%)": fmt_median_iqr(_moved, 0)})
    _src = _cands[_before > 0].idxmin(axis=1)
    for _c in _cands.columns[:-1]:
        _rows.append({"Section": "Which record is earliest (patients whose time zero would move)",
                      "Measure": _c, "Encounters, n (%)": fmt_n_pct(_src.eq(_c).sum(), len(_src))})
    b9c_no_limit = pd.DataFrame(_rows)
    b9c_no_limit
    return (b9c_no_limit,)


@app.cell
def _(low_profiles, pd, raw):
    _lp = low_profiles.reset_index() if "encounter_id" not in low_profiles.columns else low_profiles
    _sel = _lp[_lp["window"].str.startswith("0–24") & _lp["group"].str.startswith("No reading")]
    _ids = _sel["encounter_id"]
    _r = raw[raw["encounter_id"].isin(_ids)]
    pd.DataFrame({
        "any raw temp ever": _ids.isin(_r["encounter_id"]).values,
        "first raw temp (h)": _ids.map(_r.groupby("encounter_id")["hours"].min()).values,
        "died": _sel["in_hosp_death"].values,
    })
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## B0 · Output guide

    `guides/11_output_guide_template.md` explains every file (definitions, method, how to read,
    caveats). This run's settings are filled in and it is written next to the outputs as
    `B0_output_guide.md`, so the explanation travels with the files.
    """)
    return


@app.cell
def _(WINDOW_H, cfg, meas, mo):
    import datetime as _dt

    from utils.config import PROJECT_ROOT as _ROOT

    guide_text = (_ROOT / "guides" / "11_output_guide_template.md").read_text(encoding="utf-8").format(
        site="SYNTHETIC TEST" if cfg.is_synthetic else cfg.site_name, prefix=cfg.file_prefix,
        run_at=_dt.datetime.now().isoformat(timespec="minutes"),
        data_kind="SYNTHETIC TEST DATA — not study results" if cfg.is_synthetic else "study data, aggregate only",
        window=WINDOW_H, fever=cfg.fever_label, nadir_cut=cfg.nadir_cut_label,
        proxy=meas.proxy_label(WINDOW_H), cohort=cfg.analysis_cohort,
    )
    mo.accordion({"Output guide (written as B0_output_guide.md)": mo.md(guide_text)})
    return (guide_text,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Write the files

    **Privacy step.** Before writing, `protect_tables` (utils/disclosure_specs.py, `spec_b`)
    hides every cell that would reveal a count of 1–10 by subtraction — for example a B9a row's
    bands against its total, or B6c's site groups against the group size. Counts published
    elsewhere (cohort size, group sizes, deaths, paralytic use) are passed in as known. B5a counts
    readings, not people, and keeps the primary rule only. Figures are drawn from the protected
    tables.
    """)
    return


@app.cell
def _(
    MIN_CELL,
    b5_by_group,
    b5_chart,
    b5_values,
    b6_availability,
    b6_first_temp,
    b6_low_groups,
    b7_charts,
    b7_curves,
    b7_tests,
    b9_chart_from,
    b9_hist,
    b9_summary,
    b9c_no_limit,
    baseline,
    guide_text,
    meas,
    mo,
    out_cfg,
    outcomes,
    protect_tables,
    proxy48,
    update_manifest,
    write_svg,
    write_table,
    year,
):
    # Group sizes a reader can already see (cohort size, per year, per TTM-proxy group).
    _sizes = {"All years": len(year), "All": len(year),
              meas.proxy_label(): int(proxy48["sustained"].sum()), "Not TTM proxy": int((~proxy48["sustained"]).sum()),
              **{str(_y): int(_c) for _y, _c in year.value_counts().items()}}
    _known = lambda v: v == 0 or v >= MIN_CELL  # noqa: E731  (only totals that are themselves published)
    _totals = {"paralytic": int(baseline["paralytic_72h"].reindex(year.index).astype(bool).sum()),
               "deaths": int(outcomes["in_hosp_death"].reindex(year.index).astype(bool).sum())}
    _t = protect_tables({
        "B5b_temp_site_by_group": b5_by_group.drop(columns=["_share", "_n"]),
        "B6a_temperature_availability": b6_availability,
        "B6b_first_temperature": b6_first_temp,
        "B6c_low_nadir_groups": b6_low_groups,
        "B7a_percentile_curves": b7_curves,
        "B7d_distribution_tests": b7_tests,
        "B9a_time_zero_vs_first_documentation": b9_summary,
        "B9b_first_documentation_offset": b9_hist,
        "B9c_earliest_arrival_evidence_no_limit": b9c_no_limit,
    }, {"N": len(year), "n_by_group": {k: v for k, v in _sizes.items() if _known(v)},
        **{k: v for k, v in _totals.items() if _known(v)}})
    _shared = [
        *[write_table(out_cfg, _df, _name) for _name, _df in _t.items()],
        write_table(out_cfg, b5_values, "B5a_temp_site_values"),     # readings, not people: < 11 rule
        write_svg(out_cfg, b5_chart, "B5c_temp_site_share_by_year"),
        write_svg(out_cfg, b7_charts["Survival"], "B7b_percentile_curves_by_survival"),
        write_svg(out_cfg, b7_charts["TTM proxy"], "B7c_percentile_curves_by_ttm_proxy"),
        write_svg(out_cfg, b9_chart_from(_t["B9b_first_documentation_offset"]), "B9b_first_documentation_offset"),
    ]
    _guide = out_cfg.final_dir / f"{out_cfg.file_prefix}_B0_output_guide.md"
    _guide.write_text(guide_text, encoding="utf-8")
    _shared.append(_guide)
    update_manifest(out_cfg, "11_temperature_measurement", _shared)
    mo.callout(mo.md(f"Wrote {len(_shared)} shared files to `{out_cfg.final_dir}`."), kind="success")
    return


if __name__ == "__main__":
    app.run()
