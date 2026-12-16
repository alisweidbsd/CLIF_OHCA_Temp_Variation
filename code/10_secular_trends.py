import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium", app_title="10 · Secular trends")


@app.cell
def _():
    import altair as alt
    import marimo as mo
    import numpy as np
    import pandas as pd
    import statsmodels.api as sm

    from utils.clif_io import connect, load_analysis_cohort, read_intermediate, read_table
    from utils.config import era_labels, load_config
    from utils import theme
    from utils.outputs import (
        MIN_CELL,
        fmt_count,
        fmt_median_iqr,
        fmt_n_pct,
        fmt_p,
        synthetic_banner,
        update_manifest,
        write_svg,
        write_table,
        write_tables,
        protect_tables,
    )

    return (
        MIN_CELL,
        alt,
        connect,
        era_labels,
        fmt_count,
        fmt_median_iqr,
        fmt_n_pct,
        fmt_p,
        load_analysis_cohort,
        load_config,
        mo,
        np,
        pd,
        protect_tables,
        read_intermediate,
        read_table,
        sm,
        synthetic_banner,
        theme,
        update_manifest,
        write_svg,
        write_table,
        write_tables,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # 10 · Secular trends in temperature management

    **Question.** Did temperature management in OHCA change over time, and do the changes
    line up with landmark trials and guidelines (`trial_dates` in config: HACA/Bernard 2002,
    TTM1 2013, AHA 2015, HYPERION 2019, TTM2 2021, ICECAP 2026)?

    **Time axis.** Calendar quarter of ED arrival (site time zone), from the **first to the
    last ED-arrival month in the whole CLIF data set** — not just the cohort — so quarters
    without cohort patients still appear. Trial dates inside that span are drawn as
    labelled vertical lines; those outside are listed beneath the plot.

    **Practice indicators per quarter.**

    | Indicator | Why |
    |---|---|
    | % nadir ≤ `nadir_cut_c` (default 34 °C) in the TTM-proxy window (`ttm_proxy_window_h`; study 0–48 h), median nadir | deliberate hypothermia (32–34 °C) vs 36 °C vs normothermia |
    | % febrile by 72 h | fever-prevention era (TTM2, ICECAP) |
    | Median % of hours at 36–37.5 °C (0–72 h) | controlled normothermia |
    | Median SD and ARV of hourly medians (0–24 h) | tightness of control |
    | % continuous paralytic ≤ 72 h | shivering control during active TTM |
    | In-hospital mortality | outcome trend alongside practice |

    **Interrupted time series** (10e): binomial regression of quarterly % nadir ≤ `nadir_cut_c` and
    % febrile with a level and slope change at each trial date inside the data span. Fitted
    only when every segment has ≥ 4 quarters with ≥ 11 patients; otherwise the reason is
    written instead.

    **Inputs.** `cohort` (01), `temp_features`, `temp_hourly` (04), `outcomes` (05),
    `baseline` (06); raw `adt` for the data span.

    **Outputs.**

    | File | What it holds |
    |---|---|
    | `10a_quarterly_temp_management.csv` | each indicator per quarter (cells from < 11 patients suppressed) |
    | `10b_secular_trends.svg` | indicators over time with trial dates |
    | `10c_hourly_temp_heatmap_by_year.csv/.svg` | median temperature by hour after ED arrival × arrival year |
    | `10d_era_comparison.csv` | indicators and mortality per practice era |
    | `10e_interrupted_time_series.csv` | level / slope changes at trial dates, or why skipped |
    | `10f_mean_temp_by_survival.csv` | median of patients' mean temperature (0–24 h, 0–72 h) per quarter and per year — all patients, survivors, non-survivors — with 95% CI |
    | `10f_mean_temp_by_survival_quarterly.svg` / `_yearly.svg` | those medians over calendar time with trial dates |

    **What a site changes.** Nothing — only `config/config.json` (add trial dates there).
    """)
    return


@app.cell
def _(connect, load_analysis_cohort, load_config, read_intermediate):
    cfg = load_config()
    con = connect()
    cohort = load_analysis_cohort(cfg)
    _f = read_intermediate(cfg, "temp_features").set_index("encounter_id")
    _o = read_intermediate(cfg, "outcomes").set_index("encounter_id")
    _b = read_intermediate(cfg, "baseline").set_index("encounter_id")
    _means = [f"mean_c_{_w}h" for _w in cfg.landmark_hours]  # mean of hourly medians per window (10f)
    data = cohort.set_index("encounter_id")[["arrival_year", "arrival_quarter", "era"]].join(
        _f[["nadir_c", "any_fever_72h", "sd_c_24h", "arv_c_per_h_24h", "pct_time_36–37.5_72h", *_means]]
    ).join(_o[["in_hosp_death"]]).join(_b[["paralytic_72h"]])
    data["nadir_low"] = data["nadir_c"].le(cfg.nadir_cut_c)
    hourly = read_intermediate(cfg, "temp_hourly")
    return cfg, cohort, con, data, hourly


@app.cell
def _(cfg, synthetic_banner):
    synthetic_banner(cfg)
    return


@app.cell
def _(cfg, con, pd, read_table):
    # Data span = first to last ED arrival in the WHOLE data set (site time zone).
    _ed = read_table(cfg, "adt", ["in_dttm"], where="location_category = 'ed'", con=con)["in_dttm"]
    _local = _ed.dt.tz_convert(cfg.timezone).dt.tz_localize(None)
    span_start = _local.min().to_period("Q").start_time
    span_end = _local.max().to_period("Q").end_time.normalize()
    all_quarters = pd.period_range(_local.min().to_period("Q"), _local.max().to_period("Q"), freq="Q")
    trials = pd.DataFrame(cfg.trial_dates).assign(date=lambda d: pd.to_datetime(d["date"]))
    trials_in = trials[(trials["date"] >= span_start) & (trials["date"] <= span_end)]
    trials_out = trials[~trials.index.isin(trials_in.index)]
    return all_quarters, span_end, span_start, trials_in, trials_out


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 10a · Quarterly indicators
    """)
    return


@app.cell
def _(MIN_CELL, all_quarters, cfg, data, np, pd):
    def pct(flags):
        """% True, suppressed when fewer than 11 patients or a numerator of 1-10."""
        _f = flags.dropna().astype(bool)
        _k, _n = int(_f.sum()), len(_f)
        if _n < MIN_CELL or 0 < _k < MIN_CELL:
            return np.nan
        return round(100 * _k / _n, 1)

    def med(values):
        _v = values.dropna()
        return round(float(_v.median()), 3) if len(_v) >= MIN_CELL else np.nan

    INDICATORS = {
        f"% nadir ≤ {cfg.nadir_cut_label} °C ({cfg.ttm_window_label})": lambda g: pct(g["nadir_low"]),
        "Median nadir (°C)": lambda g: med(g["nadir_c"]),
        "% febrile by 72 h": lambda g: pct(g["any_fever_72h"]),
        "Median % of hours 36–37.5 °C (0–72 h)": lambda g: med(g["pct_time_36–37.5_72h"]),
        "Median SD of hourly medians (0–24 h, °C)": lambda g: med(g["sd_c_24h"]),
        "Median ARV (0–24 h, °C/h)": lambda g: med(g["arv_c_per_h_24h"]),
        "% continuous paralytic ≤ 72 h": lambda g: pct(g["paralytic_72h"]),
        "In-hospital mortality (%)": lambda g: pct(g["in_hosp_death"]),
    }
    _rows = []
    for _q in all_quarters:
        _g = data[data["arrival_quarter"] == str(_q)]
        _row = {"quarter": str(_q), "quarter_start": _q.start_time.date().isoformat(),
                "n": len(_g) if len(_g) == 0 or len(_g) >= MIN_CELL else np.nan}
        _row.update({name: fn(_g) for name, fn in INDICATORS.items()})
        _row["note"] = "suppressed (n<11)" if 0 < len(_g) < MIN_CELL else ""
        _rows.append(_row)
    quarterly = pd.DataFrame(_rows)
    quarterly["n"] = quarterly["n"].astype("Int64")
    quarterly
    return INDICATORS, quarterly


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 10b · Trends with trial dates
    """)
    return


@app.cell
def _(INDICATORS, mo):
    indicator_choice = mo.ui.multiselect(options=list(INDICATORS), value=list(INDICATORS)[:4],
                                         label="Indicators to show")
    indicator_choice
    return (indicator_choice,)


@app.cell
def _(alt, span_end, span_start, theme, trials_in, trials_out):
    def trend_chart(quarterly, indicators):
        _x = alt.X("quarter_start:T", title="ED arrival (calendar quarter)",
                   axis=alt.Axis(format="%b %Y", labelAngle=-30),
                   scale=alt.Scale(domain=[span_start.isoformat(), span_end.isoformat()]))
        # Long format: indicator names contain '.', which Vega-Lite would read as nested fields.
        _long = quarterly.melt(id_vars=["quarter", "quarter_start", "n"], value_vars=list(indicators),
                               var_name="indicator", value_name="value")
        _rules = alt.Chart(trials_in.assign(date=trials_in["date"].dt.strftime("%Y-%m-%d"))).mark_rule(
            color=theme.REFERENCE_COLOR, strokeDash=[4, 3]).encode(x=alt.X("date:T"), tooltip=["label", "date", "note"])
        _labels = alt.Chart(trials_in.assign(date=trials_in["date"].dt.strftime("%Y-%m-%d"))).mark_text(
            align="left", dx=3, dy=-4, color=theme.REFERENCE_COLOR, fontSize=10).encode(
            x="date:T", y=alt.value(0), text="label")
        _panels = []
        for _name in indicators:
            _line = alt.Chart(_long[_long["indicator"] == _name]).mark_line(point=True, color=theme.BAR_COLOR).encode(
                x=_x, y=alt.Y("value:Q", title=_name, scale=alt.Scale(zero=False)),
                tooltip=["quarter", "n", "indicator", "value"])
            _panels.append(alt.layer(_line, _rules, _labels).properties(width=620, height=150))
        _foot = ("Trial dates outside the data span: "
                 + "; ".join(f"{r.label} ({r.date:%Y-%m-%d})" for r in trials_out.itertuples())
                 if len(trials_out) else "All trial dates fall inside the data span.")
        return alt.vconcat(*_panels).properties(
            title=alt.TitleParams("Temperature management by quarter (dashed grey lines: trial / guideline dates)",
                                  subtitle=[_foot], anchor="start"))

    return (trend_chart,)


@app.cell
def _(indicator_choice, quarterly, trend_chart):
    trend_chart(quarterly, indicator_choice.value)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 10c · Temperature curve by arrival year (heatmap)
    Each cell is the median (across patients) of the hourly median temperature. A shift
    from a long 33 °C plateau toward 36 °C or normothermia shows up as a colour change.
    """)
    return


@app.cell
def _(MIN_CELL, alt, cohort, hourly, np, theme):
    _h = hourly.merge(cohort[["encounter_id", "arrival_year"]], on="encounter_id")
    heatmap = (_h.groupby(["arrival_year", "hour"])["median"]
               .agg(n="size", median_temp_c="median").reset_index())
    _small = heatmap["n"] < MIN_CELL
    heatmap["median_temp_c"] = heatmap["median_temp_c"].round(2).where(~_small)
    heatmap["n"] = heatmap["n"].astype(float).where(~_small).astype("Int64")
    heatmap["note"] = np.where(_small, "suppressed (n<11)", "")
    heatmap_chart = alt.Chart(heatmap.dropna(subset=["median_temp_c"])).mark_rect().encode(
        x=alt.X("hour:O", title="Hours after ED arrival", axis=alt.Axis(values=list(range(0, 72, 6)))),
        y=alt.Y("arrival_year:O", title="Arrival year"),
        color=alt.Color("median_temp_c:Q", title="°C",
                        scale=alt.Scale(domain=[32, 34, 36.5, 38, 39], range=theme.TEMPERATURE_RAMP)),
        tooltip=["arrival_year", "hour", "n", "median_temp_c"],
    ).properties(width=620, height=max(60, 22 * heatmap["arrival_year"].nunique()),
                 title="Median hourly temperature by arrival year")
    heatmap_chart
    return heatmap, heatmap_chart


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 10d · Comparison across practice eras
    """)
    return


@app.cell
def _(cfg, data, era_labels, fmt_count, fmt_median_iqr, fmt_n_pct, pd):
    _eras = [e for e in era_labels(cfg.trial_dates) if e in set(data["era"])]
    _rows = []
    for _era in _eras:
        _g = data[data["era"] == _era]
        _rows.append({
            "Practice era": _era, "Encounters": fmt_count(len(_g)),
            f"Nadir ≤ {cfg.nadir_cut_label} °C ({cfg.ttm_window_label})": fmt_n_pct(_g["nadir_low"].sum(), len(_g)),
            "Nadir (°C)": fmt_median_iqr(_g["nadir_c"], 1),
            "Febrile by 72 h": fmt_n_pct(_g["any_fever_72h"].sum(), len(_g)),
            "% hours 36–37.5 °C (0–72 h)": fmt_median_iqr(_g["pct_time_36–37.5_72h"], 1),
            "SD of hourly medians (0–24 h)": fmt_median_iqr(_g["sd_c_24h"], 2),
            "ARV (0–24 h)": fmt_median_iqr(_g["arv_c_per_h_24h"], 3),
            "Continuous paralytic ≤ 72 h": fmt_n_pct(_g["paralytic_72h"].sum(), len(_g)),
            "In-hospital death": fmt_n_pct(_g["in_hosp_death"].sum(), len(_g)),
        })
    era_table = pd.DataFrame(_rows)
    era_table
    return (era_table,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 10e · Interrupted time series
    """)
    return


@app.cell
def _(MIN_CELL, cfg, data, fmt_p, np, pd, sm, trials_in):
    def its(flag_col, label):
        """Binomial segmented regression on quarterly counts; one level + slope change per trial."""
        _q = (data.dropna(subset=[flag_col]).assign(k=lambda d: d[flag_col].astype(bool))
              .groupby("arrival_quarter")["k"].agg(k="sum", n="size").reset_index())
        _q = _q[_q["n"] >= MIN_CELL].copy()
        _q["start"] = pd.PeriodIndex(_q["arrival_quarter"], freq="Q").start_time
        _q = _q.sort_values("start").reset_index(drop=True)
        _q["t"] = np.arange(len(_q))
        _breaks = [(r.label, r.date) for r in trials_in.itertuples()]
        _segments = np.searchsorted([d for _, d in _breaks], _q["start"], side="right")
        _per_seg = pd.Series(_segments).value_counts().reindex(range(len(_breaks) + 1), fill_value=0)
        if not _breaks:
            return [{"Indicator": label, "Term": "—", "Note": "skipped: no trial date inside the data span"}]
        if (_per_seg < 4).any():
            return [{"Indicator": label, "Term": "—",
                     "Note": "skipped: segments need >= 4 quarters with >= 11 patients; got "
                             + ", ".join(f"{n}" for n in _per_seg)}]
        if _q["k"].sum() == 0 or _q["k"].sum() == _q["n"].sum():
            return [{"Indicator": label, "Term": "—", "Note": "skipped: no variation in the indicator"}]
        _X = pd.DataFrame({"const": 1.0, "quarter": _q["t"]})
        for _lab, _d in _breaks:
            _post = (_q["start"] >= _d).astype(float)
            _t0 = _q.loc[_post.astype(bool), "t"].min()
            _X[f"level change at {_lab}"] = _post
            _X[f"slope change after {_lab}"] = _post * (_q["t"] - _t0)
        _fit = sm.GLM(np.column_stack([_q["k"], _q["n"] - _q["k"]]), _X,
                      family=sm.families.Binomial()).fit(cov_type="HC1")
        _ci = _fit.conf_int()
        return [{"Indicator": label, "Term": term, "Odds ratio": round(float(np.exp(_fit.params[term])), 3),
                 "95% CI low": round(float(np.exp(_ci.loc[term, 0])), 3),
                 "95% CI high": round(float(np.exp(_ci.loc[term, 1])), 3),
                 "p-value": fmt_p(_fit.pvalues[term]), "Quarters": len(_q), "Note": ""}
                for term in _X.columns if term != "const"]

    its_table = pd.DataFrame(its("nadir_low", f"% nadir ≤ {cfg.nadir_cut_label} °C ({cfg.ttm_window_label})") + its("any_fever_72h", "% febrile by 72 h"))
    its_table
    return (its_table,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 10f · Mean temperature over time — survivors vs non-survivors

    A patient's **mean temperature** in a window is the mean of their hourly medians
    (`mean_c_24h` / `mean_c_72h`, notebook 04). Each point is the **median across patients**
    arriving in that quarter or year, drawn at the middle of the period; the ribbon is a 95%
    bootstrap CI (`bootstrap_reps`, `seed`). Lines: all patients (grey), survived to discharge
    (green), died in hospital (black). Dotted vertical lines are the trial dates; the y-axis is the
    same 32–39 °C as notebook 07.

    *Reading it:* the 0–72 h mean covers only the hours a patient was charted, so patients who
    died or left early contribute a shorter window. A group with fewer than 11 patients in a
    period is not drawn — and when one outcome group is hidden the other is too, so it cannot be
    worked out from the all-patients count.
    """)
    return


@app.cell
def _(MIN_CELL, all_quarters, cfg, data, np, pd, span_end, span_start):
    _GROUPS = {"All patients": None, "Survived to discharge": False, "Died in hospital": True}

    def _median_ci(values):
        """Median across patients with a 95% bootstrap CI (patients resampled, fixed seed)."""
        _v = values.to_numpy(float)
        if len(_v) == 0:
            return np.nan, np.nan, np.nan
        _idx = np.random.default_rng(cfg.seed).integers(0, len(_v), (cfg.bootstrap_reps, len(_v)))
        _lo, _hi = np.percentile(np.median(_v[_idx], axis=1), [2.5, 97.5])
        return float(np.median(_v)), float(_lo), float(_hi)

    # (label as stored in the cohort, first day, last day); a partial first or last year is
    # clipped to the data span so its point sits in the middle of the months it covers.
    _periods = {
        "Quarter": ("arrival_quarter", [(q, q.start_time, q.end_time) for q in all_quarters]),
        "Year": ("arrival_year", [(y, pd.Timestamp(y, 1, 1), pd.Timestamp(y + 1, 1, 1))
                                  for y in range(all_quarters[0].year, all_quarters[-1].year + 1)]),
    }
    _rows = []
    for _bin, (_col, _list) in _periods.items():
        _key = data[_col].astype(str)
        for _label, _start, _end in _list:
            _start, _end = max(_start, span_start), min(_end, span_end)
            _g = data[_key == str(_label)]
            for _w in cfg.landmark_hours:
                for _group, _died in _GROUPS.items():
                    _sub = _g if _died is None else _g[_g["in_hosp_death"].eq(_died).fillna(False).astype(bool)]
                    _v = _sub[f"mean_c_{_w}h"].dropna()
                    _m, _lo, _hi = _median_ci(_v)
                    _rows.append({"time_bin": _bin, "period": str(_label), "period_mid": _start + (_end - _start) / 2,
                                  "window": f"0–{_w} h", "group": _group, "n": len(_v),
                                  "median_c": _m, "ci_low": _lo, "ci_high": _hi})
    survival_trend = pd.DataFrame(_rows)
    _stats = ["n", "median_c", "ci_low", "ci_high"]
    _small = survival_trend["n"].between(1, MIN_CELL - 1)
    _outcome = survival_trend["group"] != "All patients"
    _cell = survival_trend[["time_bin", "period", "window"]].agg("|".join, axis=1)
    _hide = _small | (_outcome & (_small & _outcome).groupby(_cell).transform("any"))
    survival_trend[_stats] = survival_trend[_stats].astype(float)
    survival_trend.loc[_hide, _stats] = np.nan
    survival_trend["note"] = np.where(_small, "suppressed (n<11)",
                                      np.where(_hide, "suppressed (other outcome group n<11)", ""))
    survival_trend = survival_trend.round({"median_c": 2, "ci_low": 2, "ci_high": 2})
    survival_trend["n"] = survival_trend["n"].astype("Int64")
    return (survival_trend,)


@app.cell
def _(alt, pd, span_end, span_start, theme, trials_in, trials_out):
    def survival_trend_chart(survival_trend, time_bin):
        """One panel per window: a line per group, 95% CI ribbons for the outcome groups, trial dates."""
        _groups = ["All patients", "Survived to discharge", "Died in hospital"]
        _colors = alt.Scale(domain=_groups, range=[theme.ALL_PATIENTS_COLOR, theme.SURVIVED_COLOR, theme.DIED_COLOR])
        # Same legend on both layers so Vega-Lite merges (not drops) it; full-opacity swatches, not the ribbon's.
        _legend = alt.Legend(orient="top", title=None, symbolOpacity=1)
        _y = alt.Scale(domain=[32, 39], clamp=True)  # same axis as notebook 07, at every site
        _x = alt.X("period_mid:T", title=f"ED arrival (calendar {time_bin.lower()})",
                   axis=alt.Axis(format="%Y", tickCount="year"),
                   scale=alt.Scale(domain=[span_start.isoformat(), span_end.isoformat()]))
        _d = survival_trend[survival_trend["time_bin"] == time_bin].assign(
            period_mid=lambda d: d["period_mid"].dt.strftime("%Y-%m-%d"))
        _trials = trials_in.assign(date=trials_in["date"].dt.strftime("%Y-%m-%d"))
        _bands = alt.Chart(pd.DataFrame({"lo": [32, 36], "hi": [34, 37.5], "fill": [theme.HYPOTHERMIA_BAND, theme.NORMOTHERMIA_BAND]})).mark_rect(
            opacity=0.25).encode(y=alt.Y("lo:Q", scale=_y), y2="hi:Q", fill=alt.Fill("fill:N", scale=None))
        _rules = alt.Chart(_trials).mark_rule(color=theme.REFERENCE_COLOR, strokeDash=[2, 3], strokeWidth=1.5).encode(
            x="date:T", tooltip=["label", "date", "note"])
        _labels = alt.Chart(_trials).mark_text(align="left", baseline="top", dx=3, dy=3, fontSize=10,
                                               color=theme.REFERENCE_COLOR).encode(x="date:T", y=alt.value(0), text="label")
        _panels = []
        for _i, _w in enumerate(dict.fromkeys(_d["window"])):
            _p = _d[_d["window"] == _w]
            _ribbon = alt.Chart(_p[_p["group"] != "All patients"]).mark_area(opacity=0.18).encode(
                x=_x, y=alt.Y("ci_low:Q", scale=_y), y2="ci_high:Q",
                color=alt.Color("group:N", scale=_colors, legend=_legend))
            _line = alt.Chart(_p).mark_line(point=True, strokeWidth=2).encode(
                x=_x, y=alt.Y("median_c:Q", scale=_y, title=f"Mean temperature, {_w} (°C)"),
                color=alt.Color("group:N", scale=_colors, legend=_legend),
                tooltip=["group", "period", "n", "median_c", "ci_low", "ci_high"])
            _layers = [_bands, _ribbon, _line, _rules] + ([_labels] if _i == 0 else [])
            _panels.append(alt.layer(*_layers).properties(width=640, height=220, title=f"{_w} after ED arrival"))
        _foot = ("Trial dates outside the data span (not drawn): "
                 + "; ".join(f"{r.label} ({r.date:%Y-%m-%d})" for r in trials_out.itertuples())
                 if len(trials_out) else "All trial dates fall inside the data span.")
        return alt.vconcat(*_panels).resolve_scale(color="shared").properties(title=alt.TitleParams(
            f"Mean temperature by ED-arrival {time_bin.lower()} — all patients, survivors, non-survivors",
            subtitle=["Point: median across patients of each patient's mean hourly temperature; ribbon: 95% bootstrap CI.",
                      "Dotted lines: trial dates. Shaded: 32–34 °C hypothermia target, 36–37.5 °C normothermia. "
                      "Groups with < 11 patients in a period are not drawn.",
                      _foot], anchor="start"))

    return (survival_trend_chart,)


@app.cell
def _(mo):
    trend_bin_choice = mo.ui.dropdown(options=["Year", "Quarter"], value="Year", label="Time bin")
    trend_bin_choice
    return (trend_bin_choice,)


@app.cell
def _(mo, survival_trend, survival_trend_chart, trend_bin_choice):
    mo.vstack([
        survival_trend_chart(survival_trend, trend_bin_choice.value),
        mo.ui.table(survival_trend[survival_trend["time_bin"] == trend_bin_choice.value].drop(columns="period_mid"),
                    page_size=12, selection=None),
    ])
    return


@app.cell
def _(
    INDICATORS,
    MIN_CELL,
    cfg,
    data,
    era_table,
    heatmap,
    heatmap_chart,
    its_table,
    mo,
    protect_tables,
    quarterly,
    survival_trend,
    survival_trend_chart,
    trend_chart,
    update_manifest,
    write_svg,
    write_table,
):
    # Complementary suppression (utils/disclosure_specs.py): hide cells that would reveal a count of
    # 1-10 - a quarter's % with its n gives the count, and n minus it the rest (e.g. survivors).
    # Overall totals are published in 02a / 05a / 09a, and per-year counts in 02a (encounters,
    # nadir <= 34 C, continuous paralytic), so the quarters, eras and 10f's patients per quarter must
    # not give a small cell back from them either. 10b and 10f's figures are drawn from the protected
    # tables (figures carry their values in hidden labels).
    _published = lambda v: int(v) if v == 0 or v >= MIN_CELL else None   # noqa: E731  (02a hides 1-10)
    _totals = {"nadir": data["nadir_low"].sum(), "febrile": data["any_fever_72h"].sum(),
               "paralytic": data["paralytic_72h"].sum(), "death": data["in_hosp_death"].sum()}
    _by_year = {str(_y): {"Encounters": _published(len(_g)), "nadir": _published(_g["nadir_low"].sum()),
                          "paralytic": _published(_g["paralytic_72h"].sum())}
                for _y, _g in data.groupby("arrival_year")}
    _t = protect_tables({"10a_quarterly_temp_management": quarterly, "10d_era_comparison": era_table,
                         "10f_mean_temp_by_survival": survival_trend}, {
        "N": len(data),
        "indicator_totals": {k: _published(v) for k, v in _totals.items() if _published(v) is not None},
        "by_year": _by_year,
    })
    _quarterly = _t["10a_quarterly_temp_management"]
    _survival = _t["10f_mean_temp_by_survival"]
    _written = [
        write_table(cfg, _quarterly, "10a_quarterly_temp_management"),
        write_svg(cfg, trend_chart(_quarterly, list(INDICATORS)), "10b_secular_trends"),
        write_table(cfg, heatmap, "10c_hourly_temp_heatmap_by_year"),
        write_svg(cfg, heatmap_chart, "10c_hourly_temp_heatmap_by_year"),
        write_table(cfg, _t["10d_era_comparison"], "10d_era_comparison"),
        write_table(cfg, its_table, "10e_interrupted_time_series"),
        # Period midpoints are plotting positions only; the table keeps the quarter / year label.
        write_table(cfg, _survival.drop(columns="period_mid"), "10f_mean_temp_by_survival"),
        write_svg(cfg, survival_trend_chart(_survival, "Quarter"), "10f_mean_temp_by_survival_quarterly"),
        write_svg(cfg, survival_trend_chart(_survival, "Year"), "10f_mean_temp_by_survival_yearly"),
    ]
    update_manifest(cfg, "10_secular_trends", _written)
    mo.callout(mo.md(f"Wrote {len(_written)} shared files."), kind="success")
    return


if __name__ == "__main__":
    app.run()
