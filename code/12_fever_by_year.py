import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium", app_title="12 · Fever by arrival year")


@app.cell
def _():
    # Imports. Helpers used only here are in utils/fever_by_year.py (window_flags, fever_cif_ci).
    import altair as alt
    import marimo as mo
    import numpy as np
    import pandas as pd

    from utils import fever_by_year as fever
    from utils import theme
    from utils.clif_io import load_analysis_cohort, read_intermediate
    from utils.competing_risks import cif_auc_pct
    from utils.config import PROJECT_ROOT, load_config
    from utils.outputs import (
        MIN_CELL,
        fmt_count,
        fmt_p,
        protect_tables,
        synthetic_banner,
        update_manifest,
        write_svg,
        write_table,
        write_tables_html,
    )

    return (
        MIN_CELL,
        PROJECT_ROOT,
        alt,
        cif_auc_pct,
        fever,
        fmt_count,
        fmt_p,
        load_analysis_cohort,
        load_config,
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
        write_tables_html,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # 12 · Time to first fever by arrival year (C4, C5)

    Has fever after cardiac arrest become more common or earlier over the years? Everything uses
    the **main study** definitions (TTM proxy = at least 6 hourly median temperatures ≤ 34 °C within
    **0–48 h** of ED arrival; fever = a reading **≥ 38.0 °C**). The section codes (C4, C5) come from
    the mentor review that requested them (November 2026).

    | Section | Question | Shared outputs |
    |---|---|---|
    | C4 | Time to first fever per arrival year, with 95% confidence bands; is a later year associated with fever? | `C4a_fever_cif_by_year_ci.csv`, `C4b` / `C4c` figures, `C4d_fever_by_year_ci.csv`, `C4e_fever_model.csv` |
    | C5 | One fever number per year (area under the fever curve) and its trend | `C5a_fever_auc_by_year.csv`, `C5b_fever_auc_trend.csv`, `C5c` figure |

    **Needs:** notebooks 00–10 run first. **Writes:** aggregate files only, to
    `output/final_no_phi/12_fever_by_year/`, each explained in `C0_output_guide.md`. Every table
    passes the small-cell rule and complementary suppression. **For pooling:** C4a (the curves
    with their numbers at risk) and C5a (one value + CI per year) are what the coordinating center
    combines across sites (`coordinating_center/`).
    """)
    return


@app.cell
def _(fever, load_analysis_cohort, load_config, read_intermediate):
    cfg = load_config()
    if not (cfg.intermediate_dir / "temp_features.parquet").exists():
        raise FileNotFoundError("Run the main study first (uv run python run_all.py, or notebooks 00-10).")
    assert (cfg.ttm_proxy_window_h, cfg.fever_threshold_c, cfg.fever_inclusive) == (48, 38.0, True), (
        "This notebook expects the study settings: TTM-proxy window 48 h, fever >= 38.0 °C.")
    out_cfg = cfg.for_part("12")   # same settings, shared files go to final_no_phi/12_fever_by_year/
    cohort = load_analysis_cohort(cfg)
    ids = cohort["encounter_id"]
    # Patient-level inputs (in memory only; this notebook writes aggregate tables only).
    temps = read_intermediate(cfg, "temps_clean").query("encounter_id in @ids")
    hourly = read_intermediate(cfg, "temp_hourly").query("encounter_id in @ids")
    features = read_intermediate(cfg, "temp_features").set_index("encounter_id").reindex(ids)
    baseline = read_intermediate(cfg, "baseline").set_index("encounter_id").reindex(ids)
    year = cohort.set_index("encounter_id")["arrival_year"].astype(str)
    W = cfg.ttm_proxy_window_h
    FEVER_KEY = f"{cfg.fever_threshold_c:g}".replace(".", "")
    # TTM proxy over 0-48 h (for the explanatory fever model, C4e), exactly as notebooks 02 / 07 / 08.
    flags0 = fever.window_flags(temps, hourly, ids, 0, W, cfg.nadir_cut_c)
    return FEVER_KEY, W, baseline, cfg, features, flags0, ids, out_cfg, year


@app.cell
def _(cfg, synthetic_banner):
    synthetic_banner(cfg)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## C4 · Time to first fever by year with 95% confidence bands, and a fever model

    **Curves and bands (C4a).** Notebook 04b's curve, one per arrival year: cumulative incidence of
    the first reading ≥ 38.0 °C, 0–72 h (Aalen–Johansen; death before fever = competing event;
    discharge ends follow-up), with a pointwise **95% confidence band** per year (delta method).
    Hours with < 11 patients still at risk are hidden. Where two years' bands do not
    overlap at an hour, the difference at that hour is unlikely to be chance alone. **C4b** = one
    small panel per year (band + the all-years curve dashed); **C4c** = all years on one plot.
    **C4d** = % febrile with 95% CI at 24, 48 and 72 h.

    **Model (C4e).** Is a later arrival year associated with a higher likelihood of fever?
    Cause-specific Cox model for the time to first fever in 0–72 h (death and discharge end
    follow-up), with **arrival year as a number (per 1 year later)**:

    1. unadjusted;
    2. + age, sex, first temperature and readings per hour (more charting finds more fevers);
    3. + TTM proxy (0–48 h) and continuous paralytic ≤ 72 h — *explanatory only*: cooling and
       paralysis happen during follow-up and prevent fever directly, so this model asks how much
       of the trend the decline in TTM accounts for, not a causal adjustment.

    HR > 1 = fever more likely per later year. Exploratory; the proportional-hazards assumption
    and a competing-risks (Fine–Gray) model are not checked here (lifelines has no Fine–Gray).
    """)
    return


@app.cell
def _(FEVER_KEY, MIN_CELL, features, fever, np, pd, year):
    _f = features.join(year.rename("arrival_year"))
    _grid = np.arange(73)
    _parts = []
    for _y, _g in [*_f.groupby("arrival_year"), ("All years", _f)]:
        _t = _g[f"fever_time_h_{FEVER_KEY}"].to_numpy(float)
        _fev = _g[f"fever_event_{FEVER_KEY}"].to_numpy(bool)
        _died_first = ~_fev & _g["died_by_72h"].to_numpy(bool) & (_t < 72)
        _at_risk = np.array([(_t >= _h).sum() for _h in _grid])
        _cif, _lo, _hi = fever.fever_cif_ci(_t, _fev, _died_first, _grid)
        _hide = _at_risk < MIN_CELL
        _parts.append(pd.DataFrame({
            "arrival_year": str(_y), "hour": _grid, "at_risk": np.where(_hide, np.nan, _at_risk),
            "cumulative_pct_febrile": np.where(_hide, np.nan, np.round(100 * _cif, 2)),
            "ci_low": np.where(_hide, np.nan, np.round(100 * _lo, 2)),
            "ci_high": np.where(_hide, np.nan, np.round(100 * _hi, 2)),
            "note": np.where(_hide, "suppressed (n<11)", ""),
        }))
    c4a = pd.concat(_parts, ignore_index=True)
    c4a["at_risk"] = c4a["at_risk"].astype("Int64")
    return (c4a,)


@app.cell
def _(alt, c4a, cfg, pd, theme):
    _by_year = c4a[c4a["arrival_year"] != "All years"].dropna(subset=["cumulative_pct_febrile"])
    _all = c4a[c4a["arrival_year"] == "All years"].dropna(subset=["cumulative_pct_febrile"])
    _years, _colors = theme.year_colors(_by_year["arrival_year"].unique())
    _color = alt.Color("arrival_year:N", title="Arrival year", scale=alt.Scale(domain=_years, range=_colors))
    _x = alt.X("hour:Q", title="Hours after ED arrival", scale=alt.Scale(domain=[0, 72], nice=False),
               axis=alt.Axis(values=list(range(0, 73, 12))))
    _y = alt.Y("cumulative_pct_febrile:Q", title="Cumulative % with first fever")
    _tip = ["arrival_year", "hour", "cumulative_pct_febrile", "ci_low", "ci_high", "at_risk"]
    _sub = [f"Cumulative incidence of the first reading {cfg.fever_label} (Aalen–Johansen; death before fever = competing event).",
            "Shaded = pointwise 95% confidence band. Hours with < 11 patients at risk are hidden."]

    def _panel(d, color_value):
        _band = alt.Chart(d).mark_area(interpolate="step-after", opacity=0.25, color=color_value).encode(
            x=_x, y=alt.Y("ci_low:Q", title="Cumulative % with first fever"), y2="ci_high:Q")
        _line = alt.Chart(d).mark_line(interpolate="step-after", strokeWidth=2, color=color_value).encode(
            x=_x, y=_y, tooltip=_tip)
        _ref = alt.Chart(_all).mark_line(interpolate="step-after", strokeDash=[5, 3], strokeWidth=1.2,
                                         color=theme.INK).encode(x=_x, y=_y)
        return alt.layer(_band, _ref, _line)

    _panels = [_panel(_by_year[_by_year["arrival_year"] == y], c).properties(
        width=220, height=150, title=alt.TitleParams(str(y), anchor="start", fontSize=12))
        for y, c in zip(_years, _colors)]
    _rows = [alt.hconcat(*_panels[i:i + 4]) for i in range(0, len(_panels), 4)]
    c4b_chart = alt.vconcat(*_rows).properties(title=alt.TitleParams(
        "Time to first fever by arrival year, with 95% confidence bands (dashed black = all years)",
        subtitle=_sub + ["Bands that do not overlap at an hour = the two years differ at that hour beyond chance."],
        anchor="start"))
    _band = alt.Chart(_by_year).mark_area(interpolate="step-after", opacity=0.12).encode(
        x=_x, y=alt.Y("ci_low:Q", title="Cumulative % with first fever"), y2="ci_high:Q",
        color=_color)   # same encoding as the lines, so the legend is shared
    _lines = alt.Chart(_by_year).mark_line(interpolate="step-after", strokeWidth=2).encode(
        x=_x, y=_y, color=_color, tooltip=_tip)
    _end = _by_year.sort_values("hour").groupby("arrival_year").tail(1)
    _labels = alt.Chart(_end).mark_text(align="left", dx=4, fontSize=10, color=theme.INK).encode(
        x=_x, y=_y, text="arrival_year:N")
    c4c_chart = alt.layer(_band, _lines, _labels).properties(width=620, height=320, title=alt.TitleParams(
        "Time to first fever by arrival year — all years on one plot, 95% confidence bands",
        subtitle=_sub + ["Year labels at the end of each curve; one panel per year: C4b."], anchor="start"))
    c4b_chart
    return c4b_chart, c4c_chart


@app.cell
def _(c4c_chart):
    c4c_chart
    return


@app.cell
def _(c4a, features, fmt_count, pd, year):
    _n = features.join(year.rename("arrival_year")).groupby("arrival_year").size()
    _rows = []
    for _y in [*sorted(_n.index), "All years"]:
        _d = c4a[c4a["arrival_year"] == str(_y)].set_index("hour")
        _r = {"Arrival year": str(_y), "Encounters": fmt_count(_n.sum() if _y == "All years" else _n[_y])}
        for _h in (24, 48, 72):
            _v = _d.loc[_h] if _h in _d.index else None
            _r[f"% febrile by {_h} h (95% CI)"] = (
                "suppressed (n<11)" if _v is None or pd.isna(_v["cumulative_pct_febrile"])
                else f"{_v['cumulative_pct_febrile']:.1f} ({_v['ci_low']:.1f}–{_v['ci_high']:.1f})")
        _rows.append(_r)
    c4d = pd.DataFrame(_rows)
    c4d
    return (c4d,)


@app.cell
def _(FEVER_KEY, W, baseline, features, flags0, fmt_count, fmt_p, np, pd, year):
    from lifelines import CoxPHFitter as _Cox
    from lifelines.exceptions import ConvergenceError as _CE

    _d = pd.DataFrame({
        "t": features[f"fever_time_h_{FEVER_KEY}"].astype(float),
        "e": features[f"fever_event_{FEVER_KEY}"].astype(float),
        "year": pd.to_numeric(year, errors="coerce"),
        "age_per10": baseline["age"] / 10,
        "male": baseline["sex_category"].str.lower().eq("male").astype(float),
        "first_temp_c": features["first_temp_c"],
        "readings_per_hour_72h": features["readings_per_hour_72h"],
        "ttm_proxy": flags0["sustained"].reindex(features.index).astype(float),
        "paralytic_72h": baseline["paralytic_72h"].astype(float),
    })
    _d["t"] = _d["t"].clip(lower=0.01)   # a fever at time zero: keep the patient (Cox needs time > 0)
    _models = {
        "1 · unadjusted": [],
        "2 · + age, sex, first temperature, readings per hour": ["age_per10", "male", "first_temp_c", "readings_per_hour_72h"],
        f"3 · model 2 + TTM proxy (0–{W} h), continuous paralytic (explanatory)":
            ["age_per10", "male", "first_temp_c", "readings_per_hour_72h", "ttm_proxy", "paralytic_72h"],
    }
    _rows = []
    for _name, _cov in _models.items():
        _m = _d[["t", "e", "year", *_cov]].dropna()
        _m = _m.loc[:, _m.nunique() > 1]
        _ev = int(_m["e"].sum())
        _r = {"Model": _name, "Exposure": "arrival year (per 1 year later)",
              "Patients": fmt_count(len(_m)), "Fever events": fmt_count(_ev)}
        if "year" not in _m or _ev < 10 * (_m.shape[1] - 2) or _ev < 11:
            _rows.append(_r | {"Note": "not fitted: too few events or no variation in year"})
            continue
        try:
            _s = _Cox().fit(_m, "t", "e").summary.loc["year"]
        except _CE:
            _rows.append(_r | {"Note": "did not converge"})
            continue
        _rows.append(_r | {"HR": round(float(np.exp(_s["coef"])), 3),
                           "95% CI low": round(float(_s["exp(coef) lower 95%"]), 3),
                           "95% CI high": round(float(_s["exp(coef) upper 95%"]), 3),
                           "p-value": fmt_p(_s["p"]),
                           "Adjusted for": ", ".join(c for c in _cov if c in _m) or "—",
                           "Note": "exploratory; cause-specific hazard of fever"})
    c4e = pd.DataFrame(_rows)
    c4e
    return (c4e,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## C5 · One fever-trend number per year: area under the fever curve

    For each arrival year, the **area under that year's C4a curve** from 0 to 72 h, divided by
    the largest possible area (100% × 72 h) and shown as a **percentage**. It summarises the whole
    curve in one number: the **average % of patients who have already had a fever, across the
    first 72 h**. A year in which fevers come earlier *or* more often has a larger area.
    (Example: if half of the patients had their first fever exactly at 36 h, the area would be
    25%.) 95% CI: bootstrap, patients resampled within each year (`bootstrap_reps`, `seed`).
    **C5b** = the linear trend across years (percentage points per year, bootstrap 95% CI).
    Years with fewer than 11 patients are not shown.
    """)
    return


@app.cell
def _(FEVER_KEY, MIN_CELL, cfg, cif_auc_pct, features, fmt_count, np, pd, year):
    _f = features.join(year.rename("arrival_year"))
    _t_all = _f[f"fever_time_h_{FEVER_KEY}"].to_numpy(float)
    _fev_all = _f[f"fever_event_{FEVER_KEY}"].to_numpy(bool)
    _code_all = np.where(_fev_all, 1, np.where(_f["died_by_72h"].to_numpy(bool) & (_t_all < 72), 2, 0))
    _groups = {str(y): np.flatnonzero(_f["arrival_year"].to_numpy() == y) for y in sorted(_f["arrival_year"].unique())}
    _ok = {y: i for y, i in _groups.items() if len(i) >= MIN_CELL}
    _rng = np.random.default_rng(cfg.seed)
    _boot = np.empty((cfg.bootstrap_reps, len(_ok)))
    for _r in range(cfg.bootstrap_reps):
        for _j, _i in enumerate(_ok.values()):
            _s = _rng.choice(_i, len(_i), replace=True)
            _boot[_r, _j] = cif_auc_pct(_t_all[_s], _code_all[_s], 72)
    _rows = []
    for _j, (_y, _i) in enumerate(_ok.items()):
        _lo, _hi = np.percentile(_boot[:, _j], [2.5, 97.5])
        _rows.append({"Arrival year": _y, "Encounters": fmt_count(len(_i)),
                      "Fever AUC 0–72 h (%)": round(cif_auc_pct(_t_all[_i], _code_all[_i], 72), 1),
                      "95% CI low": round(_lo, 1), "95% CI high": round(_hi, 1)})
    for _y in set(_groups) - set(_ok):
        _rows.append({"Arrival year": _y, "Encounters": fmt_count(len(_groups[_y])), "Note": "suppressed (n<11)"})
    _rows.append({"Arrival year": "All years", "Encounters": fmt_count(len(_f)),
                  "Fever AUC 0–72 h (%)": round(cif_auc_pct(_t_all, _code_all, 72), 1)})
    c5a = pd.DataFrame(_rows).sort_values("Arrival year", key=lambda s: s.str.replace("All years", "9999")).reset_index(drop=True)
    _x = np.array([float(y) for y in _ok])
    _est = np.array([r["Fever AUC 0–72 h (%)"] for r in _rows[:len(_ok)]])
    if len(_x) >= 3:
        _slope = float(np.polyfit(_x, _est, 1)[0])
        _bs = np.array([np.polyfit(_x, _b, 1)[0] for _b in _boot])
        _blo, _bhi = np.percentile(_bs, [2.5, 97.5])
        c5b = pd.DataFrame([{"Measure": "Linear trend in fever AUC across arrival years",
                             "Years": f"{_x.min():.0f}–{_x.max():.0f}", "Percentage points per year": round(_slope, 2),
                             "95% CI low": round(float(_blo), 2), "95% CI high": round(float(_bhi), 2),
                             "Note": "unweighted least-squares line through the yearly AUCs; CI by bootstrap"}])
    else:
        c5b = pd.DataFrame([{"Measure": "Linear trend in fever AUC across arrival years",
                             "Note": "not estimated: fewer than 3 years with >= 11 patients"}])
    c5a
    return c5a, c5b


@app.cell
def _(alt, c5a, c5b, pd, theme):
    _d = c5a[(c5a["Arrival year"] != "All years") & c5a["Fever AUC 0–72 h (%)"].notna()].copy()
    _d["year"] = _d["Arrival year"].astype(int)
    _all = c5a.loc[c5a["Arrival year"] == "All years", "Fever AUC 0–72 h (%)"]
    _x = alt.X("year:O", title="Arrival year", axis=alt.Axis(labelAngle=0))
    _y = alt.Y("Fever AUC 0–72 h (%):Q", title="Fever AUC, 0–72 h (% of maximum)", scale=alt.Scale(zero=True))
    _bars = alt.Chart(_d).mark_rule(strokeWidth=2, color=theme.MAROON).encode(
        x=_x, y=alt.Y("95% CI low:Q", title="Fever AUC, 0–72 h (% of maximum)"), y2="95% CI high:Q")
    _pts = alt.Chart(_d).mark_circle(size=90, color=theme.MAROON, opacity=1).encode(
        x=_x, y=_y, tooltip=["Arrival year", "Encounters", "Fever AUC 0–72 h (%)", "95% CI low", "95% CI high"])
    _layers = [_bars, _pts]
    if len(_all) and pd.notna(_all.iloc[0]):
        _layers.append(alt.Chart(pd.DataFrame({"y": [_all.iloc[0]]})).mark_rule(
            strokeDash=[5, 3], color=theme.INK).encode(y="y:Q"))
    _t = c5b.iloc[0]
    _trend = (f"Trend: {_t['Percentage points per year']:+.2f} percentage points per year "
              f"(95% CI {_t['95% CI low']:+.2f} to {_t['95% CI high']:+.2f})" if "Percentage points per year" in c5b
              and pd.notna(_t.get("Percentage points per year")) else "Trend: not estimated")
    c5c_chart = alt.layer(*_layers).properties(width=520, height=280, title=alt.TitleParams(
        "Fever across arrival years — area under each year's fever curve (0–72 h)",
        subtitle=["Each point = area under that year's cumulative-incidence curve of first fever (C4a), as % of the "
                  "maximum (100% × 72 h):",
                  "the average % of patients already febrile across the first 72 h. Bars = 95% bootstrap CI; "
                  "dashed = all years.", _trend + "."], anchor="start"))
    c5c_chart
    return (c5c_chart,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Write the outputs

    **Privacy step.** Shared tables pass the n < 11 rule and complementary suppression
    (`utils/disclosure_specs.py`, `spec_c`: C4d / C5a rows must add up to the cohort, C4e patients
    and events are complements of the cohort); figures are drawn from the tables. C4a is a curve
    with numbers at risk and keeps the primary rule only (hours with < 11 at risk hidden), as 04b.
    A styled copy of every table (`*_tables.html`) is written next to them.
    """)
    return


@app.cell
def _(PROJECT_ROOT, c4a, c4b_chart, c4c_chart, c4d, c4e, c5a, c5b, c5c_chart, cfg, ids, mo, out_cfg,
      protect_tables, update_manifest, write_svg, write_table, write_tables_html):
    _t = protect_tables({"C4d_fever_by_year_ci": c4d, "C4e_fever_model": c4e,
                         "C5a_fever_auc_by_year": c5a, "C5b_fever_auc_trend": c5b},
                        {"N": len(ids)})   # cohort size is published (01b), so differences with it count
    _shared = [write_table(out_cfg, _df, _name) for _name, _df in _t.items()]
    _shared += [
        write_table(out_cfg, c4a, "C4a_fever_cif_by_year_ci"),     # curve: < 11 at-risk rule only (as 04b)
        write_svg(out_cfg, c4b_chart, "C4b_fever_cif_by_year_panels"),
        write_svg(out_cfg, c4c_chart, "C4c_fever_cif_by_year_overlay"),
        write_svg(out_cfg, c5c_chart, "C5c_fever_auc_by_year"),
    ]
    _guide = out_cfg.final_dir / f"{cfg.file_prefix}_C0_output_guide.md"
    _guide.write_text((PROJECT_ROOT / "guides" / "12_output_guide_template.md").read_text(encoding="utf-8").format(
        prefix=cfg.file_prefix, data_kind="SYNTHETIC TEST DATA — not study results" if cfg.is_synthetic
        else "study data (aggregate; every count 0 or ≥ 11)"), encoding="utf-8")
    _shared.append(_guide)
    update_manifest(out_cfg, "12_fever_by_year", _shared)
    _html = write_tables_html(out_cfg.final_dir, cfg.file_prefix)
    mo.callout(mo.md(f"Wrote {len(_shared)} shared files (+ `{_html.name if _html else '—'}`) to "
                     f"`{out_cfg.final_dir}`."), kind="success")
    return


if __name__ == "__main__":
    app.run()
