import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium", app_title="04 · Temperature features")


@app.cell
def _():
    import warnings

    import altair as alt
    import marimo as mo
    import numpy as np
    import pandas as pd
    from lifelines import AalenJohansenFitter

    from utils.clif_io import load_analysis_cohort, read_intermediate, write_intermediate
    from utils.death_time import death_times
    from utils.config import load_config
    from utils import theme
    from utils.outputs import (
        fmt_count,
        fmt_median_iqr,
        synthetic_banner,
        update_manifest,
        write_svg,
        write_table,
        write_tables,
    )
    from utils.temp_features import (
        band_labels,
        hourly_bins,
        is_fever,
        nadir,
        time_in_band,
        time_to_first_fever,
        variability_metrics,
    )
    return (
        AalenJohansenFitter,
        alt,
        band_labels,
        death_times,
        fmt_count,
        fmt_median_iqr,
        hourly_bins,
        is_fever,
        load_analysis_cohort,
        load_config,
        mo,
        nadir,
        np,
        pd,
        read_intermediate,
        synthetic_banner,
        theme,
        time_in_band,
        time_to_first_fever,
        update_manifest,
        variability_metrics,
        warnings,
        write_intermediate,
        write_svg,
        write_table,
        write_tables,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # 04 · Temperature features — one row of metrics per patient

    **Definitions** (time zero = ED arrival; computed for each window in
    `landmark_hours`, i.e. 0–24 h and 0–72 h):

    | Metric | Definition |
    |---|---|
    | Hourly median | median of readings in each hour [h, h+1) |
    | SD, CV | SD of a patient's hourly medians; CV = SD / mean × 100. Needs ≥ 3 hourly bins |
    | ARV (°C/h) | time-weighted average real variability: Σ\|change between consecutive hourly medians\| ÷ hours elapsed |
    | Raw SD | SD of all individual readings (comparison only) |
    | Readings per hour | charting density (more readings during active cooling) |
    | Nadir | lowest reading in the TTM-proxy window (`ttm_proxy_window_h`; study 0–48 h), and the hour it occurred |
    | Fever | study: a reading **at or above** 38.0 °C (`fever_threshold_c` 38, `fever_inclusive` true); TTM2 / ERC-ESICM 2021 would be 37.7 with `fever_inclusive` false (> 37.7) |
    | Time to first fever | hours to the first fever 0–72 h; death first = competing event; discharge = censored |
    | Time in band | % of a patient's hourly medians in <32, 32–34, 34–36, 36–37.5, 37.5–threshold, > threshold |

    **Inputs.** `cohort.parquet` (01), `temps_clean.parquet` (03).

    **Outputs.**

    | File | What it holds |
    |---|---|
    | `04a_temperature_metric_summary.csv` | median [IQR] of every metric, per window |
    | `04b_time_to_first_fever.csv/.svg` | cumulative incidence of first fever (≥ 38.0 °C, the study threshold) by hour |
    | *(local only)* `temp_features.parquet`, `temp_hourly.parquet` | per-patient metrics and hourly medians for notebooks 05–10 |

    **What a site changes.** Nothing — only `config/config.json`.
    """)
    return


@app.cell
def _(load_analysis_cohort, load_config, read_intermediate):
    cfg = load_config()
    cohort = load_analysis_cohort(cfg)
    temps = read_intermediate(cfg, "temps_clean")
    temps = temps[temps["encounter_id"].isin(cohort["encounter_id"])]
    # Study settings give one curve (>= 38.0 C). 38.0 is kept if a site changes the threshold, so the
    # coordinating center can still pool the 38.0 curve.
    FEVER_THRESHOLDS = sorted({cfg.fever_threshold_c, 38.0})
    return FEVER_THRESHOLDS, cfg, cohort, temps


@app.cell
def _(cfg, synthetic_banner):
    synthetic_banner(cfg)
    return


@app.cell
def _(
    FEVER_THRESHOLDS,
    cfg,
    cohort,
    death_times,
    hourly_bins,
    is_fever,
    nadir,
    np,
    temps,
    time_in_band,
    time_to_first_fever,
    variability_metrics,
    write_intermediate,
):
    features = cohort[["encounter_id"]].set_index("encounter_id")

    # First recorded temperature and the nadir in the TTM-proxy window (study: 0-48 h).
    # Ties (same time) broken by value, so every run picks the same reading.
    _first = (temps.sort_values(["encounter_id", "hours", "vital_value"], kind="stable")
              .groupby("encounter_id").head(1).set_index("encounter_id"))
    features["first_temp_c"] = _first["vital_value"]
    features = features.join(nadir(temps, end_h=cfg.ttm_proxy_window_h).set_index("encounter_id"))

    # Per-window variability, fever and time-in-band.
    for _w in cfg.landmark_hours:
        _var = variability_metrics(temps, end_h=_w).set_index("encounter_id").add_suffix(f"_{_w}h")
        features = features.join(_var)
        _hb = time_in_band(hourly_bins(temps, end_h=_w), cfg.fever_threshold_c,
                           cfg.fever_inclusive).set_index("encounter_id")
        features = features.join(_hb.add_suffix(f"_{_w}h"))
        _febrile = temps[(temps["hours"] < _w) & is_fever(temps["vital_value"], cfg.fever_threshold_c, cfg.fever_inclusive)]
        features[f"any_fever_{_w}h"] = features.index.isin(_febrile["encounter_id"])

    # Time to first fever, 0-72 h. Follow-up ends at discharge or death, whichever is first.
    # Time of death as in notebook 05 (utils/death_time.py): a date-only death_dttm is replaced by
    # discharge_dttm, so no follow-up ends before ED arrival.
    _c = cohort.set_index("encounter_id")
    _death_h = death_times(_c, cfg.timezone)["death_any_h"]
    _end_h = np.fmin(_c["discharge_h"], _death_h)
    features["followup_end_h"] = _end_h
    features["died_by_72h"] = _death_h.le(72) & _death_h.le(_c["discharge_h"] + 24)
    for _thr in FEVER_THRESHOLDS:
        _f = time_to_first_fever(temps, _end_h, _thr, max_h=72, inclusive=cfg.fever_inclusive).set_index("encounter_id")
        _key = f"{_thr:g}".replace(".", "")
        features[f"fever_event_{_key}"] = _f["fever_event"]
        features[f"fever_time_h_{_key}"] = _f["fever_time_h"]

    features = features.reset_index()
    temp_hourly = hourly_bins(temps, end_h=72)
    write_intermediate(cfg, features, "temp_features")
    write_intermediate(cfg, temp_hourly, "temp_hourly")
    assert features["encounter_id"].is_unique
    return features, temp_hourly


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 04a · Metric summary (median [IQR] across patients)
    """)
    return


@app.cell
def _(band_labels, cfg, features, fmt_count, fmt_median_iqr, pd):
    _rows = [
        ("First recorded temperature (°C)", "first_temp_c", "0–72 h", 1),
        ("Nadir (°C)", "nadir_c", cfg.ttm_window_label, 1),
        ("Hours to nadir", "hours_to_nadir", cfg.ttm_window_label, 1),
    ]
    for _w in cfg.landmark_hours:
        _win = f"0–{_w} h"
        _rows += [
            ("Mean of hourly medians (°C)", f"mean_c_{_w}h", _win, 2),
            ("SD of hourly medians (°C)", f"sd_c_{_w}h", _win, 2),
            ("CV of hourly medians (%)", f"cv_pct_{_w}h", _win, 2),
            ("ARV (°C per hour)", f"arv_c_per_h_{_w}h", _win, 3),
            ("SD of raw readings (°C)", f"raw_sd_c_{_w}h", _win, 2),
            ("Readings per hour", f"readings_per_hour_{_w}h", _win, 2),
            ("Hours with ≥1 reading", f"n_hours_{_w}h", _win, 0),
        ]
        _rows += [(f"% of hours {b} °C", f"pct_time_{b}_{_w}h", _win, 1) for b in band_labels(cfg.fever_threshold_c, cfg.fever_inclusive)]
    metric_summary = pd.DataFrame([
        {"Metric": label, "Window": win,
         "Patients with a value": fmt_count(features[col].notna().sum()),
         "Median [IQR]": fmt_median_iqr(features[col], digits)}
        for label, col, win, digits in _rows
    ])
    metric_summary
    return (metric_summary,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 04b · Time to first fever (cumulative incidence, death as competing event)
    """)
    return


@app.cell
def _(FEVER_THRESHOLDS, cfg, mo):
    fever_choice = mo.ui.dropdown(options=[f"{t:g}" for t in FEVER_THRESHOLDS],
                                  value=f"{cfg.fever_threshold_c:g}", label="Fever threshold shown (°C)")
    fever_choice
    return (fever_choice,)


@app.cell
def _(AalenJohansenFitter, FEVER_THRESHOLDS, features, np, pd, warnings):
    _grid = np.arange(0, 73)
    _rows = []
    for _thr in FEVER_THRESHOLDS:
        _key = f"{_thr:g}".replace(".", "")
        _t = features[f"fever_time_h_{_key}"].to_numpy(float)
        _fev = features[f"fever_event_{_key}"].to_numpy(bool)
        # Event codes: 1 = fever, 2 = died before fever (competing), 0 = censored (discharged / 72 h).
        _died_first = ~_fev & features["died_by_72h"].to_numpy(bool) & (_t < 72)
        _code = np.where(_fev, 1, np.where(_died_first, 2, 0))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            _aj = AalenJohansenFitter(calculate_variance=False, seed=0).fit(_t, _code, event_of_interest=1)
        _cif = _aj.cumulative_density_.iloc[:, 0]
        _at_risk = [(_t >= h).sum() for h in _grid]
        _rows.append(pd.DataFrame({
            "threshold_c": f"{_thr:g}", "hour": _grid,
            "at_risk": _at_risk,
            "cumulative_pct_febrile": 100 * _cif.reindex(_cif.index.union(_grid)).ffill().reindex(_grid).fillna(0).to_numpy(),
        }))
    fever_curve = pd.concat(_rows, ignore_index=True).round({"cumulative_pct_febrile": 2})
    # Hide hours with fewer than 11 patients still at risk.
    _small = fever_curve["at_risk"] < 11
    fever_curve["at_risk"] = fever_curve["at_risk"].astype(float).where(~_small)
    fever_curve.loc[_small, "cumulative_pct_febrile"] = np.nan
    fever_curve["note"] = np.where(_small, "suppressed (n<11)", "")
    return (fever_curve,)


@app.cell
def _(alt, cfg, fever_choice, fever_curve, theme):
    _legend = "Fever: reading ≥ (°C)" if cfg.fever_inclusive else "Fever threshold (°C)"

    def fever_chart(data):
        return alt.Chart(data).mark_line(interpolate="step-after").encode(
            x=alt.X("hour:Q", title="Hours after ED arrival", scale=alt.Scale(domain=[0, 72])),
            y=alt.Y("cumulative_pct_febrile:Q", title="Cumulative % with first fever"),
            color=alt.Color("threshold_c:N", title=_legend,
                            scale=alt.Scale(range=[theme.FEVER_COLOR, theme.TERRACOTTA])),
            tooltip=["threshold_c", "hour", "cumulative_pct_febrile", "at_risk"],
        ).properties(width=600, height=280, title="Time to first fever (death = competing event)")

    fever_chart(fever_curve[fever_curve["threshold_c"] == fever_choice.value])
    return (fever_chart,)


@app.cell
def _(
    cfg,
    cohort,
    fever_chart,
    fever_curve,
    metric_summary,
    mo,
    update_manifest,
    write_svg,
    write_table,
    write_tables,
):
    # write_tables also hides cells that would reveal a count of 1-10 by subtraction (complementary
    # suppression, utils/disclosure_specs.py): 04a's "Patients with a value" against the cohort size.
    # 04b is a cumulative-incidence curve: numbers at risk keep the < 11 rule only.
    _written = [
        *write_tables(cfg, {"04a_temperature_metric_summary": metric_summary}, {"N": len(cohort)}),
        write_table(cfg, fever_curve, "04b_time_to_first_fever"),
        write_svg(cfg, fever_chart(fever_curve), "04b_time_to_first_fever"),
    ]
    update_manifest(cfg, "04_temperature_features", _written)
    mo.callout(mo.md(f"Wrote {len(_written)} shared files plus `temp_features.parquet` and "
                     "`temp_hourly.parquet` (local)."), kind="success")
    return


if __name__ == "__main__":
    app.run()
