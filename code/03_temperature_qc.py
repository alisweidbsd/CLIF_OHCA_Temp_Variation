import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium", app_title="03 · Temperature QC")


@app.cell
def _():
    import altair as alt
    import marimo as mo
    import numpy as np
    import pandas as pd

    from utils.clif_io import (
        clifpy_outlier_clean,
        connect,
        load_analysis_cohort,
        load_events,
        temperature_override,
        write_intermediate,
    )
    from utils.config import load_config
    from utils import theme
    from utils.outputs import (
        fmt_count,
        fmt_median_iqr,
        fmt_n_pct,
        synthetic_banner,
        update_manifest,
        write_svg,
        write_table,
    )
    return (
        alt,
        clifpy_outlier_clean,
        connect,
        fmt_count,
        fmt_median_iqr,
        fmt_n_pct,
        load_analysis_cohort,
        load_config,
        load_events,
        mo,
        np,
        pd,
        synthetic_banner,
        temperature_override,
        theme,
        update_manifest,
        write_intermediate,
        write_svg,
        write_table,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # 03 · Temperature QC — look at every raw value before excluding any

    **Why.** clifpy's generic plausible range for `temp_c` is 32–44 °C. That range was not
    built for deliberate cooling: a patient held at 32–33 °C can truly read just under 32.
    So this notebook first shows the **full raw distribution** (including values that look
    like Fahrenheit), and only then applies the study's documented range
    (`temp_c_bounds` in config, 30–44 °C to start) through clifpy's outlier handler.
    Review the histogram and the range table, then confirm or change `temp_c_bounds`.

    **Inputs.** `cohort.parquet` (notebook 01); raw `vitals` temp_c readings 0–72 h
    after ED arrival.

    **Outputs.**

    | File | What it holds |
    |---|---|
    | `03a_raw_temp_histogram.csv/.svg` | raw readings in 0.1 °C bins (25–45 °C), bounds marked |
    | `03b_temp_range_counts.csv` | readings and encounters in each range, incl. °F-looking values |
    | `03c_measurement_density.csv` | how often temperature is charted (readings per hour, gaps) |
    | `03d_exclusions_applied.csv` | readings set to missing by the plausible-range rule |
    | *(local only)* `temps_clean.parquet` | cleaned readings for notebooks 04–10 |

    Fahrenheit-looking values (86–113) are **counted and excluded, never converted**.

    **What a site changes.** Possibly `temp_c_bounds` in `config/config.json` after review.
    """)
    return


@app.cell
def _(connect, load_analysis_cohort, load_config):
    cfg = load_config()
    con = connect()
    cohort = load_analysis_cohort(cfg)
    return cfg, cohort, con


@app.cell
def _(cfg, synthetic_banner):
    synthetic_banner(cfg)
    return


@app.cell
def _(cfg, cohort, con, load_events):
    # Every raw temp_c row 0-72 h after ED arrival, nothing excluded yet.
    raw = load_events(cfg, "vitals", cohort, "recorded_dttm", ["vital_category", "vital_value"],
                      where="vital_category = 'temp_c'", start_h=0, end_h=72, con=con)
    return (raw,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 03a · Raw distribution
    """)
    return


@app.cell
def _(alt, cfg, np, pd, raw, theme):
    _v = raw["vital_value"].dropna()
    _in = _v[(_v >= 25) & (_v < 45)]
    _bins = np.floor(_in * 10) / 10
    histogram = _bins.value_counts().sort_index().rename_axis("bin_start_c").reset_index(name="readings")
    histogram = (pd.DataFrame({"bin_start_c": np.round(np.arange(25, 45, 0.1), 1)})
                 .merge(histogram.assign(bin_start_c=histogram["bin_start_c"].round(1)), how="left")
                 .fillna({"readings": 0}))
    histogram["readings"] = histogram["readings"].astype(int)
    # Bins with 1-10 readings are suppressed (shown as empty).
    histogram["readings"] = histogram["readings"].where(~histogram["readings"].between(1, 10)).astype("Int64")
    histogram = histogram[histogram["bin_start_c"].between(_in.min() - 0.5, _in.max() + 0.5)] if len(_in) else histogram

    _lo, _hi = cfg.temp_c_bounds
    _bars = alt.Chart(histogram).mark_bar(color=theme.BAR_COLOR).encode(
        x=alt.X("bin_start_c:Q", title="Temperature (°C), 0.1 °C bins", bin=False),
        y=alt.Y("readings:Q", title="Readings"),
        tooltip=["bin_start_c", "readings"],
    )
    _rules = alt.Chart(pd.DataFrame({"x": [_lo, _hi], "label": [f"lower bound {_lo:g}", f"upper bound {_hi:g}"]})).mark_rule(
        color=theme.LAKE, strokeDash=[4, 3]).encode(x="x:Q", tooltip=["label"])
    histogram_chart = (_bars + _rules).properties(
        width=640, height=260,
        title="Raw temperature readings, 0–72 h after ED arrival (dashed blue lines: plausible range used)")
    histogram_chart
    return histogram, histogram_chart


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 03b · Readings by range
    """)
    return


@app.cell
def _(cfg, fmt_count, pd, raw):
    _lo, _hi = cfg.temp_c_bounds
    _ranges = [
        ("< 25 °C", None, 25), ("25–30 °C", 25, 30), ("30–32 °C", 30, 32), ("32–34 °C", 32, 34),
        ("34–36 °C", 34, 36), ("36–37.5 °C", 36, 37.5), ("37.5–38.3 °C", 37.5, 38.3),
        ("38.3–40 °C", 38.3, 40), ("40–44 °C", 40, 44), ("44–86 (implausible)", 44, 86),
        ("86–113 (looks like °F)", 86, 113), ("> 113", 113, None),
    ]
    _v = raw["vital_value"]
    _rows = []
    for _label, _a, _b in _ranges:
        _m = pd.Series(True, index=raw.index)
        if _a is not None:
            _m &= _v >= _a
        if _b is not None:
            _m &= _v < _b
        _kept = "yes" if (_a is not None and _a >= _lo and _b is not None and _b <= _hi) else (
            "no" if (_b is not None and _b <= _lo) or (_a is not None and _a >= _hi) else "partly")
        _rows.append({"Range": _label, "Readings": fmt_count(_m.sum()),
                      "Encounters with ≥1 reading": fmt_count(raw.loc[_m, "encounter_id"].nunique()),
                      f"Kept by {_lo:g}–{_hi:g} °C rule": _kept})
    _na = _v.isna()
    _rows.append({"Range": "missing value", "Readings": fmt_count(_na.sum()),
                  "Encounters with ≥1 reading": fmt_count(raw.loc[_na, "encounter_id"].nunique()),
                  f"Kept by {_lo:g}–{_hi:g} °C rule": "no"})
    range_counts = pd.DataFrame(_rows)
    range_counts
    return (range_counts,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 03d · Apply the plausible range (clifpy outlier handling)
    """)
    return


@app.cell
def _(
    cfg,
    clifpy_outlier_clean,
    fmt_count,
    pd,
    raw,
    temperature_override,
    write_intermediate,
):
    _cleaned = clifpy_outlier_clean(cfg, "vitals", raw, temperature_override(cfg))
    _lo, _hi = cfg.temp_c_bounds
    _v = raw["vital_value"]
    temps_clean = _cleaned.dropna(subset=["vital_value"])[["encounter_id", "hours", "vital_value"]]
    write_intermediate(cfg, temps_clean.reset_index(drop=True), "temps_clean")

    _lost_all = raw["encounter_id"].nunique() - temps_clean["encounter_id"].nunique()
    exclusions = pd.DataFrame([
        ("Raw temp_c readings, 0–72 h", fmt_count(len(raw))),
        ("  … missing value", fmt_count(_v.isna().sum())),
        (f"  … below {_lo:g} °C (set to missing)", fmt_count((_v < _lo).sum())),
        (f"  … above {_hi:g} °C (set to missing)", fmt_count((_v > _hi).sum())),
        ("Readings kept", fmt_count(len(temps_clean))),
        ("Encounters with ≥1 kept reading", fmt_count(temps_clean["encounter_id"].nunique())),
        ("Encounters left with no kept reading", fmt_count(_lost_all)),
        ("Rule", f"clifpy apply_outlier_handling with temp_c range {_lo:g}–{_hi:g} °C "
                 "(clifpy default 32–44 °C; study floor lowered for deliberate cooling)"),
    ], columns=["Measure", "Value"])
    assert len(temps_clean) == ((_v >= _lo) & (_v <= _hi)).sum(), "clifpy result differs from the configured range"
    exclusions
    return exclusions, temps_clean


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 03c · How often is temperature charted?
    Charting frequency changes the variability metrics (more readings during active
    cooling), so it is reported here and used as an adjustment variable in notebook 08.
    """)
    return


@app.cell
def _(cohort, fmt_count, fmt_median_iqr, pd, temps_clean):
    _rows = []
    _groups = [("All years", temps_clean)] + [
        (str(y), temps_clean[temps_clean["encounter_id"].isin(cohort.loc[cohort["arrival_year"] == y, "encounter_id"])])
        for y in sorted(cohort["arrival_year"].unique())
    ]
    for _name, _t in _groups:
        for _label, _a, _b in [("0–24 h", 0, 24), ("24–72 h", 24, 72), ("0–72 h", 0, 72)]:
            _w = _t[(_t["hours"] >= _a) & (_t["hours"] < _b)].sort_values(["encounter_id", "hours"])
            _per = _w.groupby("encounter_id").agg(n=("hours", "size"), first=("hours", "min"), last=("hours", "max"))
            _rate = _per["n"] / (_per["last"] - _per["first"]).clip(lower=1)
            _gaps = _w.groupby("encounter_id")["hours"].diff().dropna()
            _max_gap = _w.groupby("encounter_id")["hours"].apply(lambda h: h.diff().max()).dropna()
            _stats = [fmt_median_iqr(_rate, 2), fmt_median_iqr(_gaps, 2), fmt_median_iqr(_max_gap, 1)]
            if 0 < len(_per) < 11:  # suppress by number of patients, not number of gaps
                _stats = [fmt_count(len(_per))] * 3
            _rows.append({
                "Arrival year": _name, "Window": _label,
                "Encounters with readings": fmt_count(len(_per)),
                "Readings per hour (per encounter)": _stats[0],
                "Hours between readings": _stats[1],
                "Longest gap per encounter (h)": _stats[2],
            })
    density = pd.DataFrame(_rows)
    density
    return (density,)


@app.cell
def _(
    cfg,
    density,
    exclusions,
    histogram,
    histogram_chart,
    mo,
    range_counts,
    update_manifest,
    write_svg,
    write_table,
):
    _written = [
        write_table(cfg, histogram, "03a_raw_temp_histogram"),
        write_svg(cfg, histogram_chart, "03a_raw_temp_histogram"),
        write_table(cfg, range_counts, "03b_temp_range_counts"),
        write_table(cfg, density, "03c_measurement_density"),
        write_table(cfg, exclusions, "03d_exclusions_applied"),
    ]
    update_manifest(cfg, "03_temperature_qc", _written)
    mo.callout(mo.md(f"Wrote {len(_written)} shared files and `temps_clean.parquet` (local)."), kind="success")
    return


if __name__ == "__main__":
    app.run()
