import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium", app_title="09 · Neurologic recovery (GCS)")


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
        read_intermediate,
    )
    from utils.codes import PARALYTICS
    from utils.config import load_config
    from utils import theme
    from utils.outputs import (
        fmt_count,
        fmt_median_iqr,
        fmt_n_pct,
        suppress_small,
        synthetic_banner,
        update_manifest,
        write_svg,
        write_table,
        write_tables,
    )
    from utils.temp_features import tertiles
    return (
        PARALYTICS,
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
        read_intermediate,
        suppress_small,
        synthetic_banner,
        tertiles,
        theme,
        update_manifest,
        write_svg,
        write_table,
        write_tables,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # 09 · Neurologic recovery — GCS improvement by temperature group

    CLIF 2.1 has no mRS or CPC (notebook 05d), so early neurologic recovery is measured
    with the **Glasgow Coma Scale (gcs_total)**:

    | Measure | Definition |
    |---|---|
    | Baseline GCS | first valid GCS 0–6 h after ED arrival |
    | Best GCS | highest valid GCS 24–72 h |
    | GCS change | best − baseline (patients with both) |
    | Awakening | any valid GCS ≥ 13 by 72 h |

    **Valid GCS.** A GCS recorded within 6 h after a continuous paralytic was running
    (administered, dose > 0) is excluded — it cannot be assessed under neuromuscular
    blockade. *Sensitivity:* additionally keep only GCS with a RASS ≥ −2 charted within
    ±1 h (not deeply sedated).

    **Temperature groups.** Nadir ≤ `nadir_cut_c` (default 34 °C) in the TTM-proxy window
    (`ttm_proxy_window_h`; study 0–48 h); SD tertile (0–24 h); any fever
    (0–72 h); practice era. Descriptive only — deaths and withdrawal of care before 24 h
    mean "best GCS 24–72 h" exists only for early survivors.

    **Inputs.** `cohort` (01), `temp_features` (04); raw `patient_assessments`,
    `medication_admin_continuous`.

    **Outputs.**

    | File | What it holds |
    |---|---|
    | `09a_gcs_improvement_by_temp_group.csv` | baseline, best, change and awakening per group (main + RASS sensitivity) |
    | `09b_gcs_trajectory.csv/.svg` | 6-hourly median GCS per group |

    **What a site changes.** Nothing — only `config/config.json`.
    """)
    return


@app.cell
def _(connect, load_analysis_cohort, load_config, read_intermediate):
    cfg = load_config()
    con = connect()
    cohort = load_analysis_cohort(cfg)
    features = read_intermediate(cfg, "temp_features").set_index("encounter_id").loc[cohort["encounter_id"]]
    return cfg, cohort, con, features


@app.cell
def _(cfg, synthetic_banner):
    synthetic_banner(cfg)
    return


@app.cell
def _(PARALYTICS, clifpy_outlier_clean, cfg, cohort, con, load_events, pd):
    _ass = load_events(cfg, "patient_assessments", cohort, "recorded_dttm",
                       ["assessment_category", "numerical_value"],
                       where="lower(assessment_category) IN ('gcs_total', 'rass')",
                       start_h=0, end_h=72, con=con)
    _ass["assessment_category"] = _ass["assessment_category"].str.lower()
    _ass = clifpy_outlier_clean(cfg, "patient_assessments", _ass.replace({"assessment_category": {"rass": "RASS"}}))
    _ass = _ass.dropna(subset=["numerical_value"])
    gcs = _ass[_ass["assessment_category"] == "gcs_total"][["encounter_id", "hours", "numerical_value"]].rename(
        columns={"numerical_value": "gcs"})
    rass = _ass[_ass["assessment_category"] == "RASS"][["encounter_id", "hours", "numerical_value"]].rename(
        columns={"numerical_value": "rass"})

    # Paralytic running = any administered, dose > 0 paralytic row in the previous 6 h.
    _nmb_sql = ", ".join(f"'{m}'" for m in PARALYTICS)
    _nmb = load_events(cfg, "medication_admin_continuous", cohort, "admin_dttm", ["med_dose"],
                       where=f"med_category IN ({_nmb_sql}) AND mar_action_group = 'administered' AND med_dose > 0",
                       start_h=-6, end_h=72, con=con)[["encounter_id", "hours"]].rename(columns={"hours": "nmb_h"})
    # Ties (same time) broken by encounter and value, so every run gives the same result.
    _g = gcs.sort_values(["hours", "encounter_id", "gcs"], kind="stable").reset_index(drop=True)
    _last_nmb = pd.merge_asof(_g, _nmb.sort_values("nmb_h"), left_on="hours", right_on="nmb_h",
                              by="encounter_id", direction="backward")  # same rows/order as _g
    gcs = _g.assign(valid=~(_last_nmb["hours"] - _last_nmb["nmb_h"]).le(6).to_numpy())

    # Sensitivity: nearest RASS within +/-1 h must be >= -2.
    _near = pd.merge_asof(gcs, rass.sort_values(["hours", "encounter_id", "rass"], kind="stable"), on="hours", by="encounter_id",
                          direction="nearest", tolerance=1.0)
    gcs["valid_rass"] = gcs["valid"].to_numpy() & _near["rass"].ge(-2).to_numpy()
    return (gcs,)


@app.cell
def _(cfg, cohort, features, np, tertiles):
    groupings = {
        f"Nadir ≤ {cfg.nadir_cut_label} °C ({cfg.ttm_window_label})": np.where(
            features["nadir_c"].isna(), None,
            np.where(features["nadir_c"] <= cfg.nadir_cut_c, f"≤ {cfg.nadir_cut_label} °C", f"> {cfg.nadir_cut_label} °C")),
        "SD of hourly medians, tertile (0–24 h)": tertiles(features["sd_c_24h"]).to_numpy(),
        f"Any fever {cfg.fever_label} (0–72 h)":
            np.where(features["any_fever_72h"], "Fever", "No fever"),
        "Practice era": cohort.set_index("encounter_id").loc[features.index, "era"].to_numpy(),
    }
    group_frame = features[[]].copy()
    for _k, _v in groupings.items():
        group_frame[_k] = _v
    return (group_frame,)


@app.cell
def _(fmt_count, fmt_median_iqr, fmt_n_pct, gcs, group_frame, pd):
    def gcs_summary(valid_col, label):
        _v = gcs[gcs[valid_col]]
        _base = (_v[_v["hours"] < 6].sort_values(["encounter_id", "hours", "gcs"], kind="stable")
                 .groupby("encounter_id")["gcs"].first())
        _best = _v[_v["hours"].between(24, 72, inclusive="left")].groupby("encounter_id")["gcs"].max()
        _awake = _v[_v["gcs"] >= 13].groupby("encounter_id").size().gt(0)
        _per = group_frame.copy()
        _per["baseline"], _per["best"] = _base, _best
        _per["change"] = _per["best"] - _per["baseline"]
        _per["awake"] = _awake.reindex(_per.index, fill_value=False)
        _rows = []
        for _grouping in group_frame.columns:
            for _grp, _d in [("All", _per), *_per.groupby(_grouping)]:
                if _grp == "All" and _grouping != group_frame.columns[0]:
                    continue
                _both = _d.dropna(subset=["change"])
                _rows.append({
                    "Analysis": label, "Grouping": "All patients" if _grp == "All" else _grouping, "Group": _grp,
                    "Patients": fmt_count(len(_d)),
                    "Baseline GCS 0–6 h": fmt_median_iqr(_d["baseline"], 0),
                    "Best GCS 24–72 h": fmt_median_iqr(_d["best"], 0),
                    "Patients with both": fmt_count(len(_both)),
                    "GCS change (best − baseline)": fmt_median_iqr(_both["change"], 0),
                    "Awakening (GCS ≥ 13) by 72 h": fmt_n_pct(_d["awake"].sum(), len(_d)),
                })
        return _rows

    gcs_table = pd.DataFrame(
        gcs_summary("valid", "Main: GCS not under paralytic")
        + gcs_summary("valid_rass", "Sensitivity: also RASS ≥ −2 within 1 h")
    )
    gcs_table
    return (gcs_table,)


@app.cell
def _(gcs, group_frame, np, pd, suppress_small):
    # 6-hourly trajectory: per patient median GCS in each 6 h bin, then median across patients.
    _v = gcs[gcs["valid"]].assign(bin6=lambda d: (np.floor(d["hours"] / 6) * 6).astype(int))
    _pp = _v.groupby(["encounter_id", "bin6"])["gcs"].median().reset_index()
    _parts = []
    for _grouping in group_frame.columns:
        _m = _pp.merge(group_frame[[_grouping]].rename(columns={_grouping: "group"}),
                       left_on="encounter_id", right_index=True).dropna(subset=["group"])
        _agg = _m.groupby(["group", "bin6"])["gcs"].agg(n="size", median="median",
                                                         q1=lambda s: s.quantile(0.25),
                                                         q3=lambda s: s.quantile(0.75)).reset_index()
        _parts.append(_agg.assign(grouping=_grouping))
    gcs_trajectory = pd.concat(_parts, ignore_index=True)[["grouping", "group", "bin6", "n", "median", "q1", "q3"]]
    gcs_trajectory = gcs_trajectory.rename(columns={"bin6": "hours_bin_start"})
    gcs_trajectory = suppress_small(gcs_trajectory, ["n"], ["median", "q1", "q3"])
    gcs_trajectory["n"] = gcs_trajectory["n"].astype("Int64")
    return (gcs_trajectory,)


@app.cell
def _(alt, theme):
    def gcs_chart(data):
        """One panel per grouping, each with its own colour scale (utils/theme.py):
        nadir <= cut = blue, > cut = red; fever = brick, no fever = grey; others fixed order."""
        _rows = [
            alt.Chart(data[data["grouping"] == g]).mark_line(point=True).encode(
                x=alt.X("hours_bin_start:Q", title="Hours after ED arrival (6 h bins)"),
                y=alt.Y("median:Q", title="Median GCS total", scale=alt.Scale(domain=[3, 15])),
                color=alt.Color("group:N", title=None, scale=theme.group_scale(data.loc[data["grouping"] == g, "group"])),
                tooltip=["group", "hours_bin_start", "n", "median", "q1", "q3"],
            ).properties(width=520, height=200, title=alt.TitleParams(g, anchor="start", fontSize=12))
            for g in dict.fromkeys(data["grouping"])
        ]
        return alt.vconcat(*_rows).resolve_scale(color="independent")
    return (gcs_chart,)


@app.cell
def _(gcs_chart, gcs_trajectory):
    gcs_chart(gcs_trajectory)
    return


@app.cell
def _(
    cfg,
    cohort,
    gcs_chart,
    gcs_table,
    gcs_trajectory,
    mo,
    update_manifest,
    write_svg,
    write_table,
    write_tables,
):
    # write_tables also hides cells that would reveal a count of 1-10 by subtraction (complementary
    # suppression, utils/disclosure_specs.py), e.g. "All patients" minus the groups of a grouping.
    # 09b is a trajectory over time: it keeps the < 11 rule only.
    _written = [
        *write_tables(cfg, {"09a_gcs_improvement_by_temp_group": gcs_table}, {"N": len(cohort)}),
        write_table(cfg, gcs_trajectory, "09b_gcs_trajectory"),
        write_svg(cfg, gcs_chart(gcs_trajectory), "09b_gcs_trajectory"),
    ]
    update_manifest(cfg, "09_neuro_recovery", _written)
    mo.callout(mo.md(f"Wrote {len(_written)} shared files."), kind="success")
    return


if __name__ == "__main__":
    app.run()
