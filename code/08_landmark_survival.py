import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium", app_title="08 · Landmark survival")


@app.cell
def _():
    import altair as alt
    import marimo as mo
    import numpy as np
    import pandas as pd
    from lifelines import CoxPHFitter, KaplanMeierFitter
    from lifelines.exceptions import ConvergenceError
    from lifelines.statistics import multivariate_logrank_test

    from utils.clif_io import load_analysis_cohort, read_intermediate
    from utils.config import era_labels, load_config
    from utils import theme
    from utils.outputs import (
        MIN_CELL,
        fmt_count,
        fmt_p,
        synthetic_banner,
        update_manifest,
        write_svg,
        write_table,
        write_tables,
        protect_tables,
    )
    from utils.temp_features import landmark_frame, sustained_low, tertiles
    return (
        ConvergenceError,
        CoxPHFitter,
        KaplanMeierFitter,
        MIN_CELL,
        alt,
        era_labels,
        fmt_count,
        fmt_p,
        landmark_frame,
        load_analysis_cohort,
        load_config,
        mo,
        multivariate_logrank_test,
        np,
        pd,
        protect_tables,
        read_intermediate,
        sustained_low,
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
    # 08 · Landmark survival — does early temperature control relate to outcome?

    **Design.** Temperature metrics are measured over the first *L* hours after ED arrival
    (L = 24 or 72, the `landmark_hours`). Follow-up starts **at the landmark**, so only
    patients alive and still in hospital at *L* hours are included. This avoids
    immortal-time bias (patients who die early cannot be credited with a "stable"
    temperature). Follow-up runs to **day 30 after ED arrival**.

    * **In-hospital death** (primary) and **death or hospice**: patients discharged alive
      (not to hospice) are counted as event-free through day 30.
    * **30-day death**: uses every recorded death time (see notebook 05c for how complete
      post-discharge deaths are at this site).

    **Strata.** Nadir ≤ `nadir_cut_c` (default 34 °C) in the TTM-proxy window (`ttm_proxy_window_h`;
    study 0–48 h); tertiles of SD and of ARV of hourly medians in 0–*L* h; any fever in 0–*L* h;
    practice era. The nadir stratum is used only at landmarks at or after the end of its
    window — otherwise it would use temperatures recorded after follow-up starts.

    **The TTM proxy** (setting `km_sustained_proxy`; on for the study since 2026-11-11; sensitivity
    runs may turn it off). Adds a second stratum and Cox exposure: ≥ 6 hourly medians ≤ 34 °C
    in the same TTM-proxy window (the proxy of 02a / 07d). Same landmark rule as the nadir.
    Patients with no kept reading in the window are not classified, as for the nadir.

    **Exploratory Cox models** (one exposure at a time) adjust for age, sex, first
    temperature, vasopressor/inotrope ≤ 24 h and readings per hour (charting density).
    They are only fitted with ≥ 10 events per model term. Associations, not causal effects.

    **Inputs.** `cohort` (01), `temp_features` (04), `outcomes` (05), `baseline` (06);
    `temp_hourly` (04) only when `km_sustained_proxy` is on.

    **Outputs.**

    | File | What it holds |
    |---|---|
    | `08a_km_table.csv` | survival every 12 h after the landmark, per landmark × outcome × stratum (at-risk < 11 hidden) |
    | `08b_km_curves.svg` | primary-outcome curves, one panel per landmark × stratifier |
    | `08c_logrank.csv` | log-rank test, patients and events per stratum |
    | `08d_cox_exploratory.csv` | adjusted hazard ratios with 95% CI |
    | `08e_landmark_exclusions.csv` | encounters excluded at each landmark (died or discharged before it) |

    **What a site changes.** Nothing — only `config/config.json`.
    """)
    return


@app.cell
def _(load_analysis_cohort, load_config, read_intermediate, sustained_low):
    cfg = load_config()
    cohort = load_analysis_cohort(cfg)
    data = (
        cohort.set_index("encounter_id")[["era", "discharge_h"]]
        .join(read_intermediate(cfg, "temp_features").set_index("encounter_id"))
        .join(read_intermediate(cfg, "outcomes").set_index("encounter_id").drop(columns="discharge_h"))
        .join(read_intermediate(cfg, "baseline").set_index("encounter_id")[["age", "sex_category", "vasopressor_24h"]])
        .reset_index()
    )
    if cfg.km_sustained_proxy:
        # TTM proxy: >= 6 hourly medians <= 34 °C in the TTM-proxy window (1 = yes, 0 = no),
        # computed as in 02a / 07d. No kept reading in the window (no nadir) -> NaN = not classified.
        _cooled = sustained_low(read_intermediate(cfg, "temp_hourly"), max_c=34, min_hours=6,
                                end_h=cfg.ttm_proxy_window_h)
        data["sustained_le34"] = (data["encounter_id"].isin(_cooled.index).astype(float)
                                  .where(data["nadir_c"].notna()))
    OUTCOMES = {
        "In-hospital death (primary)": "in_hosp_death_h",
        "Death or hospice": "death_or_hospice_h",
        "30-day death": "death_any_h",
    }
    return OUTCOMES, cfg, data


@app.cell
def _(cfg, synthetic_banner):
    synthetic_banner(cfg)
    return


@app.cell
def _(cfg, era_labels, np, tertiles):
    # Strata measured over the TTM-proxy window: used only at landmarks at or after the end of
    # that window, so they never use temperatures recorded after follow-up starts.
    NADIR_LABEL = f"Nadir ≤ {cfg.nadir_cut_label} °C ({cfg.ttm_window_label})"
    SUSTAINED_LABEL = f"TTM proxy: ≥ 6 hourly medians ≤ 34 °C ({cfg.ttm_window_label})"
    WINDOW_STRATA = [NADIR_LABEL] + ([SUSTAINED_LABEL] if cfg.km_sustained_proxy else [])

    def strata(df, landmark):
        """Stratifier name -> label per row (NaN = not classifiable)."""
        _nadir = df["nadir_c"]
        _fever = df[f"any_fever_{landmark}h"]
        _eras = [e for e in era_labels(cfg.trial_dates) if e in set(df["era"])]
        _out = {}
        if landmark >= cfg.ttm_proxy_window_h:  # window must be over before follow-up starts
            _out[NADIR_LABEL] = np.where(
                _nadir.isna(), None,
                np.where(_nadir <= cfg.nadir_cut_c, f"≤ {cfg.nadir_cut_label} °C", f"> {cfg.nadir_cut_label} °C"))
            if cfg.km_sustained_proxy:
                _out[SUSTAINED_LABEL] = np.where(
                    df["sustained_le34"].isna(), None,
                    np.where(df["sustained_le34"] == 1, "TTM proxy (≥ 6 h ≤ 34 °C)", "Not TTM proxy (< 6 h)"))
        return _out | {
            f"SD of hourly medians, tertile (0–{landmark} h)": tertiles(df[f"sd_c_{landmark}h"]).to_numpy(),
            f"ARV, tertile (0–{landmark} h)": tertiles(df[f"arv_c_per_h_{landmark}h"]).to_numpy(),
            f"Any fever {cfg.fever_label} (0–{landmark} h)":
                np.where(_fever, "Fever", "No fever"),
            "Practice era": df["era"].where(df["era"].isin(_eras)).to_numpy(),
        }
    return NADIR_LABEL, SUSTAINED_LABEL, WINDOW_STRATA, strata


@app.cell
def _(
    KaplanMeierFitter,
    MIN_CELL,
    OUTCOMES,
    WINDOW_STRATA,
    cfg,
    data,
    fmt_count,
    fmt_p,
    landmark_frame,
    multivariate_logrank_test,
    np,
    pd,
    strata,
):
    HORIZON_H = 30 * 24
    km_parts, logrank_rows, exclusion_rows = [], [], []
    for _L in cfg.landmark_hours:
        _grid = np.arange(0, HORIZON_H - _L + 1, 12)
        for _outcome, _event_col in OUTCOMES.items():
            _df = data.assign(event_h=data[_event_col])
            _all, _kept = landmark_frame(_df[["encounter_id", "event_h", "discharge_h"]], _L, HORIZON_H)
            _kept = _kept.merge(data, on="encounter_id", suffixes=("", "_d"))
            for _reason, _n in _all["lm_excluded"].value_counts().items():
                exclusion_rows.append({"Landmark (h)": _L, "Outcome": _outcome,
                                       "Excluded": _reason or "kept (alive in hospital at landmark)",
                                       "Encounters": fmt_count(_n)})
            if _L < cfg.ttm_proxy_window_h:
                for _name in WINDOW_STRATA:
                    logrank_rows.append({"Landmark (h)": _L, "Outcome": _outcome, "Stratifier": _name,
                                         "Stratum": f"not estimated: window ends after the {_L} h landmark"})
            for _strat_name, _labels in strata(_kept, _L).items():
                _s = _kept.assign(stratum=_labels).dropna(subset=["stratum"])
                _ok = _s.groupby("stratum").filter(lambda g: len(g) >= MIN_CELL)
                for _stratum, _g in _s.groupby("stratum"):
                    _row = {"Landmark (h)": _L, "Outcome": _outcome, "Stratifier": _strat_name,
                            "Stratum": _stratum, "Patients": fmt_count(len(_g)),
                            "Events": fmt_count(_g["lm_event"].sum())}
                    logrank_rows.append(_row)
                    if len(_g) < MIN_CELL:
                        continue
                    _km = KaplanMeierFitter().fit(_g["lm_time_h"], _g["lm_event"])
                    _at_risk = np.array([(_g["lm_time_h"] >= t).sum() for t in _grid])
                    _surv = _km.survival_function_at_times(_grid).to_numpy()
                    _hide = _at_risk < MIN_CELL
                    km_parts.append(pd.DataFrame({
                        "landmark_h": _L, "outcome": _outcome, "stratifier": _strat_name, "stratum": _stratum,
                        "hours_after_landmark": _grid,
                        "at_risk": np.where(_hide, np.nan, _at_risk),
                        "survival_pct": np.where(_hide, np.nan, np.round(100 * _surv, 2)),
                        "note": np.where(_hide, "suppressed (n<11)", ""),
                    }))
                if _ok["stratum"].nunique() > 1:
                    _lr = multivariate_logrank_test(_ok["lm_time_h"], _ok["stratum"], _ok["lm_event"])
                    logrank_rows.append({"Landmark (h)": _L, "Outcome": _outcome, "Stratifier": _strat_name,
                                         "Stratum": "log-rank test", "Patients": fmt_count(len(_ok)),
                                         "Events": fmt_count(_ok["lm_event"].sum()),
                                         "Chi-square": round(_lr.test_statistic, 2),
                                         "df": _lr.degrees_of_freedom, "p-value": fmt_p(_lr.p_value)})
    km_table = pd.concat(km_parts, ignore_index=True)
    km_table["at_risk"] = km_table["at_risk"].astype("Int64")
    # Stratifier without its window suffix, so 24 h and 72 h panels line up in one row.
    km_table.insert(3, "stratifier_base", km_table["stratifier"].str.replace(r" \(0–\d+ h\)$", "", regex=True))
    logrank = pd.DataFrame(logrank_rows)
    landmark_exclusions = pd.DataFrame(exclusion_rows)
    return km_table, landmark_exclusions, logrank


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Explore the curves
    """)
    return


@app.cell
def _(OUTCOMES, cfg, km_table, mo):
    landmark_choice = mo.ui.dropdown(options=[str(h) for h in cfg.landmark_hours],
                                     value=str(cfg.landmark_hours[0]), label="Landmark (h)")
    outcome_choice = mo.ui.dropdown(options=list(OUTCOMES), value=list(OUTCOMES)[0], label="Outcome")
    stratifier_choice = mo.ui.dropdown(options=list(dict.fromkeys(km_table["stratifier_base"])),
                                       value=km_table["stratifier_base"].iloc[0], label="Stratify by")
    mo.hstack([landmark_choice, outcome_choice, stratifier_choice], justify="start")
    return landmark_choice, outcome_choice, stratifier_choice


@app.cell
def _(alt, theme):
    def km_chart(data, facet=False):
        """KM curves. Colours (utils/theme.py): TTM proxy / nadir <= cut = blue, not = red;
        fever = brick, no fever = grey; tertiles and eras in the fixed categorical order.
        facet=True: one row per stratifier (own colour scale), one column per landmark."""
        def _one(d, width, height):
            return alt.Chart(d).mark_line(interpolate="step-after").encode(
                x=alt.X("hours_after_landmark:Q", title="Hours after landmark"),
                y=alt.Y("survival_pct:Q", title="Survival (%)", scale=alt.Scale(zero=False)),
                color=alt.Color("stratum:N", title=None, scale=theme.group_scale(d["stratum"])),
                tooltip=["stratum", "hours_after_landmark", "survival_pct", "at_risk"],
            ).properties(width=width, height=height)
        if facet:
            _rows = [
                _one(data[data["stratifier_base"] == s], 300, 180)
                .facet(column=alt.Column("landmark_h:N", title="Landmark (h)"))
                .properties(title=alt.TitleParams(s, anchor="start", fontSize=12))
                for s in dict.fromkeys(data["stratifier_base"])
            ]
            return alt.vconcat(*_rows).resolve_scale(color="independent")
        return _one(data, 600, 300)
    return (km_chart,)


@app.cell
def _(
    km_chart,
    km_table,
    landmark_choice,
    logrank,
    mo,
    outcome_choice,
    stratifier_choice,
):
    _sel = km_table[(km_table["landmark_h"] == int(landmark_choice.value))
                    & (km_table["outcome"] == outcome_choice.value)
                    & (km_table["stratifier_base"] == stratifier_choice.value)]
    _lr = logrank[(logrank["Landmark (h)"] == int(landmark_choice.value))
                  & (logrank["Outcome"] == outcome_choice.value)
                  & logrank["Stratifier"].str.startswith(stratifier_choice.value)]
    mo.vstack([km_chart(_sel), mo.ui.table(_lr, selection=None)])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Landmark exclusions and exploratory Cox models
    """)
    return


@app.cell
def _(landmark_exclusions):
    landmark_exclusions
    return


@app.cell
def _(
    ConvergenceError,
    CoxPHFitter,
    NADIR_LABEL,
    OUTCOMES,
    SUSTAINED_LABEL,
    cfg,
    data,
    fmt_count,
    fmt_p,
    landmark_frame,
    np,
    pd,
):
    _rows, _skipped = [], []  # skipped rows go last so the column order matches the study's
    for _L in cfg.landmark_hours:
        _exposures = {}
        if _L >= cfg.ttm_proxy_window_h:  # window must be over before follow-up starts
            _exposures[NADIR_LABEL] = ("nadir_low", 1.0, "yes vs no")
            if cfg.km_sustained_proxy:
                _exposures[SUSTAINED_LABEL] = ("sustained_le34", 1.0, "yes vs no")
        _exposures |= {
            f"SD of hourly medians (0–{_L} h)": (f"sd_c_{_L}h", 0.5, "per 0.5 °C"),
            f"ARV (0–{_L} h)": (f"arv_c_per_h_{_L}h", 0.1, "per 0.1 °C/h"),
            f"Any fever {cfg.fever_label} (0–{_L} h)": (f"any_fever_{_L}h", 1.0, "yes vs no"),
        }
        for _outcome in ["In-hospital death (primary)", "Death or hospice"]:
            if _L < cfg.ttm_proxy_window_h:
                _skipped.append({"Landmark (h)": _L, "Outcome": _outcome, "Exposure": NADIR_LABEL,
                                 "Note": f"not fitted: nadir window ends after the {_L} h landmark (look-ahead)"})
                if cfg.km_sustained_proxy:
                    _skipped.append({"Landmark (h)": _L, "Outcome": _outcome, "Exposure": SUSTAINED_LABEL,
                                     "Note": f"not fitted: TTM-proxy window ends after the {_L} h landmark "
                                             "(look-ahead)"})
            _df = data.assign(event_h=data[OUTCOMES[_outcome]])
            _, _kept = landmark_frame(_df[["encounter_id", "event_h", "discharge_h"]], _L)
            _m = _kept.merge(data, on="encounter_id")
            _m["nadir_low"] = (_m["nadir_c"] <= cfg.nadir_cut_c).astype(float)
            _m["male"] = _m["sex_category"].str.lower().eq("male").astype(float)
            _m["age_per10"] = _m["age"] / 10
            _m["vasopressor_24h"] = _m["vasopressor_24h"].astype(float)
            _covars = ["age_per10", "male", "first_temp_c", "vasopressor_24h", f"readings_per_hour_{_L}h"]
            for _label, (_col, _scale, _unit) in _exposures.items():
                _d = _m[["lm_time_h", "lm_event", _col, *_covars]].dropna().astype(float)
                _d[_col] = _d[_col] / _scale
                _d = _d.loc[:, _d.nunique() > 1]   # drop columns with no variation at this site
                _events = int(_d["lm_event"].sum())
                _row = {"Landmark (h)": _L, "Outcome": _outcome, "Exposure": _label, "Unit": _unit,
                        "Patients": fmt_count(len(_d)), "Events": fmt_count(_events)}
                _terms = _d.shape[1] - 2
                if _col not in _d or _events < 10 * _terms or _events < 11:
                    _row["Note"] = f"not fitted: needs >= {10 * max(_terms, 1)} events and exposure variation"
                    _rows.append(_row)
                    continue
                try:
                    _cph = CoxPHFitter().fit(_d, "lm_time_h", "lm_event")
                except ConvergenceError:
                    _row["Note"] = "did not converge"
                    _rows.append(_row)
                    continue
                _s = _cph.summary.loc[_col]
                _row.update({"HR": round(float(np.exp(_s["coef"])), 3),
                             "95% CI low": round(float(_s["exp(coef) lower 95%"]), 3),
                             "95% CI high": round(float(_s["exp(coef) upper 95%"]), 3),
                             "p-value": fmt_p(_s["p"]),
                             "Adjusted for": ", ".join(c for c in _covars if c in _d),
                             "Note": "exploratory"})
                _rows.append(_row)
    cox = pd.DataFrame(_rows + _skipped)
    cox
    return (cox,)


@app.cell
def _(
    cfg,
    cox,
    data,
    km_chart,
    km_table,
    landmark_exclusions,
    logrank,
    mo,
    protect_tables,
    update_manifest,
    write_svg,
    write_table,
):
    # Complementary suppression (utils/disclosure_specs.py): hide cells that would reveal a count of
    # 1-10 by subtraction, e.g. patients kept at a landmark minus the strata (= unclassified patients),
    # or 08e's kept + died + discharged against the cohort size. In 08a only the numbers at risk at
    # time 0 (= the stratum sizes in 08c) are covered; the rest of the curve keeps the < 11 rule.
    _t = protect_tables({"08a_km_table": km_table, "08c_logrank": logrank, "08d_cox_exploratory": cox,
                         "08e_landmark_exclusions": landmark_exclusions}, {"N": len(data)})
    _km = _t["08a_km_table"]
    _primary = _km[_km["outcome"] == "In-hospital death (primary)"]
    _written = [
        *[write_table(cfg, _df, _name) for _name, _df in _t.items()],
        write_svg(cfg, km_chart(_primary, facet=True), "08b_km_curves"),
    ]
    update_manifest(cfg, "08_landmark_survival", _written)
    mo.callout(mo.md(f"Wrote {len(_written)} shared files."), kind="success")
    return


if __name__ == "__main__":
    app.run()
