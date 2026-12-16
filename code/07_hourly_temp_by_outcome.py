import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium", app_title="07 · Hourly temperature by outcome")


@app.cell
def _():
    import altair as alt
    import marimo as mo
    import pandas as pd

    from utils.clif_io import load_analysis_cohort, read_intermediate
    from utils.config import era_labels, load_config
    from utils import theme
    from utils.outputs import (
        protect_tables,
        suppress_small,
        synthetic_banner,
        update_manifest,
        write_svg,
        write_table,
    )
    from utils.temp_features import bootstrap_hourly_median, sustained_low
    return (
        alt,
        bootstrap_hourly_median,
        era_labels,
        load_analysis_cohort,
        load_config,
        mo,
        pd,
        protect_tables,
        read_intermediate,
        suppress_small,
        sustained_low,
        synthetic_banner,
        theme,
        update_manifest,
        write_svg,
        write_table,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # 07 · Hourly median temperature by outcome, with 95% CIs

    For every hour after ED arrival (0–71 h), each patient's readings are summarised by
    their **hourly median**; each curve is the **median across patients** in that group.
    The shaded ribbon is a **95% bootstrap CI**: patients are resampled with replacement
    `bootstrap_reps` times (fixed `seed`, so identical data gives identical numbers at every
    site).

    **Subgroups** — the cohort is everyone in the analysis cohort, cooled or not, so the
    curves can also be split:

    | Subgroup | Groups | Note |
    |---|---|---|
    | All patients | — | everyone together |
    | Practice era | one panel per era (trial dates in config) | defined by arrival date, not temperature: shows how the actual temperature course changed after each trial |
    | TTM proxy: sustained ≤ 34 °C | ≥ 6 h vs < 6 h of hourly medians ≤ 34 °C in the TTM-proxy window (`ttm_proxy_window_h`; study 0–48 h) | **defined from temperature itself**, so the cooled group is low by construction — use it to compare the *shape* (rewarming, rebound fever) between survivors and non-survivors, not to judge whether cooling helped |
    | TTM proxy: continuous paralytic | paralytic given ≤ 72 h vs not | shivering-control proxy (notebook 02) |

    **Axis and bands.** The y-axis is fixed at 32–39 °C at every site so figures can be
    compared side by side. Shaded bands: blue = hypothermia target 32–34 °C, green =
    controlled normothermia 36–37.5 °C; dashed line = fever threshold.

    **Colours (UChicago palette, `utils/theme.py`).** Curves by outcome: green = no event
    (e.g. survived), black = event (e.g. died). Curves by TTM proxy (07d): blue = TTM group
    (≥ 6 h ≤ 34 °C / continuous paralytic), red = not, with one panel per outcome group.

    *Reading the curves:* a patient contributes only to hours in which their temperature was
    charted, so later hours reflect patients still alive and in hospital. Hours where a group
    has fewer than 11 patients are suppressed (gaps in the line).

    **How to use the dropdowns.** Open with `uv run marimo edit code/07_hourly_temp_by_outcome.py`
    (or `marimo run` for a view without code) and pick an outcome and a subgroup — the chart
    and table update immediately; nothing needs to be re-run. The dropdowns only change what
    is on screen: the exported files below always contain **every** outcome and subgroup.

    **Inputs.** `cohort` (01), `temp_hourly` (04), `outcomes` (05), `baseline` (06).

    **Outputs.**

    | File | What it holds |
    |---|---|
    | `07a_hourly_median_temp_by_outcome.csv` | outcome × subgroup × group × hour: n, median, 95% CI |
    | `07b_hourly_median_temp_by_outcome.svg` | all patients, one panel per outcome |
    | `07c_hourly_median_temp_by_era.svg` | primary outcome, one panel per practice era |
    | `07d_hourly_median_temp_by_ttm_proxy.svg` | primary outcome, panels for each TTM-proxy group |

    **What a site changes.** Nothing — only `config/config.json`.
    """)
    return


@app.cell
def _(load_analysis_cohort, load_config, read_intermediate):
    cfg = load_config()
    cohort = load_analysis_cohort(cfg)
    hourly = read_intermediate(cfg, "temp_hourly")
    hourly = hourly[hourly["encounter_id"].isin(cohort["encounter_id"])]
    outcomes = read_intermediate(cfg, "outcomes").set_index("encounter_id").loc[cohort["encounter_id"]]
    paralytic = read_intermediate(cfg, "baseline").set_index("encounter_id")["paralytic_72h"].reindex(outcomes.index)
    OUTCOMES = {
        "In-hospital death (primary)": ("in_hosp_death", "Survived to discharge", "Died in hospital"),
        "Death or hospice": ("death_or_hospice", "Alive, not to hospice", "Died or hospice"),
        "30-day death": ("death_30d", "Alive at 30 days", "Died within 30 days"),
    }
    return OUTCOMES, cfg, cohort, hourly, outcomes, paralytic


@app.cell
def _(cfg, synthetic_banner):
    synthetic_banner(cfg)
    return


@app.cell
def _(cfg, cohort, era_labels, hourly, outcomes, paralytic, pd, sustained_low):
    # Subgrouping name -> (label per encounter, display order of the labels).
    _ids = outcomes.index
    _W = cfg.ttm_proxy_window_h
    _sustained = sustained_low(hourly, max_c=34, min_hours=6, end_h=_W).reindex(_ids, fill_value=False)
    _cooled, _not_cooled = (f"≥ 6 h at ≤ 34 °C ({cfg.ttm_window_label})",
                            f"< 6 h at ≤ 34 °C ({cfg.ttm_window_label})")
    _nmb, _no_nmb = "Continuous paralytic ≤ 72 h", "No continuous paralytic"
    SUBGROUPS = {
        "All patients": (pd.Series("All patients", index=_ids), ["All patients"]),
        "Practice era": (
            cohort.set_index("encounter_id")["era"].reindex(_ids),
            [e for e in era_labels(cfg.trial_dates) if e in set(cohort["era"])],
        ),
        "TTM proxy: sustained ≤ 34 °C": (_sustained.map({True: _cooled, False: _not_cooled}), [_cooled, _not_cooled]),
        "TTM proxy: continuous paralytic": (paralytic.astype(bool).map({True: _nmb, False: _no_nmb}), [_nmb, _no_nmb]),
    }
    return (SUBGROUPS,)


@app.cell
def _(
    OUTCOMES,
    SUBGROUPS,
    bootstrap_hourly_median,
    cfg,
    hourly,
    outcomes,
    pd,
    suppress_small,
):
    # Every outcome x subgroup is computed here (and exported), whatever the dropdowns show.
    _parts = []
    for _outcome, (_col, _no, _yes) in OUTCOMES.items():
        _event = outcomes[_col].map({False: _no, True: _yes})
        for _sg_name, (_labels, _order) in SUBGROUPS.items():
            for _level in _order:
                _members = _labels.index[_labels == _level]
                if len(_members) == 0:
                    continue
                _b = bootstrap_hourly_median(hourly, _event.loc[_members], cfg.bootstrap_reps, cfg.seed, max_h=72)
                _parts.append(_b.assign(outcome=_outcome, subgrouping=_sg_name, subgroup=_level))
    hourly_ci = pd.concat(_parts, ignore_index=True)[
        ["outcome", "subgrouping", "subgroup", "group", "hour", "n", "median", "ci_low", "ci_high"]
    ]
    hourly_ci = suppress_small(hourly_ci, ["n"], ["median", "ci_low", "ci_high"]).round(
        {"median": 2, "ci_low": 2, "ci_high": 2})
    hourly_ci["n"] = hourly_ci["n"].astype("Int64")
    return (hourly_ci,)


@app.cell
def _(OUTCOMES, alt, cfg, pd, theme):
    Y_SCALE = alt.Scale(domain=[32, 39], clamp=True)  # same axis at every site

    def hourly_panel(data, outcome, title, by="group", scale=None):
        """One panel; ribbon = 95% bootstrap CI.
        by="group": colour = outcome (no event = green, event = black).
        by="subgroup": colour = TTM group (TTM = blue, not TTM = red); pass the scale."""
        _, _no, _yes = OUTCOMES[outcome]
        _scale = scale if scale is not None else theme.outcome_scale(_no, _yes)
        _bands = pd.DataFrame([
            {"lo": 32, "hi": 34, "label": "hypothermia target 32–34 °C", "color": theme.HYPOTHERMIA_BAND},
            {"lo": 36, "hi": 37.5, "label": "normothermia 36–37.5 °C", "color": theme.NORMOTHERMIA_BAND},
        ])
        _band_rect = alt.Chart(_bands).mark_rect(opacity=0.25).encode(
            y=alt.Y("lo:Q", scale=Y_SCALE, title="Median temperature (°C)"), y2="hi:Q",
            color=alt.Color("color:N", scale=None))
        _band_text = alt.Chart(_bands).mark_text(align="left", baseline="bottom", dx=4, dy=-2, fontSize=10,
                                                 color=theme.MUTED).encode(
            x=alt.value(0), y=alt.Y("lo:Q", scale=Y_SCALE), text="label:N")
        _fever = alt.Chart(pd.DataFrame({"y": [cfg.fever_threshold_c]})).mark_rule(
            strokeDash=[4, 3], color=theme.FEVER_LINE_COLOR).encode(y=alt.Y("y:Q", scale=Y_SCALE))
        _base = alt.Chart(data).encode(
            x=alt.X("hour:Q", title="Hours after ED arrival", scale=alt.Scale(domain=[0, 72])),
            color=alt.Color(f"{by}:N", title=None, scale=_scale),
        )
        _ribbon = _base.mark_area(opacity=0.2, clip=True).encode(
            y=alt.Y("ci_low:Q", scale=Y_SCALE), y2="ci_high:Q",
            color=alt.Color(f"{by}:N", legend=None, scale=_scale))
        _line = _base.mark_line(clip=True).encode(
            y=alt.Y("median:Q", scale=Y_SCALE),
            tooltip=["subgroup", "group", "hour", "n", "median", "ci_low", "ci_high"])
        return alt.layer(_band_rect, _band_text, _fever, _ribbon, _line).resolve_scale(color="independent").properties(
            width=600, height=200, title=title)

    def subgroup_figure(hourly_ci, outcome, subgrouping):
        """Stacked panels for one outcome. TTM subgroupings: one panel per outcome group, colour =
        TTM group (blue = TTM, red = not). Other subgroupings: one panel per subgroup level,
        colour = outcome."""
        _d = hourly_ci[(hourly_ci["outcome"] == outcome) & (hourly_ci["subgrouping"] == subgrouping)]
        _levels = list(dict.fromkeys(_d["subgroup"]))
        if subgrouping.startswith("TTM proxy"):
            _, _no, _yes = OUTCOMES[outcome]
            _scale = theme.group_scale(_levels)
            _panels = [hourly_panel(_d[_d["group"] == g], outcome, g, by="subgroup", scale=_scale)
                       for g in (_no, _yes) if (_d["group"] == g).any()]
            _sub = "Blue = TTM group, red = not; one panel per outcome group. "
        else:
            _panels = [
                hourly_panel(_d[_d["subgroup"] == lvl], outcome, outcome if lvl == "All patients" else lvl)
                for lvl in _levels
            ]
            _sub = "Green = no event, black = event. "
        return alt.vconcat(*_panels).properties(
            title=alt.TitleParams(f"{outcome} — {subgrouping}",
                                  subtitle=[_sub + f"Dashed: fever {cfg.fever_label}; shaded ribbon: 95% bootstrap CI"],
                                  anchor="start"))
    return hourly_panel, subgroup_figure


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Explore — pick an outcome and a subgroup (updates instantly)
    """)
    return


@app.cell
def _(OUTCOMES, SUBGROUPS, mo):
    outcome_choice = mo.ui.dropdown(options=list(OUTCOMES), value=list(OUTCOMES)[0], label="Outcome")
    subgroup_choice = mo.ui.dropdown(options=list(SUBGROUPS), value="All patients", label="Split curves by")
    mo.hstack([outcome_choice, subgroup_choice], justify="start")
    return outcome_choice, subgroup_choice


@app.cell
def _(hourly_ci, mo, outcome_choice, subgroup_choice, subgroup_figure):
    _sel = hourly_ci[(hourly_ci["outcome"] == outcome_choice.value)
                     & (hourly_ci["subgrouping"] == subgroup_choice.value)]
    mo.vstack([subgroup_figure(hourly_ci, outcome_choice.value, subgroup_choice.value),
               mo.ui.table(_sel, page_size=12, selection=None)])
    return


@app.cell
def _(
    OUTCOMES,
    alt,
    cfg,
    hourly_ci,
    hourly_panel,
    mo,
    protect_tables,
    subgroup_figure,
    update_manifest,
    write_svg,
    write_table,
):
    # Complementary suppression (utils/disclosure_specs.py spec_07): at each hour, the subgroups of a
    # split (era, TTM proxy, paralytic) add up to 'All patients', so when one subgroup's n is hidden
    # (< 11) another n is hidden too, else All minus the rest gives it back. Medians and CIs stay.
    # The figures are drawn from the protected table (figures carry their values in hidden labels).
    _shown = protect_tables({"07a_hourly_median_temp_by_outcome": hourly_ci})["07a_hourly_median_temp_by_outcome"]
    _primary = list(OUTCOMES)[0]
    _all = _shown[_shown["subgrouping"] == "All patients"]
    _written = [
        write_table(cfg, _shown, "07a_hourly_median_temp_by_outcome"),
        write_svg(cfg, alt.vconcat(*[hourly_panel(_all[_all["outcome"] == o], o, o) for o in OUTCOMES]),
                  "07b_hourly_median_temp_by_outcome"),
        write_svg(cfg, subgroup_figure(_shown, _primary, "Practice era"), "07c_hourly_median_temp_by_era"),
        write_svg(cfg, alt.vconcat(subgroup_figure(_shown, _primary, "TTM proxy: sustained ≤ 34 °C"),
                                   subgroup_figure(_shown, _primary, "TTM proxy: continuous paralytic")),
                  "07d_hourly_median_temp_by_ttm_proxy"),
    ]
    update_manifest(cfg, "07_hourly_temp_by_outcome", _written)
    mo.callout(mo.md(f"Wrote {len(_written)} shared files (all outcomes and subgroups)."), kind="success")
    return


if __name__ == "__main__":
    app.run()
