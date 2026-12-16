import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium", app_title="Coordinating center · pool the sites")


@app.cell
def _():
    # Imports. The pooling maths is in utils/pooling.py (tested in tests/test_pooling.py).
    from pathlib import Path

    import altair as alt
    import marimo as mo
    import numpy as np
    import pandas as pd

    from utils import pooling, theme
    from utils.config import PROJECT_ROOT
    from utils.outputs import write_tables_html

    alt.data_transformers.disable_max_rows()
    return PROJECT_ROOT, Path, alt, mo, np, pd, pooling, theme, write_tables_html


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Coordinating center · combine what the sites sent

    **Lead site only.** Reads the aggregate folders that sites send back (`output/final_no_phi/`,
    every count 0 or ≥ 11) and puts them side by side, then pools them:

    | Section | Input files (per site) | What is shown |
    |---|---|---|
    | A | `04b` | time to first fever, all years: one line per site + the pooled curve |
    | B | `C4a` | the same, **one panel per arrival year**: one line per site + the pooled curve with its 95% band |
    | C | `C5a` (+ `C4a` for each year's n) | fever AUC per year and site, and pooled per year |
    | D | `08d` | Cox hazard ratios (notebook 08): forest plot of each site's HR and the pooled HR |

    **Pooling.** Curves and AUCs: weighted by each site's patients at hour 0, which estimates the
    curve of all sites' patients together (a mixture); a year is pooled only when ≥ 2 sites show it.
    Hazard ratios: random-effects meta-analysis (REML τ², Hartung–Knapp 95% CI) per model, when ≥ 2
    sites fitted the same model. Details: `utils/pooling.py`.

    **Input layout.** One folder per site in `coordinating_center/site_outputs/<SITE>/`, holding that
    site's `final_no_phi` folder as sent (any subfolder layout; files are found by their codes).
    **Writes** `coordinating_center/pooled_outputs/` (pooled tables and figures).
    """)
    return


@app.cell
def _(PROJECT_ROOT, mo, pooling):
    CC = PROJECT_ROOT / "coordinating_center"
    SITE_DIR = CC / "site_outputs"
    DEMO_DIR = CC / "demo_site_outputs"
    sites = pooling.load_sites(SITE_DIR)
    _unreadable = pooling.unreadable_sites(SITE_DIR)
    if _unreadable:   # printed too, so a script run (python pool_sites.py) shows it
        print(f"WARNING: site folders with CSV files but none named <SITE>_<code>_...: {_unreadable} - not pooled.")
    DEMO = not sites
    if DEMO:   # no site has sent files yet: use the demonstration inputs, clearly labelled
        sites = pooling.load_sites(DEMO_DIR) if DEMO_DIR.is_dir() else {}
    if not sites:
        print(f"No site outputs found in {SITE_DIR} (or {DEMO_DIR}); nothing to pool.")
    mo.stop(not sites, mo.callout(mo.md(f"No site folders with outputs in `{SITE_DIR}` (or `{DEMO_DIR}`)."),
                                  kind="warn"))
    OUT = CC / "pooled_outputs" / ("DEMO" if DEMO else "")
    OUT.mkdir(parents=True, exist_ok=True)
    PREFIX = "DEMO_POOLED" if DEMO else "POOLED"
    _notes = ([mo.callout(mo.md(f"Not pooled (no file named `<SITE>_<code>_...`): {', '.join(_unreadable)}"),
                          kind="warn")] if _unreadable else [])
    if len(sites) == 1:
        _notes.append(mo.callout(mo.md("Only one site so far: its own curves and estimates are shown; pooled "
                                       "lines and pooled estimates need at least 2 sites."), kind="info"))
    _banner = (mo.callout(mo.md(
        "**DEMONSTRATION** — no site has sent files yet, so `demo_site_outputs/` is used: the lead site's "
        "aggregate outputs and a **synthetic** test run standing in for a second site. The pooled numbers "
        "below show how the figures will look; they are **not results**."), kind="danger") if DEMO
        else mo.callout(mo.md(f"{len(sites)} site(s): {', '.join(sites)}"), kind="info"))
    mo.vstack([_banner, *_notes])
    return DEMO, OUT, PREFIX, sites


@app.cell
def _(pooling, sites):
    inventory = pooling.inventory(sites, ["01b", "04b", "C4a", "C5a", "08d"])
    inventory
    return


@app.cell
def _(sites, theme):
    # One fixed colour per site (in folder order, never cycled); pooled = black.
    SITES = list(sites)
    SITE_COLORS = (theme.CATEGORICAL * 3)[:len(SITES)]
    POOLED = "Pooled"
    return POOLED, SITES, SITE_COLORS


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## A · Time to first fever (≥ 38.0 °C), all arrival years

    Each site's notebook 04b curve (cumulative incidence of the first reading ≥ 38.0 °C, death before
    fever = competing event), and the pooled curve (black, weighted by patients at hour 0). 04b has no
    confidence band, so the pooled line has none here; section B has bands.
    """)
    return


@app.cell
def _(POOLED, SITES, SITE_COLORS, alt, pd, pooling, sites, theme):
    curves_all = pooling.fever_curves(sites, "04b", threshold=38.0)
    pooled_all = pooling.pool_curves(curves_all)
    _d = pd.concat([curves_all.assign(line=curves_all["site"]),
                    pooled_all.assign(line=POOLED)], ignore_index=True).dropna(subset=["cif"])
    _d["pct"] = 100 * _d["cif"]
    _color = alt.Color("line:N", title=None, scale=alt.Scale(domain=SITES + [POOLED], range=SITE_COLORS + [theme.INK]))
    chart_a = alt.Chart(_d).mark_line(interpolate="step-after").encode(
        x=alt.X("hour:Q", title="Hours after ED arrival", scale=alt.Scale(domain=[0, 72], nice=False),
                axis=alt.Axis(values=list(range(0, 73, 12)))),
        y=alt.Y("pct:Q", title="Cumulative % with first fever"),
        color=_color,
        strokeWidth=alt.condition(alt.datum.line == POOLED, alt.value(3), alt.value(1.6)),
        tooltip=["line", "hour", alt.Tooltip("pct:Q", format=".1f"), "at_risk"],
    ).properties(width=560, height=300, title=alt.TitleParams(
        "Time to first fever (≥ 38.0 °C) by site, all arrival years; black = pooled",
        subtitle=["Cumulative incidence (death before fever = competing event). Pooled = weighted by each site's patients",
                  "at hour 0; it stops at the first hour where a site hides its curve (< 11 at risk)."], anchor="start"))
    chart_a
    return chart_a, pooled_all


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## B · Time to first fever, one panel per arrival year

    One panel per year; one line per site that has ≥ 11 patients that year; black = pooled curve
    with its 95% band (years with ≥ 2 sites). Panels share the y axis so years compare directly.
    """)
    return


@app.cell
def _(POOLED, SITES, SITE_COLORS, alt, pd, pooling, sites, theme):
    curves_year = pooling.fever_curves(sites, "C4a")
    curves_year = curves_year[curves_year["arrival_year"] != "All years"]
    pooled_year = pooling.pool_curves(curves_year)
    _x = alt.X("hour:Q", title="Hours after ED arrival", scale=alt.Scale(domain=[0, 72], nice=False),
               axis=alt.Axis(values=list(range(0, 73, 24))))
    _ymax = float(100 * pd.concat([curves_year["cif"], pooled_year["hi"]]).max() or 1)
    _yscale = alt.Scale(domain=[0, max(5.0, _ymax)])
    _y = alt.Y("pct:Q", title="Cumulative % febrile", scale=_yscale)
    _color = alt.Color("line:N", title=None, scale=alt.Scale(domain=SITES + [POOLED], range=SITE_COLORS + [theme.INK]))
    _panels = []
    for _yr in sorted(curves_year["arrival_year"].unique()):
        _s = curves_year[curves_year["arrival_year"] == _yr].dropna(subset=["cif"]).assign(
            line=lambda d: d["site"], pct=lambda d: 100 * d["cif"])
        _p = pooled_year[pooled_year["arrival_year"] == _yr].assign(
            line=POOLED, pct=lambda d: 100 * d["cif"], lo_pct=lambda d: 100 * d["lo"], hi_pct=lambda d: 100 * d["hi"])
        if _s.empty:
            continue
        _layers = []
        if len(_p):   # pooled band and line first, so every site line stays visible on top
            _layers.append(alt.Chart(_p).mark_area(interpolate="step-after", opacity=0.15, color=theme.INK).encode(
                x=_x, y=alt.Y("lo_pct:Q", scale=_yscale), y2="hi_pct:Q"))
            _layers.append(alt.Chart(_p).mark_line(interpolate="step-after", strokeWidth=3, opacity=0.8).encode(
                x=_x, y=_y, color=_color, tooltip=["line", "hour", alt.Tooltip("pct:Q", format=".1f"), "sites", "n0"]))
        _layers.append(alt.Chart(_s).mark_line(interpolate="step-after", strokeWidth=1.6).encode(
            x=_x, y=_y, color=_color, tooltip=["line", "hour", alt.Tooltip("pct:Q", format=".1f"), "at_risk"]))
        _n = f"{_s['site'].nunique()} site{'s' if _s['site'].nunique() != 1 else ''}"
        _panels.append(alt.layer(*_layers).properties(width=200, height=140,
                                                      title=alt.TitleParams(f"{_yr} ({_n})", anchor="start", fontSize=12)))
    _rows = [alt.hconcat(*_panels[_i:_i + 4]) for _i in range(0, len(_panels), 4)]
    chart_b = alt.vconcat(*_rows).properties(title=alt.TitleParams(
        "Time to first fever (≥ 38.0 °C) by arrival year: one line per site, black = pooled with 95% band",
        subtitle=["Each site's notebook 12 curve (C4a). Pooled = weighted by patients at hour 0 (years with ≥ 2 sites).",
                  "Hours with < 11 patients at risk at a site are hidden there and end the pooled curve."], anchor="start"))
    chart_b
    return chart_b, pooled_year


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## C · Fever AUC per year (one number per curve)

    The area under each year's fever curve, 0–72 h, as % of the maximum: the average % of patients
    already febrile across the first 72 h. Points = sites (bars = their 95% CI); black diamonds =
    pooled per year (weighted by patients, the AUC of the pooled curve).
    """)
    return


@app.cell
def _(POOLED, SITES, SITE_COLORS, alt, pd, pooling, sites, theme):
    auc_sites = pooling.auc_by_site(sites)
    auc_pooled = pooling.pool_auc(auc_sites)
    _d = pd.concat([auc_sites[auc_sites["arrival_year"] != "All years"].dropna(subset=["auc"]).assign(line=lambda d: d["site"]),
                    auc_pooled.assign(line=POOLED)], ignore_index=True)
    _x = alt.X("arrival_year:O", title="Arrival year", axis=alt.Axis(labelAngle=0))
    _off = alt.XOffset("line:N", sort=SITES + [POOLED])
    _color = alt.Color("line:N", title=None, scale=alt.Scale(domain=SITES + [POOLED], range=SITE_COLORS + [theme.INK]))
    _ci = alt.Chart(_d).mark_rule(strokeWidth=2).encode(x=_x, xOffset=_off, y=alt.Y("lo:Q", title="Fever AUC 0–72 h (% of maximum)"),
                                                        y2="hi:Q", color=_color)
    _pt = alt.Chart(_d).mark_point(filled=True, size=70).encode(
        x=_x, xOffset=_off, y="auc:Q", color=_color,
        shape=alt.condition(alt.datum.line == POOLED, alt.value("diamond"), alt.value("circle")),
        tooltip=["line", "arrival_year", "n", "auc", "lo", "hi"])
    chart_c = alt.layer(_ci, _pt).properties(width=560, height=280, title=alt.TitleParams(
        "Fever across arrival years: area under each year's fever curve, by site; black = pooled",
        subtitle=["Each site's C5a value with its bootstrap 95% CI; pooled = weighted by patients that year (≥ 2 sites)."],
        anchor="start"))
    chart_c
    return auc_pooled, chart_c


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## D · Cox hazard ratios across sites (notebook 08d)

    Each site's adjusted hazard ratio from notebook 08 (circle, 95% CI) and the random-effects pooled
    estimate (black diamond, Hartung–Knapp 95% CI). One row per landmark × exposure, one column per
    outcome; HR > 1 = higher risk of the outcome. The units are the same at every site (per 0.5 °C,
    per 0.1 °C/h, yes vs no). A model is pooled only when ≥ 2 sites fitted it **with the same
    definition**: its label must match exactly, so a site with another fever threshold or nadir cut
    is shown but not pooled with the others. With only a few sites the pooled interval is wide by
    design. Exploratory associations, as in notebook 08, not causal effects.
    """)
    return


@app.cell
def _(POOLED, SITES, SITE_COLORS, alt, mo, pd, pooling, sites, theme):
    _keys = ["Landmark (h)", "Outcome", "Exposure", "Unit"]
    cox_sites = pooling.meta_rows(sites, "08d", _keys, "HR")
    cox_pooled = pooling.pool_hrs(cox_sites, _keys, min_sites=2) if len(cox_sites) else pd.DataFrame()
    chart_d = None
    if len(cox_sites):
        def _label(d):
            return d["Landmark (h)"].map(lambda v: f"{float(v):g} h landmark") + " · " + d["Exposure"] + ", " + d["Unit"]

        _cols = ["Outcome", "analysis", "who", "hr", "lo", "hi"]
        _parts = [cox_sites.assign(analysis=_label, who=cox_sites["site"])[_cols]]
        if len(cox_pooled):
            _parts.append(cox_pooled.assign(analysis=_label, who=POOLED, hr=cox_pooled["Pooled HR"],
                                            lo=cox_pooled["95% CI low"], hi=cox_pooled["95% CI high"])[_cols])
        _d = pd.concat(_parts, ignore_index=True)
        _color = alt.Color("who:N", title=None, scale=alt.Scale(domain=SITES + [POOLED], range=SITE_COLORS + [theme.INK]))
        _y = alt.Y("who:N", title=None, sort=SITES + [POOLED])
        # Axis fitted to the sites' intervals (within 0.1-10, always showing 1): with few sites a pooled
        # interval can be far wider and would squash the site points; it is cut at the axis edge.
        _site_ci = pd.concat([cox_sites["lo"], cox_sites["hi"], _d["hr"]])
        _dom = [max(0.1, min(float(_site_ci.min()), 1.0) / 1.1), min(10.0, max(float(_site_ci.max()), 1.0) * 1.1)]
        _xscale = alt.Scale(type="log", domain=_dom, clamp=True)
        _xaxis = alt.Axis(values=[v for v in (0.1, 0.2, 0.5, 1, 2, 5, 10) if _dom[0] <= v <= _dom[1]])
        _base = alt.Chart(_d)
        _one = _base.mark_rule(color=theme.MUTED, strokeDash=[4, 3]).encode(x=alt.datum(1))
        _ci = _base.mark_rule(strokeWidth=2).encode(x=alt.X("lo:Q", scale=_xscale, axis=_xaxis, title="Hazard ratio (log scale)"),
                                                    x2="hi:Q", y=_y, color=_color)
        _pt = _base.mark_point(filled=True, size=80).encode(
            x=alt.X("hr:Q", scale=_xscale, axis=_xaxis, title="Hazard ratio (log scale)"), y=_y, color=_color,
            shape=alt.condition(alt.datum.who == POOLED, alt.value("diamond"), alt.value("circle")),
            tooltip=["Outcome", "analysis", "who", alt.Tooltip("hr:Q", format=".2f"),
                     alt.Tooltip("lo:Q", format=".2f"), alt.Tooltip("hi:Q", format=".2f")])
        chart_d = alt.layer(_one, _ci, _pt).properties(width=300, height=alt.Step(18)).facet(
            row=alt.Row("analysis:N", title=None, sort=list(dict.fromkeys(_d["analysis"])),
                        header=alt.Header(labelAngle=0, labelAlign="left", labelLimit=420)),
            column=alt.Column("Outcome:N", title=None, sort=list(dict.fromkeys(_d["Outcome"])))
        ).resolve_scale(y="independent").properties(title=alt.TitleParams(
            "Cox hazard ratios across sites (notebook 08d)", anchor="start",
            subtitle=["Adjusted for age, sex, first temperature, vasopressor ≤ 24 h and readings per hour. "
                      "Black diamond = pooled (random effects), when ≥ 2 sites fitted the same model.",
                      "Bars wider than the axis are cut at its edge; the full intervals are in the tables."]))
    mo.vstack([chart_d, cox_pooled]) if chart_d is not None else mo.md("No 08d files.")
    return chart_d, cox_pooled, cox_sites


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Write the pooled outputs

    Tables and figures go to `coordinating_center/pooled_outputs/` (`pooled_outputs/DEMO/` with a
    `DEMO_POOLED_` prefix for the demonstration). They are built only from what sites shared, so
    every count is a sum of shared counts.
    """)
    return


@app.cell
def _(DEMO, OUT, PREFIX, alt, auc_pooled, chart_a, chart_b, chart_c, chart_d, cox_pooled, cox_sites, mo, pd,
      pooled_all, pooled_year, write_tables_html):
    import vl_convert as _vlc

    _cox_by_site = cox_sites
    if len(cox_sites):   # each site's 08d rows as it sent them (counts as text: '3,792' or 'suppressed')
        _cox_by_site = cox_sites.rename(columns={"site": "Site", "hr": "HR", "lo": "95% CI low", "hi": "95% CI high"})
        for _c in ("Patients", "Events"):
            if _c in _cox_by_site:
                _cox_by_site[_c] = _cox_by_site[_c].map(lambda v: f"{int(v):,}" if isinstance(v, (int, float)) and v == v else v)
        _cox_by_site = _cox_by_site[[c for c in ["Site", "Landmark (h)", "Outcome", "Exposure", "Unit", "Patients",
                                                 "Events", "HR", "95% CI low", "95% CI high", "Adjusted for"]
                                     if c in _cox_by_site]]
    _tables = {"fever_curve_all_years": pooled_all, "fever_curve_by_year": pooled_year, "fever_auc_by_year": auc_pooled,
               "cox_hr_by_site": _cox_by_site, "cox_hr_pooled": cox_pooled}
    _written = []
    for _name, _df in _tables.items():
        if isinstance(_df, pd.DataFrame) and len(_df):
            _p = OUT / f"{PREFIX}_{_name}.csv"
            _df.to_csv(_p, index=False)
            _written.append(_p)
    for _name, _c in {"A_fever_curve_all_years": chart_a, "B_fever_curve_by_year": chart_b,
                      "C_fever_auc_by_year": chart_c, "D_cox_hr_forest": chart_d}.items():
        if isinstance(_c, alt.TopLevelMixin):
            _p = OUT / f"{PREFIX}_{_name}.svg"
            _p.write_text(_vlc.vegalite_to_svg(_c.to_json()), encoding="utf-8")
            _written.append(_p)
    write_tables_html(OUT, PREFIX)
    mo.callout(mo.md(f"Wrote {len(_written)} files to `{OUT}`" + (" (DEMONSTRATION, not results)." if DEMO else ".")),
               kind="warn" if DEMO else "success")
    return


if __name__ == "__main__":
    app.run()
