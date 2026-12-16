import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium", app_title="D1 · Data-quality checks (death times, MAP, ECMO/MCS, CRRT)")


@app.cell
def _():
    import marimo as mo
    import numpy as np
    import pandas as pd

    from utils.clif_io import (
        clifpy_outlier_clean,
        connect,
        load_analysis_cohort,
        read_intermediate,
        read_table,
        row_count,
        table_exists,
    )
    from utils.config import load_config
    from utils.outputs import (
        MIN_CELL,
        fmt_count,
        fmt_median_iqr,
        fmt_n_pct,
        synthetic_banner,
        update_manifest,
        write_table,
        write_tables,
    )
    return (
        MIN_CELL,
        clifpy_outlier_clean,
        connect,
        fmt_count,
        fmt_median_iqr,
        fmt_n_pct,
        load_analysis_cohort,
        load_config,
        mo,
        np,
        pd,
        read_intermediate,
        read_table,
        row_count,
        synthetic_banner,
        table_exists,
        update_manifest,
        write_table,
        write_tables,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # D1 · Data-quality checks — death times, MAP, ECMO/MCS and CRRT

    **Why this notebook exists.** A review of the lead site's outputs found four things the
    aggregate files alone cannot explain. Every site runs the same checks, so the team can see
    whether the same data problems exist elsewhere. **Aggregate counts only.**

    | Question | Seen in | Checked here |
    |---|---|---|
    | Are `death_dttm` values real times, or dates stored as midnight? (Some patients had a death time *before* ED arrival.) | 04b (at risk at hour 0); notebook 05 accepts death up to 24 h before arrival | D1a |
    | Is Table 1's first MAP plausible (an implausibly low median suggests non-arterial pressures mapped to `map`)? | 06a / 06b | D1b, D1c |
    | Does an `ecmo_mcs` record in 0–72 h mean a device was running? | 06a / 06b | D1d |
    | Does a `crrt_therapy` record in 0–72 h mean CRRT was running? | 06a / 06b | D1e |

    **Changes no study output.** It reads `config/config.json`, the `cohort` and `encounter_map`
    files from notebook 01, and the CLIF tables `patient`, `vitals`, `ecmo_mcs` and `crrt_therapy`
    (tables a site does not have are skipped). `run_all.py` runs it after notebook 12.

    **Outputs** (folder `output/final_no_phi/D1_data_quality/`; synthetic runs: `output/synthetic_demo/final/D1_data_quality/`).
    Every count is 0 or ≥ 11; groups with fewer than 11 encounters are merged into one
    "other" row. The source labels in D1b are the site's own EHR flowsheet names (`vital_name`):
    **look at them before sending D1b outside the site** (they should be generic flowsheet names,
    never patient information).

    | File | What it holds |
    |---|---|
    | `D0_README.md` | what each file is and how to read it |
    | `D1a_death_time_precision.csv` | clock-time precision of `death_dttm`; death vs ED arrival and vs discharge |
    | `D1b_map_by_source.csv` | MAP readings 0–6 h by source label: rows, encounters, values; which label gave Table 1's first MAP |
    | `D1c_map_first_value_check.csv` | Table 1's first MAP vs a MAP computed from the first SBP / DBP pair |
    | `D1d_ecmo_mcs_rows.csv` | what an `ecmo_mcs` record 0–72 h contains (device, flow, sweep) |
    | `D1e_crrt_rows.csv` | what a `crrt_therapy` record 0–72 h contains (mode, blood flow) |

    **How to run.** After the main pipeline (notebook 01 at least):
    `uv run python code/D1_data_quality_checks.py`, or open it with
    `uv run marimo edit code/D1_data_quality_checks.py`.
    """)
    return


@app.cell
def _(connect, load_analysis_cohort, load_config, read_intermediate):
    cfg = load_config()
    out_cfg = cfg.for_part("D1")   # shared files go to final_no_phi/D1_data_quality/
    cohort = load_analysis_cohort(cfg)
    encounter_map = read_intermediate(cfg, "encounter_map")
    encounter_map = encounter_map[encounter_map["encounter_id"].isin(cohort["encounter_id"])]
    con = connect()
    N = len(cohort)
    return N, cfg, cohort, con, encounter_map, out_cfg


@app.cell
def _(cfg, synthetic_banner):
    synthetic_banner(cfg)
    return


@app.cell
def _(cohort, encounter_map, pd, read_table):
    def cohort_rows(cfg, table, time_col, columns, optional=(), where=None, start_h=0, end_h=72, con=None):
        """Rows of a CLIF table for the cohort with hours since time zero, start_h <= hours < end_h.
        Like utils.clif_io.load_events, but also returns optional columns (NULL if the site lacks them)."""
        _df = read_table(cfg, table, ["hospitalization_id", time_col, *columns], optional_columns=list(optional),
                         where=where, hospitalization_ids=encounter_map["hospitalization_id"], con=con)
        _df = _df.merge(encounter_map, on="hospitalization_id").merge(
            cohort[["encounter_id", "time_zero_dttm"]], on="encounter_id")
        _df["hours"] = (_df[time_col] - _df["time_zero_dttm"]).dt.total_seconds() / 3600
        return _df[(_df["hours"] >= start_h) & (_df["hours"] < end_h)].drop(columns="time_zero_dttm").reset_index(drop=True)

    def is_midnight(ts: pd.Series) -> pd.Series:
        return (ts.dt.hour == 0) & (ts.dt.minute == 0) & (ts.dt.second == 0)
    return cohort_rows, is_midnight


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## D1a · Death-time precision

    If most `death_dttm` values sit exactly at 00:00:00, the site stores a **date**, not a time.
    Then every time-to-death in notebooks 04, 05 and 08 can be up to a day too early (up to
    ~30 h if the date was stored as UTC midnight, which is 18:00–19:00 the previous evening in
    Chicago), and a patient can appear to die before ED arrival. For patients discharged
    `Expired`, `discharge_dttm` is usually the documented time of death, so the gap between
    the two shows which is more precise.
    """)
    return


@app.cell
def _(N, cfg, cohort, con, fmt_count, fmt_median_iqr, fmt_n_pct, is_midnight, pd, read_table):
    _rows = []

    def _add(section, measure, value, how):
        _rows.append({"Section": section, "Measure": measure, "Value": value, "How to read": how})

    # Whole data set: every patient with a death_dttm.
    _d = read_table(cfg, "patient", ["patient_id", "death_dttm"], con=con)["death_dttm"].dropna()
    _local = _d.dt.tz_convert(cfg.timezone)
    _n = len(_d)
    _w = "Whole data set (patient table)"
    _add(_w, "Patients with a death_dttm", fmt_count(_n), "")
    _add(_w, "… at 00:00:00 site time", fmt_n_pct(is_midnight(_local).sum(), _n),
         "near 100% = dates stored as local midnight (no clock time)")
    _add(_w, "… at 00:00:00 UTC", fmt_n_pct(is_midnight(_d).sum(), _n),
         "near 100% = dates stored as UTC midnight (18:00–19:00 the evening before, site time)")
    _add(_w, "… seconds = 0", fmt_n_pct((_local.dt.second == 0).sum(), _n),
         "near 100% with few midnights = times to the minute (normal for charted times)")
    _add(_w, "Distinct clock times (HH:MM, site time)", f"{_local.dt.strftime('%H:%M').nunique():,}",
         "a real clock time gives hundreds; 1–2 means dates only (this is a count of clock times, not people)")

    # Analysis cohort: death_dttm against time zero (ED arrival) and against discharge.
    _c = cohort.set_index("encounter_id")
    _dd = _c["death_dttm"]
    _has = _dd.notna()
    _death_h = (_dd - _c["time_zero_dttm"]).dt.total_seconds() / 3600
    _a = "Analysis cohort"
    _add(_a, "Encounters", fmt_count(N), "")
    _add(_a, "… with a death_dttm", fmt_n_pct(_has.sum(), N), "")
    _add(_a, "… … death_dttm before time zero (ED arrival)", fmt_n_pct(_death_h.lt(0).sum(), _has.sum()),
         "impossible for patients ventilated in the ICU after arrival: the death time is imprecise or wrong")
    _add(_a, "… … more than 24 h before time zero", fmt_n_pct(_death_h.lt(-24).sum(), _has.sum()),
         "notebook 05 does not count these as in-hospital deaths from death_dttm")
    _add(_a, "… … at 00:00:00 site time", fmt_n_pct(is_midnight(_dd.dt.tz_convert(cfg.timezone)).sum(), _has.sum()), "")
    _add(_a, "… … at 00:00:00 UTC", fmt_n_pct(is_midnight(_dd).sum(), _has.sum()), "")

    _expired = _c["discharge_category"].astype("string").str.strip().str.lower().eq("expired").fillna(False)
    _e = _expired & _has
    _gap_h = ((_c["discharge_dttm"] - _dd).dt.total_seconds() / 3600)[_e]  # > 0: death recorded before discharge
    _x = "Discharged Expired, with a death_dttm"
    _add(_x, "Encounters", fmt_count(_e.sum()), "")
    _add(_x, "Hours from death_dttm to discharge_dttm, median [IQR]", fmt_median_iqr(_gap_h, 1),
         "near 0 = the two agree; several hours = death_dttm is a date (or discharge was processed later)")
    _add(_x, "… death_dttm within 1 h of discharge", fmt_n_pct(_gap_h.abs().le(1).sum(), _e.sum()), "")
    _add(_x, "… death_dttm 1–24 h before discharge", fmt_n_pct((_gap_h.gt(1) & _gap_h.le(24)).sum(), _e.sum()), "")
    _add(_x, "… death_dttm more than 24 h before discharge", fmt_n_pct(_gap_h.gt(24).sum(), _e.sum()), "")
    _add(_x, "… death_dttm more than 1 h after discharge", fmt_n_pct(_gap_h.lt(-1).sum(), _e.sum()), "")
    _add("Discharged Expired, no death_dttm", "Encounters", fmt_count((_expired & ~_has).sum()),
         "notebook 05 uses discharge_dttm as the death time for these")
    death_precision = pd.DataFrame(_rows)
    death_precision
    return (death_precision,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## D1b–D1c · Where Table 1's first MAP comes from

    Table 1 (notebook 06) takes the earliest `vital_category = 'map'` reading 0–6 h after ED
    arrival, after clifpy's outlier handling; readings at the same minute are broken by the
    **lowest** value. A median of 11 mmHg suggests that another pressure (for example CVP,
    a pulmonary-artery pressure, or an ECMO / device pressure) is mapped to `map` at this site,
    or that several pressures share a timestamp and the lowest wins. D1b lists MAP readings by
    their source label (`vital_name`); D1c compares the Table 1 value with a MAP computed from
    the first SBP / DBP pair, (SBP + 2 × DBP) / 3.
    """)
    return


@app.cell
def _(MIN_CELL, cfg, clifpy_outlier_clean, cohort_rows, con, np, pd):
    _bp = cohort_rows(cfg, "vitals", "recorded_dttm", ["vital_category", "vital_value"], optional=["vital_name"],
                      where="lower(vital_category) IN ('map', 'sbp', 'dbp')", start_h=0, end_h=6, con=con)
    _bp["vital_category"] = _bp["vital_category"].str.lower()
    _bp["label"] = _bp["vital_name"].astype("string").str.strip().replace("", pd.NA).fillna("(no vital_name)")
    bp = _bp

    # Table 1's rule (notebook 06): clifpy outlier handling, earliest reading, ties -> lowest value.
    _map = clifpy_outlier_clean(cfg, "vitals", _bp[_bp["vital_category"] == "map"].copy()).dropna(subset=["vital_value"])
    first_map = (_map.sort_values(["encounter_id", "hours", "vital_value"], kind="stable")
                 .groupby("encounter_id").head(1).set_index("encounter_id"))

    def merge_small(df, key, enc_col="encounter_id", other="Other labels (each < 11 encounters)"):
        """Replace labels seen in fewer than 11 encounters by one 'other' label."""
        _n = df.groupby(key)[enc_col].nunique()
        _small = _n[_n < MIN_CELL].index
        return df.assign(**{key: df[key].where(~df[key].isin(_small), other)})

    def value_bands(v):
        """% of readings in three bands (readings, not patients; blank if < 11 readings)."""
        v = pd.Series(v).dropna()
        if len(v) < MIN_CELL:
            return {"% < 30 mmHg": np.nan, "% 30–59 mmHg": np.nan, "% ≥ 60 mmHg": np.nan}
        return {
            "% < 30 mmHg": round(100 * v.lt(30).mean(), 1),
            "% 30–59 mmHg": round(100 * v.between(30, 60, inclusive="left").mean(), 1),
            "% ≥ 60 mmHg": round(100 * v.ge(60).mean(), 1),
        }
    return bp, first_map, merge_small, value_bands


@app.cell
def _(bp, first_map, fmt_count, fmt_median_iqr, fmt_n_pct, merge_small, pd, value_bands):
    _m = merge_small(bp[bp["vital_category"] == "map"], "label")
    _first = first_map.reset_index()
    _first["label"] = _first["label"].where(_first["label"].isin(_m["label"]), "Other labels (each < 11 encounters)")
    _n_first = len(_first)
    _order = _m.groupby("label")["encounter_id"].nunique().sort_values(ascending=False).index  # most common first
    _rows = []
    for _label in _order:
        _g = _m[_m["label"] == _label]
        _f = _first[_first["label"] == _label]
        _rows.append({
            "Source label (vital_name)": _label,
            "Rows, 0–6 h": fmt_count(len(_g)),
            "Encounters, 0–6 h": fmt_count(_g["encounter_id"].nunique()),
            "Median [IQR] (mmHg)": fmt_median_iqr(_g["vital_value"], 0),
            **value_bands(_g["vital_value"]),
            "Gave Table 1's first MAP, encounters (%)": fmt_n_pct(len(_f), _n_first),
            "First MAP from this label, median [IQR]": fmt_median_iqr(_f["vital_value"], 0),
        })
    map_by_source = pd.DataFrame(_rows) if _rows else pd.DataFrame({"Source label (vital_name)": ["no MAP readings 0–6 h"]})
    map_by_source
    return (map_by_source,)


@app.cell
def _(N, bp, first_map, fmt_count, fmt_median_iqr, fmt_n_pct, pd):
    # How often several MAP values share the first-MAP timestamp (then the lowest wins).
    _m = bp[bp["vital_category"] == "map"]
    _at_first = _m.merge(first_map[["recorded_dttm"]].reset_index(), on=["encounter_id", "recorded_dttm"])
    _per = _at_first.groupby("encounter_id").agg(values=("vital_value", "size"), labels=("label", "nunique"))

    # MAP from the first SBP that has a DBP charted within 5 minutes of it, 0-6 h.
    _s = bp[bp["vital_category"] == "sbp"][["encounter_id", "hours", "vital_value"]].dropna().sort_values("hours")
    _d = bp[bp["vital_category"] == "dbp"][["encounter_id", "hours", "vital_value"]].dropna().sort_values("hours")
    _pairs = pd.merge_asof(_s, _d, on="hours", by="encounter_id", direction="nearest", tolerance=5 / 60,
                           suffixes=("_sbp", "_dbp")).dropna(subset=["vital_value_dbp"])
    _pair = _pairs.sort_values(["encounter_id", "hours"]).groupby("encounter_id").head(1).set_index("encounter_id")
    _calc = ((_pair["vital_value_sbp"] + 2 * _pair["vital_value_dbp"]) / 3).astype(float)
    _fv = first_map["vital_value"]
    _low = _fv.lt(30)
    _both = _low & _calc.reindex(_fv.index).notna()

    _rows = [
        ("Encounters in the analysis cohort", fmt_count(N), ""),
        ("Encounters with a first MAP (Table 1 rule)", fmt_n_pct(len(_fv), N), "the Table 1 row is computed from these"),
        ("First MAP (Table 1 rule), median [IQR] (mmHg)", fmt_median_iqr(_fv, 0), "should match Table 1 (06a)"),
        ("… first MAP < 30 mmHg", fmt_n_pct(_low.sum(), len(_fv)), "values a living, ventilated patient cannot sustain"),
        ("… first-MAP time has more than one MAP value", fmt_n_pct(_per["values"].gt(1).sum(), len(_fv)),
         "the lowest of them is taken; if these are common, two pressures share the 'map' category"),
        ("… … from more than one source label", fmt_n_pct(_per["labels"].gt(1).sum(), len(_fv)), ""),
        ("Encounters with an SBP and a DBP within 5 min, 0–6 h", fmt_n_pct(len(_calc), N), ""),
        ("MAP from the first SBP / DBP pair, median [IQR] (mmHg)", fmt_median_iqr(_calc, 0),
         "(SBP + 2 × DBP) / 3; a usable alternative if 'map' is contaminated"),
        ("First MAP < 30 mmHg but the SBP / DBP MAP ≥ 50 mmHg", fmt_n_pct(
            (_both & _calc.reindex(_fv.index).ge(50)).sum(), _both.sum()),
         "% of first-MAP < 30 encounters that also have an SBP / DBP pair"),
    ]
    map_check = pd.DataFrame(_rows, columns=["Measure", "Value", "How to read"])
    map_check
    return (map_check,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## D1d–D1e · What an ECMO / MCS or CRRT record contains

    Table 1 counts a patient as "ECMO / MCS ≤ 72 h" or "CRRT ≤ 72 h" if the table has **any
    row** for them in 0–72 h. If the site's tables also hold screening, assessment or
    empty device rows, that over-counts. These files show how many of those patients have rows
    with a named device, a flow or sweep, or a CRRT blood flow above zero.
    """)
    return


@app.cell
def _(MIN_CELL, N, cfg, cohort_rows, con, fmt_count, fmt_n_pct, pd, read_table, row_count, table_exists):
    def device_summary(table, group_cols, positive_cols, label_named):
        """(summary rows, by-group rows) for one device table, cohort 0-72 h."""
        if not table_exists(cfg, table):
            return pd.DataFrame({"Measure": [f"{table} table not available"]}), None
        _ev = cohort_rows(cfg, table, "recorded_dttm", [], optional=[*group_cols, *positive_cols], start_h=0, end_h=72, con=con)
        _any = _ev["encounter_id"].nunique()
        _rows = [("Analysis cohort encounters", fmt_count(N), ""),
                 (f"… with any {table} row 0–72 h (Table 1 rule)", fmt_n_pct(_any, N), "the Table 1 count")]
        for _c in positive_cols:
            _v = pd.to_numeric(_ev[_c], errors="coerce")
            _rows.append((f"… with {_c} > 0", fmt_n_pct(_ev.loc[_v.gt(0), "encounter_id"].nunique(), N),
                          "all missing at this site" if _v.isna().all() else ""))
        _named = label_named(_ev)
        _rows.append(("… with a named device / mode", fmt_n_pct(_ev.loc[_named, "encounter_id"].nunique(), N),
                      "category recorded and not 'other'"))
        # Whole table, for context (hospitalizations, not cohort encounters).
        _h = read_table(cfg, table, ["hospitalization_id"], con=con)["hospitalization_id"].nunique()
        _all = row_count(cfg, "hospitalization", con)
        _rows.append((f"Whole data set: hospitalizations with any {table} row", fmt_n_pct(_h, _all),
                      "of every hospitalization in the CLIF data"))
        summary = pd.DataFrame(_rows, columns=["Measure", "Value", "How to read"])

        # By category: rows and encounters (categories with < 11 encounters merged).
        _g = _ev.assign(**{c: _ev[c].astype("string").str.strip().fillna("(missing)") for c in group_cols})
        _g["group"] = _g[group_cols[0]].str.cat([_g[c] for c in group_cols[1:]], sep=" / ") if len(group_cols) > 1 \
            else _g[group_cols[0]]
        _n = _g.groupby("group")["encounter_id"].nunique()
        _g["group"] = _g["group"].where(_g["group"].isin(_n[_n >= MIN_CELL].index), "Other (each < 11 encounters)")
        by_group = (_g.groupby("group").agg(Rows=("encounter_id", "size"), Encounters=("encounter_id", "nunique"))
                    .sort_values("Encounters", ascending=False).reset_index()
                    .rename(columns={"group": " / ".join(group_cols)}))
        by_group[["Rows", "Encounters"]] = by_group[["Rows", "Encounters"]].map(fmt_count)
        return summary, by_group

    def _named_device(ev):
        return ev["device_category"].astype("string").str.strip().str.lower().fillna("other").ne("other")

    def _named_mode(ev):
        return ev["crrt_mode_category"].astype("string").str.strip().str.lower().fillna("other").ne("other")

    ecmo_summary, ecmo_groups = device_summary(
        "ecmo_mcs", ["mcs_group", "device_category", "ecmo_configuration_category"],
        ["flow", "sweep_set", "control_parameter_value"], _named_device)
    crrt_summary, crrt_groups = device_summary(
        "crrt_therapy", ["crrt_mode_category"],
        ["blood_flow_rate", "dialysate_flow_rate", "pre_filter_replacement_fluid_rate",
         "post_filter_replacement_fluid_rate", "ultrafiltration_out"], _named_mode)
    return crrt_groups, crrt_summary, ecmo_groups, ecmo_summary


@app.cell
def _(crrt_groups, crrt_summary, ecmo_groups, ecmo_summary, mo):
    mo.vstack([mo.md("**ECMO / MCS**"), ecmo_summary, ecmo_groups, mo.md("**CRRT**"), crrt_summary, crrt_groups])
    return


@app.cell
def _(pd):
    def stack(summary, groups, group_title):
        """One CSV per device: the summary rows, then the by-category rows."""
        if groups is None:
            return summary
        _g = groups.rename(columns={groups.columns[0]: "Category"})
        _g.insert(0, "Part", f"By {group_title}, cohort 0–72 h")
        _s = summary.assign(Part="Summary")[["Part", "Measure", "Value", "How to read"]]
        return pd.concat([_s, _g], ignore_index=True)
    return (stack,)


@app.cell
def _(
    N,
    cfg,
    crrt_groups,
    crrt_summary,
    death_precision,
    ecmo_groups,
    ecmo_summary,
    map_by_source,
    map_check,
    mo,
    out_cfg,
    stack,
    update_manifest,
    write_tables,
):
    # write_tables also hides cells that would reveal a count of 1-10 by subtraction (complementary
    # suppression, utils/disclosure_specs.py), e.g. D1a's four death-vs-discharge bands against their total.
    _written = write_tables(out_cfg, {
        "D1a_death_time_precision": death_precision,
        "D1b_map_by_source": map_by_source,
        "D1c_map_first_value_check": map_check,
        "D1d_ecmo_mcs_rows": stack(ecmo_summary, ecmo_groups, "mcs_group / device_category / ecmo_configuration_category"),
        "D1e_crrt_rows": stack(crrt_summary, crrt_groups, "crrt_mode_category"),
    }, {"N": N})
    _readme = out_cfg.final_dir / f"{cfg.file_prefix}_D0_README.md"
    _readme.write_text(f"""# D1 · Data-quality checks — what these files are

Made by `code/D1_data_quality_checks.py` ({'SYNTHETIC TEST DATA — not study results' if cfg.is_synthetic else 'study data'}).
Aggregate counts only: every count is 0 or ≥ 11; groups with fewer than 11 encounters are merged. A cell
reading "suppressed" (without "n<11") is hidden so that a count of 1–10 cannot be worked out by subtraction.
These files do not change any study output; they help decide how to fix four problems found in
a review of the lead site's outputs.

| File | Question | How to read it |
|---|---|---|
| `{cfg.file_prefix}_D1a_death_time_precision.csv` | Are death times real clock times? | If most `death_dttm` values are at 00:00:00 (site time or UTC), they are dates. Then time-to-death in 04b / 08 is up to a day early; for patients discharged Expired, `discharge_dttm` is the better death time. The 'Hours from death_dttm to discharge_dttm' row shows how far apart the two are. |
| `{cfg.file_prefix}_D1b_map_by_source.csv` | Which source labels feed `vital_category = 'map'`? | One row per `vital_name` label (MAP readings 0–6 h after ED arrival). A label with a median near 5–20 mmHg is probably not an arterial MAP (CVP, PA, device pressure). 'Gave Table 1's first MAP' shows which label produced the 06a value. **The labels are the site's own flowsheet names: review before sharing outside the site.** |
| `{cfg.file_prefix}_D1c_map_first_value_check.csv` | Is Table 1's first MAP wrong, and is there an alternative? | Compares the Table 1 first MAP with (SBP + 2 × DBP) / 3 from the first SBP / DBP pair. |
| `{cfg.file_prefix}_D1d_ecmo_mcs_rows.csv` | Does an `ecmo_mcs` row mean a device was running? | 'Any row' is Table 1's rule. Rows with flow, sweep or a control parameter above zero, or a named device, are the stricter alternatives. |
| `{cfg.file_prefix}_D1e_crrt_rows.csv` | Does a `crrt_therapy` row mean CRRT was running? | Same idea, with blood flow / dialysate / replacement / ultrafiltration above zero and the CRRT mode. |
""", encoding="utf-8")
    update_manifest(out_cfg, "D1_data_quality_checks", _written + [_readme])
    mo.callout(mo.md(f"Wrote {len(_written) + 1} files to `{out_cfg.final_dir}`."), kind="success")
    return


if __name__ == "__main__":
    app.run()
