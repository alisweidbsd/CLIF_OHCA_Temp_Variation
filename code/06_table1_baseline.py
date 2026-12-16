import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium", app_title="06 · Table 1")


@app.cell
def _():
    import marimo as mo
    import numpy as np
    import pandas as pd
    from scipy import stats

    from utils.clif_io import (
        clifpy_outlier_clean,
        connect,
        load_analysis_cohort,
        load_events,
        read_intermediate,
        read_table,
        table_exists,
        write_intermediate,
    )
    from utils.codes import PARALYTICS, VASOPRESSORS
    from utils.config import era_labels, load_config
    from utils.outputs import (
        fmt_count,
        fmt_median_iqr,
        fmt_n_pct,
        fmt_p,
        synthetic_banner,
        update_manifest,
        write_table,
        write_tables,
    )
    return (
        PARALYTICS,
        VASOPRESSORS,
        clifpy_outlier_clean,
        connect,
        era_labels,
        fmt_count,
        fmt_median_iqr,
        fmt_n_pct,
        fmt_p,
        load_analysis_cohort,
        load_config,
        load_events,
        mo,
        np,
        pd,
        read_intermediate,
        read_table,
        stats,
        synthetic_banner,
        table_exists,
        update_manifest,
        write_intermediate,
        write_table,
        write_tables,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # 06 · Table 1 — baseline characteristics

    Characteristics at presentation, shown overall, by **in-hospital survival** (06a) and by
    **practice era** (06b). "First" values are the earliest value **0–6 h after ED
    arrival**, after clifpy outlier handling. **First MAP** is (SBP + 2 × DBP) / 3 from the first SBP
    with a DBP within 5 minutes: the `map` category is not used because at some sites it also holds
    other "mean" pressures (at one site, the ventilator's mean airway pressure).
    **ECMO / MCS** counts a patient only if an `ecmo_mcs` row names a device or records a flow,
    sweep or setting; if no row at the site does, the variable is left out.
    Continuous variables: median [IQR],
    Kruskal–Wallis p-value. Categorical: n (%), chi-square p-value. p-values are
    descriptive only.

    **Inputs.** `cohort.parquet` (01), `temp_features.parquet` (04), `outcomes.parquet` (05);
    raw `vitals`, `patient_assessments`, `labs`, `medication_admin_continuous`,
    `crrt_therapy`, `ecmo_mcs`.

    **Outputs.**

    | File | What it holds |
    |---|---|
    | `06a_table1_by_survival.csv` | overall, survived, died in hospital |
    | `06b_table1_by_era.csv` | overall and each practice era present in the data |
    | `06c_missingness_by_variable.csv` | % missing for each Table 1 variable |
    | *(local only)* `baseline.parquet` | per-patient baseline values (Cox adjustment in notebook 08) |

    **What a site changes.** Nothing — only `config/config.json`.
    """)
    return


@app.cell
def _(connect, load_analysis_cohort, load_config, read_intermediate):
    cfg = load_config()
    con = connect()
    cohort = load_analysis_cohort(cfg)
    features = read_intermediate(cfg, "temp_features")
    outcomes = read_intermediate(cfg, "outcomes")
    return cfg, cohort, con, features, outcomes


@app.cell
def _(cfg, synthetic_banner):
    synthetic_banner(cfg)
    return


@app.cell
def _(clifpy_outlier_clean, cfg, cohort, con, load_events, pd, table_exists):
    def first_values(table, time_col, cat_col, value_col, categories, end_h=6):
        """Earliest value per encounter and category in [0, end_h) h, after clifpy outlier handling."""
        _cats = ", ".join(f"'{c.lower()}'" for c in categories)
        _ev = load_events(cfg, table, cohort, time_col, [cat_col, value_col],
                          where=f"lower({cat_col}) IN ({_cats})", start_h=0, end_h=end_h, con=con)
        _ev[cat_col] = _ev[cat_col].str.lower()
        _ev = clifpy_outlier_clean(cfg, table, _ev).dropna(subset=[value_col])
        # Ties (same time) broken by value, so every run picks the same reading.
        _first = _ev.sort_values(["encounter_id", cat_col, "hours", value_col], kind="stable").groupby(
            ["encounter_id", cat_col]).head(1)
        return _first.pivot(index="encounter_id", columns=cat_col, values=value_col)

    first_vitals = first_values("vitals", "recorded_dttm", "vital_category", "vital_value",
                                ["heart_rate", "spo2"])
    # First MAP = (SBP + 2 x DBP) / 3 from the first SBP with a DBP charted within 5 minutes, 0-6 h.
    # Not vital_category 'map': at some sites it also holds other mean pressures (at one site, the
    # ventilator's mean airway pressure).
    _bp = load_events(cfg, "vitals", cohort, "recorded_dttm", ["vital_category", "vital_value"],
                      where="lower(vital_category) IN ('sbp', 'dbp')", start_h=0, end_h=6, con=con)
    _bp["vital_category"] = _bp["vital_category"].str.lower()
    _bp = clifpy_outlier_clean(cfg, "vitals", _bp).dropna(subset=["vital_value"])
    _order = ["hours", "encounter_id", "vital_value"]          # stable order: same pair picked every run
    _sbp = _bp[_bp["vital_category"] == "sbp"][_order].sort_values(_order, kind="stable")
    _dbp = _bp[_bp["vital_category"] == "dbp"][_order].sort_values(_order, kind="stable")
    _pairs = pd.merge_asof(_sbp, _dbp, on="hours", by="encounter_id", direction="nearest", tolerance=5 / 60,
                           suffixes=("_sbp", "_dbp")).dropna(subset=["vital_value_dbp"])
    _pair = (_pairs.sort_values(["encounter_id", "hours", "vital_value_sbp"], kind="stable")
             .groupby("encounter_id").head(1).set_index("encounter_id"))
    first_vitals = first_vitals.join(
        ((_pair["vital_value_sbp"] + 2 * _pair["vital_value_dbp"]) / 3).rename("map"), how="outer")
    first_gcs = first_values("patient_assessments", "recorded_dttm", "assessment_category",
                             "numerical_value", ["gcs_total"])
    # labs is optional: without it the lab rows are simply left out of Table 1.
    first_labs = (
        first_values("labs", "lab_collect_dttm", "lab_category", "lab_value_numeric",
                     ["lactate", "ph_arterial", "creatinine", "potassium", "glucose_serum"])
        if table_exists(cfg, "labs") else pd.DataFrame(index=pd.Index([], name="encounter_id"))
    )
    return first_gcs, first_labs, first_vitals


@app.cell
def _(PARALYTICS, VASOPRESSORS, cfg, cohort, con, load_events, pd, read_intermediate, read_table, table_exists):
    def any_rows(table, time_col, cols, where, end_h):
        if not table_exists(cfg, table):
            return None
        _ev = load_events(cfg, table, cohort, time_col, cols, where=where, start_h=0, end_h=end_h, con=con)
        return set(_ev["encounter_id"])

    def ecmo_mcs_with_device(end_h=72):
        """Encounters with an ecmo_mcs row in 0-end_h h that names a device (mcs_group, device_category,
        configuration) or records a flow, sweep or setting above 0. None (= not available, the variable
        is left out of Table 1) if the table is missing or none of its rows for the cohort holds any of
        that (at one site every field was empty)."""
        if not table_exists(cfg, "ecmo_mcs"):
            return None
        _text = ["mcs_group", "device_category", "device_name", "ecmo_configuration_category"]
        _nums = ["flow", "sweep_set", "control_parameter_value"]
        _map = read_intermediate(cfg, "encounter_map")
        _map = _map[_map["encounter_id"].isin(cohort["encounter_id"])]
        _ev = read_table(cfg, "ecmo_mcs", ["hospitalization_id", "recorded_dttm"], optional_columns=_text + _nums,
                         hospitalization_ids=_map["hospitalization_id"], con=con)
        _ev = _ev.merge(_map, on="hospitalization_id").merge(cohort[["encounter_id", "time_zero_dttm"]], on="encounter_id")
        _h = (_ev["recorded_dttm"] - _ev["time_zero_dttm"]).dt.total_seconds() / 3600
        _ev = _ev[(_h >= 0) & (_h < end_h)]
        _named = pd.concat([_ev[c].astype("string").str.strip().replace("", pd.NA).notna() for c in _text]
                           + [pd.to_numeric(_ev[c], errors="coerce").gt(0) for c in _nums], axis=1).any(axis=1)
        return set(_ev.loc[_named, "encounter_id"]) if _named.any() else None

    _given = "mar_action_group = 'administered' AND med_dose > 0"
    _vaso = ", ".join(f"'{m}'" for m in VASOPRESSORS)
    _nmb = ", ".join(f"'{m}'" for m in PARALYTICS)
    exposures = {
        "vasopressor_24h": any_rows("medication_admin_continuous", "admin_dttm", ["med_category"],
                                    f"med_category IN ({_vaso}) AND {_given}", 24),
        "paralytic_72h": any_rows("medication_admin_continuous", "admin_dttm", ["med_category"],
                                  f"med_category IN ({_nmb}) AND {_given}", 72),
        "crrt_72h": any_rows("crrt_therapy", "recorded_dttm", [], None, 72),
        "ecmo_mcs_72h": ecmo_mcs_with_device(72),
    }
    return (exposures,)


@app.cell
def _(cohort, exposures, features, first_gcs, first_labs, first_vitals, np, outcomes):
    baseline = cohort.set_index("encounter_id")[
        ["patient_id", "age", "sex_category", "race_category", "ethnicity_category", "era",
         "imv_24h", "icu_location_type", "hours_to_icu"]
    ].copy()
    baseline = baseline.join(features.set_index("encounter_id")[["first_temp_c", "nadir_c"]])
    baseline = baseline.join(first_vitals).join(first_gcs).join(first_labs)
    for _name, _ids in exposures.items():
        baseline[_name] = np.nan if _ids is None else baseline.index.isin(list(_ids))
    baseline["survival"] = np.where(
        outcomes.set_index("encounter_id")["in_hosp_death"].reindex(baseline.index),
        "Died in hospital", "Survived to discharge")
    for _c in ["sex_category", "race_category", "ethnicity_category", "icu_location_type"]:
        baseline[_c] = baseline[_c].fillna("Missing")
    return (baseline,)


@app.cell
def _(baseline, cfg):
    # (label, column, kind, digits). kind: cont = median [IQR]; bin = yes n (%); cat = one row per level.
    SPEC = [
        ("Age (years)", "age", "cont", 0),
        ("Sex", "sex_category", "cat", 0),
        ("Race", "race_category", "cat", 0),
        ("Ethnicity", "ethnicity_category", "cat", 0),
        ("Practice era (arrival)", "era", "cat", 0),
        ("First temperature (°C)", "first_temp_c", "cont", 1),
        (f"Nadir temperature {cfg.ttm_window_label} (°C)", "nadir_c", "cont", 1),
        ("First heart rate (/min)", "heart_rate", "cont", 0),
        ("First MAP, (SBP + 2 × DBP) / 3 (mmHg)", "map", "cont", 0),
        ("First SpO₂ (%)", "spo2", "cont", 0),
        ("First GCS total", "gcs_total", "cont", 0),
        ("First lactate (mmol/L)", "lactate", "cont", 1),
        ("First arterial pH", "ph_arterial", "cont", 2),
        ("First creatinine (mg/dL)", "creatinine", "cont", 2),
        ("First potassium (mmol/L)", "potassium", "cont", 1),
        ("First glucose (mg/dL)", "glucose_serum", "cont", 0),
        ("Hours from ED arrival to ICU", "hours_to_icu", "cont", 1),
        ("ICU type", "icu_location_type", "cat", 0),
        ("Invasive ventilation ≤ 24 h", "imv_24h", "bin", 0),
        ("Vasopressor / inotrope ≤ 24 h", "vasopressor_24h", "bin", 0),
        ("Continuous paralytic ≤ 72 h", "paralytic_72h", "bin", 0),
        ("CRRT ≤ 72 h", "crrt_72h", "bin", 0),
        ("ECMO / MCS ≤ 72 h", "ecmo_mcs_72h", "bin", 0),
    ]
    SPEC = [s for s in SPEC if s[1] in baseline.columns]
    return (SPEC,)


@app.cell
def _(SPEC, fmt_count, fmt_median_iqr, fmt_n_pct, fmt_p, pd, stats):
    def table_one(df, group_col, group_order):
        """Hs-cTnT-style Table 1: bold section rows, indented levels, <11 (—) for small cells."""
        groups = [("Overall", df)] + [(g, df[df[group_col] == g]) for g in group_order]
        compare = [d for _, d in groups[1:] if len(d)]
        rows = [
            {"Variable": "**N (encounters)**", **{n: fmt_count(len(d)) for n, d in groups}, "p-value": ""},
            {"Variable": "Distinct patients", **{n: fmt_count(d["patient_id"].nunique()) for n, d in groups}, "p-value": ""},
        ]
        for label, col, kind, digits in SPEC:
            if df[col].isna().all():
                continue
            if kind == "cont":
                _vals = [d[col].dropna() for d in compare if d[col].notna().sum() > 0]
                p = stats.kruskal(*_vals).pvalue if len(_vals) > 1 and pd.concat(_vals).nunique() > 1 else None
                rows.append({"Variable": label, **{n: fmt_median_iqr(d[col], digits) for n, d in groups},
                             "p-value": fmt_p(p)})
                continue
            if kind == "bin":
                _x = df[col].astype("boolean")
                _tab = pd.crosstab(_x, df[group_col])
                p = stats.chi2_contingency(_tab).pvalue if _tab.shape == (2, len(compare)) and len(compare) > 1 else None
                rows.append({"Variable": label,
                             **{n: fmt_n_pct(d[col].astype("boolean").sum(), d[col].notna().sum()) for n, d in groups},
                             "p-value": fmt_p(p)})
                continue
            _tab = pd.crosstab(df[col], df[group_col])
            _tab = _tab.loc[_tab.sum(axis=1) > 0, _tab.sum(axis=0) > 0]
            p = stats.chi2_contingency(_tab).pvalue if min(_tab.shape) > 1 else None
            rows.append({"Variable": f"**{label}**", **{n: "" for n, _ in groups}, "p-value": fmt_p(p)})
            _levels = df[col].astype(str).value_counts().index
            if isinstance(df[col].dtype, pd.CategoricalDtype):
                _levels = [l for l in df[col].cat.categories if l in set(df[col].astype(str))]
            for level in _levels:
                rows.append({"Variable": f"    {level}",
                             **{n: fmt_n_pct((d[col].astype(str) == level).sum(), len(d)) for n, d in groups},
                             "p-value": ""})
        return pd.DataFrame(rows)
    return (table_one,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 06a · By in-hospital survival
    """)
    return


@app.cell
def _(baseline, table_one):
    table1_survival = table_one(baseline, "survival", ["Survived to discharge", "Died in hospital"])
    table1_survival
    return (table1_survival,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 06b · By practice era
    """)
    return


@app.cell
def _(baseline, cfg, era_labels, table_one):
    _present = [e for e in era_labels(cfg.trial_dates) if e in set(baseline["era"])]
    table1_era = table_one(baseline, "era", _present)
    table1_era
    return (table1_era,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 06c · Missingness
    """)
    return


@app.cell
def _(SPEC, baseline, fmt_count, pd):
    _rows = []
    for _label, _col, _kind, _ in SPEC:
        _miss = baseline[_col].isna() | baseline[_col].astype(str).eq("Missing")
        _rows.append({"Variable": _label, "N missing": fmt_count(_miss.sum()),
                      "% missing": f"{100 * _miss.mean():.1f}%" if not 0 < _miss.sum() < 11 else "—"})
    missingness = pd.DataFrame(_rows)
    missingness
    return (missingness,)


@app.cell
def _(
    baseline,
    cfg,
    missingness,
    mo,
    table1_era,
    table1_survival,
    update_manifest,
    write_intermediate,
    write_tables,
):
    # Patient-level baseline values reused as Cox adjustment variables in notebook 08.
    write_intermediate(cfg, baseline.reset_index(), "baseline")
    # write_tables also hides cells that would reveal a count of 1-10 by subtraction (complementary
    # suppression, utils/disclosure_specs.py), e.g. Overall minus the other groups of a Table 1 row.
    _written = write_tables(cfg, {
        "06a_table1_by_survival": table1_survival,
        "06b_table1_by_era": table1_era,
        "06c_missingness_by_variable": missingness,
    }, {"N": len(baseline)})
    update_manifest(cfg, "06_table1_baseline", _written)
    mo.callout(mo.md(f"Wrote {len(_written)} shared files."), kind="success")
    return


if __name__ == "__main__":
    app.run()
