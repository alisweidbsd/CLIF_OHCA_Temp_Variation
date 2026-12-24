import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium", app_title="01 · Cohort")


@app.cell
def _():
    import marimo as mo
    import numpy as np
    import pandas as pd
    from datetime import datetime

    from utils.clif_io import connect, read_table, write_intermediate
    from utils.codes import CARDIAC_ARREST, CODE_PATH_LABELS, CODE_PATHS, flag_code_paths, normalize_code
    from utils.config import assign_era, load_config
    from utils.time_zero import first_vitals_near_arrival, time_zero_from
    from utils.outputs import (
        fmt_count,
        fmt_median_iqr,
        fmt_n_pct,
        flow_diagram_svg,
        synthetic_banner,
        update_manifest,
        write_svg,
        write_table,
        write_tables,
        protect_tables,
    )
    return (
        CARDIAC_ARREST,
        CODE_PATHS,
        CODE_PATH_LABELS,
        assign_era,
        connect,
        datetime,
        first_vitals_near_arrival,
        flag_code_paths,
        flow_diagram_svg,
        fmt_count,
        fmt_median_iqr,
        fmt_n_pct,
        load_config,
        mo,
        normalize_code,
        np,
        pd,
        read_table,
        synthetic_banner,
        update_manifest,
        write_intermediate,
        write_svg,
        write_table,
        write_tables,
        protect_tables,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # 01 · Cohort — definition, funnel and flow diagram

    **Purpose.** Build the OHCA cohort exactly the same way at every site and document
    every exclusion.

    **Definition (real data, `cohort_mode = "ohca_icd"`).**

    1. Adults (age ≥ 18) …
    2. … who arrived through **this site's ED** (time zero = ED arrival timestamp or the first
       vital sign, whichever is first — Step 1b).
       Transfers from an outside hospital have no ED arrival here and are excluded
       unless `include_osh_transfers` is true.
    3. … with a **cardiac-arrest code present on admission**: ICD-10-CM I46.2 / I46.8 /
       I46.9 or ICD-9-CM 427.5. The *expanded* sensitivity cohort also accepts VF/VFL
       (I49.01, I49.02 / 427.41, 427.42) or anoxic brain injury (G93.1 / 348.1), present
       on admission, together with invasive ventilation within 24 h.
    4. … admitted to an **ICU within 24 h** of ED arrival …
    5. … on **invasive mechanical ventilation (IMV) within 24 h** (`require_imv_primary`) …
    6. … keeping each patient's **first** qualifying encounter …
    7. … with at least one **temperature reading in the first 72 h** …
    8. … and a **discharge time** (`discharge_dttm`). Without one (e.g. still admitted when the data
       were extracted) the outcome is unknown, so the encounter is left out; 01b shows how many.

    **Synthetic data (`cohort_mode = "synthetic_standin"`).** The CLIF synthetic data
    has no cardiac-arrest codes, so step 3–5 are replaced by a *post-arrest-like* stand-in
    (ICU within 24 h, IMV within ±6 h of ICU arrival, GCS ≤ 8 within 6 h of ICU arrival).
    Its results are **not** OHCA results.

    **Encounters.** If the site fills `hospitalization_joined_id`, hospitalizations that
    share it (e.g. an ED encounter and the inpatient stay that follows) are treated as one
    encounter.

    **Inputs.** Raw CLIF tables: hospitalization, patient, adt, hospital_diagnosis,
    respiratory_support, patient_assessments (stand-in only), vitals.

    **Outputs.**

    | File | What it holds |
    |---|---|
    | `01a_cohort_definition.csv` | every criterion and code list in plain language |
    | `01b_cohort_funnel.csv` | encounters and patients left after each step, and each exclusion |
    | `01c_cohort_flow_diagram.svg` | the funnel drawn as a flow diagram |
    | `01d_ohca_code_paths.csv` | how many encounters each code (ICD-9 vs ICD-10) captures |
    | `01e_cohort_sensitivity.csv` | cohort size under alternative definitions |
    | `01f_cohort_by_year.csv` | analysis-cohort encounters per arrival year and practice era |
    | `01g_time_zero_source.csv` | how time zero was set (ED timestamp vs first vital sign), how far it moved, flagged early vital signs |
    | *(local only)* `cohort.parquet`, `encounter_map.parquet` | patient-level files for notebooks 02–10 |

    **What a site changes.** Nothing here — only `config/config.json`.
    """)
    return


@app.cell
def _(connect, load_config):
    cfg = load_config()
    con = connect()
    return cfg, con


@app.cell
def _(cfg, synthetic_banner):
    synthetic_banner(cfg)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Step 0 · Link hospitalizations into encounters
    """)
    return


@app.cell
def _(cfg, con, np, pd, read_table):
    hosp = read_table(
        cfg, "hospitalization",
        ["patient_id", "hospitalization_id", "admission_dttm", "discharge_dttm",
         "age_at_admission", "admission_type_category", "discharge_category"],
        optional_columns=["hospitalization_joined_id"], con=con,
    )
    # Encounter = hospitalization_joined_id when the site fills it, else the hospitalization itself.
    hosp["encounter_id"] = hosp["hospitalization_joined_id"].fillna(hosp["hospitalization_id"])
    encounter_map = hosp[["hospitalization_id", "encounter_id"]].drop_duplicates()

    _first = hosp.sort_values("admission_dttm").groupby("encounter_id").head(1).set_index("encounter_id")
    _last = hosp.sort_values("discharge_dttm").groupby("encounter_id").tail(1).set_index("encounter_id")
    encounters = pd.DataFrame({
        "patient_id": _first["patient_id"],
        "admission_dttm": _first["admission_dttm"],
        "admission_type_category": _first["admission_type_category"],
        # Age above 119 is treated as a data error (CLIF convention).
        "age": _first["age_at_admission"].where(_first["age_at_admission"] <= 119),
        "discharge_dttm": _last["discharge_dttm"],
        "discharge_category": _last["discharge_category"],
        "n_linked_hospitalizations": hosp.groupby("encounter_id").size(),
    }).reset_index()
    encounters["age"] = encounters["age"].astype(float)
    n_hospitalizations = len(hosp)
    np.testing.assert_equal(encounters["encounter_id"].is_unique, True)
    return encounter_map, encounters, n_hospitalizations


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Step 1 · Time zero (ED arrival) and ICU arrival from ADT
    """)
    return


@app.cell
def _(cfg, con, encounter_map, encounters, np, read_table):
    _adt = read_table(cfg, "adt", ["hospitalization_id", "in_dttm", "location_category"],
                      optional_columns=["location_type"],
                      where="location_category IN ('ed', 'icu')", con=con)
    _adt = _adt.merge(encounter_map, on="hospitalization_id")
    _ed = _adt[_adt["location_category"] == "ed"].groupby("encounter_id")["in_dttm"].min()
    _icu = (_adt[_adt["location_category"] == "icu"].sort_values("in_dttm")
            .groupby("encounter_id").head(1).set_index("encounter_id"))

    enc = encounters.copy()
    enc["ed_arrival_dttm"] = enc["encounter_id"].map(_ed)
    enc["has_ed_arrival"] = enc["ed_arrival_dttm"].notna()
    enc["is_osh_transfer"] = ~enc["has_ed_arrival"] & enc["admission_type_category"].eq("osh")
    # Provisional time zero (ADT ED arrival; OSH transfers: admission). Step 1b sets the study time zero.
    enc["time_zero_dttm"] = enc["ed_arrival_dttm"].fillna(enc["admission_dttm"])
    enc["time_zero_source"] = np.where(enc["has_ed_arrival"], "ED arrival", "hospital admission (OSH transfer)")
    enc["icu_in_dttm"] = enc["encounter_id"].map(_icu["in_dttm"])
    enc["icu_location_type"] = enc["encounter_id"].map(_icu["location_type"])
    enc["hours_to_icu"] = (enc["icu_in_dttm"] - enc["time_zero_dttm"]).dt.total_seconds() / 3600
    enc["icu_24h"] = enc["hours_to_icu"].le(24)
    enc["discharge_h"] = (enc["discharge_dttm"] - enc["time_zero_dttm"]).dt.total_seconds() / 3600
    return (enc,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Step 2 · Candidates, diagnosis codes, ventilation and GCS
    Only adults who arrived through the ED (or OSH transfers, kept here so the
    sensitivity table can show them) are searched, to keep reads small.
    """)
    return


@app.cell
def _(enc):
    candidates = enc[enc["age"].ge(18) & (enc["has_ed_arrival"] | enc["is_osh_transfer"])].copy()
    return (candidates,)


@app.cell
def _(CODE_PATHS, candidates, cfg, con, encounter_map, flag_code_paths, read_table):
    # Pull only rows whose normalised code is in one of the study code lists.
    _all_codes = sorted({c for path in CODE_PATHS.values() for codes in path.values() for c in codes})
    _code_sql = ", ".join(f"'{c}'" for c in _all_codes)
    _cand_hosp = encounter_map[encounter_map["encounter_id"].isin(candidates["encounter_id"])]
    _dx = read_table(
        cfg, "hospital_diagnosis",
        ["hospitalization_id", "diagnosis_code", "diagnosis_code_format", "poa_present"],
        where=f"regexp_replace(upper(diagnosis_code), '[.\\s]', '', 'g') IN ({_code_sql})",
        hospitalization_ids=_cand_hosp["hospitalization_id"], con=con,
    )
    _flags = flag_code_paths(_dx).merge(encounter_map, on="hospitalization_id")
    _flag_cols = [c for c in _flags.columns if c not in ("hospitalization_id", "encounter_id")]
    # An encounter has a code if any of its linked hospitalizations has it.
    code_flags = _flags.groupby("encounter_id")[_flag_cols].any()
    return (code_flags,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Step 1b · Time zero: ED arrival timestamp or first vital sign, whichever is first

    `time_zero_rule = "ed_or_first_vital"` (study definition since 2026-11-05): time zero is
    the earlier of the ED arrival timestamp (Step 1) and the first physiologic vital sign
    (heart rate, blood pressure, SpO₂, respiratory rate, temperature — not height / weight)
    charted no more than `time_zero_vital_lookback_min` (60) minutes before that timestamp.
    Vital signs charted earlier than that usually belong to an earlier part of the stay: they
    do not move time zero and the encounter is **flagged** (01g; 01e shows the cohort without
    them). ICU and ventilation windows are then measured from this time zero. Only encounters
    with a study diagnosis code are checked (the others cannot enter the cohort), which keeps
    the vitals read small. `time_zero_rule = "adt_ed"` reproduces the original definition.
    """)
    return


@app.cell
def _(candidates, cfg, code_flags, con, encounter_map, first_vitals_near_arrival, pd, time_zero_from):
    timed = candidates.set_index("encounter_id")
    _ed = timed[timed["has_ed_arrival"]]
    if not cfg.is_synthetic:
        _ed = _ed[_ed.index.isin(code_flags.index[code_flags.any(axis=1)])]
    _v = pd.DataFrame({"first_vital_dttm": pd.Series(pd.NaT, index=timed.index, dtype="datetime64[ns, UTC]"),
                       "vital_before_lookback": False})
    if cfg.time_zero_rule == "ed_or_first_vital" and len(_ed):
        _found = first_vitals_near_arrival(cfg, _ed["ed_arrival_dttm"].reset_index(), encounter_map,
                                           cfg.time_zero_vital_lookback_min, con)
        _v["first_vital_dttm"] = _found["first_vital_dttm"].reindex(timed.index)
        _v["vital_before_lookback"] = _found["vital_before_lookback"].reindex(timed.index, fill_value=False)
    timed["time_zero_dttm"], timed["time_zero_source"] = time_zero_from(
        timed["ed_arrival_dttm"], _v["first_vital_dttm"], timed["admission_dttm"], cfg.time_zero_rule)
    timed["time_zero_shift_min"] = (timed["ed_arrival_dttm"] - timed["time_zero_dttm"]).dt.total_seconds() / 60
    timed["vital_before_lookback"] = _v["vital_before_lookback"].astype(bool)
    timed["hours_to_icu"] = (timed["icu_in_dttm"] - timed["time_zero_dttm"]).dt.total_seconds() / 3600
    timed["icu_24h"] = timed["hours_to_icu"].le(24)
    timed["discharge_h"] = (timed["discharge_dttm"] - timed["time_zero_dttm"]).dt.total_seconds() / 3600
    timed = timed.reset_index()
    assert str(timed["time_zero_dttm"].dt.tz) == "UTC", "time zero must be UTC"
    return (timed,)


@app.cell
def _(cfg, con, encounter_map, read_table, timed):
    def events_for_candidates(table, time_col, value_cols, where):
        """Rows of `table` for candidate encounters, with hours since time zero and ICU arrival."""
        _hids = encounter_map[encounter_map["encounter_id"].isin(timed["encounter_id"])]
        _df = read_table(cfg, table, ["hospitalization_id", time_col, *value_cols], where=where,
                         hospitalization_ids=_hids["hospitalization_id"], con=con)
        _df = _df.merge(encounter_map, on="hospitalization_id").merge(
            timed[["encounter_id", "time_zero_dttm", "icu_in_dttm"]], on="encounter_id")
        _df["hours"] = (_df[time_col] - _df["time_zero_dttm"]).dt.total_seconds() / 3600
        _df["hours_from_icu"] = (_df[time_col] - _df["icu_in_dttm"]).dt.total_seconds() / 3600
        return _df

    _imv = events_for_candidates("respiratory_support", "recorded_dttm", ["device_category"],
                                 "device_category = 'IMV'")
    # IMV recorded any time up to 24 h after time zero.
    imv_24h_ids = set(_imv.loc[_imv["hours"] < 24, "encounter_id"])
    # Stand-in only: IMV within +/-6 h of ICU arrival.
    imv_icu6_ids = set(_imv.loc[_imv["hours_from_icu"].abs() <= 6, "encounter_id"])
    return events_for_candidates, imv_24h_ids, imv_icu6_ids


@app.cell
def _(cfg, events_for_candidates):
    # GCS is only needed for the synthetic stand-in definition.
    if cfg.is_synthetic:
        _gcs = events_for_candidates("patient_assessments", "recorded_dttm", ["numerical_value"],
                                     "lower(assessment_category) = 'gcs_total'")
        _early = _gcs["hours_from_icu"].between(0, 6) & _gcs["numerical_value"].le(8)
        gcs_low_ids = set(_gcs.loc[_early, "encounter_id"])
    else:
        gcs_low_ids = set()
    return (gcs_low_ids,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Step 3 · Apply each cohort definition
    `apply_definition` returns the funnel for one definition so the primary cohort,
    the expanded cohort and the sensitivity variants are built by the same code.
    """)
    return


@app.cell
def _(cfg, code_flags, gcs_low_ids, imv_24h_ids, imv_icu6_ids, pd, timed):
    cand = timed.set_index("encounter_id").join(code_flags, how="left")
    _flag_cols = list(code_flags.columns)
    cand[_flag_cols] = cand[_flag_cols].eq(True)  # no matching code -> False
    cand["imv_24h"] = cand.index.isin(list(imv_24h_ids))
    cand["standin_ok"] = (
        cand["icu_24h"] & cand.index.isin(list(imv_icu6_ids)) & cand.index.isin(list(gcs_low_ids))
    )

    def apply_definition(definition, include_osh, require_imv):
        """Ordered list of (step label, kept mask) and the surviving encounter ids
        before the temperature step. definition: 'primary' | 'expanded' | 'standin'."""
        steps = []
        keep = cand["has_ed_arrival"] | (cand["is_osh_transfer"] & include_osh)
        steps.append(("arrival", keep.copy()))
        if definition == "standin":
            keep &= cand["standin_ok"]
            steps.append(("standin", keep.copy()))
        else:
            _expanded_only = (cand["vf_vfl"] | cand["anoxic_brain_injury"]) & cand["imv_24h"]
            _code = cand["cardiac_arrest"] | (_expanded_only if definition == "expanded" else False)
            keep &= _code
            steps.append(("code", keep.copy()))
            keep &= cand["icu_24h"]
            steps.append(("icu", keep.copy()))
            if require_imv:
                keep &= cand["imv_24h"]
                steps.append(("imv", keep.copy()))
        # First qualifying encounter per patient (by time zero).
        _q = cand[keep].sort_values("time_zero_dttm")
        _first_ids = _q.groupby("patient_id").head(1).index
        keep &= cand.index.isin(_first_ids)
        steps.append(("first", keep.copy()))
        return steps, cand.index[keep]

    _base = "standin" if cfg.is_synthetic else "primary"
    variants = {
        "primary": apply_definition(_base, cfg.include_osh_transfers, cfg.require_imv_primary),
        "expanded": apply_definition("standin" if cfg.is_synthetic else "expanded",
                                     cfg.include_osh_transfers, cfg.require_imv_primary),
        "primary_no_imv": apply_definition(_base, cfg.include_osh_transfers, False),
        "primary_with_osh": apply_definition(_base, True, cfg.require_imv_primary),
    }
    pre_temp_ids = pd.Index(sorted(set().union(*[ids for _, ids in variants.values()])))
    return apply_definition, cand, pre_temp_ids, variants


@app.cell
def _(cand, cfg, con, encounter_map, pre_temp_ids, read_table):
    # Step 7: at least one temperature reading in the first 72 h (raw, before cleaning).
    _hids = encounter_map[encounter_map["encounter_id"].isin(pre_temp_ids)]
    _t = read_table(cfg, "vitals", ["hospitalization_id", "recorded_dttm"],
                    where="vital_category = 'temp_c' AND vital_value IS NOT NULL",
                    hospitalization_ids=_hids["hospitalization_id"], con=con)
    _t = _t.merge(encounter_map, on="hospitalization_id")
    _t["hours"] = (_t["recorded_dttm"] - _t["encounter_id"].map(cand["time_zero_dttm"])).dt.total_seconds() / 3600
    has_temp_ids = set(_t.loc[_t["hours"].between(0, 72, inclusive="left"), "encounter_id"])
    return (has_temp_ids,)


@app.cell
def _(cand, has_temp_ids, variants):
    # Final encounter ids per definition: step 7 (a temperature reading in the first 72 h), then
    # step 8 (a discharge time; without one the in-hospital outcome is unknown and follow-up has no end).
    with_temp = {k: [i for i in ids if i in has_temp_ids] for k, (_, ids) in variants.items()}
    _discharged = set(cand.index[cand["discharge_dttm"].notna()])
    final_ids = {k: [i for i in ids if i in _discharged] for k, ids in with_temp.items()}
    {k: len(v) for k, v in final_ids.items()}
    return final_ids, with_temp


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Step 4 · Assemble the cohort file (patient-level, stays local)
    """)
    return


@app.cell
def _(
    assign_era,
    cand,
    cfg,
    con,
    encounter_map,
    final_ids,
    read_table,
    write_intermediate,
):
    _ids = sorted(set(final_ids["primary"]) | set(final_ids["expanded"]))
    _pt = read_table(cfg, "patient",
                     ["patient_id", "sex_category", "race_category", "ethnicity_category", "death_dttm"],
                     con=con).drop_duplicates("patient_id")
    cohort = cand.loc[_ids].reset_index().merge(_pt, on="patient_id", how="left")
    cohort["cohort_primary"] = cohort["encounter_id"].isin(final_ids["primary"])
    cohort["cohort_expanded"] = cohort["encounter_id"].isin(final_ids["expanded"])
    _local = cohort["time_zero_dttm"].dt.tz_convert(cfg.timezone)
    cohort["arrival_year"] = _local.dt.year
    cohort["arrival_quarter"] = _local.dt.tz_localize(None).dt.to_period("Q").astype(str)
    cohort["era"] = assign_era(_local, cfg.trial_dates).astype(str)
    cohort = cohort.drop(columns=["standin_ok"])

    # Patient-level files used by notebooks 02-10 (never shared).
    write_intermediate(cfg, cohort, "cohort")
    write_intermediate(cfg, encounter_map[encounter_map["encounter_id"].isin(_ids)], "encounter_map")
    assert cohort["encounter_id"].map(type).eq(str).all(), "IDs must be text"
    assert str(cohort["time_zero_dttm"].dt.tz) == "UTC", "time zero must be UTC"
    analysis_cohort = cohort[cohort[f"cohort_{cfg.analysis_cohort}"]]
    return analysis_cohort, cohort


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 01b / 01c · Funnel and flow diagram (analysis cohort)
    """)
    return


@app.cell
def _(cfg, enc, final_ids, fmt_count, n_hospitalizations, pd, variants, with_temp):
    _steps, _ = variants[cfg.analysis_cohort]
    _labels = {
        "arrival": ("no ED arrival at this site", "Adults who arrived through this site's ED"
                    + (" (or OSH transfer)" if cfg.include_osh_transfers else "")),
        "standin": ("not post-arrest-like (ICU ≤24 h, IMV ±6 h of ICU, GCS ≤8 in 6 h)",
                    "Post-arrest-like stand-in (SYNTHETIC)"),
        "code": ("no cardiac-arrest code present on admission" if cfg.analysis_cohort == "primary"
                 else "no qualifying arrest code present on admission",
                 "With OHCA diagnosis code (present on admission)"),
        "icu": ("no ICU admission within 24 h", "ICU within 24 h of ED arrival"),
        "imv": ("no invasive ventilation within 24 h", "On invasive ventilation within 24 h"),
        "first": ("not the patient's first qualifying encounter", "First qualifying encounter per patient"),
    }
    _adult = enc[enc["age"].ge(18)]
    rows = [
        ("main", "CLIF hospitalizations", n_hospitalizations, None),
        ("main", "Encounters (linked hospitalizations)", len(enc), enc["patient_id"].nunique()),
        ("exclude", "age < 18", int(enc["age"].lt(18).sum()), None),
        ("exclude", "age missing or > 119", int(enc["age"].isna().sum()), None),
        ("main", "Adult encounters (age ≥ 18)", len(_adult), _adult["patient_id"].nunique()),
    ]
    _prev = _adult.set_index("encounter_id")
    _prev_n = len(_adult)
    for _key, _mask in _steps:
        _kept = _mask[_mask].index
        _n_kept = len(_kept)
        _excl_label, _main_label = _labels[_key]
        if _key == "arrival":
            _no_ed = _prev[~_prev.index.isin(_kept)]
            _osh = int(_no_ed["admission_type_category"].eq("osh").sum())
            rows.append(("exclude", "no ED arrival: outside-hospital transfer", _osh, None))
            rows.append(("exclude", "no ED arrival: other (direct / elective / unknown)", len(_no_ed) - _osh, None))
        else:
            rows.append(("exclude", _excl_label, _prev_n - _n_kept, None))
        rows.append(("main", _main_label, _n_kept, _prev.loc[_prev.index.isin(_kept), "patient_id"].nunique()))
        _prev = _prev.loc[_prev.index.isin(_kept)]
        _prev_n = _n_kept
    _with_temp, _final = with_temp[cfg.analysis_cohort], final_ids[cfg.analysis_cohort]
    rows.append(("exclude", "no temperature reading in the first 72 h", _prev_n - len(_with_temp), None))
    rows.append(("exclude", "no discharge time (e.g. still admitted when the data were extracted)",
                 len(_with_temp) - len(_final), None))
    rows.append(("main", f"FINAL {cfg.analysis_cohort.upper()} COHORT", len(_final),
                 _prev.loc[_prev.index.isin(_final), "patient_id"].nunique()))

    funnel = pd.DataFrame({
        "Step": [("  … excluded: " + label) if kind == "exclude" else label for kind, label, _, _ in rows],
        "Encounters": [fmt_count(n) for _, _, n, _ in rows],
        "Patients": [fmt_count(p) if p is not None else "—" for _, _, _, p in rows],
    })
    funnel_rows = rows
    funnel
    return funnel, funnel_rows


@app.cell
def _(analysis_cohort, by_year, funnel, protect_tables, sensitivity, time_zero_table):
    # Complementary suppression (utils/disclosure_specs.py): also hide cells that would reveal a
    # count of 1-10 by subtraction - e.g. one funnel step minus the next, or encounters minus
    # patients. Hidden-for-protection cells read "suppressed". The flow diagram uses these too.
    protected = protect_tables({
        "01b_cohort_funnel": funnel,
        "01e_cohort_sensitivity": sensitivity,
        "01f_cohort_by_year": by_year,
        "01g_time_zero_source": time_zero_table,
    }, {"N": len(analysis_cohort)})
    return (protected,)


@app.cell
def _(flow_diagram_svg, funnel_rows, mo, protected):
    _shown = protected["01b_cohort_funnel"]   # same rows as funnel_rows, after complementary suppression
    _boxes = []
    for (_kind, _label, _n, _p), _enc, _pat in zip(funnel_rows, _shown["Encounters"], _shown["Patients"]):
        if _kind == "main":
            _lines = [f"n = {_enc}"] + ([f"patients: {_pat}"] if _p is not None else [])
            _boxes.append({"kind": "main", "title": _label, "lines": _lines})
        elif _boxes and _boxes[-1]["kind"] == "exclude":   # group consecutive exclusions
            _boxes[-1]["lines"].append(f"• {_label}: {_enc}")
        else:
            _boxes.append({"kind": "exclude", "title": "Excluded", "lines": [f"• {_label}: {_enc}"]})
    flow_svg = flow_diagram_svg(_boxes)
    mo.Html(flow_svg)
    return (flow_svg,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 01d / 01e / 01f · Code paths, sensitivity and arrivals per year
    """)
    return


@app.cell
def _(CODE_PATHS, CODE_PATH_LABELS, cand, final_ids, fmt_count, pd):
    _adult_ed = cand[cand["has_ed_arrival"]]
    _rows = []
    for _path, _versions in CODE_PATHS.items():
        for _version in _versions:
            _col = f"{_path}_{_version}"
            _rows.append({
                "Code path": CODE_PATH_LABELS[_path],
                "ICD version": _version,
                "Adult ED-arrival encounters with code (POA)": fmt_count(_adult_ed[_col].sum()),
                "In final primary cohort": fmt_count(_adult_ed.loc[_adult_ed.index.isin(final_ids["primary"]), _col].sum()),
                "In final expanded cohort": fmt_count(_adult_ed.loc[_adult_ed.index.isin(final_ids["expanded"]), _col].sum()),
            })
    code_paths = pd.DataFrame(_rows)
    code_paths
    return (code_paths,)


@app.cell
def _(cand, cfg, final_ids, fmt_count, pd):
    _desc = {
        "primary": "Primary (as configured)" + (" — synthetic stand-in" if cfg.is_synthetic else ""),
        "expanded": "Expanded: + VF/VFL or anoxic brain injury with IMV ≤24 h"
                    + (" (not applicable: synthetic stand-in)" if cfg.is_synthetic else ""),
        "primary_no_imv": "Primary without the IMV ≤24 h requirement",
        "primary_with_osh": "Primary including OSH transfers (time zero = hospital admission)",
    }
    sensitivity = pd.DataFrame([
        {"Cohort definition": _desc[k],
         "Encounters": fmt_count(len(ids)),
         "Patients": fmt_count(cand.loc[ids, "patient_id"].nunique())}
        for k, ids in final_ids.items()
    ])
    _ids = [i for i in final_ids["primary"] if not cand.loc[i, "vital_before_lookback"]]
    sensitivity.loc[len(sensitivity)] = {
        "Cohort definition": f"Primary, without encounters flagged for vital signs > {cfg.time_zero_vital_lookback_min} "
                             "min before ED arrival (01g)",
        "Encounters": fmt_count(len(_ids)), "Patients": fmt_count(cand.loc[_ids, "patient_id"].nunique())}
    sensitivity
    return (sensitivity,)


@app.cell
def _(analysis_cohort, fmt_count, pd):
    _g = analysis_cohort.groupby(["arrival_year", "era"], observed=True)
    by_year = pd.DataFrame({
        "Arrival year": [y for y, _ in _g.groups],
        "Practice era": [e for _, e in _g.groups],
        "Encounters": [fmt_count(len(i)) for i in _g.groups.values()],
    }).sort_values(["Arrival year", "Practice era"])
    by_year
    return (by_year,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **01g · How time zero was set** (analysis cohort): ED arrival timestamp vs first vital sign,
    how far time zero moved earlier, and encounters flagged because vital signs were charted
    more than the look-back before ED arrival (their time zero was not moved).
    """)
    return


@app.cell
def _(analysis_cohort, cfg, fmt_median_iqr, fmt_n_pct, pd):
    _c, _n = analysis_cohort, len(analysis_cohort)
    _moved = _c["time_zero_shift_min"].where(_c["time_zero_source"].eq("first vital sign before ED arrival"))
    _L = cfg.time_zero_vital_lookback_min
    _rows = [
        ("Rule", f"time_zero_rule = {cfg.time_zero_rule}; look-back {_L} min"),
        ("Time zero = ED arrival timestamp (ADT)", fmt_n_pct(_c["time_zero_source"].eq("ED arrival").sum(), _n)),
        ("Time zero = first vital sign, before the ED timestamp", fmt_n_pct(_moved.notna().sum(), _n)),
        ("  … moved up to 15 min earlier", fmt_n_pct(_moved.le(15).sum(), _n)),
        (f"  … moved 15–{_L} min earlier", fmt_n_pct(_moved.gt(15).sum(), _n)),
        ("  … minutes earlier, median [IQR]", fmt_median_iqr(_moved, 0)),
        ("Time zero = hospital admission (OSH transfer)",
         fmt_n_pct(_c["time_zero_source"].eq("hospital admission (OSH transfer)").sum(), _n)),
        (f"Flag: vital signs charted > {_L} min before the ED timestamp (time zero not moved)",
         fmt_n_pct(_c["vital_before_lookback"].sum(), _n)),
    ]
    time_zero_table = pd.DataFrame(_rows, columns=["Measure", "Encounters, n (%)"])
    time_zero_table
    return (time_zero_table,)


@app.cell
def _(CARDIAC_ARREST, analysis_cohort, cfg, datetime, pd):
    _lo, _hi = cfg.temp_c_bounds
    _span = analysis_cohort["time_zero_dttm"].dt.tz_convert(cfg.timezone)
    definition = pd.DataFrame([
        ("Data model", "CLIF 2.1 (mCIDE 2.1)"),
        ("Cohort mode", "SYNTHETIC post-arrest-like stand-in (NOT OHCA)" if cfg.is_synthetic
         else "OHCA by ICD codes present on admission"),
        ("Analysis cohort used by notebooks 02-10", cfg.analysis_cohort),
        ("Encounter", "hospitalization_id; hospitalizations sharing hospitalization_joined_id are one encounter"),
        ("Adult", "age_at_admission >= 18 (age > 119 treated as missing)"),
        ("Time zero", "first ADT location_category = 'ed' in_dttm (ED arrival at this site)"
         if cfg.time_zero_rule == "adt_ed" else
         "whichever is first: first ADT location_category = 'ed' in_dttm, or the first physiologic vital sign "
         "(heart_rate, sbp, dbp, map, spo2, respiratory_rate, temp_c) charted no more than "
         f"{cfg.time_zero_vital_lookback_min} min before it; earlier vital signs do not move time zero (flagged, 01g)"),
        ("Outside-hospital transfers", "included, time zero = hospital admission" if cfg.include_osh_transfers
         else "excluded (no ED arrival at this site)"),
        ("OHCA, primary", "ICD-10-CM " + ", ".join(CARDIAC_ARREST["ICD10CM"]) + "; ICD-9-CM "
         + ", ".join(CARDIAC_ARREST["ICD9CM"]) + "; poa_present = 1; dots ignored"),
        ("OHCA, expanded", "primary codes, or VF/VFL (I4901, I4902; 42741, 42742) or anoxic brain injury "
         "(G931; 3481) present on admission plus IMV within 24 h"),
        ("ICU", "ADT location_category = 'icu' within 24 h of time zero"),
        ("Invasive ventilation", "respiratory_support device_category = 'IMV' recorded before 24 h after time zero"
         + ("" if cfg.require_imv_primary else " (NOT required in this run)")),
        ("Synthetic stand-in", "ICU within 24 h; IMV within ±6 h of ICU arrival; gcs_total <= 8 within 6 h of ICU arrival"
         if cfg.is_synthetic else "not used"),
        ("One encounter per patient", "first qualifying encounter by time zero"),
        ("Temperature", "at least one vitals temp_c reading 0-72 h after time zero"),
        ("Plausible temperature range (notebook 03)", f"{_lo:g}-{_hi:g} C via clifpy outlier handling"),
        ("Fever", f"temperature {cfg.fever_op} {cfg.fever_threshold_c:g} C"),
        ("Study period (ED arrivals in cohort)", f"{_span.min():%Y-%m} to {_span.max():%Y-%m}"
         if _span.notna().any() else "no patients in the analysis cohort (see the message below)"),
        ("Run at", datetime.now().isoformat(timespec="seconds")),
    ], columns=["Setting", "Value"])
    definition
    return (definition,)


@app.cell
def _(
    analysis_cohort,
    cfg,
    code_paths,
    definition,
    flow_svg,
    mo,
    protected,
    update_manifest,
    write_svg,
    write_table,
):
    _written = [
        write_table(cfg, definition, "01a_cohort_definition"),
        *[write_table(cfg, _df, _name) for _name, _df in protected.items()],   # 01b, 01e, 01f, 01g
        write_svg(cfg, flow_svg, "01c_cohort_flow_diagram"),
        write_table(cfg, code_paths, "01d_ohca_code_paths"),
    ]
    update_manifest(cfg, "01_cohort", _written)
    assert len(analysis_cohort) > 0, (
        "The analysis cohort is empty. Check 01b (which step removed everyone), 00c (category values and diagnosis_code_format, poa_present) "
        "and 01d (code paths)."
    )
    mo.callout(mo.md(f"Analysis cohort: **{len(analysis_cohort):,} encounters**. "
                     f"Wrote {len(_written)} shared files."), kind="success")
    return


if __name__ == "__main__":
    app.run()
