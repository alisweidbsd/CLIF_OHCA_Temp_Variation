import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium", app_title="05 · Outcomes")


@app.cell
def _():
    import marimo as mo
    import numpy as np
    import pandas as pd

    from utils.clif_io import (
        category_counts,
        connect,
        load_analysis_cohort,
        read_intermediate,
        read_table,
        table_sql,
        write_intermediate,
    )
    from utils.config import load_config
    from utils.death_time import death_times, is_date_only
    from utils.outputs import (
        fmt_count,
        fmt_median_iqr,
        fmt_n_pct,
        synthetic_banner,
        update_manifest,
        write_table,
        write_tables,
    )
    return (
        category_counts,
        connect,
        death_times,
        fmt_count,
        fmt_median_iqr,
        fmt_n_pct,
        is_date_only,
        load_analysis_cohort,
        load_config,
        mo,
        np,
        pd,
        read_intermediate,
        read_table,
        synthetic_banner,
        table_sql,
        update_manifest,
        write_intermediate,
        write_table,
        write_tables,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # 05 · Outcomes — definitions, rates and how well deaths are captured

    | Outcome | Role | Definition |
    |---|---|---|
    | In-hospital death | **primary** | `discharge_category = Expired`, or `death_dttm` from 24 h before ED arrival (allows for clock differences between systems) to discharge + 1 day |
    | *Time of death* | (for 04b, 08) | `death_dttm` if it is a real clock time; if it is a date only (00:00:00 site time) or missing, `discharge_dttm` (for Expired patients the documented time of death). Deaths after the stay use `death_dttm`. See `utils/death_time.py` and 05c. |
    | 30-day death | secondary | any recorded death within 30 days of ED arrival |
    | Overall death | secondary | any recorded death, through the end of the data |
    | Death or hospice | secondary | in-hospital death or discharge to hospice (often withdrawal of care) |
    | Hospice | descriptive | `discharge_category = Hospice` |
    | Favorable discharge | secondary | discharged Home or to Acute Inpatient Rehab (proxy for function; CLIF 2.1 has no mRS / CPC) |
    | Hospital / ICU length of stay | secondary | days from ED arrival to discharge; days in ICU locations |
    | GCS improvement | secondary | see notebook 09 |

    **Read 05c before trusting 30-day or overall death.** Deaths after discharge are only
    in CLIF if the site links an external death source; 05c shows how many deaths fall
    after the hospital stay.

    **Inputs.** `cohort.parquet` (01); raw `patient`, `hospitalization`, `adt`, `patient_assessments`.

    **Outputs.**

    | File | What it holds |
    |---|---|
    | `05a_outcomes_summary.csv` | each outcome: definition and n (%) |
    | `05b_discharge_disposition.csv` | every discharge category, including Hospice |
    | `05c_death_record_coverage_check.csv` | deaths inside vs after the hospital stay (whole data set and cohort) |
    | `05d_functional_outcome_availability.csv` | any mRS / CPC-like assessment found (expected: none) |
    | *(local only)* `outcomes.parquet` | per-patient outcomes for notebooks 06–10 |

    **What a site changes.** Nothing — only `config/config.json`.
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
def _(cfg, cohort, con, death_times, np, read_intermediate, read_table):
    c = cohort.set_index("encounter_id")
    _disp = c["discharge_category"].astype("string").str.strip().str.lower()

    outcomes = c[["discharge_h"]].copy()
    outcomes["discharge_missing"] = _disp.isna() | _disp.isin(["missing", "unknown", ""])
    # In-hospital death: Expired disposition, or a death time inside the stay (+1 day for late charting).
    # Time of death (utils/death_time.py): death_dttm only when it is a real clock time; a date-only
    # death_dttm (00:00 site time) is replaced by discharge_dttm, the documented time for Expired patients.
    _dt = death_times(c, cfg.timezone)
    outcomes["in_hosp_death"] = _dt["in_hosp_death"]
    outcomes["in_hosp_death_h"] = _dt["in_hosp_death_h"]
    outcomes["death_time_source"] = _dt["death_time_source"]
    # Any recorded death (in hospital or later, if the site links death records).
    outcomes["death_any_h"] = _dt["death_any_h"]
    outcomes["death_any"] = outcomes["death_any_h"].notna()
    outcomes["death_30d"] = outcomes["death_any_h"].le(30 * 24)
    outcomes["hospice"] = _disp.eq("hospice")
    outcomes["death_or_hospice"] = outcomes["in_hosp_death"] | outcomes["hospice"]
    outcomes["death_or_hospice_h"] = np.where(
        outcomes["in_hosp_death"], outcomes["in_hosp_death_h"],
        np.where(outcomes["hospice"], c["discharge_h"], np.nan))
    outcomes["favorable_discharge"] = _disp.isin(["home", "acute inpatient rehab facility"])
    outcomes["hosp_los_days"] = c["discharge_h"] / 24

    # ICU length of stay: total time in ICU locations across the linked hospitalizations.
    _map = read_intermediate(cfg, "encounter_map")
    _icu = read_table(cfg, "adt", ["hospitalization_id", "in_dttm", "out_dttm"],
                      where="location_category = 'icu'",
                      hospitalization_ids=_map["hospitalization_id"], con=con).merge(_map)
    _icu = _icu[_icu["encounter_id"].isin(c.index)]
    _icu_h = ((_icu["out_dttm"] - _icu["in_dttm"]).dt.total_seconds() / 3600).clip(lower=0)
    outcomes["icu_los_days"] = (_icu_h.groupby(_icu["encounter_id"]).sum() / 24).reindex(outcomes.index)
    outcomes = outcomes.reset_index()
    return (outcomes,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 05a · Outcome rates
    """)
    return


@app.cell
def _(fmt_count, fmt_median_iqr, fmt_n_pct, outcomes, pd):
    _n = len(outcomes)
    _alive = outcomes[~outcomes["in_hosp_death"]]
    _rows = [
        ("In-hospital death (PRIMARY)", "Expired, or death_dttm from 24 h before ED arrival to discharge + 1 day",
         fmt_n_pct(outcomes["in_hosp_death"].sum(), _n), fmt_count(_n)),
        ("30-day death", "any recorded death ≤ 30 days after ED arrival (see 05c)",
         fmt_n_pct(outcomes["death_30d"].sum(), _n), fmt_count(_n)),
        ("Overall death", "any recorded death through the end of the data (see 05c)",
         fmt_n_pct(outcomes["death_any"].sum(), _n), fmt_count(_n)),
        ("Death or hospice", "in-hospital death or discharge to hospice",
         fmt_n_pct(outcomes["death_or_hospice"].sum(), _n), fmt_count(_n)),
        ("Hospice", "discharge_category = Hospice",
         fmt_n_pct(outcomes["hospice"].sum(), _n), fmt_count(_n)),
        ("Favorable discharge, all patients", "Home or Acute Inpatient Rehab",
         fmt_n_pct(outcomes["favorable_discharge"].sum(), _n), fmt_count(_n)),
        ("Favorable discharge, survivors", "Home or Acute Inpatient Rehab, among those alive at discharge",
         fmt_n_pct(_alive["favorable_discharge"].sum(), len(_alive)), fmt_count(len(_alive))),
        ("Discharge category missing", "missing / 'Missing' / unknown",
         fmt_n_pct(outcomes["discharge_missing"].sum(), _n), fmt_count(_n)),
        ("Hospital length of stay (days), median [IQR]", "ED arrival to discharge",
         fmt_median_iqr(outcomes["hosp_los_days"]), fmt_count(_n)),
        ("ICU length of stay (days), median [IQR]", "sum of time in ICU locations",
         fmt_median_iqr(outcomes["icu_los_days"]), fmt_count(outcomes["icu_los_days"].notna().sum())),
    ]
    outcome_summary = pd.DataFrame(_rows, columns=["Outcome", "Definition", "Value", "Denominator"])
    outcome_summary
    return (outcome_summary,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 05b · Discharge disposition
    """)
    return


@app.cell
def _(cohort, fmt_n_pct, pd):
    _counts = cohort["discharge_category"].fillna("(missing)").value_counts()
    disposition = pd.DataFrame({
        "Discharge category": _counts.index,
        "n (%)": [fmt_n_pct(n, len(cohort)) for n in _counts],
    })
    disposition
    return (disposition,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 05c · Death record coverage
    If almost every recorded death falls inside a hospital stay, the site probably does
    not link outside death records, and 30-day / overall death will undercount deaths
    after discharge.
    """)
    return


@app.cell
def _(cfg, cohort, con, fmt_count, fmt_n_pct, is_date_only, outcomes, pd, table_sql):
    # Whole data set: every patient with a death_dttm, compared with all their stays.
    # table_sql gives text IDs and UTC timestamps, as everywhere else in the study.
    _p = table_sql(cfg, "patient", ["patient_id", "death_dttm"], con)
    _h = table_sql(cfg, "hospitalization",
                   ["patient_id", "admission_dttm", "discharge_dttm", "discharge_category"], con)
    _whole = con.execute(f"""
        WITH d AS (SELECT patient_id AS pid, death_dttm FROM {_p} WHERE death_dttm IS NOT NULL),
             h AS (SELECT patient_id AS pid, admission_dttm, discharge_dttm, discharge_category FROM {_h})
        SELECT
          (SELECT count(*) FROM d) AS deaths,
          (SELECT count(DISTINCT d.pid) FROM d JOIN h ON d.pid = h.pid
             AND d.death_dttm BETWEEN h.admission_dttm AND h.discharge_dttm + INTERVAL 1 DAY) AS inside,
          (SELECT count(DISTINCT pid) FROM h WHERE lower(discharge_category) = 'expired') AS expired_pts,
          (SELECT count(DISTINCT h.pid) FROM h JOIN d ON d.pid = h.pid WHERE lower(h.discharge_category) = 'expired') AS expired_with_dttm
    """).fetchone()
    _deaths, _inside, _exp, _exp_dttm = _whole

    _c = cohort.set_index("encounter_id")
    _dh = ((_c["death_dttm"] - _c["time_zero_dttm"]).dt.total_seconds() / 3600)
    _after = _dh.gt(_c["discharge_h"] + 24)
    _expired = outcomes.set_index("encounter_id")["in_hosp_death"]
    death_coverage = pd.DataFrame([
        ("Whole data set (all patients)", "Patients with a death_dttm recorded", fmt_count(_deaths)),
        ("Whole data set (all patients)", "  … death inside a hospital stay (admission → discharge + 1 day)", fmt_n_pct(_inside, _deaths)),
        ("Whole data set (all patients)", "  … death outside every stay (out-of-hospital death captured)", fmt_n_pct(_deaths - _inside, _deaths)),
        ("Whole data set (all patients)", "Patients with an Expired discharge", fmt_count(_exp)),
        ("Whole data set (all patients)", "  … of whom death_dttm is recorded", fmt_n_pct(_exp_dttm, _exp)),
        ("Analysis cohort", "Encounters", fmt_count(len(_c))),
        ("Analysis cohort", "  … death_dttm recorded", fmt_n_pct(_c["death_dttm"].notna().sum(), len(_c))),
        ("Analysis cohort", "  … death after discharge (captured post-discharge death)", fmt_n_pct(_after.sum(), len(_c))),
        ("Analysis cohort", "  … in-hospital death without a death_dttm", fmt_n_pct((_expired & _c["death_dttm"].isna()).sum(), len(_c))),
        ("Analysis cohort", "  … death_dttm is a date only (00:00:00 site time)",
         fmt_n_pct(is_date_only(_c["death_dttm"], cfg.timezone).sum(), len(_c))),
        ("Analysis cohort", "  … in-hospital death timed by discharge_dttm (death_dttm missing or a date only)",
         fmt_n_pct(outcomes["death_time_source"].eq("discharge_dttm").sum(), len(_c))),
    ], columns=["Population", "Check", "N / n (%)"])
    death_coverage
    return (death_coverage,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 05d · Is a functional outcome scale (mRS, CPC, GOS) available?
    """)
    return


@app.cell
def _(category_counts, cfg, con, fmt_count, pd):
    _cats = category_counts(cfg, "patient_assessments", "assessment_category", con)
    _pattern = r"rankin|\bmrs\b|cpc|cerebral.?perf|glasgow.?outcome|\bgos"
    _hits = _cats[_cats["value"].astype(str).str.contains(_pattern, case=False, regex=True)]
    if len(_hits):
        functional_availability = pd.DataFrame({
            "Assessment category": _hits["value"], "Rows": [fmt_count(n) for n in _hits["n_rows"]],
        })
    else:
        functional_availability = pd.DataFrame({
            "Assessment category": ["none found (searched for mRS / Rankin / CPC / GOS)"],
            "Rows": ["0"],
        })
    functional_availability
    return (functional_availability,)


@app.cell
def _(
    cfg,
    death_coverage,
    disposition,
    functional_availability,
    mo,
    outcome_summary,
    outcomes,
    update_manifest,
    write_intermediate,
    write_tables,
):
    write_intermediate(cfg, outcomes, "outcomes")
    # write_tables also hides cells that would reveal a count of 1-10 by subtraction (complementary
    # suppression, utils/disclosure_specs.py), e.g. in-hospital deaths (05a) minus Expired (05b).
    _written = write_tables(cfg, {
        "05a_outcomes_summary": outcome_summary,
        "05b_discharge_disposition": disposition,
        "05c_death_record_coverage_check": death_coverage,
        "05d_functional_outcome_availability": functional_availability,
    }, {"N": len(outcomes)})
    update_manifest(cfg, "05_outcomes", _written)
    mo.callout(mo.md(f"Wrote {len(_written)} shared files plus `outcomes.parquet` (local)."), kind="success")
    return


if __name__ == "__main__":
    app.run()
