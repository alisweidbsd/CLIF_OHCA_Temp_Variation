import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium", app_title="00 · Data checks")


@app.cell
def _():
    import marimo as mo
    import pandas as pd

    from utils.clif_io import (
        OPTIONAL_TABLES,
        REQUIRED_COLUMNS,
        canonical_values,
        category_counts,
        connect,
        describe_folder,
        is_tz_aware_type,
        mcide_permissible_values,
        read_table,
        resolve_columns,
        resolve_table_path,
        row_count,
        table_exists,
        table_schema,
    )
    from utils.codes import PARALYTICS, VASOPRESSORS
    from utils.config import load_config
    from utils.outputs import fmt_count, synthetic_banner, update_manifest, write_table, write_tables

    return (
        OPTIONAL_TABLES,
        PARALYTICS,
        REQUIRED_COLUMNS,
        VASOPRESSORS,
        canonical_values,
        category_counts,
        connect,
        describe_folder,
        fmt_count,
        is_tz_aware_type,
        load_config,
        mcide_permissible_values,
        mo,
        pd,
        read_table,
        resolve_columns,
        resolve_table_path,
        row_count,
        synthetic_banner,
        table_exists,
        table_schema,
        update_manifest,
        write_table,
        write_tables,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # 00 · Data checks — can this site's CLIF data run the study?

    **Purpose.** Before any cohort is built, confirm that every CLIF 2.1 table the study
    needs is present, has the required columns, stores timestamps with a time zone, and
    uses the mCIDE category values later notebooks filter on (`ed`, `icu`, `IMV`,
    `temp_c`, `Expired`, …).

    **Inputs.** The raw CLIF tables in `data_directory` (set in `config/config.json`).
    Nothing from other notebooks.

    **Outputs** (aggregate only, written to the shared output folder):

    | File | What it holds |
    |---|---|
    | `00a_file_check.csv` | each table → file found, row count, required columns missing |
    | `00b_date_time_check.csv` | each timestamp column → stored with or without a time zone, % filled |
    | `00c_mcide_category_check.csv` | category values found → allowed in CLIF 2.1? used by this study? |
    | `00d_data_date_span.csv` | first/last month of ED arrivals and hospitalizations per year |

    **What a site changes.** Nothing in this notebook — only `config/config.json`.

    **Privacy.** Only counts and category names are written; counts of 1–10 are suppressed.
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
    ## 00a · Tables and required columns
    A table marked *optional* only feeds a secondary output (e.g. labs for Table 1);
    the study still runs without it.
    """)
    return


@app.cell
def _(
    OPTIONAL_TABLES,
    REQUIRED_COLUMNS,
    cfg,
    con,
    fmt_count,
    pd,
    resolve_table_path,
    row_count,
    table_exists,
    table_schema,
):
    _rows = []
    blocking_problems = []
    for _table, _cols in REQUIRED_COLUMNS.items():
        _optional = _table in OPTIONAL_TABLES
        try:
            _path = resolve_table_path(cfg.data_directory, _table)
        except FileNotFoundError:
            _rows.append({
                "Table": _table, "File": "(not found)", "Rows": "—",
                "Required columns missing": "—",
                "Status": "optional: related output skipped" if _optional else "MISSING: study cannot run",
            })
            if not _optional:
                blocking_problems.append(f"table {_table} not found")
            continue
        _have = {name.lower() for name in table_schema(con, _path)}   # column names in any letter case
        _missing = [c for c in _cols if c.lower() not in _have]
        if _missing and not _optional:
            blocking_problems.append(f"{_table} missing {_missing}")
        _rows.append({
            "Table": _table,
            "File": _path.name,
            "Rows": fmt_count(row_count(cfg, _table, con)),
            "Required columns missing": ", ".join(_missing) or "none",
            "Status": "OK" if not _missing else ("optional: related output skipped" if _optional else "MISSING COLUMNS"),
        })

    # hospitalization_joined_id is optional in CLIF 2.1; when present, notebook 01
    # uses it to link an ED encounter to the inpatient stay that follows it.
    has_joined_id = table_exists(cfg, "hospitalization") and "hospitalization_joined_id" in {
        name.lower() for name in table_schema(con, resolve_table_path(cfg.data_directory, "hospitalization"))}
    file_check = pd.DataFrame(_rows)
    file_check
    return blocking_problems, file_check, has_joined_id


@app.cell
def _(blocking_problems, cfg, describe_folder):
    # Stop here, before any table is read, if a required table or column is missing.
    # The message lists file/folder NAMES in data_directory (never their contents).
    if blocking_problems:
        raise FileNotFoundError(
            "Required CLIF tables/columns missing: " + "; ".join(blocking_problems) + ".\n"
            + describe_folder(cfg.data_directory) + "\n"
            "data_directory in config/config.json must be the folder that directly holds the "
            "clif_<table>.parquet files (e.g. clif_hospitalization.parquet). Fix it and re-run this notebook."
        )
    tables_ok = True
    return (tables_ok,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 00b · Timestamps
    CLIF 2.1 stores every `*_dttm` column in UTC with the zone attached. A column stored
    *without* a zone is read as site-local time (config `timezone`) and converted to UTC —
    the same convention clifpy uses — but the site should confirm that is correct. A
    `*_dttm` column stored as a **DATE** has no time of day; it is read as local midnight,
    so any hour-level timing that uses it (e.g. hours to discharge) is only approximate.
    """)
    return


@app.cell
def _(
    REQUIRED_COLUMNS,
    cfg,
    con,
    fmt_count,
    is_tz_aware_type,
    pd,
    resolve_table_path,
    table_exists,
    table_schema,
    tables_ok,
):
    _rows = []
    for _table in REQUIRED_COLUMNS:
        if not table_exists(cfg, _table):
            continue
        _path = resolve_table_path(cfg.data_directory, _table)
        for _col, _dtype in table_schema(con, _path).items():
            if not (_col.endswith("_dttm") or _dtype.startswith("TIMESTAMP")):
                continue
            _filled, _total = con.execute(
                f'SELECT count("{_col}"), count(*) FROM read_parquet(?)', [str(_path)]
            ).fetchone()
            if is_tz_aware_type(_dtype):
                _how = "with time zone (UTC): OK"
            elif _dtype.startswith("TIMESTAMP"):
                _how = "no time zone: read as site-local time"
            elif _dtype == "DATE":
                _how = "DATE only, no time of day: read as local midnight (hour-level timing approximate)"
            else:
                _how = f"NOT a timestamp ({_dtype}): fix in ETL"
            _rows.append({
                "Table": _table,
                "Column": _col,
                "Stored type": _dtype,
                "Read as": _how,
                "Non-empty values": fmt_count(_filled),
                "% filled": f"{100 * _filled / _total:.1f}%" if _total else "—",
            })
    date_time_check = pd.DataFrame(_rows)
    date_time_check
    return (date_time_check,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 00c · mCIDE category values
    Allowed values come from clifpy's packaged CLIF 2.1 schema. Rows marked
    **NOT FOUND** are values a later notebook filters on but which do not occur at this
    site — the related output will be empty, so check the site's mapping first.
    A value in another letter case than CLIF 2.1 (e.g. `imv`, `expired`, `icd10cm`) is read as
    the CLIF 2.1 spelling by every notebook (`utils/clif_io.py`); the table shows what it is read as.
    """)
    return


@app.cell
def _(
    PARALYTICS,
    VASOPRESSORS,
    canonical_values,
    category_counts,
    cfg,
    con,
    fmt_count,
    mcide_permissible_values,
    pd,
    resolve_columns,
    resolve_table_path,
    table_exists,
    table_schema,
    tables_ok,
):
    # (table, column, values this study filters on)
    _checks = [
        ("adt", "location_category", ["ed", "icu"]),
        ("hospitalization", "admission_type_category", ["ed", "osh"]),
        ("hospitalization", "discharge_category",
         ["Expired", "Hospice", "Home", "Acute Inpatient Rehab Facility"]),
        # temperature; time zero (first vital sign); MAP for Table 1 (06, from sbp / dbp if map is missing)
        ("vitals", "vital_category", ["temp_c", "heart_rate", "sbp", "dbp", "map", "spo2", "respiratory_rate"]),
        ("respiratory_support", "device_category", ["IMV"]),
        ("patient_assessments", "assessment_category", ["gcs_total", "RASS"]),
        ("medication_admin_continuous", "med_category", PARALYTICS + VASOPRESSORS),
        ("medication_admin_continuous", "mar_action_group", ["administered"]),
        ("labs", "lab_category", ["lactate", "ph_arterial", "creatinine", "potassium", "glucose_serum"]),  # 06
        ("hospital_diagnosis", "diagnosis_code_format", ["ICD10CM", "ICD9CM"]),
        ("patient_procedures", "procedure_code_format", ["ICD10PCS"]),
    ]
    _rows = []
    for _table, _col, _used in _checks:
        if not table_exists(cfg, _table):
            continue
        _path = resolve_table_path(cfg.data_directory, _table)
        _schema = table_schema(con, _path)
        _src = resolve_columns(_schema, [_col]).get(_col)   # the column's name in the file (any letter case)
        if _src is None:   # 00a reports the missing column
            continue
        _allowed = mcide_permissible_values(_table, _col)
        _allowed_lower = {a.lower() for a in _allowed or []}
        # Values every notebook reads in the CLIF 2.1 spelling instead (e.g. 'imv' -> 'IMV').
        _read_as = canonical_values(con, _path, _table, _col, _src) if _schema[_src].startswith("VARCHAR") else {}
        _found = category_counts(cfg, _table, _src, con)
        for _value, _n in zip(_found["value"], _found["n_rows"]):
            if _allowed is None:
                _status = "no CLIF list"
            elif _value in _allowed:
                _status = "yes"
            elif _value in _read_as:
                _status = f"case differs from CLIF 2.1 (read as {_read_as[_value]})"
            elif str(_value).lower() in _allowed_lower:
                _status = "case differs from CLIF 2.1"
            else:
                _status = "NOT in CLIF 2.1 list"
            _rows.append({"Table": _table, "Column": _col, "Value": _value,
                          "Rows": fmt_count(_n), "Allowed in CLIF 2.1": _status,
                          "Used by this study": "yes" if _read_as.get(_value, _value) in _used else ""})
        _found_lower = {str(v).lower() for v in _found["value"]}
        for _value in _used:
            if _value.lower() not in _found_lower:
                _rows.append({"Table": _table, "Column": _col, "Value": _value, "Rows": "0",
                              "Allowed in CLIF 2.1": "", "Used by this study": "NOT FOUND"})
    mcide_check = pd.DataFrame(_rows)
    mcide_check
    return (mcide_check,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 00d · Data date span
    The first and last ED-arrival months define the x-axis of the secular-trend
    notebook (10). Months, not exact dates, are reported.
    """)
    return


@app.cell
def _(cfg, con, fmt_count, pd, read_table, tables_ok):
    _ed = read_table(cfg, "adt", ["in_dttm"], where="location_category = 'ed'", con=con)
    _ed_local = _ed["in_dttm"].dt.tz_convert(cfg.timezone)
    # False = no adt row is an ED arrival with a time. There is then no month to format (a missing date
    # raises "NaTType does not support strftime"); the last cell stops with the reason instead.
    has_ed_arrivals = bool(_ed_local.notna().any())

    def _month(t):
        return t.strftime("%Y-%m") if has_ed_arrivals else "none found"

    _hosp = read_table(cfg, "hospitalization", ["admission_dttm"], con=con)
    _years = _hosp["admission_dttm"].dt.tz_convert(cfg.timezone).dt.year.value_counts().sort_index()
    data_date_span = pd.DataFrame(
        [{"Measure": "First ED arrival (month, site time)", "Value": _month(_ed_local.min())},
         {"Measure": "Last ED arrival (month, site time)", "Value": _month(_ed_local.max())}]
        + [{"Measure": f"Hospitalizations admitted in {int(y)}", "Value": fmt_count(n)} for y, n in _years.items()]
    )
    data_date_span
    return data_date_span, has_ed_arrivals


@app.cell
def _(
    blocking_problems,
    cfg,
    data_date_span,
    date_time_check,
    file_check,
    has_ed_arrivals,
    has_joined_id,
    mcide_check,
    mo,
    update_manifest,
    write_tables,
):
    # write_tables also hides cells that would reveal a count of 1-10 by subtraction (complementary
    # suppression, utils/disclosure_specs.py) - here: hospitalization categories vs the table's rows.
    _written = write_tables(cfg, {
        "00a_file_check": file_check,
        "00b_date_time_check": date_time_check,
        "00c_mcide_category_check": mcide_check,
        "00d_data_date_span": data_date_span,
    })
    update_manifest(cfg, "00_data_checks", _written)

    # Stop the pipeline here (run_all.py) if a required table/column is missing.
    assert not blocking_problems, f"Data check failed: {blocking_problems}"
    # ... or if there is no ED arrival, because time zero cannot be set (00a-00d are already written).
    assert has_ed_arrivals, (
        "No ED arrivals found: no adt row has location_category = 'ed' with an in_dttm, and time zero is ED "
        "arrival. The adt rows of 00c list the location_category values this site uses."
    )
    mo.callout(
        mo.md(
            f"All required tables and columns found. `hospitalization_joined_id` "
            f"{'is' if has_joined_id else 'is NOT'} present. Wrote {len(_written)} files to "
            f"`{cfg.final_dir.relative_to(cfg.final_dir.parents[1])}`."
        ),
        kind="success",
    )
    return


if __name__ == "__main__":
    app.run()
