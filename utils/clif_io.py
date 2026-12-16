"""Reading CLIF 2.1 parquet tables and passing files between notebooks.

Why DuckDB instead of loading whole tables: the vitals table can hold tens of
millions of rows. DuckDB reads only the columns and rows a notebook asks for
(e.g. temperature rows for the cohort), so memory stays small at every site.

Conventions enforced here (CLIF 2.1 rules):
  * ID columns are always text (VARCHAR), even if a site stored them as numbers.
  * Timestamps come back timezone-aware in UTC. A timestamp column stored
    without a zone is interpreted as site-local time (config "timezone") and
    converted to UTC - the same convention clifpy uses. A *_dttm column stored
    as a DATE (no time of day) is read as local midnight. Notebook 00b reports
    both so the site can check its ETL.
"""

from __future__ import annotations

import contextlib
import io
import logging
import re
from pathlib import Path

import clifpy
import duckdb
import pandas as pd
import yaml

from utils.config import StudyConfig

ID_COLUMNS = ("patient_id", "hospitalization_id", "hospitalization_joined_id")

# Every CLIF table this study reads, and the columns it needs from each.
REQUIRED_COLUMNS = {
    "patient": ["patient_id", "sex_category", "race_category", "ethnicity_category", "death_dttm"],
    "hospitalization": [
        "patient_id", "hospitalization_id", "admission_dttm", "discharge_dttm",
        "age_at_admission", "admission_type_category", "discharge_category",
    ],
    "adt": ["hospitalization_id", "in_dttm", "out_dttm", "location_category"],
    "vitals": ["hospitalization_id", "recorded_dttm", "vital_category", "vital_value"],
    "hospital_diagnosis": ["hospitalization_id", "diagnosis_code", "diagnosis_code_format", "poa_present"],
    "respiratory_support": ["hospitalization_id", "recorded_dttm", "device_category"],
    "patient_assessments": ["hospitalization_id", "recorded_dttm", "assessment_category", "numerical_value"],
    "medication_admin_continuous": [
        "hospitalization_id", "admin_dttm", "med_category", "med_dose", "mar_action_group",
    ],
    "labs": ["hospitalization_id", "lab_collect_dttm", "lab_category", "lab_value_numeric"],
    "patient_procedures": ["hospitalization_id", "procedure_code", "procedure_code_format"],
    "key_icu_orders": ["hospitalization_id", "order_dttm", "order_category", "order_status_name"],
    "crrt_therapy": ["hospitalization_id", "recorded_dttm"],
    "ecmo_mcs": ["hospitalization_id", "recorded_dttm"],
}
# Tables the study can run without (their notebooks report "not available").
OPTIONAL_TABLES = ("labs", "patient_procedures", "key_icu_orders", "crrt_therapy", "ecmo_mcs")


def connect() -> duckdb.DuckDBPyConnection:
    con = duckdb.connect()
    # Return timestamps in UTC regardless of the computer's local zone.
    con.execute("SET TimeZone = 'UTC'")
    return con


DATA_SUFFIXES = {".parquet", ".pq", ".csv", ".gz", ".feather", ".arrow"}


def describe_folder(data_directory: Path | str) -> str:
    """File and subfolder NAMES (never contents) in data_directory, to diagnose a naming mismatch."""
    entries = sorted(Path(data_directory).iterdir(), key=lambda e: e.name.lower())
    files = [e.name for e in entries if e.is_file() and e.suffix.lower() in DATA_SUFFIXES]
    folders = [e.name + "/" for e in entries if e.is_dir() and not e.name.startswith(".")]

    def show(names):
        if not names:
            return "none"
        return ", ".join(names[:25]) + (f" … (+{len(names) - 25} more)" if len(names) > 25 else "")

    return f"Data files directly in {data_directory}: {show(files)}. Subfolders: {show(folders)}."


def resolve_table_path(data_directory: Path | str, table: str) -> Path:
    """Find the parquet file for one CLIF table.

    Accepts the standard name clif_<table>.parquet and the CLIF synthetic
    release names clif_<table>_2.1_beta.parquet / clif_<table>_2.1_concept.parquet
    (any letter case). The pattern is anchored so 'patient' never matches
    'patient_assessments'.
    """
    pattern = re.compile(rf"^clif_{re.escape(table)}(_2\.1_(beta|concept))?\.parquet$", re.IGNORECASE)
    matches = sorted(p for p in Path(data_directory).iterdir() if pattern.match(p.name))
    if not matches:
        raise FileNotFoundError(
            f"No file for CLIF table '{table}': expected clif_{table}.parquet directly inside "
            f"data_directory. {describe_folder(data_directory)}"
        )
    if len(matches) > 1:
        names = ", ".join(p.name for p in matches)
        raise ValueError(f"More than one file matches CLIF table '{table}': {names}")
    return matches[0]


def table_exists(cfg: StudyConfig, table: str) -> bool:
    try:
        resolve_table_path(cfg.data_directory, table)
        return True
    except FileNotFoundError:
        return False


def table_schema(con: duckdb.DuckDBPyConnection, path: Path) -> dict[str, str]:
    rows = con.execute("DESCRIBE SELECT * FROM read_parquet(?)", [str(path)]).fetchall()
    return {name: dtype for name, dtype, *_ in rows}


def is_tz_aware_type(dtype: str) -> bool:
    """DuckDB type names for timestamps stored WITH a zone: 'TIMESTAMP WITH TIME ZONE',
    'TIMESTAMPTZ', and nanosecond 'TIMESTAMPTZ_NS'."""
    return "TIME ZONE" in dtype or dtype.startswith("TIMESTAMPTZ")


def _select_expr(col: str, dtype: str, site_tz: str) -> str:
    q = f'"{col}"'
    if col in ID_COLUMNS:
        return f"CAST({q} AS VARCHAR) AS {q}"
    if is_tz_aware_type(dtype):
        # Already UTC. The cast matters for TIMESTAMPTZ_NS (nanosecond), which DuckDB
        # would otherwise hand to pandas without its time zone.
        return f"CAST({q} AS TIMESTAMPTZ) AS {q}"
    if dtype.startswith("TIMESTAMP"):  # stored without a zone (TIMESTAMP, TIMESTAMP_NS, ...)
        return f"timezone('{site_tz}', CAST({q} AS TIMESTAMP)) AS {q}"
    if dtype == "DATE" and col.endswith("_dttm"):  # date only -> local midnight (CLIF date-only rule)
        return f"timezone('{site_tz}', CAST({q} AS TIMESTAMP)) AS {q}"
    return q


def _check_datetimes(df: pd.DataFrame, table: str, schema: dict[str, str]) -> pd.DataFrame:
    """Every *_dttm column must now be a UTC timestamp; fail with a clear message if not."""
    for col in df.columns:
        if not col.endswith("_dttm") or isinstance(df[col].dtype, pd.DatetimeTZDtype):
            continue
        if df[col].isna().all():  # optional column the site does not fill
            df[col] = pd.to_datetime(df[col], utc=True)
            continue
        raise TypeError(
            f"CLIF table '{table}' column '{col}' is stored as {schema.get(col, 'unknown')}, not a "
            "timestamp. CLIF 2.1 expects *_dttm columns as timestamps (UTC). Check notebook 00b and the "
            "site's ETL for this column."
        )
    return df


def read_table(
    cfg: StudyConfig,
    table: str,
    columns: list[str] | None = None,
    optional_columns: list[str] = (),
    where: str | None = None,
    hospitalization_ids: pd.Series | list | None = None,
    con: duckdb.DuckDBPyConnection | None = None,
) -> pd.DataFrame:
    """Read selected columns/rows of a CLIF table into pandas.

    columns:            must exist; a missing one raises with the table name.
    optional_columns:   returned as NULL if the site does not have them.
    where:              SQL filter on the raw columns, e.g. "vital_category = 'temp_c'".
    hospitalization_ids: keep only these encounters (compared as text).
    """
    con = con or connect()
    path = resolve_table_path(cfg.data_directory, table)
    schema = table_schema(con, path)
    columns = list(columns or schema)
    missing = [c for c in columns if c not in schema]
    if missing:
        raise KeyError(f"CLIF table '{table}' ({path.name}) is missing required columns: {missing}")

    exprs = [_select_expr(c, schema[c], cfg.timezone) for c in columns]
    exprs += [
        _select_expr(c, schema[c], cfg.timezone) if c in schema else f'NULL AS "{c}"'
        for c in optional_columns
    ]
    filters = [f"({where})"] if where else []
    if hospitalization_ids is not None:
        ids = pd.DataFrame({"hospitalization_id": pd.Series(hospitalization_ids, dtype=str).unique()})
        con.register("_ids", ids)
        filters.append('CAST("hospitalization_id" AS VARCHAR) IN (SELECT hospitalization_id FROM _ids)')
    sql = f"SELECT {', '.join(exprs)} FROM read_parquet(?)"
    if filters:
        sql += " WHERE " + " AND ".join(filters)
    df = con.execute(sql, [str(path)]).df()
    for c in ID_COLUMNS:
        if c in df.columns:
            df[c] = df[c].astype("string")
    return _check_datetimes(df, table, schema)


def table_sql(
    cfg: StudyConfig, table: str, columns: list[str], con: duckdb.DuckDBPyConnection | None = None
) -> str:
    """A SQL subquery over one CLIF table with the same clean-up as read_table (text IDs,
    every timestamp as UTC TIMESTAMPTZ), for aggregate queries that run inside DuckDB.
    Use it instead of a bare read_parquet(): e.g. TIMESTAMPTZ_NS columns cannot take
    `+ INTERVAL 1 DAY` until they are cast."""
    con = con or connect()
    path = resolve_table_path(cfg.data_directory, table)
    schema = table_schema(con, path)
    missing = [c for c in columns if c not in schema]
    if missing:
        raise KeyError(f"CLIF table '{table}' ({path.name}) is missing required columns: {missing}")
    exprs = ", ".join(_select_expr(c, schema[c], cfg.timezone) for c in columns)
    quoted = str(path).replace("'", "''")
    return f"(SELECT {exprs} FROM read_parquet('{quoted}'))"


def row_count(cfg: StudyConfig, table: str, con: duckdb.DuckDBPyConnection | None = None) -> int:
    con = con or connect()
    path = resolve_table_path(cfg.data_directory, table)
    return con.execute("SELECT count(*) FROM read_parquet(?)", [str(path)]).fetchone()[0]


def category_counts(
    cfg: StudyConfig, table: str, column: str, con: duckdb.DuckDBPyConnection | None = None
) -> pd.DataFrame:
    """Rows per distinct value of a category column (aggregated inside DuckDB)."""
    con = con or connect()
    path = resolve_table_path(cfg.data_directory, table)
    return con.execute(
        f'SELECT "{column}" AS value, count(*) AS n_rows FROM read_parquet(?) GROUP BY 1 ORDER BY 2 DESC, 1',
        [str(path)],
    ).df()


def mcide_permissible_values(table: str, column: str) -> list[str] | None:
    """Allowed CLIF 2.1 values for a column, from clifpy's packaged 2.1 schema."""
    path = Path(clifpy.__file__).parent / "schemas" / "2.1" / f"{table}_schema.yaml"
    schema = yaml.safe_load(path.read_text(encoding="utf-8"))
    for col in schema["columns"]:
        if col["name"] == column:
            return col.get("permissible_values")
    return None


# ---------------------------------------------------------------------------
# Files passed between notebooks (patient-level; stay in the intermediate folder)
# ---------------------------------------------------------------------------

def write_intermediate(cfg: StudyConfig, df: pd.DataFrame, name: str) -> Path:
    path = cfg.intermediate_dir / f"{name}.parquet"
    df.to_parquet(path, index=False)
    return path


# Which notebook writes each patient-level file (for clearer "run this first" errors).
PRODUCED_BY = {
    "cohort": "01_cohort.py",
    "encounter_map": "01_cohort.py",
    "temps_clean": "03_temperature_qc.py",
    "temp_features": "04_temperature_features.py",
    "temp_hourly": "04_temperature_features.py",
    "outcomes": "05_outcomes.py",
    "baseline": "06_table1_baseline.py",
}


def read_intermediate(cfg: StudyConfig, name: str) -> pd.DataFrame:
    path = cfg.intermediate_dir / f"{name}.parquet"
    if not path.exists():
        raise FileNotFoundError(
            f"{path.name} not found in {cfg.intermediate_dir}. It is created by notebook "
            f"code/{PRODUCED_BY.get(name, '(an earlier notebook)')} - run that notebook (and the ones "
            "before it) first, or run everything in order with `uv run python run_all.py`."
        )
    return pd.read_parquet(path)


def load_analysis_cohort(cfg: StudyConfig) -> pd.DataFrame:
    """Cohort rows for the analysis cohort chosen in config (primary or expanded)."""
    cohort = read_intermediate(cfg, "cohort")
    return cohort[cohort[f"cohort_{cfg.analysis_cohort}"]].reset_index(drop=True)


def load_events(
    cfg: StudyConfig,
    table: str,
    cohort: pd.DataFrame,
    time_col: str,
    columns: list[str],
    where: str | None = None,
    start_h: float = 0,
    end_h: float = 72,
    con: duckdb.DuckDBPyConnection | None = None,
) -> pd.DataFrame:
    """Rows of a time-stamped CLIF table for the cohort, with hours since time zero.

    Rows from every hospitalization linked to a cohort encounter are included
    (see encounter_map in notebook 01). Keeps start_h <= hours < end_h.
    """
    enc_map = read_intermediate(cfg, "encounter_map")
    enc_map = enc_map[enc_map["encounter_id"].isin(cohort["encounter_id"])]
    cols = list(dict.fromkeys(["hospitalization_id", time_col, *columns]))
    df = read_table(cfg, table, columns=cols, where=where,
                    hospitalization_ids=enc_map["hospitalization_id"], con=con)
    df = df.merge(enc_map, on="hospitalization_id", how="inner")
    df = df.merge(cohort[["encounter_id", "time_zero_dttm"]], on="encounter_id", how="inner")
    df["hours"] = (df[time_col] - df["time_zero_dttm"]).dt.total_seconds() / 3600
    keep = (df["hours"] >= start_h) & (df["hours"] < end_h)
    return df.loc[keep].drop(columns="time_zero_dttm").reset_index(drop=True)


# ---------------------------------------------------------------------------
# Outlier handling through clifpy
# ---------------------------------------------------------------------------

def clifpy_outlier_clean(
    cfg: StudyConfig, table: str, df: pd.DataFrame, overrides: dict | None = None
) -> pd.DataFrame:
    """Set implausible values to missing with clifpy's apply_outlier_handling.

    Uses clifpy's packaged outlier_config.yaml. `overrides` replaces specific
    ranges, e.g. {"vitals": {"vital_value": {"temp_c": {"min": 30, "max": 44}}}}
    (this study's documented temperature floor - see config temp_c_bounds).
    clifpy prints statistics and writes logs; both are kept out of shared output.
    """
    from clifpy import apply_outlier_handling
    from clifpy.tables import Labs, PatientAssessments, Vitals

    classes = {"vitals": Vitals, "labs": Labs, "patient_assessments": PatientAssessments}
    src = Path(clifpy.__file__).parent / "schemas" / "outlier_config.yaml"
    config = yaml.safe_load(src.read_text(encoding="utf-8"))
    for tbl, cols in (overrides or {}).items():
        for col, cats in cols.items():
            config["tables"][tbl][col].update(cats)
    clifpy_dir = cfg.intermediate_dir / "clifpy"
    clifpy_dir.mkdir(exist_ok=True)
    config_path = clifpy_dir / "outlier_config_study.yaml"
    config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")

    # clifpy logs at INFO level and prints progress bars; silence both here.
    logging.disable(logging.INFO)
    try:
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            obj = classes[table](data=df.copy(), timezone="UTC", output_directory=str(clifpy_dir))
            apply_outlier_handling(obj, outlier_config_path=str(config_path))
    finally:
        logging.disable(logging.NOTSET)
    out = obj.df
    assert len(out) == len(df), "clifpy outlier handling changed the row count"
    for col in ("encounter_id", *ID_COLUMNS):  # clifpy returns IDs as object; keep them text
        if col in out.columns:
            out[col] = out[col].astype("string")
    return out


def temperature_override(cfg: StudyConfig) -> dict:
    lo, hi = cfg.temp_c_bounds
    return {"vitals": {"vital_value": {"temp_c": {"min": lo, "max": hi}}}}


def load_temperatures(
    cfg: StudyConfig, cohort: pd.DataFrame, end_h: float = 72, clean: bool = True,
    con: duckdb.DuckDBPyConnection | None = None,
) -> pd.DataFrame:
    """temp_c readings 0..end_h hours after time zero (encounter_id, hours, vital_value).

    clean=True applies clifpy outlier handling with the study's temp_c_bounds and
    drops readings set to missing; clean=False returns every raw value (notebook 03).
    """
    temps = load_events(cfg, "vitals", cohort, "recorded_dttm", ["vital_category", "vital_value"],
                        where="vital_category = 'temp_c'", start_h=0, end_h=end_h, con=con)
    if clean:
        temps = clifpy_outlier_clean(cfg, "vitals", temps, temperature_override(cfg))
        temps = temps.dropna(subset=["vital_value"])
    return temps[["encounter_id", "hours", "vital_value"]].reset_index(drop=True)
