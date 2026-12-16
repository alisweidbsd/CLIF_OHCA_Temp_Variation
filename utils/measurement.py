"""Helpers for notebook 11 (how temperature is measured: sections B5, B6, B7, B9).

Kept out of the notebook so its cells stay short. Everything here works on the cohort and the
patient-level working files of notebooks 00-10 and returns pandas tables; nothing is written to
disk here (the notebook's last cell writes the protected, aggregate files).

    load_raw_temps / add_site_groups   B5, B6: raw temperature rows with the measurement site
    proxy_flags                        B5-B7: TTM-proxy flags for one window, as notebooks 02 / 04 / 07
    percentile_curve                   B7: 5th-95th percentiles of a group (an ECDF read sideways)
    first_documentation                B9: minutes from the ED timestamp to the first record per table
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

from utils import theme
from utils.clif_io import read_intermediate, read_table, table_exists, table_sql
from utils.config import StudyConfig
from utils.outputs import MIN_CELL
from utils.temp_features import nadir

# Colours (utils/theme.py): TTM = blue, not TTM = red, fixed slots, never cycled.
INK = theme.INK
SITE_COLORS = [theme.FOREST, theme.DARK_GOLDENROD, theme.VIOLET, theme.GREYSTONE]  # order of SITE_GROUPS


def proxy_label(window_h: int = 48) -> str:
    """The TTM proxy spelled out, for every figure and table that uses it."""
    return f"TTM proxy (≥ 6 hourly medians ≤ 34 °C, 0–{window_h} h)"


# ---------------------------------------------------------------------------
# B5 / B6: raw readings and where they were measured
# ---------------------------------------------------------------------------

def load_raw_temps(cfg: StudyConfig, cohort: pd.DataFrame, con, end_h: float = 72) -> pd.DataFrame:
    """Every raw temp_c row 0..end_h h after ED arrival (the rows notebook 03 starts from, before
    the plausible range is applied), with the optional CLIF columns vital_name / meas_site_name
    and the arrival year. One row per reading; stays in memory, never written."""
    emap = read_intermediate(cfg, "encounter_map")
    emap = emap[emap["encounter_id"].isin(cohort["encounter_id"])]
    df = read_table(cfg, "vitals", ["hospitalization_id", "recorded_dttm", "vital_value"],
                    optional_columns=["vital_name", "meas_site_name"], where="vital_category = 'temp_c'",
                    hospitalization_ids=emap["hospitalization_id"], con=con)
    df = df.merge(emap, on="hospitalization_id").merge(
        cohort[["encounter_id", "time_zero_dttm", "arrival_year"]], on="encounter_id")
    df["hours"] = (df["recorded_dttm"] - df["time_zero_dttm"]).dt.total_seconds() / 3600
    df = df[(df["hours"] >= 0) & (df["hours"] < end_h)]
    return df.drop(columns=["recorded_dttm", "time_zero_dttm", "hospitalization_id"]).reset_index(drop=True)


# (pattern, detailed site, broad group) - first match wins. SITES: review B5a and adjust if a local
# label is grouped wrongly (the label text is site-specific free text).
SITE_RULES = [
    (r"bladder|foley|urin", "Bladder", "Core"),
    (r"esoph|oesoph", "Esophageal", "Core"),
    (r"\brect", "Rectal", "Core"),
    (r"pulmonary|\bpa\b|swan|blood|intravasc|arterial", "Intravascular / PA catheter", "Core"),
    (r"nasophar", "Nasopharyngeal", "Core"),
    (r"\bcore\b", "Core, site not stated", "Core"),
    (r"tympan|\bear\b|aural", "Tympanic", "Tympanic"),
    (r"temporal|forehead", "Temporal artery", "Other non-core"),
    (r"\boral|mouth|sublingual", "Oral", "Other non-core"),
    (r"axill", "Axillary", "Other non-core"),
    (r"skin|surface|dermal", "Skin", "Other non-core"),
    (r"probe|device|cooling|arctic", "Probe / device, site not stated", "Not stated / unclear"),
]
SITE_GROUPS = ["Core", "Tympanic", "Other non-core", "Not stated / unclear"]


def classify_site(meas_site_name, vital_name) -> tuple[str, str]:
    """(detailed site, broad group) from meas_site_name, falling back to vital_name."""
    for text in (meas_site_name, vital_name):
        if isinstance(text, str) and text.strip():
            for pattern, detail, group in SITE_RULES:
                if re.search(pattern, text.lower()):
                    return detail, group
    if not any(isinstance(t, str) and t.strip() for t in (meas_site_name, vital_name)):
        return "Not recorded", "Not stated / unclear"
    return "Other / not recognised", "Not stated / unclear"


def add_site_groups(raw: pd.DataFrame) -> pd.DataFrame:
    """Adds site_detail and site_group to every raw reading (classified once per distinct label pair)."""
    pairs = raw[["meas_site_name", "vital_name"]].drop_duplicates()
    labels = [classify_site(m, v) for m, v in pairs.itertuples(index=False)]
    pairs = pairs.assign(site_detail=[d for d, _ in labels], site_group=[g for _, g in labels])
    return raw.merge(pairs, on=["meas_site_name", "vital_name"], how="left")


def proxy_flags(temps: pd.DataFrame, hourly: pd.DataFrame, ids: pd.Series, window_h: int,
                nadir_cut_c: float) -> pd.DataFrame:
    """TTM-proxy flags per encounter for one window, computed as notebooks 02 / 04 / 07 do.

    nadir_c / hours_to_nadir  lowest kept reading in 0..window_h h
    hours_le34                hourly medians <= 34 C in the window
    nadir_low                 nadir <= nadir_cut_c (no reading -> False, as notebooks 02 and 10)
    sustained                 the TTM proxy: >= 6 hourly medians <= 34 C
    """
    out = pd.DataFrame(index=pd.Index(ids, name="encounter_id"))
    out = out.join(nadir(temps, end_h=window_h).set_index("encounter_id"))
    cold = hourly[(hourly["hour"] < window_h) & (hourly["median"] <= 34)].groupby("encounter_id").size()
    out["hours_le34"] = cold.reindex(out.index, fill_value=0).astype(int)
    out["has_temp"] = out["nadir_c"].notna()
    out["nadir_low"] = out["nadir_c"].le(nadir_cut_c)
    out["sustained"] = out["hours_le34"].ge(6)
    return out


# ---------------------------------------------------------------------------
# B7: percentile curves
# ---------------------------------------------------------------------------

PERCENTILES = np.arange(5, 100, 5)


def percentile_curve(values: pd.Series) -> pd.DataFrame | None:
    """5th-95th percentiles of one group (19 points); None if fewer than 11 values.

    PRIVACY: a full ECDF is the sorted patient values. Percentiles from >= 11 patients are summary
    statistics like a median, and the 0th / 100th (single patients) are never shown."""
    v = values.dropna()
    if len(v) < MIN_CELL:
        return None
    return pd.DataFrame({"n": len(v), "percentile": PERCENTILES, "value": np.percentile(v, PERCENTILES)})


# ---------------------------------------------------------------------------
# B9: when is the patient first documented, relative to the ED timestamp?
# ---------------------------------------------------------------------------

# (label, CLIF table, time column, extra filter)
_PHYSIOLOGIC = "vital_category IN ('heart_rate', 'sbp', 'dbp', 'map', 'spo2', 'respiratory_rate', 'temp_c')"
DOC_SOURCES = [
    ("First ADT location record (any)", "adt", "in_dttm", None),
    ("First vital sign (any)", "vitals", "recorded_dttm", None),
    ("First physiologic vital sign (HR, BP, SpO₂, RR, temperature)", "vitals", "recorded_dttm", _PHYSIOLOGIC),
    ("First height / weight record", "vitals", "recorded_dttm", "vital_category IN ('height_cm', 'weight_kg')"),
    ("First temperature", "vitals", "recorded_dttm", "vital_category = 'temp_c'"),
    ("First lab specimen collected", "labs", "lab_collect_dttm", None),
    ("First intermittent medication record", "medication_admin_intermittent", "admin_dttm", None),
    ("First continuous medication record", "medication_admin_continuous", "admin_dttm", None),
    ("First respiratory support record", "respiratory_support", "recorded_dttm", None),
    ("First patient assessment (e.g. GCS, RASS)", "patient_assessments", "recorded_dttm", None),
]
# Records that show the patient is physically present (height / weight excluded: often copied
# from an earlier visit with its old time; ADT and admission time are listed separately).
CLINICAL_EVIDENCE = [
    "First physiologic vital sign (HR, BP, SpO₂, RR, temperature)", "First lab specimen collected",
    "First intermittent medication record", "First continuous medication record",
    "First respiratory support record", "First patient assessment (e.g. GCS, RASS)",
]
ADMISSION = "Hospital admission time (hospitalization table)"
STUDY_TIME_ZERO = "Study time zero (ED timestamp or first vital sign, whichever first)"
EARLIEST_CLINICAL = "Earliest clinical record (physiologic vital, lab, medication, respiratory support, assessment)"


def first_documentation(cfg: StudyConfig, cohort: pd.DataFrame, con, max_h: float = 24) -> pd.DataFrame:
    """Minutes from the ADT ED arrival timestamp to each encounter's first record in each source,
    looking max_h hours either side. Negative = documented before the ADT ED time. Tables a site
    does not have are skipped. The study's time zero (notebook 01) is added as its own column.

    One row per encounter, in memory only; the notebook turns it into aggregate tables."""
    ref = cohort["ed_arrival_dttm"].fillna(cohort["time_zero_dttm"])  # OSH transfers: their time zero
    emap = read_intermediate(cfg, "encounter_map").merge(
        cohort[["encounter_id"]].assign(time_zero_dttm=ref.to_numpy()))
    epoch = pd.Timestamp("1970-01-01", tz="UTC")
    con.register("_tz0", pd.DataFrame({
        "hospitalization_id": emap["hospitalization_id"].astype(str),
        "encounter_id": emap["encounter_id"].astype(str),
        "tz_s": (emap["time_zero_dttm"] - epoch).dt.total_seconds(),
    }))
    out = {}
    for label, table, col, where in DOC_SOURCES:
        if not table_exists(cfg, table):
            continue
        cols = ["hospitalization_id", col] + (["vital_category"] if where else [])
        offset = f'(epoch_ms(t."{col}") / 1000.0 - z.tz_s)'
        res = con.execute(f"""
            SELECT z.encounter_id, min({offset}) / 60.0 AS minutes
            FROM {table_sql(cfg, table, cols, con)} t JOIN _tz0 z USING (hospitalization_id)
            WHERE {where or 'TRUE'} AND abs({offset}) <= {max_h * 3600}
            GROUP BY 1""").df()
        out[label] = res.set_index("encounter_id")["minutes"]
    docs = pd.DataFrame(out).reindex(cohort["encounter_id"].astype(str))
    c = cohort.set_index("encounter_id")
    _ref = ref.set_axis(cohort["encounter_id"])
    docs[ADMISSION] = ((c["admission_dttm"] - _ref).dt.total_seconds() / 60).reindex(docs.index)
    docs[STUDY_TIME_ZERO] = ((c["time_zero_dttm"] - _ref).dt.total_seconds() / 60).reindex(docs.index)
    return docs
