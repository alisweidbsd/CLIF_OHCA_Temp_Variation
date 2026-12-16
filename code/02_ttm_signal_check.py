import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium", app_title="02 · TTM signal check")


@app.cell
def _():
    import marimo as mo
    import numpy as np
    import pandas as pd

    from utils.clif_io import (
        connect,
        load_analysis_cohort,
        load_events,
        load_temperatures,
        read_intermediate,
        read_table,
        table_exists,
    )
    from utils.codes import PARALYTICS, is_ttm_procedure
    from utils.config import load_config
    from utils.outputs import fmt_count, fmt_n_pct, synthetic_banner, update_manifest, write_table, write_tables
    from utils.temp_features import hourly_bins, nadir, sustained_low
    return (
        PARALYTICS,
        connect,
        fmt_count,
        fmt_n_pct,
        hourly_bins,
        is_ttm_procedure,
        load_analysis_cohort,
        load_config,
        load_events,
        load_temperatures,
        mo,
        nadir,
        np,
        pd,
        read_intermediate,
        read_table,
        sustained_low,
        synthetic_banner,
        table_exists,
        update_manifest,
        write_table,
        write_tables,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # 02 · TTM signal check — what evidence of temperature management exists here?

    **Why this notebook exists.** CLIF 2.1 has no standard "TTM order" or cooling-device
    table (`key_icu_orders` covers only PT/OT orders). So each site checks which
    *indirect* signals of deliberate temperature control it actually captures, before
    they are used in later notebooks:

    | Signal | Source |
    |---|---|
    | Whole-body hypothermia procedure (ICD-10-PCS 6A4Z0ZZ / 6A4Z1ZZ) | `patient_procedures` (only if the site loads ICD-10-PCS) |
    | Continuous paralytic (cisatracurium / rocuronium / vecuronium) in 0–72 h, `mar_action_group = administered` | `medication_admin_continuous` — shivering control during TTM |
    | Nadir ≤ `nadir_cut_c` (default 34 °C) in the first `ttm_proxy_window_h` hours (study: 48 h) | `vitals` temp_c (cleaned as in notebook 03) |
    | Sustained: ≥ 6 hourly medians ≤ 34 °C in the same window | `vitals` temp_c — more specific for deliberate cooling to 32–34 °C |
    | Order categories and statuses present | `key_icu_orders` (for the site to review) |

    **Inputs.** `cohort.parquet`, `encounter_map.parquet` (notebook 01); raw CLIF tables.

    **Outputs.**

    | File | What it holds |
    |---|---|
    | `02a_ttm_signals_by_year.csv` | % of cohort encounters with each signal, per arrival year |
    | `02b_ttm_signal_agreement.csv` | how often the signals occur together |
    | `02c_key_icu_orders_in_cohort.csv` | order categories × order status in 0–72 h |

    **What a site changes.** Nothing here — only `config/config.json`.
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
def _(
    PARALYTICS,
    cfg,
    cohort,
    con,
    hourly_bins,
    is_ttm_procedure,
    load_events,
    load_temperatures,
    nadir,
    read_intermediate,
    read_table,
    sustained_low,
    table_exists,
):
    signals = cohort[["encounter_id", "arrival_year"]].set_index("encounter_id")

    # 1. ICD-10-PCS whole-body hypothermia (any time during the encounter; billing dates are imprecise).
    if table_exists(cfg, "patient_procedures"):
        _map = read_intermediate(cfg, "encounter_map")
        _proc = read_table(cfg, "patient_procedures",
                           ["hospitalization_id", "procedure_code", "procedure_code_format"],
                           hospitalization_ids=_map["hospitalization_id"], con=con).merge(_map)
        _hit = _proc.loc[is_ttm_procedure(_proc["procedure_code"], _proc["procedure_code_format"]), "encounter_id"]
        signals["ttm_procedure_code"] = signals.index.isin(_hit)
        procedures_available = bool((_proc["procedure_code_format"].str.upper() == "ICD10PCS").any())
    else:
        signals["ttm_procedure_code"] = False
        procedures_available = False

    # 2. Paralytic infusion actually given in 0-72 h.
    _nmb_sql = ", ".join(f"'{m}'" for m in PARALYTICS)
    _nmb = load_events(cfg, "medication_admin_continuous", cohort, "admin_dttm",
                       ["med_category", "med_dose", "mar_action_group"],
                       where=f"med_category IN ({_nmb_sql}) AND mar_action_group = 'administered' AND med_dose > 0",
                       start_h=0, end_h=72, con=con)
    signals["paralytic_0_72h"] = signals.index.isin(_nmb["encounter_id"])

    # 3-4. Temperature-pattern proxies in the first ttm_proxy_window_h hours (study: 48 h).
    _W = cfg.ttm_proxy_window_h
    _temps = load_temperatures(cfg, cohort, end_h=_W, con=con)
    _nadir = nadir(_temps, end_h=_W).set_index("encounter_id")["nadir_c"]
    signals["nadir_low"] = signals.index.map(_nadir).to_series(index=signals.index).le(cfg.nadir_cut_c)
    _sustained = sustained_low(hourly_bins(_temps, end_h=_W), max_c=34, min_hours=6, end_h=_W)
    signals["sustained_le34"] = _sustained.reindex(signals.index, fill_value=False).to_numpy()
    SIGNAL_LABELS = {
        "ttm_procedure_code": "ICD-10-PCS whole-body hypothermia code",
        "paralytic_0_72h": "Continuous paralytic given, 0–72 h",
        "nadir_low": f"Nadir ≤ {cfg.nadir_cut_label} °C, {cfg.ttm_window_label}",
        "sustained_le34": f"≥ 6 hourly medians ≤ 34 °C, {cfg.ttm_window_label}",
    }
    return SIGNAL_LABELS, procedures_available, signals


@app.cell
def _(mo, procedures_available):
    mo.callout(
        mo.md("ICD-10-PCS procedure codes are present at this site." if procedures_available else
              "**No ICD-10-PCS procedure codes at this site** — the procedure-code signal will be 0 "
              "for everyone; rely on the paralytic and temperature-pattern signals."),
        kind="info" if procedures_available else "warn",
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 02a · Signals by arrival year
    """)
    return


@app.cell
def _(SIGNAL_LABELS, fmt_count, fmt_n_pct, pd, signals):
    _rows = []
    for _year, _g in [*signals.groupby("arrival_year"), ("All years", signals)]:
        _row = {"Arrival year": _year, "Encounters": fmt_count(len(_g))}
        for _col, _label in SIGNAL_LABELS.items():
            _row[_label] = fmt_n_pct(_g[_col].sum(), len(_g))
        _rows.append(_row)
    signals_by_year = pd.DataFrame(_rows)
    signals_by_year
    return (signals_by_year,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 02b · Agreement between signals
    Each row is one combination of signals (yes / no); counts below 11 are suppressed.
    """)
    return


@app.cell
def _(SIGNAL_LABELS, fmt_n_pct, signals):
    _yn = signals[list(SIGNAL_LABELS)].replace({True: "yes", False: "no"})
    signal_agreement = (
        _yn.value_counts().rename("n").reset_index()
        .rename(columns=SIGNAL_LABELS)
    )
    signal_agreement["Encounters"] = [fmt_n_pct(n, len(signals)) for n in signal_agreement.pop("n")]
    signal_agreement
    return (signal_agreement,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 02c · `key_icu_orders` in the cohort (0–72 h)
    Review whether your site maps any temperature-management order here. In CLIF 2.1 the
    standard categories are PT/OT only. Free-text order names are **not** exported.
    """)
    return


@app.cell
def _(cfg, cohort, con, fmt_count, load_events, pd, table_exists):
    if table_exists(cfg, "key_icu_orders"):
        _orders = load_events(cfg, "key_icu_orders", cohort, "order_dttm",
                              ["order_category", "order_status_name"], start_h=0, end_h=72, con=con)
        _c = (_orders.groupby(["order_category", "order_status_name"], dropna=False)
              .agg(rows=("encounter_id", "size"), encounters=("encounter_id", "nunique")).reset_index())
        key_orders = pd.DataFrame({
            "Order category": _c["order_category"].fillna("(missing)"),
            "Order status": _c["order_status_name"].fillna("(missing)"),
            "Orders": [fmt_count(n) for n in _c["rows"]],
            "Encounters": [fmt_count(n) for n in _c["encounters"]],
        })
    else:
        key_orders = pd.DataFrame({"Order category": ["key_icu_orders table not available"]})
    key_orders
    return (key_orders,)


@app.cell
def _(
    cfg,
    key_orders,
    mo,
    signal_agreement,
    signals,
    signals_by_year,
    update_manifest,
    write_tables,
):
    # write_tables also hides cells that would reveal a count of 1-10 by subtraction (complementary
    # suppression, utils/disclosure_specs.py), e.g. a year's count against the "All years" row.
    _written = write_tables(cfg, {
        "02a_ttm_signals_by_year": signals_by_year,
        "02b_ttm_signal_agreement": signal_agreement,
        "02c_key_icu_orders_in_cohort": key_orders,
    }, {"N": len(signals)})
    update_manifest(cfg, "02_ttm_signal_check", _written)
    mo.callout(mo.md(f"Checked {len(signals):,} encounters; wrote {len(_written)} shared files."), kind="success")
    return


if __name__ == "__main__":
    app.run()
