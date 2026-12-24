# Temperature management and variability after out-of-hospital cardiac arrest — CLIF 2.1 site kit

> **Buddy test status: PASSED at Emory University on 2026-12-15** (`BUDDY_TEST_REPORT.md`).
> Reviewers start with `BUDDY_CODER_GUIDE.md`.

| | |
|---|---|
| **CLIF version** | 2.1 (mCIDE 2.1), read with `clifpy` 2.1.0 (pinned in `uv.lock`) |
| **Lead site** | University of Chicago (UCMC) |
| **Language / environment** | Python 3.12 via [uv](https://docs.astral.sh/uv/); notebooks are [marimo](https://marimo.io) files that also run as plain scripts |
| **What leaves a site** | `output/final_no_phi/` only: aggregate tables and figures, every count 0 or ≥ 11 |

## Objective

In adults admitted after out-of-hospital cardiac arrest (OHCA):

1. How has temperature management changed over time (HACA / Bernard 2002 → TTM1 → AHA 2015 →
   HYPERION → TTM2 → ICECAP)?
2. Is temperature control (less variability, no fever, deliberate hypothermia) associated with
   in-hospital survival and early neurologic recovery?

## Cohort

- **Primary**: adults (18–119 y) with ICD-10-CM I46.2 / I46.8 / I46.9 or ICD-9-CM 427.5 present on
  admission, arriving through the site's ED, in an ICU within 24 h and on invasive ventilation within
  24 h; first qualifying encounter per patient; ≥ 1 temperature in 0–72 h; a discharge time recorded
  (encounters still admitted when the data were extracted are left out and counted in 01b).
  **Expanded** (`analysis_cohort`): also VF / VFL or anoxic brain injury codes with ventilation ≤ 24 h.
- **Encounter**: `hospitalization_id`; hospitalizations sharing `hospitalization_joined_id` are one encounter.
- **Time zero**: ED arrival = the first ADT `location_category = 'ed'` `in_dttm`, or the first
  physiologic vital sign charted ≤ 60 min before it, whichever is first (notebook 01, output 01g).
  Outside-hospital transfers are excluded by default (`include_osh_transfers`).

## Required CLIF tables

| Table | Columns used | Needed for |
|---|---|---|
| `patient` | patient_id, sex_category, race_category, ethnicity_category, death_dttm | cohort, outcomes, Table 1 |
| `hospitalization` | patient_id, hospitalization_id, admission_dttm, discharge_dttm, age_at_admission, admission_type_category, discharge_category (+ hospitalization_joined_id if present) | cohort, outcomes |
| `adt` | hospitalization_id, in_dttm, out_dttm, location_category | time zero, ICU |
| `vitals` | hospitalization_id, recorded_dttm, vital_category, vital_value (+ optional meas_site_name, vital_name) | all temperature work; first vitals |
| `hospital_diagnosis` | hospitalization_id, diagnosis_code, diagnosis_code_format, poa_present | OHCA codes |
| `respiratory_support` | hospitalization_id, recorded_dttm, device_category | invasive ventilation |
| `patient_assessments` | hospitalization_id, recorded_dttm, assessment_category, numerical_value | GCS (notebook 09) |
| `medication_admin_continuous` | hospitalization_id, admin_dttm, med_category, med_dose, mar_action_group | vasopressors, paralytics |
| *optional* `labs` | hospitalization_id, lab_collect_dttm, lab_category, lab_value_numeric | Table 1 labs |
| *optional* `patient_procedures`, `key_icu_orders` | see `utils/clif_io.py` `REQUIRED_COLUMNS` | TTM evidence (notebook 02) |
| *optional* `crrt_therapy`, `ecmo_mcs` | hospitalization_id, recorded_dttm (+ device / setting columns) | Table 1, D1 |

Notebook 00 checks every table, column, timestamp type and mCIDE category before anything else runs.
A missing optional table, or one without a column listed above, drops only the parts that need it (the notebook says so).
Letter case does not matter: category values such as `imv`, `female` or `icd10cm` are read as the CLIF
2.1 spelling (`IMV`, `Female`, `ICD10CM`), and column names are matched in any case (`utils/clif_io.py`).
`poa_present` may be 1 / 0 or Y / N, and an ID stored as a decimal in one table (`12345.0`) is read as `12345`.

## Quick start for a site

```bash
# 1. Install uv (once): https://docs.astral.sh/uv/
#    It downloads its own Python 3.12 for this project.

# 2. Get the code and install the exact versions from uv.lock (once)
git clone https://github.com/alisweidbsd/CLIF_OHCA_Temp_Variation.git
cd CLIF_OHCA_Temp_Variation
uv sync

# 3. Create the site config (once), then edit it
cp config/config_template.json config/config.json
#    Set at least:
#      site_name       capital letters and digits only, e.g. UCMC
#                      (prefixes every shared file; the audit finds files by it)
#      data_directory  folder that directly holds clif_<table>.parquet
#      timezone        IANA name, e.g. America/New_York
#    Keep cohort_mode = "ohca_icd". Every key is explained in the template.

# 4. Check the data, then review output/final_no_phi/00-10_main_study/*_00*
uv run python code/00_data_checks.py

# 5. Run every notebook in order (00 → 12, then D1), style the tables
#    and run the disclosure audit (D2). Stops at the first error.
#    Takes a few minutes; the bootstrap CIs are the slowest step.
uv run python run_all.py

# 6. Review output/final_no_phi/ (see "Before you share"),
#    then send that folder, and nothing else, to the lead site.
```

**Synthetic test:** set `"cohort_mode": "synthetic_standin"` and point `data_directory` at the [CLIF synthetic data set](https://clif-icu.com). Everything runs end to end into `output/synthetic_demo/`, with a `SYNTHETIC_` prefix and a red banner. These are **not** OHCA results.

## What runs, in order

| Step | Notebook (`code/`) | Question | Shared output folder |
|---|---|---|---|
| Data checks | `00_data_checks.py` | Can this site's data run the study? | `00-10_main_study/` |
| Cohort | `01_cohort.py` | Cohort definition, funnel, flow diagram, ICD code paths | 〃 |
| TTM signal | `02_ttm_signal_check.py` | What evidence of TTM exists (≤ 34 °C patterns, paralytics, orders)? | 〃 |
| QC | `03_temperature_qc.py` | Every raw temperature before exclusion | 〃 |
| Outliers / features | `04_temperature_features.py` | Plausible-range cleaning (clifpy), per-patient metrics, time to first fever | 〃 |
| Outcomes | `05_outcomes.py` | Outcome definitions and rates | 〃 |
| Analysis | `06_table1_baseline.py` | Table 1 by survival and era | 〃 |
| | `07_hourly_temp_by_outcome.py` | Hourly median temperature by outcome, era, TTM proxy | 〃 |
| | `08_landmark_survival.py` | Survival from 24 h / 72 h landmarks (KM, log-rank, Cox) | 〃 |
| | `09_neuro_recovery.py` | GCS recovery by temperature group | 〃 |
| | `10_secular_trends.py` | Practice change over time vs trial dates | 〃 |
| | `11_temperature_measurement.py` | Where temperature is measured, missing / cold-arrival data, distributions by outcome, time-zero accuracy (B5, B6, B7, B9) | `11_temperature_measurement/` |
| | `12_fever_by_year.py` | Time to first fever per arrival year with CIs; fever AUC per year (C4, C5) | `12_fever_by_year/` |
| Diagnostics | `D1_data_quality_checks.py` | Death-time precision, MAP source, ECMO / CRRT records | `D1_data_quality/` |
| Audit | `D2_disclosure_audit.py` | Is any count of 1–10 shown, or can one be worked out by subtraction? (prints only) | — |

Parts 11, 12 and D1 write an output guide (`B0_`, `C0_`, `D0_`) explaining every file; the
main study's files are described in this README, each notebook's header and 01a (definitions). Every
part writes a `<SITE>_run_manifest.json` (package versions and settings, no paths). Codes B and C are kept from the
review rounds that produced those analyses so file names match earlier results.

Patient-level working files pass between notebooks through `output/intermediate_phi/` (01 → cohort,
03 → temps_clean, 04 → temp_features / temp_hourly, 05 → outcomes, 06 → baseline); that folder never
leaves the site.

## Key definitions

- **Temperature cleaning**: clifpy outlier handling with the study range 30–44 °C (clifpy's generic
  floor is 32 °C; lowered because cooled patients can truly read just under 32).
- **Fever**: a reading ≥ 38.0 °C (`fever_threshold_c` 38, `fever_inclusive` true).
- **TTM proxy**: ≥ 6 hourly median temperatures ≤ 34 °C in 0–48 h (`ttm_proxy_window_h` 48). Patients who
  **arrive** cold (first reading ≤ 34 °C within 2 h) are not handled separately; notebook 11 (B6b, B6c)
  shows how common they are.
- **Variability**: SD and ARV of hourly medians over 0–24 h and 0–72 h (notebook 04), linked to survival
  in notebook 08 (Cox models adjusted for, among others, readings per hour).
- **Primary outcome**: in-hospital death; survival models follow patients from a 24 h or 72 h landmark to day 30.
- **Time of death**: `death_dttm` when it carries a clock time; otherwise the discharge time for patients
  discharged Expired (`utils/death_time.py`).

## Privacy and small cells

- **Patient-level data never leave the site.** `output/intermediate_phi/`, `config/config.json` and any
  `__marimo__/` folder (marimo's saved notebook views) are site-only and gitignored. No notebook in this
  kit writes a patient-level file to `output/final_no_phi/`, and no figure draws individual patients.
- **Small cells**: every shared count is 0 or ≥ 11 (CLIF rule: more than 10 patients per cell; a stricter
  site or DUA rule wins). Counts of 1–10 read `suppressed (n<11)` / `<11 (—)`; statistics from fewer than
  11 patients are blank. The writer also refuses a table with a 1–10 value in a column named as a count
  (n, patients, encounters, events, deaths, at risk, readings, …) or in any `n (%)` cell; D2 repeats
  that check on the written files.
- **Complementary suppression**: a hidden count could still be worked out by subtraction. The summary
  tables also hide the fewest extra cells that prevent it (they read `suppressed` / `suppressed (—)`).
  So do 07a (hourly medians by subgroup: the subgroups of a split add up to all patients) and 10f
  (patients per quarter and year, linked to 10a and 02a). Curve tables (04b, 08a, 09b, 10c, C4a) and
  counts of readings (03a–d, B5a) keep the cell rule only, as the numbers at risk under a survival curve.
  Figures are drawn from the protected tables (SVG files carry each point's values in hidden labels). Rules: `utils/disclosure.py`, `utils/disclosure_specs.py`.
- **Dates** appear as years, quarters or months, never exact dates.
- **Free text**: B5a (temperature site labels) and D1b (MAP source labels) show the site's own flowsheet
  names. Check they are generic labels before sending.

## Before you share

1. `uv run python code/D2_disclosure_audit.py` must print `✔ no shown or derivable counts of 1-10` for every
   part and no `✖` line (`run_all.py` already runs it).
2. Open `output/final_no_phi/` and check: only `.csv`, `.svg`, `.md`, `.html`, `.json` files; no IDs, no
   dates finer than a month; B5a / D1b labels are generic.
3. A second person at the site reviews the folder.
4. Send `output/final_no_phi/` (zipped) to the lead site. Nothing else.

## Coordinating center (lead site only)

`coordinating_center/` pools the sites' aggregate outputs: fever curves per year with one line per site
plus the pooled curve, fever AUC per year, and a random-effects meta-analysis of notebook 08's Cox
hazard ratios (`08d`). See `coordinating_center/README.md`. Sites do not need to run it.

## Developer checks

```bash
# Unit tests on hand-built examples (no CLIF data needed)
uv run pytest

# Notebook structure
uv run marimo check code/[0-9]*.py code/D1_*.py coordinating_center/pool_sites.py

# Full end-to-end run on synthetic data
OHCA_CONFIG_PATH=path/to/synthetic_config.json uv run python run_all.py
```

On Windows PowerShell, set the config path first:

```powershell
$env:OHCA_CONFIG_PATH = "path/to/synthetic_config.json"
uv run python run_all.py
```

## Troubleshooting

| Message | Cause | Fix |
|---|---|---|
| `ModuleNotFoundError` (`utils`, `marimo`, `clifpy`) | running on the wrong Python | use `uv run …`, or select the `.venv` kernel in VS Code |
| `No file for CLIF table '…'` | `data_directory` is not the folder holding `clif_<table>.parquet` | the message lists what was found; point at the right subfolder |
| `No ED arrivals found` (00) | no `adt` row has `location_category = 'ed'` with an `in_dttm` | the `adt` rows of 00c list the site's values; map the emergency department to `ed` in the site ETL |
| `… .parquet not found … created by notebook …` / `run the main study first` | an earlier notebook has not run | `uv run python run_all.py` |
| `CLIF table '…' column '…_dttm' is stored as VARCHAR` | timestamps stored as text | fix in the site ETL; see notebook 00b |
| `The analysis cohort is empty` (01) | a cohort step removed every encounter | read 01b (which step), then 00c (category values; `NOT FOUND` rows) and 01d (arrest-code paths) |
| `This notebook expects the study settings …` (12) | `ttm_proxy_window_h` / fever settings changed | restore 48 h and ≥ 38.0 °C in `config.json` |
| A notebook gains a `# /// script` header | marimo extension sandbox | delete the header; select the `.venv` kernel |
