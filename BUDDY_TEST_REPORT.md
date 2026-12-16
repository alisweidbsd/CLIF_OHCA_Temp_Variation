# Buddy test report

Fill in after an independent run of this kit (see `BUDDY_CODER_GUIDE.md`). Aggregate observations
only: no patient-level values, IDs or dates in this file.

## Tester

| | |
|---|---|
| Testing site | Emory |
| Tester (name, role) | Navya Ramesh |
| Date of test | 12/15/2026 |
| Kit version (folder date or commit) | |
| CLIF version of the site data | 2.1 |
| OS / Python / uv version | |
| Data used | ✔ CLIF synthetic data set  ✔ site CLIF data |

## Environment

- [✔ ] `uv sync` succeeded without edits
- [✔ ] `uv run pytest`: ___ passed, ___ failed
- [✔ ] `uv run marimo check code/[0-9]*.py code/D1_*.py coordinating_center/pool_sites.py`: clean

## Run

| Notebook | Ran without error | Run time | Notes |
|---|---|---|---|
| 00_data_checks | | | |
| 01_cohort | | | |
| 02_ttm_signal_check | | | |
| 03_temperature_qc | | | |
| 04_temperature_features | | | |
| 05_outcomes | | | |
| 06_table1_baseline | | | |
| 07_hourly_temp_by_outcome | | | |
| 08_landmark_survival | | | |
| 09_neuro_recovery | | | |
| 10_secular_trends | | | |
| 11_temperature_measurement | | | |
| 12_fever_by_year | | | |
| D1_data_quality_checks | | | |
| D2_disclosure_audit (all parts ✔?) | | | |

## Outputs

- [ ] Every part folder in `output/final_no_phi/` was produced (00-10, 11, 12, D1)
- [ ] Parts 11, 12 and D1 have their output guide (B0 / C0 / D0); every part has a run manifest
- [ ] Files the coordinating center pools are present: 04b, C4a, C5a, 08d
- [ ] Numbers look plausible (cohort size, mortality, % TTM proxy, % febrile): comments below

## PHI and small cells

- [✔ ] No patient-level files (`.parquet`, per-patient CSV) in `output/final_no_phi/`
- [✔ ] No identifier columns (`patient_id`, `hospitalization_id`, `encounter_id`) in any shared file
- [✔ ] No exact dates; no file paths (grep for the data path, `/Users`, `C:\`)
- [✔ ] No count of 1–10 visible; D2 audit clean
- [✔ ] Figures show summaries only (no line or point per patient)
- [✔] B5a / D1b free-text labels are generic

## Code review findings

| # | File:line | Finding | Severity (blocking / should fix / minor) |
|---|---|---|---|
| 1 | | | |

## Result

✔ **PASS**: ready to distribute  ☐ **PASS with fixes** (listed above)  ☐ **FAIL**

Signature / date:

When this report passes, update the status line at the top of `README.md`:
`Buddy test status: PASSED at <site> on <date> (BUDDY_TEST_REPORT.md)`.
