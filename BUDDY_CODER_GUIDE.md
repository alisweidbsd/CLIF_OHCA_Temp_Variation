# Buddy coder guide

You are the independent reviewer who checks this kit before it goes to the CLIF sites. This page
tells you where to start, how the code fits together, which safeguards exist, and what we most want
checked. Record what you find in `BUDDY_TEST_REPORT.md`.

## 1. Run it first (synthetic data, ~5 min)

```bash
uv sync
uv run pytest                                  # unit tests, no CLIF data needed, under 30 s
cp config/config_template.json /tmp/synthetic.json
#   edit /tmp/synthetic.json: "cohort_mode": "synthetic_standin",
#   "data_directory": "<CLIF synthetic data set folder>", "bootstrap_reps": 200
OHCA_CONFIG_PATH=/tmp/synthetic.json uv run python run_all.py
```

Outputs land in `output/synthetic_demo/final/<part>/` with a `SYNTHETIC_` prefix. The synthetic data
have no cardiac-arrest codes, so a post-arrest-like stand-in cohort is used. The numbers are not
OHCA results, and some models print "not fitted" because there are too few deaths. That is expected.
Then, if you have CLIF data at your site, run with `config/config.json` (`cohort_mode` = `ohca_icd`).

To read a notebook with its outputs: `uv run marimo edit code/<notebook>.py` (browser), or run it as
a script: `uv run python code/<notebook>.py`. Every notebook starts with a header cell listing its
question, inputs and outputs.

## 2. Reading order

| # | File | Why read it |
|---|---|---|
| 1 | `README.md` | objective, cohort, required tables, run order |
| 2 | `config/config_template.json` | every setting, with its reason |
| 3 | `utils/config.py` | how settings load and where outputs go (`final_dir`, `for_part`) |
| 4 | `utils/clif_io.py` | every CLIF read: file discovery, DuckDB / clifpy, UTC, outlier cleaning |
| 5 | `code/00_data_checks.py` → `01_cohort.py` | data checks; cohort and time zero (the most consequential logic) |
| 6 | `code/03_temperature_qc.py`, `04_temperature_features.py`, `utils/temp_features.py` | temperature cleaning, hourly medians, SD / ARV, TTM proxy, fever |
| 7 | `code/05_outcomes.py`, `utils/death_time.py`, `08_landmark_survival.py` | outcomes and the landmark survival models |
| 8 | `code/11_…`, `12_…` with `utils/measurement.py`, `fever_by_year.py` | the added analyses |
| 9 | `utils/outputs.py`, `utils/disclosure.py`, `utils/disclosure_specs.py`, `code/D2_disclosure_audit.py` | small-cell protection |
| 10 | `coordinating_center/` | lead-site pooling (sites do not run it) |

## 3. How the code fits together

```
config/config.json ──► utils/config.py (StudyConfig) ──► every notebook
CLIF parquet ──► utils/clif_io.py (DuckDB, UTC, clifpy outlier handler) ──► notebooks 00–12, D1
notebook 01 → cohort ─┐
notebook 03 → temps ──┤ output/intermediate_phi/*.parquet   (patient-level, site only)
notebook 04 → hourly ─┤
notebook 05 / 06 ─────┘
each notebook's last cell ──► utils/outputs.py write_table / write_tables
                               ├─ refuses a 1–10 value in a count column or an n (%) cell
                               └─ protect_tables → utils/disclosure_specs.py (complementary suppression)
                           ──► output/final_no_phi/<part>/   (aggregate, shareable)
run_all.py ──► D2_disclosure_audit.py re-reads every shared CSV and recomputes the derivations
```

- Notebooks are **marimo** files: each `@app.cell` is a function whose arguments are the variables it
  uses and whose `return` lists what it defines. Names starting with `_` stay inside the cell. Cells run
  in dependency order, not file order. A notebook runs top to bottom with `uv run python code/<nb>.py`.
- `utils/` is installed into the environment by `uv sync` (`pyproject.toml`), so notebooks import it
  directly (no `sys.path` changes).
- Notebooks 11 and 12 reuse notebooks 00–10's working files and definitions. They write to their own
  folders (`cfg.for_part("11")` etc.) and never change the main study's outputs.

## 4. Safeguards to verify

| Safeguard | Where | How to check |
|---|---|---|
| No count of 1–10 in any shared cell | `utils/outputs.py` `write_table` (raises), `suppress_small` | grep a shared CSV for a bare 1–10 in count columns; tests `test_disclosure*.py` |
| No count of 1–10 by subtraction | `utils/disclosure_specs.py` (one `spec_*` per notebook), D2 | `uv run python code/D2_disclosure_audit.py` prints `✔` for each part; it also fails on a shown 1–10 count and on any CSV it cannot read (file not named `<SITE>_<code>_…`) |
| Figures do not undo the tables | figures with counts in their tooltips (07, 10b, 10f) are drawn from the protected tables | SVGs keep tooltip values in `aria-label`s: compare a few with the CSV |
| Site code readable by the audit | `utils/config.py` rejects a `site_name` that is not capital letters and digits | — |
| No real counts in the code | `make_share_bundle.py` refuses files with home-folder paths, e-mail addresses or counts copied from the site's shared tables | examples in `tests/` are invented |
| Patient-level files stay local | `cfg.intermediate_dir` only; `.gitignore` | `find output/final_no_phi -name "*.parquet"` is empty; no `encounter_id` / `hospitalization_id` column in any shared CSV |
| No patient-level figures | notebooks 11 and 12 draw summaries only (percentiles, medians, curves with ≥ 11 at risk) | open the SVGs; no line or point per patient |
| Percentile curves exclude extremes | `utils/measurement.py` `percentile_curve` (5th–95th, groups ≥ 11) | B7a |
| Settings, not paths, in shared files | `StudyConfig.public_settings`, `*_run_manifest.json` | grep shared files for `/Users`, `C:\`, the data path |
| Timestamps in UTC | `utils/clif_io.py` `connect()` sets DuckDB `TimeZone = 'UTC'`; site zone only for calendar years | notebook 00b |
| Synthetic never mistaken for real | `SYNTHETIC_` prefix, separate folder, red banner | — |

## 5. What we most want you to check

1. **Cohort and time zero** (`01_cohort.py`): ICD codes present on admission, encounter linking,
   time zero rule, exclusions in the funnel (01b) adding up.
2. **CLIF usage**: categories (`vital_category`, `location_category`, `device_category`, `med_category`,
   `lab_category`) match mCIDE 2.1; anything site-specific hard-coded.
3. **Temperature logic** (`utils/temp_features.py`): hourly medians, SD / ARV, the TTM proxy (≥ 6 hourly
   medians ≤ 34 °C in 0–48 h), fever (≥ 38.0 °C, inclusive).
4. **Survival** (`08`): landmarks at 24 h and 72 h, follow-up to day 30, deaths after discharge not counted
   as in-hospital, Cox covariates.
5. **Small cells**: run D2; spot-check a few tables by hand (e.g. B6c rows within a window add up to the
   cohort; any hidden cell cannot be recovered from the others).
6. **Portability**: does it run on your site's data without edits? Run time? Any failure message unclear?
7. **Readability**: anything you could not follow from the header cells and comments.

## 6. Known limitations (no need to report these)

- Measurement site of temperature (B5) depends on optional free-text columns; many sites leave them blank.
- The TTM proxy is temperature-based; CLIF 2.1 has no reliable TTM order or device field at most sites.
- Brain-injury severity (the main remaining confounder of the variability link) has no direct CLIF measure.
- The bootstrap CIs (notebooks 07 and 12) are the slowest steps; set `bootstrap_reps` lower for a quick test only.
- Fine–Gray models are not available in lifelines; fever models are cause-specific.
