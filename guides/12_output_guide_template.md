# Notebook 12 outputs (time to first fever by arrival year): what each file is

Data: {data_kind}. Written by `code/12_fever_by_year.py` from the **main study**
(TTM proxy = at least 6 hourly median temperatures ≤ 34 °C within 0–48 h of ED arrival;
fever = a reading ≥ 38.0 °C; time zero = ED arrival timestamp or first vital sign, whichever is
first). The main study's own outputs are not changed. Every shared count is 0 or ≥ 11; a cell
reading "suppressed" without "n<11" is hidden so that a count of 1–10 cannot be worked out by
subtraction. `{prefix}_tables.html` = every table below, styled (same values). The section codes
(C4, C5) come from the mentor review that requested them (November 2026).

**Colours (all figures):** TTM / cooled groups
(TTM proxy, nadir ≤ 34 °C, continuous paralytic) = **blue**; not TTM = **red (maroon)**;
survived = green, died = black; fever = brick, no fever = grey; one fixed colour per arrival year.

## C4 · Time to first fever with confidence bands, and a fever model

* `{prefix}_C4a_fever_cif_by_year_ci.csv` — notebook 04b's curve (cumulative incidence of first fever,
  0–72 h, Aalen–Johansen, death before fever = competing event) per arrival year and hour, with the
  number still at risk (`at_risk`) and with a pointwise 95%
  confidence band (`ci_low`, `ci_high`). Hours with < 11 patients at risk are hidden.
* `{prefix}_C4b_fever_cif_by_year_panels.svg` — one panel per year, band shaded, all years dashed.
* `{prefix}_C4c_fever_cif_by_year_overlay.svg` — all years on one plot with light bands.
* `{prefix}_C4d_fever_by_year_ci.csv` — % febrile by 24, 48 and 72 h with 95% CI, per year.
* `{prefix}_C4e_fever_model.csv` — cause-specific Cox model for time to first fever with arrival
  year per 1 year later (HR > 1 = fever more likely in later years): unadjusted; + age, sex, first
  temperature, readings per hour; + TTM proxy and continuous paralytic (explanatory only: both
  happen during follow-up and prevent fever directly). Exploratory.

**Read:** bands that do not overlap at an hour mean those two years differ at that hour beyond
chance; overlapping bands do not prove the years are the same.

## C5 · Fever across years in one number

* `{prefix}_C5a_fever_auc_by_year.csv` — per year, the area under that year's fever curve from 0
  to 72 h as a % of the maximum (100% × 72 h) = the average % of patients already febrile across
  the first 72 h; 95% bootstrap CI. Larger = fevers earlier and / or more often.
* `{prefix}_C5b_fever_auc_trend.csv` — the linear trend across years (percentage points per year,
  bootstrap 95% CI).
* `{prefix}_C5c_fever_auc_by_year.svg` — the yearly values with CI bars; dashed = all years.

## For the coordinating center

C4a (per year: hour, number at risk, cumulative %, 95% band) and C5a (per year: AUC with 95% CI and
encounters) are the files pooled across sites in `coordinating_center/pool_sites.py`.
