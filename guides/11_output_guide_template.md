# {site} — notebook 11 outputs (how temperature is measured): what each file shows

Written by `code/11_temperature_measurement.py` on {run_at}. Data: **{data_kind}**.
Files are named `{prefix}_B<section>…`. The section codes (B5, B6, B7, B9) come from the mentor
review that requested them (November 2026) and are kept so file names match earlier results.

## Definitions used in every file

| Term | Meaning here |
|---|---|
| Cohort | adults with out-of-hospital cardiac arrest (ICD codes present on admission) who arrived through this site's ED; {cohort} analysis cohort, as in the main study |
| Time zero | ED arrival = the ED arrival timestamp (earliest ADT `in_dttm` with `location_category = ed`) or the first vital sign, whichever is first; a vital sign counts only if charted ≤ 60 min before the timestamp (see B9 and the main study's 01g) |
| Hourly median | the median of a patient's temperature readings within each hour after ED arrival |
| **TTM proxy** | **{proxy}**: at least 6 of a patient's hourly medians at or below 34 °C within the first {window} h after ED arrival. This is *not* "nadir ≤ 34 °C" — that looser signal (a single reading is enough) is shown separately in B6c |
| Nadir | lowest kept reading in 0–{window} h; "nadir ≤ {nadir_cut} °C" is the looser proxy |
| Fever | a reading **{fever}** (first such reading = time of first fever) |
| Kept reading | a temperature within the 30–44 °C plausible range (readings outside it are treated as missing) |
| Small-cell rule | every count is 0 or ≥ 11; counts of 1–10 show as "suppressed (n<11)" or "<11 (—)", and statistics from fewer than 11 patients are blank. A cell that reads "suppressed" or "suppressed (—)" (without "n<11") is hidden only so that a count of 1–10 elsewhere cannot be worked out by subtraction (complementary suppression); its own value may be large |

---

## B5 · `{prefix}_B5a_temp_site_values.csv`, `{prefix}_B5b_temp_site_by_group.csv`, `{prefix}_B5c_temp_site_share_by_year.svg`
**Background:** CLIF stores every temperature as `temp_c`; where it was measured is only in the
optional free-text columns `meas_site_name` / `vital_name`. The study pipeline pools all sites.
**B5a:** every distinct site label at this site with the group it was assigned (keyword rules,
`SITE_RULES` in `utils/measurement.py`): Core = bladder, esophageal, rectal, intravascular / PA
catheter, nasopharyngeal, "core"; Tympanic; Other non-core = temporal artery, oral, axillary,
skin; Not stated / unclear. **Check this mapping** — a wrongly grouped label changes B5b, B5c, B6c.
**B5b:** for all years, each year, and by TTM proxy: readings from each site group (n, % of that
group's readings) and patients with at least one such reading.
**B5c:** the share of readings by site group, per arrival year (stacked to 100 %).

## B6 · `{prefix}_B6a_temperature_availability.csv`, `{prefix}_B6b_first_temperature.csv`, `{prefix}_B6c_low_nadir_groups.csv`
**B6a — missing temperature data:** patients with no raw / no kept reading in 0–12, 0–24, 0–48 and
0–72 h; hours from ED arrival to the first reading; first reading within 1 / 2 / 6 h; patients
whose nadir or SD / ARV cannot be computed (SD / ARV need ≥ 3 hourly medians). One column per
year plus all years. In the main study, patients with no reading in a window count as "not
meeting" the proxy (02a, 10) and are left out of nadir comparisons (08, 09).
**B6b — arriving cold:** distribution of the first kept reading, and "arrived cold" = first kept
reading ≤ 34 °C taken within 2 h of ED arrival — for everyone and by TTM proxy. The study does
not treat these patients separately: if they stay ≤ 34 °C for 6 hourly medians they meet the
TTM proxy without necessarily being cooled.
**B6c — the brief-dip group (02b: nadir ≤ 34 °C but < 6 hourly medians ≤ 34 °C):** patients split, for 0–24 h and 0–48 h, into
*Sustained* (TTM proxy), *Brief dip* (nadir ≤ {nadir_cut} °C but < 6 hourly medians ≤ 34 °C),
*Nadir > 34 °C*, *No reading in window*. Per group: arrived cold; nadir was their first reading;
only one reading ≤ 34 °C (possible artefact); number of hourly medians ≤ 34 °C (0 means a low
reading inside an hour whose median stayed above 34 °C); hours to nadir; nadir value; where
the nadir was measured (B5 groups); continuous paralytic ≤ 72 h; in-hospital death.
**Read:** a brief-dip group dominated by arrived-cold, single-reading or non-core nadirs suggests
spontaneous or artefactual lows rather than deliberate cooling.

## B7 · `{prefix}_B7a_percentile_curves.csv`, `{prefix}_B7b_…by_survival.svg`, `{prefix}_B7c_…by_ttm_proxy.svg`, `{prefix}_B7d_distribution_tests.csv`
**Question:** do the temperature distributions of two groups overlap, or does one run colder /
warmer? Groups: died in hospital vs survived to discharge (B7b), and TTM proxy vs not (B7c).
Metrics: nadir 0–{window} h, first temperature, mean of hourly medians 0–24 h and 0–72 h, SD of
hourly medians 0–24 h.
**What the curves are (empirical cumulative distribution):** for any value on the x-axis, the
y-axis gives the % of that group's patients whose value is at or below it. Every curve rises
from the group's lowest to its highest values.
**How to read them:**
* Curves on top of each other → the groups have the same distribution (complete overlap).
* One curve to the left of the other → that group's values are lower (e.g. colder) across the
  range; the horizontal gap at 50 % is the difference in medians.
* Curves that cross → one group is more spread out (both more low and more high values).
* Curves far apart with no shared range → little or no overlap.
**B7a columns:** `comparison`, `metric`, `group`, `n` (patients), `percentile` (5, 10 … 95), `value`.
For privacy each curve is drawn through the 5th–95th percentiles (the extremes are individual
patients) and only for groups of ≥ 11.
**B7d — how much the curves overlap (the one statistical test in this set):** the
**Kolmogorov–Smirnov D** is the largest vertical distance between the two curves: 0 = identical
distributions, 1 = no overlap at all; as a rough guide, below about 0.1 is a small difference
and above about 0.3 a large one. The **p-value** asks whether a D that large could arise by chance
if both groups came from the same distribution. With large groups even a small D can be
"significant", so judge the size of D (and the medians shown) first. B7d also gives each
group's n and median [IQR].
**Caveat:** the TTM-proxy groups are defined from temperature, so their nadirs differ by
construction; that comparison only shows how different the groups are, not an effect.

## B9 · `{prefix}_B9a_time_zero_vs_first_documentation.csv`, `{prefix}_B9b_first_documentation_offset.csv/.svg`, `{prefix}_B9c_earliest_arrival_evidence_no_limit.csv`
**Shows:** whether care is documented before the ADT ED arrival timestamp. All minutes in B9 are relative to that ADT timestamp; the row "Study time zero" shows how far the study definition (ED timestamp or first vital sign, whichever first) moves it.
**B9a:** for each source — first ADT location of any kind, first vital sign of any kind, first
physiologic vital sign (heart rate, blood pressure, SpO₂, respiratory rate, temperature), first
height / weight record, first temperature, first lab specimen collected, first intermittent /
continuous medication record, first respiratory support record, first patient assessment,
hospital admission time, and the earliest clinical record (physiologic vital, lab, medication,
respiratory support or assessment; height / weight are left out because they are often copied
from an earlier visit with their old time) — the patients with a record within ± 24 h of time zero, the minutes from
time zero (median [IQR]; negative = before), and the % more than 60 / 15–60 min before, within
± 15 min, and 15–60 / more than 60 min after.
**B9b:** histogram of minutes from time zero to the earliest clinical record, in 15-minute bins
(− 4 h to + 4 h; values beyond are pooled into the end bins).
**B9c:** the same question with **no look-back limit**: for each patient, the earliest of the ADT
ED time, the hospital admission time and the first clinical record anywhere in the stay. First
part: how far before the ADT ED time that earliest evidence is (ADT itself earliest, up to
15 min, 15–60 min, 1–4 h, 4–24 h, 1–7 days, more than 7 days) and, for patients whose time
zero would move, the median [IQR] minutes it would move. Second part: which record type is the
earliest for those patients. Evidence hours or days before the ED time usually means an earlier
visit linked to the same stay, a transfer, or care that started before this arrival — not the
arrival itself.
**Read:** if many patients have documentation more than ~15 minutes *before* time zero, ADT
lags the real arrival and an alternative time zero (earliest of ADT and first documentation)
could be tested as a sensitivity run.
