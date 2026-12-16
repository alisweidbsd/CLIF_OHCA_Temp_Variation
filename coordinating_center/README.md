# Coordinating center (lead site only)

Combines the aggregate folders that sites send back. Sites do not run anything here.

## Steps

1. Each site sends its `output/final_no_phi/` folder (zipped). Unzip it to
   `coordinating_center/site_outputs/<SITE>/` (the folder name becomes the site's label; any
   subfolder layout works, files are found by their output codes).
2. Audit each site's bundle again: `uv run python code/D2_disclosure_audit.py coordinating_center/site_outputs/<SITE>`
   (must print `✔ no shown or derivable counts of 1-10` for every part, and no `✖` line: a `✖` about file
   names means the site's files are not named `<SITE>_<code>_...` and would not be pooled either).
3. `uv run python coordinating_center/pool_sites.py` (or `uv run marimo edit coordinating_center/pool_sites.py`).
4. Results: `coordinating_center/pooled_outputs/` (`POOLED_*.csv`, `POOLED_*.svg`, `POOLED_tables.html`).

## What is pooled, and how

| Figure / table | Site inputs | Method |
|---|---|---|
| A · time to first fever, all years | `04b` | one line per site; pooled curve = average of the site curves weighted by patients at hour 0 (the curve of all sites' patients together) |
| B · time to first fever, one panel per arrival year | `C4a` | as A, per year, with a pointwise 95% band (SE from each site's band); a year is pooled when ≥ 2 sites show it |
| C · fever AUC per year | `C5a` (n from `C4a`) | weighted mean of the site AUCs (= AUC of the pooled curve) |
| D · Cox hazard ratios (forest plot) | `08d` | random-effects meta-analysis of each model's log HR (SE from the site's 95% CI): REML τ², Hartung–Knapp 95% CI, 95% prediction interval with ≥ 3 sites; a model is pooled when ≥ 2 sites fitted it with the same label (same exposure definition, e.g. fever threshold) |

Section D writes `POOLED_cox_hr_pooled.csv` (one row per landmark × outcome × exposure: sites, summed
patients and events, pooled HR, 95% CI, prediction interval, τ², I², heterogeneity p, whether the sites
adjusted for the same variables), `POOLED_cox_hr_by_site.csv` (every site's 08d estimates side by side)
and `POOLED_D_cox_hr_forest.svg`. A summed count is left blank when a site hid its count. With 2–3 sites
the pooled interval is wide by design (it uses a t distribution with sites − 1 degrees of freedom).

The code is `utils/pooling.py` (tested in `tests/test_pooling.py`; the meta-analysis is checked against
the published REML result of the BCG vaccine meta-analysis).

**Limitations.** With one site so far, the notebook shows that site's curves and hazard ratios and no
pooled line or pooled HR (pooling needs ≥ 2 sites); with no site folder it prints that there is nothing
to pool.

**Why weight curves by patients and not meta-analyse them?** Each site's curve is the share of its
cohort with a fever by hour t, so the share across all cohorts is exactly their patient-weighted
average.

## Demonstration

Until a site has sent files, the notebook uses `demo_site_outputs/` and labels every output DEMO
(`pooled_outputs/DEMO/`). The demo holds the lead site's own aggregate outputs and a **synthetic**
test run standing in for a second site; its pooled numbers are not results. Delete
`demo_site_outputs/` once real site folders arrive. `site_outputs/`, `demo_site_outputs/` and
`pooled_outputs/` are never part of the kit sent to sites (`make_share_bundle.py` leaves them out).
