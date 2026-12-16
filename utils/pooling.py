"""Coordinating center: combine the aggregate outputs that sites send back (coordinating_center/).

Only reads the shared CSVs (every count 0 or >= 11); never sees patient-level data.

    load_sites         site folder -> {output code ("04b", "C4a", "C5a", ...) -> table}
    fever_curves       one fever curve per site (and per arrival year) in a common long format
    pool_curves        population-weighted pooled curve (exact for a mixture of the site populations)
    pool_auc           pooled fever AUC per year, weighted the same way
    meta_rows          per-site log HR + SE from the published 95% CI, ready for meta_analysis
    meta_analysis      random-effects meta-analysis: REML tau^2, Hartung-Knapp(-Sidik-Jonkman) CI
    pool_hrs           meta_analysis per analysis (used for notebook 08d's Cox hazard ratios)

Pooling curves. A site's cumulative incidence CIF_s(t) estimates the share of ITS cohort with a
first fever by t. The share in all sites' cohorts together is the mixture sum_s w_s CIF_s(t) with
w_s = n_s / sum(n) (n_s = patients at hour 0), so the pooled curve is that weighted average; its
pointwise SE is sqrt(sum w_s^2 SE_s^2), with SE_s from the site's 95% band. A site contributes up to
the last hour it shows (hours with < 11 at risk are hidden); the pooled curve stops at the first hour
where a contributing site is hidden, so it never mixes different sets of sites.

Meta-analysis. Hazard ratios are on the log scale; SE = (log hi - log lo) / (2 x 1.96) from the
site's 95% CI (bootstrap intervals are close to symmetric on the log scale; this is an approximation
for them; 08d's Cox intervals are exactly symmetric on that scale). 08d's HRs are in the same units at
every site (per 0.5 C, per 0.1 C/h, yes vs no), and an analysis is pooled only across sites whose row
labels match exactly (same exposure definition, e.g. the same fever threshold). With few sites the
Hartung-Knapp interval is wide by design (t with k - 1 df); the q factor is floored at 1 so the
interval is never narrower than the standard random-effects one.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import optimize, stats

CODE = re.compile(r"^(?P<prefix>[A-Z0-9]+)_(?P<code>(?:\d{2}|B\d|C\d|D\d|V\d)[a-z]?)_")
Z = stats.norm.ppf(0.975)
COUNTS = ("Patients", "Events", "Deaths")   # count columns carried from a site's hazard-ratio table


def to_number(v) -> float:
    """'1,234' -> 1234.0; 'suppressed (n<11)', '', None -> nan."""
    s = str(v).replace(",", "").strip()
    try:
        return float(s)
    except ValueError:
        return np.nan


# ----------------------------------------------------------------------------------------------
# Reading what sites sent
# ----------------------------------------------------------------------------------------------

def load_site(folder: Path) -> dict[str, pd.DataFrame]:
    """Every shared CSV under a site's folder (any subfolder layout), keyed by output code."""
    out = {}
    for f in sorted(Path(folder).rglob("*.csv")):
        m = CODE.match(f.name)
        if m and m["code"] not in out:
            out[m["code"]] = pd.read_csv(f, keep_default_na=True)
    return out


def unreadable_sites(root: Path) -> list[str]:
    """Site folders that hold CSV files but none named <SITE>_<code>_... (e.g. renamed files or a
    lower-case site code): they would otherwise drop out of the pooling without a word."""
    root = Path(root)
    if not root.is_dir():
        return []
    return [d.name for d in sorted(p for p in root.iterdir() if p.is_dir() and not p.name.startswith((".", "_")))
            if any(d.rglob("*.csv")) and not load_site(d)]


def _empty(cols: list[str], text: tuple[str, ...] = ("site", "arrival_year")) -> pd.DataFrame:
    """An empty table with numeric columns typed as numbers (so charts built on it stay valid JSON)."""
    return pd.DataFrame({c: pd.Series(dtype=object if c in text else float) for c in cols})


def load_sites(root: Path) -> dict[str, dict[str, pd.DataFrame]]:
    """{site name (folder name) -> {code -> table}} for every folder in root that holds CSVs."""
    root = Path(root)
    sites = {}
    for d in sorted(p for p in root.iterdir() if p.is_dir() and not p.name.startswith((".", "_"))):
        tables = load_site(d)
        if tables:
            sites[d.name] = tables
    return sites


def inventory(sites: dict[str, dict[str, pd.DataFrame]], codes: list[str]) -> pd.DataFrame:
    """One row per site: cohort size (01b), arrival years (C4a) and which pooled files are present."""
    rows = []
    for site, t in sites.items():
        n = to_number(t["01b"].iloc[-1]["Encounters"]) if "01b" in t else np.nan
        years = sorted(set(t["C4a"]["arrival_year"].astype(str)) - {"All years"}) if "C4a" in t else []
        rows.append({"Site": site, "Cohort (01b)": n, "Arrival years": f"{years[0]}–{years[-1]}" if years else "—",
                     **{c: "✔" if c in t else "—" for c in codes}})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------------------------
# Fever curves
# ----------------------------------------------------------------------------------------------

def fever_curves(sites: dict[str, dict[str, pd.DataFrame]], code: str = "C4a", threshold: float = 38.0) -> pd.DataFrame:
    """Long table: site, year ("All years" for 04b), hour, n0 (patients at hour 0), at_risk, cif, se.

    code "C4a": per arrival year with a 95% band. code "04b": whole cohort, one curve per fever
    threshold (no band, so se is nan and only the pooled point estimate is drawn)."""
    parts = []
    for site, t in sites.items():
        if code not in t:
            continue
        d = t[code].copy()
        if code == "04b":
            d = d[d["threshold_c"].astype(float) == threshold].assign(arrival_year="All years")
        d["arrival_year"] = d["arrival_year"].astype(str)
        d["cif"] = d["cumulative_pct_febrile"].astype(float) / 100
        if {"ci_low", "ci_high"} <= set(d.columns):
            d["se"] = (d["ci_high"].astype(float) - d["ci_low"].astype(float)) / 100 / (2 * Z)
        else:
            d["se"] = np.nan
        d["at_risk"] = d["at_risk"].map(to_number)
        n0 = d[d["hour"] == 0].set_index("arrival_year")["at_risk"]
        d["n0"] = d["arrival_year"].map(n0)
        parts.append(d.assign(site=site)[["site", "arrival_year", "hour", "n0", "at_risk", "cif", "se"]])
    cols = ["site", "arrival_year", "hour", "n0", "at_risk", "cif", "se"]
    return pd.concat(parts, ignore_index=True) if parts else _empty(cols)


def pool_curves(curves: pd.DataFrame, min_sites: int = 2) -> pd.DataFrame:
    """Population-weighted pooled curve per arrival year (see module docstring).

    A year is pooled only if >= min_sites sites show it at hour 0. Returns arrival_year, hour,
    cif, lo, hi, sites, n0 (sum of patients at hour 0), at_risk (sum)."""
    out = []
    for year, d in curves.dropna(subset=["n0"]).groupby("arrival_year"):
        sites = sorted(d["site"].unique())
        if len(sites) < min_sites:
            continue
        w = d.drop_duplicates("site").set_index("site")["n0"]
        w = w / w.sum()
        hours = range(int(d["hour"].min()), int(d["hour"].max()) + 1)
        wide = d.pivot_table(index="hour", columns="site", values="cif", dropna=False).reindex(index=hours, columns=sites)
        se = d.pivot_table(index="hour", columns="site", values="se", dropna=False).reindex(index=hours, columns=sites)
        complete = wide.notna().all(axis=1)
        if not complete.iloc[0]:
            continue
        last = complete.index[complete.cummin().to_numpy()].max()
        wide, se = wide.loc[:last], se.loc[:last]
        cif = (wide[sites] * w[sites]).sum(axis=1)
        pse = np.sqrt((se[sites] ** 2 * w[sites] ** 2).sum(axis=1, min_count=len(sites)))
        at_risk = (d.pivot_table(index="hour", columns="site", values="at_risk", dropna=False)
                   .reindex(index=wide.index, columns=sites).sum(axis=1, min_count=len(sites)))
        out.append(pd.DataFrame({"arrival_year": year, "hour": wide.index, "cif": cif.to_numpy(),
                                 "lo": (cif - Z * pse).clip(lower=0).to_numpy(), "hi": (cif + Z * pse).clip(upper=1).to_numpy(),
                                 "sites": len(sites), "n0": int(d.drop_duplicates("site")["n0"].sum()),
                                 "at_risk": at_risk.to_numpy()}))
    cols = ["arrival_year", "hour", "cif", "lo", "hi", "sites", "n0", "at_risk"]
    return pd.concat(out, ignore_index=True) if out else _empty(cols)


def auc_by_site(sites: dict[str, dict[str, pd.DataFrame]]) -> pd.DataFrame:
    """C5a per site in long form, with each year's n (patients at hour 0 from C4a, since C5a's own
    count may be hidden by complementary suppression while its AUC is shown)."""
    rows = []
    for site, t in sites.items():
        if "C5a" not in t:
            continue
        n0 = {}
        if "C4a" in t:
            c = t["C4a"]
            n0 = {str(y): to_number(v) for y, v in c.loc[c["hour"] == 0, ["arrival_year", "at_risk"]].itertuples(index=False)}
        c5 = t["C5a"]
        auc_col = next(c for c in c5.columns if c.startswith("Fever AUC"))
        for _, r in c5.iterrows():
            year = str(r["Arrival year"])
            auc, lo, hi = (to_number(r.get(k)) for k in (auc_col, "95% CI low", "95% CI high"))
            n = to_number(r["Encounters"])
            rows.append({"site": site, "arrival_year": year, "n": n if np.isfinite(n) else n0.get(year, np.nan),
                         "auc": auc, "lo": lo, "hi": hi, "se": (hi - lo) / (2 * Z)})
    cols = ["site", "arrival_year", "n", "auc", "lo", "hi", "se"]
    return pd.DataFrame(rows, columns=cols) if rows else _empty(cols)


def pool_auc(auc: pd.DataFrame, min_sites: int = 2) -> pd.DataFrame:
    """Pooled fever AUC per year = population-weighted mean of the site AUCs (the AUC of the pooled
    mixture curve, since AUC is linear in the curve); SE = sqrt(sum w^2 SE^2)."""
    rows = []
    d = auc[(auc["arrival_year"] != "All years")].dropna(subset=["auc", "n", "se"])
    for year, g in d.groupby("arrival_year"):
        if g["site"].nunique() < min_sites:
            continue
        w = g["n"] / g["n"].sum()
        est = float((w * g["auc"]).sum())
        se = float(np.sqrt((w ** 2 * g["se"] ** 2).sum()))
        rows.append({"arrival_year": year, "sites": g["site"].nunique(), "n": int(g["n"].sum()),
                     "auc": round(est, 2), "lo": round(est - Z * se, 2), "hi": round(est + Z * se, 2)})
    cols = ["arrival_year", "sites", "n", "auc", "lo", "hi"]
    return pd.DataFrame(rows, columns=cols) if rows else _empty(cols)


# ----------------------------------------------------------------------------------------------
# Hazard ratios
# ----------------------------------------------------------------------------------------------

def meta_rows(sites: dict[str, dict[str, pd.DataFrame]], code: str, keys: list[str], hr: str,
              lo: str | None = None, hi: str | None = None) -> pd.DataFrame:
    """Per site and analysis (rows identified by `keys` columns): log HR and SE from the 95% CI.
    Rows a site could not fit (blank HR) are dropped. The count columns (Patients, Events, Deaths)
    and 'Adjusted for' are carried along when the table has them."""
    if lo is None:
        lo = "95% CI low" if hr == "HR" else f"{hr}, 95% CI low"
    if hi is None:
        hi = "95% CI high" if hr == "HR" else f"{hr}, 95% CI high"
    parts = []
    for site, t in sites.items():
        if code not in t:
            continue
        d = t[code]
        if not {hr, lo, hi, *keys} <= set(d.columns):
            continue
        v = d[keys + [c for c in (*COUNTS, "Adjusted for") if c in d]].copy()
        v["site"] = site
        est, l, h = (d[c].map(to_number) for c in (hr, lo, hi))
        v["hr"], v["lo"], v["hi"] = est, l, h
        v["log_hr"] = np.log(est)
        v["se"] = (np.log(h) - np.log(l)) / (2 * Z)
        parts.append(v[np.isfinite(v["log_hr"]) & np.isfinite(v["se"]) & (v["se"] > 0)])
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def meta_analysis(y, se) -> dict:
    """Random-effects meta-analysis of estimates y (log HR) with standard errors se.

    tau^2 by restricted maximum likelihood; 95% CI by Hartung-Knapp-Sidik-Jonkman with t(k-1) and
    the q factor floored at 1; 95% prediction interval with t(k-2) (k >= 3). k = 1 returns the site."""
    y, se = np.asarray(y, float), np.asarray(se, float)
    k = len(y)
    if k == 0:
        return {"k": 0}
    v = se ** 2
    if k == 1:
        return {"k": 1, "est": y[0], "se": se[0], "lo": y[0] - Z * se[0], "hi": y[0] + Z * se[0],
                "tau2": np.nan, "i2": np.nan, "q_p": np.nan, "pi_lo": np.nan, "pi_hi": np.nan}

    def neg_reml(t2):
        w = 1 / (v + t2)
        mu = np.sum(w * y) / np.sum(w)
        return 0.5 * (np.sum(np.log(v + t2)) + np.log(np.sum(w)) + np.sum(w * (y - mu) ** 2))

    t2 = optimize.minimize_scalar(neg_reml, bounds=(0, max(10 * np.var(y) + 10 * v.max(), 1e-8)),
                                  method="bounded", options={"xatol": 1e-10}).x
    if neg_reml(0.0) <= neg_reml(t2):   # the maximum is on the boundary: no between-site variance
        t2 = 0.0
    w = 1 / (v + t2)
    mu = np.sum(w * y) / np.sum(w)
    q_hk = max(1.0, np.sum(w * (y - mu) ** 2) / (k - 1))
    se_mu = np.sqrt(q_hk / np.sum(w))
    tq = stats.t.ppf(0.975, k - 1)
    w0 = 1 / v                                                    # Cochran's Q and I^2 (fixed-effect weights)
    mu0 = np.sum(w0 * y) / np.sum(w0)
    Q = np.sum(w0 * (y - mu0) ** 2)
    i2 = max(0.0, (Q - (k - 1)) / Q) if Q > 0 else 0.0
    pi = (stats.t.ppf(0.975, k - 2) * np.sqrt(t2 + se_mu ** 2)) if k >= 3 else np.nan
    return {"k": k, "est": mu, "se": se_mu, "lo": mu - tq * se_mu, "hi": mu + tq * se_mu, "tau2": t2,
            "i2": i2, "q_p": float(stats.chi2.sf(Q, k - 1)), "pi_lo": mu - pi, "pi_hi": mu + pi}


def _total(g: pd.DataFrame, col: str):
    """Sum of a count column over the sites, or blank when a site hid its count (a partial sum would
    understate the total)."""
    x = g[col].map(to_number)
    return int(x.sum()) if x.notna().all() else pd.NA


def pool_hrs(rows: pd.DataFrame, keys: list[str], min_sites: int = 1) -> pd.DataFrame:
    """Meta-analysis per analysis (groups of `keys`), reported on the HR scale. Analyses shown by
    fewer than `min_sites` sites are left out. Patients / Events are the sums over the sites (blank if
    a site hid its count); 'Adjusted for' says whether the sites adjusted for the same variables."""
    out = []
    for key, g in rows.groupby(keys, sort=False):
        if g["site"].nunique() < min_sites:
            continue
        m = meta_analysis(g["log_hr"], g["se"])
        key = key if isinstance(key, tuple) else (key,)
        counts = {c: _total(g, c) for c in COUNTS if c in g}
        adjusted = {}
        if "Adjusted for" in g:
            _a = g["Adjusted for"].dropna().unique()
            adjusted["Adjusted for"] = _a[0] if len(_a) == 1 else "differs by site (see the per-site table)"
        out.append({**dict(zip(keys, key)), "Sites": m["k"], **counts,
                    "Pooled HR": round(float(np.exp(m["est"])), 3),
                    "95% CI low": round(float(np.exp(m["lo"])), 3), "95% CI high": round(float(np.exp(m["hi"])), 3),
                    "95% prediction low": round(float(np.exp(m["pi_lo"])), 3) if np.isfinite(m["pi_lo"]) else np.nan,
                    "95% prediction high": round(float(np.exp(m["pi_hi"])), 3) if np.isfinite(m["pi_hi"]) else np.nan,
                    "tau²": round(float(m["tau2"]), 4) if np.isfinite(m["tau2"]) else np.nan,
                    "I² (%)": round(100 * float(m["i2"]), 1) if np.isfinite(m["i2"]) else np.nan,
                    "Heterogeneity p": round(float(m["q_p"]), 3) if np.isfinite(m["q_p"]) else np.nan,
                    **adjusted,
                    "Method": "single site" if m["k"] == 1 else "random effects, REML τ², Hartung–Knapp CI"})
    res = pd.DataFrame(out)
    for c in COUNTS:
        if c in res:
            res[c] = res[c].astype("Int64")
    return res
