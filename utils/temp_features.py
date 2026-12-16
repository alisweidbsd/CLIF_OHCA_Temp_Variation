"""Temperature metrics, computed per patient encounter.

Input is a long table of cleaned temperature readings with columns:
    encounter_id, hours (since ED arrival), vital_value (deg C)

Definitions (written out so every site computes exactly the same thing):

* Hourly bin       readings in [h, h+1) hours after ED arrival; each bin is
                   summarised by its median. Binning stops frequent charting
                   (e.g. every 15 min during active cooling) from dominating
                   the variability metrics.
* SD / CV          standard deviation of a patient's hourly medians, and SD as a
                   % of their mean. Needs >= 3 hourly bins.
* ARV (deg C/h)    time-weighted average real variability: total absolute change
                   between consecutive hourly medians divided by total hours
                   elapsed between them = sum|x[k+1]-x[k]| / sum(t[k+1]-t[k]).
                   Gaps without readings therefore count as elapsed time.
* Raw SD           SD of all individual readings (for comparison only).
* Nadir            lowest reading in the TTM-proxy window (study: 0-48 h,
                   config ttm_proxy_window_h), and the hour it occurred.
* Fever            a reading at or above the threshold with inclusive=True (study:
                   >= 38.0 C, config fever_inclusive = true); with inclusive=False, a
                   reading strictly above it (TTM2 style, > 37.7 C).
* Time in band     % of a patient's hourly medians in each temperature band.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

MIN_HOURS_FOR_VARIABILITY = 3


def hourly_bins(temps: pd.DataFrame, end_h: float) -> pd.DataFrame:
    t = temps[(temps["hours"] >= 0) & (temps["hours"] < end_h)].dropna(subset=["vital_value"])
    t = t.assign(hour=np.floor(t["hours"]).astype(int))
    g = t.groupby(["encounter_id", "hour"])["vital_value"]
    return g.agg(median="median", min="min", max="max", n="size").reset_index()


def _arv(hours: np.ndarray, values: np.ndarray) -> float:
    if len(values) < 2:
        return np.nan
    elapsed = np.diff(hours).sum()
    return float(np.abs(np.diff(values)).sum() / elapsed)


def variability_metrics(temps: pd.DataFrame, end_h: float) -> pd.DataFrame:
    """SD, CV, ARV of hourly medians plus raw-reading SD and charting density."""
    hourly = hourly_bins(temps, end_h).sort_values(["encounter_id", "hour"])
    per_patient = hourly.groupby("encounter_id").agg(
        n_hours=("hour", "size"),
        first_hour=("hour", "min"),
        last_hour=("hour", "max"),
        mean_c=("median", "mean"),
        sd_c=("median", "std"),
    )
    per_patient["arv_c_per_h"] = hourly.groupby("encounter_id").apply(
        lambda d: _arv(d["hour"].to_numpy(float), d["median"].to_numpy(float)), include_groups=False
    )
    per_patient["cv_pct"] = per_patient["sd_c"] / per_patient["mean_c"] * 100
    too_few = per_patient["n_hours"] < MIN_HOURS_FOR_VARIABILITY
    per_patient.loc[too_few, ["sd_c", "cv_pct", "arv_c_per_h"]] = np.nan

    raw = temps[(temps["hours"] >= 0) & (temps["hours"] < end_h)].dropna(subset=["vital_value"])
    raw_stats = raw.groupby("encounter_id")["vital_value"].agg(n_readings="size", raw_sd_c="std")
    out = per_patient.join(raw_stats)
    observed_hours = out["last_hour"] - out["first_hour"] + 1
    out["readings_per_hour"] = out["n_readings"] / observed_hours
    return out.drop(columns=["first_hour", "last_hour"]).reset_index()


def nadir(temps: pd.DataFrame, end_h: float = 24, start_h: float = 0) -> pd.DataFrame:
    """Lowest kept reading in [start_h, end_h) h (earliest on ties) and its hour."""
    t = temps[(temps["hours"] >= start_h) & (temps["hours"] < end_h)].dropna(subset=["vital_value"])
    t = t.sort_values(["encounter_id", "vital_value", "hours"])
    first_min = t.groupby("encounter_id").head(1)
    return first_min.rename(columns={"vital_value": "nadir_c", "hours": "hours_to_nadir"})[
        ["encounter_id", "nadir_c", "hours_to_nadir"]
    ].reset_index(drop=True)


def is_fever(values: pd.Series, threshold: float, inclusive: bool = False) -> pd.Series:
    """Fever rule: value > threshold, or value >= threshold when inclusive."""
    return values >= threshold if inclusive else values > threshold


def time_to_first_fever(
    temps: pd.DataFrame, followup_end_h: pd.Series, threshold: float, max_h: float = 72,
    inclusive: bool = False,
) -> pd.DataFrame:
    """Hours to the first fever reading (see is_fever).

    followup_end_h: hours from ED arrival to discharge or death, indexed by
    encounter_id. Patients without fever are censored at the earlier of
    that time and max_h.
    """
    febrile = temps[is_fever(temps["vital_value"], threshold, inclusive) & (temps["hours"] >= 0)]
    first = febrile.groupby("encounter_id")["hours"].min().reindex(followup_end_h.index)
    end = followup_end_h.clip(upper=max_h)
    event = (first <= end).fillna(False).astype(bool)
    return pd.DataFrame({
        "encounter_id": followup_end_h.index,
        "fever_event": event.to_numpy(),
        "fever_time_h": np.where(event, first, end),
    }).reset_index(drop=True)


def sustained_low(
    hourly: pd.DataFrame, max_c: float = 34, min_hours: int = 6, end_h: int = 24, start_h: int = 0
) -> pd.Series:
    """Deliberate-cooling proxy: >= min_hours hourly medians <= max_c in [start_h, end_h) h.

    Returns True per encounter_id that qualifies; callers reindex to their
    cohort with fill_value=False.
    """
    low = hourly[(hourly["hour"] >= start_h) & (hourly["hour"] < end_h) & (hourly["median"] <= max_c)]
    counts = low.groupby("encounter_id").size()
    return counts[counts >= min_hours].astype(bool).rename("sustained_low")


def band_labels(threshold: float, inclusive: bool = False) -> list[str]:
    top = f"≥{threshold:g}" if inclusive else f">{threshold:g}"
    return ["<32", "32–34", "34–36", "36–37.5", f"37.5–{threshold:g}", top]


def temperature_band(values: pd.Series, threshold: float, inclusive: bool = False) -> pd.Series:
    if threshold < 37.5:
        raise ValueError("fever threshold must be >= 37.5 C for these bands")
    labels = band_labels(threshold, inclusive)
    v = values.to_numpy(float)
    fever = is_fever(v, threshold, inclusive)
    conditions = [v < 32, v < 34, v < 36, v < 37.5, ~fever & (v >= 37.5), fever]
    return pd.Series(np.select(conditions, labels, default=None), index=values.index)


def time_in_band(hourly: pd.DataFrame, threshold: float, inclusive: bool = False) -> pd.DataFrame:
    """% of each patient's hourly medians falling in each band (wide table)."""
    labels = band_labels(threshold, inclusive)
    h = hourly.assign(band=temperature_band(hourly["median"], threshold, inclusive))
    pct = pd.crosstab(h["encounter_id"], h["band"], normalize="index") * 100
    pct = pct.reindex(columns=labels, fill_value=0.0)
    pct.columns = [f"pct_time_{c}" for c in pct.columns]
    return pct.reset_index()


def landmark_frame(
    df: pd.DataFrame, landmark_h: float, horizon_h: float = 30 * 24
) -> pd.DataFrame:
    """Survival data starting at a landmark.

    df needs: encounter_id, event_h (hours from ED arrival to the outcome event,
    NaN if none), discharge_h (hours to hospital discharge).

    * Event at/before the landmark -> excluded ("event before landmark").
    * Discharged at/before the landmark -> excluded ("discharged before landmark"), whatever
      happens to them later (their temperature window is incomplete; keeping only those who
      later die, as a 30-day outcome would, makes inclusion depend on the outcome).
    * Kept = alive and in hospital at the landmark. Discharged alive later without an event ->
      event-free through the horizon.
    Returns (all rows with an lm_excluded reason, kept rows with lm_time_h =
    hours after the landmark and lm_event = True/False).
    """
    event_before = df["event_h"].le(landmark_h)
    discharged_before = ~event_before & df["discharge_h"].le(landmark_h)
    out = df.copy()
    out["lm_excluded"] = np.select(
        [event_before, discharged_before], ["event before landmark", "discharged before landmark"],
        default="",
    )
    kept = out[out["lm_excluded"] == ""].copy()
    kept["lm_event"] = kept["event_h"].le(horizon_h)
    kept["lm_time_h"] = np.where(kept["lm_event"], kept["event_h"], horizon_h) - landmark_h
    return out, kept.reset_index(drop=True)


def tertiles(values: pd.Series) -> pd.Series:
    """Equal-sized thirds (ties broken by order) labelled T1 lowest .. T3 highest."""
    labels = ["T1 (lowest)", "T2", "T3 (highest)"]
    ranked = values.rank(method="first")
    out = pd.Series(pd.NA, index=values.index, dtype="object")
    ok = values.notna()
    out[ok] = pd.qcut(ranked[ok], 3, labels=labels).astype(str)
    return out


def bootstrap_hourly_median(
    hourly: pd.DataFrame, groups: pd.Series, reps: int, seed: int, max_h: int = 72
) -> pd.DataFrame:
    """Median of patients' hourly medians, per group and hour, with 95% CI.

    CI: resample patients with replacement `reps` times (a fixed `seed`
    makes it reproducible) and take the 2.5th/97.5th percentiles.
    groups: label per encounter_id (index = encounter_id).
    """
    rows = []
    hours = np.arange(max_h)
    for label, ids in groups.dropna().groupby(groups.dropna()).groups.items():
        m = (
            hourly[hourly["encounter_id"].isin(ids)]
            .pivot(index="encounter_id", columns="hour", values="median")
            .reindex(columns=hours)
            .to_numpy(float)
        )
        rng = np.random.default_rng(seed)
        n_pat = m.shape[0]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN hours
            point = np.nanmedian(m, axis=0)
            boot = np.empty((reps, len(hours)))
            for r in range(reps):
                boot[r] = np.nanmedian(m[rng.integers(0, n_pat, n_pat)], axis=0)
            lo, hi = np.nanpercentile(boot, [2.5, 97.5], axis=0)
        n = (~np.isnan(m)).sum(axis=0)
        rows.append(pd.DataFrame({
            "group": label, "hour": hours, "n": n, "median": point, "ci_low": lo, "ci_high": hi,
        }))
    return pd.concat(rows, ignore_index=True)
