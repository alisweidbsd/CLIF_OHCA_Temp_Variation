"""Load config/config.json and decide where outputs go.

Two output areas exist on purpose:
  * intermediate  - patient-level working files passed between notebooks.
                    Local only; never shared, never committed (output/intermediate_phi/).
  * final         - aggregate tables/figures with every count >= 11. This is the only
                    folder a site sends back (output/final_no_phi/), one subfolder per part:
                        00-10_main_study/            notebooks 00-10
                        11_temperature_measurement/  notebook 11 (B5-B9)
                        12_fever_by_year/            notebook 12 (C4, C5)
                        D1_data_quality/             code/D1_data_quality_checks.py

Synthetic runs write to output/synthetic_demo/ with a SYNTHETIC_ prefix so a
development result can never be mistaken for (or mixed with) study output.

Sensitivity runs can pass settings on top of config.json through
load_config(overrides=...) or the environment variable OHCA_CONFIG_OVERRIDES (JSON),
including their own output folders, so they never overwrite the main outputs.
The standard pipeline sets neither.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field, replace
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = PROJECT_ROOT / "config" / "config.json"
ENV_CONFIG_PATH = "OHCA_CONFIG_PATH"            # optional: read this config file instead
ENV_CONFIG_OVERRIDES = "OHCA_CONFIG_OVERRIDES"  # optional: JSON of settings that replace the file's

# Shared output subfolders, one per part of the analysis (see the module docstring).
OUTPUT_PARTS = {
    "main": "00-10_main_study",
    "11": "11_temperature_measurement",
    "12": "12_fever_by_year",
    "D1": "D1_data_quality",
}

COHORT_MODES = ("ohca_icd", "synthetic_standin")
TIME_ZERO_RULES = ("ed_or_first_vital", "adt_ed")  # see utils/time_zero.py
ANALYSIS_COHORTS = ("primary", "expanded")


@dataclass(frozen=True)
class StudyConfig:
    site_name: str
    data_directory: Path
    timezone: str
    cohort_mode: str
    analysis_cohort: str
    include_osh_transfers: bool
    require_imv_primary: bool
    temp_c_bounds: tuple[float, float]
    fever_threshold_c: float
    landmark_hours: tuple[int, ...]
    bootstrap_reps: int
    seed: int
    trial_dates: tuple[dict, ...] = field(default_factory=tuple)
    nadir_cut_c: float = 34.0
    # Window (hours after ED arrival) for the temperature-based TTM proxies: nadir <= nadir_cut_c
    # and >= 6 hourly medians <= 34 C. The study uses 48 (study decision 2026-11-11; 24 before);
    # sensitivity runs may use e.g. 12 or 24.
    ttm_proxy_window_h: int = 48
    # Notebook 08: also compare survival by the TTM proxy (>= 6 hourly medians <= 34 C in the
    # TTM-proxy window), next to the nadir. On for the study since 2026-11-11 (before: nadir only).
    km_sustained_proxy: bool = True
    # Fever rule: True = reading >= fever_threshold_c (study: >= 38.0 C, decided 2026-11-05);
    # False = reading > it (TTM2 style, > 37.7 C).
    fever_inclusive: bool = True
    # Time zero: ED arrival timestamp or first vital sign, whichever is first (vital counts if charted no
    # more than time_zero_vital_lookback_min before the timestamp). 'adt_ed' = ADT timestamp only (pre-2026-11-05).
    time_zero_rule: str = "ed_or_first_vital"
    time_zero_vital_lookback_min: int = 60
    # Output folders for sensitivity runs; None = the standard folders under output/.
    final_dir_override: Path | None = None
    intermediate_dir_override: Path | None = None
    # Which part of the analysis is writing (a key of OUTPUT_PARTS); see for_part().
    output_part: str = "main"

    @property
    def is_synthetic(self) -> bool:
        return self.cohort_mode == "synthetic_standin"

    @property
    def nadir_cut_label(self) -> str:
        """Nadir cutoff as text for labels, e.g. '34' or '36'."""
        return f"{self.nadir_cut_c:g}"

    @property
    def fever_op(self) -> str:
        return "≥" if self.fever_inclusive else ">"

    @property
    def fever_label(self) -> str:
        """Fever rule as text for labels, e.g. '> 37.7 °C' or '≥ 38 °C'."""
        return f"{self.fever_op} {self.fever_threshold_c:g} °C"

    @property
    def ttm_window_label(self) -> str:
        """TTM-proxy window as text for labels, e.g. '0–48 h'."""
        return f"0–{self.ttm_proxy_window_h} h"

    @property
    def file_prefix(self) -> str:
        # Shared files are named {SITE}_NNx_descriptor; synthetic runs use SYNTHETIC.
        return "SYNTHETIC" if self.is_synthetic else self.site_name

    @property
    def intermediate_dir(self) -> Path:
        if self.intermediate_dir_override is not None:
            path = self.intermediate_dir_override
        else:
            sub = "synthetic_demo/intermediate" if self.is_synthetic else "intermediate_phi"
            path = PROJECT_ROOT / "output" / sub
        path.mkdir(parents=True, exist_ok=True)
        return path

    @property
    def final_root(self) -> Path:
        """The one folder a site sends back (aggregate files only), holding one subfolder per part."""
        if self.final_dir_override is not None:
            return self.final_dir_override
        sub = "synthetic_demo/final" if self.is_synthetic else "final_no_phi"
        return PROJECT_ROOT / "output" / sub

    @property
    def final_dir(self) -> Path:
        """Where this part writes its shared files: final_root / OUTPUT_PARTS[output_part].
        Notebooks 11 and 12 also read the main study's files from load_config().final_dir."""
        path = self.final_root / OUTPUT_PARTS[self.output_part]
        path.mkdir(parents=True, exist_ok=True)
        return path

    def for_part(self, part: str) -> "StudyConfig":
        """Same settings, shared files written to another part's subfolder (e.g. "11")."""
        if part not in OUTPUT_PARTS:
            raise ValueError(f"unknown output part {part!r}; expected one of {list(OUTPUT_PARTS)}")
        return replace(self, output_part=part)

    def public_settings(self) -> dict:
        """Settings safe to write into shared outputs (no file paths)."""
        settings = {
            "site_name": self.site_name,
            "cohort_mode": self.cohort_mode,
            "analysis_cohort": self.analysis_cohort,
            "include_osh_transfers": self.include_osh_transfers,
            "require_imv_primary": self.require_imv_primary,
            "temp_c_bounds": list(self.temp_c_bounds),
            "fever_threshold_c": self.fever_threshold_c,
            "fever_inclusive": self.fever_inclusive,
            "time_zero_rule": self.time_zero_rule,
            "time_zero_vital_lookback_min": self.time_zero_vital_lookback_min,
            "nadir_cut_c": self.nadir_cut_c,
            "ttm_proxy_window_h": self.ttm_proxy_window_h,
            "landmark_hours": list(self.landmark_hours),
            "bootstrap_reps": self.bootstrap_reps,
            "seed": self.seed,
            "timezone": self.timezone,
        }
        if self.km_sustained_proxy:  # listed only when on, so other runs' manifests stay as they were
            settings["km_sustained_proxy"] = True
        return settings


def era_labels(trial_dates: tuple[dict, ...]) -> list[str]:
    """Ordered era names: 'Before <first trial>', then 'After <trial>' for each."""
    return [f"Before {trial_dates[0]['label']}"] + [f"After {t['label']}" for t in trial_dates]


def assign_era(local_dates: pd.Series, trial_dates: tuple[dict, ...]) -> pd.Series:
    """Practice era of each ED arrival = the most recent trial published on or before it.

    local_dates: arrival timestamps already converted to the site's time zone.
    """
    labels = era_labels(trial_dates)
    day = local_dates.dt.tz_localize(None).dt.normalize()
    cuts = pd.to_datetime([t["date"] for t in trial_dates])
    idx = np.searchsorted(cuts.to_numpy(), day.to_numpy(), side="right")
    return pd.Series(pd.Categorical.from_codes(idx, categories=labels, ordered=True), index=local_dates.index)


def _project_path(value) -> Path | None:
    """Folder setting: absolute, ~-relative, or relative to the project root."""
    if value in (None, ""):
        return None
    p = Path(value).expanduser()
    return p if p.is_absolute() else PROJECT_ROOT / p


def load_config(path: Path | str | None = None, overrides: dict | None = None) -> StudyConfig:
    """Read the study settings.

    path:      config file; default $OHCA_CONFIG_PATH if set, else config/config.json.
    overrides: settings that replace the file's values (sensitivity runs only). Settings in
               $OHCA_CONFIG_OVERRIDES (JSON) are applied first, then these. Extra keys
               understood here: ttm_proxy_window_h, fever_inclusive, km_sustained_proxy,
               final_dir, intermediate_dir.
    """
    path = Path(path or os.environ.get(ENV_CONFIG_PATH) or CONFIG_PATH)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Copy config/config_template.json to config/config.json "
            "and fill in your site's values."
        )
    raw = {k: v for k, v in json.loads(path.read_text(encoding="utf-8")).items() if not k.startswith("_")}
    raw.update(json.loads(os.environ.get(ENV_CONFIG_OVERRIDES) or "{}"))
    raw.update(overrides or {})

    cfg = StudyConfig(
        site_name=str(raw["site_name"]).strip(),
        data_directory=Path(raw["data_directory"]).expanduser(),
        timezone=raw["timezone"],
        cohort_mode=raw["cohort_mode"],
        analysis_cohort=raw.get("analysis_cohort", "primary"),
        include_osh_transfers=bool(raw["include_osh_transfers"]),
        require_imv_primary=bool(raw["require_imv_primary"]),
        temp_c_bounds=(float(raw["temp_c_bounds"][0]), float(raw["temp_c_bounds"][1])),
        fever_threshold_c=float(raw["fever_threshold_c"]),
        nadir_cut_c=float(raw.get("nadir_cut_c", 34)),
        landmark_hours=tuple(int(h) for h in raw["landmark_hours"]),
        bootstrap_reps=int(raw["bootstrap_reps"]),
        seed=int(raw["seed"]),
        trial_dates=tuple(sorted(raw.get("trial_dates", []), key=lambda d: d["date"])),
        ttm_proxy_window_h=int(raw.get("ttm_proxy_window_h", 48)),
        km_sustained_proxy=bool(raw.get("km_sustained_proxy", True)),
        fever_inclusive=bool(raw.get("fever_inclusive", True)),
        time_zero_rule=str(raw.get("time_zero_rule", "ed_or_first_vital")),
        time_zero_vital_lookback_min=int(raw.get("time_zero_vital_lookback_min", 60)),
        final_dir_override=_project_path(raw.get("final_dir")),
        intermediate_dir_override=_project_path(raw.get("intermediate_dir")),
    )

    # Fail early with a clear message rather than deep inside a notebook.
    if not re.fullmatch(r"[A-Z0-9]+", cfg.site_name):
        # The audit (D2) and the coordinating center find shared files by this prefix:
        # <SITE>_<code>_..., so it must be capital letters and digits only.
        raise ValueError(f"site_name must be capital letters and digits only (e.g. 'UCMC', 'RUSH1'), "
                         f"got {cfg.site_name!r}.")
    if cfg.cohort_mode not in COHORT_MODES:
        raise ValueError(f"cohort_mode must be one of {COHORT_MODES}, got {cfg.cohort_mode!r}.")
    if cfg.analysis_cohort not in ANALYSIS_COHORTS:
        raise ValueError(f"analysis_cohort must be one of {ANALYSIS_COHORTS}.")
    if not cfg.data_directory.is_dir():
        raise FileNotFoundError(f"data_directory does not exist: {cfg.data_directory}")
    ZoneInfo(cfg.timezone)  # raises if the zone name is invalid
    lo, hi = cfg.temp_c_bounds
    if not lo < hi:
        raise ValueError("temp_c_bounds must be [lower, upper] with lower < upper.")
    if not lo < cfg.nadir_cut_c < cfg.fever_threshold_c:
        raise ValueError("nadir_cut_c must lie between the lower temp_c_bounds value and fever_threshold_c.")
    if max(cfg.landmark_hours) > 72:
        raise ValueError("landmark_hours above 72 are not supported (temperature is read for 0-72 h).")
    if not {24, 72} <= set(cfg.landmark_hours):
        raise ValueError("landmark_hours must include 24 and 72 (notebooks 09, 10 and 12 use them); "
                         "other landmarks up to 72 h may be added.")
    if cfg.time_zero_rule not in TIME_ZERO_RULES:
        raise ValueError(f"time_zero_rule must be one of {TIME_ZERO_RULES}, got {cfg.time_zero_rule!r}.")
    if not 0 <= cfg.time_zero_vital_lookback_min <= 24 * 60:
        raise ValueError("time_zero_vital_lookback_min must be 0-1440 minutes.")
    if not 6 <= cfg.ttm_proxy_window_h <= 72:
        raise ValueError("ttm_proxy_window_h must be 6-72 h (the sustained proxy needs 6 hours; "
                         "temperature is read for 0-72 h).")
    return cfg
