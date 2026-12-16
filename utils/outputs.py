"""Writing shareable (aggregate-only) outputs.

CLIF small-cell rule: every count that leaves a site must be 0 or >= 11.
Counts of 1-10 are shown as "suppressed (n<11)" (or "<11 (—)" inside n (%)
cells), and statistics computed from fewer than 11 patients are blanked.
write_table() re-checks every table before writing and refuses to write a
table that still contains a 1-10 count.

Complementary suppression: write_tables() first hides any further cell that
would let a reader work out a count of 1-10 by subtraction (e.g. a total minus
the other cells), across all the tables a notebook writes. Those cells show
"suppressed" / "suppressed (—)". Which tables are covered, and why the hourly /
curve tables are not, is described in utils/disclosure_specs.py.
"""

from __future__ import annotations

import json
import platform
import re
import textwrap
from datetime import datetime
from html import escape
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd

from utils import theme  # noqa: F401  (registers + enables the UChicago Altair theme)
from utils.config import StudyConfig

MIN_CELL = 11
SUPPRESSED = "suppressed (n<11)"
SUPPRESSED_NPCT = "<11 (—)"


def is_small(n) -> bool:
    return pd.notna(n) and 0 < n < MIN_CELL


# ---------------------------------------------------------------------------
# Number formatting (matches the Hs-cTnT output style)
# ---------------------------------------------------------------------------

def fmt_count(n) -> str:
    if pd.isna(n):
        return "—"
    return SUPPRESSED if is_small(n) else f"{int(n):,}"


def fmt_n_pct(n, denom, digits: int = 1) -> str:
    if is_small(n):
        return SUPPRESSED_NPCT
    if not denom:
        return f"{int(n):,} (—)"
    return f"{int(n):,} ({100 * n / denom:.{digits}f}%)"


def fmt_median_iqr(values: pd.Series, digits: int = 1) -> str:
    v = pd.Series(values).dropna()
    if len(v) == 0:
        return "—"
    if len(v) < MIN_CELL:
        return SUPPRESSED
    q1, med, q3 = np.percentile(v, [25, 50, 75])
    return f"{med:.{digits}f} [{q1:.{digits}f}–{q3:.{digits}f}]"


def fmt_p(p) -> str:
    if pd.isna(p):
        return ""
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def suppress_small(df: pd.DataFrame, count_cols: list[str], value_cols: list[str]) -> pd.DataFrame:
    """Blank counts of 1-10 and the statistics derived from them (numeric tables)."""
    out = df.copy()
    mask = out[count_cols].apply(lambda c: c.between(1, MIN_CELL - 1)).any(axis=1)
    out[count_cols + value_cols] = out[count_cols + value_cols].astype(float)
    out.loc[mask, count_cols + value_cols] = np.nan
    out["note"] = np.where(mask, SUPPRESSED, "")
    return out


# ---------------------------------------------------------------------------
# Safety check + writers
# ---------------------------------------------------------------------------

# Columns whose numbers are counts of patients, events or records (checked for 1-10 even without "n (%)").
_COUNT_NAME = re.compile(r"(^n$|^n_|_n$|^n\b|count|patients|at_risk|events|encounters|deaths|died"
                         r"|^readings(,|$)|^rows$|^orders$)", re.I)
_LEADING_INT = re.compile(r"^\s*(\d[\d,]*)\s*(\(|$)")


def small_cell_violations(df: pd.DataFrame) -> list[str]:
    """List of 'column: value' cells that look like a 1-10 count."""
    bad = []
    for col in df.columns:
        count_like = bool(_COUNT_NAME.search(str(col)))
        s = df[col]
        if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
            if count_like:
                hits = s[(s >= 1) & (s < MIN_CELL) & (s == s.round())]
                bad += [f"{col}: {v}" for v in hits.head(3)]
            continue
        for v in s.dropna().astype(str):
            m = _LEADING_INT.match(v)
            if m and (m.group(2) == "(" or count_like):
                n = int(m.group(1).replace(",", ""))
                if 1 <= n < MIN_CELL:
                    bad.append(f"{col}: {v}")
    return bad


def write_table(cfg: StudyConfig, df: pd.DataFrame, name: str) -> Path:
    bad = small_cell_violations(df)
    if bad:
        raise ValueError(f"Refusing to write {name}: unsuppressed counts 1-10 found: {bad[:5]}")
    path = cfg.final_dir / f"{cfg.file_prefix}_{name}.csv"
    df.to_csv(path, index=False)
    return path


def protect_tables(tables: dict[str, pd.DataFrame], public: dict | None = None) -> dict[str, pd.DataFrame]:
    """Complementary suppression over one notebook's tables (name -> table, names as written,
    e.g. '06a_table1_by_survival'). public: counts published by other notebooks, at least
    {"N": analysis-cohort size}. Use the returned tables for the files AND for any figure
    drawn from them."""
    from utils.disclosure_specs import protect_tables as _protect

    return _protect(tables, public)


def write_tables(cfg: StudyConfig, tables: dict[str, pd.DataFrame], public: dict | None = None) -> list[Path]:
    """protect_tables(), then write_table() for each table."""
    return [write_table(cfg, df, name) for name, df in protect_tables(tables, public).items()]


def write_svg(cfg: StudyConfig, chart_or_svg, name: str) -> Path:
    path = cfg.final_dir / f"{cfg.file_prefix}_{name}.svg"
    if isinstance(chart_or_svg, str):
        path.write_text(chart_or_svg, encoding="utf-8")
    else:  # an Altair chart; vl-convert renders it without a browser
        chart_or_svg.save(str(path), format="svg")
    return path


def update_manifest(cfg: StudyConfig, notebook: str, written: list[Path]) -> Path:
    """Record what produced each shared file (versions + settings, no data paths)."""
    path = cfg.final_dir / f"{cfg.file_prefix}_run_manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    manifest[notebook] = {
        "run_at": datetime.now().isoformat(timespec="seconds"),
        "python": platform.python_version(),
        "clifpy": version("clifpy"),
        "clif_version": "2.1",
        "settings": cfg.public_settings(),
        "synthetic_data": cfg.is_synthetic,
        "files": sorted(p.name for p in written),
    }
    path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return path


def synthetic_banner(cfg: StudyConfig):
    import marimo as mo

    if not cfg.is_synthetic:
        return mo.md("")
    return mo.callout(
        mo.md(
            "**SYNTHETIC STAND-IN — NOT OHCA — NOT STUDY RESULTS.** "
            "This run uses the CLIF synthetic data set and a post-arrest-like stand-in cohort "
            "(the synthetic data has no cardiac-arrest codes). Outputs go to "
            "`output/synthetic_demo/` with a `SYNTHETIC_` prefix."
        ),
        kind="danger",
    )


# ---------------------------------------------------------------------------
# Cohort flow diagram (SVG, same look as the Hs-cTnT diagram)
# ---------------------------------------------------------------------------

def flow_diagram_svg(boxes: list[dict]) -> str:
    """boxes: [{"kind": "main"|"exclude", "title": str, "lines": [str, ...]}, ...]

    Main boxes stack down the left; each exclusion box sits to the right of
    the arrow between the main boxes before and after it.
    """
    width, box_w, main_x, excl_x = 742, 330, 16, 396
    line_h, pad_top, gap = 18, 23.5, 24
    wrap = 46
    spine_x = main_x + box_w / 2
    parts, y, prev_main_bottom = [], 16, None

    def box_height(b):
        n = 1 + sum(len(textwrap.wrap(l, wrap)) or 1 for l in b["lines"])
        return 20 + n * line_h

    def text_block(b, x, y0, anchor):
        tx = x + box_w / 2 if anchor == "middle" else x + 10
        rows = [(b["title"], 700)] + [
            (w, 400) for l in b["lines"] for w in (textwrap.wrap(l, wrap) or [""])
        ]
        return "".join(
            f'<text x="{tx:.1f}" y="{y0 + pad_top + i * line_h:.1f}" text-anchor="{anchor}" '
            f'font-weight="{fw}">{escape(t)}</text>'
            for i, (t, fw) in enumerate(rows)
        )

    for b in boxes:
        h = box_height(b)
        if b["kind"] == "main":
            if prev_main_bottom is not None:
                parts.append(
                    f'<line x1="{spine_x}" y1="{prev_main_bottom}" x2="{spine_x}" y2="{y}" '
                    f'stroke="{theme.DARK_GREYSTONE}" stroke-width="1.2" marker-end="url(#flow-arrow)"/>'
                )
            parts.append(
                f'<rect x="{main_x}" y="{y}" width="{box_w}" height="{h}" rx="6" '
                f'fill="{theme.WHITE}" stroke="{theme.MAROON}" stroke-width="1.6"/>'
            )
            parts.append(text_block(b, main_x, y, "middle"))
            prev_main_bottom = y + h
        else:
            mid = y + h / 2
            parts.append(
                f'<line x1="{spine_x}" y1="{mid}" x2="{excl_x}" y2="{mid}" '
                f'stroke="{theme.DARK_GREYSTONE}" stroke-width="1.2" marker-end="url(#flow-arrow)"/>'
            )
            parts.append(
                f'<rect x="{excl_x}" y="{y}" width="{box_w}" height="{h}" rx="6" '
                f'fill="{theme.WHITE}" stroke="{theme.GREYSTONE}" stroke-width="1.2"/>'
            )
            parts.append(text_block(b, excl_x, y, "start"))
        y += h + gap

    height = y
    return (
        '<?xml version="1.0" encoding="UTF-8"?>'
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" style="max-width:100%;height:auto" '
        f'font-family="Helvetica, Arial, sans-serif" font-size="13" fill="{theme.BLACK}">'
        '<defs><marker id="flow-arrow" viewBox="0 0 10 10" refX="10" refY="5" markerWidth="7" '
        f'markerHeight="7" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="{theme.DARK_GREYSTONE}"/></marker></defs>'
        f'<rect width="100%" height="100%" fill="{theme.WHITE}"/>' + "".join(parts) + "</svg>"
    )


# ---------------------------------------------------------------------------
# Styled copy of a folder's tables (UChicago colours), for reading / pasting into Word
# ---------------------------------------------------------------------------

def write_tables_html(folder: Path, prefix: str, max_rows: int = 300) -> Path | None:
    """One HTML file with every '{prefix}_*.csv' in `folder`, styled in UChicago colours.

    Built from the CSV files as written (already small-cell protected), so it shows exactly
    the same values. Long curve / hourly tables (> max_rows rows) are listed, not copied.
    Re-checks every table and refuses to write if a 1-10 count appears.
    """
    from utils.theme import TABLE_CSS

    folder = Path(folder)
    csvs = sorted(folder.glob(f"{prefix}_*.csv"))
    if not csvs:
        return None
    sections, skipped, kept = [], [], []
    for f in csvs:
        df = pd.read_csv(f, dtype=str, keep_default_na=False)
        name = f.stem.removeprefix(f"{prefix}_")
        if len(df) > max_rows:
            skipped.append(f"{escape(f.name)} ({len(df):,} rows)")
            continue
        bad = small_cell_violations(df)
        if bad:
            raise ValueError(f"Refusing to style {f.name}: counts 1-10 found: {bad[:5]}")
        kept.append(name)
        sections.append(f'<h2 id="{escape(name)}">{escape(name)}</h2>'
                        + df.to_html(index=False, border=0, escape=True, na_rep=""))
    toc = "".join(f'<li><a href="#{escape(n)}">{escape(n)}</a></li>' for n in kept)
    note = (f"<p class='note'>Styled copy of the {len(csvs)} CSV tables in this folder (same values; "
            "cells hidden for privacy read \"suppressed\" as in the CSVs). Generated "
            f"{datetime.now().isoformat(timespec='minutes')}.</p>")
    if skipped:
        note += "<p class='note'>Long tables not copied here (open the CSV): " + "; ".join(skipped) + ".</p>"
    path = folder / f"{prefix}_tables.html"
    path.write_text(
        f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>{escape(prefix)} tables</title>"
        f"<style>{TABLE_CSS}</style></head><body><h1>{escape(prefix)} — tables ({escape(folder.name)})</h1>"
        f"{note}<ul>{toc}</ul>{''.join(sections)}</body></html>", encoding="utf-8")
    return path
