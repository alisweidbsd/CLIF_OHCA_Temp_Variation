"""University of Chicago colours and the study's colour rules for every figure (and styled table).

Hex values: UChicago web brand palette (websites.uchicago.edu/policies-standards/
web-brand-identity-guidelines, contrast-tool list; creative.uchicago.edu/color-system).
Maroon is the dominant brand colour; the secondary colours are used as accents.

Colour rules (study decision 2026-11-11 -- "hot vs cool"):
  * TTM / cooled (TTM proxy, nadir <= 34 C, continuous paralytic)  -> LAKE (blue)
  * not TTM / not cooled                                           -> MAROON (red)
  * survived -> FOREST, died -> BLACK, all patients -> DARK_GREYSTONE
  * fever -> BRICK, no fever -> DARK_GREYSTONE
  * arrival years -> YEAR_COLORS in calendar order (always the same year, same colour)
  * anything else categorical -> CATEGORICAL in fixed order (never cycled)
Pairs were checked with the dataviz skill's palette checks (colour-blind and normal-vision
separation, contrast on white). Seven years cannot all be told apart pairwise in any brand
palette, so year charts also label each line / use one panel per year.

Importing this module registers and enables the Altair theme "uchicago" (utils.outputs imports
it, so every notebook that writes figures gets it).
"""

from __future__ import annotations

import re

import altair as alt

# --- UChicago palette -------------------------------------------------------------------------
MAROON = "#800000"
LIGHT_GREYSTONE = "#D9D9D9"
GREYSTONE = "#A6A6A6"
DARK_GREYSTONE = "#737373"
BRICK = "#A4343A"
LIGHT_BRICK = "#B46A55"
TERRACOTTA = "#DE7C00"
GOLDENROD = "#EAAA00"
DARK_GOLDENROD = "#CC8A00"
IVY = "#789D4A"
LIGHT_IVY = "#A9C47F"
FOREST = "#275D38"
LIGHT_LAKE = "#3EB1C8"
LAKE = "#007396"
DARK_LAKE = "#002A3A"
VIOLET = "#59315F"
DARK_VIOLET = "#41273B"
BLACK = "#000000"
WHITE = "#FFFFFF"

# --- Study colour roles -----------------------------------------------------------------------
TTM_COLOR, NOT_TTM_COLOR = LAKE, MAROON
SURVIVED_COLOR, DIED_COLOR, ALL_PATIENTS_COLOR = FOREST, BLACK, DARK_GREYSTONE
FEVER_COLOR, NO_FEVER_COLOR = BRICK, DARK_GREYSTONE
INK = BLACK                 # medians, "All years" reference lines, text
MUTED = DARK_GREYSTONE      # secondary text, reference rules
REFERENCE_COLOR = DARK_GREYSTONE  # trial-date lines and labels
FEVER_LINE_COLOR = BRICK          # dashed fever-threshold line
HYPOTHERMIA_BAND = LIGHT_LAKE     # 32-34 C shading (drawn with opacity)
NORMOTHERMIA_BAND = LIGHT_IVY     # 36-37.5 C shading (drawn with opacity)
BAR_COLOR = MAROON                # single-series bars / lines
CATEGORICAL = [DARK_GOLDENROD, FOREST, VIOLET, BRICK, LIGHT_LAKE, TERRACOTTA, DARK_LAKE, IVY]
YEAR_COLORS = [MAROON, LIGHT_LAKE, DARK_VIOLET, TERRACOTTA, DARK_LAKE, GOLDENROD, VIOLET, IVY]
# Cold -> hot (diverging, neutral greystone midpoint): heatmaps of temperature.
TEMPERATURE_RAMP = [DARK_LAKE, LAKE, LIGHT_GREYSTONE, BRICK, MAROON]

# Group labels used across the notebooks. TTM-like labels are checked first.
_TTM = re.compile(r"^(TTM proxy|≥ 6 h at ≤|≤ \d+(\.\d+)? °C|Continuous paralytic|Nadir ≤|Sustained)")
_NOT_TTM = re.compile(r"^(Not TTM|< 6 h at ≤|> \d+(\.\d+)? °C|No continuous paralytic|Nadir >|Brief dip)")
_FIXED = {"All patients": ALL_PATIENTS_COLOR, "Fever": FEVER_COLOR, "No fever": NO_FEVER_COLOR}
_SURVIVED = re.compile(r"^(Survived|Alive)")
_DIED = re.compile(r"^(Died|Dead)")


def _fixed_color(label: str) -> str | None:
    if label in _FIXED:
        return _FIXED[label]
    if _SURVIVED.match(label):
        return SURVIVED_COLOR
    if _DIED.match(label):
        return DIED_COLOR
    return None


def is_ttm_label(label: str) -> bool:
    return bool(_TTM.match(str(label)))


def is_not_ttm_label(label: str) -> bool:
    return bool(_NOT_TTM.match(str(label)))


def group_colors(labels) -> tuple[list[str], list[str]]:
    """(domain, range) for a colour scale: TTM-like labels first (blue), then not-TTM (red),
    then fixed roles, then everything else in CATEGORICAL order. Duplicates and NaN dropped."""
    seen = [str(l) for l in dict.fromkeys(labels) if l is not None and l == l]
    ttm = [l for l in seen if is_ttm_label(l)]
    not_ttm = [l for l in seen if l not in ttm and is_not_ttm_label(l)]
    rest = [l for l in seen if l not in ttm and l not in not_ttm]
    fixed = [l for l in rest if _fixed_color(l)]
    other = [l for l in rest if not _fixed_color(l)]
    domain = ttm + not_ttm + fixed + other
    colors = ([TTM_COLOR] * len(ttm) + [NOT_TTM_COLOR] * len(not_ttm) + [_fixed_color(l) for l in fixed]
              + [CATEGORICAL[i % len(CATEGORICAL)] for i in range(len(other))])
    return domain, colors


def group_scale(labels) -> alt.Scale:
    domain, colors = group_colors(labels)
    return alt.Scale(domain=domain, range=colors)


def ttm_scale(ttm_label: str, not_ttm_label: str) -> alt.Scale:
    """Explicit TTM (blue) / not-TTM (red) scale, TTM listed first in the legend."""
    return alt.Scale(domain=[ttm_label, not_ttm_label], range=[TTM_COLOR, NOT_TTM_COLOR])


def outcome_scale(no_event: str, event: str) -> alt.Scale:
    """Survived-like (no event) = FOREST, died-like (event) = BLACK."""
    return alt.Scale(domain=[no_event, event], range=[SURVIVED_COLOR, DIED_COLOR])


def year_colors(years) -> tuple[list[str], list[str]]:
    """(domain, range): each arrival year keeps its colour in calendar order."""
    years = [str(y) for y in sorted(dict.fromkeys(years), key=str)]
    return years, [YEAR_COLORS[i % len(YEAR_COLORS)] for i in range(len(years))]


# --- Altair theme -----------------------------------------------------------------------------
@alt.theme.register("uchicago", enable=True)
def _uchicago_theme() -> alt.theme.ThemeConfig:
    return {
        "config": {
            "background": WHITE,
            "view": {"stroke": LIGHT_GREYSTONE},
            "range": {"category": CATEGORICAL, "ramp": [LIGHT_GREYSTONE, MAROON],
                      "diverging": TEMPERATURE_RAMP, "heatmap": TEMPERATURE_RAMP},
            "mark": {"color": MAROON},
            "axis": {"domainColor": DARK_GREYSTONE, "tickColor": DARK_GREYSTONE, "gridColor": LIGHT_GREYSTONE,
                     "labelColor": BLACK, "titleColor": BLACK},
            "legend": {"labelColor": BLACK, "titleColor": BLACK},
            "title": {"color": MAROON, "subtitleColor": DARK_GREYSTONE},
            "header": {"labelColor": BLACK, "titleColor": BLACK},
        }
    }


def enable() -> None:
    """Re-enable the theme (e.g. if another library switched themes)."""
    alt.theme.enable("uchicago")


# --- Styled HTML tables -----------------------------------------------------------------------
TABLE_CSS = f"""
body {{ font-family: Helvetica, Arial, sans-serif; color: {BLACK}; margin: 24px; }}
h1 {{ color: {MAROON}; font-size: 20px; }}
h2 {{ color: {MAROON}; font-size: 16px; margin-top: 28px; }}
p.note {{ color: {DARK_GREYSTONE}; font-size: 12px; }}
table {{ border-collapse: collapse; font-size: 12px; margin-bottom: 8px; }}
th {{ background: {MAROON}; color: {WHITE}; text-align: left; padding: 4px 8px; border: 1px solid {MAROON}; }}
td {{ padding: 3px 8px; border: 1px solid {LIGHT_GREYSTONE}; }}
tr:nth-child(even) td {{ background: {LIGHT_GREYSTONE}; }}
"""
