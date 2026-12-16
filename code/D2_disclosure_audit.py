"""Audit finished output folders for counts of 1-10 a reader could work out by subtraction.

    uv run python code/D2_disclosure_audit.py                 # every part of output/final_no_phi/
                                                              # (and output/synthetic_demo/final/)
    uv run python code/D2_disclosure_audit.py <folder> ...    # only these folders; a folder holding
                                                              # part subfolders (a site's whole bundle,
                                                              # e.g. coordinating_center/site_outputs/X)
                                                              # is expanded to its parts

Reads ONLY the aggregate CSV files that are meant to be shared (never patient-level data),
runs the same table specs that the notebooks use to protect their outputs
(utils/disclosure_specs.py) and prints every derivable small count. Prints to the terminal
only: the derived numbers are themselves small counts, so nothing is written to disk.
A folder passes when it prints "no derivable counts of 1-10".

Each part is audited together with the counts published in the other parts of the same bundle
(main study 00-10 and notebook 11), because a reader of the bundle sees all of them.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import pandas as pd

from utils.disclosure_specs import audit_tables
from utils.outputs import small_cell_violations

if hasattr(sys.stdout, "reconfigure"):   # ✔ / ✖ / ■ print on Windows consoles and log files too
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parents[1]

FINAL_ROOTS = [ROOT / "output" / "final_no_phi", ROOT / "output" / "synthetic_demo" / "final"]
CONTEXT_PARTS = ("00-10_main_study", "11_temperature_measurement")   # parts whose counts other parts rely on
_CODE = re.compile(r"^[A-Z0-9]+_((?:\d{2}|B\d|C\d|D\d|V\d)[a-z]?)_")


def load_folder(folder: Path) -> dict[str, pd.DataFrame]:
    """name -> table for every shared CSV in the folder (names without the site prefix kept)."""
    out = {}
    for f in sorted(folder.glob("*.csv")):
        if _CODE.match(f.name):
            out[f.stem] = pd.read_csv(f, keep_default_na=True)
    return out


def unrecognised(folder: Path) -> list[str]:
    """Shared CSVs whose name is not <SITE>_<code>_... : the audit could not check them."""
    return [f.name for f in sorted(folder.glob("*.csv")) if not _CODE.match(f.name)]


def _cell_int(v):
    s = str(v).replace(",", "").split(" ")[0]
    return int(float(s)) if re.fullmatch(r"-?\d+(\.\d+)?", s) else None


def public_counts(tables: dict[str, pd.DataFrame], study: dict[str, pd.DataFrame] | None = None) -> dict:
    """Counts a reader can take from other published files (cohort size, overall totals)."""
    src = {**(study or {}), **tables}
    get = lambda code: next((df for n, df in src.items() if f"_{code}_" in n), None)  # noqa: E731
    pub = {}
    f = get("01b")
    if f is not None:
        pub["N"] = _cell_int(f.iloc[-1]["Encounters"])
    t1 = get("06a")
    if pub.get("N") is None and t1 is not None:
        pub["N"] = _cell_int(t1.iloc[0, 1])
    a = get("02a")
    if a is not None:
        last = a[a["Arrival year"].astype(str) == "All years"].iloc[0]
        nadir = next((c for c in a.columns if c.startswith("Nadir")), None)
        par = next((c for c in a.columns if "paralytic" in c), None)
        pub["indicator_totals"] = {"nadir": _cell_int(last[nadir]) if nadir else None,
                                   "paralytic": _cell_int(last[par]) if par else None}
        pub["paralytic"] = pub["indicator_totals"]["paralytic"]
        years = a[a["Arrival year"].astype(str) != "All years"]
        pub["by_year"] = {str(r["Arrival year"]): {"Encounters": _cell_int(r["Encounters"]),
                                                   "nadir": _cell_int(r[nadir]) if nadir else None,
                                                   "paralytic": _cell_int(r[par]) if par else None}
                          for _, r in years.iterrows()}
    o = get("05a")
    if o is not None:
        d = o[o["Outcome"].astype(str).str.startswith("In-hospital death")]
        if len(d):
            pub["deaths"] = _cell_int(d.iloc[0]["Value"])
            pub.setdefault("indicator_totals", {})["death"] = pub["deaths"]
    b = get("05b")
    if b is not None:
        e = b[b.iloc[:, 0].astype(str) == "Expired"]
        if len(e):
            pub["expired"] = _cell_int(e.iloc[0, 1])
    g9 = get("09a")
    if g9 is not None:
        fe = g9[(g9["Grouping"].astype(str).str.startswith("Any fever")) & (g9["Group"] == "Fever")]
        if len(fe):
            pub.setdefault("indicator_totals", {})["febrile"] = _cell_int(fe.iloc[0]["Patients"])
    h = get("03a")
    if h is not None:
        pub["hist_all_years"] = {round(float(r.bin_start_c), 1): float(r.readings)
                                 for r in h.itertuples() if pd.notna(r.readings)}
    fv = get("04b")
    if fv is not None:
        f38 = fv[fv["threshold_c"].astype(str).isin(["38", "38.0"])]
        pub["fever_at_risk"] = {int(r.hour): float(r.at_risk) for r in f38.itertuples() if pd.notna(r.at_risk)}
    h7 = get("07a")
    if h7 is not None:
        d = h7[(h7["subgrouping"] == "All patients") & h7["outcome"].astype(str).str.startswith("In-hospital")]
        s = d.groupby("hour")["n"].agg(lambda x: x.sum() if x.notna().all() and len(x) == 2 else None)
        pub["hourly_n"] = {int(k): float(v) for k, v in s.items() if v is not None and pd.notna(v)}
    # Notebook 11 group sizes: TTM proxy groups (B7d).
    nb = {"All years": pub.get("N"), "All": pub.get("N")}
    b7 = get("B7d")
    if b7 is not None:
        t = b7[b7["Comparison"] == "TTM proxy"]
        if len(t):
            nb[str(t.iloc[0]["Group A"])] = _cell_int(t.iloc[0]["n A"])
            nb[str(t.iloc[0]["Group B"])] = _cell_int(t.iloc[0]["n B"])
    pub["n_by_group"] = nb
    return pub


def expand(folders: list[Path]) -> list[Path]:
    """A bundle folder (one holding part subfolders) -> its parts; other folders unchanged."""
    out = []
    for f in folders:
        subs = sorted(d for d in f.iterdir() if d.is_dir()) if f.is_dir() else []
        out += subs if subs and not any(f.glob("*.csv")) else [f]
    return out


def main(folders: list[Path]) -> int:
    bad = checked = 0
    for folder in expand(folders):
        if not folder.is_dir():
            continue
        tables = load_folder(folder)
        skipped = unrecognised(folder)
        if skipped:   # e.g. a site code with lower-case letters: never pass a folder without reading it
            print(f"\n✖ {folder}: {len(skipped)} CSV file(s) not named <SITE>_<code>_... (SITE = capital "
                  f"letters and digits), so they could not be audited: {skipped[:3]}")
            bad += len(skipped)
        if not tables:
            continue
        checked += 1
        context = {}
        for part in CONTEXT_PARTS:   # what a reader of the same bundle already knows
            sib = folder.parent / part
            if sib.is_dir() and sib.resolve() != folder.resolve():
                context |= load_folder(sib)
        pub = public_counts(tables, context)
        print(f"\n■ {folder.relative_to(ROOT) if folder.is_relative_to(ROOT) else folder}  ({len(tables)} tables)")
        groups: dict[str, dict] = {}
        for name, df in tables.items():                 # one notebook's tables are checked together
            code = _CODE.match(name).group(1)
            groups.setdefault(code[:2] if code[0].isdigit() else code[0], {})[name] = df
        found = 0
        for name, df in tables.items():                 # a count of 1-10 shown outright
            for hit in small_cell_violations(df):
                print(f"  [{name}] shown count of 1-10: {hit}")
                found += 1
        for key, group in groups.items():
            for line in audit_tables(group, pub):
                print(f"  [{key}] {line}")
                found += 1
        print("  ✔ no shown or derivable counts of 1-10" if not found else f"  ✖ {found} count(s) of 1-10")
        bad += found
    if not checked and not bad:
        print("✖ No shared tables found to audit in: " + ", ".join(str(f) for f in folders))
        return 1
    return 1 if bad else 0


if __name__ == "__main__":
    args = [Path(a).resolve() for a in sys.argv[1:]]
    sys.exit(main(args or [r for r in FINAL_ROOTS if r.is_dir()]))
