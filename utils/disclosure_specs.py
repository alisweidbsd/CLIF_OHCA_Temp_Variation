"""Which cells of each shared table add up to which - one spec per output code.

A spec reads the formatted tables (exactly what a reader sees) and tells the engine in
utils/disclosure.py which counts sum to which totals and which counts have an implied
complement. `protect_tables` runs every spec whose tables are present, hides what must be
hidden, and returns the protected tables. Notebooks call it through utils.outputs.write_tables.

`public` holds counts that are published in another notebook's output and that this notebook
passes in, e.g. {"N": <analysis cohort size>}. A spec that needs a missing public count uses an
unseen cell instead (it then protects only what this notebook's own tables reveal).

Scope (study decision 2026-11-06): the summary tables people read and share. Tables of
hourly values or survival / cumulative-incidence curves (04b, 07a, 08a after time 0, 09b, 10c,
10f, C4a) and counts of readings rather than people (03a, 03b, 03d, B5a, B5 readings,
00c rows of measurement tables) keep the primary rule only; differences between their published numbers (like the
numbers at risk under a survival curve) are an accepted exception.

Priorities: 9 = never hide (cohort size, totals that are published elsewhere anyway),
3 = hide only if nothing else works (main funnel counts), 1 = default.
"""

from __future__ import annotations

import re

import pandas as pd

from utils.disclosure import Grid

KEEP, MAIN = 9, 3
PERSON_TABLES = ("hospitalization", "patient")   # tables with one row per encounter / patient
INDENT = re.compile(r"^\s{2,}")


# ----------------------------------------------------------------------------------------------
# Small helpers
# ----------------------------------------------------------------------------------------------

def _n(g: Grid, pub: dict, key: str = "N"):
    """A public count as a known cell (or an unseen cell if the notebook did not pass it)."""
    return g.const(pub[key]) if pub.get(key) is not None else g.hidden()


def _starts(df: pd.DataFrame, col: str, prefix: str) -> list:
    s = df[col].astype(str).str.strip()
    return list(df.index[s.str.startswith(prefix)])


def _first(df, col, prefix):
    r = _starts(df, col, prefix)
    return r[0] if r else None


def _bounds(label: str) -> tuple[float, float] | None:
    """'25–30 °C' -> (25, 30); '< 25 °C' -> (-inf, 25); '> 113' -> (113, inf); others None."""
    s = str(label)
    if m := re.match(r"^\s*<\s*([\d.]+)", s):
        return float("-inf"), float(m.group(1))
    if m := re.match(r"^\s*>\s*([\d.]+)", s):
        return float(m.group(1)), float("inf")
    if m := re.match(r"^\s*([\d.]+)\s*[–-]\s*([\d.]+)", s):
        return float(m.group(1)), float(m.group(2))
    return None


def _by_year_table(g, name, df, label_col, total_label, count_cols, enc_col=None, pub_n=None):
    """Rows = years + a total row: each column's total = the sum of the years; each n (%) has
    the row's encounters as its complement. Returns {col: total-row cell}."""
    total = _first(df, label_col, total_label)
    if total is None:
        return {}
    years = [i for i in df.index if i != total]
    out = {}
    for col in ([enc_col] if enc_col else []) + count_cols:
        t = g.count(name, total, col, priority=KEEP if col == enc_col else 1)
        g.add(t, [g.count(name, i, col) for i in years])
        out[col] = t
    if enc_col:
        if pub_n is not None:
            g.same(out[enc_col], pub_n)
        for i in [*years, total]:
            e = g.count(name, i, enc_col, priority=KEEP)
            for col in count_cols:
                g.complement(e, g.count(name, i, col))
                g.percent_of(g.count(name, i, col), e)
    return out


# ----------------------------------------------------------------------------------------------
# Study notebooks 00-10
# ----------------------------------------------------------------------------------------------

def spec_00(g, pub):
    a_name, a = g.table("00a")
    rows = {}
    if a is not None:
        for i in a.index:
            rows[a.at[i, "Table"]] = g.count(a_name, i, "Rows", priority=KEEP, nan="none")
    c_name, c = g.table("00c")
    if c is not None and rows:
        for (table, _col), grp in c.groupby(["Table", "Column"], sort=False):
            if table in PERSON_TABLES:           # rows of other tables are measurements, not people
                g.add(rows.get(table), [g.count(c_name, i, "Rows", nan="none") for i in grp.index])
    d_name, d = g.table("00d")
    if d is not None and rows.get("hospitalization") is not None:
        yrs = _starts(d, "Measure", "Hospitalizations admitted in")
        g.add(rows["hospitalization"], [g.count(d_name, i, "Value", nan="none") for i in yrs])


def spec_01(g, pub):
    N = _n(g, pub)
    b_name, b = g.table("01b")
    final = None
    if b is not None:
        is_excl = b["Step"].astype(str).str.contains("excluded:")
        mains = [i for i in b.index if not is_excl[i]]
        final = mains[-1]
        enc = {i: g.count(b_name, i, "Encounters", priority=KEEP if i == final else MAIN) for i in mains}
        g.same(enc[final], N)
        excl = {k: [g.count(b_name, j, "Encounters") for j in b.index if mains[k - 1] < j < mains[k] and is_excl[j]]
                for k in range(1, len(mains))}
        link = {k: g.hidden() for k in excl if not excl[k]}      # a step with no listed exclusion (linking)
        # Each step: previous = this step + its exclusions (or linking). Longer spans are checked as
        # sums only (a reader reaches them by chaining the steps).
        for a in range(len(mains)):
            for z in range(a + 1, len(mains)):
                between = [c for k in range(a + 1, z + 1) for c in (excl[k] or [link[k]])]
                g.add(enc[mains[a]], [enc[mains[z]], *between], derive=(z == a + 1))
        # Encounters = patients + extra encounters of the same patients (none after 'first encounter').
        for i in mains:
            p = g.count(b_name, i, "Patients", nan="none")
            if p is None:
                continue
            one_per_patient = str(b.at[i, "Step"]).startswith(("First qualifying", "FINAL"))
            g.add(enc[i], [p, g.const(0) if one_per_patient else g.hidden()])
    e_name, e = g.table("01e")
    if e is not None:
        prim = g.count(e_name, e.index[0], "Encounters", priority=KEEP)
        if final is not None:
            g.same(prim, g.count(b_name, final, "Encounters"))
        for i in e.index:
            ce, cp = g.count(e_name, i, "Encounters"), g.count(e_name, i, "Patients", nan="none")
            if cp is not None:
                g.add(ce, [cp, g.const(0)])
            if i == e.index[0]:
                continue
            ve, pe = g.cells[ce].value, g.cells[prim].value
            if ve is None or pe is None:
                continue
            g.add(ce, [prim, g.hidden()]) if ve >= pe else g.add(prim, [ce, g.hidden()])
    f_name, f = g.table("01f")
    if f is not None:
        g.add(N, [g.count(f_name, i, "Encounters") for i in f.index])
    t_name, t = g.table("01g")
    if t is not None:
        col = t.columns[1]
        src = [_first(t, "Measure", p) for p in ("Time zero = ED arrival", "Time zero = first vital",
                                                 "Time zero = hospital admission")]
        g.add(N, [g.count(t_name, i, col) for i in src if i is not None])
        moved = [_first(t, "Measure", p) for p in ("… moved up to 15", "… moved 15–60")]
        if src[1] is not None:
            g.add(g.count(t_name, src[1], col), [g.count(t_name, i, col) for i in moved if i is not None])
        flag = _first(t, "Measure", "Flag:")
        if flag is not None and e is not None:
            no_flag = _first(e, "Cohort definition", "Primary, without encounters flagged")
            if no_flag is not None:
                g.add(g.count(e_name, e.index[0], "Encounters"),
                      [g.count(e_name, no_flag, "Encounters"), g.count(t_name, flag, col)])


def spec_02(g, pub):
    a_name, a = g.table("02a")
    totals = {}
    if a is not None:
        sig = [c for c in a.columns if c not in ("Arrival year", "Encounters")]
        totals = _by_year_table(g, a_name, a, "Arrival year", "All years", sig, "Encounters", _n(g, pub))
    b_name, b = g.table("02b")
    if b is not None and totals:
        sig = [c for c in b.columns if c != "Encounters"]
        g.add(totals["Encounters"], [g.count(b_name, i, "Encounters") for i in b.index])
        for s in sig:
            if s in totals:
                yes = [g.count(b_name, i, "Encounters") for i in b.index if str(b.at[i, s]).strip() == "yes"]
                g.add(totals[s], yes)


def spec_03(g, pub):
    b_name, b = g.table("03b")
    d_name, d = g.table("03d")
    if b is None:
        return
    rng = {}
    for i in b.index:
        rng[i] = (g.count(b_name, i, "Readings", priority=MAIN), _bounds(b.at[i, "Range"]), str(b.at[i, "Range"]))
    if d is not None:
        kept_col = next((c for c in b.columns if c.startswith("Kept")), None)
        kept_rows = [i for i in b.index if kept_col and str(b.at[i, kept_col]).strip() == "yes"]
        missing = next((i for i in b.index if "missing" in rng[i][2]), None)
        first_kept, last_kept = (min(kept_rows), max(kept_rows)) if kept_rows else (None, None)
        below = [rng[i][0] for i in b.index if first_kept is not None and i < first_kept]
        above = [rng[i][0] for i in b.index if last_kept is not None and i > last_kept and i != missing]
        raw = g.count(d_name, _first(d, "Measure", "Raw temp_c"), "Value", priority=KEEP)
        r_missing = g.count(d_name, _first(d, "Measure", "… missing"), "Value")
        r_below = g.count(d_name, _first(d, "Measure", "… below"), "Value")
        r_above = g.count(d_name, _first(d, "Measure", "… above"), "Value")
        r_kept = g.count(d_name, _first(d, "Measure", "Readings kept"), "Value", priority=MAIN)
        g.add(raw, [r_missing, r_below, r_above, r_kept])
        g.add(raw, [rng[i][0] for i in b.index])
        g.add(r_below, below)
        g.add(r_above, above)
        g.add(r_kept, [rng[i][0] for i in kept_rows])
        if missing is not None:
            g.same(r_missing, rng[missing][0])
        e1, e0 = _first(d, "Measure", "Encounters with ≥1 kept"), _first(d, "Measure", "Encounters left with no")
        if e1 is not None and e0 is not None:
            g.add(_n(g, pub), [g.count(d_name, e1, "Value"), g.count(d_name, e0, "Value")])


def spec_04(g, pub):
    name, df = g.table("04a")
    if df is None:
        return
    N = _n(g, pub)
    for i in df.index:
        g.complement(N, g.count(name, i, "Patients with a value"))


def spec_05(g, pub):
    N = _n(g, pub)
    a_name, a = g.table("05a")
    b_name, b = g.table("05b")
    c_name, c = g.table("05c")
    A = {}
    if a is not None:
        for i in a.index:
            v = g.count(a_name, i, "Value", priority=KEEP if "PRIMARY" in str(a.at[i, "Outcome"]) else 1)
            den = g.count(a_name, i, "Denominator", priority=KEEP)
            if v is not None and den is not None:
                g.complement(den, v)
            A[str(a.at[i, "Outcome"])] = v
        D = next((v for k, v in A.items() if k.startswith("In-hospital death")), None)
        surv = _first(a, "Outcome", "Favorable discharge, survivors")
        if D is not None and surv is not None:
            g.add(N, [D, g.count(a_name, surv, "Denominator")])
        O, DH, H = A.get("Overall death"), A.get("Death or hospice"), A.get("Hospice")
        if D is not None and O is not None:
            x2 = g.hidden()                                  # deaths after the stay
            g.add(O, [D, x2])
            if c is not None:
                after = _first(c, "Check", "  … death after discharge")
                if after is not None:
                    g.add(g.count(c_name, after, c.columns[2]), [x2, g.hidden()])
        if D is not None and DH is not None and H is not None:
            h_alive = g.hidden()
            g.add(DH, [D, h_alive])
            g.add(H, [h_alive, g.hidden()])
        fa, fs = A.get("Favorable discharge, all patients"), A.get("Favorable discharge, survivors")
        if fa is not None and fs is not None:
            g.same(fa, fs)
    if b is not None:
        col = b.columns[1]
        g.add(N, [g.count(b_name, i, col) for i in b.index])
        exp = _first(b, b.columns[0], "Expired")
        hos = _first(b, b.columns[0], "Hospice")
        if a is not None and exp is not None and A:
            D = next((v for k, v in A.items() if k.startswith("In-hospital death")), None)
            g.add(D, [g.count(b_name, exp, col), g.hidden()])
        if a is not None and hos is not None and A.get("Hospice") is not None:
            g.same(A["Hospice"], g.count(b_name, hos, col))
    if c is not None:
        col = c.columns[2]
        rows = {str(c.at[i, "Population"]) + "|" + str(c.at[i, "Check"]).strip(): i for i in c.index}
        get = lambda p, k: g.count(c_name, rows[f"{p}|{k}"], col) if f"{p}|{k}" in rows else None  # noqa: E731
        W = "Whole data set (all patients)"
        p_all = get(W, "Patients with a death_dttm recorded")
        g.add(p_all, [get(W, "… death inside a hospital stay (admission → discharge + 1 day)"),
                      get(W, "… death outside every stay (out-of-hospital death captured)")])
        g.complement(get(W, "Patients with an Expired discharge"), get(W, "… of whom death_dttm is recorded"))
        C = "Analysis cohort"
        enc = get(C, "Encounters")
        if enc is not None:
            g.same(enc, N)
        rec = get(C, "… death_dttm recorded")
        g.complement(N, rec)
        g.complement(rec, get(C, "… death_dttm is a date only (00:00:00 site time)"))
        timed = get(C, "… in-hospital death timed by discharge_dttm (death_dttm missing or a date only)")
        if a is not None and timed is not None:
            D = next((v for k, v in A.items() if k.startswith("In-hospital death")), None)
            g.complement(D, timed)
        no_dt = get(C, "… in-hospital death without a death_dttm")
        if b is not None and exp is not None and no_dt is not None:
            e_with = g.hidden()
            g.add(g.count(b_name, exp, b.columns[1]), [no_dt, e_with])
            g.add(rec, [e_with, g.hidden()])


def _table1(g, name, df, N_pub):
    """Table 1: column totals (N row), categorical blocks (complete), yes / no rows."""
    label = df.columns[0]
    cols = [c for c in df.columns[1:] if c != "p-value"]
    n_row = _first(df, label, "**N")
    if n_row is None:
        return {}
    N = {c: g.count(name, n_row, c, priority=KEEP) for c in cols}
    g.add(N[cols[0]], [N[c] for c in cols[1:]])
    g.same(N[cols[0]], N_pub)
    pat = _first(df, label, "Distinct patients")
    if pat is not None:
        for c in cols:
            g.same(N[c], g.count(name, pat, c, priority=KEEP))
    cells, blocks, block = {}, [], None
    for i in df.index:
        if i in (n_row, pat):
            continue
        lab = str(df.at[i, label])
        if lab.startswith("**"):                         # a block header (e.g. **Sex**)
            block = []
            blocks.append(block)
            continue
        vals = {c: g.count(name, i, c, nan="none") for c in cols}
        if any(v is None for v in vals.values()):        # a continuous row (median [IQR]) ends a block
            block = block if INDENT.match(lab) else None
            continue
        cells[lab] = vals
        g.add(vals[cols[0]], [vals[c] for c in cols[1:]])
        for c in cols:
            g.percent_of(vals[c], N[c])
        if INDENT.match(lab) and block is not None:
            block.append(vals)
        else:                                            # a yes / no row: the 'no' is implied
            block = None
            no = {c: g.complement(N[c], vals[c]) for c in cols}
            g.add(no[cols[0]], [no[c] for c in cols[1:]])
    for blk in blocks:
        if blk:
            for c in cols:
                g.add(N[c], [v[c] for v in blk])
    return {lab: v[cols[0]] for lab, v in cells.items()}


def spec_06(g, pub):
    N = _n(g, pub)
    overall = {}
    for code in ("06a", "06b"):
        name, df = g.table(code)
        if df is not None:
            ov = _table1(g, name, df, N)
            for lab, cell in ov.items():           # the Overall column is the same in 06a and 06b
                if lab in overall:
                    g.same(overall[lab], cell)
                else:
                    overall[lab] = cell
    c_name, c = g.table("06c")
    if c is not None:
        for i in c.index:
            g.complement(N, g.count(c_name, i, "N missing"))


def spec_07(g, pub):
    """07a: at each outcome, outcome group and hour, the subgroups of every split (practice era,
    TTM proxy, continuous paralytic) add up to 'All patients'."""
    name, df = g.table("07a")
    if df is None or not {"outcome", "subgrouping", "group", "hour", "n"} <= set(df.columns):
        return
    for (_o, _grp, _h), d in df.groupby(["outcome", "group", "hour"], sort=False):
        allp = d.index[d["subgrouping"] == "All patients"]
        if not len(allp):
            continue
        total = g.count(name, allp[0], "n", priority=MAIN)
        for sg, dd in d[d["subgrouping"] != "All patients"].groupby("subgrouping", sort=False):
            g.add(total, [g.count(name, i, "n") for i in dd.index])


_FULLY_CLASSIFIED = ("Any fever", "Practice era")   # every patient falls in one stratum


def spec_08(g, pub):
    N = _n(g, pub)
    e_name, e = g.table("08e")
    kept = {}
    if e is not None:
        for (L, o), d in e.groupby(["Landmark (h)", "Outcome"], sort=False):
            parts = [g.count(e_name, i, "Encounters") for i in d.index]
            g.add(N, parts)
            k = d.index[d["Excluded"].astype(str).str.startswith("kept")]
            if len(k):
                kept[(str(L), o)] = (g.count(e_name, k[0], "Encounters", priority=MAIN), g.hidden())
    c_name, c = g.table("08c")
    strata_cells = {}
    if c is not None:
        for (L, o, s), d in c.groupby(["Landmark (h)", "Outcome", "Stratifier"], sort=False):
            d = d[~d["Stratum"].astype(str).str.startswith("not estimated")]
            if d.empty:
                continue
            kn, ke = kept.get((str(L), o), (g.hidden(), g.hidden()))
            kept.setdefault((str(L), o), (kn, ke))
            lr = d.index[d["Stratum"] == "log-rank test"]
            st = [i for i in d.index if i not in lr]
            P = {i: g.count(c_name, i, "Patients") for i in st}
            E = {i: g.count(c_name, i, "Events") for i in st}
            full = str(s).startswith(_FULLY_CLASSIFIED)
            g.add(kn, [*P.values(), g.const(0) if full else g.hidden()])
            g.add(ke, [*E.values(), g.const(0) if full else g.hidden()])
            for i in st:
                g.complement(P[i], E[i])
                strata_cells[(str(L), o, s, str(d.at[i, "Stratum"]))] = P[i]
            if len(lr):
                ok = [i for i in st if P[i] is not None and g.cells[P[i]].state != "primary"]
                g.add(g.count(c_name, lr[0], "Patients", priority=MAIN), [P[i] for i in ok])
                g.add(g.count(c_name, lr[0], "Events", priority=MAIN), [E[i] for i in ok])
    a_name, a = g.table("08a")
    if a is not None:   # only time 0 (= the stratum sizes in 08c); curves over time are out of scope
        d0 = a[a["hours_after_landmark"] == 0]
        for i in d0.index:
            key = (str(d0.at[i, "landmark_h"]), d0.at[i, "outcome"], d0.at[i, "stratifier"], str(d0.at[i, "stratum"]))
            if key in strata_cells:
                g.same(strata_cells[key], g.count(a_name, i, "at_risk"))
    x_name, x = g.table("08d")
    if x is not None:
        for i in x.index:
            key = (str(x.at[i, "Landmark (h)"]), x.at[i, "Outcome"])
            p, ev = g.count(x_name, i, "Patients", nan="none"), g.count(x_name, i, "Events", nan="none")
            if key in kept and p is not None:
                g.add(kept[key][0], [p, g.hidden()])
                g.add(kept[key][1], [ev, g.hidden()])


def spec_09(g, pub):
    N = _n(g, pub)
    a_name, a = g.table("09a")
    if a is not None:
        aw = next((c for c in a.columns if c.startswith("Awakening")), None)
        for _an, d in a.groupby("Analysis", sort=False):
            allr = d.index[d["Grouping"] == "All patients"]
            if not len(allr):
                continue
            tp = g.count(a_name, allr[0], "Patients", priority=KEEP)
            g.same(tp, N)
            tb = g.count(a_name, allr[0], "Patients with both")
            ta = g.count(a_name, allr[0], aw) if aw else None
            for i in d.index:
                g.complement(g.count(a_name, i, "Patients", priority=KEEP if i == allr[0] else 1),
                             g.count(a_name, i, "Patients with both"))
                if aw:
                    g.complement(g.count(a_name, i, "Patients"), g.count(a_name, i, aw))
                    g.percent_of(g.count(a_name, i, aw), g.count(a_name, i, "Patients"))
            for gr, dd in d[d["Grouping"] != "All patients"].groupby("Grouping", sort=False):
                rest = (lambda: g.const(0)) if str(gr).startswith(_FULLY_CLASSIFIED) else g.hidden
                g.add(tp, [*[g.count(a_name, i, "Patients") for i in dd.index], rest()])
                g.add(tb, [*[g.count(a_name, i, "Patients with both") for i in dd.index], rest()])
                if aw:
                    g.add(ta, [*[g.count(a_name, i, aw) for i in dd.index], rest()])


def _indicator(col: str) -> str | None:
    s = col.lower()
    if "(°c)" in s:
        return None
    for key in ("nadir", "febrile", "paralytic"):
        if key in s and not s.startswith("median"):
            return key
    if "mortality" in s or "in-hospital death" in s:
        return "death"
    return None


def spec_10(g, pub):
    N = _n(g, pub)
    totals = {k: (g.const(v) if v is not None else g.hidden()) for k, v in (pub.get("indicator_totals") or {}).items()}
    for k in ("nadir", "febrile", "paralytic", "death"):
        totals.setdefault(k, g.hidden())
    # 02a publishes encounters, nadir <= 34 C and continuous paralytic per arrival year: the four
    # quarters of a year in 10a must add up to those, so a hidden quarter cannot be read off them.
    by_year = pub.get("by_year") or {}
    a_name, a = g.table("10a")
    n, a_cells = {}, {}                       # 10a n per quarter; (indicator, quarter) -> count cell
    if a is not None:
        n = {i: g.count(a_name, i, "n", priority=MAIN) for i in a.index}
        g.add(N, list(n.values()))
        for col in a.columns:
            k = _indicator(col)
            if k is None or not col.startswith(("%", "In-hospital")):
                continue
            cells = []
            for i in a.index:
                if n[i] is None:
                    continue
                cell = g.pct_count(a_name, i, col, n[i])
                g.complement(n[i], cell)
                cells.append(cell)
                a_cells[(k, i)] = cell
            g.add(totals[k], cells)
        year_of = a["quarter"].astype(str).str[:4]
        for y, counts in by_year.items():
            rows = [i for i in a.index if year_of[i] == str(y) and n[i] is not None]
            if not rows:
                continue
            for k, parts in (("Encounters", [n[i] for i in rows]),
                             ("nadir", [a_cells.get(("nadir", i)) for i in rows]),
                             ("paralytic", [a_cells.get(("paralytic", i)) for i in rows])):
                v = counts.get(k)
                g.add(g.const(v) if v is not None else g.hidden(), parts)
    spec_10f(g, pub, n, a_cells, by_year)
    d_name, d = g.table("10d")
    if d is not None:
        enc = {i: g.count(d_name, i, "Encounters", priority=KEEP) for i in d.index}
        g.add(N, list(enc.values()))
        for col in d.columns:
            k = _indicator(col)
            if k is None:
                continue
            cells = [g.count(d_name, i, col) for i in d.index]
            for i, cell in zip(d.index, cells):
                g.complement(enc[i], cell)
            g.add(totals[k], cells)


_F_ALL, _F_PARTS = "All patients", ("Survived to discharge", "Died in hospital")


def spec_10f(g, pub, a_n: dict, a_cells: dict, by_year: dict):
    """10f: patients per quarter / year and outcome group, for each temperature window.

    * the quarters of a year add up to the year row; all patients = survivors + non-survivors;
    * in the window that covers the whole cohort (every patient has a reading in it), the
      quarter's 'All patients' is 10a's n and 'Died in hospital' is 10a's in-hospital deaths,
      and the year's 'All patients' is 02a's encounters for that year. These links are used only
      when every count shown in both tables agrees (they do by construction at a site whose
      cohort rule matches this kit)."""
    f_name, f = g.table("10f")
    if f is None:
        return
    nf = {i: g.count(f_name, i, "n", priority=MAIN if f.at[i, "group"] == _F_ALL else 1) for i in f.index}
    year = f["period"].astype(str).str[:4]
    for (_w, _grp), d in f.groupby(["window", "group"], sort=False):
        quarters = d[d["time_bin"] == "Quarter"]
        for i in d.index[d["time_bin"] == "Year"]:
            g.add(nf[i], [nf[j] for j in quarters.index[year[quarters.index] == year[i]]])
    for _key, d in f.groupby(["time_bin", "period", "window"], sort=False):
        tot = d.index[d["group"] == _F_ALL]
        if len(tot):
            g.add(nf[tot[0]], [nf[j] for j in d.index[d["group"].isin(_F_PARTS)]])
    q_of = {}
    if a_n:
        a_name, a = g.table("10a")
        q_of = {str(a.at[i, "quarter"]): i for i in a.index if a_n.get(i) is not None}

    def shown(cell):
        c = g.cells.get(cell)
        return c.value if c is not None and c.state in ("shown", "const") else None

    for w, d in f.groupby("window", sort=False):
        q_all = d[(d["time_bin"] == "Quarter") & (d["group"] == _F_ALL)]
        pairs = [(nf[i], a_n[q_of[str(f.at[i, "period"])]]) for i in q_all.index if str(f.at[i, "period"]) in q_of]
        both = [(shown(x), shown(y)) for x, y in pairs if shown(x) is not None and shown(y) is not None]
        if not both or any(x != y for x, y in both):
            continue                                   # not the whole-cohort window
        for x, y in pairs:
            g.same(x, y)
        died = d[(d["time_bin"] == "Quarter") & (d["group"] == "Died in hospital")]
        for i in died.index:
            q = q_of.get(str(f.at[i, "period"]))
            if q is not None and ("death", q) in a_cells:
                g.same(nf[i], a_cells[("death", q)])
        for i in d.index[(d["time_bin"] == "Year") & (d["group"] == _F_ALL)]:
            v = (by_year.get(str(year[i])) or {}).get("Encounters")
            if v is not None:
                g.same(nf[i], g.const(v))


# ----------------------------------------------------------------------------------------------
# Notebook 11: how temperature is measured (B5-B9)
# ----------------------------------------------------------------------------------------------

def spec_b(g, pub):
    """Notebook 11 (B5-B9). pub: N (cohort), n_by_group (published group sizes: years, TTM-proxy
    groups), paralytic and deaths (whole-cohort totals)."""
    N = _n(g, pub)
    nb = {str(k): v for k, v in (pub.get("n_by_group") or {}).items()}
    n_cells = {}

    def n_of(key):
        key = str(key)
        if key not in n_cells:
            n_cells[key] = g.const(nb[key]) if nb.get(key) is not None else g.hidden()
        return n_cells[key]

    b5a_name, b5a = g.table("B5a")
    name, df = g.table("B5b")
    if df is not None:
        rc = next(c for c in df.columns if c.startswith("Readings"))
        ec = next(c for c in df.columns if c.startswith("Encounters"))
        groups = list(dict.fromkeys(df["Group"]))
        cell = {(df.at[i, "Group"], df.at[i, "Site group"], col): g.count(name, i, col)
                for i in df.index for col in (rc, ec)}
        sites = list(dict.fromkeys(df["Site group"]))
        years = [x for x in groups if re.fullmatch(r"\d{4}", str(x))]
        ttm = [x for x in groups if x not in years and x != "All years"]
        for grp in groups:
            for s in sites:
                g.complement(n_of(grp), cell[(grp, s, ec)])
        for col in (ec,):                      # readings are measurements, not people: out of scope
            for s in sites:
                if "All years" in groups:
                    g.add(cell[("All years", s, col)], [cell[(y, s, col)] for y in years])
                    if ttm:
                        g.add(cell[("All years", s, col)], [cell[(t, s, col)] for t in ttm])

    name, df = g.table("B6a")
    if df is not None:
        ycols = [c for c in df.columns[1:]]
        for i in df.index:
            vals = {c: g.count(name, i, c, nan="none") for c in ycols}
            if any(v is None for v in vals.values()):
                continue
            g.add(vals[ycols[0]], [vals[c] for c in ycols[1:]])
            for c in ycols:
                g.complement(n_of("All years" if c == ycols[0] else c), vals[c])

    b6b_name, b6b = g.table("B6b")
    cold_all = None
    if b6b is not None:
        cols = list(b6b.columns[1:])
        Ncol = {c: n_of(c) for c in cols}
        bands = [i for i in b6b.index if not str(b6b.at[i, "Measure"]).startswith("Arrived cold")]
        for c in cols:
            g.add(Ncol[c], [g.count(b6b_name, i, c) for i in bands])
        for i in b6b.index:
            vals = [g.count(b6b_name, i, c) for c in cols]
            g.add(vals[0], vals[1:])
            for c, v in zip(cols, vals):
                g.percent_of(v, Ncol[c])
            if str(b6b.at[i, "Measure"]).startswith("Arrived cold"):
                cold_all = vals[0]
                for c, v in zip(cols, vals):
                    g.complement(Ncol[c], v)

    name, df = g.table("B6c")
    if df is not None:
        ncol = df.columns[2]
        counts = [c for c in df.columns[3:] if not re.search(r"median \[IQR\]", c)]
        part_hours = [c for c in counts if c.startswith("Hourly medians")]
        part_site = [c for c in counts if c.startswith("Nadir measured at")]
        binary = [c for c in counts if c not in part_hours and c not in part_site]
        # Totals that do not depend on the window (and are published elsewhere).
        shared = {}
        for c in binary:
            if c.startswith("Arrived cold") and cold_all is not None:
                shared[c] = cold_all
            elif c.startswith("Continuous paralytic"):
                shared[c] = g.const(pub["paralytic"]) if pub.get("paralytic") is not None else g.hidden()
            elif c.startswith("In-hospital death"):
                shared[c] = g.const(pub["deaths"]) if pub.get("deaths") is not None else g.hidden()
        for _w, d in df.groupby("Window", sort=False):
            Ng = {i: g.count(name, i, ncol, priority=MAIN) for i in d.index}
            g.add(N, list(Ng.values()))
            for c in counts:
                cells = [g.count(name, i, c) for i in d.index]
                g.add(shared.get(c) or g.hidden(), cells)
                if c in binary:
                    for i, cell in zip(d.index, cells):
                        g.complement(Ng[i], cell)
            for i in d.index:
                g.add(Ng[i], [g.count(name, i, c) for c in part_hours])
                if not str(df.at[i, "Group"]).startswith("No reading"):
                    g.add(Ng[i], [g.count(name, i, c) for c in part_site])
                for c in counts:
                    g.percent_of(g.count(name, i, c), Ng[i])

    a_name, a = g.table("B7a")
    d_name, d = g.table("B7d")
    if a is not None:
        for (_cmp, _m), dd in a.groupby(["comparison", "metric"], sort=False):
            cells = []
            for _grp, rows in dd.groupby("group", sort=False):
                k = g.count(a_name, rows.index[0], "n")      # n repeats on every percentile row
                if k is not None:
                    g.cells[k].links = [(a_name, j, "n") for j in rows.index[1:]]
                cells.append(k)
            g.add(N, [*cells, g.hidden()])
    if d is not None:
        for i in d.index:
            g.add(N, [g.count(d_name, i, "n A"), g.count(d_name, i, "n B"), g.hidden()])

    a_name, a = g.table("B9a")
    if a is not None:
        bands = [c for c in a.columns if re.search(r"(before|after|within)", c)]
        rec = a.columns[1]
        earliest = None
        for i in a.index:
            r = g.count(a_name, i, rec)
            g.add(r, [g.count(a_name, i, c) for c in bands])
            for c in bands:
                g.percent_of(g.count(a_name, i, c), r)
            g.complement(N, r)
            if str(a.at[i, "Source"]).startswith("Earliest clinical record"):
                earliest = i
        b_name, b = g.table("B9b")
        if b is not None and earliest is not None:
            edges = {"> 60 min before": (-1e9, -60), "15–60 min before": (-60, -15), "within ± 15 min": (-15, 15),
                     "15–60 min after": (15, 60), "> 60 min after": (60, 1e9)}
            allbins = []
            for lab, (lo, hi) in edges.items():
                if lab not in a.columns:
                    continue
                inside = [g.count(b_name, j, "encounters") for j in b.index if lo <= b.at[j, "bin_start_min"] < hi]
                g.add(g.count(a_name, earliest, lab), inside)
                allbins += inside
            g.add(g.count(a_name, earliest, rec), allbins)

    name, df = g.table("B9c")
    if df is not None:
        col = df.columns[2]
        secs = list(dict.fromkeys(df["Section"]))
        s1 = [i for i in df.index if df.at[i, "Section"] == secs[0] and not str(df.at[i, "Measure"]).startswith("Minutes")]
        g.add(N, [g.count(name, i, col) for i in s1])
        if len(secs) > 1:
            moving = g.hidden()
            g.add(N, [g.count(name, s1[0], col), moving])
            s2 = [i for i in df.index if df.at[i, "Section"] == secs[1]]
            g.add(moving, [g.count(name, i, col) for i in s2])


# ----------------------------------------------------------------------------------------------
# Diagnostics notebook D1
# ----------------------------------------------------------------------------------------------

def spec_d1(g, pub):
    N = _n(g, pub)
    name, df = g.table("D1a")
    if df is not None:
        rows = {(str(df.at[i, "Section"]), str(df.at[i, "Measure"]).strip()): i for i in df.index}
        get = lambda s, m: g.count(name, rows[(s, m)], "Value", nan="none") if (s, m) in rows else None  # noqa: E731
        W = "Whole data set (patient table)"
        p = get(W, "Patients with a death_dttm")
        for m in ("… at 00:00:00 site time", "… at 00:00:00 UTC", "… seconds = 0"):
            g.complement(p, get(W, m))
        A = "Analysis cohort"
        enc = get(A, "Encounters")
        if enc is not None:
            g.same(enc, N)
        rec = get(A, "… with a death_dttm")
        g.complement(N, rec)
        for m in ("… … death_dttm before time zero (ED arrival)", "… … more than 24 h before time zero",
                  "… … at 00:00:00 site time", "… … at 00:00:00 UTC"):
            g.complement(rec, get(A, m))
        X = "Discharged Expired, with a death_dttm"
        e = get(X, "Encounters")
        g.add(e, [get(X, m) for m in ("… death_dttm within 1 h of discharge", "… death_dttm 1–24 h before discharge",
                                       "… death_dttm more than 24 h before discharge",
                                       "… death_dttm more than 1 h after discharge")])
        wo = get("Discharged Expired, no death_dttm", "Encounters")
        if pub.get("expired") is not None:
            g.add(g.const(pub["expired"]), [e, wo])
    c_name, c = g.table("D1c")
    first = None
    if c is not None:
        rows = {str(c.at[i, "Measure"]).strip(): i for i in c.index}
        cnt = lambda m: g.count(c_name, rows[m], "Value", nan="none") if m in rows else None  # noqa: E731
        first = cnt("Encounters with a first MAP (Table 1 rule)")
        g.complement(N, first)
        low = cnt("… first MAP < 30 mmHg")
        g.complement(first, low)
        g.complement(first, cnt("… first-MAP time has more than one MAP value"))
        g.complement(N, cnt("Encounters with an SBP and a DBP within 5 min, 0–6 h"))
    b_name, b = g.table("D1b")
    if b is not None and first is not None:
        col = next((x for x in b.columns if x.startswith("Gave Table 1")), None)
        if col:
            g.add(first, [g.count(b_name, i, col, nan="none") for i in b.index])
    for code in ("D1d", "D1e"):
        name, df = g.table(code)
        if df is None or "Measure" not in df.columns:
            continue
        for i in df.index:
            if str(df.at[i, "Measure"]).startswith("… with"):
                g.complement(N, g.count(name, i, "Value", nan="none"))


def spec_c(g, pub):
    """Notebook 12 (fever by arrival year, C4 / C5). pub: N (cohort size, published in 01b)."""
    N = _n(g, pub)
    for code in ("C4d", "C5a"):
        name, df = g.table(code)
        if df is not None:
            _by_year_table(g, name, df, "Arrival year", "All years", [], "Encounters", N)
    name, df = g.table("C4e")
    if df is not None:
        for i in df.index:
            p = g.count(name, i, "Patients", nan="none")
            e = g.count(name, i, "Fever events", nan="none")
            g.complement(N, p)
            g.complement(p, e)


SPECS = [
    (("00a", "00c", "00d"), spec_00),
    (("01b", "01e", "01f", "01g"), spec_01),
    (("02a", "02b"), spec_02),
    (("04a",), spec_04),
    (("05a", "05b", "05c"), spec_05),
    (("06a", "06b", "06c"), spec_06),
    (("07a",), spec_07),
    (("08c", "08d", "08e"), spec_08),
    (("09a",), spec_09),
    (("10a", "10d", "10f"), spec_10),
    (("B5b", "B6a", "B6b", "B6c", "B7a", "B7d", "B9a", "B9b", "B9c"), spec_b),
    (("D1a", "D1b", "D1c", "D1d", "D1e"), spec_d1),
    (("C4d", "C4e", "C5a"), spec_c),
]


def build_grid(tables: dict[str, pd.DataFrame], public: dict | None = None) -> Grid:
    g = Grid(tables)
    pub = dict(public or {})
    for codes, spec in SPECS:
        if any(g.table(c)[0] for c in codes):
            spec(g, pub)
    return g


def protect_tables(tables: dict[str, pd.DataFrame], public: dict | None = None) -> dict[str, pd.DataFrame]:
    """The same tables with every cell hidden that would let a reader work out a count of 1-10."""
    g = build_grid(tables, public)
    return g.apply(g.protect())


def audit_tables(tables: dict[str, pd.DataFrame], public: dict | None = None) -> list[str]:
    """Readable list of the counts of 1-10 a reader can work out from these tables."""
    g = build_grid(tables, public)
    known, _, _ = g._reader_knowledge()
    out = list(g.pct_leaks())
    for p in g.problems():
        if p["kind"] == "cell":
            c = g.cells[p["cell"]]
            where = c.where or "an unseen count (difference between shown cells)"
            out.append(f"{where}: worked out as {round(p['value'])}")
        else:
            cells = [g.cells[k].where or "unseen" for k in p["cells"]]
            out.append(f"sum of {len(cells)} hidden cells = {round(p['value'])}: {cells[:4]}")
    return out
