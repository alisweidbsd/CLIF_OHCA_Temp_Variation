"""Complementary (secondary) suppression: no count of 1-10 may be worked out from what is shown.

The primary rule (utils.outputs) hides every count of 1-10. That is not enough on its own:
when a table also shows a total, the hidden count is the total minus the other cells
(e.g. 2,088 - 2,081 = 7 in a cohort funnel), and a percentage with its denominator gives the
count back. This module finds such derivations and hides as few extra cells as possible so
that none of them reveals a count of 1-10.

How it works
  * Each shared table is described by a *spec* (one per output code, e.g. '06a'): which cells
    add up to which (a total = the sum of its parts), and which counts sit next to an implied
    complement (n of N shown -> N - n is known too). Specs read the formatted tables, so they
    see exactly what a reader sees.
  * The engine plays the reader: starting from the shown numbers it solves every sum that has
    one unknown cell, repeats until nothing new can be worked out, and then flags
      - any hidden cell whose value is now known and is 1-10, and
      - any group of >= 2 hidden cells whose known sum is 1-10.
  * For each problem it hides the cheapest shown cell that breaks the derivation (lowest
    priority, then smallest value; totals such as the cohort size are never hidden), and
    starts again until no problem is left.

Hidden-for-protection cells are shown as "suppressed" (or "suppressed (—)" inside n (%)
cells); counts of 1-10 keep "suppressed (n<11)" / "<11 (—)".

Accepted, documented exceptions: differences between consecutive "number at risk" values
in a survival / cumulative-incidence table (standard practice for risk tables), and
derivations that need a model or a median rather than a sum.
"""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

MIN_CELL = 11
PRIMARY_LABELS = {"suppressed (n<11)", "<11 (—)", "<11"}
SECONDARY = "suppressed"
SECONDARY_NPCT = "suppressed (—)"
SECONDARY_NOTE = "n suppressed (protects a <11 count)"
_LEADING_INT = re.compile(r"^\s*(-?\d[\d,]*)(?:\.0+)?\s*(\(|$)")
_PCT = re.compile(r"^\s*(\d[\d,]*)\s*\((\d+(?:\.\d+)?)%\)")

# Cell states, as a reader sees them.
SHOWN, PRIMARY, MASKED, HIDDEN, CONST = "shown", "primary", "masked", "hidden", "const"


def is_small(v) -> bool:
    return v is not None and 1 <= v < MIN_CELL


@dataclass
class Cell:
    state: str
    value: float | None = None          # shown / const value (masked: the value before masking, if known)
    where: tuple | None = None          # (table name, row index, column) for cells that live in a table
    kind: str = "count"                 # 'count' or 'pct' (a percentage that reveals a count)
    priority: int = 1                   # higher = hide only if nothing cheaper breaks the derivation
    links: list = field(default_factory=list)   # other (table, row, column) cells blanked with this one


@dataclass
class Grid:
    """The cells of one or more tables, and the sums that link them."""

    tables: dict[str, pd.DataFrame]
    cells: dict[object, Cell] = field(default_factory=dict)
    constraints: list[tuple[object, list[object]]] = field(default_factory=list)
    pct_of: list[tuple[object, object]] = field(default_factory=list)   # (n (%) cell, its denominator cell)
    _n: int = 0

    # ----- building ---------------------------------------------------------------------------------

    def table(self, code: str) -> tuple[str, pd.DataFrame] | tuple[None, None]:
        """(name, DataFrame) of the table whose name contains this output code (e.g. '06a')."""
        for name, df in self.tables.items():
            if re.search(rf"(^|_){re.escape(code)}_", name):
                return name, df
        return None, None

    def _new(self, cell: Cell) -> object:
        self._n += 1
        key = ("_", self._n)
        self.cells[key] = cell
        return key

    def const(self, value: float) -> object:
        """A number every reader knows (e.g. the cohort size, published elsewhere)."""
        return self._new(Cell(CONST, float(value)))

    def hidden(self) -> object:
        """A count that is never shown (e.g. the 'no' of a yes / no row)."""
        return self._new(Cell(HIDDEN))

    def count(self, name: str, row, col, priority: int = 1, nan: str = "primary") -> object | None:
        """The count shown in one table cell. Returns None if the cell holds no count.
        nan: what an empty / NaN cell means - 'primary' (suppressed 1-10) or 'none' (no count)."""
        key = (name, row, col)
        if key in self.cells:
            return key
        state, value = parse_count(self.tables[name].at[row, col], nan)
        if state is None:
            return None
        self.cells[key] = Cell(state, value, where=key, priority=priority)
        return key

    def pct_count(self, name: str, row, col, denom: object, priority: int = 1) -> object | None:
        """A percentage cell that, with its denominator cell, reveals a count."""
        key = (name, row, col)
        if key in self.cells:
            return key
        raw = self.tables[name].at[row, col]
        d = self.cells.get(denom)
        if pd.isna(raw) or str(raw).strip() == "":
            if d is not None and d.state in (SHOWN, CONST) and d.value == 0:
                state, value = SHOWN, 0.0
            elif d is not None and d.state in (PRIMARY, MASKED):
                # Blank because the denominator is hidden (e.g. a quarter of 1-10 patients), so the count
                # can also be 0, which needs no protection. It is still flagged if it works out as 1-10.
                state, value = MASKED, None
            else:
                state, value = PRIMARY, None
        elif isinstance(raw, str) and raw.strip() == SECONDARY:
            state, value = MASKED, None
        elif d is not None and d.state in (SHOWN, CONST):
            state, value = SHOWN, float(round(float(raw) * d.value / 100))
        else:
            state, value = MASKED, None   # a percentage of an unknown denominator reveals nothing alone
        self.cells[key] = Cell(state, value, where=key, kind="pct", priority=priority)
        return key

    def add(self, total: object, parts: list[object], derive: bool = True) -> None:
        """total = sum(parts). None members are ignored (cells that hold no count).
        derive=False: only check the sum of the hidden parts (a relation the reader can already
        reach by chaining other sums; using it to derive again would only add redundant routes)."""
        parts = [p for p in parts if p is not None]
        if total is None or not parts:
            return
        self.constraints.append((total, parts, derive))

    def complement(self, total: object, part: object) -> object | None:
        """total = part + (an unseen remainder); returns the remainder cell."""
        if total is None or part is None:
            return None
        rest = self.hidden()
        self.add(total, [part, rest])
        return rest

    def percent_of(self, cell: object, denom: object) -> None:
        """An 'n (p%)' cell whose percentage is of `denom`: n and p together reveal denom, so when
        denom is hidden (or a count of 1-10) the percentage is dropped from the shown cell."""
        if cell is not None and denom is not None:
            self.pct_of.append((cell, denom))

    def denom_hidden(self, denom: object, masked: set) -> bool:
        d = self.cells[denom]
        return denom in masked or d.state in (PRIMARY, MASKED)

    def pct_leaks(self) -> list[str]:
        """Shown 'n (p%)' cells whose percentage reveals a hidden or small denominator."""
        out = []
        for cell, denom in self.pct_of:
            c = self.cells[cell]
            if c.where is None or c.state != SHOWN or not c.value or not self.denom_hidden(denom, set()):
                continue
            if _PCT.match(str(self.tables[c.where[0]].at[c.where[1], c.where[2]])):
                out.append(f"{c.where}: its percentage reveals a hidden denominator {self.cells[denom].where or ''}")
        return out

    def same(self, a: object, b: object) -> None:
        """Two cells that always hold the same number (e.g. one count shown in two tables)."""
        self.add(a, [b])

    # ----- solving ----------------------------------------------------------------------------------

    def _reader_knowledge(self) -> tuple[dict, dict, dict]:
        """Values a reader can work out: shown and public cells, then every sum with one unknown.
        Returns (known values, constraints per cell, which constraint gave each derived value)."""
        known = {k: c.value for k, c in self.cells.items() if c.state in (SHOWN, CONST)}
        members = defaultdict(list)
        for i, (t, parts, derive) in enumerate(self.constraints):
            if derive:
                for m in (t, *parts):
                    members[m].append(i)
        unknown_n = [sum(m not in known for m in (t, *parts)) if d else -1 for t, parts, d in self.constraints]
        queue = [i for i, n in enumerate(unknown_n) if n == 1]
        source = {}
        while queue:
            i = queue.pop()
            if unknown_n[i] != 1:
                continue
            t, parts, _ = self.constraints[i]
            missing = next(m for m in (t, *parts) if m not in known)
            if missing == t:
                val = sum(known[p] for p in parts)
            else:
                val = known[t] - sum(known[p] for p in parts if p != missing)
            known[missing] = val
            source[missing] = i
            for j in members[missing]:
                unknown_n[j] -= 1
                if unknown_n[j] == 1:
                    queue.append(j)
        return known, members, source

    def problems(self) -> list[dict]:
        """Every way a reader can get a count of 1-10 that is not shown."""
        known, _, _ = self._reader_knowledge()
        out = []
        for k, c in self.cells.items():
            if c.state in (PRIMARY, MASKED, HIDDEN) and k in known:
                v = known[k]
                if c.state == PRIMARY or is_small(round(v)):
                    out.append({"kind": "cell", "cell": k, "value": v, "id": ("cell", k)})
        for i, (t, parts, _) in enumerate(self.constraints):
            if t not in known:
                continue
            hidden_parts = [p for p in parts if p not in known]
            if len(hidden_parts) >= 2:
                s = known[t] - sum(known[p] for p in parts if p in known)
                if is_small(round(s)):
                    out.append({"kind": "sum", "constraint": i, "cells": hidden_parts, "value": s, "id": ("sum", i)})
        return out

    def _candidates(self, problem: dict, known: dict, source: dict) -> dict[object, int]:
        """Shown cells on the derivation of this problem (cell -> steps back along it)."""
        start = source.get(problem["cell"]) if problem["kind"] == "cell" else problem["constraint"]
        frontier, done, found, dist = [start] if start is not None else [], set(), {}, 1
        while frontier:
            nxt = []
            for i in frontier:
                if i in done:
                    continue
                done.add(i)
                t, parts, _ = self.constraints[i]
                for m in (t, *parts):
                    c = self.cells[m]
                    if c.state == SHOWN and c.value not in (0, None):
                        found.setdefault(m, dist)
                    elif m in source and source[m] not in done:   # a derived value: follow how it was derived
                        nxt.append(source[m])
            frontier, dist = nxt, dist + 1
        return found

    def protect(self, max_rounds: int = 10_000, try_n: int = 40) -> list[object]:
        """Hide shown cells until no problem is left; returns the cells hidden for protection.
        Each round takes the first problem and hides the shown cell on its derivation that
        (1) removes that problem, (2) has the lowest priority, (3) leaves the fewest problems,
        (4) is closest to it, (5) is smallest."""
        masked = []
        for _ in range(max_rounds):
            probs = self.problems()
            if not probs:
                # Clean-up: show again every hidden cell that turned out not to be needed
                # (most important / largest first), so as few cells as possible stay hidden.
                for c in sorted(masked, key=lambda m: (-self.cells[m].priority, -(self.cells[m].value or 0))):
                    self.cells[c].state = SHOWN
                    if self.problems():
                        self.cells[c].state = MASKED
                return [c for c in masked if self.cells[c].state == MASKED]
            target = probs[0]
            known, _, source = self._reader_knowledge()
            cand = self._candidates(target, known, source)
            if not cand:
                raise ValueError(f"Cannot protect {target}: no shown cell breaks the derivation. "
                                 "Check the table spec in utils/disclosure_specs.py.")
            ranked = sorted(cand, key=lambda m: (self.cells[m].priority, cand[m], self.cells[m].value, str(m)))[:try_n]
            best, best_key = None, None
            for c in ranked:
                self.cells[c].state = MASKED
                after = self.problems()
                self.cells[c].state = SHOWN
                fixes = all(p["id"] != target["id"] for p in after)
                key = (not fixes, self.cells[c].priority, len(after), cand[c], self.cells[c].value)
                if best_key is None or key < best_key:
                    best, best_key = c, key
            self.cells[best].state = MASKED
            masked.append(best)
        raise RuntimeError("complementary suppression did not converge")

    def apply(self, masked: list[object]) -> dict[str, pd.DataFrame]:
        """Tables with the masked cells replaced (text cells) or blanked (numeric cells)."""
        out = {n: df.copy() for n, df in self.tables.items()}

        def blank(name, row, col, kind):
            df = out[name]
            raw = df.at[row, col]
            if kind == "pct" or pd.api.types.is_numeric_dtype(df[col]):
                if pd.api.types.is_integer_dtype(df[col]) and str(df[col].dtype) != "Int64":
                    df[col] = df[col].astype("Int64")        # keep integers printing as integers
                df.at[row, col] = pd.NA if str(df[col].dtype) == "Int64" else np.nan
                if "note" in df.columns and not str(df.at[row, "note"] if pd.notna(df.at[row, "note"]) else "").strip():
                    if df["note"].dtype != object:
                        df["note"] = df["note"].astype(object)
                    df.at[row, "note"] = SECONDARY_NOTE
            else:
                df.at[row, col] = SECONDARY_NPCT if "(" in str(raw) else SECONDARY

        for k in masked:
            c = self.cells[k]
            if c.where is not None:
                blank(*c.where, c.kind)
            for name, row, col in c.links:
                blank(name, row, col, "pct")
        # A shown 'n (p%)' whose denominator is hidden would give the denominator back: drop the %.
        hidden = set(masked)
        for cell, denom in self.pct_of:
            c = self.cells[cell]
            if c.where is None or cell in hidden or not self.denom_hidden(denom, hidden):
                continue
            name, row, col = c.where
            m = _PCT.match(str(out[name].at[row, col]))
            if m:
                out[name].at[row, col] = f"{m.group(1)} (—)"
        return out


def parse_count(raw, nan: str = "primary") -> tuple[str | None, float | None]:
    """(state, value) of one displayed count."""
    if raw is None or (not isinstance(raw, str) and pd.isna(raw)):
        return (PRIMARY, None) if nan == "primary" else (None, None)
    if isinstance(raw, (int, float, np.integer, np.floating)):
        return SHOWN, float(raw)
    s = str(raw).strip()
    if s in PRIMARY_LABELS or s.startswith("<11"):
        return PRIMARY, None
    if s in (SECONDARY, SECONDARY_NPCT):
        return MASKED, None
    m = _LEADING_INT.match(s)
    if m:
        return SHOWN, float(m.group(1).replace(",", ""))
    if s == "" and nan == "primary":
        return PRIMARY, None
    return None, None
