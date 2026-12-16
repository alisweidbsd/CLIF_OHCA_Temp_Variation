"""Complementary suppression: no count of 1-10 can be worked out from what a table shows.

The numbers below are invented. They reproduce the patterns found when the outputs were reviewed
(a funnel step and a Table 1 row that a reader could subtract), not any site's counts.
"""

import pandas as pd

from utils.disclosure import MASKED, PRIMARY, SHOWN, Grid, parse_count
from utils.disclosure_specs import audit_tables, protect_tables
from utils.outputs import small_cell_violations


def funnel():
    return pd.DataFrame({
        "Step": ["ICU within 24 h of ED arrival", "  … excluded: no invasive ventilation within 24 h",
                 "On invasive ventilation within 24 h", "  … excluded: not the patient's first qualifying encounter",
                 "First qualifying encounter per patient", "  … excluded: no temperature reading in the first 72 h",
                 "FINAL PRIMARY COHORT"],
        "Encounters": ["2,140", "52", "2,088", "suppressed (n<11)", "2,081", "suppressed (n<11)", "2,077"],
        "Patients": ["2,134", "—", "2,081", "—", "2,081", "—", "2,077"],
    })


def race_block():
    return pd.DataFrame({
        "Variable": ["**N (encounters)**", "**Race**", "    Black", "    Unknown", "    White", "    Other",
                     "    Asian", "    AIAN", "    NHPI"],
        "Overall": ["2,077", "", "1,662 (80.0%)", "214 (10.3%)", "165 (7.9%)", "30 (1.4%)", "<11 (—)", "<11 (—)", "<11 (—)"],
        "Survived to discharge": ["690", "", "545 (79.0%)", "61 (8.8%)", "77 (11.2%)", "<11 (—)", "0 (0.0%)", "0 (0.0%)", "<11 (—)"],
        "Died in hospital": ["1,387", "", "1,117 (80.5%)", "153 (11.0%)", "88 (6.3%)", "24 (1.7%)", "<11 (—)", "<11 (—)", "0 (0.0%)"],
        "p-value": ["", "0.044", "", "", "", "", "", "", ""],
    })


def test_parse_count():
    assert parse_count("2,088") == (SHOWN, 2088.0)
    assert parse_count("29 (7.2%)") == (SHOWN, 29.0)
    assert parse_count("<11 (—)")[0] == PRIMARY
    assert parse_count("suppressed (n<11)")[0] == PRIMARY
    assert parse_count("suppressed")[0] == MASKED
    assert parse_count("60 [48–68]") == (None, None)      # a median [IQR] is not a count
    assert parse_count(float("nan"))[0] == PRIMARY


def test_funnel_step_cannot_be_recovered_by_subtraction():
    tables = {"01b_cohort_funnel": funnel()}
    assert audit_tables(tables, {"N": 2077})               # 2,088 - 2,081 = 7 before protection
    out = protect_tables(tables, {"N": 2077})
    f = out["01b_cohort_funnel"]
    assert audit_tables(out, {"N": 2077}) == []
    assert f.loc[6, "Encounters"] == "2,077"                # the final cohort is never hidden
    assert f.loc[0, "Encounters"] == "2,140"
    assert f.loc[2, "Encounters"] == "2,088"                # the step before stays
    assert f.loc[4, "Encounters"] == "suppressed"           # the step in between is hidden
    assert f.loc[0, "Patients"] == "suppressed"             # 2,140 - 2,134 = 6 extra encounters
    assert not small_cell_violations(f)


def test_table1_hides_the_fewest_cells():
    tables = {"06a_table1_by_survival": race_block()}
    out = protect_tables(tables, {"N": 2077})
    t = out["06a_table1_by_survival"]
    assert audit_tables(out, {"N": 2077}) == []
    hidden = (t != race_block()).values.sum()
    assert hidden == 3, t                                   # minimum for this block
    assert t.loc[0, "Overall"] == "2,077"


def test_complement_of_a_percentage_is_protected():
    # 94 of 100 died -> 6 survived: the n (%) cell must go
    g = Grid({"x_05a_t": pd.DataFrame({"v": ["94 (94.0%)"], "d": ["100"]})})
    d = g.count("x_05a_t", 0, "d", priority=9)
    g.complement(d, g.count("x_05a_t", 0, "v"))
    assert g.problems()
    out = g.apply(g.protect())["x_05a_t"]
    assert out.loc[0, "v"] == "suppressed (—)"


def test_protection_is_idempotent():
    once = protect_tables({"06a_table1_by_survival": race_block()}, {"N": 2077})
    twice = protect_tables(once, {"N": 2077})
    pd.testing.assert_frame_equal(once["06a_table1_by_survival"], twice["06a_table1_by_survival"])


def test_tables_without_a_spec_pass_through_unchanged():
    df = pd.DataFrame({"Measure": ["a"], "Value": ["5"]})
    out = protect_tables({"04b_time_to_first_fever": df})
    pd.testing.assert_frame_equal(out["04b_time_to_first_fever"], df)
