"""Code lists that define the cohort and the TTM signals.

All diagnosis codes are compared after normalisation (upper case, dots and
spaces removed), so "I46.9", "i46.9" and "I469" are treated the same.
Every diagnosis code must be present on admission (poa_present 1, or Y at sites
that store it as text) so that cardiac arrests that happened inside the hospital
are not counted as OHCA.

hospital_diagnosis is finalised after discharge, so it is used ONLY to define
who is in the cohort - never as a predictor.
"""

from __future__ import annotations

import pandas as pd

# Primary OHCA definition: cardiac arrest codes.
#   ICD-10-CM I46.2 cardiac arrest due to underlying cardiac condition
#             I46.8 cardiac arrest due to other underlying condition
#             I46.9 cardiac arrest, cause unspecified
#   ICD-9-CM  427.5 cardiac arrest (US data before October 2015)
CARDIAC_ARREST = {"ICD10CM": ["I462", "I468", "I469"], "ICD9CM": ["4275"]}

# Expanded definition adds arrests coded by rhythm or by their consequence,
# which can be coded without I46 / 427.5. These require IMV within 24 h too.
#   ICD-10-CM I49.01 ventricular fibrillation, I49.02 ventricular flutter
#   ICD-9-CM  427.41 ventricular fibrillation, 427.42 ventricular flutter
VF_VFL = {"ICD10CM": ["I4901", "I4902"], "ICD9CM": ["42741", "42742"]}
#   ICD-10-CM G93.1 anoxic brain damage, not elsewhere classified
#   ICD-9-CM  348.1 anoxic brain damage
ANOXIC_BRAIN_INJURY = {"ICD10CM": ["G931"], "ICD9CM": ["3481"]}

CODE_PATHS = {
    "cardiac_arrest": CARDIAC_ARREST,
    "vf_vfl": VF_VFL,
    "anoxic_brain_injury": ANOXIC_BRAIN_INJURY,
}
CODE_PATH_LABELS = {
    "cardiac_arrest": "Cardiac arrest (I46.2/I46.8/I46.9; 427.5)",
    "vf_vfl": "VF / ventricular flutter (I49.01/I49.02; 427.41/427.42)",
    "anoxic_brain_injury": "Anoxic brain injury (G93.1; 348.1)",
}

# ICD-10-PCS whole-body hypothermia ("6A4Z0ZZ" single, "6A4Z1ZZ" multiple).
# Only usable if the site populates ICD-10-PCS in patient_procedures.
TTM_PROCEDURE_ICD10PCS = ["6A4Z0ZZ", "6A4Z1ZZ"]

# Continuous neuromuscular blockers: used for shivering control during TTM.
PARALYTICS = ["cisatracurium", "rocuronium", "vecuronium"]

# Vasopressors / inotropes for Table 1 and Cox adjustment (CLIF 2.1 med_category).
VASOPRESSORS = [
    "norepinephrine", "epinephrine", "phenylephrine", "vasopressin",
    "dopamine", "dobutamine", "milrinone", "angiotensin",
]


def normalize_code(code: pd.Series) -> pd.Series:
    return code.astype("string").str.upper().str.replace(r"[.\s]", "", regex=True)


def normalize_format(fmt: pd.Series) -> pd.Series:
    """'ICD-10-CM', 'icd10cm', 'ICD10CM' -> 'ICD10CM'."""
    return fmt.astype("string").str.upper().str.replace(r"[^A-Z0-9]", "", regex=True)


# hospital_diagnosis.poa_present: 1 / 0 in CLIF 2.1, Y / N at some sites (the MAP kit reads both too).
# Every other value (empty, U = unknown, W = clinically undetermined) is not counted as present.
POA_YES = {"1", "y", "yes", "true", "t"}


def is_present_on_admission(flag: pd.Series) -> pd.Series:
    text = flag.astype("string").str.strip().str.lower().str.replace(r"\.0+$", "", regex=True)   # 1.0 -> 1
    return text.isin(POA_YES)


def flag_code_paths(dx: pd.DataFrame) -> pd.DataFrame:
    """One row per hospitalization_id with a True/False column per code path.

    Only diagnoses present on admission count. Also reports which ICD
    version matched, so notebook 01 can show ICD-9 vs ICD-10 capture.
    """
    d = dx.assign(
        code=normalize_code(dx["diagnosis_code"]),
        fmt=normalize_format(dx["diagnosis_code_format"]),
    )
    d = d[is_present_on_admission(d["poa_present"])]
    out = pd.DataFrame({"hospitalization_id": d["hospitalization_id"].unique()})
    for path, codes in CODE_PATHS.items():
        for version, code_list in codes.items():
            hit = d.loc[(d["fmt"] == version) & d["code"].isin(code_list), "hospitalization_id"]
            out[f"{path}_{version}"] = out["hospitalization_id"].isin(hit)
        out[path] = out[[f"{path}_{v}" for v in codes]].any(axis=1)
    return out


def is_ttm_procedure(code: pd.Series, fmt: pd.Series) -> pd.Series:
    return (normalize_format(fmt) == "ICD10PCS") & normalize_code(code).isin(TTM_PROCEDURE_ICD10PCS)
