"""An adapted LACE index (van Walraven et al., 2010), the standard bedside readmission score.

LACE adds points for Length of stay, Acuity of admission, Comorbidity (Charlson index) and
Emergency-department visits in the previous six months. This data set forces three adaptations,
so the score here is an approximation of LACE, not the validated instrument:

* **Acuity** is an emergency admission type (``admission_type_id`` 1).
* **Charlson** is computed from only the three recorded ICD-9 codes, using Deyo-style 3-digit
  categories. Every patient in the cohort has diabetes, so the diabetes item always scores at
  least 1 (2 with a coded diabetic end-organ complication, 250.4-250.6).
* **Emergency visits** are ``number_emergency``, which covers the previous *year*, not six months.

Points: length of stay <1 day 0, 1 day 1, 2 days 2, 3 days 3, 4-6 days 4, 7-13 days 5, 14+ days 7.
Acuity 3. Charlson 0-3 scores its own value, 4 or more scores 5. Emergency visits score their
count, capped at 4. The total runs from 0 to 19.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# (category, weight, predicate on the numeric ICD-9 code); categories in the same family keep
# only the heavier one (metastatic over malignancy, severe over mild liver disease).
CHARLSON = [
    ("mi", 1, lambda v: int(v) in (410, 412)),
    ("chf", 1, lambda v: int(v) == 428),
    ("pvd", 1, lambda v: int(v) in (440, 441, 443)),
    ("cvd", 1, lambda v: 430 <= v < 439),
    ("dementia", 1, lambda v: int(v) == 290),
    ("copd", 1, lambda v: 490 <= v < 497 or 500 <= v < 506),
    ("rheum", 1, lambda v: int(v) in (710, 714, 725)),
    ("ulcer", 1, lambda v: 531 <= v < 535),
    ("liver_mild", 1, lambda v: int(v) == 571),
    ("hemiplegia", 2, lambda v: int(v) in (342, 344)),
    ("renal", 2, lambda v: int(v) in (582, 583, 585, 586, 588)),
    ("malignancy", 2, lambda v: 140 <= v < 196 or 200 <= v < 209),
    ("liver_severe", 3, lambda v: int(v) == 572 or 456.0 <= v < 456.3),
    ("metastatic", 6, lambda v: 196 <= v < 200),
    ("aids", 6, lambda v: 42 <= v < 45),
]
OVERRIDES = {"malignancy": "metastatic", "liver_mild": "liver_severe"}


def _num(code: object) -> float | None:
    s = str(code).strip()
    if not s or s[0] in "VE?" or s == "nan":
        return None
    try:
        return float(s)
    except ValueError:
        return None


def charlson(df: pd.DataFrame) -> np.ndarray:
    """Approximate Charlson index from diag_1..3, with diabetes scored for every patient."""
    codes = [df[f"diag_{k}"].map(_num).to_numpy() for k in (1, 2, 3)]
    hits = {}
    for name, _, pred in CHARLSON:
        h = np.zeros(len(df), bool)
        for c in codes:
            h |= np.array([v is not None and not np.isnan(v) and bool(pred(v)) for v in c])
        hits[name] = h
    for light, heavy in OVERRIDES.items():
        hits[light] &= ~hits[heavy]
    score = np.zeros(len(df))
    for name, w, _ in CHARLSON:
        score += w * hits[name]
    dm_comp = np.zeros(len(df), bool)
    for c in codes:
        dm_comp |= np.array([v is not None and not np.isnan(v) and int(v) == 250
                             and 4 <= int((v - 250) * 10 + 1e-9) <= 6 for v in c])
    return score + np.where(dm_comp, 2, 1)


def lace_score(df: pd.DataFrame) -> np.ndarray:
    los = df["time_in_hospital"].to_numpy()
    l_pts = np.select([los < 1, los == 1, los == 2, los == 3, los <= 6, los <= 13],
                      [0, 1, 2, 3, 4, 5], default=7)
    a_pts = np.where(df["admission_type_id"].astype(int).to_numpy() == 1, 3, 0)
    c = charlson(df)
    c_pts = np.where(c >= 4, 5, c)
    e_pts = np.minimum(df["number_emergency"].to_numpy(), 4)
    return (l_pts + a_pts + c_pts + e_pts).astype(float)
