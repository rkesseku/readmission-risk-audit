import numpy as np
import pandas as pd

from readmit.lace import charlson, lace_score


def _rows(**cols):
    base = {"time_in_hospital": 1, "admission_type_id": 3, "number_emergency": 0,
            "diag_1": "V57", "diag_2": "?", "diag_3": "?"}
    base.update(cols)
    return pd.DataFrame([base])


def test_charlson_diabetes_floor_and_weights():
    assert charlson(_rows())[0] == 1  # every patient has diabetes
    assert charlson(_rows(diag_1="250.42"))[0] == 2  # diabetes with renal complication
    assert charlson(_rows(diag_1="250.83"))[0] == 1  # other complication: uncomplicated weight
    assert charlson(_rows(diag_1="428", diag_2="585"))[0] == 1 + 1 + 2
    # metastatic cancer overrides the plain malignancy item
    assert charlson(_rows(diag_1="174", diag_2="197"))[0] == 1 + 6


def test_lace_points():
    assert lace_score(_rows())[0] == 1 + 0 + 1 + 0
    row = _rows(time_in_hospital=8, admission_type_id=1, number_emergency=7, diag_1="197",
                diag_2="428", diag_3="585")
    # L: 7-13 days = 5, A: emergency = 3, C: 1+6+1+2 = 10 -> 5, E: capped at 4
    assert lace_score(row)[0] == 5 + 3 + 5 + 4
    assert lace_score(_rows(time_in_hospital=14))[0] == 7 + 0 + 1 + 0


def test_lace_range_on_synthetic(raw):
    from readmit.data import clean

    s = lace_score(clean(raw))
    assert np.all((s >= 0) & (s <= 19))
