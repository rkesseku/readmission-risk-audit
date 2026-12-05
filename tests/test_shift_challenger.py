import numpy as np
import pandas as pd
import pytest

from readmit.challenger import SEQUENCE, add_sequence_features, run_challengers
from readmit.data import clean
from readmit.shift import (
    calibration_in_the_large,
    development_set,
    group_masks,
    later_mask,
    local_recalibration,
    recalibrate,
    run_shift,
)


def _miscalibrated(n=6000, shift=0.8, seed=0):
    rng = np.random.default_rng(seed)
    z = rng.normal(-2.0, 0.8, n)
    y = (rng.random(n) < 1 / (1 + np.exp(-(z + shift)))).astype(int)
    p = 1 / (1 + np.exp(-z))
    return y, p, rng.integers(0, n // 2, n)


def test_calibration_in_the_large_recovers_offset():
    y, p, _ = _miscalibrated(n=40000, shift=0.8)
    assert calibration_in_the_large(y, p) == pytest.approx(0.8, abs=0.05)
    y0, p0, _ = _miscalibrated(n=40000, shift=0.0)
    assert abs(calibration_in_the_large(y0, p0)) < 0.05


def test_intercept_recalibration_fixes_offset():
    y, p, _ = _miscalibrated(n=20000, shift=0.8)
    fixed = recalibrate(y[:2000], p[:2000], p[2000:], "intercept")
    assert abs(calibration_in_the_large(y[2000:], fixed)) < 0.15
    assert abs(calibration_in_the_large(y[2000:], p[2000:])) > 0.6


def test_local_recalibration_improves_ece_on_shifted_data():
    y, p, g = _miscalibrated(n=8000, shift=0.8)
    res = local_recalibration(y, p, g, sizes=(500,), repeats=5)
    r = res["500"]
    assert r["intercept"]["ece"]["median"] < r["none"]["ece"]["median"]
    assert r["repeats"] == 5


def test_holdout_masks_and_patient_disjoint_development(raw):
    df = clean(raw)
    later = later_mask(df, 0.2)
    assert 0.15 < later.mean() < 0.25
    assert df.loc[later, "encounter_id"].min() > df.loc[~later, "encounter_id"].max()
    for _, _, mask in group_masks(df):
        dev = development_set(df, mask, patient_disjoint=True)
        assert not set(dev["patient_nbr"]) & set(df.loc[mask, "patient_nbr"])


def test_run_shift_synthetic(raw):
    res = run_shift(clean(raw), n_boot=10, n_jobs=1, fast=True)
    assert 0 < res["reference"]["auroc"] < 1
    assert res["holdouts"] and res["holdouts"][0]["name"] == "later_encounters"
    h = res["holdouts"][0]
    assert h["auroc_ci"][0] <= h["auroc_ci"][1]
    assert "recalibration" in h and h["subgroups"]


def test_sequence_features_use_only_earlier_encounters():
    df = pd.DataFrame({
        "patient_nbr": [1, 1, 1, 2],
        "encounter_id": [30, 10, 20, 5],
        "time_in_hospital": [7, 3, 5, 2], "num_medications": [9, 4, 6, 1],
        "num_lab_procedures": [1, 2, 3, 4], "number_diagnoses": [5, 3, 4, 2],
        "num_procedures": [0, 1, 0, 0], "discharge_disposition_id": [1, 3, 1, 1],
        "insulin": ["No", "Up", "No", "No"], "readmitted": ["NO", "<30", ">30", "NO"],
        "diag_1_group": ["Circulatory", "Circulatory", "Diabetes", "Other"],
        "prior_encounters": [2.0, 0.0, 1.0, 0.0], "prior_days": [8.0, 0.0, 3.0, 0.0],
    })
    out = add_sequence_features(df)
    first = out.loc[1]  # encounter 10 is patient 1's first
    assert all(first[c] == 0.0 for c in SEQUENCE)
    second = out.loc[2]  # encounter 20 follows 10
    assert second["prev_time_in_hospital"] == 3 and second["prev_readmit30"] == 1.0
    assert second["prev_discharged_snf"] == 1.0 and second["prev_insulin"] == 1.0
    assert second["delta_num_medications"] == 2
    third = out.loc[0]  # encounter 30 follows 20
    assert third["prev_time_in_hospital"] == 5 and third["prev_readmit30"] == 0.0
    assert third["prior_same_diag_group"] == 1.0  # one earlier Circulatory encounter
    assert third["prior_mean_days"] == pytest.approx(4.0)
    # changing a later encounter never changes an earlier one's features
    df2 = df.copy()
    df2.loc[0, ["time_in_hospital", "readmitted"]] = [99, "<30"]
    out2 = add_sequence_features(df2)
    pd.testing.assert_series_equal(out.loc[2, SEQUENCE], out2.loc[2, SEQUENCE])


def test_run_challengers_synthetic(raw):
    pytest.importorskip("lightgbm")
    res = run_challengers(clean(raw), n_boot=10, n_jobs=1, fast=True)
    assert set(res["models"]) == {"xgboost", "xgboost_sequence", "lightgbm_native"}
    for name in ("xgboost_sequence", "lightgbm_native"):
        row = res["models"][name]
        assert isinstance(row["kept"], bool)
        d = row["test_auroc_diff_vs_xgboost"]
        assert d["ci"][0] <= d["ci"][1]


def test_run_challengers_without_lightgbm(raw):
    res = run_challengers(clean(raw), n_boot=10, n_jobs=1, fast=True, lightgbm=False)
    assert set(res["models"]) == {"xgboost", "xgboost_sequence"}
