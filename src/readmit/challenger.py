"""Two attempts to beat the headline XGBoost, judged by the experiment's selection rule.

1. **Sequence features.** The history block summarises all earlier encounters. This adds what
   the *immediately previous* encounter looked like (length of stay, medications, diagnoses,
   discharge destination, whether it was followed by a <30-day readmission), the change since then,
   the gap in ``encounter_id`` (a rough proxy for elapsed time) and how often the current primary
   diagnosis group was seen before. Everything uses earlier encounters only.
2. **LightGBM with native categoricals.** Categorical variables are passed as categories instead
   of one-hot columns, which lets the model use the raw ICD-9 codes (several hundred levels each)
   that one-hot encoding could not carry.

A challenger is "kept" only if it beats XGBoost on both the validation and the calibration split
(the rule used by ``readmit experiment``). Test AUROC differences are reported with paired,
patient-clustered bootstrap CIs whether or not the challenger is kept.
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd

from .config import FINAL_HISTORY, FINAL_RICH_DIAG, FINAL_XGB_PARAMS
from .data import CATEGORICAL, HISTORY, MEDICATIONS, NUMERIC, RICH_DIAG, Featurizer, patient_split
from .metrics import auroc_stat, brier, ece, paired_cluster_bootstrap_diff
from .models import XGBModel

SEQUENCE = [
    "prev_time_in_hospital", "prev_num_medications", "prev_num_lab_procedures",
    "prev_number_diagnoses", "prev_num_procedures", "prev_discharged_home",
    "prev_discharged_snf", "prev_insulin", "prev_readmit30", "prev_same_diag_group",
    "delta_num_medications", "delta_number_diagnoses", "log_encounter_gap",
    "prior_same_diag_group", "prior_mean_days",
]


def add_sequence_features(df: pd.DataFrame) -> pd.DataFrame:
    """Features of the previous encounter of the same patient (``encounter_id`` order).

    First encounters get 0 for every ``prev_*``/``delta_*`` value and for the gap; the
    ``is_first_encounter`` history flag tells the model which rows those are.
    """
    out = df.sort_values(["patient_nbr", "encounter_id"]).copy()
    g = out.groupby("patient_nbr", sort=False)
    first = g.cumcount() == 0

    def prev(col):
        return g[col].shift(1)

    for src in ("time_in_hospital", "num_medications", "num_lab_procedures",
                "number_diagnoses", "num_procedures"):
        out[f"prev_{src}"] = prev(src).astype(float)
    disp = prev("discharge_disposition_id")
    out["prev_discharged_home"] = (disp == 1).astype(float)
    out["prev_discharged_snf"] = (disp == 3).astype(float)
    out["prev_insulin"] = (prev("insulin") != "No").astype(float)
    out["prev_readmit30"] = (prev("readmitted") == "<30").astype(float)
    out["prev_same_diag_group"] = (prev("diag_1_group") == out["diag_1_group"]).astype(float)
    out["delta_num_medications"] = out["num_medications"] - out["prev_num_medications"]
    out["delta_number_diagnoses"] = out["number_diagnoses"] - out["prev_number_diagnoses"]
    out["log_encounter_gap"] = np.log1p((out["encounter_id"] - prev("encounter_id")).astype(float))
    same = out.groupby(["patient_nbr", "diag_1_group"], sort=False).cumcount()
    out["prior_same_diag_group"] = same.astype(float)
    n_prior = out["prior_encounters"] if "prior_encounters" in out else g.cumcount()
    days = out["prior_days"] if "prior_days" in out else 0.0
    out["prior_mean_days"] = (days / n_prior.where(n_prior > 0)).astype(float)
    for c in SEQUENCE:
        out[c] = out[c].where(~first, 0.0).fillna(0.0).astype(float)
    return out.sort_index()


RAW_CODES = ["diag_1", "diag_2", "diag_3"]
LGB_CATEGORICAL = CATEGORICAL + ["diag_1_chapter", "diag_2_chapter", "diag_3_chapter"] + RAW_CODES
LGB_GRID = [{"num_leaves": nl, "cat_smooth": cs} for nl in (15, 31, 63) for cs in (10.0, 50.0)]


class LGBNative:
    """LightGBM on numeric features plus categoricals passed as pandas categories."""

    def __init__(self, seed: int = 0, num_leaves: int = 31, cat_smooth: float = 10.0,
                 n_estimators: int = 3000, n_jobs: int = 4, min_count: int = 20):
        self.params = dict(objective="binary", learning_rate=0.03, num_leaves=num_leaves,
                           min_child_samples=100, colsample_bytree=0.5, subsample=0.8,
                           subsample_freq=1, reg_lambda=1.0, cat_smooth=cat_smooth,
                           cat_l2=10.0, min_data_per_group=50, max_cat_to_onehot=4,
                           n_estimators=n_estimators, n_jobs=n_jobs, random_state=seed,
                           verbose=-1)
        self.min_count = min_count

    def _frame(self, df: pd.DataFrame) -> pd.DataFrame:
        num = NUMERIC + HISTORY + RICH_DIAG
        X = df[num].astype(float).copy()
        for m in MEDICATIONS:
            if m in df:
                X[f"med_{m}"] = (df[m] != "No").astype(float)
        for c in LGB_CATEGORICAL:
            v = df[c].astype(str)
            v = v.where(v.isin(self.levels_[c]), "Rare")
            X[c] = pd.Categorical(v, categories=self.levels_[c] + ["Rare"])
        return X

    def fit(self, df: pd.DataFrame, df_val: pd.DataFrame):
        import lightgbm as lgb

        self.levels_ = {}
        for c in LGB_CATEGORICAL:
            vc = df[c].astype(str).value_counts()
            self.levels_[c] = sorted(vc[vc >= self.min_count].index)
        self.model = lgb.LGBMClassifier(**self.params)
        self.model.fit(self._frame(df), df["y"].to_numpy(),
                       eval_set=[(self._frame(df_val), df_val["y"].to_numpy())],
                       eval_metric="binary_logloss",
                       callbacks=[lgb.early_stopping(100, verbose=False)])
        return self

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        return self.model.predict_proba(self._frame(df))[:, 1]


class XGBWithFeaturizer:
    """The headline XGBoost, optionally with extra numeric columns appended."""

    def __init__(self, seed: int = 0, extra: list[str] | None = None, n_jobs: int = 2,
                 fast: bool = False):
        self.seed, self.extra, self.n_jobs, self.fast = seed, extra or [], n_jobs, fast

    def _X(self, df):
        X = self.feat.transform(df)
        if self.extra:
            X = pd.concat([X, df[self.extra].astype(float)], axis=1)
        return X

    def fit(self, df, df_val):
        self.feat = Featurizer(min_count=5 if self.fast else 20, history=FINAL_HISTORY,
                               rich_diag=FINAL_RICH_DIAG).fit(df)
        kw = {"n_estimators": 200} if self.fast else {}
        self.model = XGBModel(seed=self.seed, params=FINAL_XGB_PARAMS, n_jobs=self.n_jobs,
                              **kw).fit(self._X(df), df["y"].to_numpy(), self._X(df_val),
                                        df_val["y"].to_numpy())
        return self

    def predict_proba(self, df):
        return self.model.predict_proba(self._X(df))


def run_challengers(df: pd.DataFrame, seed: int = 0, n_boot: int = 500, n_jobs: int = 4,
                    fast: bool = False, lightgbm: bool = True) -> dict:
    """Fit XGBoost and the challengers on the main study's split; compare on every split."""
    t0 = time.time()
    df = add_sequence_features(df)
    train, calib, test = patient_split(df, (0.6, 0.2, 0.2), seed=seed)
    fit_df, val_df = patient_split(train, (0.85, 0.15, 0.0), seed=seed + 1)[:2]
    splits = {"validation": val_df, "calibration": calib, "test": test}

    models = {"xgboost": XGBWithFeaturizer(seed=seed, n_jobs=2, fast=fast).fit(fit_df, val_df),
              "xgboost_sequence": XGBWithFeaturizer(seed=seed, extra=SEQUENCE, n_jobs=n_jobs,
                                                    fast=fast).fit(fit_df, val_df)}
    tuning = None
    if lightgbm:
        grid = LGB_GRID[:2] if fast else LGB_GRID
        results = []
        for params in grid:
            m = LGBNative(seed=seed, n_jobs=n_jobs, min_count=5 if fast else 20,
                          n_estimators=200 if fast else 3000, **params).fit(fit_df, val_df)
            results.append({"params": params, "val_auroc": auroc_stat(
                val_df["y"].to_numpy(), m.predict_proba(val_df)), "model": m,
                "best_iteration": int(m.model.best_iteration_ or 0)})
        best = max(range(len(results)), key=lambda i: (results[i]["val_auroc"], -i))
        models["lightgbm_native"] = results[best]["model"]
        tuning = {"grid": [{k: r[k] for k in ("params", "val_auroc", "best_iteration")}
                           for r in results], "best_params": results[best]["params"]}

    preds = {name: {s: m.predict_proba(d) for s, d in splits.items()}
             for name, m in models.items()}
    y = {s: d["y"].to_numpy() for s, d in splits.items()}
    g_test = test["patient_nbr"].to_numpy()
    rows = {}
    for name, p in preds.items():
        row = {f"{s}_auroc": auroc_stat(y[s], p[s]) for s in splits}
        row["test_brier"] = brier(y["test"], p["test"])
        row["test_ece"] = ece(y["test"], p["test"])
        if name != "xgboost":
            row["kept"] = bool(row["validation_auroc"] > rows["xgboost"]["validation_auroc"]
                               and row["calibration_auroc"] > rows["xgboost"]["calibration_auroc"])
            d, lo, hi = paired_cluster_bootstrap_diff(y["test"], p["test"],
                                                      preds["xgboost"]["test"], g_test,
                                                      auroc_stat, n_boot=n_boot, seed=seed)
            row["test_auroc_diff_vs_xgboost"] = {"diff": d, "ci": [lo, hi]}
        rows[name] = row
    return {"seed": seed, "n_boot": n_boot, "sequence_features": SEQUENCE,
            "selection_rule": "kept only if AUROC beats xgboost on both validation and "
                              "calibration splits; test never used for selection",
            "lightgbm_tuning": tuning, "models": rows,
            "runtime_seconds": round(time.time() - t0, 1)}
