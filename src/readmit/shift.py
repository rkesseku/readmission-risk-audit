"""Holdouts that mimic deploying the model somewhere it was not trained.

The public data has no hospital identifiers or dates, so two proxies are used.

* **Later encounters.** ``encounter_id`` order stands in for time (the same proxy the history
  features use). The model is developed on the earliest 80% of encounters and tested on the
  latest 20%. Patients may appear on both sides, as returning patients would in a real
  deployment; their earlier encounters (and labels) are known by the time of the later discharge.
* **Leave one group out.** Every encounter of one admission-source group or one medical
  specialty is held out, and the model is developed only on patients who never appear in that
  group, so the held-out setting is new in both case mix and patients.

Each holdout reports AUROC, calibration slope and calibration-in-the-large, observed/expected
ratio and subgroup sensitivity, all with patient-clustered bootstrap CIs, and compares AUROC with
the reference (random-split) model scored on the same group. Finally, a small local sample of
the held-out setting is used to recalibrate the model (intercept only, or intercept and slope),
and calibration is measured on the rest of that setting.
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd

from .config import FINAL_HISTORY, FINAL_RICH_DIAG, FINAL_XGB_PARAMS
from .data import Featurizer, patient_split
from .fairness import subgroup_audit
from .metrics import (
    _resample,
    auroc_stat,
    calibration_slope_intercept,
    ece,
)
from .models import XGBModel

ADMISSION_SOURCE_GROUPS = {
    "emergency": {7},
    "referral": {1, 2, 3},
    "transfer": {4, 5, 6, 10, 18, 22, 25, 26},
}
SPECIALTY_GROUPS = ["InternalMedicine", "Emergency/Trauma", "Family/GeneralPractice",
                    "Cardiology", "Surgery"]
LATER_FRACTION = 0.20
LOCAL_SIZES = (250, 1000)  # encounters in the local recalibration sample
N_LOCAL_REPEATS = 50
THRESHOLD = 0.15


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def calibration_in_the_large(y: np.ndarray, p: np.ndarray) -> float:
    """Intercept of a logistic model with logit(p) as a fixed offset (ideal 0).

    Solved by Newton's method on the one free parameter.
    """
    y = np.asarray(y, float)
    z = _logit(p)
    a = 0.0
    for _ in range(50):
        mu = 1 / (1 + np.exp(-(z + a)))
        g = np.sum(y - mu)
        h = np.sum(mu * (1 - mu))
        step = g / max(h, 1e-12)
        a += step
        if abs(step) < 1e-10:
            break
    return float(a)


def group_masks(df: pd.DataFrame) -> list[tuple[str, str, np.ndarray]]:
    """(family, name, held-out mask) for every leave-one-group-out holdout."""
    out = []
    src = df["admission_source_id"].astype(int)
    for name, ids in ADMISSION_SOURCE_GROUPS.items():
        out.append(("admission_source", name, src.isin(ids).to_numpy()))
    spec = df["medical_specialty"].astype(str)
    for name in SPECIALTY_GROUPS:
        mask = spec.str.startswith("Surgery") if name == "Surgery" else spec.eq(name)
        out.append(("specialty", name, mask.to_numpy()))
    return out


def later_mask(df: pd.DataFrame, fraction: float = LATER_FRACTION) -> np.ndarray:
    cut = np.quantile(df["encounter_id"].to_numpy(), 1 - fraction)
    return (df["encounter_id"] > cut).to_numpy()


def development_set(df: pd.DataFrame, held_out: np.ndarray, patient_disjoint: bool) -> pd.DataFrame:
    dev = df[~held_out]
    if patient_disjoint:
        seen = set(df.loc[held_out, "patient_nbr"])
        dev = dev[~dev["patient_nbr"].isin(seen)]
    return dev.reset_index(drop=True)


def fit_xgb(dev: pd.DataFrame, seed: int = 0, n_jobs: int = 4, fast: bool = False):
    """Featurizer + XGBoost (final configuration) fitted on a development set."""
    fit_df, val_df = patient_split(dev, (0.85, 0.15, 0.0), seed=seed + 1)[:2]
    feat = Featurizer(min_count=5 if fast else 20, history=FINAL_HISTORY,
                      rich_diag=FINAL_RICH_DIAG).fit(fit_df)
    kw = {"n_estimators": 200} if fast else {}
    model = XGBModel(seed=seed, params=FINAL_XGB_PARAMS, n_jobs=n_jobs, **kw).fit(
        feat.transform(fit_df), fit_df["y"].to_numpy(), feat.transform(val_df),
        val_df["y"].to_numpy())
    return feat, model


def _cluster_index(groups: np.ndarray):
    uniq, inv = np.unique(np.asarray(groups), return_inverse=True)
    members = np.argsort(inv, kind="mergesort")
    counts = np.bincount(inv, minlength=len(uniq))
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
    return members, starts, counts


def calibration_report(y: np.ndarray, p: np.ndarray, groups: np.ndarray, n_boot: int = 200,
                       seed: int = 0) -> dict:
    """AUROC, slope, calibration-in-the-large, O/E and ECE with clustered-bootstrap CIs."""
    y = np.asarray(y, int)
    p = np.asarray(p, float)

    def stats(yy, pp):
        slope, _ = calibration_slope_intercept(yy, pp)
        return {"auroc": auroc_stat(yy, pp), "cal_slope": slope,
                "cal_in_the_large": calibration_in_the_large(yy, pp),
                "oe_ratio": float(yy.mean() / pp.mean()), "ece": ece(yy, pp)}

    est = stats(y, p)
    members, starts, counts = _cluster_index(groups)
    rng = np.random.default_rng(seed)
    draws = {k: [] for k in est}
    for _ in range(n_boot):
        idx = _resample(rng, members, starts, counts)
        if y[idx].min() == y[idx].max():
            continue
        for k, v in stats(y[idx], p[idx]).items():
            draws[k].append(v)
    out = {"n": int(len(y)), "patients": int(len(np.unique(groups))),
           "prevalence": float(y.mean()), "mean_pred": float(p.mean())}
    for k, v in est.items():
        lo, hi = np.quantile(draws[k], [0.025, 0.975])
        out[k] = float(v)
        out[f"{k}_ci"] = [float(lo), float(hi)]
    flag = p >= THRESHOLD
    out["flag_rate_at_threshold"] = float(flag.mean())
    out["tpr_at_threshold"] = float(flag[y == 1].mean()) if (y == 1).any() else float("nan")
    return out


def recalibrate(y_local: np.ndarray, p_local: np.ndarray, p_rest: np.ndarray,
                method: str) -> np.ndarray:
    """Logistic recalibration fitted on a local sample, applied to the rest of the setting."""
    if method == "intercept":
        a = calibration_in_the_large(y_local, p_local)
        return 1 / (1 + np.exp(-(_logit(p_rest) + a)))
    if method == "logistic":
        from sklearn.linear_model import LogisticRegression

        m = LogisticRegression(C=1e6, max_iter=1000).fit(_logit(p_local).reshape(-1, 1), y_local)
        return m.predict_proba(_logit(p_rest).reshape(-1, 1))[:, 1]
    raise ValueError(method)


def local_recalibration(y: np.ndarray, p: np.ndarray, groups: np.ndarray,
                        sizes=LOCAL_SIZES, repeats: int = N_LOCAL_REPEATS,
                        seed: int = 0) -> dict:
    """Repeatedly draw a local sample of whole patients, recalibrate, score the remainder.

    Returns, per sample size and method, the median and 2.5th/97.5th percentiles over repeats of
    ECE, calibration-in-the-large, slope and O/E on the remaining encounters, alongside the same
    figures for the unrecalibrated model on the same remainders.
    """
    y = np.asarray(y, int)
    p = np.asarray(p, float)
    groups = np.asarray(groups)
    rng = np.random.default_rng(seed)
    uniq = np.unique(groups)
    counts = pd.Series(groups).value_counts()
    out = {}
    for size in sizes:
        if size >= len(y) // 2:
            continue
        acc: dict[str, dict[str, list[float]]] = {m: {} for m in ("none", "intercept",
                                                                  "logistic")}
        for _ in range(repeats):
            order = rng.permutation(uniq)
            local_patients, total = [], 0
            for g in order:
                local_patients.append(g)
                total += int(counts[g])
                if total >= size:
                    break
            local = np.isin(groups, local_patients)
            if y[local].min() == y[local].max():
                continue
            rest = ~local
            for m in acc:
                pr = p[rest] if m == "none" else recalibrate(y[local], p[local], p[rest], m)
                slope, _ = calibration_slope_intercept(y[rest], pr)
                vals = {"ece": ece(y[rest], pr), "cal_slope": slope,
                        "cal_in_the_large": calibration_in_the_large(y[rest], pr),
                        "oe_ratio": float(y[rest].mean() / pr.mean())}
                for k, v in vals.items():
                    acc[m].setdefault(k, []).append(v)
        out[str(size)] = {
            m: {k: {"median": float(np.median(v)),
                    "range95": [float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975))]}
                for k, v in d.items()}
            for m, d in acc.items()
        }
        out[str(size)]["repeats"] = len(acc["none"].get("ece", []))
    return out


def evaluate_holdout(test: pd.DataFrame, p: np.ndarray, n_boot: int, seed: int,
                     fast: bool = False) -> dict:
    y = test["y"].to_numpy()
    g = test["patient_nbr"].to_numpy()
    rep = calibration_report(y, p, g, n_boot=n_boot, seed=seed)
    audit = subgroup_audit(test, p, threshold=THRESHOLD, n_boot=max(n_boot // 2, 20), seed=seed,
                           min_n=50 if fast else 200)
    rep["subgroups"] = [{k: r.get(k) for k in ("attribute", "group", "n", "tpr", "tpr_ci",
                                                "flag_rate", "oe_ratio", "oe_ratio_ci")}
                        for r in audit]
    rep["recalibration"] = local_recalibration(
        y, p, g, sizes=(50, 200) if fast else LOCAL_SIZES,
        repeats=5 if fast else N_LOCAL_REPEATS, seed=seed)
    return rep


def run_shift(df: pd.DataFrame, seed: int = 0, n_boot: int = 200, n_jobs: int = 4,
              fast: bool = False) -> dict:
    """Run the reference model and every deployment-style holdout on a cleaned dataframe."""
    t0 = time.time()
    # Reference: the main study's random patient split (train 60%; its calibration split is not
    # needed because the raw XGBoost output is used throughout this analysis).
    train, _, test = patient_split(df, (0.6, 0.2, 0.2), seed=seed)
    feat, model = fit_xgb(train, seed=seed, n_jobs=n_jobs, fast=fast)
    ref_p = model.predict_proba(feat.transform(test))
    reference = calibration_report(test["y"].to_numpy(), ref_p, test["patient_nbr"].to_numpy(),
                                   n_boot=n_boot, seed=seed)

    specs = [("time", "later_encounters", later_mask(df), False)]
    specs += [(fam, name, mask, True) for fam, name, mask in group_masks(df)]
    holdouts = []
    for fam, name, mask, disjoint in specs:
        dev = development_set(df, mask, patient_disjoint=disjoint)
        held = df[mask].reset_index(drop=True)
        if len(held) < (100 if fast else 1000) or dev["y"].nunique() < 2 or held["y"].nunique() < 2:
            continue
        f, m = fit_xgb(dev, seed=seed, n_jobs=n_jobs, fast=fast)
        p = m.predict_proba(f.transform(held))
        rep = evaluate_holdout(held, p, n_boot=n_boot, seed=seed, fast=fast)
        # Same group scored by the reference model, on the reference test split only.
        if fam == "time":
            cut = np.quantile(df["encounter_id"].to_numpy(), 1 - LATER_FRACTION)
            in_group = (test["encounter_id"] > cut).to_numpy()
        else:
            in_group = dict((n, mk) for _, n, mk in group_masks(test))[name]
        ref_group = None
        if in_group.sum() >= 100 and test.loc[in_group, "y"].nunique() == 2:
            yt = test.loc[in_group, "y"].to_numpy()
            ref_group = {"n": int(in_group.sum()), "auroc": auroc_stat(yt, ref_p[in_group]),
                         "cal_in_the_large": calibration_in_the_large(yt, ref_p[in_group]),
                         "oe_ratio": float(yt.mean() / ref_p[in_group].mean())}
        holdouts.append({"family": fam, "name": name, "patient_disjoint": disjoint,
                         "development_encounters": int(len(dev)),
                         "development_patients": int(dev["patient_nbr"].nunique()),
                         "development_prevalence": float(dev["y"].mean()),
                         "best_iteration": int(m.model.best_iteration),
                         "reference_model_same_group": ref_group, **rep})
    return {"seed": seed, "n_boot": n_boot, "threshold": THRESHOLD,
            "later_fraction": LATER_FRACTION, "admission_source_groups":
                {k: sorted(v) for k, v in ADMISSION_SOURCE_GROUPS.items()},
            "reference": reference, "holdouts": holdouts,
            "runtime_seconds": round(time.time() - t0, 1)}
