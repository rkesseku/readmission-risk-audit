"""Turn the risk model into a post-discharge follow-up program and price it.

A program contacts a set of discharged patients. For each policy (call the riskiest k% of
discharges, call everyone, call nobody, or a simple rule) this module reports, per 1,000
discharges, how many patients are contacted, how many 30-day readmissions are among them
("reached"), the number needed to contact per readmission reached, and, under a stated
intervention scenario, the expected readmissions prevented, the programme cost, and the net cost
per prevented readmission.

The economic model is deliberately simple and every input is an assumption:

* every contacted patient costs ``contact_cost``;
* the intervention multiplies the readmission risk of a contacted patient by ``rr`` (relative
  risk), the same for every contacted patient;
* each prevented readmission saves ``readmit_cost``.

Expected readmissions prevented = reached x (1 - rr). Net cost = contacts x contact_cost -
prevented x readmit_cost. Under these assumptions the cost-neutral risk threshold is
p* = contact_cost / ((1 - rr) x readmit_cost), and the expected net saving per patient of the
policy "contact if predicted risk >= p*" equals ((1 - rr) x readmit_cost - contact_cost) times
its net benefit at threshold p* (Vickers & Elkin, 2006), which ties the programme view to the
decision curve.

Bootstrap intervals resample patients and hold the assumptions fixed, so they describe sampling
uncertainty in the model's performance only. Uncertainty in the assumptions is handled by the
sensitivity analysis.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass

import numpy as np

from .metrics import _resample, net_benefit, net_benefit_treat_all

PER = 1000.0  # report everything per 1,000 discharges


@dataclass(frozen=True)
class Scenario:
    """One set of intervention assumptions, each tied to a published source."""

    name: str
    contact_cost: float
    rr: float
    readmit_cost: float
    contact_cost_source: str
    rr_source: str
    readmit_cost_source: str

    @property
    def saving_per_reached(self) -> float:
        """Expected saving from contacting one patient who would otherwise be readmitted."""
        return (1.0 - self.rr) * self.readmit_cost

    @property
    def breakeven_threshold(self) -> float:
        """Risk above which contacting a (calibrated) patient saves money in expectation."""
        s = self.saving_per_reached
        return float("inf") if s <= 0 else self.contact_cost / s


READMIT_COST = 15200.0  # HCUP SB #278: mean cost of a 30-day all-cause adult readmission, 2018
READMIT_COST_RANGE = (10900.0, 16400.0)  # same brief: self-pay/no charge to privately insured
HCUP = "Weiss & Jiang (2021), HCUP Statistical Brief #278"

SCENARIOS = {
    "transitional_care": Scenario(
        name="transitional-care program",
        contact_cost=201.0,
        rr=0.82,
        readmit_cost=READMIT_COST,
        contact_cost_source="CMS Physician Fee Schedule 2025, CPT 99495 (transitional care "
                            "management, moderate complexity), national non-facility payment",
        rr_source="Leppin et al. (2014), pooled RR of 42 randomized trials, 95% CI 0.73-0.91",
        readmit_cost_source=HCUP,
    ),
    "phone_call": Scenario(
        name="nurse phone call",
        contact_cost=4.69,
        rr=round(14.9 / 15.3, 3),
        readmit_cost=READMIT_COST,
        contact_cost_source="Liu et al. (2020), time-driven activity-based cost per patient "
                            "reached",
        rr_source="Yiadom et al. (2020), FUTR-30 trial, 30-day readmission 14.9% vs 15.3% "
                  "(no significant difference)",
        readmit_cost_source=HCUP,
    ),
}
HEADLINE_SCENARIO = "transitional_care"
RR_RANGE = (0.73, 0.91)  # Leppin et al. (2014) 95% CI
CONTACT_COST_FACTOR = 2.0  # sensitivity range: half to double the base contact cost (my choice)
CAPACITY_KS = (0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50)
HEADLINE_K = 0.20


def policy_stats(y: np.ndarray, flag: np.ndarray, sc: Scenario) -> dict[str, float]:
    """Per-1,000-discharge programme figures for one contact policy."""
    y = np.asarray(y, int)
    flag = np.asarray(flag, bool)
    n = len(y)
    contacted = PER * flag.mean()
    reached = PER * np.sum(flag & (y == 1)) / n
    prevented = reached * (1.0 - sc.rr)
    cost = contacted * sc.contact_cost
    net_cost = cost - prevented * sc.readmit_cost
    return {
        "contacted": contacted,
        "reached": reached,
        "share_of_readmissions_reached": float(np.sum(flag & (y == 1)) / max(np.sum(y == 1), 1)),
        "ppv": float(np.sum(flag & (y == 1)) / max(flag.sum(), 1)),
        "contacts_per_readmission_reached": contacted / reached if reached > 0 else float("nan"),
        "prevented": prevented,
        "program_cost": cost,
        "net_cost": net_cost,
        "net_saving": -net_cost,
        "net_cost_per_prevented": net_cost / prevented if prevented > 0 else float("nan"),
    }


def bootstrap_many(groups: np.ndarray, fn: Callable[[np.ndarray], dict[str, float]],
                   n_boot: int = 500, seed: int = 0) -> dict[str, dict]:
    """Point estimate and 95% percentile CI of every value returned by ``fn(indices)``.

    Draws resample patients (clusters) with replacement, as elsewhere in the package.
    """
    groups = np.asarray(groups)
    uniq, inv = np.unique(groups, return_inverse=True)
    members = np.argsort(inv, kind="mergesort")
    counts = np.bincount(inv, minlength=len(uniq))
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
    rng = np.random.default_rng(seed)
    est = fn(np.arange(len(groups)))
    draws: dict[str, list[float]] = {k: [] for k in est}
    for _ in range(n_boot):
        idx = _resample(rng, members, starts, counts)
        for k, v in fn(idx).items():
            draws[k].append(v)
    out = {}
    for k, v in est.items():
        arr = np.asarray(draws[k], float)
        arr = arr[np.isfinite(arr)]
        lo, hi = (np.quantile(arr, [0.025, 0.975]) if len(arr) else (np.nan, np.nan))
        out[k] = {"est": float(v), "ci": [float(lo), float(hi)]}
    return out


def capacity_cutoffs(ref_scores: np.ndarray, ks=CAPACITY_KS) -> dict[float, float]:
    """Score cutoffs that flag the top k of a reference (calibration-split) score distribution.

    Fixing the cutoff on earlier data, rather than re-ranking the test set, is what a deployed
    programme would do; the realised share contacted on new data can therefore differ from k.
    """
    ref = np.asarray(ref_scores, float)
    return {k: float(np.quantile(ref, 1.0 - k)) for k in ks}


def program_analysis(
    y: np.ndarray,
    rank_score: np.ndarray,
    prob: np.ndarray,
    groups: np.ndarray,
    cutoffs: dict[float, float],
    rule_flag: np.ndarray | None = None,
    extra_policies: dict[str, np.ndarray] | None = None,
    scenarios: dict[str, Scenario] = SCENARIOS,
    n_boot: int = 500,
    seed: int = 0,
) -> dict:
    """Capacity table, default strategies, the cost-neutral threshold policy and the DCA link.

    ``rank_score`` orders patients for the capacity policies (cutoffs from ``capacity_cutoffs``);
    ``prob`` is the calibrated probability used for the threshold policy at p*.
    ``extra_policies`` maps a name to a contact flag (for example a LACE cutoff).
    """
    y = np.asarray(y, int)
    rank_score = np.asarray(rank_score, float)
    prob = np.asarray(prob, float)
    rule = None if rule_flag is None else np.asarray(rule_flag, bool)
    extra = {k: np.asarray(v, bool) for k, v in (extra_policies or {}).items()}
    out: dict = {"scenarios": {k: {**asdict(s), "saving_per_reached": s.saving_per_reached,
                                   "breakeven_threshold": s.breakeven_threshold}
                               for k, s in scenarios.items()},
                 "capacity_cutoffs": {f"{k:.2f}": c for k, c in cutoffs.items()},
                 "prevalence": float(y.mean()), "n": int(len(y))}
    for key, sc in scenarios.items():
        pstar = sc.breakeven_threshold

        def fn(idx, sc=sc, pstar=pstar):
            yy, rs, pp = y[idx], rank_score[idx], prob[idx]
            res = {}
            policies = {f"top_{k:.2f}": rs >= c for k, c in cutoffs.items()}
            policies["everyone"] = np.ones(len(yy), bool)
            policies["random_top_0.20"] = None  # expected value of a random 20% (no model)
            if rule is not None:
                policies["rule_prior_inpatient"] = rule[idx]
            for name, f in extra.items():
                policies[name] = f[idx]
            if np.isfinite(pstar):
                policies["threshold_pstar"] = pp >= pstar
            for name, f in policies.items():
                if f is None:
                    base = policy_stats(yy, np.ones(len(yy), bool), sc)
                    stats = {k: v * HEADLINE_K for k, v in base.items()
                             if k in ("contacted", "reached", "prevented", "program_cost",
                                      "net_cost", "net_saving")}
                    stats["contacts_per_readmission_reached"] = base[
                        "contacts_per_readmission_reached"]
                    stats["share_of_readmissions_reached"] = HEADLINE_K
                    stats["net_cost_per_prevented"] = base["net_cost_per_prevented"]
                else:
                    stats = policy_stats(yy, f, sc)
                for k, v in stats.items():
                    res[f"{name}|{k}"] = v
            if np.isfinite(pstar) and pstar < 1:
                nb = net_benefit(yy, pp, pstar)
                res["dca|net_benefit_at_pstar"] = nb
                res["dca|net_benefit_treat_all_at_pstar"] = net_benefit_treat_all(yy, pstar)
                res["dca|implied_net_saving"] = PER * (sc.saving_per_reached - sc.contact_cost) * nb
            top = res[f"top_{HEADLINE_K:.2f}|net_saving"]
            res["top_0.20_minus_everyone|net_saving"] = top - res["everyone|net_saving"]
            if "threshold_pstar|net_saving" in res:
                res["threshold_pstar_minus_everyone|net_saving"] = (
                    res["threshold_pstar|net_saving"] - res["everyone|net_saving"])
            res["top_0.20_minus_random|reached"] = (res[f"top_{HEADLINE_K:.2f}|reached"]
                                                     - res["random_top_0.20|reached"])
            return res

        boot = bootstrap_many(groups, fn, n_boot=n_boot, seed=seed)
        nested: dict[str, dict] = {}
        for k, v in boot.items():
            pol, stat = k.split("|")
            nested.setdefault(pol, {})[stat] = v
        out[key] = {"breakeven_threshold": pstar, "policies": nested}
    out["nobody"] = {k: 0.0 for k in ("contacted", "reached", "prevented", "program_cost",
                                      "net_cost", "net_saving")}
    return out


def net_saving_fixed(y: np.ndarray, flag: np.ndarray, contact_cost: float, rr: float,
                     readmit_cost: float) -> float:
    """Net saving per 1,000 discharges of one policy under explicit assumptions."""
    sc = Scenario("tmp", contact_cost, rr, readmit_cost, "", "", "")
    return policy_stats(y, flag, sc)["net_saving"]


def tornado(y: np.ndarray, flag: np.ndarray, sc: Scenario,
            rr_range=RR_RANGE, readmit_range=READMIT_COST_RANGE,
            contact_factor: float = CONTACT_COST_FACTOR) -> dict:
    """One-way sensitivity of the net saving of one policy to each assumption."""
    base = net_saving_fixed(y, flag, sc.contact_cost, sc.rr, sc.readmit_cost)
    rows = []
    for name, lo, hi, kw in (
        ("intervention relative risk", rr_range[0], rr_range[1], "rr"),
        ("cost per contact", sc.contact_cost / contact_factor, sc.contact_cost * contact_factor,
         "contact_cost"),
        ("cost of a readmission", readmit_range[0], readmit_range[1], "readmit_cost"),
    ):
        vals = {}
        for label, v in (("low", lo), ("high", hi)):
            p = {"contact_cost": sc.contact_cost, "rr": sc.rr, "readmit_cost": sc.readmit_cost}
            p[kw] = v
            vals[label] = net_saving_fixed(y, flag, **p)
        rows.append({"parameter": name, "low_value": lo, "high_value": hi,
                     "net_saving_at_low": vals["low"], "net_saving_at_high": vals["high"]})
    return {"base_net_saving": base, "rows": rows}


def value_surface(y: np.ndarray, prob: np.ndarray, rrs: np.ndarray, contact_costs: np.ndarray,
                  readmit_cost: float = READMIT_COST) -> list[dict]:
    """Net saving per 1,000 discharges of the best model policy and of the two defaults.

    For each (relative risk, contact cost) the model policy contacts patients whose calibrated
    risk is at least the cost-neutral threshold p*. Point estimates only (a sensitivity grid).
    """
    y = np.asarray(y, int)
    prob = np.asarray(prob, float)
    n = len(y)
    prev = y.mean()
    order = np.argsort(-prob, kind="mergesort")
    p_sorted, y_sorted = prob[order], y[order]
    cum_y = np.concatenate([[0], np.cumsum(y_sorted)])
    rows = []
    for rr in rrs:
        save = (1 - rr) * readmit_cost
        for c in contact_costs:
            everyone = PER * (save * prev - c)
            if save <= 0:
                model, pstar, share = 0.0, float("inf"), 0.0
            else:
                pstar = c / save
                m = int(np.searchsorted(-p_sorted, -pstar, side="right"))  # count p >= p*
                model = PER * (save * cum_y[m] - c * m) / n
                share = m / n
            best_default = max(everyone, 0.0)
            rows.append({"rr": float(rr), "contact_cost": float(c), "pstar": float(pstar),
                         "share_contacted": float(share), "model": float(model),
                         "everyone": float(everyone), "best_default": float(best_default),
                         "model_minus_best_default": float(model - best_default)})
    return rows
