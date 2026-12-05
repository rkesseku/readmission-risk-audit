import numpy as np
import pytest

from readmit.metrics import net_benefit
from readmit.program import (
    SCENARIOS,
    Scenario,
    capacity_cutoffs,
    policy_stats,
    program_analysis,
    tornado,
    value_surface,
)

SC = Scenario("test", contact_cost=100.0, rr=0.8, readmit_cost=10000.0, contact_cost_source="",
              rr_source="", readmit_cost_source="")


def test_policy_stats_hand_computed():
    y = np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 0])
    flag = np.array([1, 0, 1, 0, 0, 0, 0, 0, 0, 0], bool)
    s = policy_stats(y, flag, SC)
    assert s["contacted"] == pytest.approx(200.0)  # 2 of 10 per 1,000
    assert s["reached"] == pytest.approx(100.0)
    assert s["contacts_per_readmission_reached"] == pytest.approx(2.0)
    assert s["prevented"] == pytest.approx(20.0)
    assert s["program_cost"] == pytest.approx(20000.0)
    assert s["net_cost"] == pytest.approx(20000.0 - 20.0 * 10000.0)
    assert s["net_cost_per_prevented"] == pytest.approx(s["net_cost"] / 20.0)
    assert s["share_of_readmissions_reached"] == pytest.approx(0.5)


def test_breakeven_and_dca_identity():
    """Net saving of 'contact if p >= p*' equals (saving - cost) x net benefit at p*."""
    rng = np.random.default_rng(0)
    p = rng.uniform(0.0, 0.5, 5000)
    y = (rng.random(5000) < p).astype(int)
    pstar = SC.breakeven_threshold
    assert pstar == pytest.approx(100.0 / 2000.0)
    direct = policy_stats(y, p >= pstar, SC)["net_saving"]
    implied = 1000 * (SC.saving_per_reached - SC.contact_cost) * net_benefit(y, p, pstar)
    assert direct == pytest.approx(implied, rel=1e-9)


def test_no_effect_means_no_breakeven():
    sc = Scenario("null", 10.0, 1.0, 10000.0, "", "", "")
    assert sc.breakeven_threshold == float("inf")


def test_capacity_cutoffs_flag_k():
    ref = np.arange(1000) / 1000
    cuts = capacity_cutoffs(ref, ks=(0.1, 0.5))
    assert np.mean(ref >= cuts[0.1]) == pytest.approx(0.1, abs=0.002)
    assert np.mean(ref >= cuts[0.5]) == pytest.approx(0.5, abs=0.002)


def test_program_analysis_shapes_and_cis():
    rng = np.random.default_rng(1)
    n = 3000
    p = rng.uniform(0.01, 0.4, n)
    y = (rng.random(n) < p).astype(int)
    groups = rng.integers(0, 2000, n)
    res = program_analysis(y, p, p, groups, capacity_cutoffs(p), rule_flag=p > 0.3, n_boot=30)
    for key in SCENARIOS:
        pol = res[key]["policies"]
        top = pol["top_0.20"]
        assert top["contacted"]["ci"][0] <= top["contacted"]["est"] <= top["contacted"]["ci"][1]
        # an informative ranking reaches more readmissions than a random 20%
        assert top["reached"]["est"] > pol["random_top_0.20"]["reached"]["est"]
        assert pol["everyone"]["contacted"]["est"] == pytest.approx(1000.0)
    assert res["nobody"]["net_saving"] == 0.0


def test_tornado_moves_in_the_right_direction():
    rng = np.random.default_rng(2)
    p = rng.uniform(0.01, 0.4, 2000)
    y = (rng.random(2000) < p).astype(int)
    t = tornado(y, p > 0.2, SC)
    rows = {r["parameter"]: r for r in t["rows"]}
    rr = rows["intervention relative risk"]
    assert rr["net_saving_at_low"] > t["base_net_saving"] > rr["net_saving_at_high"]
    cost = rows["cost per contact"]
    assert cost["net_saving_at_low"] > cost["net_saving_at_high"]


def test_value_surface_matches_direct_computation():
    rng = np.random.default_rng(3)
    p = rng.uniform(0.01, 0.4, 2000)
    y = (rng.random(2000) < p).astype(int)
    rows = value_surface(y, p, np.array([0.8, 1.0]), np.array([50.0, 400.0]), readmit_cost=10000)
    r = next(r for r in rows if r["rr"] == 0.8 and r["contact_cost"] == 400.0)
    sc = Scenario("x", 400.0, 0.8, 10000.0, "", "", "")
    assert r["model"] == pytest.approx(policy_stats(y, p >= sc.breakeven_threshold, sc)
                                       ["net_saving"])
    null = [r for r in rows if r["rr"] == 1.0]
    assert all(r["model"] == 0.0 and r["everyone"] < 0 for r in null)
