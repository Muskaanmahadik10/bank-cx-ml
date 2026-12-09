import numpy as np
import pandas as pd
import pytest

from bankcx.churn import roi
from tests.conftest import CAMPAIGN


def customers(n=6):
    return pd.DataFrame({"Balance": [0.0, 100_000.0, 50_000.0, 0.0, 200_000.0, 10_000.0][:n],
                         "NumOfProducts": [1, 2, 1, 3, 1, 2][:n], "IsActiveMember": [0, 0, 1, 1, 0, 1][:n]})


def test_customer_value_formula():
    v = roi.customer_value(customers(2), CAMPAIGN)
    # 2 years x (50 + 0.01 x balance + 10 x products)
    assert v[0] == pytest.approx(2 * (50 + 0 + 10))
    assert v[1] == pytest.approx(2 * (50 + 1000 + 20))


def test_contact_cost_includes_expected_offer_cost():
    assert roi.contact_cost(CAMPAIGN) == pytest.approx(10 + 0.5 * 50)


def test_selection_respects_budget_and_order():
    m = roi.select_within_budget(np.array([5, 1, 9, 3]), budget=70, cost=35)
    assert list(m) == [True, False, True, False]
    assert not roi.select_within_budget(np.array([1, 2]), budget=10, cost=35).any()


def test_plan_contacts_only_positive_expected_net_within_budget():
    df = customers()
    p = np.array([0.9, 0.9, 0.1, 0.05, 0.8, 0.5])
    out = roi.plan(df, p, {**CAMPAIGN, "budget": 100.0})
    assert out.contact.sum() <= 100 // roi.contact_cost(CAMPAIGN)
    assert (out.loc[out.contact, "expected_net"] > 0).all()
    # the highest-value, high-risk customer is first in line
    assert out.contact.iloc[4]


def test_realised_benefit_by_hand():
    df = customers(2)
    value = roi.customer_value(df, CAMPAIGN)
    r = roi.realised(np.array([True, True]), np.array([False, True]), value, CAMPAIGN)
    assert r["cost"] == pytest.approx(2 * 35)
    assert r["retained_value"] == pytest.approx(0.3 * value[1])
    assert r["net_benefit"] == pytest.approx(0.3 * value[1] - 70)
    assert r["precision"] == 0.5


def test_strategies_and_upper_bound(churn_df):
    rng = np.random.default_rng(1)
    y = churn_df.Exited.to_numpy().astype(bool)
    p = np.clip(y * 0.6 + rng.random(len(y)) * 0.4, 0, 1)  # informative score
    res = roi.compare_strategies(churn_df, p, y, CAMPAIGN)
    assert res["upper bound: knows who will leave"]["net_benefit"] >= res["model: expected net value"]["net_benefit"]
    assert res["model: churn probability only"]["precision"] > res["random contact (mean of 200 draws)"]["precision"]
    for r in res.values():
        assert r["cost"] <= CAMPAIGN["budget"] + 1e-9


def test_break_even_is_lower_for_a_better_ranking(churn_df):
    y = churn_df.Exited.to_numpy().astype(bool)
    good = np.where(y, 0.9, 0.1)
    noisy = np.full(len(y), 0.5)
    assert roi.break_even_save_rate(churn_df, good, y, CAMPAIGN) <= roi.break_even_save_rate(churn_df, noisy, y, CAMPAIGN)
