"""Retention-campaign economics: whom to contact under a budget, and what it is worth.

All money assumptions come from `configs/retention_campaign.toml` (see that file). For one customer i:

    value_i         = horizon_years * (base_annual_margin + balance_margin_rate * Balance_i
                                       + product_margin * NumOfProducts_i)
    cost_i          = contact_cost + offer_acceptance_rate * offer_cost
    expected_gain_i = p_churn_i * save_rate * value_i
    expected_net_i  = expected_gain_i - cost_i

Customers are contacted in order of expected_net while it is positive and the budget lasts.
On a labelled hold-out set the *realised* benefit replaces p_churn_i with the true label
(1 if the customer actually left), which is how the strategies are compared.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def customer_value(df: pd.DataFrame, c: dict) -> np.ndarray:
    annual = c["base_annual_margin"] + c["balance_margin_rate"] * df["Balance"] + c["product_margin"] * df["NumOfProducts"]
    return (c["horizon_years"] * annual).to_numpy(dtype=float)


def contact_cost(c: dict) -> float:
    return float(c["contact_cost"] + c["offer_acceptance_rate"] * c["offer_cost"])


def select_within_budget(score: np.ndarray, budget: float, cost: float, require_positive: np.ndarray | None = None) -> np.ndarray:
    """Boolean mask: highest `score` first, as many as the budget allows (equal cost per contact)."""
    score = np.asarray(score, float)
    n_max = int(budget // cost) if cost > 0 else len(score)
    order = np.argsort(-score, kind="stable")
    if require_positive is not None:
        order = order[np.asarray(require_positive)[order]]
    mask = np.zeros(len(score), bool)
    mask[order[:n_max]] = True
    return mask


def plan(df: pd.DataFrame, p_churn: np.ndarray, c: dict) -> pd.DataFrame:
    """Add value / expected gain / expected net / selected columns for a scored customer table."""
    out = df.copy()
    value = customer_value(df, c)
    cost = contact_cost(c)
    gain = np.asarray(p_churn) * c["save_rate"] * value
    net = gain - cost
    out["customer_value"] = value.round(2)
    out["expected_gain"] = gain.round(2)
    out["expected_net"] = net.round(2)
    out["contact"] = select_within_budget(net, c["budget"], cost, require_positive=net > 0)
    return out


def realised(selected: np.ndarray, churned: np.ndarray, value: np.ndarray, c: dict) -> dict:
    selected, churned = np.asarray(selected, bool), np.asarray(churned, bool)
    cost = contact_cost(c) * selected.sum()
    gain = c["save_rate"] * value[selected & churned].sum()
    return {
        "contacted": int(selected.sum()),
        "churners_reached": int((selected & churned).sum()),
        "share_of_all_churners_reached": float((selected & churned).sum() / max(churned.sum(), 1)),
        "precision": float((selected & churned).sum() / max(selected.sum(), 1)),
        "cost": float(cost),
        "retained_value": float(gain),
        "net_benefit": float(gain - cost),
        "roi": float((gain - cost) / cost) if cost else 0.0,
    }


def compare_strategies(df: pd.DataFrame, p_churn: np.ndarray, churned: np.ndarray, c: dict, seed: int = 42) -> dict:
    """Same budget, different ways of choosing whom to contact (evaluated on true labels)."""
    value = customer_value(df, c)
    cost = contact_cost(c)
    p = np.asarray(p_churn, float)
    net = p * c["save_rate"] * value - cost
    churned = np.asarray(churned, bool)
    strategies = {
        "model: expected net value": select_within_budget(net, c["budget"], cost, require_positive=net > 0),
        "model: churn probability only": select_within_budget(p, c["budget"], cost),
        "rule: inactive members, highest balance first": select_within_budget(
            np.where(df["IsActiveMember"].to_numpy() == 0, df["Balance"].to_numpy(), -np.inf), c["budget"], cost,
            require_positive=df["IsActiveMember"].to_numpy() == 0,
        ),
        # contacts only leavers whose saved value covers the cost of the call
        "upper bound: knows who will leave": select_within_budget(np.where(churned, value, -np.inf), c["budget"], cost,
                                                                   require_positive=churned & (c["save_rate"] * value > cost)),
    }
    out = {k: realised(m, churned, value, c) for k, m in strategies.items()}
    rng = np.random.default_rng(seed)
    n = min(int(c["budget"] // cost), len(df))
    draws = []
    for _ in range(200):
        m = np.zeros(len(df), bool)
        m[rng.choice(len(df), n, replace=False)] = True
        draws.append(realised(m, churned, value, c))
    out["random contact (mean of 200 draws)"] = {k: float(np.mean([d[k] for d in draws])) for k in draws[0]}
    return out


def break_even_save_rate(df: pd.DataFrame, p_churn: np.ndarray, churned: np.ndarray, c: dict) -> float:
    """Smallest save_rate at which the model's plan (re-optimised for that rate) has a realised net >= 0."""
    for sr in np.round(np.arange(0.01, 1.001, 0.01), 2):
        cc = {**c, "save_rate": float(sr)}
        sel = plan(df, p_churn, cc)["contact"].to_numpy()
        if sel.any() and realised(sel, churned, customer_value(df, cc), cc)["net_benefit"] >= 0:
            return float(sr)
    return float("nan")


def budget_sweep(df, p_churn, churned, c, budgets) -> pd.DataFrame:
    rows = []
    for b in budgets:
        res = compare_strategies(df, p_churn, churned, {**c, "budget": float(b)})
        for name, r in res.items():
            rows.append({"budget": float(b), "strategy": name, "net_benefit": r["net_benefit"], "contacted": r["contacted"]})
    return pd.DataFrame(rows)
