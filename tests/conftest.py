"""Small synthetic fixtures so the tests run in seconds and need no downloads."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from bankcx.churn.model import fit_calibrated
from bankcx.routing.baseline import logreg_pipeline
from bankcx.routing.service import RoutingService

CHURN_CFG = {
    "seed": 0, "test_size": 0.25, "cv_folds": 3, "calibration_share": 0.25,
    "excluded_features": ["Gender"], "high_risk_from": 0.5, "medium_risk_from": 0.25,
}
CAMPAIGN = {
    "currency": "EUR", "budget": 1000.0, "contact_cost": 10.0, "offer_cost": 50.0, "offer_acceptance_rate": 0.5,
    "save_rate": 0.3, "horizon_years": 2, "base_annual_margin": 50.0, "balance_margin_rate": 0.01, "product_margin": 10.0,
}

PHRASES = {
    "card_arrival": ["my card has not arrived", "still waiting for my new card", "when will my card come",
                     "card not delivered yet", "where is my card", "card never arrived in the post"],
    "lost_or_stolen_card": ["i lost my card", "my card was stolen", "someone stole my wallet and card",
                            "cannot find my card anywhere", "card went missing", "thief took my card"],
    "exchange_rate": ["what is the exchange rate", "how much is a dollar in euros", "rate for converting pounds",
                      "currency conversion rate today", "exchange rate for yen", "what rate do you use to convert"],
    "cancel_transfer": ["cancel my transfer", "stop the payment i just sent", "undo a bank transfer",
                        "i want to reverse my transfer", "can i cancel a transfer", "please cancel that transfer"],
}


def make_text_df(repeat: int = 3, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for intent, phrases in PHRASES.items():
        for p in phrases:
            for _ in range(repeat):
                extra = rng.choice(["", " please", " thanks", " help", " asap"])
                rows.append({"text": p + extra, "intent": intent})
    return pd.DataFrame(rows).sample(frac=1, random_state=seed).reset_index(drop=True)


def make_churn_df(n: int = 900, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "CreditScore": rng.integers(350, 851, n),
        "Geography": rng.choice(["France", "Germany", "Spain"], n, p=[0.5, 0.25, 0.25]),
        "Gender": rng.choice(["Female", "Male"], n),
        "Age": rng.integers(18, 80, n),
        "Tenure": rng.integers(0, 11, n),
        "Balance": np.where(rng.random(n) < 0.35, 0.0, rng.normal(110_000, 30_000, n).clip(1_000)).round(2),
        "NumOfProducts": rng.choice([1, 2, 3, 4], n, p=[0.5, 0.45, 0.04, 0.01]),
        "HasCrCard": rng.integers(0, 2, n),
        "IsActiveMember": rng.integers(0, 2, n),
        "EstimatedSalary": rng.uniform(10_000, 200_000, n).round(2),
    })
    logit = -3.0 + 0.07 * (df.Age - 40) - 1.0 * df.IsActiveMember + 0.8 * (df.Geography == "Germany") + 1.5 * (df.NumOfProducts >= 3)
    df["Exited"] = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    return df


@pytest.fixture(scope="session")
def text_df() -> pd.DataFrame:
    return make_text_df()


@pytest.fixture(scope="session")
def churn_df() -> pd.DataFrame:
    return make_churn_df()


@pytest.fixture(scope="session")
def tiny_router(text_df) -> RoutingService:
    model = logreg_pipeline(10.0).fit(text_df.text, text_df.intent)
    return RoutingService(model, threshold=0.3, name="tiny")


@pytest.fixture(scope="session")
def tiny_churn(churn_df):
    return fit_calibrated("lightgbm", churn_df, CHURN_CFG, "none")


@pytest.fixture
def isolated_outputs(tmp_path, monkeypatch):
    """Redirect every metrics / figure / prediction write to a temp folder."""
    import bankcx.artifacts as art
    import bankcx.churn.train as ct
    import bankcx.report as rp
    import bankcx.routing.baseline as rb

    metrics, figures, reports = tmp_path / "metrics", tmp_path / "figures", tmp_path / "reports"
    for p in (metrics, figures, reports):
        p.mkdir()
    monkeypatch.setattr(art, "METRICS", metrics)  # run log (results/runs.jsonl) must not grow during tests
    monkeypatch.setattr(rb, "METRICS", metrics)
    monkeypatch.setattr(rb, "REPORTS", reports)
    monkeypatch.setattr(ct, "METRICS", metrics)
    monkeypatch.setattr(ct, "FIGURES", figures)
    monkeypatch.setattr(rp, "METRICS", metrics)
    monkeypatch.setattr(rp, "FIGURES", figures)
    monkeypatch.setattr(rp, "REPORTS", reports)
    return tmp_path
