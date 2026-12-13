"""Training/serving parity: the model object, the batch scorer and the HTTP API give the same answers."""

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from bankcx.api import create_app
from bankcx.batch import route_queries, score_customers
from tests.conftest import CAMPAIGN, CHURN_CFG, make_churn_df

QUERIES = ["my card was stolen", "what is the exchange rate", "cancel my transfer please", "card never arrived"]


def test_router_parity(tiny_router):
    proba = tiny_router.model.predict_proba(QUERIES)
    labels = tiny_router.model.classes_
    direct = pd.DataFrame({"intent": labels[proba.argmax(1)], "confidence": proba.max(1).round(4)})

    batch = route_queries(pd.DataFrame({"text": QUERIES}), tiny_router)
    api = TestClient(create_app(tiny_router, None, CHURN_CFG, CAMPAIGN)).post("/route", json={"queries": QUERIES}).json()["results"]

    assert batch.intent.tolist() == direct.intent.tolist() == [r["intent"] for r in api]
    np.testing.assert_allclose(batch.confidence, direct.confidence, atol=1e-4)
    np.testing.assert_allclose([r["confidence"] for r in api], direct.confidence, atol=1e-4)
    assert batch.handoff_to_human.tolist() == [r["handoff_to_human"] for r in api]
    assert (direct.confidence < tiny_router.threshold).tolist() == batch.handoff_to_human.tolist()


def test_churn_parity(tiny_churn):
    df = make_churn_df(25, seed=5).drop(columns="Exited")
    direct = tiny_churn.predict_proba(df)

    batch = score_customers(df.assign(customer_id=[f"C{i}" for i in range(len(df))]), tiny_churn, CHURN_CFG, CAMPAIGN)
    batch = batch.sort_values("customer_id", key=lambda s: s.str[1:].astype(int))
    customers = [{"customer_id": f"C{i}", **r} for i, r in enumerate(df.to_dict(orient="records"))]
    api = TestClient(create_app(None, tiny_churn, CHURN_CFG, CAMPAIGN)).post("/churn-score", json={"customers": customers})
    assert api.status_code == 200
    api_p = [r["churn_probability"] for r in api.json()["results"]]

    np.testing.assert_allclose(batch.churn_probability, direct, atol=1e-4)
    np.testing.assert_allclose(api_p, direct, atol=1e-4)


BOUNDARY_CASES = [("Tenure", 11), ("NumOfProducts", 5), ("Balance", 1e7 + 1), ("EstimatedSalary", 2e7), ("Age", 17)]


def test_churn_contract_boundary_api_and_batch(tiny_churn):
    """Values outside the training ranges are rejected by both the API (422) and the batch scorer (audit BCX-10);
    the edges of the ranges are accepted by both."""
    import pytest

    from bankcx.batch import InputError
    from bankcx.schema import CHURN_RANGES

    base = make_churn_df(1, seed=3).drop(columns="Exited").to_dict(orient="records")[0]
    client = TestClient(create_app(None, tiny_churn, CHURN_CFG, CAMPAIGN))
    for col, bad in BOUNDARY_CASES:
        row = {**base, col: bad}
        assert client.post("/churn-score", json={"customers": [row]}).status_code == 422, col
        with pytest.raises(InputError, match=col):
            score_customers(pd.DataFrame([row]), tiny_churn, CHURN_CFG, CAMPAIGN)
    for col in ("Tenure", "NumOfProducts", "Age"):
        for edge in CHURN_RANGES[col]:
            row = {**base, col: int(edge)}
            assert client.post("/churn-score", json={"customers": [row]}).status_code == 200, (col, edge)
            score_customers(pd.DataFrame([row]), tiny_churn, CHURN_CFG, CAMPAIGN)
