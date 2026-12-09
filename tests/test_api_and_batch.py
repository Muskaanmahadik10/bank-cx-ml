import pandas as pd
import pytest
from fastapi.testclient import TestClient

from bankcx.api import create_app
from bankcx.batch import InputError, route_queries, score_customers
from tests.conftest import CAMPAIGN, CHURN_CFG

CUSTOMER = {"customer_id": "C1", "CreditScore": 600, "Geography": "Germany", "Gender": "Female", "Age": 52,
            "Tenure": 3, "Balance": 120000.0, "NumOfProducts": 1, "HasCrCard": 1, "IsActiveMember": 0,
            "EstimatedSalary": 90000.0}


@pytest.fixture
def client(tiny_router, tiny_churn):
    return TestClient(create_app(tiny_router, tiny_churn, CHURN_CFG, CAMPAIGN))


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_route(client):
    r = client.post("/route", json={"queries": ["my card was stolen", "what is the exchange rate"]})
    assert r.status_code == 200
    body = r.json()
    assert body["model"] == "tiny"
    assert [x["intent"] for x in body["results"]] == ["lost_or_stolen_card", "exchange_rate"]
    assert body["results"][0]["query"] == "my card was stolen"


@pytest.mark.parametrize("payload", [{"queries": []}, {"queries": ["   "]}, {"queries": ["x" * 501]}, {}])
def test_route_rejects_bad_input(client, payload):
    assert client.post("/route", json=payload).status_code == 422


def test_churn_score(client):
    r = client.post("/churn-score", json={"customers": [CUSTOMER, {**CUSTOMER, "customer_id": "C2", "Age": 25,
                                                                   "IsActiveMember": 1}]})
    assert r.status_code == 200
    res = r.json()["results"]
    assert [x["customer_id"] for x in res] == ["C1", "C2"]  # input order kept
    assert all(0 <= x["churn_probability"] <= 1 for x in res)
    assert len(res[0]["reasons"]) == 3
    assert res[0]["worth_contacting"] == (res[0]["expected_net"] > 0)


def test_churn_score_ignores_gender(client):
    a = client.post("/churn-score", json={"customers": [CUSTOMER]}).json()["results"][0]
    b = client.post("/churn-score", json={"customers": [{**CUSTOMER, "Gender": "Male"}]}).json()["results"][0]
    assert a["churn_probability"] == b["churn_probability"]


@pytest.mark.parametrize("change", [{"Geography": "Atlantis"}, {"Age": 12}, {"Balance": -5}, {"HasCrCard": 2}])
def test_churn_score_validates_fields(client, change):
    assert client.post("/churn-score", json={"customers": [{**CUSTOMER, **change}]}).status_code == 422


def test_missing_models_give_503(monkeypatch):
    import bankcx.api as api

    def boom():
        raise FileNotFoundError(2, "missing", "models/router_tfidf_svc.joblib")

    monkeypatch.setattr(api, "_load_router", boom)
    r = TestClient(api.create_app()).post("/route", json={"queries": ["hi"]})
    assert r.status_code == 503


def test_batch_scoring_and_errors(tiny_churn, tiny_router, churn_df):
    out = score_customers(churn_df.head(50), tiny_churn, CHURN_CFG, CAMPAIGN)
    assert {"churn_probability", "risk_band", "expected_net", "contact", "top_reasons"} <= set(out.columns)
    assert out.expected_net.is_monotonic_decreasing
    with pytest.raises(InputError):
        score_customers(churn_df.head(5).drop(columns=["Age"]), tiny_churn, CHURN_CFG, CAMPAIGN)
    routed = route_queries(pd.DataFrame({"text": ["i lost my card", None]}), tiny_router)
    assert list(routed.columns) == ["text", "intent", "confidence", "route_to", "handoff_to_human"]
    with pytest.raises(InputError):
        route_queries(pd.DataFrame({"message": ["x"]}), tiny_router)


def test_cli_batch_commands(tmp_path, monkeypatch, tiny_router, tiny_churn, churn_df):
    import bankcx.churn.train as ct
    import bankcx.routing.baseline as rb
    from bankcx.__main__ import main

    monkeypatch.setattr(rb, "load_service", lambda *a, **k: tiny_router)
    monkeypatch.setattr(ct, "load_model", lambda *a, **k: tiny_churn)
    q, c = tmp_path / "q.csv", tmp_path / "c.csv"
    pd.DataFrame({"text": ["where is my card"]}).to_csv(q, index=False)
    churn_df.head(20).drop(columns=["Exited"]).to_csv(c, index=False)
    assert main(["route-batch", "--input", str(q), "--output", str(tmp_path / "qo.csv")]) == 0
    assert main(["score-churn", "--input", str(c), "--output", str(tmp_path / "co.csv"), "--budget", "100"]) == 0
    scored = pd.read_csv(tmp_path / "co.csv")
    assert scored.contact.sum() <= 1  # real config: 15 + 0.6 x 100 = 75 per contact
