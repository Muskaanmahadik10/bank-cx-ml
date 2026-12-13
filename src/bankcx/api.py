"""FastAPI service: POST /route (query routing) and POST /churn-score (churn risk + reasons).

Run: `uvicorn bankcx.api:app --port 8000`  (models must exist: `python -m bankcx train-all`).
Set BANKCX_ROUTER=distilbert to serve the fine-tuned transformer instead of the TF-IDF model
(needs requirements-transformer.txt and a trained models/router_distilbert/).
"""

from __future__ import annotations

import os
from typing import Literal

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from bankcx import __version__, config
from bankcx.batch import score_customers
from bankcx.churn.model import ChurnModel
from bankcx.routing.service import RoutingService
from bankcx.schema import CHURN_RANGES


class RouteRequest(BaseModel):
    queries: list[str] = Field(..., min_length=1, max_length=100, examples=[["My card hasn't arrived yet"]])


class IntentScore(BaseModel):
    intent: str
    confidence: float


class RouteResult(BaseModel):
    query: str
    intent: str
    confidence: float
    suggested_queue: str
    route_to: str
    handoff_to_human: bool
    top_intents: list[IntentScore]


class RouteResponse(BaseModel):
    model: str
    threshold: float
    results: list[RouteResult]


class Customer(BaseModel):
    """Bounds come from the training data contract (bankcx.schema.CHURN_RANGES), so the API accepts exactly
    what training and the batch scorer accept."""

    customer_id: str | None = None
    CreditScore: int = Field(..., ge=CHURN_RANGES["CreditScore"][0], le=CHURN_RANGES["CreditScore"][1])
    Geography: Literal["France", "Germany", "Spain"]
    Gender: str | None = Field(None, description="Accepted but NOT used by the model")
    Age: int = Field(..., ge=CHURN_RANGES["Age"][0], le=CHURN_RANGES["Age"][1])
    Tenure: int = Field(..., ge=CHURN_RANGES["Tenure"][0], le=CHURN_RANGES["Tenure"][1])
    Balance: float = Field(..., ge=CHURN_RANGES["Balance"][0], le=CHURN_RANGES["Balance"][1])
    NumOfProducts: int = Field(..., ge=CHURN_RANGES["NumOfProducts"][0], le=CHURN_RANGES["NumOfProducts"][1])
    HasCrCard: Literal[0, 1]
    IsActiveMember: Literal[0, 1]
    EstimatedSalary: float = Field(..., ge=CHURN_RANGES["EstimatedSalary"][0], le=CHURN_RANGES["EstimatedSalary"][1])


class ChurnRequest(BaseModel):
    customers: list[Customer] = Field(..., min_length=1, max_length=1000)


class Reason(BaseModel):
    feature: str
    value: float | int | str
    effect: str
    log_odds: float


class ChurnResult(BaseModel):
    customer_id: str | None
    churn_probability: float
    risk_band: str
    customer_value: float
    expected_net: float
    worth_contacting: bool
    reasons: list[Reason]


class ChurnResponse(BaseModel):
    model: str
    currency: str
    results: list[ChurnResult]


def _load_router() -> RoutingService:
    if os.environ.get("BANKCX_ROUTER", "tfidf") == "distilbert":
        from bankcx.routing.transformer import load_service

        return load_service()
    from bankcx.routing.baseline import load_service

    return load_service()


def _load_churn() -> ChurnModel:
    from bankcx.churn.train import load_model

    return load_model()


def create_app(router: RoutingService | None = None, churn_model: ChurnModel | None = None,
               churn_cfg: dict | None = None, campaign: dict | None = None) -> FastAPI:
    app = FastAPI(title="Retail-bank customer-service ML", version=__version__,
                  description="Portfolio case study on public data. Not a production banking system.")
    state: dict = {"router": router, "churn": churn_model,
                   "churn_cfg": churn_cfg, "campaign": campaign}

    def get(name: str):
        if state[name] is None:
            try:
                state[name] = {"router": _load_router, "churn": _load_churn}[name]()
            except FileNotFoundError as e:
                raise HTTPException(503, f"model not trained yet ({e.filename}); run `python -m bankcx train-all`") from e
        return state[name]

    def cfgs() -> tuple[dict, dict]:
        if state["churn_cfg"] is None:
            state["churn_cfg"] = config.load("churn")
        if state["campaign"] is None:
            state["campaign"] = config.load("retention_campaign")
        return state["churn_cfg"], state["campaign"]

    @app.get("/health")
    def health():
        from bankcx.artifacts import read_meta
        from bankcx.churn.train import MODEL_PATH as CHURN_PATH
        from bankcx.routing.baseline import MODEL_PATH as ROUTER_PATH

        models = {}
        for key, path in (("router", ROUTER_PATH), ("churn", CHURN_PATH)):
            meta = read_meta(path)
            if meta:  # versioned artifact: which model, which code, which data, how good
                models[key] = {k: meta.get(k) for k in ("model", "package_version", "git_commit", "trained_at_utc")}
        return {"status": "ok", "version": __version__,
                "router_loaded": state["router"] is not None, "churn_loaded": state["churn"] is not None,
                "models": models}

    @app.post("/route", response_model=RouteResponse)
    def route(req: RouteRequest):
        texts = [q.strip() for q in req.queries]
        if any(not t for t in texts) or any(len(t) > 500 for t in texts):
            raise HTTPException(422, "each query must be 1-500 characters")
        svc = get("router")
        results = [{"query": t, **r} for t, r in zip(texts, svc.route(texts), strict=True)]
        return {"model": svc.name, "threshold": svc.threshold, "results": results}

    @app.post("/churn-score", response_model=ChurnResponse)
    def churn_score(req: ChurnRequest):
        model = get("churn")
        churn_cfg, campaign = cfgs()
        df = pd.DataFrame([c.model_dump() for c in req.customers])
        df["_order"] = range(len(df))
        scored = score_customers(df, model, churn_cfg, campaign, with_reasons=False).sort_values("_order")
        reasons = model.reasons(scored) if model.kind == "lightgbm" else [[] for _ in range(len(scored))]
        results = [
            {
                "customer_id": row.customer_id,
                "churn_probability": float(row.churn_probability),
                "risk_band": row.risk_band,
                "customer_value": float(row.customer_value),
                "expected_net": float(row.expected_net),
                "worth_contacting": bool(row.expected_net > 0),
                "reasons": rs,
            }
            for row, rs in zip(scored.itertuples(), reasons, strict=True)
        ]
        return {"model": f"{model.kind}/{model.calibrator.method}", "currency": campaign["currency"], "results": results}

    return app


app = create_app()
