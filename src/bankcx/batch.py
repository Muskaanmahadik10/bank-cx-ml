"""Batch scoring: CSV in, CSV out. Used by the CLI, the API and the dashboard."""

from __future__ import annotations

import pandas as pd

from bankcx.churn import roi
from bankcx.churn.model import ChurnModel, risk_band
from bankcx.routing.service import RoutingService
from bankcx.schema import check_churn_inputs


class InputError(ValueError):
    pass


def check_columns(df: pd.DataFrame, required: list[str]) -> None:
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise InputError(f"missing columns: {', '.join(missing)}")


def score_customers(df: pd.DataFrame, model: ChurnModel, churn_cfg: dict, campaign: dict,
                    with_reasons: bool = True) -> pd.DataFrame:
    """Churn probability, risk band, top reasons and the campaign decision for every customer."""
    check_columns(df, model.input_features)
    if df.empty:
        raise InputError("no rows to score")
    problems = check_churn_inputs(df)
    if problems:
        raise InputError("input outside the training data contract: " + "; ".join(problems))
    p = model.predict_proba(df)
    out = roi.plan(df, p, campaign)
    out.insert(len(df.columns), "churn_probability", p.round(4))
    out.insert(len(df.columns) + 1, "risk_band", risk_band(p, churn_cfg))
    if with_reasons and model.kind == "lightgbm":
        out["top_reasons"] = [
            "; ".join(f"{r['feature']}={r['value']} {r['effect']}" for r in rs) for rs in model.reasons(df)
        ]
    return out.sort_values("expected_net", ascending=False)


def route_queries(df: pd.DataFrame, service: RoutingService, text_column: str = "text") -> pd.DataFrame:
    check_columns(df, [text_column])
    texts = df[text_column].fillna("").astype(str).tolist()
    routed = service.route(texts)
    out = df.copy()
    out["intent"] = [r["intent"] for r in routed]
    out["confidence"] = [r["confidence"] for r in routed]
    out["route_to"] = [r["route_to"] for r in routed]
    out["handoff_to_human"] = [r["handoff_to_human"] for r in routed]
    return out
