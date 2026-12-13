"""Data contract: schema and value-range checks, run on every load and in CI (`tests/test_data.py`).

Plain pandas checks (no extra dependency). Each check returns a list of human-readable violations;
`validate_*` raises SchemaError if the list is not empty.
"""

from __future__ import annotations

import pandas as pd

from bankcx.routing.queues import INTENT_TO_QUEUE


class SchemaError(ValueError):
    pass


CHURN_RANGES = {  # inclusive numeric ranges
    "CreditScore": (300, 900),
    "Age": (18, 100),
    "Tenure": (0, 10),
    "Balance": (0, 1e7),
    "NumOfProducts": (1, 4),
    "HasCrCard": (0, 1),
    "IsActiveMember": (0, 1),
    "EstimatedSalary": (0, 1e7),
    "Exited": (0, 1),
}
CHURN_CATEGORIES = {"Geography": {"France", "Germany", "Spain"}, "Gender": {"Female", "Male"}}


def check_churn(df: pd.DataFrame, require_target: bool = True) -> list[str]:
    problems: list[str] = []
    expected = [c for c in CHURN_RANGES if require_target or c != "Exited"] + list(CHURN_CATEGORIES)
    missing = [c for c in expected if c not in df.columns]
    if missing:
        return [f"missing columns: {missing}"]
    if df.empty:
        return ["no rows"]
    for col in expected:
        n = int(df[col].isna().sum())
        if n:
            problems.append(f"{col}: {n} missing values")
    for col, (lo, hi) in CHURN_RANGES.items():
        if col not in df.columns or (col == "Exited" and not require_target):
            continue
        if not pd.api.types.is_numeric_dtype(df[col]):
            problems.append(f"{col}: not numeric")
            continue
        bad = int(((df[col] < lo) | (df[col] > hi)).sum())
        if bad:
            problems.append(f"{col}: {bad} values outside [{lo}, {hi}]")
    for col in ("HasCrCard", "IsActiveMember", "NumOfProducts", "Tenure", "Age") + (("Exited",) if require_target else ()):
        if pd.api.types.is_numeric_dtype(df[col]) and not (df[col].dropna() % 1 == 0).all():
            problems.append(f"{col}: non-integer values")
    for col, allowed in CHURN_CATEGORIES.items():
        unexpected = sorted(set(df[col].dropna().astype(str)) - allowed)
        if unexpected:
            problems.append(f"{col}: unexpected categories {unexpected[:5]}")
    if "CustomerId" in df.columns and not df["CustomerId"].is_unique:
        problems.append("CustomerId: duplicates")
    return problems


def check_churn_inputs(df: pd.DataFrame) -> list[str]:
    """Serving-side contract: the same value ranges as training, for the model's input columns (no target;
    Gender is accepted but not a model input, so it is not required). Used by the batch scorer; the API's
    pydantic model takes its bounds from CHURN_RANGES too."""
    problems: list[str] = []
    for col, (lo, hi) in CHURN_RANGES.items():
        if col == "Exited" or col not in df.columns:
            continue
        if not pd.api.types.is_numeric_dtype(df[col]):
            problems.append(f"{col}: not numeric")
            continue
        n_missing = int(df[col].isna().sum())
        bad = int(((df[col] < lo) | (df[col] > hi)).sum())
        if n_missing:
            problems.append(f"{col}: {n_missing} missing values")
        if bad:
            problems.append(f"{col}: {bad} values outside [{lo}, {hi}]")
    if "Geography" in df.columns:
        unexpected = sorted(set(df["Geography"].dropna().astype(str)) - CHURN_CATEGORIES["Geography"])
        if unexpected:
            problems.append(f"Geography: unexpected categories {unexpected[:5]}")
    return problems


def check_banking77(df: pd.DataFrame) -> list[str]:
    problems: list[str] = []
    if list(df.columns) != ["text", "intent"]:
        return [f"columns should be ['text', 'intent'], got {list(df.columns)}"]
    if df.text.isna().any() or (df.text.astype(str).str.strip() == "").any():
        problems.append("text: empty or missing")
    unknown = sorted(set(df.intent) - set(INTENT_TO_QUEUE))
    if unknown:
        problems.append(f"intent: unknown labels {unknown[:5]}")
    long = int((df.text.astype(str).str.len() > 1000).sum())
    if long:
        problems.append(f"text: {long} rows longer than 1000 characters")
    return problems


def validate(problems: list[str], name: str) -> None:
    if problems:
        raise SchemaError(f"{name} failed the data contract: " + "; ".join(problems))
