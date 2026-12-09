"""Churn models: logistic regression and LightGBM, each with an optional probability calibrator.

`fit_calibrated` with method "sigmoid" (Platt) or "isotonic" keeps a stratified slice of the training
rows back, fits the classifier on the rest and the calibrator on the held-back slice; with "none" the
classifier uses all rows. The same routine runs inside cross-validation and for the final model, so the
CV numbers describe the procedure that is shipped.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler

TARGET = "Exited"
NUMERIC = ["CreditScore", "Age", "Tenure", "Balance", "NumOfProducts", "EstimatedSalary"]
BINARY = ["HasCrCard", "IsActiveMember"]
CATEGORICAL = ["Geography", "Gender"]
ALL_FEATURES = NUMERIC + BINARY + CATEGORICAL


def feature_lists(excluded: list[str]) -> tuple[list[str], list[str], list[str]]:
    keep = lambda cols: [c for c in cols if c not in excluded]  # noqa: E731
    return keep(NUMERIC), keep(BINARY), keep(CATEGORICAL)


def make_estimator(kind: str, excluded: list[str], seed: int = 42) -> Pipeline:
    num, binary, cat = feature_lists(excluded)
    if kind == "logreg":
        # Age and number of products have clearly non-linear effects, so the linear model gets
        # a spline on Age and one-hot products. Everything else is standardised.
        other = [c for c in num if c not in ("Age", "NumOfProducts")]
        pre = ColumnTransformer(
            [
                ("age", SplineTransformer(n_knots=5, degree=3), ["Age"]),
                ("num", StandardScaler(), other),
                ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat + ["NumOfProducts"]),
                ("bin", "passthrough", binary),
            ],
            verbose_feature_names_out=False,
        )
        clf = LogisticRegression(C=1.0, max_iter=2000)
    elif kind == "lightgbm":
        pre = ColumnTransformer(
            [
                ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat),
                ("rest", "passthrough", num + binary),
            ],
            verbose_feature_names_out=False,
        )
        clf = LGBMClassifier(
            n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=40,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
            random_state=seed, n_jobs=1, deterministic=True, force_col_wise=True, verbose=-1,
        )
    else:
        raise ValueError(f"unknown model kind {kind!r}")
    pre.set_output(transform="pandas")
    return Pipeline([("pre", pre), ("clf", clf)])


CALIBRATION_METHODS = ("none", "sigmoid", "isotonic")


@dataclass
class Calibrator:
    """Maps a raw model probability to a calibrated one."""

    method: str = "none"
    model: Any = None

    def fit(self, p: np.ndarray, y) -> Calibrator:
        if self.method == "isotonic":
            self.model = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(p, y)
        elif self.method == "sigmoid":
            self.model = LogisticRegression(C=1e6).fit(_logit(p).reshape(-1, 1), y)
        elif self.method != "none":
            raise ValueError(f"unknown calibration method {self.method!r}")
        return self

    def predict(self, p: np.ndarray) -> np.ndarray:
        p = np.asarray(p, float)
        if self.method == "isotonic":
            return self.model.predict(p)
        if self.method == "sigmoid":
            return self.model.predict_proba(_logit(p).reshape(-1, 1))[:, 1]
        return p


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


@dataclass
class ChurnModel:
    kind: str
    estimator: Pipeline
    calibrator: Calibrator
    excluded: list[str] = field(default_factory=list)

    @property
    def input_features(self) -> list[str]:
        return [c for c in ALL_FEATURES if c not in self.excluded]

    def raw_proba(self, df: pd.DataFrame) -> np.ndarray:
        return self.estimator.predict_proba(df[self.input_features])[:, 1]

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        return np.clip(self.calibrator.predict(self.raw_proba(df)), 0.0, 1.0)

    def contributions(self, df: pd.DataFrame) -> pd.DataFrame:
        """Per-customer TreeSHAP contributions (log-odds of the uncalibrated model), summed back to the
        original input columns. Only available for the LightGBM model."""
        if self.kind != "lightgbm":
            raise ValueError("reason codes are only implemented for the LightGBM model")
        pre, clf = self.estimator.named_steps["pre"], self.estimator.named_steps["clf"]
        xt = pre.transform(df[self.input_features])
        contrib = clf.booster_.predict(xt.to_numpy(dtype=float), pred_contrib=True)[:, :-1]
        cols = list(xt.columns)
        owner = [max((c for c in self.input_features if name.startswith(c)), key=len) for name in cols]
        out = pd.DataFrame(contrib, columns=cols, index=df.index)
        return out.T.groupby(owner).sum().T[self.input_features]

    def reasons(self, df: pd.DataFrame, top_k: int = 3) -> list[list[dict]]:
        contrib = self.contributions(df)
        out = []
        for idx, row in contrib.iterrows():
            top = row.reindex(row.abs().sort_values(ascending=False).index)[:top_k]
            out.append(
                [
                    {
                        "feature": f,
                        "value": _plain(df.at[idx, f]),
                        "effect": "raises risk" if v > 0 else "lowers risk",
                        "log_odds": round(float(v), 3),
                    }
                    for f, v in top.items()
                ]
            )
        return out


def _plain(v):
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        return float(v)
    return v


def fit_calibrated(kind: str, df: pd.DataFrame, cfg: dict, method: str = "none") -> ChurnModel:
    excluded = list(cfg.get("excluded_features", []))
    feats = [c for c in ALL_FEATURES if c not in excluded]
    if method == "none":
        est = make_estimator(kind, excluded, cfg["seed"]).fit(df[feats], df[TARGET])
        return ChurnModel(kind, est, Calibrator("none"), excluded)
    fit_df, cal_df = train_test_split(
        df, test_size=cfg["calibration_share"], stratify=df[TARGET], random_state=cfg["seed"]
    )
    est = make_estimator(kind, excluded, cfg["seed"]).fit(fit_df[feats], fit_df[TARGET])
    cal = Calibrator(method).fit(est.predict_proba(cal_df[feats])[:, 1], cal_df[TARGET].to_numpy())
    return ChurnModel(kind, est, cal, excluded)


def risk_band(p: np.ndarray, cfg: dict) -> np.ndarray:
    p = np.asarray(p)
    return np.where(p >= cfg["high_risk_from"], "high", np.where(p >= cfg["medium_risk_from"], "medium", "low"))
