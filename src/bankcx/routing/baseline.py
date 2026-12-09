"""Shipped intent router: TF-IDF (word + character n-grams) + a linear classifier.

`configs/routing.toml` -> `model` picks the family: "logreg" (logistic regression, native probabilities) or
"svc" (LinearSVC with sigmoid-calibrated confidences). Logistic regression is shipped: in the ladder the two are
statistically tied (results/routing_experiments.json) and docs/PROBLEM.md says to ship the simpler one.
"""

from __future__ import annotations

import json
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_val_score
from sklearn.pipeline import Pipeline, make_union
from sklearn.svm import LinearSVC

from bankcx import config
from bankcx.artifacts import log_run, write_meta
from bankcx.data import load_banking77
from bankcx.paths import METRICS, MODELS, REPORTS, ensure_dirs
from bankcx.routing import evaluate as ev
from bankcx.routing.service import RoutingService

MODEL_PATH = MODELS / "router_tfidf.joblib"
NAMES = {"logreg": "tfidf_logreg", "svc": "tfidf_linear_svc"}


def shipped_name(cfg: dict | None = None) -> str:
    return NAMES[(cfg or config.load("routing"))["model"]]


def features():
    return make_union(
        TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True),
        TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True, min_df=2),
    )


def svc_pipeline(c: float) -> Pipeline:
    return Pipeline([("tfidf", features()), ("svc", LinearSVC(C=c, random_state=0))])


def calibrated_pipeline(c: float) -> Pipeline:
    # Sigmoid calibration (3 internal folds) turns SVM margins into probabilities.
    return Pipeline(
        [("tfidf", features()), ("clf", CalibratedClassifierCV(LinearSVC(C=c, random_state=0), method="sigmoid", cv=3))]
    )


def logreg_pipeline(c: float) -> Pipeline:
    return Pipeline([("tfidf", features()), ("lr", LogisticRegression(C=c, max_iter=3000))])


def score_pipeline(family: str, c: float) -> Pipeline:
    """What CV scores when choosing C (the SVC is scored without its calibration wrapper)."""
    return logreg_pipeline(c) if family == "logreg" else svc_pipeline(c)


def proba_pipeline(family: str, c: float) -> Pipeline:
    """What is shipped: a pipeline with predict_proba."""
    return logreg_pipeline(c) if family == "logreg" else calibrated_pipeline(c)


def write_routing_metrics(name, y_test, pred, conf, threshold, extra: dict) -> dict:
    """Shared by every router so the report compares like with like."""
    y_test, pred, conf = np.asarray(y_test), np.asarray(pred), np.asarray(conf, float)
    correct = y_test == pred
    out = {
        "name": name,
        "test": ev.classification_summary(y_test, pred),
        "handoff": ev.at_threshold(conf, correct, threshold),
        "coverage_curve": ev.coverage_curve(conf, correct).to_dict(orient="list"),
        "top_confusions": ev.top_confusions(y_test, pred, 15).to_dict(orient="records"),
        "worst_intents": ev.per_class_f1(y_test, pred).head(10).to_dict(orient="records"),
        **extra,
    }
    METRICS.mkdir(parents=True, exist_ok=True)
    (METRICS / f"routing_{name}.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    pred_dir = REPORTS / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"intent": y_test, "predicted": pred, "confidence": np.round(conf, 4)}).to_csv(
        pred_dir / f"routing_{name}_test.csv", index=False
    )
    return out


def train(cfg: dict | None = None, train_df=None, test_df=None, model_path=MODEL_PATH, verbose=True,
          fast: bool = False, costs: dict | None = None) -> dict:
    """Train the shipped router.

    Full mode: choose C by 5-fold CV macro-F1, choose the hand-off threshold by expected agent minutes on
    out-of-fold calibrated predictions, fit on the full training split, score the test split once.
    Fast mode (CI smoke run / quick Docker builds): use `fast_c` and `fast_threshold` from the config
    (the values the full run chose) and write no results file.
    """
    cfg = cfg or config.load("routing")
    costs = costs or config.load("costs")
    family = cfg["model"]
    name = NAMES[family]
    ensure_dirs()
    if train_df is None:
        train_df, test_df = load_banking77()
    X, y = train_df.text.to_numpy(), train_df.intent.to_numpy()
    t0 = time.time()
    if fast:
        model = proba_pipeline(family, cfg["fast_c"]).fit(X, y)
        joblib.dump(RoutingService(model, cfg["fast_threshold"], name), model_path)
        pred = model.predict(test_df.text.to_numpy())
        summary = ev.classification_summary(test_df.intent, pred)
        write_meta(model_path, name, {"C": cfg["fast_c"], "threshold": cfg["fast_threshold"], "mode": "fast"}, summary)
        return {"test": summary, "train_seconds": round(time.time() - t0, 1), "mode": "fast"}

    skf = StratifiedKFold(cfg["cv_folds"], shuffle=True, random_state=cfg["seed"])
    # 1) choose C by cross-validated macro-F1 on the training split only
    cv_rows = []
    for c in cfg[f"{family}_c_grid"]:
        s = cross_val_score(score_pipeline(family, c), X, y, cv=skf, scoring="f1_macro")
        cv_rows.append({"C": c, "cv_macro_f1_mean": float(s.mean()), "cv_macro_f1_std": float(s.std()),
                        "folds": [float(v) for v in s]})
        if verbose:
            print(f"  C={c}: CV macro-F1 {s.mean():.4f} +/- {s.std():.4f}")
    best_c = max(cv_rows, key=lambda r: r["cv_macro_f1_mean"])["C"]

    # 2) out-of-fold calibrated confidences -> cost-minimising hand-off threshold (no test data involved)
    oof = cross_val_predict(proba_pipeline(family, best_c), X, y, cv=skf, method="predict_proba")
    classes = np.unique(y)
    oof_pred, oof_conf = classes[oof.argmax(1)], oof.max(1)
    oof_correct = oof_pred == y
    threshold = ev.pick_threshold_cost(oof_conf, oof_correct, costs)
    grid = np.round(np.arange(0.0, 1.0001, 0.01), 2)
    if verbose:
        print(f"  best C={best_c}; cost-minimising threshold on out-of-fold predictions: {threshold}")

    # 3) final model on the full training split, scored once on the official test split
    model = proba_pipeline(family, best_c).fit(X, y)
    service = RoutingService(model, threshold, name)
    joblib.dump(service, model_path)
    proba = model.predict_proba(test_df.text.to_numpy())
    pred, conf = model.classes_[proba.argmax(1)], proba.max(1)

    extra = {
        "model": "TF-IDF word 1-2 + char 2-5 n-grams, "
                 + (f"logistic regression (C={best_c})" if family == "logreg" else f"LinearSVC(C={best_c}), sigmoid calibration"),
        "family": family,
        "cv": cv_rows,
        "best_c": best_c,
        "oof": {
            "accuracy": float(oof_correct.mean()),
            "threshold_rule": "minimise expected agent minutes (configs/costs.toml)",
            "expected_minutes_at_threshold": ev.expected_minutes(oof_conf, oof_correct, threshold, costs),
            "cost_curve": {"threshold": grid.tolist(),
                           "expected_minutes": [ev.expected_minutes(oof_conf, oof_correct, t, costs) for t in grid]},
        },
        "costs": costs,
        "train_size": int(len(X)),
        "train_seconds": round(time.time() - t0, 1),
        "threshold_source": "out-of-fold predictions on the training split",
    }
    out = write_routing_metrics(name, test_df.intent, pred, conf, threshold, extra)
    write_meta(model_path, name, {"C": best_c, "threshold": threshold, "costs": costs, "cv_folds": cfg["cv_folds"]},
               out["test"])
    log_run("train-router", {"family": family, "C": best_c, "threshold": threshold, "seed": cfg["seed"]}, out["test"])
    if verbose:
        print(f"  test macro-F1 {out['test']['macro_f1']:.4f}, accuracy {out['test']['accuracy']:.4f}")
    return out


def load_service(path=MODEL_PATH) -> RoutingService:
    return joblib.load(path)
