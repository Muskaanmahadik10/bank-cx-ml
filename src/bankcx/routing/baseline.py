"""TF-IDF (word + character n-grams) + LinearSVC intent router, with calibrated confidences."""

from __future__ import annotations

import json
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_val_score
from sklearn.pipeline import Pipeline, make_union
from sklearn.svm import LinearSVC

from bankcx import config
from bankcx.data import load_banking77
from bankcx.paths import METRICS, MODELS, REPORTS, ensure_dirs
from bankcx.routing import evaluate as ev
from bankcx.routing.service import RoutingService

MODEL_PATH = MODELS / "router_tfidf_svc.joblib"
NAME = "tfidf_linear_svc"


def features():
    return make_union(
        TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True),
        TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True, min_df=2),
    )


def svc_pipeline(c: float) -> Pipeline:
    return Pipeline([("tfidf", features()), ("svc", LinearSVC(C=c))])


def calibrated_pipeline(c: float) -> Pipeline:
    # Sigmoid calibration (3 internal folds) turns SVM margins into probabilities.
    return Pipeline(
        [("tfidf", features()), ("clf", CalibratedClassifierCV(LinearSVC(C=c), method="sigmoid", cv=3))]
    )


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


def train(cfg: dict | None = None, train_df=None, test_df=None, model_path=MODEL_PATH, verbose=True) -> dict:
    cfg = cfg or config.load("routing")
    ensure_dirs()
    if train_df is None:
        train_df, test_df = load_banking77()
    X, y = train_df.text.to_numpy(), train_df.intent.to_numpy()
    skf = StratifiedKFold(cfg["cv_folds"], shuffle=True, random_state=cfg["seed"])
    t0 = time.time()

    # 1) choose C by cross-validated macro-F1 on the training split only
    cv_rows = []
    for c in cfg["svc_c_grid"]:
        s = cross_val_score(svc_pipeline(c), X, y, cv=skf, scoring="f1_macro")
        cv_rows.append({"C": c, "cv_macro_f1_mean": float(s.mean()), "cv_macro_f1_std": float(s.std())})
        if verbose:
            print(f"  C={c}: CV macro-F1 {s.mean():.4f} +/- {s.std():.4f}")
    best_c = max(cv_rows, key=lambda r: r["cv_macro_f1_mean"])["C"]

    # 2) out-of-fold calibrated confidences -> hand-off threshold (no test data involved)
    oof = cross_val_predict(calibrated_pipeline(best_c), X, y, cv=skf, method="predict_proba")
    classes = np.unique(y)
    oof_pred, oof_conf = classes[oof.argmax(1)], oof.max(1)
    threshold = ev.pick_threshold(oof_conf, oof_pred == y, cfg["target_automated_accuracy"])
    if verbose:
        print(f"  best C={best_c}; threshold for {cfg['target_automated_accuracy']:.0%} OOF accuracy: {threshold}")

    # 3) final model on the full training split, scored once on the official test split
    model = calibrated_pipeline(best_c).fit(X, y)
    service = RoutingService(model, threshold, NAME)
    joblib.dump(service, model_path)
    proba = model.predict_proba(test_df.text.to_numpy())
    pred, conf = model.classes_[proba.argmax(1)], proba.max(1)

    # uncalibrated SVC accuracy on test, for reference (calibration should not change it much)
    raw_pred = svc_pipeline(best_c).fit(X, y).predict(test_df.text.to_numpy())
    extra = {
        "model": f"TF-IDF word 1-2 + char 2-5 n-grams, LinearSVC(C={best_c}), sigmoid calibration",
        "cv": cv_rows,
        "best_c": best_c,
        "oof": {"accuracy": float((oof_pred == y).mean()), "target_automated_accuracy": cfg["target_automated_accuracy"]},
        "uncalibrated_svc_test": ev.classification_summary(test_df.intent, raw_pred),
        "train_size": int(len(X)),
        "train_seconds": round(time.time() - t0, 1),
        "threshold_source": "out-of-fold predictions on the training split",
    }
    out = write_routing_metrics(NAME, test_df.intent, pred, conf, threshold, extra)
    if verbose:
        print(f"  test macro-F1 {out['test']['macro_f1']:.4f}, accuracy {out['test']['accuracy']:.4f}")
    return out


def load_service(path=MODEL_PATH) -> RoutingService:
    return joblib.load(path)
