"""Latency summary, hardware probe and the verify-models reproduction check."""

import json

import pandas as pd

from bankcx import latency, reproduce
from bankcx.artifacts import write_meta


def test_locust_summary(tmp_path, monkeypatch):
    monkeypatch.setattr(latency, "METRICS", tmp_path)
    csv = tmp_path / "stats.csv"
    pd.DataFrame([
        {"Name": "/route (1 message)", "Request Count": 100, "Failure Count": 0, "50%": 30, "95%": 120, "99%": 200, "Requests/s": 20.0},
        {"Name": "Aggregated", "Request Count": 100, "Failure Count": 0, "50%": 30, "95%": 120, "99%": 200, "Requests/s": 20.0},
    ]).to_csv(csv, index=False)
    out = latency.summarise_locust(str(csv), users=5, duration_s=30)
    assert list(out["endpoints"]) == ["/route (1 message)"]
    assert out["endpoints"]["/route (1 message)"]["p95_ms"] == 120
    assert json.loads((tmp_path / "latency_http.json").read_text())["users"] == 5
    assert out["hardware"]["logical_cpus"] >= 1 and out["hardware"]["cpu"]


def _setup_verify(tmp_path, monkeypatch, router_f1: float):
    import bankcx.churn.train as ct
    import bankcx.routing.baseline as rb

    monkeypatch.setattr(rb, "MODEL_PATH", tmp_path / "router.joblib")
    monkeypatch.setattr(ct, "MODEL_PATH", tmp_path / "churn.joblib")
    import bankcx.config as config

    real_load = config.load
    monkeypatch.setattr(config, "load", lambda name: {"model": "logreg", "fast_c": 30.0, "fast_threshold": 0.52}
                        if name == "routing" else real_load(name))
    (tmp_path / "routing_tfidf_logreg.json").write_text(json.dumps(
        {"best_c": 30.0, "handoff": {"threshold": 0.52}, "test": {"macro_f1": 0.915, "accuracy": 0.915}}))
    (tmp_path / "churn.json").write_text(json.dumps(
        {"selected_model": "lightgbm/none", "test": {"lightgbm/none": {"roc_auc": 0.863, "pr_auc": 0.714}}}))
    write_meta(tmp_path / "router.joblib", "tfidf_logreg", {}, {"macro_f1": router_f1, "accuracy": 0.915})
    write_meta(tmp_path / "churn.joblib", "lightgbm/none", {}, {"roc_auc": 0.863, "pr_auc": 0.714})


def test_verify_models_passes_and_fails(tmp_path, monkeypatch):
    _setup_verify(tmp_path, monkeypatch, router_f1=0.9151)
    assert reproduce.verify(metrics_dir=tmp_path) == 0
    _setup_verify(tmp_path, monkeypatch, router_f1=0.80)
    assert reproduce.verify(metrics_dir=tmp_path) == 1
