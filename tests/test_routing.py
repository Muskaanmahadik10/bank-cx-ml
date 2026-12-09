import json

import numpy as np
import pytest

from bankcx.routing import baseline
from bankcx.routing import evaluate as ev
from bankcx.routing.queues import HUMAN_QUEUE
from bankcx.routing.service import RoutingService


def test_coverage_curve_is_monotone_and_starts_at_full_coverage():
    rng = np.random.default_rng(0)
    conf = rng.random(500)
    correct = rng.random(500) < conf  # higher confidence -> more often right
    c = ev.coverage_curve(conf, correct)
    assert c.coverage.iloc[0] == 1.0
    assert (np.diff(c.coverage) <= 1e-12).all()
    assert c.accuracy.iloc[80] > c.accuracy.iloc[0]


def test_pick_threshold_returns_lowest_threshold_meeting_target():
    conf = np.array([0.1, 0.2, 0.3, 0.6, 0.7, 0.8, 0.9, 0.95])
    correct = np.array([0, 0, 1, 1, 1, 1, 1, 1], bool)
    t = ev.pick_threshold(conf, correct, 1.0)
    assert 0.2 < t <= 0.3
    r = ev.at_threshold(conf, correct, t)
    assert r["automated_accuracy"] == 1.0
    assert r["coverage"] == pytest.approx(6 / 8)
    assert r["handoff_share"] == pytest.approx(2 / 8)


def test_pick_threshold_unreachable_target_hands_everything_off():
    assert ev.pick_threshold([0.9, 0.8], [False, False], 0.99) == 1.0


def test_summary_and_confusions():
    y = ["card_arrival", "card_arrival", "exchange_rate", "lost_or_stolen_card"]
    p = ["card_delivery_estimate", "card_arrival", "exchange_rate", "compromised_card"]
    s = ev.classification_summary(y, p)
    assert s["accuracy"] == 0.5
    assert s["queue_accuracy"] == 1.0  # both mistakes stay inside the right queue
    top = ev.top_confusions(y, p)
    assert set(top.true_intent) == {"card_arrival", "lost_or_stolen_card"}


def test_router_output_schema(tiny_router):
    out = tiny_router.route(["where is my card", "please cancel that transfer"])
    assert [r["intent"] for r in out] == ["card_arrival", "cancel_transfer"]
    for r in out:
        assert 0 <= r["confidence"] <= 1
        assert len(r["top_intents"]) == 3
        assert r["route_to"] in (r["suggested_queue"], HUMAN_QUEUE)
    assert tiny_router.route([]) == []


def test_threshold_one_sends_everything_to_a_human(tiny_router):
    strict = RoutingService(tiny_router.model, threshold=1.01)
    assert all(r["handoff_to_human"] and r["route_to"] == HUMAN_QUEUE for r in strict.route(["where is my card"]))


def test_train_pipeline_end_to_end(text_df, tmp_path, isolated_outputs):
    from tests.conftest import make_text_df

    cfg = {"seed": 0, "cv_folds": 3, "model": "logreg", "logreg_c_grid": [3.0, 10.0]}
    out = baseline.train(cfg, train_df=text_df, test_df=make_text_df(1, seed=1),
                         model_path=tmp_path / "r.joblib", verbose=False)
    assert out["best_c"] in cfg["logreg_c_grid"]
    assert out["test"]["macro_f1"] > 0.8
    saved = json.loads((isolated_outputs / "metrics" / "routing_tfidf_logreg.json").read_text())
    assert saved["handoff"]["threshold"] == out["handoff"]["threshold"]
    assert (isolated_outputs / "metrics" / "runs.jsonl").exists()  # run logged to the isolated folder
    assert (tmp_path / "r.meta.json").exists()  # versioned artifact sidecar
    svc = baseline.load_service(tmp_path / "r.joblib")
    assert svc.route(["i lost my card"])[0]["intent"] == "lost_or_stolen_card"
