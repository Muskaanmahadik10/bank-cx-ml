import json

import numpy as np
import pytest

from bankcx.churn import train as ct
from bankcx.churn.model import Calibrator, fit_calibrated, risk_band
from tests.conftest import CAMPAIGN, CHURN_CFG


@pytest.mark.parametrize("kind", ["logreg", "lightgbm"])
@pytest.mark.parametrize("method", ["none", "sigmoid", "isotonic"])
def test_every_variant_gives_probabilities(churn_df, kind, method):
    m = fit_calibrated(kind, churn_df, CHURN_CFG, method)
    p = m.predict_proba(churn_df.head(50))
    assert p.shape == (50,)
    assert ((p >= 0) & (p <= 1)).all()
    assert m.calibrator.method == method


def test_gender_is_not_used(tiny_churn, churn_df):
    a = churn_df.head(40).copy()
    b = a.copy()
    b["Gender"] = np.where(a.Gender == "Male", "Female", "Male")
    assert "Gender" not in tiny_churn.input_features
    np.testing.assert_array_equal(tiny_churn.predict_proba(a), tiny_churn.predict_proba(b))


def test_contributions_add_up_to_the_model_log_odds(tiny_churn, churn_df):
    """TreeSHAP additivity: base value + sum of contributions = raw log-odds."""
    df = churn_df.head(30)
    contrib = tiny_churn.contributions(df)
    assert list(contrib.columns) == tiny_churn.input_features  # one-hot columns summed back to Geography
    pre, clf = tiny_churn.estimator.named_steps["pre"], tiny_churn.estimator.named_steps["clf"]
    full = clf.booster_.predict(pre.transform(df[tiny_churn.input_features]).to_numpy(float), pred_contrib=True)
    raw = tiny_churn.raw_proba(df)
    np.testing.assert_allclose(contrib.sum(axis=1) + full[:, -1], np.log(raw / (1 - raw)), atol=1e-6)


def test_reasons_are_readable(tiny_churn, churn_df):
    rs = tiny_churn.reasons(churn_df.head(3), top_k=2)
    assert len(rs) == 3 and all(len(r) == 2 for r in rs)
    assert rs[0][0]["effect"] in ("raises risk", "lowers risk")
    assert abs(rs[0][0]["log_odds"]) >= abs(rs[0][1]["log_odds"])


def test_reasons_only_for_lightgbm(churn_df):
    m = fit_calibrated("logreg", churn_df, CHURN_CFG, "none")
    with pytest.raises(ValueError):
        m.reasons(churn_df.head(2))


def test_calibrator_identity_and_bad_method():
    p = np.array([0.1, 0.5, 0.9])
    np.testing.assert_array_equal(Calibrator("none").fit(p, [0, 1, 1]).predict(p), p)
    with pytest.raises(ValueError):
        Calibrator("magic").fit(p, [0, 1, 1])


def test_risk_bands():
    assert list(risk_band(np.array([0.7, 0.3, 0.1]), CHURN_CFG)) == ["high", "medium", "low"]


def test_ece_is_zero_for_perfect_calibration():
    p = np.repeat([0.25, 0.75], 400)
    y = np.concatenate([np.r_[np.ones(100), np.zeros(300)], np.r_[np.ones(300), np.zeros(100)]])
    assert ct.ece(y, p) == pytest.approx(0.0, abs=1e-12)


def test_training_pipeline_writes_metrics(churn_df, tmp_path, isolated_outputs):
    out = ct.train(CHURN_CFG, CAMPAIGN, df=churn_df, model_path=tmp_path / "c.joblib", make_plots=True, verbose=False)
    assert out["selected_model"] in out["cv"]
    assert set(out["cv"]) == {f"{k}/{m}" for k in ("logreg", "lightgbm") for m in ("none", "sigmoid", "isotonic")}
    assert out["test"][out["selected_model"]]["roc_auc"] > 0.6  # synthetic signal is learnable
    saved = json.loads((isolated_outputs / "metrics" / "churn.json").read_text())
    assert saved["campaign"]["model: expected net value"]["cost"] <= CAMPAIGN["budget"]
    assert (isolated_outputs / "figures" / "churn_campaign_budget.png").exists()
    assert ct.load_model(tmp_path / "c.joblib").kind in ("logreg", "lightgbm")
