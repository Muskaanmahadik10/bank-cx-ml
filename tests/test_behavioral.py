"""CheckList behavioural tests (Ribeiro et al., 2020) on the trained models.

Run in CI after the smoke training step (`train-all --fast`), so they test the real models, not fixtures.
Skipped locally if the models or data are missing.
"""

import numpy as np
import pytest

from bankcx.churn import train as ct
from bankcx.data import DATA_RAW, SOURCES
from bankcx.routing import baseline, behavior

pytestmark = pytest.mark.behavioral
HAVE_DATA = all((DATA_RAW / n).exists() for n in SOURCES)


@pytest.fixture(scope="module")
def router():
    if not (baseline.MODEL_PATH.exists() and HAVE_DATA):
        pytest.skip("router not trained")
    return baseline.load_service()


@pytest.fixture(scope="module")
def churn_model():
    if not (ct.MODEL_PATH.exists() and HAVE_DATA):
        pytest.skip("churn model not trained")
    return ct.load_model()


# ---------------------------------------------------------------- routing: invariance + minimum functionality
def test_router_is_invariant_to_typos_casing_and_rewrites(router):
    from bankcx.data import load_banking77

    _, test = load_banking77()
    res = behavior.invariance(router.model.predict, test.text, n_per_type=200)
    shares = {k: float(np.mean(v["unchanged"])) for k, v in res.items()}
    assert np.mean(list(shares.values())) >= 0.85, shares  # ship criterion R4
    assert shares["casing"] >= 0.95, shares


def test_router_minimum_functionality(router):
    mft = behavior.minimum_functionality(router.model.predict)
    assert mft["pass_rate"] >= 0.90, mft["failures"]  # ship criterion R4


def test_router_sends_gibberish_to_a_person(router):
    out = router.route(["asdkj qwe zzzz", "hello"])
    assert all(r["handoff_to_human"] for r in out)


# ---------------------------------------------------------------- churn: directional expectations
def _customers():
    from bankcx.churn.train import split
    from bankcx.data import load_churn

    _, test = split(load_churn(), ct.config.load("churn"))
    return test.drop(columns="Exited")


def test_becoming_active_lowers_churn_risk(churn_model):
    df = _customers()
    inactive = df[df.IsActiveMember == 0]
    before = churn_model.predict_proba(inactive)
    after = churn_model.predict_proba(inactive.assign(IsActiveMember=1))
    assert (after < before).mean() >= 0.90


def test_second_product_lowers_churn_risk(churn_model):
    df = _customers()
    single = df[df.NumOfProducts == 1]
    before = churn_model.predict_proba(single)
    after = churn_model.predict_proba(single.assign(NumOfProducts=2))
    assert (after < before).mean() >= 0.90


def test_gender_never_changes_the_score(churn_model):
    df = _customers()
    swapped = df.assign(Gender=df.Gender.map({"Female": "Male", "Male": "Female"}))
    assert np.abs(churn_model.predict_proba(df) - churn_model.predict_proba(swapped)).max() == 0
