"""Unit tests for the rigor tooling: dedup, baselines, PSI, CheckList perturbations."""

import random

import numpy as np
import pandas as pd
import pytest

from bankcx.churn.experiments import psi, recall_at_fpr, rule_score
from bankcx.routing import behavior
from bankcx.routing.baselines import KeywordRule, MajorityClass
from bankcx.routing.dedup import dedup_report, normalise
from bankcx.routing.queues import INTENT_TO_QUEUE


def test_normalise_ignores_case_and_punctuation():
    assert normalise("  Where IS my card?!  ") == "where is my card"


def test_dedup_flags_copies_and_keeps_new_text():
    train = pd.DataFrame({"text": ["where is my card", "what is the exchange rate today"], "intent": ["card_arrival", "exchange_rate"]})
    test = pd.DataFrame({"text": ["Where is my card?", "i want to close my account"], "intent": ["card_arrival", "terminate_account"]})
    keep, info = dedup_report(train, test)
    assert keep.tolist() == [False, True]
    assert info["exact_duplicates_after_normalisation"] == 1 and info["near_duplicates"] == 1
    assert info["near_duplicates_with_same_label"] == 1.0


def test_majority_and_keyword_rule(text_df):
    assert set(MajorityClass().fit(text_df.text, text_df.intent).predict(["anything"])) <= set(text_df.intent)
    rule = KeywordRule(k=4).fit(text_df.text, text_df.intent)
    assert len(rule.keywords_) == text_df.intent.nunique()
    assert rule.predict(["what exchange rate do you use"])[0] == "exchange_rate"
    assert rule.predict(["zzz qqq"])[0] == rule.majority_  # no keyword hit -> majority intent


def test_psi_zero_for_same_distribution_and_large_for_shift():
    rng = np.random.default_rng(0)
    a = pd.Series(rng.normal(0, 1, 5000))
    assert psi(a, pd.Series(rng.normal(0, 1, 5000))) < 0.02
    assert psi(a, pd.Series(rng.normal(1.5, 1, 5000))) > 0.2
    cats = pd.Series(["France"] * 50 + ["Spain"] * 50)
    assert psi(cats, cats) == pytest.approx(0.0, abs=1e-9)


def test_churn_rule_and_recall_at_fpr(churn_df):
    s = rule_score(churn_df)
    assert set(np.unique(s)) <= {0.0, 1.0, 2.0, 3.0}
    y = np.r_[np.ones(10), np.zeros(90)]
    assert recall_at_fpr(y, np.r_[np.ones(10), np.zeros(90)]) == 1.0


def test_mft_labels_are_real_intents():
    assert len(behavior.MFT_CASES) >= 20
    assert {e for _, e in behavior.MFT_CASES} <= set(INTENT_TO_QUEUE)


@pytest.mark.parametrize("name", list(behavior.PERTURBATIONS))
def test_perturbations_are_deterministic_and_small(name):
    fn = behavior.PERTURBATIONS[name]
    text = "I can't find where my new card is"
    a, b = fn(text, random.Random(3)), fn(text, random.Random(3))
    assert a == b
    assert normalise(a).replace(" ", "") != "" and abs(len(a) - len(text)) <= 20


def test_typo_swaps_two_adjacent_letters():
    out = behavior.typo("where is my card", random.Random(0))
    assert out != "where is my card" and sorted(out) == sorted("where is my card")


@pytest.mark.behavioral
def test_invariance_runner_on_tiny_router(tiny_router, text_df):
    res = behavior.invariance(tiny_router.model.predict, text_df.text, n_per_type=40)
    assert set(res) == set(behavior.PERTURBATIONS)
    assert np.mean(res["casing"]["unchanged"]) >= 0.9  # char n-grams + lowercasing make casing nearly irrelevant


def test_invariance_rejects_invalid_or_missing_predictions():
    """A predictor that returns None (or too few labels) must fail, not earn 'unchanged' credit (audit BCX-16)."""
    texts = ["where is my card", "Cancel my transfer please", "I lost my phone!"]
    with pytest.raises(ValueError, match="invalid predictions"):
        behavior.invariance(lambda xs: [None] * len(xs), texts, n_per_type=3)
    with pytest.raises(ValueError, match="predictions for"):
        behavior.invariance(lambda xs: ["card_arrival"], texts, n_per_type=3)
    with pytest.raises(ValueError, match="invalid predictions"):
        behavior.invariance(lambda xs: ["not_an_intent"] * len(xs), texts, n_per_type=3, labels={"card_arrival"})


def test_invariance_skips_noop_edits():
    """Casing on an already lower-case message, or punctuation on one without any, changes nothing: such pairs are
    reported as no-ops and left out of the share."""
    texts = ["where is my card", "cancel my transfer please"]  # lower case, no punctuation
    res = behavior.invariance(lambda xs: ["card_arrival"] * len(xs), texts, n_per_type=2)
    for name, r in res.items():
        assert r["n_effective"] + r["n_noop"] == r["n_sampled"] == 2
        assert len(r["unchanged"]) == r["n_effective"], name


def test_typo_leaves_text_alone_when_no_swap_is_possible():
    assert behavior.typo("a-b-c-d", random.Random(0)) == "a-b-c-d"
    assert behavior.typo("aaaa", random.Random(0)) == "aaaa"


def test_handoff_reports_intent_and_team_accuracy_separately():
    """Audit BCX-03: a wrong intent inside the right team is not a wrong-team route."""
    from bankcx.routing.experiments import _handoff

    costs = {"correct_minutes": 0.0, "misroute_minutes": 6.0, "handoff_minutes": 2.0}
    conf = [0.9, 0.9, 0.9, 0.1]
    intent_ok = [True, False, False, False]
    team_ok = [True, True, False, False]
    h = _handoff(conf, intent_ok, 0.5, costs, team_ok)
    assert h["n_automatic"] == 3 and h["n_automatic_intent_correct"] == 1 and h["n_automatic_queue_correct"] == 2
    assert h["coverage"]["value"] == pytest.approx(0.75)
    assert h["automated_accuracy"]["value"] == pytest.approx(1 / 3)
    assert h["automated_queue_accuracy"]["value"] == pytest.approx(2 / 3)
    assert h["expected_minutes"]["value"] == pytest.approx((0 + 6 + 6 + 2) / 4)
    assert h["expected_minutes_if_only_wrong_team_costs"]["value"] == pytest.approx((0 + 0 + 6 + 2) / 4)
