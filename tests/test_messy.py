"""The messy stress set is well-formed and its scoring rules hold (docs/MESSY_SET.md)."""

import json

from bankcx.paths import METRICS
from bankcx.routing.messy import load_messy


def test_messy_set_shape_and_labels():
    df = load_messy()
    assert len(df) == 52 and df.id.is_unique and df.text.is_unique
    assert set(df.category) == {"typo", "multi_intent", "out_of_scope", "singlish", "indian_english", "taiwan_english"}
    oos = df.category == "out_of_scope"
    assert (df[oos].acceptable.map(len) == 0).all()  # no acceptable intent: only a hand-off is right
    assert (df[~oos].acceptable.map(len) > 0).all()
    assert (df[df.category == "multi_intent"].acceptable.map(len) >= 2).all()


def test_committed_messy_results_follow_the_scoring_rules():
    out = json.loads((METRICS / "routing_messy.json").read_text(encoding="utf-8"))
    rows = out["rows"]
    assert len(rows) == 52
    for r in rows:
        assert r["handed_off"] == (r["confidence"] < out["threshold"])
        assert r["correct_if_auto"] == (r["predicted"] in r["acceptable"])
        if not r["acceptable"]:
            assert not r["correct_if_auto"]
    auto = [r for r in rows if not r["handed_off"]]
    assert out["overall"]["auto_routed"] == len(auto)
    assert out["overall"]["auto_correct"] == sum(r["correct_if_auto"] for r in auto)
