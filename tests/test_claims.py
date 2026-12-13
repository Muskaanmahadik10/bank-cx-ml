"""Hand-written documents are not regenerated, so their headline numbers are checked here (audit BCX-19).

Each claim is rebuilt from results/*.json in the format the document uses and must appear in it. A few phrases
that the 13 Dec 2026 audit showed to overstate the evidence must not come back.
"""

import pytest

from bankcx.jsonio import read_json
from bankcx.paths import METRICS, ROOT

RESUME = ROOT / "RESUME_BULLETS.md"
STORY = ROOT / "docs" / "INTERVIEW_STORY.md"
README = ROOT / "README.md"


def _ci(d: dict, digits: int = 3) -> str:
    return f"{d['value']:.{digits}f} [{d['ci_low']:.{digits}f}, {d['ci_high']:.{digits}f}]"


def _pct0(x: float) -> str:
    return f"{100 * x:.0f} %"


def _claims() -> dict[str, list[str]]:
    rx, cx, ch = read_json(METRICS / "routing_experiments.json"), read_json(METRICS / "churn_experiments.json"), \
        read_json(METRICS / "churn.json")
    neg = read_json(METRICS / "routing_negation.json")
    s = rx["shipped"]
    t, h = rx["ladder"][s]["test"], rx["handoff"][s]
    inv = rx["behaviour"]["invariance"]
    svc = rx["comparisons"][f"{s}_vs_tfidf_linear_svc"]
    d = rx["comparisons"][f"distilbert_vs_{s}"]["macro_f1_diff"]
    full, post = cx["ladder"]["lightgbm"]["test"]["pr_auc"], \
        cx["ablation"]["possibly post-event (Balance, NumOfProducts, IsActiveMember)"]["pr_auc"]
    gain = cx["campaign_ci"]["minus_random_same_size"]
    plan = ch["campaign"]["model: expected net value"]
    fixed_be = plan["cost"] / ((plan["net_benefit"] + plan["cost"]) / ch["campaign_assumptions"]["save_rate"])
    common = [
        _ci(t["macro_f1"]),
        f"{rx['ladder']['keyword_rule']['test']['macro_f1']['value']:.3f}",
        f"{h['expected_minutes']['value']:.2f}",
        _ci(full),
        f"{post['value']:.3f}",
        f"{svc['macro_f1_diff']['p_value']:.2f}",
    ]
    resume = common + [
        f"routes {_pct0(h['coverage']['value'])}",
        f"{_pct0(h['automated_accuracy']['value'])} of those get the exact intent",
        f"{_pct0(h['automated_queue_accuracy']['value'])} reach the right team",
        f"{_pct0(inv['all']['unchanged']['value'])} of perturbed queries overall",
        f"{_pct0(inv['typo']['unchanged']['value'])} under typos",
        f"{rx['dedup']['near_duplicate_share'] * 100:.1f} %",
        f"€{gain['value'] / 1000:.0f}k [{gain['ci_low'] / 1000:.0f}k, {gain['ci_high'] / 1000:.0f}k]",
    ]
    story = common + [
        f"{100 * h['coverage']['value']:.1f} % [{100 * h['coverage']['ci_low']:.1f}, {100 * h['coverage']['ci_high']:.1f}]",
        f"{100 * h['automated_queue_accuracy']['value']:.1f} %",
        _ci(h["expected_minutes_if_only_wrong_team_costs"], 2),
        f"{d['diff']:+.3f} [{d['ci_low']:+.3f}, {d['ci_high']:+.3f}]".replace("+-", "-"),
        f"p {d['p_value']:.2f}",
        f"McNemar p {neg['mcnemar_distilbert_served_seed_vs_shipped_on_negation']['p_value']:.2f}",
        f"seed {rx['ladder']['distilbert']['served_seed']}",
        f"{100 * fixed_be:.1f} % save rate",
        f"€{plan['net_benefit'] - ch['campaign']['random contact (mean of 200 draws)']['net_benefit']:,.0f}",
    ]
    return {"resume": resume, "story": story}


@pytest.mark.parametrize("doc", ["resume", "story"])
def test_hand_written_numbers_match_results(doc):
    text = (RESUME if doc == "resume" else STORY).read_text(encoding="utf-8").replace("\n  ", " ").replace("\n", " ")
    text = " ".join(text.split())
    missing = [c for c in _claims()[doc] if c not in text]
    assert not missing, f"{doc}: these numbers from results/*.json are not in the document: {missing}"


OVERSTATEMENTS = ["pre-registered ship criteria", "a tie.", "another tie", "worth €", "Every metric has a 95 %",
                  "defined before modelling", "real inboxes will need", "Most of the HTTP time under load is queueing",
                  "No test-set tuning"]


@pytest.mark.parametrize("path", [RESUME, STORY, README, ROOT / "MODEL_CARD.md", ROOT / "CLIENT_REPORT.md"])
def test_audited_overstatements_do_not_return(path):
    text = " ".join(path.read_text(encoding="utf-8").split())
    found = [p for p in OVERSTATEMENTS if p in text]
    assert not found, f"{path.name}: {found}"
