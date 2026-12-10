"""Three real test queries for the README: a confident correct route, an uncertain query handed to a person,
and a confident mistake. Scored with the shipped router; writes results/routing_examples.json.

The queries were picked by hand from the official test split to illustrate each case (the choice is not random).
Everything shown about them (prediction, confidence, hand-off) comes from the model.
"""

from __future__ import annotations

import json

from bankcx.data import load_banking77
from bankcx.paths import METRICS
from bankcx.routing.baseline import load_service
from bankcx.routing.queues import queue_for

CASES = {
    "confident and correct": "Your exchange rate is totally wrong for my card payment",
    "unsure, so handed to a person": "I was retrieving money and my card wouldn't remove.",
    "confident but wrong": "can I have a non virtual card?",
}
WHY = {
    "confident and correct": "Distinctive wording ('exchange rate', 'card payment') that many training queries share.",
    "unsure, so handed to a person": "Unusual phrasing for a swallowed card. The top guess would have been wrong, so the hand-off saved a misroute.",
    "confident but wrong": "Negation: the n-gram features see 'virtual card' and barely weigh 'non' (docs/ERROR_ANALYSIS.md, #6).",
}


def run() -> dict:
    _, test = load_banking77()
    svc = load_service()
    rows = []
    for case, text in CASES.items():
        match = test[test.text == text]
        if match.empty:
            raise SystemExit(f"showcase query not in the test split: {text!r}")
        r = svc.route([text])[0]
        rows.append({"case": case, "query": text, "true_intent": match.intent.iloc[0], "true_queue": queue_for(match.intent.iloc[0]),
                     "predicted_intent": r["intent"], "confidence": r["confidence"], "handoff_to_human": r["handoff_to_human"],
                     "route_to": r["route_to"], "top_intents": r["top_intents"], "why": WHY[case]})
    out = {"model": svc.name, "threshold": svc.threshold, "examples": rows}
    (METRICS / "routing_examples.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    for r in rows:
        print(f"  {r['case']}: {r['predicted_intent']} ({r['confidence']:.2f}) -> {r['route_to']}")
    return out
