"""Messy-message check: the shipped router on 52 self-written messages that look more like a real inbox than
Banking77 does (typos, two requests in one message, out-of-scope questions, Singlish and Indian/Taiwan-English
phrasing). Data and labelling rules: docs/MESSY_SET.md. Writes results/routing_messy.json.

Scoring:
- a message is handed off when the router's confidence is below the shipped threshold;
- an automatic route is correct when the predicted intent is one of the message's acceptable intents;
- out-of-scope messages have no acceptable intent, so any automatic route of one counts as wrong.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from bankcx.paths import METRICS, ROOT
from bankcx.routing.baseline import load_service
from bankcx.stats import bootstrap_ci

DATA = ROOT / "data" / "messy" / "messy_messages.csv"


def _handoff_rate(h: np.ndarray, c: np.ndarray) -> float:
    return float(h.mean())


def _auto_accuracy(h: np.ndarray, c: np.ndarray) -> float:
    auto = ~h
    return float(c[auto].mean()) if auto.any() else float("nan")


def _summary(h: np.ndarray, c: np.ndarray) -> dict:
    return {"n": int(len(h)), "handed_off": int(h.sum()), "auto_routed": int((~h).sum()),
            "auto_correct": int(c[~h].sum()),
            "handoff_rate": bootstrap_ci(_handoff_rate, h, c), "automated_accuracy": bootstrap_ci(_auto_accuracy, h, c)}


def load_messy() -> pd.DataFrame:
    df = pd.read_csv(DATA, keep_default_na=False)
    df["acceptable"] = df.acceptable_intents.map(lambda s: set(s.split("|")) if s else set())
    return df


def run() -> dict:
    df = load_messy()
    svc = load_service()
    known = set(svc.labels)
    unknown = set().union(*df.acceptable) - known
    if unknown:
        raise SystemExit(f"messy set uses labels the router does not know: {sorted(unknown)}")
    res = svc.route(df.text.tolist())
    df["predicted"] = [r["intent"] for r in res]
    df["confidence"] = [r["confidence"] for r in res]
    h = np.array([r["handoff_to_human"] for r in res])
    c = np.array([p in a for p, a in zip(df.predicted, df.acceptable, strict=True)])
    out: dict = {"model": svc.name, "threshold": svc.threshold, "overall": _summary(h, c),
           "by_category": {cat: _summary(h[(m := (df.category == cat).to_numpy())], c[m])
                           for cat in df.category.unique()},
           "rows": [{"id": int(r.id), "category": r.category, "text": r.text, "acceptable": sorted(r.acceptable),
                     "predicted": r.predicted, "confidence": round(float(r.confidence), 4), "handed_off": bool(hh),
                     "correct_if_auto": bool(cc)} for r, hh, cc in zip(df.itertuples(), h, c, strict=True)]}
    (METRICS / "routing_messy.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    o = out["overall"]
    print(f"  messy set (n={o['n']}): hand-off {o['handoff_rate']['value']:.0%}, "
          f"accuracy on auto-routed {o['automated_accuracy']['value']:.0%} ({o['auto_correct']}/{o['auto_routed']})")
    return out
