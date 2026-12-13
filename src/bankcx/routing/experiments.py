"""Routing experiments: baseline ladder, CIs, paired tests, dedup, threshold economics, ablation,
slices and behavioural tests. Writes results/routing_experiments.json.

Needs the shipped router (`python -m bankcx train-router`) and its test predictions. The optional
DistilBERT results (results/routing_distilbert.json + per-seed predictions from the Colab notebook)
are added to the ladder when present.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from bankcx import config
from bankcx.artifacts import log_run
from bankcx.data import load_banking77
from bankcx.jsonio import read_json, write_json
from bankcx.paths import METRICS, REPORTS
from bankcx.routing import behavior
from bankcx.routing import evaluate as ev
from bankcx.routing.baseline import calibrated_pipeline, load_service, logreg_pipeline, shipped_name, svc_pipeline
from bankcx.routing.baselines import KeywordRule, MajorityClass
from bankcx.routing.dedup import dedup_report
from bankcx.routing.queues import queue_for
from bankcx.stats import bootstrap_ci, mcnemar, paired_bootstrap

PRED_DIR = REPORTS / "predictions"


def _cv_macro_f1(make, X, y, skf, k, classes) -> list[float]:
    scores = []
    for tr, va in skf.split(X, y):
        m = make().fit(X[tr], y[tr])
        scores.append(ev.macro_f1_int(ev.encode(y[va], classes), ev.encode(m.predict(X[va]), classes), k))
    return scores


def _test_block(y_int, p_int, k, keep) -> dict:
    f1 = lambda a, b: ev.macro_f1_int(a, b, k)  # noqa: E731
    acc = lambda a, b: float((a == b).mean())  # noqa: E731
    return {
        "macro_f1": bootstrap_ci(f1, y_int, p_int),
        "accuracy": bootstrap_ci(acc, y_int, p_int),
        "macro_f1_dedup": bootstrap_ci(f1, y_int[keep], p_int[keep]),
        "accuracy_dedup": bootstrap_ci(acc, y_int[keep], p_int[keep]),
    }


def _compare(y_int, a, b, k) -> dict:
    return {
        "macro_f1_diff": paired_bootstrap(lambda y, p: ev.macro_f1_int(y, p, k), y_int, a, b),
        "mcnemar": mcnemar(y_int, a, b),
    }


def _handoff(conf, correct, threshold, costs, queue_correct=None) -> dict:
    """Hand-off economics at a fixed threshold.

    `automated_accuracy` is INTENT accuracy on the automatically routed messages, and the cost charges every wrong
    intent as a misroute (docs/PROBLEM.md). With `queue_correct`, it also reports service-team accuracy and the
    cost if only wrong-team routes were charged (a wrong intent inside the right team charged 0 minutes).
    """
    conf, correct = np.asarray(conf, float), np.asarray(correct, bool)
    auto = lambda c, r: float((c >= threshold).mean())  # noqa: E731
    auto_acc = lambda c, r: float(r[c >= threshold].mean()) if (c >= threshold).any() else np.nan  # noqa: E731
    minutes = lambda c, r: ev.expected_minutes(c, r, threshold, costs)  # noqa: E731
    saving = lambda c, r: costs["handoff_minutes"] - ev.expected_minutes(c, r, threshold, costs)  # noqa: E731
    out = {
        "threshold": threshold,
        "n": int(len(conf)),
        "n_automatic": int((conf >= threshold).sum()),
        "n_automatic_intent_correct": int(correct[conf >= threshold].sum()),
        "coverage": bootstrap_ci(auto, conf, correct),
        "automated_accuracy": bootstrap_ci(auto_acc, conf, correct),
        "expected_minutes": bootstrap_ci(minutes, conf, correct),
        "minutes_saved_vs_all_manual": bootstrap_ci(saving, conf, correct),
        "all_manual_minutes": costs["handoff_minutes"],
    }
    if queue_correct is not None:
        q = np.asarray(queue_correct, bool)
        team_minutes = lambda c, r: float(np.where(c >= threshold, np.where(r, costs["correct_minutes"],  # noqa: E731
                                                                            costs["misroute_minutes"]),
                                                   costs["handoff_minutes"]).mean())
        out["n_automatic_queue_correct"] = int(q[conf >= threshold].sum())
        out["automated_queue_accuracy"] = bootstrap_ci(auto_acc, conf, q)
        out["queue_accuracy_all_messages"] = bootstrap_ci(lambda c, r: float(r.mean()), conf, q)
        out["expected_minutes_if_only_wrong_team_costs"] = bootstrap_ci(team_minutes, conf, q)
    return out


def _load_distilbert() -> tuple[dict | None, list[pd.DataFrame]]:
    p = METRICS / "routing_distilbert.json"
    if not p.exists():
        return None, []
    meta = read_json(p)
    preds = [pd.read_csv(f) for f in sorted(PRED_DIR.glob("routing_distilbert_seed*_test.csv"))]
    return meta, preds


def run(verbose: bool = True, n_invariance: int = 300) -> dict:
    t0 = time.time()
    cfg, costs = config.load("routing"), config.load("costs")
    train_df, test_df = load_banking77()
    keep, dedup_info = dedup_report(train_df, test_df)
    classes = sorted(train_df.intent.unique())
    k = len(classes)
    X, y = train_df.text.to_numpy(), train_df.intent.to_numpy()
    Xt, yt = test_df.text.to_numpy(), test_df.intent.to_numpy()
    y_int = ev.encode(yt, classes)
    skf = StratifiedKFold(cfg["cv_folds"], shuffle=True, random_state=cfg["seed"])

    SHIPPED = shipped_name(cfg)
    shipped_json = read_json(METRICS / f"routing_{SHIPPED}.json")
    shipped_pred = pd.read_csv(PRED_DIR / f"routing_{SHIPPED}_test.csv")
    best_c = shipped_json["best_c"]

    ladder: dict[str, dict] = {}
    preds: dict[str, np.ndarray] = {}

    def add(key, label, rung, p_test, cv_scores, note=""):
        p_int = ev.encode(p_test, classes)
        preds[key] = p_int
        ladder[key] = {"label": label, "rung": rung, "note": note,
                       "cv_macro_f1": {"mean": float(np.mean(cv_scores)), "std": float(np.std(cv_scores)),
                                       "folds": [float(s) for s in cv_scores]} if cv_scores else None,
                       "test": _test_block(y_int, p_int, k, keep)}
        if verbose:
            t = ladder[key]["test"]["macro_f1"]
            print(f"  {label:38s} test macro-F1 {t['value']:.4f} [{t['ci_low']:.4f}, {t['ci_high']:.4f}]", flush=True)

    add("majority", "Majority class", 1, MajorityClass().fit(X, y).predict(Xt),
        _cv_macro_f1(MajorityClass, X, y, skf, k, classes))
    kw = KeywordRule().fit(X, y)
    add("keyword_rule", "Keyword rule (6 words per intent)", 2, kw.predict(Xt), _cv_macro_f1(KeywordRule, X, y, skf, k, classes),
        "keywords picked by log-odds on training counts")
    svc_c, best_cv = cfg["svc_c"], next(r for r in shipped_json["cv"] if r["C"] == best_c)
    add("tfidf_linear_svc", f"TF-IDF + LinearSVC (C={svc_c:g}, calibrated)", 3,
        calibrated_pipeline(svc_c).fit(X, y).predict(Xt),
        _cv_macro_f1(lambda: svc_pipeline(svc_c), X, y, skf, k, classes),
        "C chosen by 5-fold CV in the first pass; CV score is for the uncalibrated SVC")
    add(SHIPPED, f"TF-IDF + logistic regression (C={best_c:g}) - shipped", 3, shipped_pred.predicted.to_numpy(),
        best_cv["folds"], "C chosen by 5-fold CV; native probabilities")
    ladder["gradient_boosting"] = {"label": "Gradient boosting", "rung": 4, "skipped": True,
                                   "note": "not run: boosted trees on ~150k sparse n-gram features x 77 classes are slow "
                                           "and not a standard choice for short-text intent detection"}

    distil_meta, distil_preds = _load_distilbert()
    if distil_meta and distil_preds:
        seed_f1 = [ev.macro_f1_int(y_int, ev.encode(p.predicted, classes), k) for p in distil_preds]
        served = int(distil_meta.get("served_seed", 0))
        seeds = [int(s_["seed"]) for s_ in distil_meta["per_seed"]]
        d_sel = distil_preds[seeds.index(served)]
        add("distilbert", f"DistilBERT fine-tuned ({len(distil_preds)} seeds; seed {served}, picked on validation, shown)", 5,
            d_sel.predicted.to_numpy(), None,
            "trained on a Colab GPU; see notebooks/finetune_colab.ipynb. One recipe (no hyper-parameter search), "
            "while the linear model's C was searched over a small grid")
        ladder["distilbert"]["served_seed"] = served
        ladder["distilbert"]["seeds_test_macro_f1"] = {"mean": float(np.mean(seed_f1)), "std": float(np.std(seed_f1)),
                                                       "values": seed_f1}
        ladder["distilbert"]["meta"] = {k2: distil_meta.get(k2) for k2 in ("settings", "train_seconds_per_seed", "hardware")}

    order = [m for m in ("majority", "keyword_rule", "tfidf_linear_svc", SHIPPED, "distilbert") if m in preds]
    comparisons = {f"{b}_vs_{a}": _compare(y_int, preds[b], preds[a], k) for a, b in zip(order, order[1:], strict=False)}
    if "distilbert" in preds and distil_meta:  # every seed against the shipped model, so the choice of seed cannot decide the verdict
        comparisons["distilbert_vs_shipped_by_seed"] = {
            str(int(s_["seed"])): _compare(y_int, ev.encode(p.predicted, classes), preds[SHIPPED], k)
            for s_, p in zip(distil_meta["per_seed"], distil_preds, strict=True)}

    # economics of the hand-off threshold (shipped model; DistilBERT too if its confidences exist)
    same_team = np.array([queue_for(t) == queue_for(p_) for t, p_ in zip(shipped_pred.intent, shipped_pred.predicted, strict=True)])
    thr = shipped_json["handoff"]["threshold"]
    handoff = {SHIPPED: _handoff(shipped_pred.confidence, shipped_pred.predicted == shipped_pred.intent, thr, costs, same_team)}
    handoff_dedup = {SHIPPED: _handoff(shipped_pred.confidence[keep], (shipped_pred.predicted == shipped_pred.intent)[keep],
                                       thr, costs, same_team[keep])}
    if distil_meta and distil_preds and "threshold" in distil_meta:
        handoff["distilbert"] = _handoff(d_sel.confidence, d_sel.predicted == d_sel.intent, distil_meta["threshold"], costs)

    # ablation of the shipped feature set (same classifier and C, one feature family removed)
    def svc_with(vec):
        if shipped_json.get("family") == "svc":
            return Pipeline([("tfidf", vec), ("svc", LinearSVC(C=best_c, random_state=0))])
        return Pipeline([("tfidf", vec), ("lr", LogisticRegression(C=best_c, max_iter=3000))])

    variants = {
        "full (word 1-2 + char 2-5)": logreg_pipeline(best_c) if shipped_json.get("family") != "svc" else svc_pipeline(best_c),
        "word n-grams only": svc_with(TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)),
        "character n-grams only": svc_with(TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True, min_df=2)),
        "word unigrams only": svc_with(TfidfVectorizer(sublinear_tf=True)),
    }
    abl_pred = {name: ev.encode(m.fit(X, y).predict(Xt), classes) for name, m in variants.items()}
    full = abl_pred["full (word 1-2 + char 2-5)"]
    ablation = {name: {"macro_f1": bootstrap_ci(lambda a, b: ev.macro_f1_int(a, b, k), y_int, p),
                       "delta_vs_full": paired_bootstrap(lambda a, b: ev.macro_f1_int(a, b, k), y_int, p, full)}
                for name, p in abl_pred.items() if name != "full (word 1-2 + char 2-5)"}
    ablation["full (word 1-2 + char 2-5)"] = {"macro_f1": bootstrap_ci(lambda a, b: ev.macro_f1_int(a, b, k), y_int, full)}

    # slices for the shipped model
    correct = (shipped_pred.predicted == shipped_pred.intent).to_numpy()
    acc = lambda r: float(np.mean(r))  # noqa: E731
    words = pd.Series(Xt).str.split().str.len().to_numpy()
    slices: dict[str, dict] = {"queue": {}, "length": {}, "near_duplicate": {}}
    for q in sorted({queue_for(i) for i in yt}):
        m = np.array([queue_for(i) == q for i in yt])
        slices["queue"][q] = {"n": int(m.sum()), "accuracy": bootstrap_ci(acc, correct[m])}
    for name, m in {"<= 8 words": words <= 8, "9-15 words": (words > 8) & (words <= 15), "> 15 words": words > 15}.items():
        slices["length"][name] = {"n": int(m.sum()), "accuracy": bootstrap_ci(acc, correct[m])}
    for name, m in {"near-duplicate of a training query": ~keep, "no near-duplicate": keep}.items():
        slices["near_duplicate"][name] = {"n": int(m.sum()), "accuracy": bootstrap_ci(acc, correct[m])}

    # behavioural tests on the shipped model
    svc = load_service()
    predict = lambda texts: [r["intent"] for r in svc.route(list(texts))]  # noqa: E731
    inv = behavior.invariance(predict, Xt, n_per_type=n_invariance, labels=svc.labels)
    inv_summary = {name: {"unchanged": bootstrap_ci(acc, np.array(v["unchanged"])), "n_effective": v["n_effective"],
                          "n_noop": v["n_noop"], "examples_of_flips": v["examples_of_flips"]}
                   for name, v in inv.items()}
    all_unchanged = np.concatenate([np.array(v["unchanged"]) for v in inv.values()])
    inv_summary["all"] = {"unchanged": bootstrap_ci(acc, all_unchanged), "n_effective": int(len(all_unchanged)),
                          "n_noop": int(sum(v["n_noop"] for v in inv.values()))}
    mft = behavior.minimum_functionality(predict)

    out = {
        "dedup": dedup_info,
        "ladder": ladder,
        "order": order,
        "comparisons": comparisons,
        "handoff": handoff,
        "handoff_dedup": handoff_dedup,
        "ablation": ablation,
        "slices": slices,
        "behaviour": {"invariance": inv_summary, "minimum_functionality": mft, "n_per_perturbation": n_invariance},
        "shipped": SHIPPED,
        "keyword_examples": {c: list(kw.keywords_[c])[:6] for c in ("card_arrival", "exchange_rate", "terminate_account")},
        "seconds": round(time.time() - t0, 1),
    }
    Path(METRICS).mkdir(parents=True, exist_ok=True)
    write_json(METRICS / "routing_experiments.json", out)
    log_run("routing-experiments", {"seed": cfg["seed"], "svc_c": svc_c, "best_c": best_c, "shipped": SHIPPED},
            {m: ladder[m]["test"]["macro_f1"]["value"] for m in order})
    return out
