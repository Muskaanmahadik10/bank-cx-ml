"""Churn experiments: baseline ladder, seeds, bootstrap CIs, paired tests, ablation, slices, directional tests,
leakage audit and a drift stand-in. Writes results/churn_experiments.json.

Uses the same stratified 80/20 split and settings as `train.py`. Nothing here changes the shipped model.
"""

from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold

from bankcx import config
from bankcx.artifacts import log_run
from bankcx.churn import roi
from bankcx.churn.model import ALL_FEATURES, TARGET, fit_calibrated
from bankcx.churn.train import ece, load_model, split
from bankcx.data import load_churn, load_churn_raw
from bankcx.paths import METRICS
from bankcx.stats import bootstrap_ci, paired_bootstrap

SEEDS = (0, 1, 2, 3, 4)
ABLATIONS = {
    "Age": ["Age"],
    "Geography": ["Geography"],
    "IsActiveMember": ["IsActiveMember"],
    "NumOfProducts": ["NumOfProducts"],
    "Balance": ["Balance"],
    "weak features (CreditScore, Tenure, HasCrCard, EstimatedSalary)": ["CreditScore", "Tenure", "HasCrCard", "EstimatedSalary"],
    "possibly post-event (Balance, NumOfProducts, IsActiveMember)": ["Balance", "NumOfProducts", "IsActiveMember"],
}


def rule_score(df: pd.DataFrame) -> np.ndarray:
    """Hand-written rule, not fitted: one point each for inactive, a single product, and age 45 or over.
    (Chosen from common retail-banking churn heuristics; the author had seen this dataset's summary
    statistics, so it is not fully blind.)"""
    return ((df.IsActiveMember == 0).astype(int) + (df.NumOfProducts == 1).astype(int) + (df.Age >= 45).astype(int)).to_numpy(float)


def recall_at_fpr(y, s, fpr_max: float = 0.10) -> float:
    fpr, tpr, _ = roc_curve(y, s)
    return float(tpr[fpr <= fpr_max].max())


def psi(ref: pd.Series, cur: pd.Series, bins: int = 10) -> float:
    """Population stability index; numeric columns binned on reference deciles, categoricals by level."""
    if ref.dtype == object or str(ref.dtype) in ("str", "string", "category") or ref.nunique() <= 5:
        levels = sorted(set(ref.astype(str)) | set(cur.astype(str)))
        r = ref.astype(str).value_counts(normalize=True).reindex(levels, fill_value=0).to_numpy()
        c = cur.astype(str).value_counts(normalize=True).reindex(levels, fill_value=0).to_numpy()
    else:
        edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
        edges[0], edges[-1] = -np.inf, np.inf
        r = np.histogram(ref, edges)[0] / len(ref)
        c = np.histogram(cur, edges)[0] / len(cur)
    r, c = np.clip(r, 1e-4, None), np.clip(c, 1e-4, None)
    return float(np.sum((c - r) * np.log(c / r)))


def _block(y, s, prob: bool) -> dict:
    out = {
        "roc_auc": bootstrap_ci(roc_auc_score, y, s, strata=y),
        "pr_auc": bootstrap_ci(average_precision_score, y, s, strata=y),
        "recall_at_10pct_fpr": bootstrap_ci(recall_at_fpr, y, s, strata=y),
    }
    if prob:
        out["brier"] = bootstrap_ci(brier_score_loss, y, s, strata=y)
        out["ece"] = bootstrap_ci(ece, y, s, strata=y)
    return out


def _paired(y, a, b) -> dict:
    return {"pr_auc": paired_bootstrap(average_precision_score, y, a, b, strata=y),
            "roc_auc": paired_bootstrap(roc_auc_score, y, a, b, strata=y)}


def leakage_audit(cfg: dict) -> dict:
    """Single-feature ROC-AUC on the training split (identifiers included), surname target-encoding test,
    and the patterns that make some features suspect."""
    raw = load_churn_raw()
    train_raw, _ = split(raw, cfg)
    y = train_raw[TARGET].to_numpy()
    single = {}
    for col in ["RowNumber", "CustomerId", "CreditScore", "Age", "Tenure", "Balance", "NumOfProducts", "HasCrCard",
                "IsActiveMember", "EstimatedSalary"]:
        a = roc_auc_score(y, train_raw[col])
        single[col] = float(max(a, 1 - a))
    # out-of-fold target encoding of Surname: does the surname carry label information?
    skf = StratifiedKFold(5, shuffle=True, random_state=cfg["seed"])
    te = np.zeros(len(train_raw))
    prior = y.mean()
    for tr, va in skf.split(train_raw, y):
        stats = train_raw.iloc[tr].groupby("Surname")[TARGET].agg(["sum", "count"])
        enc = (stats["sum"] + 10 * prior) / (stats["count"] + 10)
        te[va] = train_raw.iloc[va]["Surname"].map(enc).fillna(prior).to_numpy()
    products = raw.groupby("NumOfProducts")[TARGET].agg(["mean", "size"])
    return {
        "single_feature_roc_auc_train_split": single,
        "surname_oof_target_encoding_roc_auc": float(roc_auc_score(y, te)),
        "churn_rate_by_num_products": {str(k): {"churn_rate": float(v["mean"]), "n": int(v["size"])} for k, v in products.iterrows()},
        "zero_balance_share": float((raw.Balance == 0).mean()),
        "churn_rate_zero_balance": float(raw.loc[raw.Balance == 0, TARGET].mean()),
        "churn_rate_nonzero_balance": float(raw.loc[raw.Balance > 0, TARGET].mean()),
        "duplicate_customer_ids": int(raw.CustomerId.duplicated().sum()),
        "duplicate_feature_rows": int(raw.drop(columns=["RowNumber", "CustomerId", "Surname"]).duplicated().sum()),
    }


def run(verbose: bool = True) -> dict:
    t0 = time.time()
    cfg, campaign = config.load("churn"), config.load("retention_campaign")
    df = load_churn()
    train_df, test_df = split(df, cfg)
    y, ytr = test_df[TARGET].to_numpy(), train_df[TARGET].to_numpy()
    shipped = load_model()
    shipped_key = f"{shipped.kind}/{shipped.calibrator.method}"
    churn_json = json.loads((METRICS / "churn.json").read_text(encoding="utf-8"))

    # ---- ladder -------------------------------------------------------------------------------------------
    lr = fit_calibrated("logreg", train_df, cfg, "none")
    scores = {
        "majority": np.full(len(test_df), ytr.mean()),
        "rule": rule_score(test_df),
        "logreg": lr.predict_proba(test_df),
        "lightgbm": shipped.predict_proba(test_df),
    }
    labels: dict[str, str] = {"majority": "Majority (base rate for everyone)", "rule": "Hand-written rule (3 flags)",
              "logreg": "Logistic regression (splines, one-hot)", "lightgbm": f"LightGBM ({shipped_key}) - shipped"}
    is_prob = {"majority": True, "rule": False, "logreg": True, "lightgbm": True}

    skf = StratifiedKFold(cfg["cv_folds"], shuffle=True, random_state=cfg["seed"])
    rule_cv = [{"roc_auc": roc_auc_score(ytr[va], rule_score(train_df.iloc[va])),
                "pr_auc": average_precision_score(ytr[va], rule_score(train_df.iloc[va]))} for _, va in skf.split(train_df, ytr)]
    cv = {
        "majority": {"roc_auc": {"mean": 0.5, "std": 0.0}, "pr_auc": {"mean": float(ytr.mean()), "std": 0.0}},
        "rule": {m: {"mean": float(np.mean([r[m] for r in rule_cv])), "std": float(np.std([r[m] for r in rule_cv], ddof=1))}
                 for m in ("roc_auc", "pr_auc")},
        "logreg": {m: churn_json["cv"]["logreg/none"][m] for m in ("roc_auc", "pr_auc")},
        "lightgbm": {m: churn_json["cv"][shipped_key][m] for m in ("roc_auc", "pr_auc")},
    }
    ladder: dict[str, dict] = {k: {"label": labels[k], "cv": cv[k], "test": _block(y, s, is_prob[k])} for k, s in scores.items()}
    order = ["majority", "rule", "logreg", "lightgbm"]
    comparisons = {f"{b}_vs_{a}": _paired(y, scores[b], scores[a]) for a, b in zip(order, order[1:], strict=False)}
    if verbose:
        for k in order:
            t = ladder[k]["test"]["pr_auc"]
            print(f"  {labels[k]:45s} hold-out PR-AUC {t['value']:.4f} [{t['ci_low']:.4f}, {t['ci_high']:.4f}]", flush=True)

    # ---- seeds ----------------------------------------------------------------------------------------------
    seed_rows = []
    for s in SEEDS:
        m = fit_calibrated(shipped.kind, train_df, {**cfg, "seed": s}, shipped.calibrator.method)
        p = m.predict_proba(test_df)
        seed_rows.append({"seed": s, "roc_auc": roc_auc_score(y, p), "pr_auc": average_precision_score(y, p),
                          "brier": brier_score_loss(y, p)})
    seeds = {m: {"mean": float(np.mean([r[m] for r in seed_rows])), "std": float(np.std([r[m] for r in seed_rows], ddof=1)),
                 "values": [float(r[m]) for r in seed_rows]} for m in ("roc_auc", "pr_auc", "brier")}

    # ---- campaign with uncertainty -------------------------------------------------------------------------
    p = scores["lightgbm"]
    value = roi.customer_value(test_df, campaign)
    cost = roi.contact_cost(campaign)
    rng = np.random.default_rng(2026)
    reps = []
    for _ in range(1000):
        i = rng.integers(0, len(test_df), len(test_df))
        sub = test_df.iloc[i]
        sel = roi.plan(sub, p[i], campaign)["contact"].to_numpy()
        mine = roi.realised(sel, y[i].astype(bool), value[i], campaign)["net_benefit"]
        rnd = np.zeros(len(i), bool)
        rnd[rng.choice(len(i), int(sel.sum()), replace=False)] = True
        other = roi.realised(rnd, y[i].astype(bool), value[i], campaign)["net_benefit"]
        reps.append((mine, mine - other))
    reps_arr = np.array(reps)
    campaign_ci = {
        "net_benefit": {"value": churn_json["campaign"]["model: expected net value"]["net_benefit"],
                        "ci_low": float(np.percentile(reps_arr[:, 0], 2.5)), "ci_high": float(np.percentile(reps_arr[:, 0], 97.5))},
        "minus_random_same_size": {"value": float(np.median(reps_arr[:, 1])),
                                   "ci_low": float(np.percentile(reps_arr[:, 1], 2.5)),
                                   "ci_high": float(np.percentile(reps_arr[:, 1], 97.5))},
        "contact_cost_per_customer": cost,
        "note": "bootstrap over hold-out customers; the plan is re-made on every resample with the same budget",
    }

    # ---- ablation -------------------------------------------------------------------------------------------
    full = scores["lightgbm"]
    ablation = {}
    for name, cols in ABLATIONS.items():
        m = fit_calibrated(shipped.kind, train_df, {**cfg, "excluded_features": cfg["excluded_features"] + cols},
                           shipped.calibrator.method)
        q = m.predict_proba(test_df)
        ablation[name] = {"dropped": cols, "pr_auc": bootstrap_ci(average_precision_score, y, q, strata=y),
                          "delta_vs_full": _paired(y, q, full)}

    # ---- slices -----------------------------------------------------------------------------------------------
    contact = roi.plan(test_df, p, campaign)["contact"].to_numpy()
    age_band = pd.cut(test_df.Age, [0, 34, 44, 54, 200], labels=["18-34", "35-44", "45-54", "55+"]).astype(str)
    slice_cols = {"Geography": test_df.Geography, "Gender (not a model input)": test_df.Gender, "Age band": age_band,
                  "Tenure": np.where(test_df.Tenure <= 2, "0-2 years (newer)", "3+ years")}
    slices: dict[str, dict] = {}
    for name, col in slice_cols.items():
        col = np.asarray(col)
        slices[name] = {}
        for g in sorted(set(col)):
            m = col == g
            slices[name][str(g)] = {
                "n": int(m.sum()), "churn_rate": float(y[m].mean()), "mean_predicted": float(p[m].mean()),
                "roc_auc": bootstrap_ci(roc_auc_score, y[m], p[m], strata=y[m]) if 0 < y[m].sum() < m.sum() else None,
                "contact_rate": float(contact[m].mean()),
            }

    # ---- directional / invariance tests (CheckList for tabular) ---------------------------------------------
    inactive = test_df[test_df.IsActiveMember == 0]
    p0 = shipped.predict_proba(inactive)
    p1 = shipped.predict_proba(inactive.assign(IsActiveMember=1))
    one = test_df[test_df.NumOfProducts == 1]
    q0, q1 = shipped.predict_proba(one), shipped.predict_proba(one.assign(NumOfProducts=2))
    swapped = test_df.assign(Gender=np.where(test_df.Gender == "Male", "Female", "Male"))
    directional = {
        "inactive_to_active_lowers_risk": {"n": int(len(inactive)), "share": float((p1 < p0).mean()),
                                           "share_not_higher": float((p1 <= p0).mean()),
                                           "mean_change": float((p1 - p0).mean())},
        "one_to_two_products_lowers_risk": {"n": int(len(one)), "share": float((q1 < q0).mean()),
                                            "share_not_higher": float((q1 <= q0).mean()), "mean_change": float((q1 - q0).mean())},
        "gender_swap_no_change": {"n": int(len(test_df)),
                                  "max_abs_change": float(np.abs(shipped.predict_proba(swapped) - p).max())},
    }

    # ---- drift stand-in: no time column, so a geography shift --------------------------------------------------
    fr_es_train = train_df[train_df.Geography != "Germany"]
    m_shift = fit_calibrated(shipped.kind, fr_es_train, cfg, shipped.calibrator.method)
    seen, unseen = test_df[test_df.Geography != "Germany"], test_df[test_df.Geography == "Germany"]
    drift = {
        "setup": "model trained on France + Spain customers only; scored on hold-out France + Spain vs hold-out Germany",
        "in_distribution": _block(seen[TARGET].to_numpy(), m_shift.predict_proba(seen), True),
        "shifted_germany": _block(unseen[TARGET].to_numpy(), m_shift.predict_proba(unseen), True),
        "mean_predicted_vs_actual_germany": [float(m_shift.predict_proba(unseen).mean()), float(unseen[TARGET].mean())],
        "psi_france_spain_vs_germany": {c: psi(fr_es_train[c], unseen[c]) for c in ALL_FEATURES if c not in ("Geography",)},
        "psi_train_vs_holdout": {c: psi(train_df[c], test_df[c]) for c in ALL_FEATURES},
        "retraining_rule": "retrain and re-validate when any input's PSI against the training data exceeds 0.2, when the "
                           "mean predicted churn rate differs from the observed monthly rate by more than 5 points, or "
                           "every 6 months, whichever comes first",
    }

    out = {
        "ladder": ladder, "order": order, "comparisons": comparisons,
        "selection_test_oof": churn_json.get("selection_test"),
        "seeds": seeds, "seed_rows": seed_rows, "campaign_ci": campaign_ci, "ablation": ablation,
        "slices": slices, "directional": directional, "leakage": leakage_audit(cfg), "drift": drift,
        "shipped": shipped_key, "seconds": round(time.time() - t0, 1),
    }
    METRICS.mkdir(parents=True, exist_ok=True)
    (METRICS / "churn_experiments.json").write_text(json.dumps(out, indent=2, default=float), encoding="utf-8")
    log_run("churn-experiments", {"seeds": list(SEEDS), "shipped": shipped_key},
            {k: ladder[k]["test"]["pr_auc"]["value"] for k in order})
    return out
