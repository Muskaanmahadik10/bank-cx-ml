"""Train, compare and evaluate the churn models; write metrics, figures and the saved model."""

from __future__ import annotations

import json
import time

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.calibration import calibration_curve  # noqa: E402
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score  # noqa: E402
from sklearn.model_selection import StratifiedKFold, train_test_split  # noqa: E402

from bankcx import config  # noqa: E402
from bankcx.churn import roi  # noqa: E402
from bankcx.churn.model import CALIBRATION_METHODS, TARGET, ChurnModel, fit_calibrated, risk_band  # noqa: E402
from bankcx.data import load_churn  # noqa: E402
from bankcx.paths import FIGURES, METRICS, MODELS, ensure_dirs  # noqa: E402

MODEL_PATH = MODELS / "churn_model.joblib"
KINDS = ("logreg", "lightgbm")


def ece(y, p, bins: int = 10) -> float:
    """Expected calibration error with equal-width bins."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    idx = np.minimum((p * bins).astype(int), bins - 1)
    return float(sum(abs(y[idx == b].mean() - p[idx == b].mean()) * (idx == b).mean() for b in range(bins) if (idx == b).any()))


def scores(y, p) -> dict:
    return {
        "roc_auc": float(roc_auc_score(y, p)),
        "pr_auc": float(average_precision_score(y, p)),
        "brier": float(brier_score_loss(y, p)),
        "log_loss": float(log_loss(y, np.clip(p, 1e-6, 1 - 1e-6))),
        "ece": ece(y, p),
    }


def top_k_capture(y, p, share: float) -> dict:
    y, p = np.asarray(y), np.asarray(p)
    k = int(round(share * len(y)))
    top = np.argsort(-p, kind="stable")[:k]
    rate = y[top].mean()
    return {"share_contacted": share, "churn_rate_in_top": float(rate), "lift": float(rate / y.mean()),
            "share_of_churners_captured": float(y[top].sum() / y.sum())}


def split(df: pd.DataFrame, cfg: dict):
    return train_test_split(df, test_size=cfg["test_size"], stratify=df[TARGET], random_state=cfg["seed"])


def variants():
    return [(k, m) for k in KINDS for m in CALIBRATION_METHODS]


def cross_validate(train_df: pd.DataFrame, cfg: dict) -> dict:
    """Mean and std of every metric for each (model, calibration) pair over stratified folds."""
    skf = StratifiedKFold(cfg["cv_folds"], shuffle=True, random_state=cfg["seed"])
    res = {f"{k}/{m}": [] for k, m in variants()}
    for tr_idx, va_idx in skf.split(train_df, train_df[TARGET]):
        tr, va = train_df.iloc[tr_idx], train_df.iloc[va_idx]
        for kind, method in variants():
            res[f"{kind}/{method}"].append(scores(va[TARGET], fit_calibrated(kind, tr, cfg, method).predict_proba(va)))
    summary = {}
    for key, folds in res.items():
        f = pd.DataFrame(folds)
        summary[key] = {col: {"mean": float(f[col].mean()), "std": float(f[col].std())} for col in f.columns}
    return summary


def choose(cv: dict) -> tuple[str, str]:
    """Model family by CV PR-AUC (uncalibrated fits); then its calibration method by CV Brier score."""
    kind = max(KINDS, key=lambda k: cv[f"{k}/none"]["pr_auc"]["mean"])
    method = min(CALIBRATION_METHODS, key=lambda m: cv[f"{kind}/{m}"]["brier"]["mean"])
    return kind, method


def group_check(test_df: pd.DataFrame, p: np.ndarray, contact: np.ndarray, column: str) -> list[dict]:
    rows = []
    for g, sub in test_df.assign(_p=p, _c=contact).groupby(column):
        rows.append({
            "group": str(g), "n": int(len(sub)),
            "actual_churn_rate": float(sub[TARGET].mean()),
            "mean_predicted": float(sub["_p"].mean()),
            "roc_auc": float(roc_auc_score(sub[TARGET], sub["_p"])) if sub[TARGET].nunique() > 1 else float("nan"),
            "contact_rate": float(sub["_c"].mean()),
        })
    return rows


def plots(test_df, models: dict[str, ChurnModel], best: str, campaign: dict, p_best: np.ndarray) -> None:
    y = test_df[TARGET].to_numpy()
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    ax.plot([0, 1], [0, 1], ls=":", c="#888", lw=1)
    for key, m in models.items():
        fp, mp = calibration_curve(y, m.predict_proba(test_df), n_bins=10, strategy="quantile")
        ax.plot(mp, fp, marker="o", ms=3, lw=1.3, label=key + (" (shipped)" if key == best else ""))
    ax.set(xlabel="Predicted churn probability", ylabel="Observed churn rate", title="Reliability on the hold-out set")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES / "churn_reliability.png", dpi=150)
    plt.close(fig)

    budgets = np.arange(2000, 40001, 2000)
    sweep = roi.budget_sweep(test_df, p_best, y.astype(bool), campaign, budgets)
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for name, sub in sweep.groupby("strategy", sort=False):
        ax.plot(sub.budget, sub.net_benefit, lw=1.6, ls=":" if name.startswith("upper") else "-", label=name)
    ax.axhline(0, c="#888", lw=0.8)
    ax.axvline(campaign["budget"], c="#888", lw=0.8, ls="--")
    ax.set(xlabel=f"Campaign budget ({campaign['currency']})", ylabel=f"Realised net benefit ({campaign['currency']})",
           title=f"Hold-out set ({len(test_df):,} customers), save rate {campaign['save_rate']:.0%}")
    ax.legend(frameon=False, fontsize=7.5)
    fig.tight_layout()
    fig.savefig(FIGURES / "churn_campaign_budget.png", dpi=150)
    plt.close(fig)
    sweep.to_csv(METRICS / "churn_budget_sweep.csv", index=False)


def train(cfg: dict | None = None, campaign: dict | None = None, df: pd.DataFrame | None = None,
          model_path=MODEL_PATH, make_plots: bool = True, verbose: bool = True) -> dict:
    cfg = cfg or config.load("churn")
    campaign = campaign or config.load("retention_campaign")
    ensure_dirs()
    t0 = time.time()
    df = load_churn() if df is None else df
    train_df, test_df = split(df, cfg)

    cv = cross_validate(train_df, cfg)
    kind, method = choose(cv)
    best = f"{kind}/{method}"
    if verbose:
        for key, v in cv.items():
            print(f"  CV {key:20s} ROC-AUC {v['roc_auc']['mean']:.4f}  PR-AUC {v['pr_auc']['mean']:.4f}  "
                  f"Brier {v['brier']['mean']:.4f}  ECE {v['ece']['mean']:.4f}")
        print(f"  selected: {best}")

    models = {f"{k}/{m}": fit_calibrated(k, train_df, cfg, m) for k, m in variants()}
    y = test_df[TARGET].to_numpy()
    test = {key: scores(y, m.predict_proba(test_df)) for key, m in models.items()}
    p = models[best].predict_proba(test_df)
    planned = roi.plan(test_df, p, campaign)
    strategies = roi.compare_strategies(test_df, p, y.astype(bool), campaign, cfg["seed"])

    out = {
        "data": {"rows": int(len(df)), "churn_rate": float(df[TARGET].mean()), "train_rows": int(len(train_df)),
                 "test_rows": int(len(test_df)), "excluded_features": cfg["excluded_features"]},
        "cv": cv,
        "selected_model": best,
        "selection_rule": "model family by CV PR-AUC, then calibration method by CV Brier score",
        "test": test,
        "test_capture": [top_k_capture(y, p, s) for s in (0.10, 0.20)],
        "risk_bands": pd.Series(risk_band(p, cfg)).value_counts().reindex(["high", "medium", "low"]).fillna(0).astype(int).to_dict(),
        "campaign_assumptions": campaign,
        "campaign": strategies,
        "break_even_save_rate": roi.break_even_save_rate(test_df, p, y.astype(bool), campaign),
        "save_rate_sensitivity": [
            {"save_rate": sr, **{k: v["net_benefit"] for k, v in roi.compare_strategies(
                test_df, p, y.astype(bool), {**campaign, "save_rate": sr}, cfg["seed"]).items()}}
            for sr in (0.05, 0.10, 0.20, 0.30)
        ],
        "group_check": {col: group_check(test_df, p, planned["contact"].to_numpy(), col) for col in ("Gender", "Geography")},
        "train_seconds": round(time.time() - t0, 1),
    }
    METRICS.mkdir(parents=True, exist_ok=True)
    (METRICS / "churn.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    joblib.dump(models[best], model_path)
    if make_plots:
        plots(test_df, {k: v for k, v in models.items() if k.startswith(kind) or k.endswith("/none")}, best, campaign, p)
    if verbose:
        t = test[best]
        print(f"  hold-out {best}: ROC-AUC {t['roc_auc']:.4f}, PR-AUC {t['pr_auc']:.4f}, Brier {t['brier']:.4f}")
    return out


def load_model(path=MODEL_PATH) -> ChurnModel:
    return joblib.load(path)
