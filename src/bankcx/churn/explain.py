"""SHAP explanations for the shipped LightGBM churn model (needs the `shap` package).

Writes a global importance table and two figures for the hold-out set. The per-customer reason
codes used by the API come from LightGBM's own TreeSHAP (`pred_contrib=True`), so the service does
not need `shap` at run time; this script also checks that both give the same numbers.
"""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from bankcx import config  # noqa: E402
from bankcx.churn.train import load_model, split  # noqa: E402
from bankcx.data import load_churn  # noqa: E402
from bankcx.paths import FIGURES, METRICS, ensure_dirs  # noqa: E402


def explain(verbose: bool = True) -> dict:
    import shap

    ensure_dirs()
    cfg = config.load("churn")
    model = load_model()
    if model.kind != "lightgbm":
        raise SystemExit("SHAP step expects the LightGBM model; the shipped model is " + model.kind)
    _, test_df = split(load_churn(), cfg)
    pre, clf = model.estimator.named_steps["pre"], model.estimator.named_steps["clf"]
    xt = pre.transform(test_df[model.input_features])

    explainer = shap.TreeExplainer(clf)
    sv = explainer(xt)
    values = sv.values if sv.values.ndim == 2 else sv.values[:, :, 1]

    # same numbers as the LightGBM built-in contributions used for reason codes?
    native = clf.booster_.predict(xt.to_numpy(dtype=float), pred_contrib=True)[:, :-1]
    max_diff = float(np.abs(native - values).max())

    grouped = model.contributions(test_df)
    importance = grouped.abs().mean().sort_values(ascending=False)
    direction = {
        f: float(np.corrcoef(pd.to_numeric(test_df[f], errors="coerce").fillna(0), grouped[f])[0, 1])
        if pd.api.types.is_numeric_dtype(test_df[f]) else None
        for f in importance.index
    }

    fig, ax = plt.subplots(figsize=(5.6, 3.8))
    imp = importance[::-1]
    ax.barh(imp.index, imp.values, color="#3b6ea8")
    ax.set(xlabel="Mean |SHAP| (log-odds), hold-out set", title="What drives the churn score")
    fig.tight_layout()
    fig.savefig(FIGURES / "churn_shap_importance.png", dpi=150)
    plt.close(fig)

    plt.figure()
    shap.plots.beeswarm(sv if sv.values.ndim == 2 else sv[:, :, 1], show=False, max_display=12)
    plt.gcf().set_size_inches(7, 4.6)
    plt.tight_layout()
    plt.savefig(FIGURES / "churn_shap_beeswarm.png", dpi=150)
    plt.close("all")

    out = {
        "mean_abs_shap": {k: float(v) for k, v in importance.items()},
        "corr_value_vs_shap": direction,
        "max_abs_diff_shap_vs_lightgbm_contrib": max_diff,
        "rows": int(len(test_df)),
    }
    (METRICS / "churn_shap.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    if verbose:
        print(importance.round(4).to_string())
        print(f"  max |shap - lightgbm contrib| = {max_diff:.2e}")
    return out
