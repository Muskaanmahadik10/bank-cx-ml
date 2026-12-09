"""Build the results tables and figures from reports/metrics/*.json and write them into the docs.

`python -m bankcx report` rewrites the generated blocks: RESULTS in README.md, KEYFIGURES in
CLIENT_REPORT.md and CARDMETRICS in MODEL_CARD.md (between <!-- TAG:START --> and <!-- TAG:END -->).
`python -m bankcx report --check` fails if the committed docs differ from what the metrics produce.
"""

from __future__ import annotations

import json
import re
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from bankcx.paths import FIGURES, METRICS, REPORTS, ROOT  # noqa: E402
from bankcx.routing.queues import QUEUES, queue_for  # noqa: E402

ROUTERS = [("tfidf_linear_svc", "TF-IDF + LinearSVC"), ("distilbert", "DistilBERT fine-tuned (optional run)")]
VARIANT_NAMES = {"none": "no calibration", "sigmoid": "Platt (sigmoid)", "isotonic": "isotonic"}


def _load(name: str) -> dict | None:
    p = METRICS / f"{name}.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def pct(x: float, d: int = 1) -> str:
    return f"{100 * x:.{d}f} %"


def money(x: float, cur: str) -> str:
    sign = "-" if x < 0 else ""
    return f"{sign}{cur} {abs(x):,.0f}"


def routing_section(routers: dict) -> list[str]:
    lines = [
        "### 1. Query routing (Banking77 official test split, 3,080 queries, 77 intents)",
        "",
        "| Model | Macro-F1 | Accuracy | Accuracy at 7-queue level | Hand-off threshold | Routed automatically "
        "| Accuracy of automatic routes |",
        "|---|---|---|---|---|---|---|",
    ]
    for key, label in ROUTERS:
        r = routers.get(key)
        if not r:
            continue
        t, h = r["test"], r["handoff"]
        lines.append(
            f"| {label} | {t['macro_f1']:.3f} | {t['accuracy']:.3f} | {t['queue_accuracy']:.3f} | {h['threshold']:.3f} "
            f"| {pct(h['coverage'])} | {pct(h['automated_accuracy'])} |"
        )
    if "distilbert" in routers:
        d = routers["distilbert"]
        lines += ["", f"DistilBERT: one fine-tuning run of {len(d['history'])} epochs on a 4-core laptop CPU without a GPU took "
                      f"{d['train_seconds'] / 60:.0f} minutes (best epoch by validation macro-F1: {d['best_epoch']}). "
                      "The TF-IDF model, including its cross-validation, trains in a few minutes on the same machine."]
    base = routers.get("tfidf_linear_svc")
    if base:
        where = "out-of-fold for TF-IDF" + (", a 10 % validation slice for DistilBERT" if "distilbert" in routers else "")
        handed = base["handoff"]["accuracy_of_handed_off"]
        lines += [
            "",
            f"The hand-off threshold is the lowest confidence at which the automatically routed queries reach "
            f"{pct(base['oof']['target_automated_accuracy'], 0)} accuracy, chosen on training data only "
            f"({where}) and then applied to the test split. Queries below it go to a human."
            + ("" if handed != handed else  # NaN check: nothing was handed off
               f" For TF-IDF, the queries it hands off would have been right only {pct(handed, 0)} of the time."),
            "",
            "Most frequent confusions (TF-IDF, test split):",
            "",
            "| True intent | Predicted as | Count | Share of that intent |",
            "|---|---|---|---|",
        ]
        for c in base["top_confusions"][:6]:
            lines.append(f"| {c['true_intent']} | {c['predicted_intent']} | {c['count']} | {pct(c['share_of_true_class'], 0)} |")
        lines += ["", "Figures: `reports/figures/routing_coverage_accuracy.png`, `reports/figures/routing_queue_confusion.png`."]
    return lines


def churn_section(ch: dict, shap: dict | None) -> list[str]:
    cur = ch["campaign_assumptions"]["currency"]
    sel = ch["selected_model"]
    lines = [
        "",
        f"### 2. Churn prediction ({ch['data']['rows']:,} customers, churn rate {pct(ch['data']['churn_rate'])}; "
        f"{ch['data']['train_rows']:,} for 5-fold CV, {ch['data']['test_rows']:,} hold-out)",
        "",
        "| Model / calibration | CV ROC-AUC | CV PR-AUC | CV Brier | CV ECE | Hold-out ROC-AUC | Hold-out PR-AUC | Hold-out Brier |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for key, cv in ch["cv"].items():
        kind, method = key.split("/")
        t = ch["test"][key]
        star = " **(shipped)**" if key == sel else ""
        lines.append(
            f"| {kind} / {VARIANT_NAMES[method]}{star} | {cv['roc_auc']['mean']:.3f} ± {cv['roc_auc']['std']:.3f} "
            f"| {cv['pr_auc']['mean']:.3f} ± {cv['pr_auc']['std']:.3f} | {cv['brier']['mean']:.4f} | {cv['ece']['mean']:.4f} "
            f"| {t['roc_auc']:.3f} | {t['pr_auc']:.3f} | {t['brier']:.4f} |"
        )
    cap = {c["share_contacted"]: c for c in ch["test_capture"]}
    lines += [
        "",
        f"Selection rule: {ch['selection_rule']}. Gender is not a model input. "
        f"On the hold-out set, the 10 % of customers with the highest score contain "
        f"{pct(cap[0.1]['share_of_churners_captured'], 0)} of all leavers (lift {cap[0.1]['lift']:.1f}x); "
        f"the top 20 % contain {pct(cap[0.2]['share_of_churners_captured'], 0)}.",
    ]
    if shap:
        top = list(shap["mean_abs_shap"].items())[:5]
        lines += ["", "Largest drivers by mean |SHAP| (hold-out): " + ", ".join(f"{k} ({v:.2f})" for k, v in top) + "."]

    a = ch["campaign_assumptions"]
    lines += [
        "",
        f"### 3. Retention campaign on the hold-out set (budget {money(a['budget'], cur)}, placeholder assumptions)",
        "",
        f"Assumptions (all editable in `configs/retention_campaign.toml`): contact {money(a['contact_cost'], cur)}, "
        f"offer {money(a['offer_cost'], cur)} accepted by {pct(a['offer_acceptance_rate'], 0)}, save rate {pct(a['save_rate'], 0)}, "
        f"customer value over {a['horizon_years']} years = {money(a['base_annual_margin'], cur)} + {pct(a['balance_margin_rate'])} of balance "
        f"+ {money(a['product_margin'], cur)} per product, per year.",
        "",
        "| Who gets contacted | Contacted | Leavers reached | Cost | Net benefit | ROI |",
        "|---|---|---|---|---|---|",
    ]
    for name, r in ch["campaign"].items():
        lines.append(
            f"| {name} | {r['contacted']:.0f} | {r['churners_reached']:.0f} | {money(r['cost'], cur)} "
            f"| {money(r['net_benefit'], cur)} | {r['roi']:.2f} |"
        )
    lines += [
        "",
        f"Break-even save rate for the model's plan: {pct(ch['break_even_save_rate'], 0)}. "
        "Net benefit as the save rate changes (same budget):",
        "",
        "| Save rate | Model plan | Random contact |",
        "|---|---|---|",
    ]
    for s in ch["save_rate_sensitivity"]:
        lines.append(f"| {pct(s['save_rate'], 0)} | {money(s['model: expected net value'], cur)} "
                     f"| {money(s['random contact (mean of 200 draws)'], cur)} |")
    lines += ["", "Figures: `reports/figures/churn_reliability.png`, `reports/figures/churn_campaign_budget.png`, "
                  "`reports/figures/churn_shap_importance.png`, `reports/figures/churn_shap_beeswarm.png`."]
    return lines


def key_figures(routers: dict, ch: dict | None) -> list[str]:
    lines = []
    base = routers.get("tfidf_linear_svc")
    if base:
        h = base["handoff"]
        lines += [
            f"- **Message routing:** on {base['test']['n']:,} test messages from a public banking dataset the system could "
            f"sort **{pct(h['coverage'], 0)}** of them on its own, and **{pct(h['automated_accuracy'], 0)}** of those went to "
            f"the right request type. The remaining **{pct(h['handoff_share'], 0)}** - the ones it is unsure about - go to a person.",
            f"- At the level of the 7 service teams, **{pct(base['test']['queue_accuracy'], 0)}** of all messages reach the right team.",
        ]
    if ch:
        cur = ch["campaign_assumptions"]["currency"]
        cap = {c["share_contacted"]: c for c in ch["test_capture"]}
        m = ch["campaign"]["model: expected net value"]
        rnd = ch["campaign"]["random contact (mean of 200 draws)"]
        lines += [
            f"- **Customers at risk of leaving:** if you call the **10 %** of customers the model ranks highest, you reach "
            f"**{pct(cap[0.1]['share_of_churners_captured'], 0)}** of the people who actually left "
            f"(calling 10 % at random reaches about 10 %).",
            f"- **Campaign value (example numbers):** with a {money(ch['campaign_assumptions']['budget'], cur)} budget on "
            f"{ch['data']['test_rows']:,} test customers, the model's call list comes out at about "
            f"**{money(m['net_benefit'], cur)}** of customer value kept, after costs; calling the same number of customers "
            f"at random comes out at **{money(rnd['net_benefit'], cur)}**. This depends on the assumed share of would-be leavers that a call keeps "
            f"({pct(ch['campaign_assumptions']['save_rate'], 0)}); the plan stops paying off below about "
            f"**{pct(ch['break_even_save_rate'], 0)}**.",
        ]
    return lines


def card_section(routers: dict, ch: dict | None) -> list[str]:
    lines = []
    base = routers.get("tfidf_linear_svc")
    if base:
        lines += ["Weakest intents for the TF-IDF router (test split, F1):", "",
                  "| Intent | Precision | Recall | F1 | Test queries |", "|---|---|---|---|---|"]
        for w in base["worst_intents"][:6]:
            lines.append(f"| {w['intent']} | {w['precision']:.2f} | {w['recall']:.2f} | {w['f1']:.2f} | {w['support']} |")
    if ch:
        lines += ["", f"Churn model ({ch['selected_model']}) by group on the hold-out set. Contact rate = share of the group "
                      "selected by the campaign plan at the configured budget.", "",
                  "| Attribute | Group | Customers | Actual churn rate | Mean predicted | ROC-AUC | Contact rate |",
                  "|---|---|---|---|---|---|---|"]
        for attr, rows in ch["group_check"].items():
            for r in rows:
                lines.append(f"| {attr}{' (not a model input)' if attr in ch['data']['excluded_features'] else ''} | {r['group']} "
                             f"| {r['n']:,} | {pct(r['actual_churn_rate'])} | {pct(r['mean_predicted'])} | {r['roc_auc']:.3f} "
                             f"| {pct(r['contact_rate'])} |")
    return lines


def figures(routers: dict) -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(5.6, 4.0))
    for key, label in ROUTERS:
        r = routers.get(key)
        if not r:
            continue
        c = pd.DataFrame(r["coverage_curve"])
        ax.plot(c.coverage, c.accuracy, lw=1.6, label=label)
        h = r["handoff"]
        ax.scatter([h["coverage"]], [h["automated_accuracy"]], s=22, zorder=3)
    ax.set(xlabel="Share of queries routed automatically (coverage)", ylabel="Accuracy on those queries",
           title="Coverage vs accuracy (test split); dots = chosen thresholds")
    ax.grid(alpha=0.3)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES / "routing_coverage_accuracy.png", dpi=150)
    plt.close(fig)

    pred_file = REPORTS / "predictions" / "routing_tfidf_linear_svc_test.csv"
    if pred_file.exists():
        p = pd.read_csv(pred_file)
        qs = list(QUEUES)
        m = pd.crosstab(p.intent.map(queue_for), p.predicted.map(queue_for), normalize="index").reindex(index=qs, columns=qs).fillna(0)
        fig, ax = plt.subplots(figsize=(6.4, 5.2))
        ax.imshow(m.values, cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks(range(len(qs)), qs, rotation=40, ha="right", fontsize=8)
        ax.set_yticks(range(len(qs)), qs, fontsize=8)
        for i in range(len(qs)):
            for j in range(len(qs)):
                v = m.values[i, j]
                if v >= 0.005:
                    ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7, color="white" if v > 0.5 else "black")
        ax.set(xlabel="Predicted queue", ylabel="True queue", title="TF-IDF router, queue-level confusion (row-normalised)")
        fig.tight_layout()
        fig.savefig(FIGURES / "routing_queue_confusion.png", dpi=150)
        plt.close(fig)


def build() -> tuple[str, str, str]:
    routers = {k: v for k, _ in ROUTERS if (v := _load(f"routing_{k}"))}
    ch, shap = _load("churn"), _load("churn_shap")
    results = routing_section(routers) + (churn_section(ch, shap) if ch else [])
    return "\n".join(results), "\n".join(key_figures(routers, ch)), "\n".join(card_section(routers, ch))


def _replace(text: str, tag: str, body: str) -> str:
    pat = re.compile(rf"(<!-- {tag}:START -->\n).*?(<!-- {tag}:END -->)", re.S)
    if not pat.search(text):
        raise SystemExit(f"marker {tag} not found")
    return pat.sub(lambda m: m.group(1) + body + "\n" + m.group(2), text)


def main(check: bool = False) -> int:
    results, keyfig, card = build()
    targets = [(ROOT / "README.md", "RESULTS", results), (ROOT / "CLIENT_REPORT.md", "KEYFIGURES", keyfig),
               (ROOT / "MODEL_CARD.md", "CARDMETRICS", card)]
    stale = []
    for path, tag, body in targets:
        old = path.read_text(encoding="utf-8")
        new = _replace(old, tag, body)
        if check:
            if new != old:
                stale.append(path.name)
        else:
            path.write_text(new, encoding="utf-8")
    if check:
        if stale:
            print("out of date (run `python -m bankcx report`):", ", ".join(stale))
            return 1
        print("docs match the metrics")
        return 0
    routers = {k: v for k, _ in ROUTERS if (v := _load(f"routing_{k}"))}
    figures(routers)
    (REPORTS / "RESULTS.md").write_text("# Results (generated)\n\n" + results + "\n", encoding="utf-8")
    print("wrote README.md, CLIENT_REPORT.md, MODEL_CARD.md, reports/RESULTS.md and figures")
    return 0


if __name__ == "__main__":
    sys.exit(main("--check" in sys.argv))
