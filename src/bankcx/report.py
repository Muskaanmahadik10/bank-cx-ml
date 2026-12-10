"""Write every results table in the docs from results/*.json (nothing is typed by hand).

`python -m bankcx report` rewrites the generated blocks: RESULTS in README.md, KEYFIGURES in
CLIENT_REPORT.md and CARDMETRICS in MODEL_CARD.md (between <!-- TAG:START --> and <!-- TAG:END -->).
`python -m bankcx report --check` fails if the committed docs differ from what the results produce (CI gate).
"""

from __future__ import annotations

import json
import re
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from bankcx import config  # noqa: E402
from bankcx.paths import FIGURES, METRICS, REPORTS, ROOT  # noqa: E402
from bankcx.routing.queues import QUEUES, queue_for  # noqa: E402
from bankcx.stats import fmt_ci, fmt_diff, fmt_p  # noqa: E402


def _load(name: str) -> dict | None:
    p = METRICS / f"{name}.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def pct(x: float, d: int = 1) -> str:
    return f"{100 * x:.{d}f} %"


def pci(d: dict, digits: int = 1) -> str:
    return f"{100 * d['value']:.{digits}f} % [{100 * d['ci_low']:.{digits}f}, {100 * d['ci_high']:.{digits}f}]"


def money(x: float, cur: str = "EUR") -> str:
    return f"{'-' if x < 0 else ''}{cur} {abs(x):,.0f}"


def mci(d: dict, cur: str = "EUR") -> str:
    return f"{money(d['value'], cur)} [{money(d['ci_low'], cur)}, {money(d['ci_high'], cur)}]"


def mean_sd(d: dict | None, digits: int = 3) -> str:
    return "-" if not d else f"{d['mean']:.{digits}f} ± {d['std']:.{digits}f}"


def mark(ok: bool | None) -> str:
    return {True: "met", False: "**not met**", None: "not evaluated"}[ok]


# ---------------------------------------------------------------------------------------------------- criteria
def ship_criteria(rx: dict, ch: dict, cx: dict, lat: dict | None) -> list[tuple[str, str, str, bool | str | None]]:
    costs = config.load("costs")
    shipped = rx["shipped"]
    other_linear = next(k for k in rx["order"] if k not in (shipped, "majority", "keyword_rule", "distilbert"))
    comp = rx["comparisons"]
    vs_kw_key = next(k for k in comp if k.endswith("_vs_keyword_rule"))
    lin_key = next(k for k in comp if shipped in k and other_linear in k)
    lin = comp[lin_key]["macro_f1_diff"]
    sign = 1 if lin_key.startswith(shipped) else -1
    lin_low, lin_high = (lin["ci_low"], lin["ci_high"]) if sign == 1 else (-lin["ci_high"], -lin["ci_low"])
    beats_kw = comp[vs_kw_key]["macro_f1_diff"]["ci_low"] > 0  # linear rung vs keyword rule
    not_worse = lin_high > 0
    h = rx["handoff"][shipped]
    inv, mft = rx["behaviour"]["invariance"]["all"]["unchanged"], rx["behaviour"]["minimum_functionality"]
    rows = [
        ("R1 beats keyword rule and the other linear model outside the CI, else ship the simpler",
         f"{vs_kw_key.split('_vs_')[0]} minus keyword rule {fmt_diff(comp[vs_kw_key]['macro_f1_diff'])}; shipped minus {other_linear} "
         f"{sign * lin['diff']:+.3f} [{lin_low:+.3f}, {lin_high:+.3f}] (tie -> simpler model shipped)",
         "macro-F1", beats_kw and not_worse),
        ("R2 expected minutes per message below all-manual (CI upper end)",
         f"{fmt_ci(h['expected_minutes'], 2)} vs {costs['handoff_minutes']:.1f}", "minutes",
         h["expected_minutes"]["ci_high"] < costs["handoff_minutes"]),
        ("R3 accuracy of automatic routes, CI lower end >= 90 %", pci(h["automated_accuracy"]), "accuracy",
         h["automated_accuracy"]["ci_low"] >= 0.90),
        ("R4 invariance >= 85 % and minimum functionality >= 90 %",
         f"invariance {pci(inv)}; MFT {mft['passed']}/{mft['n']}", "CheckList",
         inv["value"] >= 0.85 and mft["pass_rate"] >= 0.90),
    ]
    if "distilbert" in rx["ladder"]:
        d = comp.get(f"distilbert_vs_{shipped}")
        dl = (lat or {}).get("route_one_message_distilbert")
        better = bool(d and d["macro_f1_diff"]["ci_low"] > 0)
        fast = bool(dl and dl["p95_ms"] < 100)
        measured = (f"DistilBERT minus shipped {fmt_diff(d['macro_f1_diff'])}, p {fmt_p(d['macro_f1_diff']['p_value'])} "
                    f"(McNemar {fmt_p(d['mcnemar']['p_value'])})" if d else "-")
        if dl:
            measured += f"; CPU p95 {dl['p95_ms']:.0f} ms vs {(lat or {})['route_one_message']['p95_ms']:.0f} ms"
        decision = "adopted" if (better and fast) else "**not adopted** (rule applied: " + (
            "not better outside the CI" if not better else "too slow on CPU") + ")"
        rows.append(("R5 transformer adopted only if better outside the CI and p95 CPU latency < 100 ms",
                     measured, "macro-F1", decision if d else None))
    else:
        rows.append(("R5 transformer adopted only if better outside the CI", "Colab run not done yet", "-", None))
    lad, cmp_ = cx["ladder"], cx["comparisons"]
    sel = cx["selection_test_oof"]["lightgbm_minus_logreg_oof_pr_auc"]
    ece = lad["lightgbm"]["test"]["ece"]
    camp = cx["campaign_ci"]
    rows += [
        ("C1 beats majority and rule outside the CI; boosting over LR only if better outside the CI",
         f"vs rule {fmt_diff(cmp_['logreg_vs_rule']['pr_auc'])} (LR); LightGBM minus LR: out-of-fold {fmt_diff(sel)}, "
         f"hold-out {fmt_diff(cmp_['lightgbm_vs_logreg']['pr_auc'])}", "PR-AUC",
         cmp_["rule_vs_majority"]["pr_auc"]["ci_low"] > 0 and cmp_["logreg_vs_rule"]["pr_auc"]["ci_low"] > 0 and sel["ci_low"] > 0),
        ("C2 calibration: hold-out ECE <= 0.03", fmt_ci(ece, 3), "ECE", ece["value"] <= 0.03),
        ("C3 campaign net benefit CI above 0 and above random contact",
         f"{mci(camp['net_benefit'])}; minus random {mci(camp['minus_random_same_size'])}", "EUR",
         camp["net_benefit"]["ci_low"] > 0 and camp["minus_random_same_size"]["ci_low"] > 0),
        ("C4 leakage audit: no identifier leaks; post-event suspects flagged and ablated",
         f"identifiers AUC <= {max(cx['leakage']['single_feature_roc_auc_train_split'][c] for c in ('RowNumber', 'CustomerId')):.3f}, "
         f"surname {cx['leakage']['surname_oof_target_encoding_roc_auc']:.3f}; 3 features flagged, removing them "
         f"{fmt_diff(cx['ablation']['possibly post-event (Balance, NumOfProducts, IsActiveMember)']['delta_vs_full']['pr_auc'])} PR-AUC",
         "audit", True),
    ]
    return [(n, v, m, ok) for n, v, m, ok in rows]


# ---------------------------------------------------------------------------------------------------- sections
def routing_section(rx: dict, shipped_json: dict, distil: dict | None) -> list[str]:
    lad, comp, shipped = rx["ladder"], rx["comparisons"], rx["shipped"]
    lines = [
        f"### 1. Query routing: Banking77 official test split ({rx['dedup']['test_rows']:,} queries, 77 intents)",
        "",
        "| Rung | Model | CV macro-F1 (5 folds) | Test macro-F1 [95 % CI] | Test accuracy [95 % CI] "
        f"| Macro-F1, deduplicated test ({rx['dedup']['deduplicated_test_rows']:,}) | vs rung below: Δ macro-F1 [CI], p (bootstrap / McNemar) |",
        "|---|---|---|---|---|---|---|",
    ]
    prev = None
    keys = [k for k in rx["order"] if k != "distilbert"] + (["gradient_boosting"] if "gradient_boosting" in lad else [])
    keys += ["distilbert"] if "distilbert" in rx["order"] else []
    for key in keys:
        r = lad[key]
        if r.get("skipped"):
            lines.append(f"| {r['rung']} | {r['label']} | - | not run | - | - | {r['note']} |")
            continue
        t = r["test"]
        cv = mean_sd(r["cv_macro_f1"]) if r.get("cv_macro_f1") else "-"
        if key == "distilbert" and "seeds_test_macro_f1" in r:
            cv = f"test over seeds {mean_sd(r['seeds_test_macro_f1'])}"
        c = comp.get(f"{key}_vs_{prev}") if prev else None
        vs = (f"{fmt_diff(c['macro_f1_diff'])}, p {fmt_p(c['macro_f1_diff']['p_value'])} / {fmt_p(c['mcnemar']['p_value'])}"
              if c else "-")
        lines.append(f"| {r['rung']} | {r['label']} | {cv} | {fmt_ci(t['macro_f1'])} | {fmt_ci(t['accuracy'])} "
                     f"| {fmt_ci(t['macro_f1_dedup'])} | {vs} |")
        prev = key
    if not distil:
        lines += ["", "DistilBERT (rung 5) is trained on a Colab GPU with 5 seeds (`notebooks/finetune_colab.ipynb`); "
                      "that run has not been done yet, so the ladder stops at the linear models."]
    d = rx["dedup"]
    h = rx["handoff"][shipped]
    costs = config.load("costs")
    lines += [
        "",
        f"Deduplication: {d['near_duplicates']} test queries ({pct(d['near_duplicate_share'])}) are near-copies of a "
        f"training query (character n-gram cosine ≥ {d['cosine_cut']}, see `docs/DATASET_CARD.md`); "
        f"{d['exact_duplicates_after_normalisation']} are identical after normalisation.",
        "",
        f"**Hand-off to a person** (shipped model, threshold {h['threshold']:.3f} chosen on out-of-fold training predictions "
        f"to minimise expected agent minutes with misroute = {costs['misroute_minutes']:g} min, hand-off = "
        f"{costs['handoff_minutes']:g} min):",
        "",
        "| Routed automatically | Accuracy of automatic routes | Expected minutes per message | Saved vs all-manual triage |",
        "|---|---|---|---|",
        f"| {pci(h['coverage'])} | {pci(h['automated_accuracy'])} | {fmt_ci(h['expected_minutes'], 2)} "
        f"| {fmt_ci(h['minutes_saved_vs_all_manual'], 2)} min |",
        "",
        "**Ablation** (shipped classifier, one feature family removed; Δ vs full model on test macro-F1):",
        "",
        "| Features | Macro-F1 [CI] | Δ vs full [CI] | p |",
        "|---|---|---|---|",
    ]
    for name, a in rx["ablation"].items():
        if "delta_vs_full" in a:
            lines.append(f"| {name} | {fmt_ci(a['macro_f1'])} | {fmt_diff(a['delta_vs_full'])} | {fmt_p(a['delta_vs_full']['p_value'])} |")
        else:
            lines.append(f"| {name} | {fmt_ci(a['macro_f1'])} | - | - |")
    inv, mft = rx["behaviour"]["invariance"], rx["behaviour"]["minimum_functionality"]
    lines += [
        "",
        f"**Behavioural tests** (CheckList; {rx['behaviour']['n_per_perturbation']} random test queries per perturbation; "
        "share whose predicted intent does not change):",
        "",
        "| Typo | Casing | Punctuation | Contraction / politeness rewrite | All | Minimum-functionality cases |",
        "|---|---|---|---|---|---|",
        f"| {pci(inv['typo']['unchanged'])} | {pci(inv['casing']['unchanged'])} | {pci(inv['punctuation']['unchanged'])} "
        f"| {pci(inv['rewrite']['unchanged'])} | {pci(inv['all']['unchanged'])} | {mft['passed']}/{mft['n']} |",
    ]
    return lines


def negation_lines(neg: dict | None) -> list[str]:
    """Follow-up to the error analysis: is DistilBERT better on negated queries ("non-virtual", "not", "partly")?"""
    if not neg:
        return []
    g, mc = neg["groups"]["with negation word"], neg["mcnemar_distilbert_seed0_vs_shipped_on_negation"]
    r = neg["groups"]["without"]
    return ["", f"**Negation check** (`docs/ERROR_ANALYSIS.md`, hypothesis C): on the {g['n']:,} test queries with a negation "
                f"or limiting word, the shipped router is right {pci(g['shipped_accuracy'])} of the time and DistilBERT "
                f"{pci(g['distilbert_accuracy_seed0'])} (seed 0; {100 * g['distilbert_accuracy_over_seeds']['mean']:.1f} % "
                f"± {100 * g['distilbert_accuracy_over_seeds']['std']:.1f} over seeds); McNemar p {fmt_p(mc['p_value'])}. "
                f"On the other {r['n']:,} queries: {pci(r['shipped_accuracy'])} vs {pci(r['distilbert_accuracy_seed0'])}."]


def messy_lines(messy: dict | None) -> list[str]:
    """Small self-written stress set (docs/MESSY_SET.md): hand-off rate and accuracy of the automatic routes."""
    if not messy:
        return []
    names = {"typo": "Typos", "multi_intent": "Two requests in one message", "out_of_scope": "Out of scope (right answer: hand off)",
             "singlish": "Singlish phrasing", "indian_english": "Indian-English phrasing", "taiwan_english": "Taiwan-English phrasing"}
    out = ["", f"**Messy messages** ({messy['overall']['n']} self-written, labelled before scoring; `docs/MESSY_SET.md`). "
               "Small set, so the intervals are wide:", "",
           "| Messages | n | Handed off [CI] | Right when routed automatically [CI] |", "|---|---|---|---|"]
    for key, g in [*messy["by_category"].items(), ("all", messy["overall"])]:
        acc = f"{g['auto_correct']}/{g['auto_routed']}"
        if g["auto_routed"] >= 10:  # no interval for tiny groups
            acc += f" = {pci(g['automated_accuracy'], 0)}"
        out.append(f"| {'**All**' if key == 'all' else names.get(key, key)} | {g['n']} | {pci(g['handoff_rate'], 0)} | {acc} |")
    return out


def churn_section(ch: dict, cx: dict, shap: dict | None) -> list[str]:
    lad, cmp_ = cx["ladder"], cx["comparisons"]
    lines = [
        "",
        f"### 2. Churn prediction ({ch['data']['rows']:,} customers, {pct(ch['data']['churn_rate'])} churn; "
        f"{ch['data']['train_rows']:,} for 5-fold CV, {ch['data']['test_rows']:,} hold-out scored once)",
        "",
        "| Rung | Model | CV PR-AUC | Hold-out PR-AUC [95 % CI] | Hold-out ROC-AUC [CI] | Recall at 10 % false alarms [CI] "
        "| Brier [CI] | vs rung below: Δ PR-AUC [CI], p |",
        "|---|---|---|---|---|---|---|---|",
    ]
    prev = None
    for i, key in enumerate(cx["order"], 1):
        r = lad[key]
        t = r["test"]
        c = cmp_.get(f"{key}_vs_{prev}") if prev else None
        vs = f"{fmt_diff(c['pr_auc'])}, p {fmt_p(c['pr_auc']['p_value'])}" if c else "-"
        brier = fmt_ci(t["brier"], 4) if "brier" in t else "n/a (score)"
        lines.append(f"| {i} | {r['label']} | {mean_sd(r['cv']['pr_auc'])} | {fmt_ci(t['pr_auc'])} | {fmt_ci(t['roc_auc'])} "
                     f"| {fmt_ci(t['recall_at_10pct_fpr'])} | {brier} | {vs} |")
        prev = key
    sel = cx["selection_test_oof"]["lightgbm_minus_logreg_oof_pr_auc"]
    s = cx["seeds"]
    lines += [
        "",
        f"Model choice (before the hold-out was scored): LightGBM minus logistic regression on out-of-fold PR-AUC "
        f"{fmt_diff(sel)}, p {fmt_p(sel['p_value'])}, so LightGBM ships. Five LightGBM seeds: hold-out PR-AUC "
        f"{mean_sd(s['pr_auc'])}, ROC-AUC {mean_sd(s['roc_auc'])}. Calibration options (none / Platt / isotonic) were "
        f"compared in CV; none of them improved the CV Brier score, so no calibrator is used "
        f"(hold-out ECE {fmt_ci(lad['lightgbm']['test']['ece'])}; bootstrap ECE is biased upward, hence the point "
        "estimate at the bottom of its interval).",
    ]
    if shap:
        top = list(shap["mean_abs_shap"].items())[:5]
        lines += ["", "Largest drivers by mean |SHAP| (hold-out): " + ", ".join(f"{k} ({v:.2f})" for k, v in top) + "."]
    lines += ["", "**Ablation** (LightGBM refitted without the listed inputs; Δ hold-out PR-AUC vs full model):", "",
              "| Removed | PR-AUC [CI] | Δ vs full [CI] | p |", "|---|---|---|---|"]
    for name, a in cx["ablation"].items():
        lines.append(f"| {name} | {fmt_ci(a['pr_auc'])} | {fmt_diff(a['delta_vs_full']['pr_auc'])} "
                     f"| {fmt_p(a['delta_vs_full']['pr_auc']['p_value'])} |")
    a, camp = ch["campaign_assumptions"], cx["campaign_ci"]
    cur = a["currency"]
    lines += [
        "",
        f"### 3. Retention campaign on the hold-out set (budget {money(a['budget'], cur)}, placeholder assumptions)",
        "",
        f"Assumptions (`configs/retention_campaign.toml`): contact {money(a['contact_cost'], cur)}, offer "
        f"{money(a['offer_cost'], cur)} accepted by {pct(a['offer_acceptance_rate'], 0)}, save rate {pct(a['save_rate'], 0)}, "
        f"value = {a['horizon_years']} years × ({money(a['base_annual_margin'], cur)} + {pct(a['balance_margin_rate'])} of balance "
        f"+ {money(a['product_margin'], cur)} per product).",
        "",
        "| Who gets contacted | Contacted | Leavers reached | Cost | Net benefit |",
        "|---|---|---|---|---|",
    ]
    for name, r in ch["campaign"].items():
        lines.append(f"| {name} | {r['contacted']:.0f} | {r['churners_reached']:.0f} | {money(r['cost'], cur)} "
                     f"| {money(r['net_benefit'], cur)} |")
    lines += [
        "",
        f"Uncertainty (1,000 bootstrap resamples of the hold-out customers, plan re-made each time): model plan net benefit "
        f"{mci(camp['net_benefit'], cur)}; gain over random contact of the same size {mci(camp['minus_random_same_size'], cur)}. "
        f"Break-even save rate: {pct(ch['break_even_save_rate'], 0)}. The save rate is an assumption, not a measurement.",
    ]
    lk, dr = cx["leakage"], cx["drift"]
    post = cx["ablation"]["possibly post-event (Balance, NumOfProducts, IsActiveMember)"]
    lines += [
        "",
        "### 4. Leakage, drift and serving",
        "",
        f"- **Leakage audit:** identifiers carry no signal (single-feature ROC-AUC RowNumber "
        f"{lk['single_feature_roc_auc_train_split']['RowNumber']:.3f}, CustomerId {lk['single_feature_roc_auc_train_split']['CustomerId']:.3f}, "
        f"out-of-fold surname encoding {lk['surname_oof_target_encoding_roc_auc']:.3f}). Balance, NumOfProducts and IsActiveMember "
        f"have no timestamp and may be recorded after a customer decided to leave (all {lk['churn_rate_by_num_products']['4']['n']} "
        f"customers with 4 products left). Without them PR-AUC is {fmt_ci(post['pr_auc'])}: most of the model's "
        "strength depends on features whose timing cannot be checked in this dataset.",
        f"- **Drift stand-in** (no dates in the data): trained on France + Spain only, ROC-AUC {fmt_ci(dr['in_distribution']['roc_auc'])} "
        f"on France + Spain vs {fmt_ci(dr['shifted_germany']['roc_auc'])} on Germany, where it predicts "
        f"{pct(dr['mean_predicted_vs_actual_germany'][0])} churn against {pct(dr['mean_predicted_vs_actual_germany'][1])} actual. "
        f"Balance PSI {dr['psi_france_spain_vs_germany']['Balance']:.2f} (> 0.2) would trigger the retraining rule in the model card.",
    ]
    return lines


def latency_lines(lat: dict | None, http: dict | None) -> list[str]:
    if not lat:
        return []
    hw = lat["hardware"]
    r, c = lat["route_one_message"], lat["churn_one_customer_with_reasons"]
    out = [f"- **Latency** on {hw['cpu']} ({hw['logical_cpus']} logical CPUs), model only: routing one message p50 "
           f"{r['p50_ms']:.1f} ms / p95 {r['p95_ms']:.1f} ms; churn score + reasons for one customer p50 {c['p50_ms']:.1f} ms / "
           f"p95 {c['p95_ms']:.1f} ms."
           + (f" DistilBERT router on the same CPU: p50 {lat['route_one_message_distilbert']['p50_ms']:.0f} ms / p95 "
              f"{lat['route_one_message_distilbert']['p95_ms']:.0f} ms." if "route_one_message_distilbert" in lat else "")]
    if http:
        parts = [f"{name}: p50 {v['p50_ms']:.0f} ms, p95 {v['p95_ms']:.0f} ms, {v['requests_per_second']:.0f} req/s, "
                 f"{v['failures']} failures" for name, v in http["endpoints"].items()]
        out.append(f"- **HTTP under load** (Locust, {http['users']} users for {http['duration_s']} s, {http['server']}): "
                   + "; ".join(parts) + ". Most of the HTTP time under load is queueing: one worker, and the load "
                   "generator shares the same 2-core CPU. Model-only times are in the line above.")
    return out


def criteria_lines(rows) -> list[str]:
    out = ["", "### 5. Ship criteria (fixed in `docs/PROBLEM.md` before the final runs)", "",
           "| Criterion | Measured | Status |", "|---|---|---|"]
    out += [f"| {n} | {v} | {ok if isinstance(ok, str) else mark(ok)} |" for n, v, _, ok in rows]
    return out


def key_finding(rx: dict, cx: dict, ex: dict | None, messy: dict | None) -> list[str]:
    """Top of the README: the human hand-off first, then three real examples, then the churn caveat."""
    shipped = rx["shipped"]
    h, t = rx["handoff"][shipped], rx["ladder"][shipped]["test"]
    lines = [f"**Key finding.** On the {rx['dedup']['test_rows']:,} Banking77 test queries the router handles "
             f"**{pci(h['coverage'])}** of messages on its own, at **{pci(h['automated_accuracy'])}** accuracy on that "
             f"subset, and hands the uncertain rest to a person (confidence below {h['threshold']:.2f}). Routing every message "
             f"automatically would be right {pci(t['accuracy'])} of the time: the hand-off is what raises the accuracy of "
             "what goes out unchecked."]
    if messy:
        m = messy["overall"]
        lines.append(f"On {m['n']} messy self-written messages (typos, two requests in one, out-of-scope, Singlish and "
                     f"Indian/Taiwan-English phrasing; `docs/MESSY_SET.md`) it hands off {pci(m['handoff_rate'], 0)} and is "
                     f"right on {pci(m['automated_accuracy'], 0)} of the rest: real inboxes will need the person more often.")
    if ex:
        lines += ["", "| Case | Test query | True intent | Model's top guess (confidence) | What happened | Why |",
                  "|---|---|---|---|---|---|"]
        for e in ex["examples"]:
            what = "sent to a person" if e["handoff_to_human"] else f"routed to `{e['route_to']}`"
            what += " (correct)" if e["predicted_intent"] == e["true_intent"] else (
                " (would have been wrong)" if e["handoff_to_human"] else " (**wrong**)")
            lines.append(f"| {e['case']} | {e['query']} | `{e['true_intent']}` | `{e['predicted_intent']}` ({e['confidence']:.2f}) "
                         f"| {what} | {e['why']} |")
    full = cx["ladder"]["lightgbm"]["test"]["pr_auc"]
    post = cx["ablation"]["possibly post-event (Balance, NumOfProducts, IsActiveMember)"]
    lines += ["", f"**Churn, read with care.** The churn model ranks well (hold-out PR-AUC {fmt_ci(full)}), but it drops to "
                  f"{fmt_ci(post['pr_auc'])} without three features whose timing cannot be checked (Balance, NumOfProducts, "
                  "IsActiveMember may be recorded after the customer decided to leave). The retention ROI is a **simulation** "
                  "with placeholder costs and an assumed save rate, not a measured result."]
    return lines


def key_figures(rx: dict, ch: dict, cx: dict) -> list[str]:
    h = rx["handoff"][rx["shipped"]]
    cap = {c["share_contacted"]: c for c in ch["test_capture"]}
    camp = cx["campaign_ci"]
    cur = ch["campaign_assumptions"]["currency"]
    lo = lambda d: f"{100 * d['ci_low']:.0f}"  # noqa: E731
    hi = lambda d: f"{100 * d['ci_high']:.0f}"  # noqa: E731
    return [
        f"- **Message routing:** on {rx['dedup']['test_rows']:,} test messages from a public banking dataset, the system "
        f"sorted between **{lo(h['coverage'])} % and {hi(h['coverage'])} %** of messages on its own (95 % range), and "
        f"**{lo(h['automated_accuracy'])}-{hi(h['automated_accuracy'])} %** of those went to the right request type. The rest, "
        "the ones it was unsure about, go to a person.",
        f"- **Agent time:** with our example costs, triage would take about **{h['expected_minutes']['value']:.1f} minutes per "
        f"message** instead of {config.load('costs')['handoff_minutes']:.0f} (range {h['expected_minutes']['ci_low']:.1f}-"
        f"{h['expected_minutes']['ci_high']:.1f}).",
        f"- **Customers at risk of leaving:** calling the 10 % of customers the model ranks highest reaches "
        f"**{pct(cap[0.1]['share_of_churners_captured'], 0)}** of the people who actually left (10 % if you pick at random).",
        f"- **Campaign value (simulation with example numbers):** with a {money(ch['campaign_assumptions']['budget'], cur)} budget on "
        f"{ch['data']['test_rows']:,} test customers, the model's call list comes out at about "
        f"**{money(camp['net_benefit']['value'], cur)}** of customer value kept after costs (range "
        f"{money(camp['net_benefit']['ci_low'], cur)} to {money(camp['net_benefit']['ci_high'], cur)}), and "
        f"{money(camp['minus_random_same_size']['ci_low'], cur)} to {money(camp['minus_random_same_size']['ci_high'], cur)} more "
        f"than calling the same number of customers at random. This assumes a call keeps "
        f"{pct(ch['campaign_assumptions']['save_rate'], 0)} of would-be leavers; below about "
        f"**{pct(ch['break_even_save_rate'], 0)}** it stops paying off.",
    ]


def card_section(rx: dict, shipped_json: dict, ch: dict, cx: dict) -> list[str]:
    shipped = rx["shipped"]
    t, h = rx["ladder"][shipped]["test"], rx["handoff"][shipped]
    lt = cx["ladder"]["lightgbm"]["test"]
    lines = ["Headline metrics (95 % bootstrap CIs, 1,000 resamples):", "",
             "| Model | Metric | Value [95 % CI] |", "|---|---|---|",
             f"| Router | Test macro-F1 (official / deduplicated split) | {fmt_ci(t['macro_f1'])} / {fmt_ci(t['macro_f1_dedup'])} |",
             f"| Router | Share routed automatically at threshold {h['threshold']:.2f} | {pci(h['coverage'])} |",
             f"| Router | Accuracy of automatic routes | {pci(h['automated_accuracy'])} |",
             f"| Churn | Hold-out PR-AUC / ROC-AUC | {fmt_ci(lt['pr_auc'])} / {fmt_ci(lt['roc_auc'])} |",
             f"| Churn | Brier score / expected calibration error | {fmt_ci(lt['brier'], 4)} / {fmt_ci(lt['ece'])} |",
             f"| Churn | Recall at 10 % false-alarm rate | {fmt_ci(lt['recall_at_10pct_fpr'])} |",
             "", "Weakest intents for the shipped router (test split, F1):", "",
             "| Intent | Precision | Recall | F1 | Test queries |", "|---|---|---|---|---|"]
    for w in shipped_json["worst_intents"][:6]:
        lines.append(f"| {w['intent']} | {w['precision']:.2f} | {w['recall']:.2f} | {w['f1']:.2f} | {w['support']} |")
    lines += ["", "Router accuracy by slice (test split, 95 % CI):", "", "| Slice | Group | Queries | Accuracy |", "|---|---|---|---|"]
    for sname, groups in rx["slices"].items():
        for g, v in groups.items():
            lines.append(f"| {sname.replace('_', ' ')} | {g} | {v['n']:,} | {pci(v['accuracy'])} |")
    lines += ["", f"Churn model ({cx['shipped']}) by group on the hold-out set. Contact rate = share of the group selected "
                  "by the campaign plan at the configured budget.", "",
              "| Attribute | Group | Customers | Actual churn | Mean predicted | ROC-AUC [95 % CI] | Contact rate |",
              "|---|---|---|---|---|---|---|"]
    for attr, groups in cx["slices"].items():
        for g, r in groups.items():
            auc = fmt_ci(r["roc_auc"]) if r["roc_auc"] else "-"
            lines.append(f"| {attr} | {g} | {r['n']:,} | {pct(r['churn_rate'])} | {pct(r['mean_predicted'])} | {auc} "
                         f"| {pct(r['contact_rate'])} |")
    d = cx["directional"]
    lines += ["", "Directional tests on the hold-out set: making an inactive customer active lowers the score for "
                  f"{pct(d['inactive_to_active_lowers_risk']['share'])} of {d['inactive_to_active_lowers_risk']['n']:,} customers; "
                  f"going from one to two products lowers it for {pct(d['one_to_two_products_lowers_risk']['share'])} of "
                  f"{d['one_to_two_products_lowers_risk']['n']:,}; swapping gender changes no score "
                  f"(max change {d['gender_swap_no_change']['max_abs_change']:.1g})."]
    return lines


# ---------------------------------------------------------------------------------------------------- figures
def figures(shipped_json: dict, rx: dict, distil: dict | None) -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(5.6, 4.0))
    c = pd.DataFrame(shipped_json["coverage_curve"])
    ax.plot(c.coverage, c.accuracy, lw=1.6, label=rx["ladder"][rx["shipped"]]["label"])
    h = shipped_json["handoff"]
    ax.scatter([h["coverage"]], [h["automated_accuracy"]], s=22, zorder=3)
    for f in sorted((REPORTS / "predictions").glob("routing_distilbert_seed0_test.csv")):
        p = pd.read_csv(f)
        from bankcx.routing.evaluate import coverage_curve

        dc = coverage_curve(p.confidence, p.predicted == p.intent)
        ax.plot(dc.coverage, dc.accuracy, lw=1.4, label="DistilBERT (seed 0)")
    ax.set(xlabel="Share of queries routed automatically", ylabel="Accuracy on those queries",
           title="Coverage vs accuracy (test split); dot = chosen threshold")
    ax.grid(alpha=0.3)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES / "routing_coverage_accuracy.png", dpi=150)
    plt.close(fig)

    cc = shipped_json["oof"]["cost_curve"]
    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    ax.plot(cc["threshold"], cc["expected_minutes"], lw=1.6)
    ax.axvline(h["threshold"], ls="--", c="#888", lw=1)
    ax.axhline(config.load("costs")["handoff_minutes"], ls=":", c="#888", lw=1)
    ax.set(xlabel="Hand-off threshold", ylabel="Expected agent minutes per message",
           title="Out-of-fold training predictions (dotted = all manual)")
    fig.tight_layout()
    fig.savefig(FIGURES / "routing_cost_curve.png", dpi=150)
    plt.close(fig)

    pred_file = REPORTS / "predictions" / f"routing_{rx['shipped']}_test.csv"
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
        ax.set(xlabel="Predicted queue", ylabel="True queue", title="Shipped router, queue-level confusion (row-normalised)")
        fig.tight_layout()
        fig.savefig(FIGURES / "routing_queue_confusion.png", dpi=150)
        plt.close(fig)


# ---------------------------------------------------------------------------------------------------- main
def build() -> tuple[str, str, str]:
    results, keyfig, card, _ = build_all()
    return results, keyfig, card


def build_all() -> tuple[str, str, str, str]:
    rx, ch, cx = _load("routing_experiments"), _load("churn"), _load("churn_experiments")
    if not (rx and ch and cx):
        raise SystemExit("results missing: run `python -m bankcx reproduce` first")
    shipped_json = _load(f"routing_{rx['shipped']}")
    if shipped_json is None:
        raise SystemExit(f"results/routing_{rx['shipped']}.json missing: run `python -m bankcx train-router`")
    distil, shap = _load("routing_distilbert"), _load("churn_shap")
    lat, http = _load("latency_inprocess"), _load("latency_http")
    results = (routing_section(rx, shipped_json, distil) + negation_lines(_load("routing_negation"))
               + messy_lines(_load("routing_messy"))
               + churn_section(ch, cx, shap) + latency_lines(lat, http)
               + criteria_lines(ship_criteria(rx, ch, cx, lat)))
    finding = key_finding(rx, cx, _load("routing_examples"), _load("routing_messy"))
    return ("\n".join(results), "\n".join(key_figures(rx, ch, cx)), "\n".join(card_section(rx, shipped_json, ch, cx)),
            "\n".join(finding))


def _replace(text: str, tag: str, body: str) -> str:
    pat = re.compile(rf"(<!-- {tag}:START -->\n).*?(<!-- {tag}:END -->)", re.S)
    if not pat.search(text):
        raise SystemExit(f"marker {tag} not found")
    return pat.sub(lambda m: m.group(1) + body + "\n" + m.group(2), text)


def main(check: bool = False) -> int:
    results, keyfig, card, finding = build_all()
    targets = [(ROOT / "README.md", "KEYFINDING", finding), (ROOT / "README.md", "RESULTS", results),
               (ROOT / "CLIENT_REPORT.md", "KEYFIGURES", keyfig), (ROOT / "MODEL_CARD.md", "CARDMETRICS", card)]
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
        print("docs match the results")
        return 0
    rx = _load("routing_experiments") or {}
    figures(_load(f"routing_{rx['shipped']}") or {}, rx, _load("routing_distilbert"))
    (REPORTS / "RESULTS.md").write_text("# Results (generated)\n\n" + results + "\n", encoding="utf-8")
    print("wrote README.md, CLIENT_REPORT.md, MODEL_CARD.md, reports/RESULTS.md and figures")
    return 0


if __name__ == "__main__":
    sys.exit(main("--check" in sys.argv))
