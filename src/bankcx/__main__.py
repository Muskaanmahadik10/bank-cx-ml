"""Command line: python -m bankcx <command>."""

from __future__ import annotations

import argparse
import sys

import pandas as pd


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="bankcx", description="Retail-bank customer-service ML case study")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("download", help="download the public datasets (checksummed)")
    tr = sub.add_parser("train-router", help="TF-IDF + LinearSVC intent router")
    tr.add_argument("--fast", action="store_true", help="skip the search; use fast_c / fast_threshold from the config")
    tt = sub.add_parser("train-transformer", help="optional DistilBERT fine-tune on a GPU (notebooks/finetune_colab.ipynb)")
    tt.add_argument("--seeds", type=int, nargs="+", help="override the seeds in configs/transformer.toml")
    tt.add_argument("--smoke", action="store_true", help="tiny CPU code-path check; writes to --out")
    tt.add_argument("--out", help="output folder for --smoke runs")
    sub.add_parser("train-churn", help="churn models, calibration choice, campaign backtest")
    sub.add_parser("explain-churn", help="SHAP figures for the churn model (needs shap)")
    ta = sub.add_parser("train-all", help="download + train-router + train-churn")
    ta.add_argument("--fast", action="store_true", help="router in fast mode")
    sub.add_parser("experiments-routing", help="baseline ladder, CIs, paired tests, ablation, slices, behaviour")
    sub.add_parser("messy-check", help="shipped router on the 52 self-written messy messages (docs/MESSY_SET.md)")
    sub.add_parser("showcase", help="score the three README example queries with the shipped router")
    sub.add_parser("negation-check", help="error-analysis follow-up: router vs DistilBERT on negated queries")
    sub.add_parser("experiments-churn", help="baseline ladder, seeds, CIs, ablation, slices, leakage audit, drift")
    sub.add_parser("reproduce", help="regenerate every results file and the README tables from raw data")
    sub.add_parser("verify-models", help="check freshly trained models reproduce the committed results/*.json")
    sub.add_parser("latency", help="in-process model latency on this machine")
    ls = sub.add_parser("latency-summary", help="turn a Locust stats CSV into results/latency_http.json")
    ls.add_argument("--csv", required=True)
    ls.add_argument("--users", type=int, required=True)
    ls.add_argument("--duration", type=int, required=True)
    rp = sub.add_parser("report", help="write results tables into README.md / CLIENT_REPORT.md")
    rp.add_argument("--check", action="store_true", help="fail if the docs are out of date")
    sc = sub.add_parser("score-churn", help="batch churn scoring: CSV in, CSV out")
    sc.add_argument("--input", required=True)
    sc.add_argument("--output", required=True)
    sc.add_argument("--budget", type=float, help="override the campaign budget")
    rq = sub.add_parser("route-batch", help="batch query routing: CSV with a `text` column in, CSV out")
    rq.add_argument("--input", required=True)
    rq.add_argument("--output", required=True)
    rq.add_argument("--router", choices=["tfidf", "distilbert"], default="tfidf")
    a = ap.parse_args(argv)

    if a.cmd in ("download", "train-all"):
        from bankcx.data import download

        download()
    if a.cmd in ("train-router", "train-all"):
        from bankcx.routing import baseline

        print("training router ...")
        baseline.train(fast=getattr(a, "fast", False))
    if a.cmd in ("train-churn", "train-all"):
        from bankcx.churn import train

        print("training churn models ...")
        train.train()
    if a.cmd == "train-transformer":
        from pathlib import Path

        from bankcx.routing import transformer

        transformer.train(seeds=a.seeds, smoke=a.smoke, out_root=Path(a.out) if a.out else None)
    if a.cmd == "experiments-routing":
        from bankcx.routing import experiments

        experiments.run()
    if a.cmd == "messy-check":
        from bankcx.routing import messy

        messy.run()
    if a.cmd == "showcase":
        from bankcx.routing import showcase

        showcase.run()
    if a.cmd == "negation-check":
        from bankcx.routing import negation

        negation.run()
    if a.cmd == "experiments-churn":
        from bankcx.churn import experiments as churn_experiments

        churn_experiments.run()
    if a.cmd == "reproduce":
        from bankcx.reproduce import main as reproduce_main

        return reproduce_main()
    if a.cmd == "verify-models":
        from bankcx.reproduce import verify

        return verify()
    if a.cmd == "latency":
        from bankcx.latency import measure_in_process

        measure_in_process()
    if a.cmd == "latency-summary":
        from bankcx.latency import summarise_locust

        summarise_locust(a.csv, a.users, a.duration)
    if a.cmd == "explain-churn":
        from bankcx.churn.explain import explain

        explain()
    if a.cmd == "report":
        from bankcx.report import main as report_main

        return report_main(check=a.check)
    if a.cmd == "score-churn":
        from bankcx import config
        from bankcx.batch import score_customers
        from bankcx.churn.train import load_model

        campaign = config.load("retention_campaign")
        if a.budget is not None:
            campaign["budget"] = a.budget
        out = score_customers(pd.read_csv(a.input), load_model(), config.load("churn"), campaign)
        out.to_csv(a.output, index=False)
        print(f"scored {len(out)} customers; {int(out.contact.sum())} selected for contact -> {a.output}")
    if a.cmd == "route-batch":
        from bankcx.batch import route_queries

        if a.router == "distilbert":
            from bankcx.routing.transformer import load_service
        else:
            from bankcx.routing.baseline import load_service
        out = route_queries(pd.read_csv(a.input), load_service())
        out.to_csv(a.output, index=False)
        print(f"routed {len(out)} queries; {int(out.handoff_to_human.sum())} handed to a human -> {a.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
