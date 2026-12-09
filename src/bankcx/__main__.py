"""Command line: python -m bankcx <command>."""

from __future__ import annotations

import argparse
import sys

import pandas as pd


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="bankcx", description="Retail-bank customer-service ML case study")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("download", help="download the public datasets (checksummed)")
    sub.add_parser("train-router", help="TF-IDF + LinearSVC intent router")
    sub.add_parser("train-transformer", help="optional DistilBERT fine-tune (needs requirements-transformer.txt)")
    sub.add_parser("train-churn", help="churn models, calibration choice, campaign backtest")
    sub.add_parser("explain-churn", help="SHAP figures for the churn model (needs shap)")
    sub.add_parser("train-all", help="download + train-router + train-churn")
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
        baseline.train()
    if a.cmd in ("train-churn", "train-all"):
        from bankcx.churn import train

        print("training churn models ...")
        train.train()
    if a.cmd == "train-transformer":
        from bankcx.routing import transformer

        transformer.train()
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
