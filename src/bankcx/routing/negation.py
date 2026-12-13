"""Negation hypothesis from docs/ERROR_ANALYSIS.md: does DistilBERT handle "non-virtual", "not", "partly" better
than the bag-of-n-grams router?

Compares the shipped router with DistilBERT (all seeds) on test queries that contain a negation or limiting word,
with an exact McNemar test for the served seed (picked on validation, the one in the ladder) and for every seed. Writes results/routing_negation.json.
Needs the committed prediction files; nothing is retrained.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from bankcx import config
from bankcx.data import load_banking77
from bankcx.jsonio import read_json, write_json
from bankcx.paths import METRICS, REPORTS
from bankcx.routing.baseline import shipped_name
from bankcx.stats import bootstrap_ci, mcnemar

NEGATION = r"\b(?:non|not|no|never|partly|partially)\b|n't|n`t"
EXAMPLES = ["can I have a non virtual card?", "My non-physical card will not work",
            "My cash withdrawal was partly declined", "Is a non-electronic card available as well"]


def run() -> dict | None:
    pred_dir = REPORTS / "predictions"
    distil_files = sorted(pred_dir.glob("routing_distilbert_seed*_test.csv"))
    if not distil_files:
        print("no DistilBERT predictions: run notebooks/finetune_colab.ipynb first")
        return None
    _, test = load_banking77()
    y = test.intent.to_numpy()
    shipped = pd.read_csv(pred_dir / f"routing_{shipped_name(config.load('routing'))}_test.csv").predicted.to_numpy()
    distil = [pd.read_csv(f).predicted.to_numpy() for f in distil_files]
    seeds = [int(f.stem.split("seed")[1].split("_")[0]) for f in distil_files]
    meta_p = METRICS / "routing_distilbert.json"
    served = int(read_json(meta_p).get("served_seed", seeds[0])) if meta_p.exists() else seeds[0]
    sel = distil[seeds.index(served)]
    neg = test.text.str.contains(NEGATION, case=False, regex=True).to_numpy()
    acc = lambda t, p: float(np.mean(t == p))  # noqa: E731

    groups: dict[str, dict] = {}
    for name, m in (("with negation word", neg), ("without", ~neg)):
        d = [acc(y[m], p[m]) for p in distil]
        groups[name] = {"n": int(m.sum()), "shipped_accuracy": bootstrap_ci(acc, y[m], shipped[m]),
                        "distilbert_accuracy_served_seed": bootstrap_ci(acc, y[m], sel[m]),
                        "distilbert_accuracy_over_seeds": {"mean": float(np.mean(d)), "std": float(np.std(d, ddof=1))}}
    examples = []
    for t in EXAMPLES:
        i = int(np.flatnonzero(test.text.to_numpy() == t)[0])
        examples.append({"query": t, "true": str(y[i]), "shipped": str(shipped[i]),
                         "distilbert_seeds_right": int(sum(p[i] == y[i] for p in distil)), "seeds": len(distil)})
    out: dict = {"pattern": NEGATION, "served_seed": served, "groups": groups,
                 "mcnemar_distilbert_served_seed_vs_shipped_on_negation": mcnemar(y[neg], sel[neg], shipped[neg]),
                 "mcnemar_p_by_seed": {str(sd): mcnemar(y[neg], p[neg], shipped[neg])["p_value"]
                                       for sd, p in zip(seeds, distil, strict=True)},
                 "examples": examples}
    write_json(METRICS / "routing_negation.json", out)
    g = groups["with negation word"]
    print(f"  negation subset (n={g['n']}): shipped {g['shipped_accuracy']['value']:.3f}, "
          f"DistilBERT {g['distilbert_accuracy_over_seeds']['mean']:.3f}; McNemar p "
          f"{out['mcnemar_distilbert_served_seed_vs_shipped_on_negation']['p_value']:.3f}")
    return out
