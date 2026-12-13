"""`python -m bankcx reproduce` (or `make reproduce`): every README number from the raw data.

Steps: download (SHA-256 checked) -> train shipped router -> train churn models -> SHAP -> routing
experiments -> churn experiments -> latency (in-process) -> report. About 35-45 minutes on a 2-core laptop CPU.
The DistilBERT rung is not re-trained here (GPU, Colab notebook); its committed results are read if present.
"""

from __future__ import annotations

import time
from collections.abc import Callable


def main() -> int:
    from bankcx.churn import experiments as churn_experiments
    from bankcx.churn import train as churn_train
    from bankcx.data import download
    from bankcx.latency import measure_in_process
    from bankcx.report import main as report_main
    from bankcx.routing import baseline, messy, negation, showcase
    from bankcx.routing import experiments as routing_experiments

    steps: list[tuple[str, Callable]] = [
        ("download", download),
        ("train router", baseline.train),
        ("train churn", churn_train.train),
        ("routing experiments", routing_experiments.run),
        ("negation check", negation.run),
        ("README examples", showcase.run),
        ("messy-message check", messy.run),
        ("churn experiments", churn_experiments.run),
        ("in-process latency", measure_in_process),
    ]
    try:
        import shap  # noqa: F401

        from bankcx.churn.explain import explain

        steps.insert(3, ("SHAP", explain))
    except ImportError:  # shap is a dev dependency
        print("shap not installed: keeping the committed results/churn_shap.json")
    for name, fn in steps:
        t = time.time()
        print(f"== {name}", flush=True)
        fn()
        print(f"   done in {time.time() - t:.0f}s", flush=True)
    return report_main(check=False)


def _compare(problems: list[str], what: str, got, want, tolerance: float) -> None:
    """A metric passes only if both values are finite numbers within the tolerance (a NaN never passes)."""
    import math

    if not all(isinstance(v, int | float) and not isinstance(v, bool) and math.isfinite(v) for v in (got, want)):
        problems.append(f"{what}: not a finite number (trained {got!r}, committed {want!r})")
    elif abs(got - want) > tolerance:
        problems.append(f"{what}: trained {got:.4f}, committed {want:.4f}")


def verify(tolerance: float = 0.002, metrics_dir=None) -> int:
    """Check that freshly trained models (e.g. `train-all --fast` in CI or Docker) reproduce the committed results.

    Compares each model's metadata sidecar with results/*.json, and the fast-mode settings with the values
    the full run chose. Returns 1 (and prints why) on any mismatch.
    """

    from bankcx import config
    from bankcx.artifacts import read_meta
    from bankcx.churn import train as churn_train
    from bankcx.jsonio import read_json
    from bankcx.paths import METRICS
    from bankcx.routing import baseline

    problems = []
    metrics = metrics_dir or METRICS
    cfg = config.load("routing")
    name = baseline.shipped_name(cfg)
    committed = read_json(metrics / f"routing_{name}.json")
    if cfg["fast_c"] != committed["best_c"]:
        problems.append(f"configs/routing.toml fast_c={cfg['fast_c']} but the full run chose C={committed['best_c']}")
    if abs(cfg["fast_threshold"] - committed["handoff"]["threshold"]) > 1e-9:
        problems.append(f"fast_threshold={cfg['fast_threshold']} but the full run chose {committed['handoff']['threshold']}")
    meta = read_meta(baseline.MODEL_PATH)
    if meta is None:
        print("no router metadata: train first")
        return 1
    for k in ("macro_f1", "accuracy"):
        _compare(problems, f"router test {k}", meta["metrics"].get(k), committed["test"].get(k), tolerance)
    churn = read_json(metrics / "churn.json")
    cmeta = read_meta(churn_train.MODEL_PATH)
    if cmeta is None:
        print("no churn metadata: train first")
        return 1
    for k in ("roc_auc", "pr_auc"):
        _compare(problems, f"churn hold-out {k}", cmeta["metrics"].get(k), churn["test"][churn["selected_model"]].get(k), tolerance)
    for p in problems:
        print("MISMATCH", p)
    if not problems:
        print(f"trained models reproduce the committed results (tolerance {tolerance})")
    return 1 if problems else 0
