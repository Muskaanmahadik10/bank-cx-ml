"""Latency of the shipped models on the machine that runs this.

* `measure_in_process()`: model-only latency (no HTTP) for one message and one customer -> results/latency_inprocess.json
* HTTP latency under load: run the Locust file in `loadtest/` against the API, then
  `python -m bankcx latency-summary --csv <prefix>_stats.csv` -> results/latency_http.json
"""

from __future__ import annotations

import json
import platform
import subprocess
import time

import numpy as np
import pandas as pd

from bankcx.paths import METRICS

CUSTOMER = {"CreditScore": 600, "Geography": "Germany", "Gender": "Female", "Age": 52, "Tenure": 3, "Balance": 120000.0,
            "NumOfProducts": 1, "HasCrCard": 1, "IsActiveMember": 0, "EstimatedSalary": 90000.0}


def cpu_name() -> str:
    try:
        if platform.system() == "Windows":
            out = subprocess.run(["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"],
                                 capture_output=True, text=True, timeout=20)
            if out.stdout.strip():
                return out.stdout.strip()
        with open("/proc/cpuinfo", encoding="utf-8") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except (OSError, subprocess.SubprocessError):
        pass
    return platform.processor() or "unknown"


def hardware() -> dict:
    import os

    return {"cpu": cpu_name(), "logical_cpus": os.cpu_count(), "os": platform.platform(terse=True),
            "python": platform.python_version()}


def _percentiles(ms: list[float]) -> dict:
    a = np.asarray(ms)
    return {"n": len(a), "p50_ms": float(np.percentile(a, 50)), "p95_ms": float(np.percentile(a, 95)),
            "p99_ms": float(np.percentile(a, 99)), "mean_ms": float(a.mean())}


def measure_in_process(n: int = 500) -> dict:
    from bankcx.churn.train import load_model
    from bankcx.data import load_banking77
    from bankcx.routing.baseline import load_service

    svc, churn = load_service(), load_model()
    _, test = load_banking77()
    texts = test.text.sample(n, random_state=0).tolist()
    route_ms = []
    for t in texts:
        s = time.perf_counter()
        svc.route([t])
        route_ms.append(1000 * (time.perf_counter() - s))
    df = pd.DataFrame([CUSTOMER])
    churn_ms = []
    for _ in range(n):
        s = time.perf_counter()
        churn.predict_proba(df)
        churn.reasons(df) if churn.kind == "lightgbm" else None
        churn_ms.append(1000 * (time.perf_counter() - s))
    s = time.perf_counter()
    svc.route(test.text.tolist()[:1000])
    batch = 1000 / (time.perf_counter() - s)
    out: dict = {"hardware": hardware(), "route_one_message": _percentiles(route_ms[10:]),
           "churn_one_customer_with_reasons": _percentiles(churn_ms[10:]), "route_batch_messages_per_second": float(batch),
           "note": "model-only, one request at a time in the calling process (torch may use several threads), first 10 calls excluded as warm-up"}
    distil = _distilbert_latency(texts[:200])
    if distil:
        out["route_one_message_distilbert"] = distil
    METRICS.mkdir(parents=True, exist_ok=True)
    (METRICS / "latency_inprocess.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"  route p50 {out['route_one_message']['p50_ms']:.1f} ms, p95 {out['route_one_message']['p95_ms']:.1f} ms; "
          f"churn p95 {out['churn_one_customer_with_reasons']['p95_ms']:.1f} ms")
    return out


def _distilbert_latency(texts: list[str]) -> dict | None:
    """CPU latency of the fine-tuned DistilBERT router, if its weights (from the Colab run) and torch are present."""
    from bankcx.routing.transformer import MODEL_DIR

    if not (MODEL_DIR / "routing.json").exists():
        return None
    try:
        from bankcx.routing.transformer import load_service as load_distilbert
    except ImportError:
        return None
    svc = load_distilbert()
    ms = []
    for t in texts:
        s = time.perf_counter()
        svc.route([t])
        ms.append(1000 * (time.perf_counter() - s))
    return _percentiles(ms[10:])


def summarise_locust(stats_csv: str, users: int, duration_s: int) -> dict:
    """Convert Locust's `<prefix>_stats.csv` into results/latency_http.json."""
    df = pd.read_csv(stats_csv)
    rows = {}
    for _, r in df.iterrows():
        if r["Name"] == "Aggregated":
            continue
        rows[r["Name"]] = {"requests": int(r["Request Count"]), "failures": int(r["Failure Count"]),
                           "p50_ms": float(r["50%"]), "p95_ms": float(r["95%"]), "p99_ms": float(r["99%"]),
                           "requests_per_second": float(r["Requests/s"])}
    out = {"hardware": hardware(), "tool": "locust (headless)", "users": users, "duration_s": duration_s,
           "server": "uvicorn, 1 worker, same machine as the load generator", "endpoints": rows}
    (METRICS / "latency_http.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out
