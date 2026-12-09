import numpy as np
import pytest

from bankcx.stats import bootstrap_ci, fmt_ci, fmt_diff, fmt_p, mcnemar, paired_bootstrap


def acc(y, p):
    return float((y == p).mean())


def test_bootstrap_ci_brackets_the_estimate_and_is_reproducible():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 500)
    p = np.where(rng.random(500) < 0.8, y, 1 - y)
    a = bootstrap_ci(acc, y, p, n_boot=300)
    assert a["ci_low"] <= a["value"] <= a["ci_high"]
    assert 0.74 < a["value"] < 0.86 and a["ci_high"] - a["ci_low"] < 0.1
    assert bootstrap_ci(acc, y, p, n_boot=300) == a  # fixed seed


def test_stratified_bootstrap_keeps_class_counts():
    y = np.r_[np.ones(10), np.zeros(90)].astype(int)
    seen = []
    bootstrap_ci(lambda t: seen.append(t.sum()) or 0.0, y, n_boot=50, strata=y)
    assert set(seen[1:]) == {10}  # first call is the point estimate


def test_paired_bootstrap_identical_models_is_not_significant():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 5, 400)
    p = np.where(rng.random(400) < 0.7, y, (y + 1) % 5)
    r = paired_bootstrap(acc, y, p, p, n_boot=200)
    assert r["diff"] == 0 and r["p_value"] == 1.0


def test_paired_bootstrap_detects_a_clear_gap():
    rng = np.random.default_rng(2)
    y = rng.integers(0, 5, 1000)
    good = np.where(rng.random(1000) < 0.9, y, (y + 1) % 5)
    bad = np.where(rng.random(1000) < 0.6, y, (y + 1) % 5)
    r = paired_bootstrap(acc, y, good, bad, n_boot=200)
    assert r["ci_low"] > 0 and r["p_value"] == pytest.approx(2 / 200)  # smallest p the resampling can show


def test_mcnemar_counts_discordant_pairs():
    y = np.array([1, 1, 1, 1, 0, 0])
    a = np.array([1, 1, 1, 0, 0, 1])
    b = np.array([0, 0, 1, 1, 0, 1])
    r = mcnemar(y, a, b)
    assert (r["a_right_b_wrong"], r["a_wrong_b_right"]) == (2, 1)
    assert 0 < r["p_value"] <= 1
    assert mcnemar(y, a, a)["p_value"] == 1.0


def test_formatters():
    assert fmt_ci({"value": 0.9123, "ci_low": 0.9, "ci_high": 0.92}) == "0.912 [0.900, 0.920]"
    assert fmt_diff({"diff": -0.002, "ci_low": -0.007, "ci_high": 0.003}) == "-0.002 [-0.007, +0.003]"
    assert fmt_p(0.0004) == "< 0.001" and fmt_p(0.47) == "0.470"
