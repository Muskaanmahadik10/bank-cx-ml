"""The README / client report / model card tables come from results/*.json and nowhere else."""

import json

import pytest

from bankcx import report
from bankcx.paths import METRICS

HAVE_RESULTS = all((METRICS / f"{n}.json").exists() for n in ("routing_experiments", "churn", "churn_experiments"))


def test_marker_replacement_keeps_surrounding_text():
    text = "intro\n<!-- RESULTS:START -->\nold\n<!-- RESULTS:END -->\noutro"
    new = report._replace(text, "RESULTS", "new table")
    assert new == "intro\n<!-- RESULTS:START -->\nnew table\n<!-- RESULTS:END -->\noutro"
    with pytest.raises(SystemExit):
        report._replace("no markers", "RESULTS", "x")


def test_missing_results_stop_the_report(tmp_path, monkeypatch):
    monkeypatch.setattr(report, "METRICS", tmp_path)
    with pytest.raises(SystemExit):
        report.build()


@pytest.mark.skipif(not HAVE_RESULTS, reason="results/*.json not generated yet")
def test_tables_are_built_from_committed_results(tmp_path, monkeypatch):
    results, keyfig, card = report.build()
    rx = json.loads((METRICS / "routing_experiments.json").read_text(encoding="utf-8"))
    # every ladder rung that ran appears with its CI; skipped rungs say so
    for key in rx["order"]:
        assert rx["ladder"][key]["label"] in results
    assert "[" in results and "p " in results  # intervals and p-values, not bare numbers
    assert "Ship criteria" in results
    if not (METRICS / "routing_distilbert.json").exists():
        assert "| 5 | DistilBERT" not in results  # nothing invented for a run that has not happened
        assert "has not been done yet" in results
    assert "Message routing" in keyfig and "Campaign value" in keyfig
    assert "simulation" in report.build_all()[3]  # churn ROI labelled as a simulation in the key finding
    assert "Gender (not a model input)" in card

    # --check passes on freshly written docs and fails on stale ones
    for name, tags in (("README.md", ("KEYFINDING", "RESULTS")), ("CLIENT_REPORT.md", ("KEYFIGURES",)),
                       ("MODEL_CARD.md", ("CARDMETRICS",))):
        blocks = "".join(f"x\n<!-- {t}:START -->\nstale\n<!-- {t}:END -->\n" for t in tags)
        (tmp_path / name).write_text(blocks, encoding="utf-8")
    (tmp_path / "figures").mkdir()
    monkeypatch.setattr(report, "ROOT", tmp_path)
    monkeypatch.setattr(report, "FIGURES", tmp_path / "figures")
    monkeypatch.setattr(report, "REPORTS", tmp_path)
    assert report.main(check=True) == 1
    assert report.main(check=False) == 0
    assert report.main(check=True) == 0
    assert (tmp_path / "figures" / "routing_cost_curve.png").exists()


@pytest.mark.skipif(not HAVE_RESULTS, reason="results/*.json not generated yet")
def test_committed_docs_match_results():
    """Same gate as `python -m bankcx report --check` in CI."""
    assert report.main(check=True) == 0
