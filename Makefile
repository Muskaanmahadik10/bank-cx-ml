# Shortcuts. Every target is a plain `python -m bankcx ...` command, so Windows users can run those directly.
PY ?= python
export PYTHONPATH := src

.PHONY: install data train train-fast experiments reproduce report check lint typecheck test smoke latency loadtest docker up

install:
	$(PY) -m pip install -r requirements-dev.txt

data:
	$(PY) -m bankcx download

train:            ## full model selection for both models (~25 min on a 2-core laptop)
	$(PY) -m bankcx train-all

train-fast:       ## shipped settings only, no search (~1 min)
	$(PY) -m bankcx train-all --fast

experiments:
	$(PY) -m bankcx experiments-routing
	$(PY) -m bankcx experiments-churn

reproduce:        ## every number in the README from the raw data (~45 min on a 2-core laptop)
	$(PY) -m bankcx reproduce

report:
	$(PY) -m bankcx report

check:            ## docs match results/*.json, and freshly trained models match the committed results
	$(PY) -m bankcx report --check
	$(PY) -m bankcx verify-models

lint:
	ruff check .

typecheck:
	mypy

test:
	pytest --cov=bankcx --cov-report=term

smoke:            ## what the CI smoke job runs
	$(PY) -m bankcx download
	$(PY) -m bankcx train-all --fast
	$(PY) -m bankcx verify-models
	pytest tests/test_data.py tests/test_behavioral.py

latency:
	$(PY) -m bankcx latency

loadtest:         ## needs the API running on :8000 and `pip install -r requirements-load.txt`
	$(PY) -m locust -f loadtest/locustfile.py --headless -u 10 -r 5 -t 60s --host http://localhost:8000 --csv logs/locust
	$(PY) -m bankcx latency-summary --csv logs/locust_stats.csv --users 10 --duration 60

docker:
	docker build -t bank-cx-ml .

up:
	docker compose up --build
