"""Locust load test for the API. Example (API already running on :8010):

    locust -f loadtest/locustfile.py --headless -u 10 -r 5 -t 60s --host http://localhost:8010 --csv logs/locust
    python -m bankcx latency-summary --csv logs/locust_stats.csv --users 10 --duration 60
"""

import random

from locust import HttpUser, between, task

QUERIES = [
    "I ordered a card ten days ago and it still isn't here",
    "Why was I charged twice for the same purchase?",
    "How long does a bank transfer usually take?",
    "My top-up failed",
    "I want to close my account",
]
CUSTOMER = {"CreditScore": 600, "Geography": "Germany", "Age": 52, "Tenure": 3, "Balance": 120000,
            "NumOfProducts": 1, "HasCrCard": 1, "IsActiveMember": 0, "EstimatedSalary": 90000}


class BankUser(HttpUser):
    wait_time = between(0.05, 0.2)

    @task(3)
    def route(self):
        self.client.post("/route", json={"queries": [random.choice(QUERIES)]}, name="/route (1 message)")

    @task(1)
    def churn(self):
        self.client.post("/churn-score", json={"customers": [CUSTOMER]}, name="/churn-score (1 customer)")
