# One image for the API (default) and the dashboard. Models are trained at build time from the
# checksummed public datasets, so no model files are committed to the repository.
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 MPLBACKEND=Agg \
    PYTHONPATH=/app/src BANKCX_HOME=/app

RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY src ./src
COPY configs ./configs
COPY app ./app
COPY data/samples ./data/samples

# download data (SHA-256 checked) + train router and churn models (about 5 minutes on 4 cores)
RUN python -m bankcx train-all

# Results that are not re-computed in the image (optional DistilBERT run, SHAP summary) and the docs,
# so `python -m bankcx report --check` can confirm the freshly trained models reproduce the README.
COPY reports/metrics/routing_distilbert*.json reports/metrics/churn_shap*.json ./reports/metrics/
COPY README.md CLIENT_REPORT.md MODEL_CARD.md ./

RUN useradd --create-home --uid 10001 app && chown -R app /app
USER app

EXPOSE 8000 8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')" || exit 1
CMD ["uvicorn", "bankcx.api:app", "--host", "0.0.0.0", "--port", "8000"]
