# DS2 Insight Agent. Build + export for the Marketplace with run.sh, or:
#   docker build --platform linux/amd64 -t ds2insightagent:1.1.0 . && docker save -o ds2insightagent.tar ds2insightagent:1.1.0
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /srv

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY app ./app
COPY samples ./samples
# trained models from `python scripts/train.py` (may be empty)
COPY models ./models

RUN useradd --uid 10001 --create-home agent && mkdir -p /data && chown agent /data /srv/models
USER agent

ENV CACHE_DIR=/data/cache MODEL_DIR=/srv/models
EXPOSE 8080
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import urllib.request;urllib.request.urlopen('http://127.0.0.1:8080/health')"
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8080"]
