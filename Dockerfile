# DS2 Insight Agent. Build for linux/amd64 (the DS2 K3S nodes):
#   podman build --platform linux/amd64 -t ds2insightagent:1.0.0 .
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /srv

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY app ./app
COPY samples ./samples

RUN useradd --uid 10001 --create-home agent && mkdir -p /data && chown agent /data
USER agent

ENV CACHE_DIR=/data/cache
EXPOSE 8080
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import urllib.request;urllib.request.urlopen('http://127.0.0.1:8080/health')"
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8080"]
