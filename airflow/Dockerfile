# syntax=docker/dockerfile:1
FROM apache/airflow:2.11.0-python3.12
USER root
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*
COPY --from=ghcr.io/astral-sh/uv:0.13.1 /uv /usr/local/bin/uv
RUN mkdir -p /opt/mlops && chown airflow:0 /opt/mlops
USER airflow
WORKDIR /opt/mlops
ENV UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never
COPY --chown=airflow:0 pyproject.toml uv.lock README.md ./
COPY --chown=airflow:0 src/ src/
# Отдельный venv: зависимости ML не меняют окружение самого Airflow.
RUN uv sync --locked --no-default-groups --group train-container --group serve --no-editable
RUN mkdir -p /opt/mlops/artifacts
COPY --chown=airflow:0 params.yaml ./
COPY --chown=airflow:0 scripts/smoke_api.py scripts/smoke_api.py
COPY --chown=airflow:0 airflow/dags/ /opt/airflow/dags/
ENV MLOPS_WORKDIR=/opt/mlops MLOPS_PYTHON=/opt/mlops/.venv/bin/python \
    MLFLOW_DISABLE_AGENT_HINT=1
WORKDIR /opt/airflow
